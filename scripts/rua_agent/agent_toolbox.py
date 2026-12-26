"""RUA toolbox: scene exploration, grasp preview, safe pick/place skills.

This module builds ON TOP of the existing GenericRUAToolbox (env creation, mplib planner,
Verify/Recover helpers) but removes the mandatory ReKep-constraint workflow from the
default path.  The LLM brain can freely scan the scene, plan candidates, pre-check
IK/collision, execute bounded skills, read structured evidence, and adapt.
"""
import os
import time
import json
import numpy as np
import sapien

from rua.toolbox import GenericRUAToolbox
from rua.common import log, to_py, json_default
from dsynth.planning.utils import get_fcl_object_name, is_mesh_cylindrical
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb

import mplib


class AgentRUAToolbox(GenericRUAToolbox):
    def __init__(self, args, run_dir):
        super().__init__(args, run_dir)
        self.notes = []
        self.notes_path = os.path.join(run_dir, 'agent_notes.md')
        self.attempts = []
        self.candidates = {}          # candidate_id -> dict
        self._candidate_target = None
        self._candidate_center = None
        self._candidate_base_pos = None
        self._active_target = None
        self._approach_target = None
        self._approach_ok = False
        self._holding_target = None
        self._rekep_used = False
        self._arm_needs_home = False
        self.perturbation_done = False
        self._last_scan = None
        try:
            self._home_qpos = self.u.agent.robot.get_qpos()[0].detach().cpu().numpy().copy()
        except Exception:
            self._home_qpos = None
        self._write_notes_file()

    def _fast_home_arm(self, steps=25):
        """Kept for compatibility; direct joint-space homing can create self-collision start states
        (base_link vs gripper finger) in mplib, so it is intentionally disabled. The original
        approach routine moves the arm from its current pose safely."""
        return {'ok': True, 'skipped': True}
        try:
            ctrls = self.u.agent.controller.controllers
            cur_q = self.u.agent.robot.get_qpos()[0].detach().cpu().numpy()
            arm_idx = ctrls['arm'].active_joint_indices.cpu().numpy()
            body_idx = ctrls['body'].active_joint_indices.cpu().numpy()
            cur_arm = np.asarray(cur_q[arm_idx], dtype=float)
            home_arm = np.asarray(self._home_qpos[arm_idx], dtype=float)
            cur_body = np.asarray(cur_q[body_idx], dtype=float)
            home_body = np.asarray(self._home_qpos[body_idx], dtype=float)
            base_action = np.zeros(2, dtype=float)
            for k in range(max(1, int(steps))):
                alpha = (k + 1) / float(max(1, int(steps)))
                a_arm = cur_arm + (home_arm - cur_arm) * alpha
                a_body = cur_body + (home_body - cur_body) * alpha
                action = np.hstack([a_arm, 1.0, a_body, base_action])
                self.env.step(action)
            try:
                self.planner.planner.update_from_simulation()
            except Exception:
                pass
            self.obs = self._fresh_obs()
            tcp = self.u.agent.tcp.pose.sp
            return {'ok': True, 'tcp_pos': np.round(np.asarray(tcp.p), 3).tolist(), 'steps': int(steps)}
        except Exception as e:
            log('fast_home_arm failed:', repr(e))
            return {'ok': False, 'error': repr(e)}

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _write_notes_file(self):
        try:
            with open(self.notes_path, 'w', encoding='utf-8') as f:
                f.write('# Agent notes\n\n')
                for n in self.notes:
                    f.write('- ' + str(n) + '\n')
        except Exception as e:
            log('write notes file failed:', repr(e))

    def get_notes_text(self, limit=30):
        return '\n'.join('- ' + str(n) for n in self.notes[-limit:]) if self.notes else '(empty)'

    def _resolve_target_actor_for_current(self, target_name):
        """Resolve the actor for the CURRENT subtask target (never reuse an old subtask's actor)."""
        u = self.u
        names = []
        try:
            names = list(self.spec.target_actor_names(u, target_name))
        except Exception:
            names = []
        # drop cached actor if it does not belong to the current target name
        if self.target_actor_name is not None and names and self.target_actor_name not in names:
            self.target_actor_name = None
            self.target_actor = None
            self._planned_target_actor_name = None
            self.meta = None
        if self.target_actor_name is not None and (not names or self.target_actor_name in names):
            ent = u.actors.get('products', {}).get(self.target_actor_name)
            if ent is not None:
                self.target_actor = ent
                return ent
        # choose the nearest actor among the target product instances (same heuristic as ReKep pipeline)
        base = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
        best, best_d = None, 1e18
        for nm in names:
            ent = u.actors.get('products', {}).get(nm)
            if ent is None:
                continue
            try:
                p = np.asarray(ent.pose.sp.p, dtype=float)
                dist = float(np.linalg.norm((p - base)[:2]))
            except Exception:
                dist = 1e9
            if dist < best_d:
                best, best_d = nm, dist
        if best is None:
            return self._resolve_target_actor()
        self.target_actor_name = best
        self.target_actor = u.actors['products'][best]
        self._planned_target_actor_name = best
        return self.target_actor

    def _prepare_target_state(self, force_reset=False):
        """Sync TaskSpec/target and reset per-target caches when the subtask target changes."""
        self._sync_spec()
        target_name = self._current_target_name()
        cur_idx = int(getattr(self.u, 'CUR_TASK_IDX', 0)) if getattr(self, 'is_composite', False) else 0
        # reset caches BEFORE resolving so we never reuse the previous subtask's target actor
        if force_reset or self._active_target is None or self._active_target[0] != target_name or self._active_target[2] != cur_idx:
            self._active_target = None
            self._approach_target = None
            self._approach_ok = False
            self.candidates = {}
            self._candidate_target = None
            self._candidate_center = None
            self._candidate_base_pos = None
            self._holding_target = None
            self.approached = False
            self.grasp_pose = None
            self.approaching = None
            self.meta = None
            self.bindings = None
            self.entities = None
            self.stage_fns = None
            self.solutions = {}
            self.executed_stages = set()
            self.subgoal_solver = None
            self.path_solver = None
            self.solver_cfg = None
            self._planned_target_actor_name = None
            self.target_actor_name = None
            self.target_actor = None
        target_actor = self._resolve_target_actor_for_current(target_name)
        actor_name = getattr(target_actor, 'name', None)
        key = (target_name, actor_name, cur_idx)
        self._active_target = key
        self.target_actor_name = actor_name
        self.target_actor = target_actor
        return target_name, target_actor

    def _shelf_dir(self, target_actor, center):
        try:
            d = np.asarray(self.u.directions_to_shelf[0], dtype=float).copy()
        except Exception:
            d = np.asarray(center, dtype=float) - np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float)
            d[2] = 0.0
        d[2] = 0.0
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            d = np.array([0.0, 1.0, 0.0])
        else:
            d = d / n
        return d

    def _obb_info(self, actor):
        """Return (center_xyz, extents_xyz) using OBB/AABB with safe fallbacks."""
        obb = get_actor_obb(actor)
        M = np.asarray(obb.primitive.transform, dtype=float)
        center = M[:3, 3].copy()
        ext = None
        for attr in ('extents', 'size'):
            try:
                v = np.asarray(getattr(obb, attr), dtype=float).ravel()
                if v.size >= 3:
                    ext = v[:3].copy()
                    break
            except Exception:
                pass
        if ext is None:
            try:
                aabb = actor.get_aabb()
                v = np.asarray(aabb.extents, dtype=float).ravel()
                if v.size >= 3:
                    ext = v[:3].copy()
            except Exception:
                pass
        if ext is None:
            try:
                # fall back to world AABB from vertices of OBB object
                v = np.asarray(obb.vertices, dtype=float)
                ext = v.max(0) - v.min(0)
            except Exception:
                ext = np.array([0.08, 0.08, 0.18], dtype=float)
        ext = np.maximum(np.asarray(ext, dtype=float), 0.02)
        return center, ext

    def _camera_capture_and_annotate(self, target_actor=None, goal_w=None):
        """Capture a camera image with target/goal boxes drawn; returns (camera, image_path)."""
        try:
            obs = self._fresh_obs()
        except Exception:
            obs = getattr(self, 'obs', None)
        if not isinstance(obs, dict) or 'sensor_data' not in obs:
            return None, None
        u = self.u
        segmap = {int(sid): o for sid, o in u.segmentation_id_map.items()}
        name2sid = {}
        for sid, o in segmap.items():
            nm = getattr(o, 'name', None)
            if nm is not None:
                name2sid.setdefault(nm, sid)
        target_sids = []
        if target_actor is not None:
            nm = getattr(target_actor, 'name', None)
            target_name = self._current_target_name()
            for sid, o in segmap.items():
                if getattr(o, 'name', None) == nm:
                    target_sids.append(int(sid))
            if not target_sids:
                try:
                    for nm2 in self.spec.target_actor_names(u, target_name):
                        if nm2 in name2sid:
                            target_sids.append(int(name2sid[nm2]))
                except Exception:
                    pass
        goal_sids = []
        try:
            names = [getattr(o, 'name', '') or '' for o in segmap.values()]
            goal_sids = [sid for sid, o in segmap.items()
                         if getattr(o, 'name', None) and 'basket' in (getattr(o, 'name', '') or '').lower()]
        except Exception:
            pass
        cams = ['left_base_camera_link', 'right_base_camera_link', 'fetch_hand']
        best = None
        for cam in cams:
            if cam not in obs.get('sensor_data', {}):
                continue
            sd = obs['sensor_data'][cam]
            if 'segmentation' not in sd:
                continue
            seg_np = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
            ids, cnt = np.unique(seg_np, return_counts=True)
            cmap = {int(i): int(c) for i, c in zip(ids, cnt)}
            tpx = sum(cmap.get(s, 0) for s in target_sids)
            gpx = sum(cmap.get(s, 0) for s in goal_sids)
            score = tpx + 0.3 * gpx
            if best is None or score > best[0]:
                best = (score, cam, tpx, gpx)
        if best is None:
            return None, None
        _, cam, tpx, gpx = best
        sd = obs['sensor_data'][cam]
        rgb = sd['rgb'][0]
        try:
            rgb_np = rgb.detach().cpu().numpy()
        except Exception:
            rgb_np = np.asarray(rgb)
        if rgb_np.dtype != np.uint8:
            if rgb_np.max() <= 1.0 + 1e-6:
                rgb_np = (rgb_np * 255.0).clip(0, 255).astype(np.uint8)
            else:
                rgb_np = rgb_np.clip(0, 255).astype(np.uint8)
        # RGB -> BGR for OpenCV
        img = rgb_np[..., ::-1].copy()
        try:
            seg_np = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
            def draw_box(ids, color, label):
                mask = np.isin(seg_np, list(ids))
                ys, xs = np.where(mask)
                if len(xs) == 0:
                    return
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
                import cv2
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if target_sids:
                draw_box(target_sids, (0, 200, 0), f'TARGET {self._current_target_name()}')
            if goal_sids:
                draw_box(goal_sids, (255, 140, 0), 'GOAL')
        except Exception as e:
            log('annotate scan image failed:', repr(e))
        os.makedirs(self.run_dir, exist_ok=True)
        path = os.path.join(self.run_dir, f'scan_{time.strftime("%H%M%S")}_{int(time.time()*1000)%1000:03d}.png')
        try:
            import cv2
            cv2.imwrite(path, img)
        except Exception as e:
            log('save scan image failed:', repr(e))
            return cam, None
        return cam, path

    def _check_pose_impl(self, pose, target_actor=None):
        """IK + self/environment collision pre-check WITHOUT moving the robot."""
        planner = self.planner
        mp = planner.planner
        try:
            cur_qpos = self.u.agent.robot.get_qpos()[0].detach().cpu().numpy()
        except Exception:
            cur_qpos = np.zeros(15)
        goal = mplib.Pose(p=np.asarray(pose.p, dtype=float).tolist(),
                          q=np.asarray(pose.q, dtype=float).tolist())
        try:
            goal_base = mp._transform_goal_to_wrt_base(goal)
        except Exception:
            goal_base = goal
        if target_actor is not None:
            try:
                mp.planning_world.get_allowed_collision_matrix().set_default_entry(
                    get_fcl_object_name(target_actor), True)
            except Exception:
                pass
        try:
            cur_qpos = mp.pad_move_group_qpos(cur_qpos)
        except Exception:
            pass
        n = len(cur_qpos)
        mask = np.zeros(n, dtype=bool)
        mask[:min(3, n)] = True  # freeze base joints in IK
        try:
            status, qs = mp.IK(goal_base, cur_qpos, mask=mask, n_init_qpos=30, verbose=False)
        except Exception as e:
            return {'ik_ok': False, 'status': 'exception:' + repr(e), 'feasible': False, 'collisions': []}
        if status != 'Success' or qs is None:
            return {'ik_ok': False, 'status': str(status), 'feasible': False, 'collisions': []}
        qlist = qs if isinstance(qs, (list, tuple)) else [qs]
        best = None
        for q in list(qlist)[:8]:
            try:
                qpad = mp.pad_move_group_qpos(q)
            except Exception:
                qpad = q
            try:
                self_cols = mp.check_for_self_collision(qpad)
            except Exception:
                self_cols = []
            try:
                env_cols = mp.check_for_env_collision(qpad)
            except Exception:
                env_cols = []
            def fmt(cols):
                out = []
                for c in cols:
                    s = str(c).replace('\n', ' ')
                    out.append(s[:180])
                return out
            sc, ec = fmt(self_cols), fmt(env_cols)
            cand_res = {'ik_ok': True, 'status': 'Success',
                        'feasible': (len(sc) == 0 and len(ec) == 0),
                        'n_self': len(sc), 'n_env': len(ec),
                        'collisions': (sc + ec)[:8],
                        'qpos': np.asarray(q, dtype=float).tolist()}
            if best is None or (cand_res['feasible'] and not best['feasible']) or \
               (cand_res['feasible'] == best['feasible'] and (cand_res['n_self'] + cand_res['n_env']) < (best['n_self'] + best['n_env'])):
                best = cand_res
            if cand_res['feasible']:
                break
        return best or {'ik_ok': True, 'status': 'Success', 'feasible': False, 'collisions': ['no IK solution']}

    def _make_grasp_candidates(self, target_actor, include_yaw=True, max_candidates=6):
        center, ext = self._obb_info(target_actor)
        d = self._shelf_dir(target_actor, center)
        closing = np.cross(d, [0.0, 0.0, 1.0])
        n = float(np.linalg.norm(closing))
        closing = closing / (n if n > 1e-9 else 1.0)
        try:
            cyl = bool(is_mesh_cylindrical(target_actor))
        except Exception:
            cyl = False
        h = float(ext[2]) if len(ext) >= 3 else 0.18
        h = float(np.clip(h, 0.06, 0.45))
        if cyl:
            # 2L bottles: the upper (shoulder) grasp is the most reliable for the wide bottle; the neck
            # grasp often closes on air / fails the lift (observed on Fanta in v16), so keep it as backup.
            z_specs = [('upper', 0.30 * h), ('neck', 0.42 * h), ('body', 0.0)]
        else:
            z_specs = [('upper', 0.22 * h), ('center', 0.0)]
        yaws = [0.0, 15.0, -15.0, 30.0, -30.0] if include_yaw else [0.0]
        from scipy.spatial.transform import Rotation as Rot
        cands = []
        for zname, zoff in z_specs:
            grasp_center = center + np.array([0.0, 0.0, zoff], dtype=float)
            for yaw in yaws:
                rot = Rot.from_euler('z', yaw, degrees=True)
                appr = np.asarray(rot.apply(d), dtype=float)
                clos = np.asarray(rot.apply(closing), dtype=float)
                try:
                    pose = self.u.agent.build_grasp_pose(appr, clos, grasp_center)
                except Exception as e:
                    log('build_grasp_pose failed:', repr(e))
                    continue
                check = self._check_pose_impl(pose, target_actor)
                cid = f'c{len(cands)}'
                cands.append({
                    'id': cid,
                    'label': f'{zname}_yaw{int(yaw):+d}',
                    'z_mode': zname, 'yaw_deg': float(yaw),
                    'pos': np.round(np.asarray(pose.p, dtype=float), 4).tolist(),
                    'quat_xyzw': np.round(np.asarray(pose.q, dtype=float), 4).tolist(),
                    'pose': pose,
                    'feasible': bool(check.get('feasible')),
                    'ik_ok': bool(check.get('ik_ok')),
                    'ik_status': check.get('status'),
                    'n_self': int(check.get('n_self', 0)),
                    'n_env': int(check.get('n_env', 0)),
                    'collisions': check.get('collisions', [])[:4],
                })
                if len(cands) >= max_candidates:
                    break
            if len(cands) >= max_candidates:
                break
        # stable order: feasible first, then fewer collisions, keep original order for ties
        order = sorted(range(len(cands)), key=lambda i: (not cands[i]['feasible'], cands[i]['n_self'] + cands[i]['n_env'], i))
        cands = [cands[i] for i in order]
        # re-assign ids in the returned order (simple c0..)
        for i, c in enumerate(cands):
            c['id'] = f'c{i}'
        return cands, center, ext, cyl

    def _move_actor_sideways(self, actor, delta=0.045):
        """Demo perturbation: teleport target slightly sideways on the shelf (labeled demo hook)."""
        center, ext = self._obb_info(actor)
        d = self._shelf_dir(actor, center)
        side = np.cross(d, [0.0, 0.0, 1.0])
        n = float(np.linalg.norm(side))
        side = side / (n if n > 1e-9 else 1.0)
        new_center = center + delta * side
        try:
            old_pose = actor.pose.sp
            new_pose = sapien.Pose(p=new_center.tolist(), q=np.asarray(old_pose.q, dtype=float).tolist())
            try:
                actor.set_pose(new_pose)
            except Exception:
                actor.pose = new_pose
            try:
                self.planner.planner.update_from_simulation()
            except Exception:
                pass
            return np.round(center, 4).tolist(), np.round(new_center, 4).tolist()
        except Exception as e:
            log('move_actor_sideways failed:', repr(e))
            return np.round(center, 4).tolist(), np.round(center, 4).tolist()

    def _quick_move(self, pose, label, tries=1, n_init_qpos=20, allow_lift_joint=False):
        """Direct bounded motion (NO hidden multi-stage fallback loops). n_init_qpos defaults to 20
        (was 80): failed plan_pose IK sampling is the dominant cost, not env stepping."""
        res = self._call_retry(label, self.planner.static_manipulation, pose,
                               tries=tries, n_init_qpos=n_init_qpos,
                               disable_lift_joint=allow_lift_joint)
        try:
            self.planner.planner.update_from_simulation()
        except Exception:
            pass
        return self._res_ok(res)

    def _stow_arm(self):
        """Best-effort move of the arm back to the episode's home TCP pose recorded at env reset.

        After place_at_goal the gripper is in a fixed top-down release orientation; the legacy approach's
        staging lift pose (current TCP xy at target z, +0.4 m along the gripper local z) then points down
        and becomes unreachable for low shelves (v15 Nestle).  Restoring the home (horizontal) orientation
        before approach makes the staging pose point forward again.

        Fast path: replay a cached joint-space via to the recorded home arm/torso joint configuration
        (base joints stay at their current pose).  Falls back to the previous Cartesian path if the joint
        via is not collision-free or cannot reach the home qpos."""
        home_q = getattr(self, '_home_qpos', None)
        try:
            if home_q is not None:
                qnow = np.asarray(self.u.agent.robot.get_qpos()[0].detach().cpu().numpy(), dtype=float)
                move_idx = np.asarray(self.planner.planner.move_group_joint_indices, dtype=int)
                arm_delta = float(np.max(np.abs(qnow[move_idx[3:]] - np.asarray(home_q, dtype=float)[move_idx[3:]])))
                if arm_delta < 0.08:
                    return {'ok': True, 'already_home': True, 'method': 'joint_via', 'arm_delta': round(arm_delta, 3)}
                jv = self._joint_via_move_to_qpos(np.asarray(home_q, dtype=float), label='stow_arm joint_via',
                                                 check_collision=True, max_steps=20)
                if jv.get('ok'):
                    return {'ok': True, 'method': 'joint_via', 'plan_s': jv.get('plan_s'),
                            'steps': jv.get('steps'), 'cache_hit': jv.get('cache_hit', False),
                            'arm_delta': round(arm_delta, 3)}
                log('stow_arm joint_via failed -> Cartesian fallback:',
                    {k: jv.get(k) for k in ('status', 'collisions')})
        except Exception as e:
            log('stow_arm joint_via exception:', repr(e))
        hp = getattr(self, '_home_tcp_pose', None)
        if hp is None:
            return {'ok': True, 'skipped': 'no_home_pose'}
        try:
            home_p = np.asarray(hp[0], dtype=float)
            home_q = np.asarray(hp[1], dtype=float)
            cur = self.u.agent.tcp.pose.sp
            cp = np.asarray(cur.p, dtype=float)
            cq = np.asarray(cur.q, dtype=float)
            dpos = float(np.linalg.norm(cp - home_p))
            cq = cq / (np.linalg.norm(cq) + 1e-12)
            hq = home_q / (np.linalg.norm(home_q) + 1e-12)
            ang = float(2.0 * np.arccos(min(1.0, abs(float(np.dot(cq, hq))))))
            if dpos < 0.04 and ang < 0.25:
                return {'ok': True, 'already_home': True, 'dpos': round(dpos, 3), 'ang': round(ang, 3)}
            pose = sapien.Pose(p=home_p.tolist(), q=home_q.tolist())
            fm = self._fast_move_to_pose(pose, label='stow_arm', n_init_qpos=30, planning_time=2.0,
                                         tries=2, max_goals=4)
            if fm.get('ok'):
                return {'ok': True, 'method': fm.get('method'), 'plan_s': fm.get('plan_s'),
                        'from_dpos': round(dpos, 3), 'from_ang': round(ang, 3)}
            wp = self._waypoint_move_to_pose(pose, label='stow_arm waypoint', max_steps=16,
                                             init_frac=0.3, min_frac=0.05)
            if wp.get('ok'):
                return {'ok': True, 'method': 'waypoint_screw', 'time_s': wp.get('time_s'),
                        'from_dpos': round(dpos, 3), 'from_ang': round(ang, 3)}
            # arm may be stuck extended inside the shelf: pull the base straight back first, then retry
            retract_info = None
            if dpos > 0.4:
                try:
                    self.planner.planner.update_from_simulation()
                    r_back = self._call_retry('stow retract base', self.planner.move_forward_delta, delta=-0.25, tries=1)
                    self.planner.planner.update_from_simulation()
                    retract_info = bool(self._res_ok(r_back))
                except Exception as e:
                    retract_info = 'EXC:' + repr(e)[:80]
                if retract_info is True:
                    fm2 = self._fast_move_to_pose(pose, label='stow_arm retry', n_init_qpos=30, planning_time=2.0,
                                                  tries=1, max_goals=3)
                    if fm2.get('ok'):
                        return {'ok': True, 'method': 'retract_base+' + str(fm2.get('method')),
                                'from_dpos': round(dpos, 3), 'from_ang': round(ang, 3),
                                'retract_base': retract_info}
                    wp2 = self._waypoint_move_to_pose(pose, label='stow_arm retry waypoint', max_steps=16,
                                                      init_frac=0.3, min_frac=0.05)
                    if wp2.get('ok'):
                        return {'ok': True, 'method': 'retract_base+waypoint_screw',
                                'from_dpos': round(dpos, 3), 'from_ang': round(ang, 3),
                                'retract_base': retract_info}
                    wp = wp2
            return {'ok': False, 'fast_status': fm.get('status'), 'waypoint_remaining_m': wp.get('remaining_m'),
                    'retract_base': retract_info, 'from_dpos': round(dpos, 3), 'from_ang': round(ang, 3)}
        except Exception as e:
            return {'ok': False, 'error': repr(e)}

    def _preflight_or_legacy_move(self, pose, label, fast_kw=None, legacy_tries=1, legacy_n=120):
        """Fast dry-run preflight + cached execute; if the bounded fast planner rejects the pose, fall back to
        the verified legacy static_manipulation (multi-IK-goal RRT, bounded tries). Returns (ok, info)."""
        fk = dict(n_init_qpos=30, planning_time=1.5, max_goals=3)
        if fast_kw:
            fk.update(fast_kw)
        plan = self._plan_pose_fast(pose, **fk)
        if plan.get('ok'):
            ok = bool(self._execute_plan_traj(plan.get('traj'), label=label))
            plan['executed'] = ok
            plan['ok'] = ok
            return ok, plan
        # chunked screw-servo fallback: small preflighted Cartesian steps (fast, avoids long RRT stalls)
        wp = self._waypoint_move_to_pose(pose, label=f'{label} waypoint', max_steps=14, init_frac=0.35,
                                         min_frac=0.05, n_init_qpos=10, planning_time=1.0)
        if wp.get('ok'):
            plan['waypoint_fallback'] = wp
            plan['ok'] = True
            plan['executed'] = True
            plan['method'] = 'waypoint_screw'
            plan['status'] = 'Success'
            return True, plan
        log(f'{label}: fast preflight + waypoint failed -> legacy static_manipulation fallback (tries={legacy_tries}, n_init_qpos={legacy_n})')
        try:
            self.planner.planner.update_from_simulation()
            res = self._call_retry(f'{label} legacy', self.planner.static_manipulation, pose,
                                   tries=legacy_tries, n_init_qpos=legacy_n, disable_lift_joint=False)
            ok = self._res_ok(res)
        except Exception as e:
            log(f'{label}: legacy fallback raised', repr(e))
            ok = False
        plan['waypoint_fallback'] = wp
        plan['legacy_fallback'] = bool(ok)
        plan['ok'] = bool(ok)
        plan['executed'] = bool(ok)
        if ok:
            plan['method'] = 'legacy_static_manipulation'
            plan['status'] = 'Success'
        return ok, plan

    # ------------------------------------------------------------------ #
    # tools: explore / preview
    # ------------------------------------------------------------------ #
    def tool_scan_scene(self, include_image=True, include_objects=True, **_):
        """Explore the current environment: robot, target, goal, nearby objects, annotated image."""
        t0 = time.time()
        self._prepare_target_state()
        u = self.u
        target_name, target_actor = self._prepare_target_state()
        base_p = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
        M_b = np.asarray(u.agent.base_link.pose.sp.to_transformation_matrix(), dtype=float)
        yaw = float(np.arctan2(M_b[1, 0], M_b[0, 0]))
        tcp_p = np.asarray(u.agent.tcp.pose.sp.p, dtype=float)
        target_center, target_ext = self._obb_info(target_actor)
        goal_w = None
        try:
            goal_w = self._goal_world_point()
            if goal_w is not None:
                goal_w = np.asarray(goal_w, dtype=float)
        except Exception:
            goal_w = None
        nearby = []
        if include_objects and getattr(self.spec, 'family', '') == 'pick_place':
            try:
                prods = u.actors['products']
                rows = []
                for nm, actor in prods.items():
                    try:
                        c, ext = self._obb_info(actor)
                        dist = float(np.linalg.norm(c - target_center))
                        rows.append((dist, nm, c, ext))
                    except Exception:
                        continue
                rows.sort(key=lambda x: x[0])
                for dist, nm, c, ext in rows[:10]:
                    nearby.append({
                        'name': nm,
                        'is_target': bool(getattr(actor, 'name', None) == getattr(target_actor, 'name', None) or nm == getattr(target_actor, 'name', None)),
                        'center': np.round(c, 3).tolist(),
                        'extents': np.round(ext, 3).tolist(),
                        'dist_to_target': round(dist, 3),
                    })
                # ensure target appears first
                nearby.sort(key=lambda x: (not x['is_target'], x['dist_to_target']))
            except Exception as e:
                log('scan objects failed:', repr(e))
        cam, img_file = (None, None)
        if include_image:
            cam, img_file = self._camera_capture_and_annotate(target_actor, goal_w)
        try:
            ev = self._safe_evaluate()
        except Exception:
            ev = {}
        out = {
            'ok': True,
            'instruction': self._current_instruction(),
            'env_id': self.args.env_id,
            'seed': int(self.args.seed),
            'task_spec': self.spec.name,
            'task_label': self.spec.task_label,
            'target': {
                'name': self._current_target_name(),
                'actor_name': getattr(target_actor, 'name', None),
                'center': np.round(target_center, 3).tolist(),
                'extents': np.round(target_ext, 3).tolist(),
                'dist_base_xy': round(float(np.linalg.norm((target_center - base_p)[:2])), 3),
            },
            'goal': {
                'kind': getattr(self.spec, 'goal_label', lambda: 'goal')(),
                'world_point': np.round(goal_w, 3).tolist() if goal_w is not None else None,
            },
            'robot': {
                'base_xyz': np.round(base_p, 3).tolist(),
                'yaw': round(yaw, 3),
                'tcp_xyz': np.round(tcp_p, 3).tolist(),
                'is_grasping_target': bool(self._is_grasping_entity(target_actor)),
            },
            'nearby_objects': nearby,
            'camera': cam,
            'image_file': img_file if include_image else None,
            'steps_used': self.elapsed_steps(),
            'steps_remaining': self.steps_remaining(),
            'evaluate_snapshot': ev,
            'notes': self.notes[-8:],
            'elapsed_steps': self.elapsed_steps(),
            'time_s': round(time.time() - t0, 1),
        }
        if getattr(self, 'is_composite', False):
            ci = self._composite_info()
            for k in ('num_subtasks', 'cur_task_idx', 'completed_items', 'success_length_estimate', 'current_instruction'):
                if k in ci:
                    out[k] = ci[k]
        self._last_scan = out
        log(f'scan_scene: target={out["target"]["name"]} center={out["target"]["center"]} '
            f'goal={out["goal"]["world_point"]} nearby={len(nearby)} img={img_file}')
        return out

    def tool_get_state(self, **_):
        out = self.tool_get_state_base() if hasattr(self, 'tool_get_state_base') else super().tool_get_state()
        try:
            out['notes'] = self.notes[-8:]
            out['recent_attempts'] = self.attempts[-5:]
            out['candidates'] = [{'id': c['id'], 'label': c['label'], 'feasible': c['feasible'],
                                  'pos': c['pos'], 'collisions': c['collisions'][:2]}
                                 for c in self.candidates.values()]
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------ #
    # default execution backend: verified ReKep pipeline
    #   observe -> approach (base + lift + base_front + pre-grasp)
    #   -> generate_constraints -> solve_stage(k) -> execute_stage(k)
    # RUA keeps exploration/preview/notes/diagnosis/recovery on top.
    # ------------------------------------------------------------------ #
    def _exec_backend(self):
        return getattr(self.args, 'exec_backend', 'rekep')

    def _invalidate_rekep_state(self, clear_observe_cache=False):
        self.meta = None
        self.bindings = None
        self.entities = None
        self.stage_fns = None
        self.solutions = {}
        self.executed_stages = set()
        self.subgoal_solver = None
        self.path_solver = None
        self.solver_cfg = None
        self.candidates = {}
        self._candidate_target = None
        self._candidate_center = None
        self._candidate_base_pos = None
        self._approach_target = None
        self._approach_ok = False
        self.approached = False
        if clear_observe_cache:
            try:
                self._observe_cache.pop(self.cur_subtask_key(), None)
            except Exception:
                pass

    def _maybe_demo_perturb(self, target_name, target_actor):
        """Demo-only hook: nudge the target sideways once and return a structured target_moved error.
        The RUA layer must then re-scan, re-approach, re-plan and recover (self-rescue)."""
        if not getattr(self.args, 'demo_perturbation', False) or self.perturbation_done:
            return None
        cur_idx = int(getattr(self.u, 'CUR_TASK_IDX', 0)) if getattr(self, 'is_composite', False) else 0
        perturb_idx = int(getattr(self.args, 'perturb_subtask', 1))
        if cur_idx != perturb_idx:
            return None
        delta = float(getattr(self.args, 'perturb_delta', 0.045))
        old_c, new_c = self._move_actor_sideways(target_actor, delta=delta)
        self.perturbation_done = True
        self._invalidate_rekep_state(clear_observe_cache=True)
        self._holding_target = None
        self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                              'error_code': 'target_moved', 'demo_perturbation': True,
                              'old_center': old_c, 'new_center': new_c})
        return {
            'ok': False, 'skill': 'pick_object', 'error_code': 'target_moved',
            'evidence': {'old_center': old_c, 'new_center': new_c,
                         'message': 'DEMO PERTURBATION: target was nudged after planning'},
            'hint': ('目标被碰移位。调用 scan_scene() 重新观察环境，然后重新 approach_object / '
                     'plan_grasp_candidates / pick_object。'),
        }

    def tool_approach_object(self, base_distance=0.15, **kwargs):
        if self._exec_backend() == 'direct':
            return self.tool_approach_object_direct(base_distance=base_distance, **kwargs)
        return self._tool_approach_object_rekep(base_distance=base_distance, **kwargs)

    def _tool_approach_object_rekep(self, base_distance=0.15, **_):
        t0 = time.time()
        # The verified ReKep pipeline path always used base_distance=0.15. Clamp larger values because a
        # farther stop leaves the Fetch arm at max reach on shelf items (seen in v27: Nivea grasp failed
        # after the agent tried 0.18). Smaller values are allowed down to 0.10.
        try:
            base_distance = float(np.clip(float(base_distance), 0.10, 0.15))
        except Exception:
            base_distance = 0.15
        target_name, target_actor = self._prepare_target_state()
        # 1) ReKep perception: segment target/goal and propose numbered keypoints.
        t_obs0 = time.time()
        obs = self.tool_observe()
        t_obs = time.time() - t_obs0
        if not obs.get('ok'):
            self._approach_ok = False
            self.approached = False
            self._approach_target = None
            self.attempts.append({'tool': 'approach_object', 'backend': 'rekep', 'ok': False,
                                  'target': target_name, 'error_code': 'rekep_observe_failed'})
            return {'ok': False, 'skill': 'approach_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'rekep_observe_failed',
                    'evidence': {'observe_error': obs.get('error')},
                    'hint': 'perception failed; call scan_scene()/safe_recover(refresh_planner), then retry approach_object()'}
        # 2) legacy verified approach: shelf origin -> rotate -> lift EE -> base front -> pre-grasp.
        t_app0 = time.time()
        ap = self.tool_approach(base_distance=float(base_distance))
        t_app = time.time() - t_app0
        if not ap.get('ok'):
            self._approach_ok = False
            self.approached = False
            self._approach_target = None
            self.attempts.append({'tool': 'approach_object', 'backend': 'rekep', 'ok': False,
                                  'target': target_name, 'error_code': 'approach_failed',
                                  'failed_at': ap.get('failed_at'), 'steps': ap.get('steps')})
            return {'ok': False, 'skill': 'approach_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'approach_failed',
                    'failed_at': ap.get('failed_at'), 'steps': ap.get('steps'),
                    'base_pos': ap.get('base_pos'), 'pre_grasp_reached': bool(ap.get('pre_grasp_reached')),
                    'evidence': {'steps': ap.get('steps'), 'error': ap.get('error'),
                                 'suggestions': ap.get('suggestions')},
                    'hint': 'approach failed; use safe_recover()/scan_scene() and retry; do not call pick_object yet',
                    'time_s': round(time.time() - t0, 1)}
        # 3) ReKep constraints for the current target/keypoints (cached when available).
        t_gen0 = time.time()
        gen = self.tool_generate_constraints()
        t_gen = time.time() - t_gen0
        if not gen.get('ok'):
            self._approach_ok = False
            self.approached = False
            self._approach_target = None
            self.attempts.append({'tool': 'approach_object', 'backend': 'rekep', 'ok': False,
                                  'target': target_name, 'error_code': 'rekep_constraints_failed'})
            return {'ok': False, 'skill': 'approach_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'rekep_constraints_failed',
                    'pre_grasp_reached': bool(ap.get('pre_grasp_reached')),
                    'base_pos': ap.get('base_pos'),
                    'evidence': {'constraints_error': gen.get('error'),
                                 'suggestion': gen.get('suggestion')},
                    'hint': 'constraint generation failed; retry approach_object() or call finish honestly',
                    'time_s': round(time.time() - t0, 1)}
        self._approach_target = target_name
        self._approach_ok = True
        self.approached = True
        self.candidates = {}
        self._candidate_target = None
        self._candidate_center = None
        self._candidate_base_pos = None
        self.attempts.append({'tool': 'approach_object', 'backend': 'rekep', 'ok': True,
                              'target': target_name, 'base_pos': ap.get('base_pos'),
                              'time_s': round(time.time() - t0, 1)})
        out = {
            'ok': True,
            'skill': 'approach_object',
            'backend': 'rekep',
            'target_name': target_name,
            'base_pos': ap.get('base_pos'),
            'tcp_pos': ap.get('tcp_pos'),
            'pre_grasp_reached': bool(ap.get('pre_grasp_reached')),
            'grasp_approach_dir': ap.get('grasp_approach_dir'),
            'grasp_pose_pos': ap.get('grasp_pose_pos'),
            'steps': ap.get('steps'),
            'num_keypoints': obs.get('num_keypoints'),
            'keypoints': obs.get('keypoints', [])[:8],
            'num_stages': gen.get('num_stages'),
            'grasp_keypoints': gen.get('grasp_keypoints'),
            'release_keypoints': gen.get('release_keypoints'),
            'constraint_files': gen.get('constraint_files'),
            'constraints_cached': bool(gen.get('cached')),
            'timings_s': {'observe': round(t_obs, 1), 'approach': round(t_app, 1),
                          'constraints': round(t_gen, 1)},
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
            'next': 'call plan_grasp_candidates() to preview the ReKep stage-1 grasp solution, then pick_object()',
        }
        log(f"approach_object[rekep]: ok=True target={target_name} base={out['base_pos']} "
            f"stages={out['num_stages']} time={out['time_s']} (obs={out['timings_s']['observe']} "
            f"app={out['timings_s']['approach']} gen={out['timings_s']['constraints']})")
        return out

    def tool_plan_grasp_candidates(self, include_yaw=True, max_candidates=6, **kwargs):
        if self._exec_backend() == 'direct':
            return self.tool_plan_grasp_candidates_direct(include_yaw=include_yaw,
                                                          max_candidates=max_candidates, **kwargs)
        return self._tool_plan_grasp_candidates_rekep(include_yaw=include_yaw,
                                                      max_candidates=max_candidates, **kwargs)

    def _tool_plan_grasp_candidates_rekep(self, include_yaw=True, max_candidates=6, **_):
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        if self.meta is None or self.stage_fns is None:
            return {'ok': False, 'skill': 'plan_grasp_candidates', 'backend': 'rekep',
                    'error_code': 'not_prepared',
                    'hint': 'call approach_object() first (it runs observe + approach + generate_constraints)'}
        if not self._approach_ok:
            return {'ok': False, 'skill': 'plan_grasp_candidates', 'backend': 'rekep',
                    'error_code': 'not_approached',
                    'hint': 'call approach_object() and make sure it returns ok=true'}
        num_stages = int(self.meta.get('num_stages') or 0)
        if num_stages < 1:
            return {'ok': False, 'skill': 'plan_grasp_candidates', 'backend': 'rekep',
                    'error_code': 'rekep_no_grasp_stage',
                    'hint': 'regenerate constraints via approach_object() or finish honestly'}
        # Compute (or reuse) the actual ReKep stage-1 grasp solution as the preview candidate.
        sol = self.tool_solve_stage(1)
        if not sol.get('ok'):
            self.attempts.append({'tool': 'plan_grasp_candidates', 'backend': 'rekep', 'ok': False,
                                  'target': target_name, 'error_code': 'rekep_solve_failed'})
            return {'ok': False, 'skill': 'plan_grasp_candidates', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'rekep_solve_failed',
                    'evidence': {'solve_error': sol.get('error')},
                    'hint': 'ReKep solve_stage(1) failed; use scan_scene()/safe_recover() or finish honestly',
                    'time_s': round(time.time() - t0, 1)}
        pose = self.solutions[1]
        center, ext = self._obb_info(target_actor)
        # Do NOT call extra mplib IK here: the legacy ReKep executor's deterministic sequence must stay
        # unchanged (solve_stage -> execute_stage). The solver's constraint violation is the preview check.
        c = {
            'id': 'c0',
            'label': 'rekep_stage1',
            'pose': pose,
            'pos': sol.get('sol_pos'),
            'quat_xyzw': sol.get('sol_quat_xyzw'),
            'feasible': True,
            'ik_ok': True,
            'ik_status': 'rekep_constraint_solved',
            'n_self': 0,
            'n_env': 0,
            'collisions': [],
            'subgoal_violation': sol.get('subgoal_violation'),
        }
        self.candidates = {'c0': c}
        self._candidate_target = target_name
        self._candidate_center = center
        try:
            self._candidate_base_pos = np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float).copy()
        except Exception:
            self._candidate_base_pos = None
        brief = {
            'id': 'c0', 'label': 'rekep_stage1', 'pos': c['pos'], 'quat_xyzw': c['quat_xyzw'],
            'feasible': True, 'ik_ok': c['ik_ok'], 'ik_status': c['ik_status'],
            'subgoal_violation': c['subgoal_violation'],
        }
        out = {
            'ok': True,
            'skill': 'plan_grasp_candidates',
            'backend': 'rekep',
            'target_name': target_name,
            'target_center': np.round(center, 3).tolist(),
            'target_extents': np.round(ext, 3).tolist(),
            'is_cylindrical': bool(is_mesh_cylindrical(target_actor)),
            'num_candidates': 1,
            'num_feasible': 1,
            'recommended_id': 'c0',
            'candidates': [brief],
            'num_stages': num_stages,
            'grasp_keypoints': self.meta.get('grasp_keypoints'),
            'release_keypoints': self.meta.get('release_keypoints'),
            'solver': {'stage': 1, 'attempts': sol.get('attempts'),
                       'subgoal_violation': sol.get('subgoal_violation'),
                       'solver_msg': sol.get('solver_msg'),
                       'solve_time_s': sol.get('solve_time_s')},
            'note': ('Preview of the verified ReKep stage-1 grasp solution computed from keypoint constraints. '
                     'pick_object() executes this exact solution with the verified ReKep mplib executor '
                     '(including lateral refinement and fallback).'),
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
        }
        self.attempts.append({'tool': 'plan_grasp_candidates', 'backend': 'rekep', 'ok': True,
                              'target': target_name, 'position': sol.get('sol_pos'),
                              'violation': sol.get('subgoal_violation'),
                              'time_s': out['time_s']})
        log(f"plan_grasp_candidates[rekep]: c0 pos={sol.get('sol_pos')} "
            f"violation={sol.get('subgoal_violation')} time={out['time_s']}")
        return out

    def tool_pick_object(self, candidate_id=None, object_name=None, **kwargs):
        if self._exec_backend() == 'direct':
            return self.tool_pick_object_direct(candidate_id=candidate_id, object_name=object_name, **kwargs)
        return self._tool_pick_object_rekep(candidate_id=candidate_id, object_name=object_name, **kwargs)

    def _tool_pick_object_rekep(self, candidate_id=None, object_name=None, **_):
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        pert = self._maybe_demo_perturb(target_name, target_actor)
        if pert is not None:
            pert['time_s'] = round(time.time() - t0, 1)
            return pert
        if self.meta is None or self.stage_fns is None:
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'not_approached',
                    'hint': 'call approach_object() first (observe + approach + ReKep constraints)'}
        if not self._approach_ok:
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'not_approached',
                    'hint': 'approach_object() must succeed before pick_object(); call it again if needed'}
        num_stages = int(self.meta.get('num_stages') or 0)
        if num_stages < 1:
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep',
                    'target_name': target_name, 'error_code': 'rekep_no_grasp_stage',
                    'hint': 'regenerate constraints via approach_object() or finish honestly'}
        # If plan_grasp_candidates() already solved stage 1, reuse that exact previewed solution.
        if 1 not in self.solutions:
            sol = self.tool_solve_stage(1)
            if not sol.get('ok'):
                self.attempts.append({'tool': 'pick_object', 'backend': 'rekep_stage1', 'ok': False,
                                      'target': target_name, 'error_code': 'rekep_solve_failed'})
                return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep',
                        'target_name': target_name, 'error_code': 'rekep_solve_failed',
                        'evidence': {'solve_error': sol.get('error')},
                        'hint': 'ReKep solve_stage(1) failed; rescan/recover or finish honestly',
                        'time_s': round(time.time() - t0, 1)}
        exe = self.tool_execute_stage(1)
        ok = bool(exe.get('ok')) and bool(exe.get('grasped_after_close'))
        if ok:
            self._holding_target = target_name
            self._rekep_used = True
        self._approach_ok = False
        self.approached = False
        self._approach_target = None
        self._candidate_target = None
        self.candidates = {}
        self.attempts.append({'tool': 'pick_object', 'backend': 'rekep_stage1', 'ok': ok,
                              'target': target_name,
                              'grasped_after_close': bool(exe.get('grasped_after_close')),
                              'lifted_ok': bool(exe.get('lifted_ok')),
                              'retracted_base': exe.get('retracted_base'),
                              'time_s': exe.get('time_s')})
        out = {
            'ok': ok,
            'skill': 'pick_object',
            'backend': 'rekep_stage1',
            'target_name': target_name,
            'requested_candidate_id': candidate_id,
            'grasped_after_close': bool(exe.get('grasped_after_close')),
            'lifted_ok': bool(exe.get('lifted_ok')),
            'retracted_base': exe.get('retracted_base'),
            'moved_to_solution': bool(exe.get('moved_to_solution')),
            'fallback_used': bool(exe.get('fallback_used')),
            'fallback_reason': exe.get('fallback_reason'),
            'executed_pos': exe.get('executed_pos'),
            'evidence': {k: exe.get(k) for k in (
                'ok', 'moved_to_solution', 'grasped_after_close', 'fallback_used', 'fallback_reason',
                'object_shift_after_failed_grasp', 'object_displaced', 'lifted_ok', 'retracted_base',
                'executed_pos', 'elapsed_steps') if k in exe},
            'time_s': exe.get('time_s'),
            'elapsed_steps': self.elapsed_steps(),
            'next': ('call place_at_goal() to execute the ReKep stage-2 release above the goal'
                     if ok else 'call verify()/scan_scene(); use safe_recover() if displaced, or finish honestly'),
            'error_code': None if ok else 'rekep_grasp_failed',
        }
        if not ok:
            out['hint'] = ('ReKep stage-1 did not hold the target. Read evidence (object_displaced / moved_to_solution); '
                           'do not repeat blindly. Re-scan, re-approach or recover, then retry; otherwise finish honestly.')
        log(f"pick_object[rekep]: ok={ok} target={target_name} grasped={exe.get('grasped_after_close')} "
            f"lifted={exe.get('lifted_ok')} retracted={exe.get('retracted_base')} time={out['time_s']}")
        return out

    def tool_place_at_goal(self, release_height=0.30, **kwargs):
        if self._exec_backend() == 'direct':
            return self.tool_place_at_goal_direct(release_height=release_height, **kwargs)
        return self._tool_place_at_goal_rekep(release_height=release_height, **kwargs)

    def _tool_place_at_goal_rekep(self, release_height=0.30, **_):
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        if self.meta is None or self.stage_fns is None:
            return {'ok': False, 'skill': 'place_at_goal', 'backend': 'rekep_stage2',
                    'target_name': target_name, 'error_code': 'not_prepared',
                    'hint': 'ReKep constraints are missing; call approach_object()/pick_object() first'}
        try:
            holding = bool(self._is_grasping_entity(target_actor))
        except Exception:
            holding = False
        if not holding:
            return {'ok': False, 'skill': 'place_at_goal', 'backend': 'rekep_stage2',
                    'target_name': target_name, 'error_code': 'not_holding_target',
                    'hint': 'pick_object() must hold the target before place_at_goal(); call verify()'}
        num_stages = int(self.meta.get('num_stages') or 0)
        if num_stages < 2:
            return {'ok': False, 'skill': 'place_at_goal', 'backend': 'rekep_stage2',
                    'target_name': target_name, 'error_code': 'rekep_no_release_stage',
                    'hint': 'constraints have no stage-2 release; regenerate via approach_object() or use safe_recover'}
        sol = self.tool_solve_stage(2)
        if not sol.get('ok'):
            self.attempts.append({'tool': 'place_at_goal', 'backend': 'rekep_stage2', 'ok': False,
                                  'target': target_name, 'error_code': 'rekep_solve_failed'})
            return {'ok': False, 'skill': 'place_at_goal', 'backend': 'rekep_stage2',
                    'target_name': target_name, 'error_code': 'rekep_solve_failed',
                    'evidence': {'solve_error': sol.get('error')},
                    'hint': 'ReKep solve_stage(2) failed; keep holding, verify(), retry or finish honestly',
                    'time_s': round(time.time() - t0, 1)}
        exe = self.tool_execute_stage(2)
        ok = bool(exe.get('ok'))
        if ok:
            self._holding_target = None
            self._rekep_used = False
            self._arm_needs_home = True
        self._approach_ok = False
        self.approached = False
        self._approach_target = None
        self.attempts.append({'tool': 'place_at_goal', 'backend': 'rekep_stage2', 'ok': ok,
                              'target': target_name, 'goal_dist_xy': exe.get('goal_dist_xy'),
                              'time_s': exe.get('time_s')})
        out = {
            'ok': ok,
            'skill': 'place_at_goal',
            'backend': 'rekep_stage2',
            'target_name': target_name,
            'reached_release_pose': bool(exe.get('moved_to_solution')),
            'release_pos': exe.get('executed_pos'),
            'goal_target': exe.get('goal_target'),
            'product_pos': exe.get('product_pos'),
            'goal_dist_xy': exe.get('goal_dist_xy'),
            'xy_dist_to_basket_target': exe.get('xy_dist_to_basket_target'),
            'release_idle_steps': exe.get('release_idle_steps'),
            'evidence': {k: exe.get(k) for k in (
                'ok', 'moved_to_solution', 'goal_dist_xy', 'xy_dist_to_basket_target', 'goal_target',
                'product_pos', 'executed_pos', 'release_idle_steps', 'error', 'elapsed_steps') if k in exe},
            'time_s': exe.get('time_s'),
            'elapsed_steps': self.elapsed_steps(),
            'next': 'call verify() to check success and advance to the next sub-task',
            'error_code': None if ok else 'rekep_place_failed',
        }
        if not ok:
            out['hint'] = ('ReKep stage-2 move failed; gripper was kept closed. Read evidence, call verify()/safe_recover(), '
                           'then retry place_at_goal() or finish honestly.')
        log(f"place_at_goal[rekep]: ok={ok} target={target_name} goal_dist_xy={exe.get('goal_dist_xy')} "
            f"time={out['time_s']}")
        return out

    def tool_approach_object_direct(self, base_distance=0.15, **_):
        """Direct-backend approach: the verified legacy geometry sequence (shelf-origin base -> rotate ->
        lift EE -> optional base-front -> pre-grasp) with the fixed failure gates:
          * lift_ee failing no longer lets a stale TCP drag the base into <0.78 m of the target;
          * pre-grasp uses the fast dry-run planner (screw first, RRT with n_init_qpos=20) instead of
            5 x n_init_qpos=400 static_manipulation retries;
          * ok is TRUE only if the pre-grasp pose was actually reached.
        No ReKep/VLM/DINOv2 calls are made on this path."""
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        try:
            base_distance = float(np.clip(float(base_distance), 0.10, 0.15))
        except Exception:
            base_distance = 0.15
        stow_info = None
        try:
            stow_info = self._stow_arm()
            log('approach: stow_arm ->', stow_info)
        except Exception as e:
            log('approach: stow_arm exception', repr(e))
        try:
            ap = self.tool_approach(base_distance=base_distance)
        except Exception as e:
            ap = {'ok': False, 'failed_at': 'approach_exception', 'error': repr(e), 'steps': {}}
        ok = bool(ap.get('ok')) and bool(ap.get('pre_grasp_reached'))
        self._approach_target = target_name if ok else None
        self._approach_ok = ok
        self.approached = ok
        nfeas, ntot = 0, 0
        if ok:
            try:
                cs, _, _, _ = self._make_grasp_candidates(target_actor, include_yaw=True, max_candidates=6)
                nfeas = int(sum(1 for x in cs if x['feasible']))
                ntot = int(len(cs))
            except Exception as e:
                log('approach post-check candidates failed:', repr(e))
        try:
            base_now = np.round(np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float), 3).tolist()
        except Exception:
            base_now = ap.get('base_pos')
        out = {
            'ok': ok,
            'skill': 'approach_object',
            'backend': 'direct',
            'target_name': target_name,
            'base_pos': base_now,
            'tcp_pos': ap.get('tcp_pos'),
            'pre_grasp_reached': bool(ap.get('pre_grasp_reached')),
            'grasp_approach_dir': ap.get('grasp_approach_dir'),
            'grasp_pose_pos': ap.get('grasp_pose_pos'),
            'steps': ap.get('steps'),
            'stow_arm': stow_info,
            'lift_ee_trials': ap.get('lift_ee_trials'),
            'failed_at': None if ok else (ap.get('failed_at') or 'pre_grasp_not_reached'),
            'error_code': None if ok else 'approach_failed',
            'feasible_candidates_from_base': nfeas,
            'total_candidates_checked': ntot,
            'evidence': {k: ap.get(k) for k in ('steps', 'lift_ee_trials', 'error') if ap.get(k) is not None},
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
            'hint': ('approach ok (pre-grasp reached); call plan_grasp_candidates() then pick_object()'
                     if (ok and nfeas > 0) else
                     ('approach reached pre-grasp but 0 grasp candidates are feasible from this base; do NOT move_base_forward '
                      'with an extended arm: call safe_recover(retract_arm) then approach_object() again (or scan_scene).'
                      if ok else
                      'approach failed before reaching pre-grasp; do not call pick_object. Read steps/evidence, '
                      'call safe_recover(retract_arm or refresh_planner) / scan_scene and retry once, or finish honestly.')),
        }
        self.attempts.append({'tool': 'approach_object', 'ok': ok, 'target': target_name,
                              'base_pos': out['base_pos'], 'time_s': out['time_s'],
                              'failed_at': out['failed_at']})
        log(f"approach_object[direct]: ok={ok} target={target_name} base={out['base_pos']} "
            f"pre_grasp={out['pre_grasp_reached']} feasible={nfeas}/{ntot} time={out['time_s']}")
        return out

    def tool_plan_grasp_candidates_direct(self, include_yaw=True, max_candidates=6, **_):
        """Generate grasp candidates and pre-check IK + collisions without moving."""
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        cands, center, ext, cyl = self._make_grasp_candidates(
            target_actor, include_yaw=bool(include_yaw), max_candidates=int(max_candidates))
        self.candidates = {c['id']: c for c in cands}
        self._candidate_target = target_name
        self._candidate_center = center
        try:
            self._candidate_base_pos = np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float).copy()
        except Exception:
            self._candidate_base_pos = None
        feasible = [c for c in cands if c['feasible']]
        brief = []
        for c in cands:
            brief.append({
                'id': c['id'], 'label': c['label'], 'pos': c['pos'],
                'quat_xyzw': c['quat_xyzw'],
                'feasible': c['feasible'], 'ik_ok': c['ik_ok'], 'ik_status': c['ik_status'],
                'n_self': c['n_self'], 'n_env': c['n_env'], 'collisions': c['collisions'][:3],
            })
        out = {
            'ok': True,
            'skill': 'plan_grasp_candidates',
            'target_name': target_name,
            'target_center': np.round(center, 3).tolist(),
            'target_extents': np.round(ext, 3).tolist(),
            'is_cylindrical': bool(cyl),
            'num_candidates': len(brief),
            'num_feasible': len(feasible),
            'recommended_id': feasible[0]['id'] if feasible else None,
            'candidates': brief,
            'approach_ok': bool(self._approach_ok and self._approach_target == target_name),
            'note': ('Feasible candidates are collision-free/IK-reachable under the current base pose (accurate when '
                     'approach reached pre-grasp). pick_object() also dry-run preflights the chosen candidate with the '
                     'mplib planner before moving. Choose a feasible id; if none feasible, move base/recover or rescan.'
                     if (self._approach_ok and self._approach_target == target_name) else
                     'WARNING: approach_object() has not reached pre-grasp; IK-feasible candidates may be false positives. '
                     'Call approach_object() first.'),
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
        }
        self.attempts.append({'tool': 'plan_grasp_candidates', 'ok': True, 'target': target_name,
                              'num_feasible': len(feasible), 'num_total': len(brief), 'time_s': out['time_s']})
        log(f'plan_grasp_candidates: {len(feasible)}/{len(brief)} feasible'
            + (f' recommended={out["recommended_id"]}' if out['recommended_id'] else ''))
        return out

    def tool_check_pose(self, candidate_id=None, **_):
        target_name, target_actor = self._prepare_target_state()
        if candidate_id is None or candidate_id not in self.candidates:
            return {'ok': False, 'error_code': 'unknown_candidate',
                    'error': f'candidate_id must be one of {list(self.candidates.keys())}',
                    'hint': 'call plan_grasp_candidates() first'}
        c = self.candidates[candidate_id]
        res = self._check_pose_impl(c['pose'], target_actor)
        return {
            'ok': True, 'candidate_id': candidate_id, 'label': c['label'],
            'feasible': bool(res.get('feasible')), 'ik_ok': bool(res.get('ik_ok')),
            'ik_status': res.get('status'), 'n_self': res.get('n_self', 0), 'n_env': res.get('n_env', 0),
            'collisions': res.get('collisions', [])[:5], 'pos': c['pos'],
        }

    # ------------------------------------------------------------------ #
    # tools: safe skills
    # ------------------------------------------------------------------ #
    def _rekep_pick_fallback(self, target_name):
        """Fallback to the verified ReKep constraint + solver + mplib pipeline for grasp.

        This is the same execution backend that succeeded on the 4-item composite task in the
        ReKep pipeline; the RUA layer keeps exploration/preview/notes/recovery on top.
        """
        log('pick_object direct failed -> falling back to ReKep pipeline for', target_name)
        obs = self.tool_observe()
        if not obs.get('ok'):
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep_fallback',
                    'error_code': 'rekep_observe_failed', 'evidence': {'observe_error': obs.get('error')}}
        gen = self.tool_generate_constraints()
        if not gen.get('ok'):
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep_fallback',
                    'error_code': 'rekep_constraints_failed', 'evidence': {'constraints_error': gen.get('error')}}
        sol = self.tool_solve_stage(1)
        if not sol.get('ok'):
            return {'ok': False, 'skill': 'pick_object', 'backend': 'rekep_fallback',
                    'error_code': 'rekep_solve_failed', 'evidence': {'solve_error': sol.get('error')}}
        exe = self.tool_execute_stage(1)
        ok = bool(exe.get('ok'))
        if ok:
            self._holding_target = target_name
            self._rekep_used = True
        self._approach_ok = False
        self.approached = False
        self.attempts.append({'tool': 'pick_object', 'backend': 'rekep_fallback', 'ok': ok, 'target': target_name})
        return {
            'ok': ok,
            'skill': 'pick_object',
            'backend': 'rekep_fallback',
            'target_name': target_name,
            'grasped_after_close': bool(exe.get('grasped_after_close')),
            'fallback_used': bool(exe.get('fallback_used')),
            'moved_to_solution': bool(exe.get('moved_to_solution')),
            'evidence': {k: exe.get(k) for k in ('ok', 'grasped_after_close', 'fallback_used', 'fallback_reason',
                                                  'moved_to_solution', 'executed_pos', 'elapsed_steps')},
            'time_s': exe.get('time_s'),
            'elapsed_steps': self.elapsed_steps(),
            'next': 'call place_at_goal() to release above the goal' if ok else 'call verify()/recover() or try a different candidate',
            'error_code': None if ok else 'rekep_pick_failed',
        }

    def tool_pick_object_direct(self, candidate_id=None, object_name=None, **_):
        """Safe pick skill: requires approach_object ok; dry-run preflights pre-grasp + grasp with the same
        mplib planner (no motion), then executes the cached trajectory in one bounded attempt."""
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        if not self._approach_ok or self._approach_target != target_name:
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'not_approached',
                    'hint': 'call approach_object() first and only pick if approach_object.ok == true'}
        # ---- optional demo perturbation hook (clearly labeled) ----
        if getattr(self.args, 'demo_perturbation', False) and (not self.perturbation_done):
            cur_idx = int(getattr(self.u, 'CUR_TASK_IDX', 0)) if getattr(self, 'is_composite', False) else 0
            perturb_idx = int(getattr(self.args, 'perturb_subtask', 1))
            if cur_idx == perturb_idx:
                delta = float(getattr(self.args, 'perturb_delta', 0.045))
                old_c, new_c = self._move_actor_sideways(target_actor, delta=delta)
                self.perturbation_done = True
                self.candidates = {}
                self._candidate_center = None
                self._approach_ok = False
                self.approached = False
                self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                      'error_code': 'target_moved', 'demo_perturbation': True,
                                      'old_center': old_c, 'new_center': new_c})
                return {
                    'ok': False, 'skill': 'pick_object', 'error_code': 'target_moved',
                    'evidence': {'old_center': old_c, 'new_center': new_c,
                                 'message': 'DEMO PERTURBATION: target was nudged after planning'},
                    'hint': ('目标被碰移位。调用 scan_scene() 重新观察环境，然后重新 approach_object / '
                             'plan_grasp_candidates / pick_object。'),
                    'time_s': round(time.time() - t0, 1),
                }
        if (not self.candidates) or self._candidate_target != target_name:
            if getattr(self.args, 'rekep_fallback', False):
                return self._rekep_pick_fallback(target_name)
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'no_candidate',
                    'hint': 'call plan_grasp_candidates() first and choose a feasible candidate_id'}
        # candidates were validated for the base pose at plan time; make sure the base has not moved since
        if self._candidate_base_pos is not None:
            try:
                bp = np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float)
                if float(np.linalg.norm((bp - self._candidate_base_pos)[:2])) > 0.08:
                    self.candidates = {}
                    return {'ok': False, 'skill': 'pick_object', 'error_code': 'stale_candidates',
                            'evidence': {'planned_base': np.round(self._candidate_base_pos, 3).tolist(),
                                         'current_base': np.round(bp, 3).tolist()},
                            'hint': 'base moved after planning; call scan_scene(), plan_grasp_candidates(), then pick_object()'}
            except Exception:
                pass
        if candidate_id is None:
            feasible = [c for c in self.candidates.values() if c['feasible']]
            if feasible:
                c = feasible[0]
            else:
                return {'ok': False, 'skill': 'pick_object', 'error_code': 'no_candidate',
                        'hint': 'call plan_grasp_candidates() and choose a feasible candidate_id'}
        else:
            c = self.candidates.get(candidate_id)
            if c is None:
                return {'ok': False, 'skill': 'pick_object', 'error_code': 'unknown_candidate',
                        'error': f'unknown candidate_id {candidate_id!r}; call plan_grasp_candidates() again'}
        # stale target-position check
        cur_center, _ = self._obb_info(target_actor)
        if self._candidate_center is not None:
            moved = float(np.linalg.norm(cur_center - np.asarray(self._candidate_center, dtype=float)))
            if moved > 0.025:
                self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                      'error_code': 'target_moved', 'move_m': round(moved, 3)})
                return {'ok': False, 'skill': 'pick_object', 'error_code': 'target_moved',
                        'evidence': {'distance_moved_m': round(moved, 3),
                                     'scanned_center': np.round(self._candidate_center, 3).tolist(),
                                     'current_center': np.round(cur_center, 3).tolist()},
                        'hint': 'target moved since planning; call scan_scene() and plan_grasp_candidates() again'}
        if not c.get('feasible', False):
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'candidate_infeasible',
                    'evidence': {'candidate_id': c['id'], 'label': c['label'],
                                 'collisions': c.get('collisions', []), 'ik_status': c.get('ik_status')},
                    'hint': 'choose another feasible candidate from plan_grasp_candidates()'}
        # open gripper before approaching
        try:
            self.planner.open_gripper()
        except Exception:
            pass
        self.planner.planner.update_from_simulation()
        # ---- dry-run preflight (same mplib planner, NO env.step yet): pre-grasp pose first ----
        pre_pose = c['pose'] * sapien.Pose(p=[0.0, 0.0, -0.10])
        pre_ok, plan_pre = self._preflight_or_legacy_move(
            pre_pose, f'pick pre {c["id"]} {c["label"]}',
            fast_kw=dict(n_init_qpos=30, planning_time=1.5, max_goals=3), legacy_tries=1, legacy_n=100)
        if not pre_ok:
            self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                  'candidate_id': c['id'], 'error_code': 'preflight_failed',
                                  'stage': 'pre_grasp'})
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'preflight_failed',
                    'evidence': {'stage': 'pre_grasp', 'candidate_id': c['id'], 'label': c['label'],
                                 'screw_status': plan_pre.get('screw_status'),
                                 'pose_status': plan_pre.get('pose_status'), 'plan_s': plan_pre.get('plan_s'),
                                 'legacy_fallback': plan_pre.get('legacy_fallback')},
                    'hint': 'pre-grasp pose rejected by both the fast planner and the legacy fallback; '
                            'choose another feasible candidate or re-approach / rescans'}
        # plan the grasp from the now-reached pre-grasp state
        moved, plan_grasp = self._preflight_or_legacy_move(
            c['pose'], f'pick {c["id"]} {c["label"]}',
            fast_kw=dict(n_init_qpos=30, planning_time=1.5, max_goals=3), legacy_tries=2, legacy_n=120)
        if not moved:
            self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                  'candidate_id': c['id'], 'error_code': 'ik_infeasible'})
            if getattr(self.args, 'rekep_fallback', False):
                fb = self._rekep_pick_fallback(target_name)
                fb.setdefault('direct_evidence', {'candidate_id': c['id'], 'label': c['label'], 'pos': c['pos']})
                return fb
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'ik_infeasible',
                    'evidence': {'candidate_id': c['id'], 'label': c['label'], 'pos': c['pos'],
                                 'plan': {k: plan_grasp.get(k) for k in ('method', 'status', 'plan_s', 'n_steps')}},
                    'hint': 'motion planning failed for this candidate; try another feasible candidate or recover/retract'}
        # close gripper & check
        self.planner.close_gripper()
        grasped = bool(self._is_grasping_entity(target_actor))
        checked_idle = False
        if not grasped:
            try:
                self.planner.idle_steps(t=5)
            except Exception:
                pass
            checked_idle = True
            grasped = bool(self._is_grasping_entity(target_actor))
        if not grasped:
            shift = None
            try:
                new_c, _ = self._obb_info(target_actor)
                shift = round(float(np.linalg.norm(new_c - np.asarray(c['pos'], dtype=float))), 3)
            except Exception:
                pass
            self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                  'candidate_id': c['id'], 'error_code': 'grasp_failed', 'shift': shift})
            if getattr(self.args, 'rekep_fallback', False):
                fb = self._rekep_pick_fallback(target_name)
                fb.setdefault('direct_evidence', {'candidate_id': c['id'], 'label': c['label'],
                                                   'grasped_after_close': False, 'object_shift_m': shift})
                return fb
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'grasp_failed',
                    'evidence': {'candidate_id': c['id'], 'label': c['label'], 'moved_to_pose': True,
                                 'grasped_after_close': False, 'checked_after_idle': checked_idle,
                                 'object_shift_m': shift},
                    'hint': 'gripper closed but did not hold target; try another candidate (e.g. different z_mode/yaw) or rescans'}
        # attach object to planner, lift, retract
        attached = False
        try:
            kw = {'name': get_fcl_object_name(target_actor),
                  'art_name': 'scene-0_ds_fetch_basket_1',
                  'link_id': self.planner.planner.move_group_link_id}
            self.planner.planner.planning_world.attach_object(**kw)
            self.planner.planner.update_from_simulation()
            attached = True
            if kw['name'] not in self._attached_names:
                self._attached_names.append(kw['name'])
        except Exception as e:
            log('attach failed:', repr(e))
        lifted = False
        p_exec = np.asarray(c['pose'].p, dtype=float)
        q_exec = np.asarray(c['pose'].q, dtype=float)
        # verified legacy pull direction: +6 cm along the grasp pose local x (pulls the object out of the
        # shelf row without pushing it into the shelf board above); world-z lift is the fallback.
        # local frame: z = approaching (toward shelf), x = ortho = +world-z (up) for a horizontal grasp.
        # 1) pull straight back out of the shelf (local -z) — reduces arm extension and is the easiest
        #    screw move for tall/high-shelf items (Fanta 2L at z~1.6m failed the old up-only lift);
        # 2) old verified up lift (local +x = +z), then world-z (same direction as backup).
        lift_candidates = [
            ('local_z-0.08', c['pose'] * sapien.Pose(p=[0.0, 0.0, -0.08])),
            ('local_x+0.06', c['pose'] * sapien.Pose(p=[0.06, 0.0, 0.0])),
            ('world_z+0.06', sapien.Pose(p=(p_exec + np.array([0.0, 0.0, 0.06])).tolist(), q=q_exec.tolist())),
        ]
        lift_trials = []
        for lname, lift_pose in lift_candidates:
            # Fast path: cached IK target qpos + smooth joint-space via (collision-checked on samples).
            jv = None
            try:
                jv = self._joint_via_move_to_pose_cached(
                    lift_pose, label=f'pick lift {lname} joint_via',
                    cache_key=('pick_lift', str(target_name)), check_collision=True, max_steps=14,
                    ignore_env_names=list(getattr(self, '_attached_names', []) or []))
            except Exception as e:
                log('pick lift joint_via exception:', repr(e))
            if jv and jv.get('ok'):
                lift_trials.append({'cand': lname, 'ok': True, 'method': 'joint_via',
                                    'status': 'Success', 'plan_s': jv.get('plan_s'),
                                    'joint_via': {k: jv.get(k) for k in ('ok', 'status', 'time_s', 'steps', 'cache_hit', 'ik_cache_hit')}})
                lifted = True
                break
            fm_lift = self._fast_move_to_pose(lift_pose, label=f'pick lift {lname}',
                                               n_init_qpos=20, planning_time=2.0, tries=1, max_goals=3)
            lift_trials.append({'cand': lname, 'ok': bool(fm_lift.get('ok')),
                                'method': fm_lift.get('method'), 'status': fm_lift.get('status'),
                                'plan_s': fm_lift.get('plan_s'),
                                'joint_via': {k: jv.get(k) for k in ('ok', 'status', 'time_s', 'cache_hit', 'ik_cache_hit')} if jv else None})
            if fm_lift.get('ok'):
                lifted = True
                break
        if not lifted:
            # bounded legacy planner fallback for the two preferred directions
            for lname, lift_pose in lift_candidates[:2]:
                log(f'pick lift {lname} fast failed -> legacy static_manipulation fallback (tries=1, n_init_qpos=100)')
                try:
                    self.planner.planner.update_from_simulation()
                    r_leg = self._call_retry('pick lift legacy ' + lname, self.planner.static_manipulation, lift_pose,
                                             tries=1, n_init_qpos=100, disable_lift_joint=False)
                    ok_leg = self._res_ok(r_leg)
                except Exception as e:
                    log('pick lift legacy raised', repr(e))
                    ok_leg = False
                lift_trials.append({'cand': lname + '_legacy', 'ok': bool(ok_leg),
                                    'method': 'legacy_static_manipulation',
                                    'status': 'Success' if ok_leg else 'failed'})
                if ok_leg:
                    lifted = True
                    break
        if not lifted:
            # Grasp was detected but lifting failed -> do not pretend success; release safely, pull the arm
            # back out of the shelf (so the next stow/approach starts from a clean state) and report evidence.
            log('pick_object lift failed -> releasing gripper, retracting base and reporting lift_failed')
            try:
                self.planner.open_gripper()
            except Exception:
                pass
            try:
                self._detach_attached()
            except Exception:
                pass
            retracted_after_fail = False
            try:
                self.planner.planner.update_from_simulation()
                r_back = self._call_retry('pick fail retract base', self.planner.move_forward_delta, delta=-0.30, tries=1)
                retracted_after_fail = self._res_ok(r_back)
                self.planner.planner.update_from_simulation()
            except Exception as e:
                log('pick fail retract base raised', repr(e))
            self._holding_target = None
            self._approach_ok = False
            self.approached = False
            self.attempts.append({'tool': 'pick_object', 'ok': False, 'target': target_name,
                                  'candidate_id': c['id'], 'error_code': 'lift_failed'})
            if getattr(self.args, 'rekep_fallback', False):
                fb = self._rekep_pick_fallback(target_name)
                fb.setdefault('direct_evidence', {'candidate_id': c['id'], 'label': c['label'],
                                                   'grasped_after_close': True, 'lifted_ok': False})
                return fb
            return {'ok': False, 'skill': 'pick_object', 'error_code': 'lift_failed',
                    'evidence': {'candidate_id': c['id'], 'label': c['label'], 'lifted_ok': False,
                                 'retracted_after_fail': bool(retracted_after_fail),
                                 'lift_trials': lift_trials}}
        retracted = False
        try:
            r = self._call_retry('pick retract base', self.planner.move_forward_delta, delta=-0.35, tries=1)
            retracted = self._res_ok(r)
            self.planner.planner.update_from_simulation()
        except Exception:
            retracted = False
        self._holding_target = target_name
        self._approach_ok = False
        self.approached = False
        self.attempts.append({'tool': 'pick_object', 'ok': True, 'target': target_name,
                              'candidate_id': c['id'], 'label': c['label'], 'time_s': round(time.time() - t0, 1)})
        out = {
            'ok': True,
            'skill': 'pick_object',
            'target_name': target_name,
            'candidate_id': c['id'],
            'label': c['label'],
            'moved_to_pose': True,
            'grasped_after_close': True,
            'checked_after_idle': checked_idle,
            'attached_to_planner': attached,
            'lifted_ok': lifted,
            'lift_trials': lift_trials,
            'retracted_base': retracted,
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
            'next': 'call place_at_goal() to move the held object above the goal and release it',
        }
        log('pick_object:', {k: out[k] for k in ('ok', 'target_name', 'candidate_id', 'label', 'lifted_ok', 'retracted_base', 'time_s')})
        return out

    def tool_place_at_goal_direct(self, release_height=0.30, **_):
        """Safe place skill: move held object above goal, release, measure drop distance."""
        t0 = time.time()
        target_name, target_actor = self._prepare_target_state()
        if not bool(self._is_grasping_entity(target_actor)):
            return {'ok': False, 'skill': 'place_at_goal', 'error_code': 'not_holding_target',
                    'hint': 'pick_object() must succeed first; call verify() to inspect state'}
        if getattr(self, '_rekep_used', False) and self.stage_fns is not None and self.meta is not None and int(self.meta.get('num_stages') or 0) >= 2:
            sol = self.tool_solve_stage(2)
            if not sol.get('ok'):
                return {'ok': False, 'skill': 'place_at_goal', 'backend': 'rekep_stage2',
                        'error_code': 'rekep_solve_failed', 'evidence': {'solve_error': sol.get('error')}}
            exe = self.tool_execute_stage(2)
            ok = bool(exe.get('ok'))
            self._holding_target = None
            self._rekep_used = False
            self._arm_needs_home = True
            self._approach_ok = False
            self.approached = False
            self.attempts.append({'tool': 'place_at_goal', 'backend': 'rekep_stage2', 'ok': ok, 'target': target_name})
            return {'ok': ok, 'skill': 'place_at_goal', 'backend': 'rekep_stage2', 'target_name': target_name,
                    'goal_dist_xy': exe.get('goal_dist_xy'), 'release_pos': exe.get('executed_pos'),
                    'evidence': {k: exe.get(k) for k in ('ok', 'goal_dist_xy', 'xy_dist_to_basket_target', 'elapsed_steps', 'time_s')},
                    'time_s': exe.get('time_s'), 'elapsed_steps': self.elapsed_steps(),
                    'next': 'call verify() to check success / advance to next subtask',
                    'error_code': None if ok else 'rekep_place_failed'}
        goal_w = None
        try:
            goal_w = self._goal_world_point()
            if goal_w is not None:
                goal_w = np.asarray(goal_w, dtype=float)
        except Exception:
            goal_w = None
        if goal_w is None:
            return {'ok': False, 'skill': 'place_at_goal', 'error_code': 'no_goal_point'}
        cur_q = np.asarray(self.u.agent.tcp.pose.sp.q, dtype=float)
        # orientation candidates: prefer fixed top-down release poses (same as the verified original
        # ReKep release orientation ~[0.707,0.08,0.695,-0.09]); this also leaves the arm in a safe tucked
        # pose for the next subtask's approach. Keep current orientation as fallback.
        q_opts = []
        for qn, closing in (('down_x', np.array([1.0, 0.0, 0.0])), ('down_y', np.array([0.0, 1.0, 0.0]))):
            try:
                pose_tmp = self.u.agent.build_grasp_pose(np.array([0.0, 0.0, -1.0]), closing, goal_w + np.array([0.0, 0.0, 0.30]))
                q_opts.append((qn, np.asarray(pose_tmp.q, dtype=float)))
            except Exception as e:
                log('build place orientation failed:', qn, repr(e))
        q_opts.append(('current', cur_q))
        heights = []
        for h in [float(release_height), 0.22, 0.15, 0.10]:
            if h not in heights:
                heights.append(h)
        moved_pose = None
        tried = []
        # dry-run preflight every (orientation, height) release candidate first; execute the first feasible one
        for qname, q in q_opts:
            for h in heights:
                p = goal_w + np.array([0.0, 0.0, h], dtype=float)
                pose = sapien.Pose(p=p.tolist(), q=np.asarray(q, dtype=float).tolist())
                plan_pl = self._plan_pose_fast(pose, n_init_qpos=25, planning_time=1.5, max_goals=3)
                entry = {'orientation': qname, 'height': h, 'pos': np.round(p, 3).tolist(),
                         'preflight': bool(plan_pl.get('ok')), 'plan_method': plan_pl.get('method'),
                         'plan_s': plan_pl.get('plan_s'), 'reached': False}
                if plan_pl.get('ok'):
                    ok = self._execute_plan_traj(plan_pl.get('traj'), label=f'place release[{qname}] h={h:.2f}')
                    entry['reached'] = bool(ok)
                    if ok:
                        moved_pose = pose
                        tried.append(entry)
                        break
                tried.append(entry)
            if moved_pose is not None:
                break
        if moved_pose is None:
            # bounded legacy fallback on the two primary top-down release candidates
            for fp in ('primary_h30', 'primary_h22'):
                pose = None
                try:
                    q_for = q_opts[0][1] if q_opts else cur_q
                    h_for = heights[0] if fp == 'primary_h30' else (heights[1] if len(heights) > 1 else heights[0])
                    p = goal_w + np.array([0.0, 0.0, float(h_for)], dtype=float)
                    pose = sapien.Pose(p=p.tolist(), q=np.asarray(q_for, dtype=float).tolist())
                    self.planner.planner.update_from_simulation()
                    r_leg = self._call_retry('place legacy', self.planner.static_manipulation, pose,
                                             tries=1, n_init_qpos=100, disable_lift_joint=False)
                    ok_leg = self._res_ok(r_leg)
                except Exception as e:
                    log('place legacy fallback raised:', repr(e))
                    ok_leg = False
                tried.append({'orientation': 'legacy_primary', 'height': float(h_for),
                              'pos': np.round(pose.p, 3).tolist() if pose is not None else None,
                              'preflight': None, 'method': 'legacy_static_manipulation', 'reached': bool(ok_leg)})
                if ok_leg:
                    moved_pose = pose
                    break
        if moved_pose is None:
            self.attempts.append({'tool': 'place_at_goal', 'ok': False, 'target': target_name,
                                  'error_code': 'place_unreachable', 'tried': tried})
            return {'ok': False, 'skill': 'place_at_goal', 'error_code': 'place_unreachable',
                    'evidence': {'tried': tried, 'goal_world': np.round(goal_w, 3).tolist()},
                    'hint': 'release pose unreachable with current/downward orientations; call verify(), retract/approach, or try safe_recover(home_arm/retract_arm) then place again'}
        # open gripper and settle
        self.planner.open_gripper()
        try:
            detached = self._detach_attached()
        except Exception:
            detached = []
        waits = []
        pp = None
        for k in range(6):
            try:
                self.planner.idle_steps(t=5)
            except Exception:
                pass
            try:
                pp = np.asarray(target_actor.pose.sp.p, dtype=float)
            except Exception:
                pp = None
            dist_xy = None
            if pp is not None:
                dist_xy = round(float(np.linalg.norm((pp - goal_w)[:2])), 3)
            waits.append({'idle_steps': (k + 1) * 5,
                          'product_pos': np.round(pp, 3).tolist() if pp is not None else None,
                          'goal_dist_xy': dist_xy,
                          'is_grasping': bool(self._is_grasping_entity(target_actor))})
            # adaptive settle: product inside goal & robot static
            try:
                static = self._robot_is_static()
            except Exception:
                static = False
            if pp is not None and dist_xy is not None:
                dz = float(pp[2] - goal_w[2])
                if dist_xy <= 0.10 and dz <= 0.06 and static and k >= 1:
                    break
        self._holding_target = None
        self._arm_needs_home = True
        self._approach_ok = False
        self.approached = False
        self.attempts.append({'tool': 'place_at_goal', 'ok': True, 'target': target_name,
                              'time_s': round(time.time() - t0, 1), 'goal_dist_xy': waits[-1]['goal_dist_xy']})
        out = {
            'ok': True,
            'skill': 'place_at_goal',
            'target_name': target_name,
            'reached_release_pose': True,
            'release_pos': np.round(np.asarray(moved_pose.p, dtype=float), 3).tolist(),
            'detached_from_planner': detached,
            'release_trace': waits,
            'goal_target': np.round(goal_w, 3).tolist(),
            'product_pos': waits[-1]['product_pos'],
            'goal_dist_xy': waits[-1]['goal_dist_xy'],
            'time_s': round(time.time() - t0, 1),
            'elapsed_steps': self.elapsed_steps(),
            'next': 'call verify() to check success / advance to the next sub-task',
        }
        log('place_at_goal:', {k: out[k] for k in ('ok', 'target_name', 'release_pos', 'goal_dist_xy', 'time_s')})
        return out

    def tool_safe_recover(self, action='retract_arm', delta=0.15, steps=10, **_):
        """Small bounded recovery primitive."""
        allowed = ['open_gripper', 'close_gripper', 'move_base_forward', 'retract_arm', 'home_arm', 'idle', 'refresh_planner']
        if action not in allowed:
            return {'ok': False, 'error_code': 'bad_action', 'allowed': allowed}
        res = self.tool_recover(action=action, delta=delta, steps=steps)
        # reset approach state for motion-changing recoveries
        if action in ('move_base_forward', 'retract_arm', 'home_arm'):
            self._approach_ok = False
            self.approached = False
            self._approach_target = None
        return {'ok': bool(res.get('ok')), 'skill': 'safe_recover', 'action': action,
                'evidence': {k: res.get(k) for k in ('base_pos', 'tcp_pos', 'elapsed_steps', 'error', 'ok')}}

    def tool_write_notes(self, text='', key=None, **_):
        text = str(text or '').strip()
        if not text:
            return {'ok': False, 'error': 'empty note'}
        entry = (f'[{key}] ' if key else '') + text
        self.notes.append(entry)
        self._write_notes_file()
        return {'ok': True, 'notes_count': len(self.notes), 'saved_to': self.notes_path}

    def tool_verify(self, **_):
        try:
            self._prepare_target_state()
        except Exception:
            pass
        out = super().tool_verify()
        try:
            out['notes'] = self.notes[-8:]
            out['recent_attempts'] = self.attempts[-6:]
        except Exception:
            pass
        # when subtask switched, ensure state resets cleanly for next target
        try:
            self._prepare_target_state()
        except Exception:
            pass
        return out

    # keep old tool_get_state method accessible under an alias (avoid infinite recursion)
    def tool_get_state_base(self, **_):
        return GenericRUAToolbox.tool_get_state(self)

    # finish stays inherited
