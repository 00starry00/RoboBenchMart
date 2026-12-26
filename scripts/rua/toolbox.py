"""Generic RUA tool primitives (task-agnostic, driven by TaskSpec).

Tools:
  get_state, observe, generate_constraints, approach, solve_stage, execute_stage,
  verify, navigate_to, turn, drive, recover, finish

Design notes:
  * task-agnostic: all "shelf/basket/product/door" semantics come from TaskSpec selectors
  * observe / generate_constraints are split into prepare (main thread, env) /
    compute (thread-safe: DINOv2, VLM HTTP) / finalize (main thread) so the
    runtime can overlap them with approach
  * per-subtask caches for observe + constraints, adaptive release settle,
    optional PathSolver skip, generic verify/state, release safety guard,
    waypoint/fold-back motion fallbacks.
"""
import os
import re
import sys
import time
import json
import glob
import base64
import threading

import cv2
import numpy as np
import torch
import mplib

# Optional Vulkan ICD fallback. Set VK_ICD_FILENAMES explicitly when needed.
if not os.environ.get('VK_ICD_FILENAMES'):
    for _cand in ('/etc/vulkan/icd.d/nvidia_icd.json',):
        if os.path.exists(_cand):
            os.environ['VK_ICD_FILENAMES'] = _cand
            break
os.environ.setdefault('MS_ASSET_DIR', os.path.expanduser('~/.maniskill'))
os.environ.setdefault('TORCH_HOME', os.path.expanduser('~/.torch'))
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
for _p in (_REPO_ROOT, _REKEP_ROOT, _SCRIPTS_DIR):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import sapien
import gymnasium as gym
from dsynth.envs import *
from dsynth.robots import *
try:
    from extra_composite_envs import *  # optional non-official composite envs
except Exception as _e:
    print('[RUA] extra_composite_envs not loaded:', repr(_e))

from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver
from dsynth.planning.utils import get_fcl_object_name, is_mesh_cylindrical
from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb, get_actor_obb)
from mani_skill.utils.wrappers.record import RecordEpisode

import subgoal_solver as subgoal_mod
from path_solver import PathSolver
from subgoal_solver import SubgoalSolver
from utils import load_functions_from_txt
from rekep_full_keypoint_proposal import KeypointProposer

from .common import (log, to_py, json_default, DummyIK, sp_pos_quat_xyzw,
                     pose_from_xyz_xyzw, call_chat_completions)
from .task_specs import resolve_task_spec, _pose_matrix as _mat_from_pose, _pose_p as _p_from_pose


class GenericRUAToolbox:
    def __init__(self, args, run_dir):
        np.random.seed(int(args.seed) % (2 ** 31 - 1))
        torch.manual_seed(int(args.seed) % (2 ** 31 - 1))
        self.args = args
        self.run_dir = run_dir
        _qroot = getattr(args, 'query_root', None) or os.path.join(_REPO_ROOT, 'outputs', 'rua_query')
        self.base_qdir = args.query_dir or os.path.join(_qroot, f'{args.env_id}_seed{args.seed}{args.query_suffix}')
        self.qdir = self.base_qdir
        os.makedirs(self.qdir, exist_ok=True)
        os.makedirs(run_dir, exist_ok=True)
        self.step_budget = int(args.step_budget)

        self.spec = None
        self.meta = None
        self.bindings = None
        self.entities = None
        self.target_actor = None
        self.target_actor_name = None
        self.stage_fns = None
        self.solutions = {}
        self.executed_stages = set()
        self.subgoal_solver = None
        self.path_solver = None
        self.solver_cfg = None
        self.grasp_pose = None
        self.grasp_center = None
        self.approaching = None
        self.approached = False
        self.grasp_cache = {}
        self._attached_names = []
        self.finished_info = None
        self.video_name = None
        # generic caches / counters
        self._observe_cache = {}
        self._constraints_cache = {}
        self.cache_hits = {'observe': 0, 'constraints': 0}
        self.epoch = 0
        self._planned_target_actor_name = None
        self._proposer = None
        self._proposer_lock = threading.Lock()
        self._state_lock = threading.RLock()

        log('creating env', args.env_id, 'seed', args.seed, 'robot_init_pose_seed', args.robot_init_pose_seed)
        self.env = gym.make(
            args.env_id, robot_uids='ds_fetch_basket',
            config_dir_path=args.scene_dir,
            num_envs=1, control_mode='pd_joint_pos',
            obs_mode='rgb+depth+segmentation',
            render_mode='rgb_array',
            viewer_camera_configs={'shader_pack': 'default'},
            human_render_camera_configs={'shader_pack': 'default'},
            parallel_in_single_scene=False)
        if args.save_video:
            os.makedirs(args.video_dir, exist_ok=True)
            self.video_name = time.strftime('rua_%Y%m%d_%H%M%S') + f'_seed{args.seed}'
            self.env = RecordEpisode(
                self.env, output_dir=args.video_dir, trajectory_name=self.video_name,
                save_video=True, source_type='Policy',
                source_desc='RUA (generic runtime + tool harness)',
                video_fps=30, record_reward=False, save_on_reset=False)
            log('RecordEpisode ->', os.path.join(args.video_dir, self.video_name))
        reset_options = {'reconfigure': True}
        if args.robot_init_pose_seed is not None:
            reset_options['robot_init_pose_seed'] = args.robot_init_pose_seed
        obs, info = self.env.reset(seed=args.seed, options=reset_options)
        self.obs = obs
        self.info = info
        self.u = self.env.unwrapped
        self.is_composite = bool(getattr(self.u, 'num_subtasks', None)) and hasattr(self.u, 'CUR_TASK_IDX')
        self.spec = resolve_task_spec(self.u)
        self.target_product_name = self._current_target_name()
        log('env reset done | spec:', self.spec.name, '| language:', self.u.language_instructions,
            '| target:', self.target_product_name,
            '| composite:', self.is_composite,
            ('| subtasks: %d' % int(self.u.num_subtasks)) if self.is_composite else '')

        self.planner = FetchMotionPlanningSapienSolver(
            self.env, debug=False, vis=False, base_pose=self.u.agent.robot.pose,
            visualize_target_grasp_pose=False, print_env_info=False,
            disable_actors_collision=False, verbose=False)
        self._home_tcp_pose = None
        try:
            tp = self.u.agent.tcp.pose.sp
            self._home_tcp_pose = (np.asarray(tp.p, dtype=float).copy(), np.asarray(tp.q, dtype=float).copy())
        except Exception as e:
            log('home tcp pose record failed:', repr(e))
        # Cached arm/torso home joint configuration (base joints are always kept at their current values
        # by the joint-space via executor).  Used by stow_arm to avoid 16-waypoint Cartesian servo.
        self._home_qpos = None
        try:
            self._home_qpos = np.asarray(self.u.agent.robot.get_qpos()[0].detach().cpu().numpy(), dtype=float).copy()
        except Exception as e:
            log('home qpos record failed:', repr(e))
        self._joint_qpos_cache = {}
        self._joint_traj_cache = {}
        self._joint_via_stats = {'cache_hit': 0, 'cache_miss': 0, 'ok': 0, 'fail': 0}
        log('planner ready')

    # ------------------------------------------------------------------ #
    # spec / state helpers
    # ------------------------------------------------------------------ #
    def _sync_spec(self):
        new_spec = resolve_task_spec(self.u)
        old_cls = getattr(self.spec, 'env_class_name', None) if self.spec is not None else None
        changed = (old_cls != getattr(new_spec, 'env_class_name', None)) or \
                  (self.spec is None) or (self.spec.name != new_spec.name) or \
                  (getattr(self.spec, 'close', False) != getattr(new_spec, 'close', False))
        self.spec = new_spec
        try:
            self.target_product_name = self._current_target_name()
        except Exception:
            pass
        return changed

    def _current_instruction(self):
        try:
            return self.u.language_instructions[0]
        except Exception:
            return ''

    def _current_target_name(self):
        if self.spec is not None:
            try:
                nm = self.spec.target_name(self.u)
                if nm is not None:
                    return nm
            except Exception:
                pass
        try:
            names = list(self.u.target_product_names.values())
            if names:
                return names[0]
        except Exception:
            pass
        return getattr(self, 'target_product_name', None)

    def cur_subtask_key(self):
        idx = int(self.u.CUR_TASK_IDX) if getattr(self, 'is_composite', False) else 0
        return (idx, self.spec.name, bool(getattr(self.spec, 'close', False)),
                self._current_target_name(), self._current_instruction())

    def _composite_info(self):
        if not getattr(self, 'is_composite', False):
            return {}
        u = self.u
        try:
            n = int(u.num_subtasks)
            idx = int(u.CUR_TASK_IDX)
        except Exception:
            n, idx = None, None
        return {
            'composite': True,
            'num_subtasks': n,
            'cur_task_idx': idx,
            'completed_items': list(getattr(u, 'target_items_names', []) or []),
            'current_instruction': u.language_instructions[0] if getattr(u, 'language_instructions', None) else '',
            'target_product_name': self._current_target_name(),
            'success_length_estimate': (idx / n) if (n and idx is not None) else None,
        }

    def _stale_meta_error(self):
        if self.meta is None:
            return None
        cur = self._current_target_name()
        mt = self.meta.get('target_product_name')
        if cur is not None and mt is not None and cur != mt:
            return (f'target changed to {cur!r} (subtask switch); the current keypoints/constraints belong to '
                    f'{mt!r}. Call observe() and generate_constraints() again for the new target before acting.')
        return None

    def elapsed_steps(self):
        try:
            return int(self.u._elapsed_steps[0].item())
        except Exception:
            try:
                return int(self.u.get_info()['elapsed_steps'][0].item())
            except Exception:
                return -1

    def steps_remaining(self):
        return max(0, self.step_budget - max(0, self.elapsed_steps()))

    def _fresh_obs(self):
        try:
            o = self.u.get_obs()
            if isinstance(o, dict) and 'sensor_data' in o:
                return o
        except Exception as e:
            log('get_obs failed:', repr(e))
        return self.obs

    def _is_grasping_entity(self, ent):
        if type(ent).__name__ == 'Actor':
            try:
                return bool(self.u.agent.is_grasping(ent).any().item())
            except Exception:
                return False
        return False

    @staticmethod
    def _res_ok(res):
        return not (isinstance(res, int) and res == -1)

    def _entity_matrix(self, ent):
        return _mat_from_pose(ent.pose)

    def _robot_is_static(self, thresh=0.2):
        try:
            r = self.u.agent.is_static(thresh)
            if hasattr(r, 'detach'):
                r = r.detach().cpu().numpy()
            return bool(np.asarray(r).all())
        except Exception:
            return False

    def _safe_evaluate(self):
        try:
            ev = self.u.evaluate()
            return {k: bool(np.asarray(to_py(v)).any()) if not isinstance(v, (int, float)) else bool(v)
                    for k, v in ev.items()}
        except Exception:
            return {}

    def _call_retry(self, name, fn, *args, tries=5, **kwargs):
        planner = self.planner
        last = -1
        for attempt in range(tries):
            try:
                res = fn(*args, **kwargs)
            except Exception as e:
                log(f'  {name} attempt {attempt + 1} raised {e!r}')
                res = -1
            if self._res_ok(res):
                if attempt > 0:
                    log(f'  {name} ok on attempt {attempt + 1}')
                return res
            last = res
            log(f'  {name} attempt {attempt + 1}/{tries} FAILED, retrying...')
            try:
                planner.planner.update_from_simulation()
            except Exception:
                pass
            time.sleep(0.5)
        return last

    def _plan_pose_fast(self, pose, n_init_qpos=8, planning_time=1.5, max_goals=3):
        """Dry-run the mplib sequence used by static_manipulation WITHOUT stepping the env.

        1) fast linear screw plan;
        2) if that fails: bounded IK sampling (n_init_qpos random CLIK restarts) -> keep the 2 closest
           IK solutions -> plan_qpos with ONE goal per RRT call (planning_time bound).

The original plan_pose passed ALL n_init_qpos IK solutions (up to 400) to OMPL, so a failed
        plan could take 10-47 s.  Here IK cost stays small and RRT is bounded.  Returns a dict with
        ok/method/status/traj/plan_s; the caller can execute the cached trajectory or report a typed
        preflight failure without moving the robot.
        """
        planner = self.planner
        mp = planner.planner
        try:
            mp.update_from_simulation()
        except Exception:
            pass
        qpos = self.u.agent.robot.get_qpos()[0].detach().cpu().numpy()
        goal = mplib.Pose(p=np.asarray(pose.p, dtype=float).tolist(),
                          q=np.asarray(pose.q, dtype=float).tolist())
        # same mask semantics as FetchMotionPlanningSapienFetcher.static_manipulation(disable_lift_joint=False)
        only = [True, True, True, False] + [False] * 11
        masked = ~np.array(only)
        t0 = time.time()
        out = {'ok': False, 'method': None, 'status': None, 'traj': None,
               'n_init_qpos': int(n_init_qpos), 'planning_time': float(planning_time),
               'max_goals': int(max_goals)}
        # mplib plan_screw is numerically singular for very small rotation angles (theta ~ 1e-3 rad):
        # the screw Jacobian blows up and even a 2 cm translation fails.  Snap a near-identical goal
        # orientation to the current TCP orientation for the screw attempt (orientation error < 0.02 rad).
        goal_screw = goal
        try:
            cur_sp = self.u.agent.tcp.pose.sp
            cq = np.asarray(cur_sp.q, dtype=float)
            gq = np.asarray(goal.q, dtype=float)
            cq = cq / (np.linalg.norm(cq) + 1e-12)
            gq = gq / (np.linalg.norm(gq) + 1e-12)
            ang = float(2.0 * np.arccos(min(1.0, abs(float(np.dot(cq, gq))))))
            out['rot_to_goal_rad'] = round(ang, 4)
            if ang < 0.02:
                goal_screw = mplib.Pose(p=np.asarray(goal.p, dtype=float).tolist(), q=cq.tolist())
                out['screw_snapped_orientation'] = True
        except Exception:
            pass
        try:
            r = mp.plan_screw(goal_screw, qpos, time_step=self.u.control_timestep, masked_joints=masked)
            st = r.get('status') if isinstance(r, dict) else str(r)
            out['screw_status'] = str(st)
            if st == 'Success':
                out.update({'ok': True, 'method': 'screw', 'status': 'Success', 'traj': r})
                try:
                    out['n_steps'] = int(np.asarray(r.get('position')).shape[0])
                except Exception:
                    pass
                out['plan_s'] = round(time.time() - t0, 2)
                try:
                    mp.update_from_simulation()
                except Exception:
                    pass
                return out
        except Exception as e:
            out['screw_status'] = 'EXC:' + repr(e)[:120]
        t1 = time.time()
        try:
            cur = np.clip(qpos, mp.joint_limits[:, 0], mp.joint_limits[:, 1])
            try:
                cur = mp.pad_move_group_qpos(cur)
            except Exception:
                pass
            try:
                goal_base = mp._transform_goal_to_wrt_base(goal)
            except Exception:
                goal_base = goal
            status, qgoals = mp.IK(goal_base, cur, mask=only, n_init_qpos=int(n_init_qpos), verbose=False)
            out['ik_status'] = str(status)
            if status == 'Success' and qgoals is not None:
                glist = list(qgoals) if isinstance(qgoals, (list, tuple)) else [qgoals]
                try:
                    midx = np.asarray(mp.move_group_joint_indices)
                except Exception:
                    midx = np.arange(cur.shape[0])

                def _jd(q):
                    qa = np.asarray(q, dtype=float)
                    return float(np.linalg.norm(qa[midx] - cur[midx]))

                glist = sorted(glist, key=_jd)
                out['ik_n_solutions'] = len(glist)
                for qi, qg in enumerate(glist[:max(1, int(max_goals))]):
                    try:
                        rr = mp.plan_qpos([np.asarray(qg, dtype=float)], cur,
                                          time_step=self.u.control_timestep,
                                          planning_time=float(planning_time), fix_joint_limits=True,
                                          fixed_joint_indices=[0, 1, 2], simplify=True, verbose=False)
                    except Exception as e:
                        out['pose_error'] = repr(e)[:120]
                        continue
                    st2 = rr.get('status') if isinstance(rr, dict) else str(rr)
                    out['pose_status'] = str(st2)
                    if st2 == 'Success':
                        out.update({'ok': True, 'method': 'rrt', 'status': 'Success', 'traj': rr,
                                    'ik_goal_used': int(qi)})
                        try:
                            out['n_steps'] = int(np.asarray(rr.get('position')).shape[0])
                        except Exception:
                            pass
                        break
        except Exception as e:
            out['pose_status'] = 'EXC:' + repr(e)[:120]
        out['rrt_s'] = round(time.time() - t1, 2)
        out['plan_s'] = round(time.time() - t0, 2)
        if not out['ok']:
            out['status'] = out.get('pose_status') or out.get('ik_status') or out.get('screw_status')
        # IK/plan_qpos mutate the planning-world robot qpos; always restore it from the simulator so
        # any following legacy plan_screw/plan_pose call starts from the true state.
        try:
            mp.update_from_simulation()
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------ #
    # Joint-space via + trajectory cache (stow_arm / lift EE fast path)
    # ------------------------------------------------------------------ #
    def _base_pose_key(self):
        try:
            sp = self.u.agent.base_link.pose.sp
            p = np.asarray(sp.p, dtype=float)
            M = np.asarray(sp.to_transformation_matrix(), dtype=float)
            yaw = float(np.arctan2(M[1, 0], M[0, 0]))
            return (round(float(p[0]), 2), round(float(p[1]), 2), round(yaw, 2))
        except Exception:
            return (0.0, 0.0, 0.0)

    @staticmethod
    def _collision_messages(cols):
        return [str(c).replace('\n', ' ')[:240] for c in (cols or [])]

    def _joint_via_collisions(self, q_full, ignore_env_names=None):
        """Check self / environment collisions for a full robot qpos (no motion)."""
        mp = self.planner.planner
        ignore = [str(x) for x in (ignore_env_names or []) if x]

        def keep(cols):
            out = []
            for s in self._collision_messages(cols):
                if any(n and n in s for n in ignore):
                    continue
                out.append(s)
            return out

        try:
            sc = keep(mp.check_for_self_collision(np.asarray(q_full, dtype=float).copy()))
        except Exception:
            sc = []
        try:
            ec = keep(mp.check_for_env_collision(np.asarray(q_full, dtype=float).copy()))
        except Exception:
            ec = []
        return sc, ec

    def _solve_ik_target_qpos(self, pose, n_init_qpos=16, ignore_env_names=None):
        """Return the closest collision-free full qpos for a target TCP pose (IK only, no RRT)."""
        mp = self.planner.planner
        try:
            mp.update_from_simulation()
        except Exception:
            pass
        try:
            cur = np.asarray(self.u.agent.robot.get_qpos()[0].detach().cpu().numpy(), dtype=float)
            cur_pad = np.asarray(mp.pad_move_group_qpos(cur.copy()), dtype=float)
        except Exception as e:
            log('joint_via IK: current qpos failed:', repr(e))
            return None
        goal = mplib.Pose(p=np.asarray(pose.p, dtype=float).tolist(),
                          q=np.asarray(pose.q, dtype=float).tolist())
        try:
            goal_base = mp._transform_goal_to_wrt_base(goal)
        except Exception:
            goal_base = goal
        mask = np.zeros(len(cur_pad), dtype=bool)
        mask[:min(3, len(cur_pad))] = True  # freeze base joints in IK
        try:
            status, qs = mp.IK(goal_base, cur_pad, mask=mask, n_init_qpos=int(n_init_qpos), verbose=False)
        except Exception as e:
            log('joint_via IK exception:', repr(e))
            try:
                mp.update_from_simulation()
            except Exception:
                pass
            return None
        if str(status) != 'Success' or qs is None:
            try:
                mp.update_from_simulation()
            except Exception:
                pass
            return None
        qlist = list(qs) if isinstance(qs, (list, tuple)) else [qs]
        move_idx = np.asarray(mp.move_group_joint_indices, dtype=int)
        best, best_d = None, 1e9
        for q in qlist[:16]:
            try:
                qpad = np.asarray(mp.pad_move_group_qpos(np.asarray(q, dtype=float).copy()), dtype=float)
            except Exception:
                qpad = np.asarray(q, dtype=float).copy()
            if qpad.shape != cur_pad.shape:
                continue
            sc, ec = self._joint_via_collisions(qpad, ignore_env_names=ignore_env_names)
            if sc or ec:
                continue
            d = float(np.linalg.norm(qpad[move_idx] - cur_pad[move_idx]))
            if d < best_d:
                best, best_d = qpad, d
        try:
            mp.update_from_simulation()
        except Exception:
            pass
        return best

    def _joint_via_move_to_qpos(self, q_target_full, label='joint_via', check_collision=True,
                                max_steps=18, ignore_env_names=None):
        """Execute a smooth joint-space via to a full target qpos (base joints stay fixed).

        This is a deterministic, planning-free move used for stow_arm (cached home qpos) and lift EE
        (cached IK target qpos).  Trajectories and target qpos are cached by rounded joint/pose keys;
        collision validation is done on interpolated samples before any env.step.
        """
        t0 = time.time()
        out = {'ok': False, 'method': 'joint_via', 'steps': 0, 'cache_hit': False, 'time_s': 0.0}
        try:
            mp = self.planner.planner
            try:
                mp.update_from_simulation()
            except Exception:
                pass
            q0 = np.asarray(self.u.agent.robot.get_qpos()[0].detach().cpu().numpy(), dtype=float)
            q1 = np.asarray(q_target_full, dtype=float).copy()
            if q0.shape != q1.shape or len(q0) != 15:
                out['status'] = f'qpos_shape_mismatch:{q0.shape}/{q1.shape}'
                return out
            move_idx = np.asarray(mp.move_group_joint_indices, dtype=int)
            q0_m = q0[move_idx].copy()
            q1_m = q1[move_idx].copy()
            q1_m[:3] = q0_m[:3]  # never move the base in joint via
            try:
                lim = np.asarray(mp.joint_limits, dtype=float)
                q1_m = np.clip(q1_m, lim[move_idx, 0] + 1e-4, lim[move_idx, 1] - 1e-4)
            except Exception:
                pass
            dmax = float(np.max(np.abs(q1_m[3:] - q0_m[3:])))
            if dmax < 0.015:
                out.update({'ok': True, 'status': 'already_at_target', 'plan_s': round(time.time() - t0, 2)})
                return out
            tkey = ('traj', tuple(np.round(q0_m[3:], 2).tolist()), tuple(np.round(q1_m[3:], 2).tolist()))
            traj = self._joint_traj_cache.get(tkey)
            if traj is not None:
                out['cache_hit'] = True
                self._joint_via_stats['cache_hit'] += 1
            else:
                self._joint_via_stats['cache_miss'] += 1
                if check_collision:
                    for alpha in (0.2, 0.4, 0.6, 0.8, 1.0):
                        qs_full = q0.copy()
                        qs_full[move_idx] = q0_m + alpha * (q1_m - q0_m)
                        sc, ec = self._joint_via_collisions(qs_full, ignore_env_names=ignore_env_names)
                        if sc or ec:
                            log(f'joint_via[{label}] collision check failed at alpha={alpha}: self={sc[:2]} env={ec[:2]}')
                            out['status'] = 'collision'
                            out['collisions'] = (sc + ec)[:4]
                            out['time_s'] = round(time.time() - t0, 2)
                            self._joint_via_stats['fail'] += 1
                            return out
                n = int(np.clip(np.ceil(dmax / 0.12) + 6, 8, max(8, int(max_steps))))
                us = np.linspace(0.0, 1.0, n + 1)[1:]
                smooth = 0.5 - 0.5 * np.cos(np.pi * us)
                pos = np.stack([q0_m + s * (q1_m - q0_m) for s in smooth], axis=0)
                dt = float(getattr(self.u, 'control_timestep', 0.1) or 0.1)
                traj = {'status': 'Success', 'position': pos, 'velocity': np.zeros_like(pos),
                        'time': np.arange(1, len(pos) + 1, dtype=float) * dt,
                        'duration': float(len(pos)) * dt}
                if len(self._joint_traj_cache) > 48:
                    self._joint_traj_cache.clear()
                self._joint_traj_cache[tkey] = traj
            res = self.planner.follow_forward_path_w_refinement(traj, refine=True)
            try:
                mp.update_from_simulation()
            except Exception:
                pass
            ok = bool(self._res_ok(res))
            out.update({'ok': ok, 'status': 'Success' if ok else 'exec_failed',
                        'steps': int(len(traj['position'])), 'plan_s': round(time.time() - t0, 2),
                        'executed_steps': int(self.planner.elapsed_steps)})
            if ok:
                self._joint_via_stats['ok'] += 1
            else:
                self._joint_via_stats['fail'] += 1
            log(f'joint_via[{label}] ok={ok} steps={len(traj["position"])} cache={out["cache_hit"]} time={out["plan_s"]}s')
            return out
        except Exception as e:
            out['status'] = 'EXC:' + repr(e)
            out['time_s'] = round(time.time() - t0, 2)
            self._joint_via_stats['fail'] += 1
            log(f'joint_via[{label}] exception:', repr(e))
            return out

    def _joint_via_move_to_pose_cached(self, pose, label='', cache_key=None, check_collision=True,
                                       max_steps=18, ignore_env_names=None):
        """IK-cache + joint-space via to a TCP pose; returns ok=False so caller can fall back."""
        t0 = time.time()
        try:
            key = (str(cache_key or label), self._base_pose_key(),
                   tuple(np.round(np.asarray(pose.p, dtype=float), 3).tolist()),
                   tuple(np.round(np.asarray(pose.q, dtype=float), 3).tolist()))
            qtarget = self._joint_qpos_cache.get(key)
            hit = qtarget is not None
            if not hit:
                qtarget = self._solve_ik_target_qpos(pose, n_init_qpos=16, ignore_env_names=ignore_env_names)
                if qtarget is None:
                    log(f'joint_via[{label}] IK failed -> fallback')
                    return {'ok': False, 'method': 'joint_via', 'status': 'ik_failed',
                            'time_s': round(time.time() - t0, 2)}
                if len(self._joint_qpos_cache) > 96:
                    self._joint_qpos_cache.clear()
                self._joint_qpos_cache[key] = qtarget.copy()
            res = self._joint_via_move_to_qpos(qtarget, label=label, check_collision=check_collision,
                                               max_steps=max_steps, ignore_env_names=ignore_env_names)
            res['ik_cache_hit'] = bool(hit)
            res['time_s'] = round(time.time() - t0, 2)
            return res
        except Exception as e:
            log(f'joint_via[{label}] pose exception:', repr(e))
            return {'ok': False, 'method': 'joint_via', 'status': 'EXC:' + repr(e),
                    'time_s': round(time.time() - t0, 2)}

    def _execute_plan_traj(self, traj, label=''):
        """Execute a trajectory dict returned by _plan_pose_fast with the same follower as static_manipulation."""
        if traj is None:
            return False
        try:
            planner = self.planner
            res = planner.follow_forward_path_w_refinement(traj, refine=True)
            planner.planner.update_from_simulation()
            if label:
                log(f'{label}: executed cached plan')
            return self._res_ok(res)
        except Exception as e:
            log(f'execute cached plan failed ({label}):', repr(e))
            return False

    def _fast_move_to_pose(self, pose, label='', n_init_qpos=8, planning_time=1.5, tries=1, max_goals=3):
        """Preflight (dry-run) + execute a pose with a bounded number of attempts; no hidden retries."""
        out = {'ok': False, 'executed': False, 'method': None, 'status': 'not_planned'}
        for attempt in range(max(1, int(tries))):
            plan = self._plan_pose_fast(pose, n_init_qpos=n_init_qpos, planning_time=planning_time,
                                        max_goals=max_goals)
            out = dict(plan)
            out['attempts'] = attempt + 1
            if plan.get('ok'):
                out['executed'] = bool(self._execute_plan_traj(plan.get('traj'), label=label))
                out['ok'] = out['executed']
                return out
        return out

    def _waypoint_move_to_pose(self, pose, label='', max_steps=16, init_frac=0.35, min_frac=0.05,
                               n_init_qpos=10, planning_time=1.0):
        """Chunked screw-servo: move toward `pose` in small interpolated Cartesian steps; each small step is
        dry-run preflighted (plan_screw first) and executed only if the planner accepts it.  This is the cheap
        robust alternative to long RRT searches for near-target moves (pre-grasp / grasp / lift / release).
        Returns {'ok', 'steps', 'time_s', 'remaining_m'}."""
        t0 = time.time()
        info = {'ok': False, 'steps': [], 'time_s': 0.0}
        try:
            target_p = np.asarray(pose.p, dtype=float)
            target_q = np.asarray(pose.q, dtype=float)
            frac = float(init_frac)
            for k in range(int(max_steps)):
                cur = self.u.agent.tcp.pose.sp
                p0 = np.asarray(cur.p, dtype=float)
                q0 = np.asarray(cur.q, dtype=float)
                dpos = float(np.linalg.norm(target_p - p0))
                dq = abs(float(np.dot(q0 / (np.linalg.norm(q0) + 1e-12),
                                       target_q / (np.linalg.norm(target_q) + 1e-12))))
                dq = min(1.0, dq)
                ang = float(2.0 * np.arccos(dq))
                if dpos < 0.02 and ang < 0.12:
                    info['ok'] = True
                    break
                f = min(frac, 0.12 / max(dpos, 1e-6), 0.35 / max(ang, 1e-6))
                f = float(np.clip(f, min_frac, 1.0))
                wp = self._slerp_pose(p0, q0, target_p, target_q, f)
                plan = self._plan_pose_fast(wp, n_init_qpos=n_init_qpos, planning_time=planning_time, max_goals=1)
                if not plan.get('ok'):
                    frac = frac * 0.5
                    info['steps'].append({'k': k, 'frac': round(f, 3), 'ok': False, 'status': plan.get('status')})
                    if frac < min_frac:
                        break
                    continue
                ok = bool(self._execute_plan_traj(plan.get('traj'), label=f'{label} wp{k}'))
                info['steps'].append({'k': k, 'frac': round(f, 3), 'ok': ok, 'method': plan.get('method'),
                                      'plan_s': plan.get('plan_s')})
                if not ok:
                    break
                frac = min(0.5, frac * 1.3)
            if not info['ok']:
                try:
                    cur = self.u.agent.tcp.pose.sp
                    info['remaining_m'] = round(float(np.linalg.norm(target_p - np.asarray(cur.p, dtype=float))), 3)
                except Exception:
                    pass
        except Exception as e:
            info['error'] = repr(e)
        info['time_s'] = round(time.time() - t0, 2)
        return info

    def _slerp_pose(self, p0, q0, p1, q1, alpha):
        from scipy.spatial.transform import Rotation as Rot
        p = (1.0 - alpha) * np.asarray(p0, dtype=float) + alpha * np.asarray(p1, dtype=float)
        q0 = np.asarray(q0, dtype=float)
        q1 = np.asarray(q1, dtype=float)
        # SAPIEN/mplib quaternions are wxyz; scipy Rotation wants xyzw (bug fix: old code passed wxyz directly)
        q0x = np.array([q0[1], q0[2], q0[3], q0[0]], dtype=float)
        q1x = np.array([q1[1], q1[2], q1[3], q1[0]], dtype=float)
        if float(np.dot(q0x, q1x)) < 0:
            q1x = -q1x
        r0 = Rot.from_quat(q0x)
        r1 = Rot.from_quat(q1x)
        qx = (r0 * Rot.from_rotvec(alpha * (r1 * r0.inv()).as_rotvec())).as_quat()
        qw = np.array([qx[3], qx[0], qx[1], qx[2]], dtype=float)
        return sapien.Pose(p=p.tolist(), q=qw.tolist())

    def _move_to_pose(self, target_pose, label, tries=3, n_init_qpos=200, disable_lift_joint=False,
                      allow_orientation_fallback=False):
        """Direct static_manipulation, with generic fallbacks:
        1) (optional) keep the current EE orientation while moving to the target position
        2) waypoint interpolation (position lerp + orientation slerp) to reduce IK jumps."""
        res = self._call_retry(label, self.planner.static_manipulation, target_pose, tries=tries,
                               n_init_qpos=n_init_qpos, disable_lift_joint=disable_lift_joint)
        if self._res_ok(res):
            return res, False, None
        try:
            cur = self.u.agent.tcp.pose.sp
            p0 = np.asarray(cur.p, dtype=float)
            q0 = np.asarray(cur.q, dtype=float)
            p1 = np.asarray(target_pose.p, dtype=float)
            q1 = np.asarray(target_pose.q, dtype=float)
            alt = None
            if allow_orientation_fallback:
                alt = sapien.Pose(p=p1.tolist(), q=q0.tolist())
                log(f'  {label}: direct plan failed; trying solved position with current EE orientation')
                r = self._call_retry(f'{label} (keep current orientation)', self.planner.static_manipulation, alt,
                                     tries=tries, n_init_qpos=n_init_qpos, disable_lift_joint=disable_lift_joint)
                if self._res_ok(r):
                    try:
                        self.planner.planner.update_from_simulation()
                    except Exception:
                        pass
                    return r, True, None
                # fold the arm back toward the robot along the current approach axis, then retry
                try:
                    cur_sp = self.u.agent.tcp.pose.sp
                    fold = cur_sp * sapien.Pose(p=[0.0, 0.0, -0.25])
                    log(f'  {label}: trying fold-back (pull EE back 0.25 m along approach axis)')
                    rf = self._call_retry(f'{label} fold-back', self.planner.static_manipulation, fold,
                                          tries=2, n_init_qpos=n_init_qpos, disable_lift_joint=disable_lift_joint)
                    if self._res_ok(rf):
                        self.planner.planner.update_from_simulation()
                        for tag, tgt in (('keep_orientation', alt), ('solved', target_pose)):
                            r2 = self._call_retry(f'{label} after fold ({tag})', self.planner.static_manipulation, tgt,
                                                  tries=2, n_init_qpos=n_init_qpos, disable_lift_joint=disable_lift_joint)
                            if self._res_ok(r2):
                                self.planner.planner.update_from_simulation()
                                return r2, True, None
                except Exception:
                    pass
            targets = []
            if alt is not None:
                targets.append((alt, 'keep_orientation'))
            targets.append((target_pose, 'solved'))
            for tgt, tag in targets:
                p1 = np.asarray(tgt.p, dtype=float)
                q1 = np.asarray(tgt.q, dtype=float)
                log(f'  {label}: trying waypoint interpolation fallback ({tag})')
                ok = True
                for alpha in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
                    wp = self._slerp_pose(p0, q0, p1, q1, alpha)
                    r = self._call_retry(f'{label} waypoint {alpha:.2f}', self.planner.static_manipulation, wp,
                                         tries=2, n_init_qpos=n_init_qpos, disable_lift_joint=disable_lift_joint)
                    try:
                        self.planner.planner.update_from_simulation()
                    except Exception:
                        pass
                    if not self._res_ok(r):
                        ok = False
                        break
                if ok:
                    return 0, True, None
            return -1, True, 'waypoint fallback failed'
        except Exception as e:
            return -1, True, repr(e)

    def _get_ee7(self):
        return sp_pos_quat_xyzw(self.u.agent.tcp.pose, agent_tcp=True)

    def _fallback_approach_dir(self):
        d = np.asarray(self.u.directions_to_shelf[0], dtype=float).copy()
        d[2] = 0.0
        n = np.linalg.norm(d)
        return d / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])

    def _resolve_entities_from_bindings(self, bindings, segmap=None):
        u = self.u
        segmap = segmap or {int(sid): o for sid, o in u.segmentation_id_map.items()}
        name2ent = {}
        for sid, o in segmap.items():
            nm = getattr(o, 'name', None)
            if nm is not None:
                name2ent.setdefault(nm, o)
        try:
            for nm, ent in u.actors.get('fixtures', {}).get('shelves', {}).items():
                name2ent.setdefault(nm, ent)
                if getattr(ent, 'links_map', None):
                    for lk in ent.links_map.values():
                        name2ent.setdefault(getattr(lk, 'name', None), lk)
            for nm, ent in u.actors.get('products', {}).items():
                name2ent.setdefault(nm, ent)
        except Exception:
            pass
        entities = [None] * len(bindings)
        for b in bindings:
            ent = name2ent.get(b.get('name'), None)
            if ent is None or (b.get('entity_type') and type(ent).__name__ != b.get('entity_type') and b.get('entity_type') != 'Link'):
                # keep type check lenient: products/fixtures may be Actor vs Articulation wrappers
                pass
            if ent is None:
                ent = segmap.get(int(b['seg_id'])) if b.get('seg_id') is not None else None
            entities[int(b['kp'])] = ent
        return entities

    def _get_keypoint_positions(self):
        kps = []
        for b in self.bindings:
            ent = self.entities[int(b['kp'])]
            M = self._entity_matrix(ent)
            kp = (M @ np.append(np.asarray(b['local_point'], dtype=float), 1.0))[:3]
            kps.append(kp)
        return np.array(kps)

    def _detach_attached(self):
        detached = []
        try:
            for nm in list(self._attached_names):
                try:
                    ok = self.planner.planner.planning_world.detach_object(nm, False)
                    detached.append((nm, True))
                except Exception as e:
                    log('detach_object error:', nm, repr(e))
                    detached.append((nm, False))
            self._attached_names = []
            try:
                self.planner.planner.update_from_simulation()
            except Exception:
                pass
        except Exception as e:
            log('_detach_attached error:', repr(e))
        return detached

    def _obb_center(self, actor):
        obb = get_actor_obb(actor)
        return np.array(obb.primitive.transform)[:3, 3]

    def _refined_grasp_pose(self, target_actor, sol_pose):
        try:
            c = np.asarray(self._obb_center(target_actor), dtype=float)
            p = np.asarray(sol_pose.p, dtype=float).copy()
            before = p.copy()
            p[0] = c[0]
            p[1] = c[1]
            z_lo = float(c[2]) + 0.004
            z_hi = float(c[2]) + 0.020
            p[2] = float(np.clip(p[2], z_lo, z_hi))
            refined = sapien.Pose(p=p, q=np.asarray(sol_pose.q, dtype=float))
            return refined, {'obb_center': np.round(c, 3).tolist(), 'shift_xy': np.round(p[:2] - before[:2], 3).tolist(),
                             'sol_z': round(float(before[2]), 3), 'refined_z': round(float(p[2]), 3)}
        except Exception as e:
            return sol_pose, {'error': repr(e)}

    def _base_state(self):
        p = np.asarray(self.u.agent.base_link.pose.sp.p, dtype=float)
        M = np.asarray(self.u.agent.base_link.pose.sp.to_transformation_matrix(), dtype=float)
        yaw = float(np.arctan2(M[1, 0], M[0, 0]))
        return p, yaw

    @staticmethod
    def _wrap_angle(a):
        return float((a + np.pi) % (2 * np.pi) - np.pi)

    def _navigate_base_to(self, x=None, y=None, yaw=None, max_iters=25, pos_tol=0.05, yaw_tol=0.08):
        planner = self.planner
        log_steps = []
        ok = True
        reason = None
        for _it in range(max_iters):
            p, cur_yaw = self._base_state()
            dist = None
            ang_to_point = None
            if x is not None and y is not None:
                dx = float(x) - p[0]
                dy = float(y) - p[1]
                dist = float(np.hypot(dx, dy))
                ang_to_point = float(np.arctan2(dy, dx))
            at_point = (x is None and y is None) or (dist is not None and dist < pos_tol)
            yaw_done = (yaw is None) or abs(self._wrap_angle(float(yaw) - cur_yaw)) <= yaw_tol
            if at_point and yaw_done:
                break
            if not at_point:
                ang_err = self._wrap_angle(ang_to_point - cur_yaw)
                if abs(ang_err) > 0.15:
                    step_ang = float(np.clip(ang_err, -0.45, 0.45))
                    rot_ok, rot_entries = self._rotate_chunk(step_ang)
                    for e in rot_entries:
                        log_steps.append(['face_target'] + e)
                    if not rot_ok:
                        ok = False
                        reason = 'rotate_z_delta failed'
                        break
                    continue
                step_delta = float(min(0.15, dist))
                r = self._call_retry('move_forward_delta(%.2f)' % step_delta, planner.move_forward_delta, tries=2, delta=step_delta)
                log_steps.append(['move_forward', round(step_delta, 2), bool(self._res_ok(r))])
                if not self._res_ok(r):
                    ok = False
                    reason = 'move_forward_delta failed'
                    break
                planner.planner.update_from_simulation()
                continue
            ang_err = self._wrap_angle(float(yaw) - cur_yaw)
            step_ang = float(np.clip(ang_err, -0.45, 0.45))
            rot_ok, rot_entries = self._rotate_chunk(step_ang)
            for e in rot_entries:
                log_steps.append(['rotate_yaw'] + e)
            if not rot_ok:
                ok = False
                reason = 'rotate_z_delta failed'
                break
        p, cur_yaw = self._base_state()
        out = {'ok': bool(ok), 'base_pos': np.round(p, 3).tolist(), 'yaw': round(cur_yaw, 3),
               'steps': log_steps, 'reason': reason}
        if x is not None and y is not None:
            out['dist_to_target'] = round(float(np.hypot(float(x) - p[0], float(y) - p[1])), 3)
        if yaw is not None:
            out['yaw_err'] = round(self._wrap_angle(float(yaw) - cur_yaw), 3)
        return out

    def _rotate_chunk(self, step_ang):
        planner = self.planner
        entries = []
        r = self._call_retry('rotate_z_delta(%.2f)' % step_ang, planner.rotate_z_delta, tries=2, delta=step_ang)
        entries.append(['rotate', round(step_ang, 2), bool(self._res_ok(r))])
        if self._res_ok(r):
            planner.planner.update_from_simulation()
            return True, entries
        for _bk in range(2):
            rb = self._call_retry('move_forward_delta(-0.12)', planner.move_forward_delta, tries=1, delta=-0.12)
            entries.append(['backoff', -0.12, bool(self._res_ok(rb))])
            if not self._res_ok(rb):
                break
            planner.planner.update_from_simulation()
        r = self._call_retry('rotate_z_delta(%.2f)' % step_ang, planner.rotate_z_delta, tries=2, delta=step_ang)
        entries.append(['rotate_after_backoff', round(step_ang, 2), bool(self._res_ok(r))])
        if self._res_ok(r):
            planner.planner.update_from_simulation()
            return True, entries
        remaining = float(step_ang)
        n_sub = 3
        sub = remaining / n_sub
        sub_ok = True
        for _i in range(n_sub):
            sc = float(np.clip(sub, -0.2, 0.2))
            if abs(sc) < 0.01:
                break
            r2 = self._call_retry('rotate_z_delta(%.2f)' % sc, planner.rotate_z_delta, tries=2, delta=sc)
            entries.append(['rotate_small', round(sc, 2), bool(self._res_ok(r2))])
            if not self._res_ok(r2):
                sub_ok = False
                break
            planner.planner.update_from_simulation()
            remaining -= sc
        if sub_ok and abs(remaining) < 0.08:
            return True, entries
        return False, entries

    def _fresh_heuristic_grasp_pose(self, target_actor):
        u = self.u
        obb = get_actor_obb(target_actor)
        target_center = np.array(obb.primitive.transform)[:3, 3]
        directions_to_shelf = np.asarray(u.directions_to_shelf[0], dtype=float)
        FINGER_LENGTH = 0.04
        d_shelf = directions_to_shelf.copy()
        d_shelf[2] = 0.0
        n = float(np.linalg.norm(d_shelf))
        d_shelf = d_shelf / (n if n > 1e-9 else 1.0)
        target_closing = np.cross(d_shelf, [0.0, 0.0, 1.0])
        if is_mesh_cylindrical(target_actor):
            approaching = d_shelf
            closing = target_closing
            grasp_center = target_center
        else:
            T_tcp = np.asarray(u.agent.tcp.pose.sp.to_transformation_matrix())
            tcp_appr = np.asarray(T_tcp[:3, 2], dtype=float)
            if float(np.dot(tcp_appr, d_shelf)) < 0.35:
                gi = compute_grasp_info_by_obb(obb, approaching=d_shelf, target_closing=target_closing, depth=FINGER_LENGTH)
            else:
                gi = compute_grasp_info_by_obb(obb, approaching=tcp_appr, target_closing=T_tcp[:3, 1], depth=FINGER_LENGTH)
            closing, grasp_center, approaching = gi['closing'], gi['center'], gi['approaching']
        pose = u.agent.build_grasp_pose(approaching, closing, grasp_center)
        return pose, np.asarray(approaching, dtype=float)

    def _get_grasping_cost_by_keypoint_idx(self, i):
        i = int(i)
        if i not in self.grasp_cache:
            self.grasp_cache[i] = 0.0 if self._is_grasping_entity(self.entities[i]) else 1.0
        return self.grasp_cache[i]

    def _resolve_target_actor(self):
        """Resolve the current pick target actor (works with or without prior observe)."""
        u = self.u
        meta = self.meta or {}
        gk = meta.get('grasp_keypoints') or []
        if len(gk) > 0 and gk[0] != -1 and self.entities is not None and int(gk[0]) < len(self.entities):
            ent = self.entities[int(gk[0])]
            if ent is not None and type(ent).__name__ == 'Actor':
                try:
                    prods = u.actors['products']
                    if any(getattr(ent, 'name', None) == getattr(a, 'name', None) for a in prods.values()):
                        return ent
                except Exception:
                    pass
        name = meta.get('target_actor_name') or self.target_actor_name or self._planned_target_actor_name
        if name is None:
            name = self._cheap_pick_target_name()
        if name is not None and name in u.actors['products']:
            return u.actors['products'][name]
        if self.target_actor is not None:
            return self.target_actor
        raise RuntimeError('target actor not resolved yet; call observe() first')

    def _cheap_pick_target_name(self):
        u = self.u
        tname = self._current_target_name()
        names = []
        try:
            names = self.spec.target_actor_names(u, tname)
        except Exception:
            names = []
        if not names:
            return None
        base = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
        best, best_d = None, 1e18
        for nm in names:
            if nm in u.actors['products']:
                try:
                    p = np.asarray(u.actors['products'][nm].pose.sp.p, dtype=float)
                    d = float(np.linalg.norm((p - base)[:2]))
                except Exception:
                    d = 1e9
                if d < best_d:
                    best, best_d = nm, d
        return best

    def _load_stage_fns(self):
        sfn = {}
        getter = self._get_grasping_cost_by_keypoint_idx
        for s in range(1, int(self.meta['num_stages']) + 1):
            d = {}
            for typ in ['subgoal', 'path']:
                path = os.path.join(self.qdir, f'stage{s}_{typ}_constraints.txt')
                d[typ] = load_functions_from_txt(path, getter) if os.path.exists(path) else []
            sfn[s] = d
        self.stage_fns = sfn
        return {str(s): {t: len(v) for t, v in d.items()} for s, d in sfn.items()}

    def _ensure_solvers(self):
        if self.subgoal_solver is not None and self.solver_cfg is not None:
            return
        meta = self.meta
        bmin = np.array(meta['bounds_min']) - 0.2
        bmax = np.array(meta['bounds_max']) + 0.2
        self.solver_cfg = {
            'bounds_min': bmin, 'bounds_max': bmax,
            'sampling_maxfun': int(self.args.sampling_maxfun),
            'max_collision_points': 60,
            'constraint_tolerance': 1e-2,
            'minimizer_options': {'maxiter': int(self.args.maxiter)},
            'opt_pos_step_size': 0.20, 'opt_rot_step_size': 0.78,
            'opt_interpolate_pos_step_size': 0.02, 'opt_interpolate_rot_step_size': 0.10,
        }
        reset_joint_pos = np.zeros(8)
        ik_solver = DummyIK(reset_joint_pos)
        self.subgoal_solver = SubgoalSolver(self.solver_cfg, ik_solver, reset_joint_pos)
        ps = PathSolver.__new__(PathSolver)
        ps.config = self.solver_cfg
        ps.ik_solver = ik_solver
        ps.reset_joint_pos = reset_joint_pos
        ps.last_opt_result = None
        self.path_solver = ps
        log('solvers initialized (SubgoalSolver + PathSolver)')

    # ------------------------------------------------------------------ #
    def tool_get_state(self, **_):
        u = self.u
        self._sync_spec()
        base = u.agent.base_link.pose.sp
        tcp = u.agent.tcp.pose.sp
        try:
            grasping = self._is_grasping_entity(self._resolve_target_actor())
        except Exception:
            grasping = None
        out = {
            'ok': True,
            'instruction': self._current_instruction(),
            'env_id': self.args.env_id,
            'seed': self.args.seed,
            'task_spec': self.spec.name,
            'task_label': self.spec.task_label,
            'target_name': self._current_target_name(),
            'target_product_name': self._current_target_name(),
            'env_steps_used': self.elapsed_steps(),
            'step_budget': self.step_budget,
            'steps_remaining': self.steps_remaining(),
            'robot_base_xyz': np.round(np.asarray(base.p), 3).tolist(),
            'tcp_xyz': np.round(np.asarray(tcp.p), 3).tolist(),
            'is_grasping_target': grasping,
            'has_looked': self.meta is not None,
            'has_constraints': self.stage_fns is not None,
            'approached': self.approached,
            'solved_stages': sorted(int(k) for k in self.solutions.keys()),
            'executed_stages': sorted(int(k) for k in self.executed_stages),
            'planning_roles': self.spec.planning_roles(u, self._current_target_name()),
        }
        try:
            ss = self.spec.state_summary(u)
            if ss:
                out['task_state'] = ss
        except Exception:
            pass
        out.update(self._composite_info())
        return out

    # ------------------------- observe --------------------------------- #
    def _observe_cache_valid(self, cached):
        try:
            meta = cached.get('meta') or {}
            if meta.get('target_product_name') != self._current_target_name():
                return False
            ent = cached.get('target_entity')
            tw = cached.get('target_world_pos')
            if ent is not None and tw is not None:
                try:
                    cur = _p_from_pose(ent.pose)
                    if cur is not None and float(np.linalg.norm(np.asarray(cur) - np.asarray(tw))) > 0.05:
                        return False
                except Exception:
                    pass
            return True
        except Exception:
            return False

    def _restore_observe_cache(self, cached):
        self.meta = cached['meta']
        self.bindings = cached['bindings']
        self.entities = cached['entities']
        self.target_actor_name = cached.get('target_actor_name')
        self.target_actor = cached.get('target_actor')
        if self.meta and self.meta.get('num_stages') and self.stage_fns is None:
            try:
                self._load_stage_fns()
            except Exception as e:
                log('cache restore: failed to reload stage fns:', repr(e))
        if self.meta and 'bounds_min' in self.meta and self.meta.get('num_stages'):
            pass

    def prepare_observe(self, camera='auto', refresh=False, **_):
        """Main-thread part of observe: select camera/target, copy arrays, compute env-dependent bindings.
        Returns either {'cache_hit': True, 'result': ...} or a prepared dict for compute_observe()."""
        t_start = time.time()
        self._sync_spec()
        self.target_product_name = self._current_target_name()
        if getattr(self, 'is_composite', False):
            try:
                sub_idx = int(self.u.CUR_TASK_IDX)
            except Exception:
                sub_idx = 0
            self.qdir = os.path.join(self.base_qdir, f'subtask{sub_idx}')
        else:
            self.qdir = self.base_qdir
        os.makedirs(self.qdir, exist_ok=True)
        key = self.cur_subtask_key()
        if (not refresh) and getattr(self.args, 'observe_cache', True):
            cached = self._observe_cache.get(key)
            if cached is not None and self._observe_cache_valid(cached):
                self._restore_observe_cache(cached)
                res = dict(cached['result'])
                res['cached'] = True
                res['time_s'] = round(time.time() - t_start, 1)
                res['elapsed_steps'] = self.elapsed_steps()
                res['note'] = 'Returned cached perception for the current sub-task (same target, unchanged). ' \
                              'Constraints/solutions are kept.'
                self.cache_hits['observe'] = self.cache_hits.get('observe', 0) + 1
                log('observe: CACHE HIT', key[:3])
                return {'cache_hit': True, 'result': res, 'image_file': res.get('image_file'), 'key': key}

        # full recompute -> reset perception state (same semantics as v1 look())
        self.meta = None
        self.bindings = None
        self.entities = None
        self.stage_fns = None
        self.solutions = {}
        self.executed_stages = set()
        self.subgoal_solver = None
        self.path_solver = None
        self.solver_cfg = None
        self.grasp_pose = None
        self.approaching = None
        self.approached = False

        obs = self._fresh_obs()
        u = self.u
        target_name = self.target_product_name
        segmap = {int(sid): o for sid, o in u.segmentation_id_map.items()}
        name2sid = {}
        for sid, o in segmap.items():
            nm = getattr(o, 'name', None)
            if nm is not None:
                name2sid.setdefault(nm, sid)

        roles = self.spec.perception_roles(u, segmap, target_name, target_actor_name=None)
        goal_sids = [int(s) for s in roles.get('goal_seg_sids', [])]
        synthetic = roles.get('synthetic', [])
        target_actor_name = None
        target_sid = None
        target_sids = {}
        if self.spec.family == 'pick_place':
            try:
                df = u.products_df[u.products_df['product_name'] == target_name]
                target_actor_names = list(df['actor_name'])
            except Exception:
                target_actor_names = self.spec.target_actor_names(u, target_name)
            target_sids = {name2sid[n]: n for n in target_actor_names if n in name2sid}
            log(f'observe: target={target_name} | target seg ids {len(target_sids)}/{len(target_actor_names)} | goal seg ids {goal_sids}')
        else:
            handle_sids = [s['seg_id'] for s in synthetic if 'handle' in s.get('role', '') and s.get('seg_id') is not None]
            log(f'observe: articulated target={target_name} | handle seg ids {handle_sids} | door/goal seg ids {goal_sids}')

        cameras = [camera] if camera not in (None, 'auto') else ['left_base_camera_link', 'right_base_camera_link', 'fetch_hand']
        base_p = u.agent.base_link.pose.sp.p
        candidates = []
        for cam in cameras:
            if cam not in obs.get('sensor_data', {}):
                continue
            sd = obs['sensor_data'][cam]
            seg_np = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
            ids, cnt = np.unique(seg_np, return_counts=True)
            cnt_map = {int(i): int(c) for i, c in zip(ids, cnt)}
            goal_px = max([cnt_map.get(b, 0) for b in goal_sids] or [0])
            if self.spec.family == 'pick_place':
                for tsid, tname in target_sids.items():
                    tpx = cnt_map.get(tsid, 0)
                    try:
                        apos = u.actors['products'][tname].pose.sp.p
                        dist = float(np.linalg.norm((apos - base_p)[:2]))
                    except Exception:
                        dist = 1e9
                    candidates.append({'cam': cam, 'target_sid': int(tsid), 'target_actor_name': tname,
                                       'target_px': int(tpx), 'goal_px': int(goal_px), 'dist': dist, 'cam_goal_px': int(goal_px)})
            else:
                syn_handle_ids = [s['seg_id'] for s in synthetic if 'handle' in s.get('role', '') and s.get('seg_id') is not None]
                hpx = max([cnt_map.get(int(h), 0) for h in syn_handle_ids] or [0])
                dp = max([cnt_map.get(int(g), 0) for g in goal_sids] or [0])
                candidates.append({'cam': cam, 'target_sid': int(syn_handle_ids[0]) if syn_handle_ids else None,
                                   'target_actor_name': None, 'target_px': int(hpx), 'goal_px': int(dp), 'dist': 0.0,
                                   'cam_goal_px': int(dp)})
        if not candidates:
            return {'error': 'no target product / goal entity visible in any camera'}
        if self.spec.family == 'pick_place':
            req_goal = len(goal_sids) > 0
            valid = [c for c in candidates if c['target_px'] >= 10 and ((not req_goal) or c['goal_px'] >= 10)]
            if valid:
                valid.sort(key=lambda c: (c['dist'], -c['target_px']))
                chosen = valid[0]
            else:
                candidates.sort(key=lambda c: (-min(c['target_px'], c['goal_px']), -c['target_px']))
                chosen = candidates[0]
            cam = chosen['cam']; input_cam_key = ('auto', cam, chosen['target_sid'], tuple(sorted(target_sids.keys())))
        else:
            candidates.sort(key=lambda c: (-(c['target_px'] + 0.2 * c['goal_px']), -c['target_px']))
            chosen = candidates[0]
            cam = chosen['cam']; input_cam_key = ('auto', cam, chosen['target_sid'], tuple(goal_sids))
        target_sid = chosen['target_sid']
        target_actor_name = chosen['target_actor_name']
        if self.spec.family == 'pick_place' and target_actor_name is not None:
            # recompute task-dependent synthetic goal keypoints now that the target instance is known
            try:
                roles2 = self.spec.perception_roles(u, segmap, target_name, target_actor_name=target_actor_name)
                if roles2.get('synthetic'):
                    synthetic = roles2['synthetic']
                if roles2.get('goal_seg_sids'):
                    goal_sids = [int(s) for s in roles2['goal_seg_sids']]
            except Exception as e:
                log('perception_roles(target) error:', repr(e))
        tpx, gpx = chosen['target_px'], chosen['goal_px']
        log(f'observe: camera={cam} target={target_actor_name or target_name} target_px={tpx} goal_px={gpx}')

        sd = obs['sensor_data'][cam]
        sp = obs['sensor_param'][cam]
        rgb_t = sd['rgb'][0]
        depth = sd['depth'][0, :, :, 0].detach().cpu().numpy().astype(np.float32) / 1000.0
        seg = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
        K = sp['intrinsic_cv'][0].detach().cpu().numpy().astype(np.float64)
        E = sp['extrinsic_cv'][0].detach().cpu().numpy().astype(np.float64)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        H, W = depth.shape
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        pts_cam = np.stack([(uu - cx) / fx * depth, (vv - cy) / fy * depth, depth], axis=-1)
        R, t = E[:3, :3], E[:3, 3]
        points = ((pts_cam - t) @ R).astype(np.float64)

        keep_ids = set(int(b) for b in goal_sids)
        if target_sid is not None:
            keep_ids.add(int(target_sid))
        for s in synthetic:
            if s.get('seg_id') is not None and s.get('include_in_mask', True):
                keep_ids.add(int(s['seg_id']))
        if self.spec.family == 'pick_place' and target_actor_name is not None:
            # include all seg ids of the chosen actor
            for sid in target_sids:
                nm = target_sids.get(sid)
                if nm == target_actor_name:
                    keep_ids.add(int(sid))
        seg_f = np.zeros_like(seg)
        for sid in keep_ids:
            seg_f[seg == sid] = sid
        sel = seg_f > 0
        sel_pts = points[sel & (depth > 0) & (depth < 10)]
        if sel_pts.shape[0] < 10:
            return {'error': 'too few valid 3D points in target/goal masks'}
        # bounds must also cover synthetic goal keypoints (e.g. board/shelf goal 0.4 m above the product)
        bounds_pts = sel_pts
        try:
            _sw = [np.asarray(s['world_point'], dtype=float) for s in synthetic if s.get('world_point') is not None]
            if _sw:
                bounds_pts = np.vstack([sel_pts, np.asarray(_sw, dtype=float)])
        except Exception:
            pass
        bounds_min = bounds_pts.min(0) - np.array([0.08, 0.08, 0.08])
        bounds_max = bounds_pts.max(0) + np.array([0.08, 0.08, 0.08])
        goal_world = None
        if self.spec.family == 'pick_place' and not getattr(self.spec, 'goal_dynamic', False):
            try:
                goal_world = self.spec.goal_world_point(u, target_actor_name)
                if goal_world is not None:
                    goal_world = np.asarray(goal_world, dtype=float)
            except Exception:
                goal_world = None

        cfg = {
            'num_candidates_per_mask': int(self.args.num_candidates),
            'min_dist_bt_keypoints': float(self.args.min_dist),
            'max_mask_ratio': 0.5,
            'device': 'cuda',
            'bounds_min': bounds_min.tolist(),
            'bounds_max': bounds_max.tolist(),
            'seed': 0,
        }
        # initialise the DINOv2 proposer on the MAIN thread (KeypointProposer.__init__ reseeds global RNGs;
        # doing it concurrently with mplib in a worker thread would perturb planner determinism)
        if self._proposer is None:
            with self._proposer_lock:
                if self._proposer is None:
                    self._proposer = KeypointProposer(dict(cfg))
        else:
            self._proposer.bounds_min = np.array(cfg['bounds_min'])
            self._proposer.bounds_max = np.array(cfg['bounds_max'])
        # entity matrices at prepare time (basket link moves with base -> must use prep-time matrices for local points)
        seg_M = {}
        for sid in keep_ids:
            o = segmap.get(int(sid))
            if o is not None:
                try:
                    seg_M[int(sid)] = self._entity_matrix(o)
                except Exception:
                    pass
        # prepare synthetic specs (world points valid for this observation)
        syn_prepared = []
        target_world_pos = None
        for s in synthetic:
            w = np.asarray(s['world_point'], dtype=float)
            syn_prepared.append(dict(s))
        if self.spec.family == 'pick_place':
            if target_actor_name is not None:
                try:
                    target_world_pos = _p_from_pose(u.actors['products'][target_actor_name].pose.sp)
                    self._planned_target_actor_name = target_actor_name
                    self.target_actor_name = target_actor_name
                except Exception:
                    pass
        else:
            for s in syn_prepared:
                if 'handle' in s.get('role', ''):
                    target_world_pos = np.asarray(s['world_point'], dtype=float)
                    break

        return {
            'cache_hit': False, 'key': key, 't_start': t_start,
            'qdir': self.qdir, 'camera': cam, 'target_name': target_name,
            'target_actor_name': target_actor_name, 'target_sid': target_sid,
            'target_px': tpx, 'goal_px': gpx, 'goal_sids': goal_sids,
            'synthetic': syn_prepared, 'bounds_min': bounds_min, 'bounds_max': bounds_max,
            'rgb_t': rgb_t, 'points': points, 'seg_f': seg_f, 'K': K, 'E': E, 'R': R, 't': t, 'W': W, 'H': H,
            'cfg': cfg, 'segmap': segmap, 'seg_M': seg_M, 'keep_ids': keep_ids,
            'instruction': self._current_instruction(), 'target_world_pos': target_world_pos,
            'input_cam_key': input_cam_key, 'goal_world': goal_world,
        }

    def compute_observe(self, prep):
        """Thread-safe heavy part: DINOv2 keypoint proposal on the prepared arrays."""
        try:
            t0 = time.time()
            with self._proposer_lock:
                if self._proposer is None:
                    self._proposer = KeypointProposer(dict(prep['cfg']))
                else:
                    # bounds change per observation
                    self._proposer.bounds_min = np.array(prep['cfg']['bounds_min'])
                    self._proposer.bounds_max = np.array(prep['cfg']['bounds_max'])
                seg_t = torch.from_numpy(prep['seg_f'])
                kps, projected, rigid_ids = self._proposer.get_keypoints(prep['rgb_t'], prep['points'], seg_t)
                uids = np.asarray(self._proposer._last_uids).copy()
            log(f'observe: KeypointProposer done in {time.time() - t0:.1f}s -> {len(kps)} keypoints')
            return {'kps': np.asarray(kps), 'projected': np.asarray(projected), 'rigid_ids': np.asarray(rigid_ids),
                    'uids': uids, 'compute_time_s': round(time.time() - t0, 2)}
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'observe compute failed: {e!r}'}

    def finalize_observe(self, prep, comp):
        t_start = prep.get('t_start', time.time())
        if comp is None or comp.get('error'):
            return {'ok': False, 'error': (comp or {}).get('error', 'observe failed')}
        kps = np.asarray(comp['kps'])
        projected = np.asarray(comp['projected']).copy()
        rigid_ids = np.asarray(comp['rigid_ids'])
        uids = np.asarray(comp['uids'])
        if len(kps) == 0:
            return {'ok': False, 'error': 'KeypointProposer returned no keypoints'}
        segmap = prep['segmap']
        seg_M = prep['seg_M']
        K, E, R, t = prep['K'], prep['E'], prep['R'], prep['t']
        W, H = prep['W'], prep['H']
        target_name = prep['target_name']
        target_actor_name = prep['target_actor_name']

        bindings = []
        entities = []
        for i, (kp, rid) in enumerate(zip(kps, rigid_ids)):
            uid = int(uids[int(rid)])
            obj = segmap.get(uid, None)
            if obj is None:
                bindings.append({'kp': i, 'seg_id': uid, 'entity_type': 'None', 'name': None,
                                 'local_point': np.asarray(kp).tolist()})
                entities.append(None)
                continue
            etype = type(obj).__name__
            ename = getattr(obj, 'name', None)
            try:
                M = seg_M.get(uid)
                if M is None:
                    M = self._entity_matrix(obj)
                local = (np.linalg.inv(M) @ np.append(kp, 1.0))[:3]
            except Exception as e:
                log('  binding pose error', etype, ename, repr(e))
                local = kp
            bindings.append({'kp': i, 'seg_id': uid, 'entity_type': etype, 'name': ename,
                             'local_point': np.asarray(local).tolist()})
            entities.append(obj)

        # synthetic keypoints (role-bound): project and bind
        role_kp = {}
        for s in prep['synthetic']:
            try:
                world_center = np.asarray(s['world_point'], dtype=float)
                p_cam = R @ world_center + t
                if p_cam[2] > 0.05:
                    uv = K @ p_cam
                    u_px, v_px = uv[0] / uv[2], uv[1] / uv[2]
                    if 0 <= u_px < W and 0 <= v_px < H:
                        idx = int(len(kps))
                        txt = str(idx)
                        tl = len(txt)
                        bw = 30 + 10 * (tl - 1)
                        bh = 30
                        x1, y1 = int(u_px - bw // 2), int(v_px - bh // 2)
                        x2, y2 = int(u_px + bw // 2), int(v_px + bh // 2)
                        cv2.rectangle(projected, (x1, y1), (x2, y2), (255, 255, 255), -1)
                        cv2.rectangle(projected, (x1, y1), (x2, y2), (0, 0, 0), 2)
                        cv2.putText(projected, txt, (x1 + 5, y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                        kps = np.vstack([kps, world_center])
                        ent = s.get('entity')
                        bindings.append({'kp': idx,
                                         'seg_id': s.get('seg_id') if s.get('seg_id') is not None else -1,
                                         'entity_type': type(ent).__name__ if ent is not None else 'None',
                                         'name': getattr(ent, 'name', None),
                                         'local_point': np.asarray(s['local_point'], dtype=float).tolist(),
                                         'role': s.get('role')})
                        entities.append(ent)
                        role_kp[s.get('role')] = idx
                        log(f'  kp{idx}: {np.round(world_center, 3)} -> {type(ent).__name__}:{getattr(ent, "name", None)} '
                            f'[synthetic {s.get("role")}]')
            except Exception as e:
                log('synthetic keypoint error:', repr(e))

        os.makedirs(prep['qdir'], exist_ok=True)
        cv2.imwrite(os.path.join(prep['qdir'], 'query_img.png'), projected[..., ::-1])
        try:
            cv2.imwrite(os.path.join(prep['qdir'], 'raw_img.png'), prep['rgb_t'].detach().cpu().numpy()[..., ::-1])
        except Exception:
            pass

        goal_center_kp = None
        for cand_role in ('basket_opening_center', 'goal_center'):
            if cand_role in role_kp:
                goal_center_kp = role_kp[cand_role]
                break
        handle_kp = role_kp.get('door_handle')
        hinge_kp = role_kp.get('door_hinge_anchor')
        metadata = {
            'init_keypoint_positions': np.asarray(kps).tolist(),
            'num_keypoints': int(len(kps)),
            'bindings': bindings,
            'seed': self.args.seed,
            'env_id': self.args.env_id,
            'scene_dir': self.args.scene_dir,
            'camera': prep['camera'],
            'instruction': prep['instruction'],
            'target_product_name': target_name,   # generic key: current target label/name
            'target_name': target_name,
            'target_actor_name': target_actor_name,
            'goal_seg_ids': [int(b) for b in prep.get('goal_sids', [])],
            'goal_center_kp': goal_center_kp,
            'basket_center_kp': role_kp.get('basket_opening_center'),
            'handle_kp': handle_kp,
            'hinge_kp': hinge_kp,
            'bounds_min': prep['bounds_min'].tolist(),
            'bounds_max': prep['bounds_max'].tolist(),
            'goal_world_point': (np.asarray(prep['goal_world']).tolist() if prep.get('goal_world') is not None else None),
            'task_type': self.spec.name,
            'task_spec': self.spec.name,
            'roles': {k: int(v) for k, v in role_kp.items()},
        }
        with open(os.path.join(prep['qdir'], 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        self.meta = metadata
        self.bindings = bindings
        self.entities = entities
        self.target_actor_name = target_actor_name
        if self.spec.family == 'pick_place' and target_actor_name in self.u.actors['products']:
            self.target_actor = self.u.actors['products'][target_actor_name]
        self._planned_target_actor_name = target_actor_name
        for b in bindings:
            ent = entities[int(b['kp'])]
            log(f'  kp{b["kp"]}: pos={np.round(kps[int(b["kp"])], 3)} -> {b["entity_type"]}:{b["name"]}'
                + (f' [{b.get("role")}]' if b.get('role') else ''))

        kp_list = []
        for b in bindings:
            kp_list.append({
                'kp': int(b['kp']),
                'xyz': np.round(np.asarray(kps[int(b['kp'])]), 3).tolist(),
                'entity': f"{b['entity_type']}:{b.get('name')}",
                'role': b.get('role'),
            })
        res = {
            'ok': True,
            'camera': prep['camera'],
            'task_spec': self.spec.name,
            'target_product_name': target_name,
            'target_name': target_name,
            'target_actor_name': target_actor_name,
            'target_px': prep['target_px'],
            'goal_px': prep['goal_px'],
            'num_keypoints': int(len(kps)),
            'keypoints': kp_list,
            'goal_center_kp': goal_center_kp,
            'basket_center_kp': role_kp.get('basket_opening_center'),
            'handle_kp': handle_kp,
            'hinge_kp': hinge_kp,
            'bounds_min': np.round(prep['bounds_min'], 3).tolist(),
            'bounds_max': np.round(prep['bounds_max'], 3).tolist(),
            'instruction': prep['instruction'],
            'image_file': os.path.join(prep['qdir'], 'query_img.png'),
            'note': 'Numbered keypoints are drawn on the annotated image (sent to you). '
                    'This refreshes perception for the current sub-task.',
            'time_s': round(time.time() - t_start, 1),
            'elapsed_steps': self.elapsed_steps(),
        }
        res.update(self._composite_info())

        # cache entry
        target_entity = None
        if self.spec.family == 'pick_place' and self.target_actor is not None:
            target_entity = self.target_actor
        else:
            for s in prep['synthetic']:
                if 'handle' in s.get('role', ''):
                    target_entity = s.get('entity')
                    break
        self._observe_cache[prep['key']] = {
            'meta': metadata, 'bindings': bindings, 'entities': entities,
            'target_actor_name': target_actor_name, 'target_actor': self.target_actor,
            'target_entity': target_entity, 'target_world_pos': prep.get('target_world_pos'),
            'result': res, 'qdir': prep['qdir'],
        }
        return res

    def tool_observe(self, camera='auto', refresh=False, **_):
        prep = self.prepare_observe(camera=camera, refresh=refresh)
        if prep.get('cache_hit'):
            return prep['result']
        if prep.get('error'):
            return {'ok': False, 'error': prep['error']}
        comp = self.compute_observe(prep)
        return self.finalize_observe(prep, comp)

    # alias for compatibility
    tool_look = tool_observe

    # ------------------------- constraints ----------------------------- #
    def _constraints_hash(self, extra_hint=None):
        import hashlib
        payload = json.dumps({'instr': self._current_instruction(), 'hint': extra_hint or '',
                              'kp': self.meta.get('init_keypoint_positions') if self.meta else None,
                              'target': self.meta.get('target_product_name') if self.meta else None},
                             sort_keys=True, default=json_default)
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    def prepare_constraints(self, extra_hint=None, force=False, **_):
        t_start = time.time()
        self._sync_spec()
        if self.meta is None:
            return {'error': 'No perception yet. Call observe() first.'}
        key = self.cur_subtask_key()
        if (not force) and (not extra_hint) and getattr(self.args, 'constraints_cache', True):
            cached = self._constraints_cache.get(key)
            if cached is not None:
                files = cached.get('constraint_files', [])
                if all(os.path.exists(os.path.join(self.qdir, fn)) for fn in files):
                    # restore constraints state from cache
                    self.meta.update({
                        'num_stages': cached.get('_num_stages'),
                        'grasp_keypoints': cached.get('_grasp_keypoints'),
                        'release_keypoints': cached.get('_release_keypoints'),
                    })
                    try:
                        with open(os.path.join(self.qdir, 'metadata.json'), 'w') as f:
                            json.dump(self.meta, f, indent=2)
                    except Exception:
                        pass
                    if key in self._observe_cache:
                        self._observe_cache[key]['meta'] = self.meta
                    self.solutions = {}
                    self.executed_stages = set()
                    self.subgoal_solver = None
                    self.path_solver = None
                    self.solver_cfg = None
                    try:
                        loaded = self._load_stage_fns()
                    except Exception as e:
                        log('constraints cache reload failed:', repr(e))
                        loaded = None
                    if loaded is not None:
                        self.cache_hits['constraints'] = self.cache_hits.get('constraints', 0) + 1
                        res = {k: v for k, v in cached.items() if not k.startswith('_')}
                        res['cached'] = True
                        res['loaded_constraints'] = loaded
                        res['time_s'] = round(time.time() - t_start, 1)
                        res['elapsed_steps'] = self.elapsed_steps()
                        log('generate_constraints: CACHE HIT')
                        return {'cache_hit': True, 'result': res}

        meta = self.meta
        target_name = meta.get('target_product_name') or self.target_product_name
        goal_kp = meta.get('goal_center_kp')
        if goal_kp is None:
            goal_kp = meta.get('basket_center_kp')
        hints = self.spec.geometry_hints(self.u, target_name, goal_kp, meta.get('num_keypoints'))
        instruction = (self._current_instruction() or f'manipulate the {target_name}').strip()
        if hints:
            instruction = instruction + '. ' + hints
        if self.spec.family == 'articulated':
            hk, gk = meta.get('handle_kp'), meta.get('hinge_kp')
            instruction += (f" Keypoint {hk} is the door handle; keypoint {gk} is the door/hinge anchor." if hk is not None and gk is not None else '')
        if extra_hint:
            instruction += ' Additional guidance: ' + str(extra_hint)
        prompt_tpl = open(self.args.prompt_template, encoding='utf-8').read()
        prompt = prompt_tpl.format(instruction=instruction)
        img_path = os.path.join(self.qdir, 'query_img.png')
        img_b64 = base64.b64encode(open(img_path, 'rb').read()).decode()
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + img_b64}},
        ]}]
        old_meta = json.loads(json.dumps(meta, default=json_default))
        old_stage_files = {}
        for fn in os.listdir(self.qdir):
            if re.match(r'stage\d+_(subgoal|path)_constraints\.txt$', fn):
                old_stage_files[fn] = open(os.path.join(self.qdir, fn), encoding='utf-8').read()
        return {'cache_hit': False, 't_start': t_start, 'key': key, 'qdir': self.qdir,
                'messages': messages, 'prompt': prompt, 'old_meta': old_meta,
                'old_stage_files': old_stage_files, 'instruction': instruction}

    def compute_constraints(self, prep):
        """Thread-safe: VLM HTTP call only (no env / toolbox state mutation)."""
        try:
            t0 = time.time()
            d = call_chat_completions(prep['messages'], model=self.args.vlm_model, temperature=0,
                                      max_tokens=int(getattr(self.args, 'vlm_max_tokens', 8192)), role='vlm')
            out = (d.get('choices') or [{}])[0].get('message', {}).get('content') or ''
            usage = d.get('usage', {})
            return {'out': out, 'usage': usage, 'latency_s': time.time() - t0}
        except Exception as e:
            return {'error': f'generate_constraints VLM call failed: {e!r}'}

    def finalize_constraints(self, prep, comp):
        t_start = prep.get('t_start', time.time())
        if comp is None or comp.get('error'):
            return {'ok': False, 'error': (comp or {}).get('error', 'generate_constraints failed')}
        out = comp['out']
        usage = comp.get('usage', {})
        latency = comp.get('latency_s', 0.0)
        meta = self.meta
        old_meta = prep['old_meta']
        old_stage_files = prep['old_stage_files']
        log(f'generate_constraints: model={self.args.vlm_model} returned {len(out)} chars in {latency:.1f}s | usage={usage}')
        open(os.path.join(self.qdir, 'prompt.txt'), 'w', encoding='utf-8').write(prep['prompt'])
        open(os.path.join(self.qdir, 'output_raw.txt'), 'w', encoding='utf-8').write(out)

        for fn in os.listdir(self.qdir):
            if re.match(r'stage\d+_(subgoal|path)_constraints\.txt$', fn):
                os.remove(os.path.join(self.qdir, fn))

        lines = out.split('\n')
        functions = {}
        current = None
        start = 0
        for i, line in enumerate(lines):
            if line.startswith('def '):
                start = i
                current = line.split('(')[0].split('def ')[1]
            if line.startswith('    return ') and current is not None:
                functions[current] = lines[start:i + 1]
                current = None
        groupings = {}
        for name in functions:
            k = '_'.join(name.split('_')[:-1])
            groupings.setdefault(k, []).append(name)
        files = []
        for k, names in groupings.items():
            fp = os.path.join(self.qdir, f'{k}_constraints.txt')
            with open(fp, 'w', encoding='utf-8') as f:
                for name in names:
                    f.write('\n'.join(functions[name]) + '\n\n')
            files.append(os.path.basename(fp))

        def pint(text, var):
            m = re.search(rf'^\s*{var}\s*=\s*(\d+)\s*$', text, re.M)
            return int(m.group(1)) if m else None

        def plist(text, var):
            m = re.search(rf'^\s*{var}\s*=\s*\[([^\]]*)\]', text, re.M)
            if not m:
                return None
            return [int(x.strip()) for x in m.group(1).split(',') if x.strip() != '']

        num_stages = pint(out, 'num_stages')
        grasp_kps = plist(out, 'grasp_keypoints')
        release_kps = plist(out, 'release_keypoints')
        ok = (num_stages is not None and grasp_kps is not None and release_kps is not None and len(files) > 0)
        if ok:
            meta['num_stages'] = num_stages
            meta['grasp_keypoints'] = grasp_kps
            meta['release_keypoints'] = release_kps
            with open(os.path.join(self.qdir, 'metadata.json'), 'w') as f:
                json.dump(meta, f, indent=2)
            key = prep['key']
            if key in self._observe_cache:
                self._observe_cache[key]['meta'] = self.meta
        else:
            for fn in os.listdir(self.qdir):
                if re.match(r'stage\d+_(subgoal|path)_constraints\.txt$', fn) and fn not in old_stage_files:
                    os.remove(os.path.join(self.qdir, fn))
            for fn, content in old_stage_files.items():
                open(os.path.join(self.qdir, fn), 'w', encoding='utf-8').write(content)
            for kk in ('num_stages', 'grasp_keypoints', 'release_keypoints'):
                meta[kk] = old_meta.get(kk)
            with open(os.path.join(self.qdir, 'metadata.json'), 'w') as f:
                json.dump(meta, f, indent=2)
            self.meta = meta
            log('generate_constraints: parse failed; restored previous state:',
                {'restored_previous_constraints': bool(old_stage_files), 'previous_num_stages': old_meta.get('num_stages')})
        res = {
            'ok': bool(ok),
            'num_stages': num_stages,
            'grasp_keypoints': grasp_kps,
            'release_keypoints': release_kps,
            'constraint_files': files,
            'constraint_code': out if len(out) <= 6000 else out[:6000] + '\n...[truncated]...',
            'usage': usage,
            'latency_s': round(latency, 1),
            'time_s': round(time.time() - t_start, 1),
            'elapsed_steps': self.elapsed_steps(),
        }
        if ok:
            self.solutions = {}
            self.executed_stages = set()
            self.subgoal_solver = None
            self.path_solver = None
            self.solver_cfg = None
            res['loaded_constraints'] = self._load_stage_fns()
            res['next'] = 'call approach() (or it may already be running) then solve_stage(k) / execute_stage(k) for k=1..num_stages'
            # cache (with private copies of meta fields)
            cached = dict(res)
            cached['_num_stages'] = num_stages
            cached['_grasp_keypoints'] = grasp_kps
            cached['_release_keypoints'] = release_kps
            self._constraints_cache[prep['key']] = cached
        else:
            res['error'] = 'Could not parse num_stages / grasp_keypoints / release_keypoints from the VLM output'
            res['suggestion'] = 'retry generate_constraints(extra_hint=...) asking for the exact code block structure'
            res['restored_previous_constraints'] = bool(old_stage_files)
            res['previous_num_stages'] = old_meta.get('num_stages')
            if old_stage_files and self.meta.get('num_stages') is not None:
                try:
                    res['loaded_constraints'] = self._load_stage_fns()
                except Exception as e:
                    log('restore loaded_constraints error:', repr(e))
        return res

    def tool_generate_constraints(self, extra_hint=None, force=False, **_):
        prep = self.prepare_constraints(extra_hint=extra_hint, force=force)
        if prep.get('cache_hit'):
            return prep['result']
        if prep.get('error'):
            return {'ok': False, 'error': prep['error']}
        comp = self.compute_constraints(prep)
        return self.finalize_constraints(prep, comp)

    # ------------------------- approach -------------------------------- #
    def _resolve_articulated_handle(self):
        roles = self.spec.perception_roles(self.u, {int(s): o for s, o in self.u.segmentation_id_map.items()},
                                           self._current_target_name())
        for s in roles.get('synthetic', []):
            if 'handle' in s.get('role', '') and s.get('entity') is not None:
                return s['entity']
        raise RuntimeError('could not resolve door handle entity')

    def tool_approach(self, target=None, base_distance=0.15, **_):
        t_start = time.time()
        self._sync_spec()
        stale = self._stale_meta_error()
        if stale:
            return {'ok': False, 'error': stale, 'next': 'call observe() then generate_constraints()'}
        u = self.u
        planner = self.planner
        articulated = (self.spec.family == 'articulated')
        if articulated:
            target_actor = self._resolve_articulated_handle()
            target_center = np.asarray(_p_from_pose(target_actor.pose), dtype=float)
            try:
                obb = None
            except Exception:
                obb = None
            target_label = self._current_target_name()
        else:
            target_actor = self._resolve_target_actor()
            obb = get_actor_obb(target_actor)
            target_center = np.array(obb.primitive.transform)[:3, 3]
            target_label = getattr(target_actor, 'name', None)
        try:
            directions_to_shelf = np.asarray(u.directions_to_shelf[0], dtype=float)
        except Exception:
            v0 = target_center - np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
            v0[2] = 0.0
            n0 = float(np.linalg.norm(v0))
            directions_to_shelf = v0 / (n0 if n0 > 1e-9 else 1.0)
        shelf_name = None
        try:
            shelf_name = u.active_shelves[0][0]
            shelf_pose_p = np.asarray(u.actors['fixtures']['shelves'][shelf_name].pose.sp.p, dtype=float)
        except Exception:
            shelf_pose_p = target_center - 0.0
        origin = shelf_pose_p - 1.4 * directions_to_shelf
        steps = {}
        log('approach: target', target_label, 'center', np.round(target_center, 3))

        dist_to_origin = float(np.linalg.norm((np.asarray(u.agent.base_link.pose.sp.p) - np.asarray(origin))[:2]))
        if dist_to_origin < 0.12:
            steps['drive_base_origin'] = True
            steps['skipped_drive_base_origin'] = True
            log(f'approach: base already near origin (dist={dist_to_origin:.3f}); skipping drive_base(origin)')
        else:
            res = self._call_retry('drive_base(origin)', planner.drive_base, origin, tries=3)
            steps['drive_base_origin'] = self._res_ok(res)
            if not steps['drive_base_origin']:
                log('approach: drive_base(origin) failed; trying closed-loop navigate_to(origin) fallback')
                nav = self._navigate_base_to(float(origin[0]), float(origin[1]))
                log(f"approach: navigate fallback ok={nav.get('ok')} dist_to_target={nav.get('dist_to_target')}")
                if nav.get('ok') and nav.get('dist_to_target', 9.0) < 0.25:
                    steps['drive_base_origin'] = True
                    steps['drive_base_origin_fallback_used'] = True
        if not steps['drive_base_origin']:
            bp_now = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
            return {
                'ok': False, 'failed_at': 'drive_base(origin)', 'steps': steps,
                'origin_xy': [round(float(origin[0]), 3), round(float(origin[1]), 3)],
                'base_xy': [round(float(bp_now[0]), 3), round(float(bp_now[1]), 3)],
                'error': 'motion planner could not drive the base to the approach point (screw plan failed)',
                'suggestions': ['call navigate_to(x=origin_xy[0], y=origin_xy[1]) to get near the approach point, '
                                'then call approach() again',
                                'or recover(action="retract_arm", delta=0.25) first if the arm is extended',
                                'verify()'],
                'elapsed_steps': self.elapsed_steps(), 'time_s': round(time.time() - t_start, 1),
            }
        v = target_center - u.agent.base_link.pose.sp.p
        v[2] = 0.0
        res = self._call_retry('rotate_base_z(target)', planner.rotate_base_z, v, tries=3)
        rot_ok = self._res_ok(res)
        if not rot_ok:
            log('approach: rotate_base_z(target) failed; trying chunked rotate_z_delta toward target')
            nav_rot = self._navigate_base_to(None, None, float(np.arctan2(v[1], v[0])))
            rot_ok = bool(nav_rot.get('ok')) and abs(float(nav_rot.get('yaw_err', 9.0))) < 0.15
            log(f"approach: chunked rotation ok={rot_ok} yaw_err={nav_rot.get('yaw_err')}")
        steps['rotate_to_target'] = bool(rot_ok)
        planner.planner.update_from_simulation()

        tcp_p, tcp_q = np.asarray(u.agent.tcp.pose.sp.p, dtype=float), np.asarray(u.agent.tcp.pose.sp.q, dtype=float)
        lift_pos = np.array(tcp_p)
        lift_pos[2] = target_center[2]
        legacy_lift = sapien.Pose(p=lift_pos, q=tcp_q) * sapien.Pose(p=[0, 0, 0.4])
        lift_pos_b = np.array(tcp_p)
        lift_pos_b[2] = float(target_center[2]) + 0.15
        raise_lift = sapien.Pose(p=lift_pos_b.tolist(), q=tcp_q.tolist())
        ready_lift = None
        try:
            d_s = np.asarray(directions_to_shelf, dtype=float).copy()
            d_s[2] = 0.0
            nd = float(np.linalg.norm(d_s))
            d_s = d_s / (nd if nd > 1e-9 else 1.0)
            c_s = np.cross(d_s, [0.0, 0.0, 1.0])
            nc = float(np.linalg.norm(c_s))
            c_s = c_s / (nc if nc > 1e-9 else 1.0)
            p_c = np.array([tcp_p[0], tcp_p[1], float(target_center[2]) + 0.10], dtype=float)
            ready_lift = u.agent.build_grasp_pose(d_s, c_s, p_c)
        except Exception:
            pass
        # 1) verified legacy staging pose (forward 0.4 m along gripper axis at target height) with the fast
        #    planner (screw first; RRT bounded with 6 IK goals); this pose makes the following pre-grasp a
        #    trivial 0.06 s screw move.
        lift_candidates = [('legacy_local_z', legacy_lift, 'legacy'),
                           ('fast_raise', raise_lift, 'fast'),
                           ('fast_ready', ready_lift, 'fast')]
        lift_trials = []
        steps['lift_ee'] = False
        for name_l, lp, mode_l in lift_candidates:
            if lp is None:
                continue
            # Fast path: cached IK target qpos + smooth joint-space via (no RRT / legacy static_manipulation).
            jv = None
            try:
                jv = self._joint_via_move_to_pose_cached(
                    lp, label=f'lift EE {name_l} joint_via',
                    cache_key=('approach_lift', str(target_label)), check_collision=True,
                    max_steps=18, ignore_env_names=list(getattr(self, '_attached_names', []) or []))
            except Exception as e:
                log('lift EE joint_via exception:', repr(e))
            if jv and jv.get('ok'):
                ok_l = True
                method_l = 'joint_via'
                status_l = 'Success'
                plan_s_l = jv.get('plan_s')
            elif mode_l == 'fast_big':
                fm = self._fast_move_to_pose(lp, label=f'lift EE {name_l}', n_init_qpos=20,
                                             planning_time=2.5, tries=1, max_goals=6)
                ok_l = bool(fm.get('ok'))
                method_l = fm.get('method')
                status_l = fm.get('status')
                plan_s_l = fm.get('plan_s')
            elif mode_l == 'fast':
                fm = self._fast_move_to_pose(lp, label=f'lift EE {name_l}', n_init_qpos=12,
                                             planning_time=1.5, tries=1, max_goals=3)
                ok_l = bool(fm.get('ok'))
                method_l = fm.get('method')
                status_l = fm.get('status')
                plan_s_l = fm.get('plan_s')
            else:
                try:
                    self.planner.planner.update_from_simulation()
                    res_l = self._call_retry('lift EE ' + name_l, planner.static_manipulation, lp, tries=2,
                                             n_init_qpos=50, disable_lift_joint=False)
                    ok_l = self._res_ok(res_l)
                    method_l = 'legacy_static_manipulation'
                    status_l = 'Success' if ok_l else 'failed'
                    plan_s_l = None
                except Exception as e:
                    ok_l = False
                    method_l = 'legacy_static_manipulation'
                    status_l = 'EXC:' + repr(e)[:100]
                    plan_s_l = None
            lift_trials.append({'cand': name_l, 'ok': bool(ok_l), 'method': method_l,
                                'status': status_l, 'plan_s': plan_s_l,
                                'joint_via': {k: jv.get(k) for k in ('ok', 'status', 'time_s', 'steps', 'cache_hit', 'ik_cache_hit')} if jv else None})
            if ok_l:
                steps['lift_ee'] = True
                break
        planner.planner.update_from_simulation()

        trans = target_center - np.asarray(u.agent.tcp.pose.sp.p, dtype=float)
        trans[2] = 0.0
        base_pos = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
        dist = float(np.linalg.norm(trans))
        d_xy = np.asarray(directions_to_shelf, dtype=float).copy()
        d_xy[2] = 0.0
        nd = float(np.linalg.norm(d_xy))
        d_xy = d_xy / (nd if nd > 1e-9 else 1.0)
        base_target = base_pos + (1 - float(base_distance) / max(dist, 1e-6)) * trans
        # never drive the base closer than 0.88 m (planar) to the target centre: clamp to the 0.90 m
        # shelf-normal standoff (directly in front of the target) instead of the skewed TCP direction
        # (v13 Fanta regression: clamping along the skewed direction sent the base far sideways).
        try:
            vt = np.asarray(base_target, dtype=float)[:2] - np.asarray(target_center, dtype=float)[:2]
            nv = float(np.hypot(vt[0], vt[1]))
            if nv < 0.88:
                base_target = np.array([float(target_center[0]) - 0.90 * d_xy[0],
                                        float(target_center[1]) - 0.90 * d_xy[1],
                                        float(base_pos[2])], dtype=float)
                log('approach: base_target clamped to 0.90 m shelf-normal standoff:', np.round(base_target, 3).tolist())
        except Exception:
            pass
        if not steps['lift_ee']:
            # lift failed: never advance on a stale TCP; use the geometric 0.90 m shelf standoff
            base_target = np.array([float(target_center[0]) - 0.90 * d_xy[0],
                                    float(target_center[1]) - 0.90 * d_xy[1],
                                    float(base_pos[2])], dtype=float)
            log('approach: lift_ee failed -> geometric base_target (0.90 m standoff):', np.round(base_target, 3).tolist())
        steps['drive_base_front'] = False
        steps['fallback_forward_delta_used'] = False
        steps['skipped_drive_base_front'] = False
        res_front = self._call_retry('drive_base(front)', planner.drive_base, base_target, tries=3)
        steps['drive_base_front'] = self._res_ok(res_front)
        if steps['drive_base_front']:
            # verify the base actually moved to the target (v13: drive_base returned success while the base
            # stayed at the shelf origin)
            try:
                bp_now = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
                err_xy = float(np.hypot(bp_now[0] - base_target[0], bp_now[1] - base_target[1]))
                steps['drive_base_front_err_m'] = round(err_xy, 3)
                if err_xy > 0.10:
                    log(f'approach: drive_base(front) reported success but base error is {err_xy:.3f} m -> fallback')
                    steps['drive_base_front'] = False
            except Exception:
                pass
        if not steps['drive_base_front']:
            steps['fallback_forward_delta_used'] = True
            goal_base_xy = np.asarray(base_target, dtype=float)[:2]
            for _ in range(18):
                bp = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
                to_b = goal_base_xy - bp[:2]
                dist_goal = float(np.hypot(to_b[0], to_b[1]))
                if dist_goal <= 0.03:
                    break
                M_b = np.asarray(u.agent.base_link.pose.sp.to_transformation_matrix(), dtype=float)
                h = np.array(M_b[:3, 0], dtype=float)
                h[2] = 0.0
                hn = float(np.linalg.norm(h))
                h = h / (hn if hn > 1e-9 else 1.0)
                ang = float(np.arctan2(h[0] * to_b[1] - h[1] * to_b[0], h[0] * to_b[0] + h[1] * to_b[1]))
                if abs(ang) > 0.2:
                    step_ang = float(np.clip(ang, -0.45, 0.45))
                    r = self._call_retry('rotate_z_delta(%.2f)' % step_ang, planner.rotate_z_delta, tries=2, delta=step_ang)
                    if not self._res_ok(r):
                        break
                    planner.planner.update_from_simulation()
                    continue
                step_delta = float(min(0.15, max(0.03, dist_goal)))
                r = self._call_retry('move_forward_delta(%.2f)' % step_delta, planner.move_forward_delta, delta=step_delta, tries=2)
                if not self._res_ok(r):
                    break
                planner.planner.update_from_simulation()
            planner.planner.update_from_simulation()
            try:
                bp_now = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
                steps['base_front_reached'] = bool(np.hypot(bp_now[0] - base_target[0], bp_now[1] - base_target[1]) <= 0.06)
            except Exception:
                pass
        v_view = target_center - u.agent.base_link.pose.sp.p
        v_view[2] = 0.0
        res = self._call_retry('rotate_base_z(target2)', planner.rotate_base_z, v_view, tries=3)
        rot2_ok = self._res_ok(res)
        if not rot2_ok:
            log('approach: rotate_base_z(target2) failed; trying chunked rotate_z_delta toward target')
            nav_rot2 = self._navigate_base_to(None, None, float(np.arctan2(v_view[1], v_view[0])))
            rot2_ok = bool(nav_rot2.get('ok')) and abs(float(nav_rot2.get('yaw_err', 9.0))) < 0.15
            log(f"approach: chunked rotation2 ok={rot2_ok} yaw_err={nav_rot2.get('yaw_err')}")
        steps['rotate_to_target2'] = bool(rot2_ok)
        planner.planner.update_from_simulation()
        log('approach: base pos after approach', np.round(u.agent.base_link.pose.sp.p, 3), 'steps', steps)

        FINGER_LENGTH = 0.04
        d_shelf = directions_to_shelf.copy()
        d_shelf[2] = 0.0
        n_a = float(np.linalg.norm(d_shelf))
        d_shelf = d_shelf / (n_a if n_a > 1e-9 else 1.0)
        target_closing = np.cross(d_shelf, [0.0, 0.0, 1.0])
        if articulated:
            approaching = d_shelf
            closing = target_closing
            grasp_center = target_center
        elif is_mesh_cylindrical(target_actor):
            approaching = d_shelf
            closing = target_closing
            grasp_center = target_center
        else:
            T_tcp = np.asarray(u.agent.tcp.pose.sp.to_transformation_matrix())
            tcp_appr = np.asarray(T_tcp[:3, 2], dtype=float)
            if float(np.dot(tcp_appr, d_shelf)) < 0.35:
                gi = compute_grasp_info_by_obb(obb, approaching=d_shelf, target_closing=target_closing,
                                               depth=FINGER_LENGTH)
            else:
                gi = compute_grasp_info_by_obb(obb, approaching=tcp_appr, target_closing=T_tcp[:3, 1],
                                               depth=FINGER_LENGTH)
            closing, grasp_center, approaching = gi['closing'], gi['center'], gi['approaching']
        grasp_pose = u.agent.build_grasp_pose(approaching, closing, grasp_center)
        self.grasp_pose = grasp_pose
        self.grasp_center = np.asarray(grasp_center, dtype=float)
        self.approaching = np.asarray(approaching, dtype=float)
        try:
            planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
                get_fcl_object_name(target_actor), True)
        except Exception:
            pass
        pre_grasp_pose = grasp_pose * sapien.Pose(p=[0.0, 0.0, -0.10])
        fm_pre = self._fast_move_to_pose(pre_grasp_pose, label='approach pre-grasp', n_init_qpos=10,
                                         planning_time=2.0, tries=2)
        legacy_used = False
        waypoint_used = False
        if not fm_pre.get('ok'):
            # chunked screw-servo: small preflighted Cartesian steps toward the pre-grasp pose
            wp = self._waypoint_move_to_pose(pre_grasp_pose, label='approach pre-grasp waypoint',
                                             max_steps=18, init_frac=0.3, min_frac=0.05)
            if wp.get('ok'):
                waypoint_used = True
                fm_pre = {'ok': True, 'method': 'waypoint_screw', 'status': 'Success',
                          'plan_s': wp.get('time_s'), 'waypoint': wp}
            else:
                log('approach: fast pre-grasp + waypoint failed -> legacy static_manipulation fallback (tries=1, n_init_qpos=120)')
                try:
                    planner.planner.update_from_simulation()
                except Exception:
                    pass
                try:
                    res_leg = self._call_retry('pre-grasp legacy', planner.static_manipulation, pre_grasp_pose,
                                               tries=1, n_init_qpos=120, disable_lift_joint=False)
                    legacy_used = self._res_ok(res_leg)
                except Exception as e:
                    log('approach: legacy pre-grasp fallback raised', repr(e))
                    legacy_used = False
                fm_pre['waypoint_fallback'] = wp
                fm_pre['legacy_fallback'] = bool(legacy_used)
                fm_pre['ok'] = bool(legacy_used)
                if legacy_used:
                    fm_pre['method'] = 'legacy_static_manipulation'
                    fm_pre['status'] = 'Success'
        steps['pre_grasp'] = bool(fm_pre.get('ok'))
        steps['pre_grasp_info'] = {k: fm_pre.get(k) for k in
                                   ('ok', 'method', 'status', 'legacy_fallback', 'screw_status', 'pose_status',
                                    'ik_status', 'plan_s', 'rrt_s', 'n_steps', 'attempts')}
        if waypoint_used and isinstance(fm_pre.get('waypoint'), dict):
            steps['pre_grasp_info']['waypoint_steps'] = len(fm_pre['waypoint'].get('steps', []))
            steps['pre_grasp_info']['waypoint_time_s'] = fm_pre['waypoint'].get('time_s')
        elif isinstance(fm_pre.get('waypoint_fallback'), dict):
            steps['pre_grasp_info']['waypoint_steps'] = len(fm_pre['waypoint_fallback'].get('steps', []))
            steps['pre_grasp_info']['waypoint_remaining_m'] = fm_pre['waypoint_fallback'].get('remaining_m')
        planner.planner.update_from_simulation()

        ok = bool(steps['drive_base_origin'] and steps['pre_grasp'] and
                  (steps['drive_base_front'] or steps['fallback_forward_delta_used'] or
                   steps.get('skipped_drive_base_front')))
        self.approached = ok
        return {
            'ok': ok,
            'steps': steps,
            'lift_ee_trials': lift_trials,
            'task_spec': self.spec.name,
            'target_actor': target_label,
            'target_name': self._current_target_name(),
            'target_obb_center': np.round(target_center, 3).tolist(),
            'base_pos': np.round(np.asarray(u.agent.base_link.pose.sp.p), 3).tolist(),
            'tcp_pos': np.round(np.asarray(u.agent.tcp.pose.sp.p), 3).tolist(),
            'grasp_pose_pos': np.round(np.asarray(grasp_pose.p), 3).tolist(),
            'grasp_approach_dir': np.round(self.approaching, 3).tolist(),
            'pre_grasp_reached': bool(steps['pre_grasp']),
            'elapsed_steps': self.elapsed_steps(),
            'time_s': round(time.time() - t_start, 1),
            'next': 'call solve_stage(1) and then execute_stage(1)',
        }

    # alias for compatibility
    tool_approach_shelf = tool_approach

    # ------------------------- solve / execute ------------------------- #
    def tool_solve_stage(self, stage, path_mode=None, **_):
        t_start = time.time()
        stage = int(stage)
        if self.meta is None:
            return {'ok': False, 'error': 'call observe() first'}
        stale = self._stale_meta_error()
        if stale:
            return {'ok': False, 'error': stale, 'next': 'call observe() then generate_constraints()'}
        if self.stage_fns is None:
            return {'ok': False, 'error': 'no constraints loaded; call generate_constraints() first'}
        num_stages = int(self.meta.get('num_stages') or 0)
        if not (1 <= stage <= num_stages):
            return {'ok': False, 'error': f'stage must be in 1..{num_stages}'}
        self._ensure_solvers()
        u = self.u
        is_grasp = self.meta['grasp_keypoints'][stage - 1] != -1
        if is_grasp:
            try:
                self.planner.open_gripper()
            except Exception as e:
                log('open_gripper failed:', repr(e))
        ee7 = self._get_ee7()
        kps = self._get_keypoint_positions()
        keypoints = np.vstack([ee7[:3], kps])
        movable = np.array([True] + [self._is_grasping_entity(self.entities[i]) for i in range(len(self.entities))])
        self.grasp_cache.clear()
        subgoal_fns = self.stage_fns[stage]['subgoal']
        path_fns = self.stage_fns[stage]['path']
        reset_joint_pos = np.zeros(8)
        approach_dir = self.approaching if self.approaching is not None else self._fallback_approach_dir()
        subgoal_mod.GRASP_PREFERRED_DIR = list(approach_dir)
        subgoal_mod.GRASP_AXIS_INDEX = 2

        best = None
        attempts = 0
        for attempt in range(1, 6):
            attempts = attempt
            np.random.seed((self.args.seed + 101 * attempt + stage * 7919) % (2 ** 31 - 1))
            sol_try, dbg_try = self.subgoal_solver.solve(
                ee7, keypoints, movable, subgoal_fns, path_fns,
                np.zeros((10, 10, 10)), np.zeros((1, 3)), is_grasp, reset_joint_pos, from_scratch=True)
            viol = dbg_try.get('subgoal_violation')
            viol_max = max(viol) if viol else 0.0
            if best is None or viol_max < best[0]:
                best = (viol_max, sol_try, dbg_try)
            ok_sol = (viol is None) or all(v <= self.solver_cfg['constraint_tolerance'] for v in viol)
            if ok_sol:
                break
            log(f'  Stage{stage} SubgoalSolver attempt {attempt} violation={viol} > tol, retrying...')
        _, sol, dbg = best
        sub_v = dbg.get('subgoal_violation')
        sub_v = None if sub_v is None else [float(v) for v in np.atleast_1d(sub_v)]

        mode = path_mode or getattr(self.args, 'path_solver', 'off')
        pth_info = None
        if mode in ('info', 'full'):
            try:
                pth, pdbg = self.path_solver.solve(
                    ee7, sol, keypoints, movable, path_fns,
                    np.zeros((10, 10, 10)), np.zeros((1, 3)), reset_joint_pos, from_scratch=True)
                pv = pdbg.get('path_violation')
                pth_info = {
                    'control_poses_shape': list(pth.shape),
                    'num_dense_poses': pdbg.get('num_poses'),
                    'path_violation_max': None if pv is None or len(pv) == 0 else float(np.max(pv)),
                }
            except Exception as e:
                pth_info = {'error': repr(e)}
        else:
            pth_info = {'skipped': True, 'mode': mode, 'note': 'PathSolver output is not used by the mplib executor'}
        pose = pose_from_xyz_xyzw(sol)
        self.solutions[stage] = pose
        log(f'solve_stage({stage}): pos={np.round(sol[:3], 3)} violation={sub_v} path={pth_info}')
        return {
            'ok': True,
            'stage': stage,
            'is_grasp_stage': bool(is_grasp),
            'sol_pos': np.round(np.asarray(sol[:3]), 4).tolist(),
            'sol_quat_xyzw': np.round(np.asarray(sol[3:7]), 4).tolist(),
            'subgoal_violation': sub_v,
            'solver_msg': str(dbg.get('msg')),
            'attempts': attempts,
            'keypoints': np.round(kps, 3).tolist(),
            'movable_mask': movable.tolist(),
            'path_solver': pth_info,
            'solve_time_s': round(time.time() - t_start, 1),
            'elapsed_steps': self.elapsed_steps(),
            'next': f'call execute_stage({stage}) to execute this solution',
        }

    def _goal_world_point(self):
        try:
            if (self.meta is not None) and (not getattr(self.spec, 'goal_dynamic', False)):
                gw = self.meta.get('goal_world_point')
                if gw is not None:
                    return np.asarray(gw, dtype=float)
            return self.spec.goal_world_point(self.u, self.target_actor_name)
        except Exception:
            return None

    def tool_execute_stage(self, stage, allow_fallback=True, **_):
        t_start = time.time()
        stage = int(stage)
        if self.meta is None:
            return {'ok': False, 'error': 'call observe()/generate_constraints() first'}
        stale = self._stale_meta_error()
        if stale:
            return {'ok': False, 'error': stale, 'next': 'call observe() then generate_constraints()'}
        if stage not in self.solutions:
            return {'ok': False, 'error': f'no solved solution for stage {stage}; call solve_stage({stage}) first'}
        u = self.u
        planner = self.planner
        target_pose = self.solutions[stage]
        is_grasp = self.meta['grasp_keypoints'][stage - 1] != -1
        is_release = self.meta['release_keypoints'][stage - 1] != -1
        try:
            target_actor = self._resolve_target_actor()
        except Exception:
            target_actor = None

        executed_pose = target_pose
        fallback_used = False
        fallback_reason = None
        moved = False
        refined_used = False
        refine_info = {}
        if is_grasp:
            if target_actor is None:
                return {'ok': False, 'error': 'no target actor resolved for grasp stage'}
            grasp_target_pose, refine_info = self._refined_grasp_pose(target_actor, target_pose)
            if refine_info.get('shift_xy') is not None and float(np.linalg.norm(refine_info['shift_xy'])) > 0.005:
                refined_used = True
            res_exec, wp_used, wp_err = self._move_to_pose(grasp_target_pose, f'Stage{stage} static_manipulation(refined)',
                                                           tries=3, n_init_qpos=200, disable_lift_joint=False)
            moved = self._res_ok(res_exec)
            if wp_used:
                refine_info['waypoint_fallback'] = {'err': wp_err}
            executed_pose = grasp_target_pose if moved else target_pose
            if (not moved) and refined_used:
                log(f'Stage{stage} refined grasp pose infeasible in mplib; trying raw solved pose')
                res_exec, wp2, wp2_err = self._move_to_pose(target_pose, f'Stage{stage} static_manipulation(raw)',
                                                           tries=3, n_init_qpos=200, disable_lift_joint=False)
                moved = self._res_ok(res_exec)
                executed_pose = target_pose
                if wp2:
                    refine_info['waypoint_fallback_raw'] = {'err': wp2_err}
            if (not moved) and bool(allow_fallback) and self.grasp_pose is not None:
                log(f'Stage{stage} ReKep grasp target infeasible in mplib; fallback to object-centered grasp pose')
                res_exec, wp3, wp3_err = self._move_to_pose(self.grasp_pose, f'Stage{stage} static_manipulation(fallback)',
                                                           tries=5, n_init_qpos=400, disable_lift_joint=False)
                executed_pose = self.grasp_pose
                fallback_used = True
                fallback_reason = 'mplib_infeasible'
                moved = self._res_ok(res_exec)
        else:
            res_exec, wp_used_ng, wp_err_ng = self._move_to_pose(
                target_pose, f'Stage{stage} static_manipulation', tries=3, n_init_qpos=200,
                disable_lift_joint=False, allow_orientation_fallback=True)
            executed_pose = target_pose
            moved = self._res_ok(res_exec)
        planner.planner.update_from_simulation()
        out = {
            'stage': stage, 'is_grasp_stage': bool(is_grasp), 'is_release_stage': bool(is_release),
            'moved_to_solution': bool(moved), 'fallback_used': bool(fallback_used),
            'refined_lateral_align': bool(refined_used),
            'refine_shift_xy': refine_info.get('shift_xy') if is_grasp else None,
            'executed_pos': np.round(np.asarray(executed_pose.p), 3).tolist(),
        }
        if not is_grasp and not is_release:
            if locals().get('wp_used_ng'):
                out['waypoint_fallback'] = {'err': wp_err_ng}
        if is_grasp:
            grasped = False
            out['grasped_after_close'] = False
            center_at_grasp = None
            if moved:
                try:
                    center_at_grasp = np.asarray(self._obb_center(target_actor), dtype=float)
                except Exception:
                    center_at_grasp = None
                planner.close_gripper()
                grasped = self._is_grasping_entity(target_actor)
                if not grasped:
                    planner.idle_steps(t=5)
                    grasped = self._is_grasping_entity(target_actor)
                    out['checked_after_idle'] = True
                out['grasped_after_close'] = bool(grasped)
            displaced = False
            if moved and (not grasped) and center_at_grasp is not None:
                try:
                    center_after = np.asarray(self._obb_center(target_actor), dtype=float)
                    shift = float(np.linalg.norm(center_after - center_at_grasp))
                    out['object_shift_after_failed_grasp'] = round(shift, 3)
                    if shift > 0.06 or (center_after[2] < center_at_grasp[2] - 0.15):
                        displaced = True
                except Exception:
                    pass
            if displaced:
                out['object_displaced'] = True
                out['hint'] = ('The failed grasp moved/knocked the target object (OBB shifted / fell). Do not keep retrying '
                               'the same grasp; call verify()/observe() to inspect the scene, or finish with an honest failure.')
            if (not grasped) and moved and (not displaced) and bool(allow_fallback) and (not fallback_used) and self.grasp_pose is not None:
                log(f'Stage{stage} grasp failed at solved pose (is_grasping=False); fallback to object-centered heuristic grasp pose')
                try:
                    planner.open_gripper()
                    try:
                        fresh_pose, fresh_appr = self._fresh_heuristic_grasp_pose(target_actor)
                        self.grasp_pose = fresh_pose
                        self.approaching = fresh_appr
                    except Exception as e:
                        log('fresh heuristic grasp pose failed; using stored grasp pose:', repr(e))
                    res_h, wph, wph_err = self._move_to_pose(self.grasp_pose, f'Stage{stage} heuristic_grasp_pose',
                                                             tries=3, n_init_qpos=300, disable_lift_joint=False)
                    if wph:
                        out['heuristic_waypoint_fallback'] = {'err': wph_err}
                    planner.planner.update_from_simulation()
                    if self._res_ok(res_h):
                        executed_pose = self.grasp_pose
                        fallback_used = True
                        fallback_reason = 'grasp_failed_at_solution'
                        out['fallback_used'] = True
                        out['fallback_reason'] = fallback_reason
                        out['executed_pos'] = np.round(np.asarray(executed_pose.p), 3).tolist()
                        planner.close_gripper()
                        grasped = self._is_grasping_entity(target_actor)
                        if not grasped:
                            planner.idle_steps(t=5)
                            grasped = self._is_grasping_entity(target_actor)
                            out['checked_after_idle'] = True
                        out['grasped_after_close'] = bool(grasped)
                except Exception as e:
                    out['heuristic_fallback_error'] = repr(e)
            if fallback_reason:
                out['fallback_reason'] = fallback_reason
            if grasped:
                try:
                    kw = {'name': get_fcl_object_name(target_actor),
                          'art_name': 'scene-0_ds_fetch_basket_1',
                          'link_id': planner.planner.move_group_link_id}
                    planner.planner.planning_world.attach_object(**kw)
                    planner.planner.update_from_simulation()
                    out['attached_to_planner'] = True
                    try:
                        if kw['name'] not in self._attached_names:
                            self._attached_names.append(kw['name'])
                    except Exception:
                        pass
                except Exception as e:
                    out['attach_error'] = repr(e)
                try:
                    lift_after = executed_pose * sapien.Pose(p=[0.06, 0.0, 0.0])
                    r = self._call_retry(f'Stage{stage} lift', planner.static_manipulation, lift_after,
                                         tries=3, n_init_qpos=200, disable_lift_joint=False)
                    out['lifted_ok'] = self._res_ok(r)
                    planner.planner.update_from_simulation()
                    # generic rule: retract the base only if the goal is robot-attached / near the base
                    # (e.g. basket); for fixed world goals above the shelf (board / shelf slot) keep reach.
                    do_retract = True
                    try:
                        gw = self._goal_world_point()
                        bp = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
                        if gw is not None and float(np.linalg.norm((np.asarray(gw) - bp)[:2])) > 0.75:
                            do_retract = False
                    except Exception:
                        pass
                    if do_retract:
                        r = self._call_retry('retract base', planner.move_forward_delta, tries=3, delta=-0.4)
                        out['retracted_base'] = self._res_ok(r)
                    else:
                        out['retracted_base'] = 'skipped_far_goal'
                    planner.planner.update_from_simulation()
                except Exception as e:
                    out['lift_retract_error'] = repr(e)
            out['ok'] = bool(grasped)
        elif is_release:
            if getattr(self.args, 'require_move_for_release', True) and not moved:
                out['ok'] = False
                out['error'] = 'failed to reach the release pose; keeping the grasp (gripper NOT opened)'
                out['suggestions'] = ['solve_stage(stage) again or generate_constraints(extra_hint=...) with an easier/lower release pose',
                                      'verify()', 'recover()/approach() and retry']
                out['elapsed_steps'] = self.elapsed_steps()
                out['time_s'] = round(time.time() - t_start, 1)
                log(f'execute_stage({stage}): release move FAILED; gripper kept closed')
                return out
            planner.open_gripper()
            out['detached_from_planner'] = self._detach_attached()
            goal_w = self._goal_world_point()
            waits = []
            max_chunks = 6
            for k in range(max_chunks):
                planner.idle_steps(t=5)
                pp = None
                if target_actor is not None:
                    try:
                        pp = np.asarray(target_actor.pose.sp.p)
                    except Exception:
                        pp = None
                bn = None
                if goal_w is not None and pp is not None:
                    bn = round(float(np.linalg.norm((pp - np.asarray(goal_w))[:2])), 3)
                waits.append({
                    'idle_steps': (k + 1) * 5,
                    'product_pos': np.round(pp, 3).tolist() if pp is not None else None,
                    'is_grasping': bool(self._is_grasping_entity(target_actor)) if target_actor is not None else False,
                    'goal_dist_xy': bn,
                })
                if getattr(self.args, 'adaptive_release', True):
                    ev_ok = False
                    if not getattr(self, 'is_composite', False):
                        try:
                            ev = u.evaluate()
                            ev_ok = bool(np.asarray(to_py(ev.get('success', [False]))).any())
                        except Exception:
                            ev_ok = False
                    static = self._robot_is_static()
                    # settled criterion: product must visibly be INSIDE the basket (not merely within the
                    # official +-0.2m evaluate tolerance while still falling above the rim)
                    dz = None
                    if pp is not None and goal_w is not None:
                        dz = float(pp[2] - np.asarray(goal_w, dtype=float)[2])
                    if bn is not None and dz is not None:
                        if bn <= 0.10 and dz <= 0.06 and static and k >= 1:
                            break
                    elif ev_ok and static and k >= 3:
                        break
            out['release_trace'] = waits
            out['release_idle_steps'] = len(waits) * 5
            if goal_w is not None and pp is not None:
                out['goal_target'] = np.round(np.asarray(goal_w), 3).tolist()
                out['goal_dist_xy'] = round(float(np.linalg.norm((pp - np.asarray(goal_w))[:2])), 3)
                out['product_pos'] = np.round(pp, 3).tolist()
            if self.spec.name == 'pick_to_basket' and goal_w is not None and pp is not None:
                out['basket_target'] = out.get('goal_target')
                out['xy_dist_to_basket_target'] = out.get('goal_dist_xy')
            out['ok'] = True
        else:
            out['ok'] = bool(moved)
        if out['ok']:
            self.executed_stages.add(stage)
        out['elapsed_steps'] = self.elapsed_steps()
        out['time_s'] = round(time.time() - t_start, 1)
        if not out['ok']:
            out['suggestions'] = ['call verify() to inspect state', 'retry execute_stage(stage)',
                                  'use recover(action=...) or approach() again']
        else:
            out['next'] = 'call verify()'
        log(f'execute_stage({stage}):', {k: out[k] for k in out if k in ('ok', 'moved_to_solution', 'grasped_after_close',
                                                                        'fallback_used', 'goal_dist_xy', 'xy_dist_to_basket_target')})
        return out

    # ------------------------- verify / nav / recover ------------------ #
    def tool_verify(self, **_):
        u = self.u
        out = {'ok': True}
        prev_idx = int(u.CUR_TASK_IDX) if getattr(self, 'is_composite', False) else 0
        # composite: evaluate() only returns the coarse success key of the current sub-task; also record the
        # sub-task's detailed evaluate() keys before it may switch to the next sub-task.
        if getattr(self, 'is_composite', False):
            try:
                n_sub = int(u.num_subtasks)
                if prev_idx < n_sub:
                    det = u.TASK_ENVS[prev_idx].evaluate(u)
                    out['current_subtask_evaluate'] = {k: to_py(v) for k, v in det.items()}
            except Exception as e:
                out['current_subtask_evaluate_error'] = repr(e)
        try:
            ev = u.evaluate()
            evd = {k: to_py(v) for k, v in ev.items()}
            out['evaluate'] = evd
            out['success'] = bool(np.asarray(evd.get('success', [False])).any())
            out['is_obj_placed'] = bool(np.asarray(evd['is_obj_placed']).any()) if 'is_obj_placed' in evd else None
            out['is_robot_static'] = bool(np.asarray(evd['is_robot_static']).any()) if 'is_robot_static' in evd else None
            out['is_non_target_displaced'] = (bool(np.asarray(evd['is_non_target_produncts_displaced']).any())
                                              if 'is_non_target_produncts_displaced' in evd else None)
            if getattr(self, 'is_composite', False):
                sl = evd.get('success_length', [0.0])
                out['success_length'] = float(np.asarray(sl).ravel()[0])
                out['task_flags'] = {k: bool(np.asarray(v).any()) for k, v in evd.items() if str(k).startswith('task_')}
        except Exception as e:
            out['evaluate_error'] = repr(e)
        switched = self._sync_spec()
        if getattr(self, 'is_composite', False):
            if switched and (int(u.CUR_TASK_IDX) != prev_idx):
                out['subtask_switched'] = True
            ci = self._composite_info()
            ci.pop('composite', None)
            out.update(ci)
            if out.get('is_grasping_target') and out.get('cur_task_idx', 0) > 0:
                out['hint'] = ('The sub-task just completed while the product is still held in the gripper. '
                               'Call recover(action="open_gripper") now (the gripper is above the basket) to release it '
                               'into the basket, then call observe() for the new target product.')
        if self.spec.family == 'pick_place':
            try:
                ta = self._resolve_target_actor()
                pos = np.asarray(ta.pose.sp.p)
                out['target_product'] = getattr(ta, 'name', None)
                out['target_pos'] = np.round(pos, 3).tolist()
                out['is_grasping_target'] = bool(self._is_grasping_entity(ta))
                goal_w = self._goal_world_point()
                if goal_w is not None:
                    out['goal_target'] = np.round(np.asarray(goal_w), 3).tolist()
                    out['goal_dist_xy'] = round(float(np.linalg.norm((pos - np.asarray(goal_w))[:2])), 3)
                    out['goal_dist_z'] = round(float(pos[2] - np.asarray(goal_w)[2]), 3)
                    if self.spec.name == 'pick_to_basket':
                        out['basket_target'] = out['goal_target']
                        out['basket_dist_xy'] = out['goal_dist_xy']
                        out['basket_dist_z'] = out['goal_dist_z']
            except Exception as e:
                out['geometry_error'] = repr(e)
        else:
            try:
                ss = self.spec.state_summary(u)
                out['task_state'] = ss
            except Exception as e:
                out['task_state_error'] = repr(e)
        out['task_spec'] = self.spec.name
        out['target_name'] = self._current_target_name()
        out['elapsed_steps'] = self.elapsed_steps()
        out['steps_remaining'] = self.steps_remaining()
        out['stages_executed'] = sorted(int(k) for k in self.executed_stages)
        return out

    def tool_navigate_to(self, x=None, y=None, yaw=None, **_):
        t_start = time.time()
        if x is None and y is None and yaw is None:
            return {'ok': False, 'error': 'give at least one of x, y, yaw'}
        res = self._navigate_base_to(None if x is None else float(x), None if y is None else float(y),
                                     None if yaw is None else float(yaw))
        res['time_s'] = round(time.time() - t_start, 1)
        res['elapsed_steps'] = self.elapsed_steps()
        return res

    def tool_turn(self, angle, **_):
        t_start = time.time()
        _p, cur_yaw = self._base_state()
        res = self._navigate_base_to(None, None, cur_yaw + float(angle))
        res['time_s'] = round(time.time() - t_start, 1)
        res['elapsed_steps'] = self.elapsed_steps()
        return res

    def tool_drive(self, delta, **_):
        t_start = time.time()
        delta = float(delta)
        planner = self.planner
        remaining = delta
        ok = True
        steps = []
        for _ in range(8):
            if abs(remaining) < 0.03:
                break
            step = float(np.clip(remaining, -0.2, 0.2))
            r = self._call_retry('move_forward_delta(%.2f)' % step, planner.move_forward_delta, tries=2, delta=step)
            steps.append([round(step, 2), bool(self._res_ok(r))])
            if not self._res_ok(r):
                ok = False
                break
            planner.planner.update_from_simulation()
            remaining -= step
        p, cur_yaw = self._base_state()
        return {'ok': bool(ok), 'action': 'drive', 'delta': delta, 'steps': steps,
                'base_pos': np.round(p, 3).tolist(), 'yaw': round(cur_yaw, 3),
                'time_s': round(time.time() - t_start, 1), 'elapsed_steps': self.elapsed_steps()}

    def tool_recover(self, action, delta=0.1, steps=10, **_):
        t_start = time.time()
        planner = self.planner
        action = str(action)
        try:
            if action == 'open_gripper':
                res = planner.open_gripper()
                try:
                    self._detach_attached()
                except Exception:
                    pass
            elif action == 'close_gripper':
                res = planner.close_gripper()
            elif action == 'move_base_forward':
                res = self._call_retry('move_forward_delta', planner.move_forward_delta, tries=2, delta=float(delta))
            elif action == 'idle':
                res = planner.idle_steps(t=int(steps))
            elif action == 'home_arm':
                if self._home_tcp_pose is None:
                    res = -1
                else:
                    hp, hq = self._home_tcp_pose
                    res = self._call_retry('home_arm', planner.static_manipulation,
                                           sapien.Pose(p=np.asarray(hp, dtype=float), q=np.asarray(hq, dtype=float)),
                                           tries=2, n_init_qpos=200, disable_lift_joint=False)
            elif action == 'retract_arm':
                tcp = self.u.agent.tcp.pose.sp
                M = np.asarray(self.u.agent.base_link.pose.sp.to_transformation_matrix())
                back_dir = -np.asarray(M[:3, 0], dtype=float)
                back_dir[2] = 0.0
                nb = float(np.linalg.norm(back_dir))
                if nb > 1e-9:
                    back_dir = back_dir / nb
                target_pose_r = sapien.Pose(p=np.asarray(tcp.p, dtype=float) + float(delta) * back_dir,
                                            q=np.asarray(tcp.q, dtype=float))
                res = planner.static_manipulation(target_pose_r, n_init_qpos=100, disable_lift_joint=False)
            elif action == 'refresh_planner':
                planner.planner.update_from_simulation()
                res = None
            else:
                return {'ok': False, 'error': f'unknown action {action!r}; choose: open_gripper, close_gripper, '
                                              f'move_base_forward, home_arm, retract_arm, idle, refresh_planner'}
            try:
                planner.planner.update_from_simulation()
            except Exception:
                pass
            ok = self._res_ok(res)
        except Exception as e:
            return {'ok': False, 'error': repr(e)}
        return {
            'ok': bool(ok), 'action': action,
            'base_pos': np.round(np.asarray(self.u.agent.base_link.pose.sp.p), 3).tolist(),
            'tcp_pos': np.round(np.asarray(self.u.agent.tcp.pose.sp.p), 3).tolist(),
            'elapsed_steps': self.elapsed_steps(),
            'time_s': round(time.time() - t_start, 1),
        }

    def tool_finish(self, success=False, summary='', **_):
        self.finished_info = {'success': bool(success), 'summary': str(summary)}
        log('finish:', self.finished_info)
        return {'ok': True, 'finished': True, 'elapsed_steps': self.elapsed_steps()}

    # ------------------------------------------------------------------ #
    def dispatch(self, name, args):
        aliases = {'look': 'observe', 'approach_shelf': 'approach'}
        name = aliases.get(name, name)
        fn = getattr(self, f'tool_{name}', None)
        if fn is None:
            return {'ok': False, 'error': f'unknown tool {name!r}'}, []
        if not isinstance(args, dict):
            args = {}
        try:
            res = fn(**args)
        except TypeError as e:
            return {'ok': False, 'error': f'bad arguments for {name}: {e}'}, []
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'ok': False, 'error': f'{name} raised {e!r}'}, []
        # state epoch: bump on successful state-changing tools (and always for motion primitives)
        _always_bump = {'approach', 'recover', 'navigate_to', 'turn', 'drive'}
        if (isinstance(res, dict) and res.get('ok')) or name in _always_bump:
            self.epoch += 1
        images = []
        if isinstance(res, dict) and res.get('image_file'):
            images.append(res['image_file'])
        return res, images

    def final_verify(self):
        return self.tool_verify()

    def flush_video(self):
        if self.args.save_video and self.video_name is not None:
            try:
                self.env.flush_video(self.video_name)
                path = os.path.join(self.args.video_dir, self.video_name + '.mp4')
                log('video flushed ->', path)
                return path
            except Exception as e:
                log('flush_video error:', repr(e))
        return None

    def close(self):
        try:
            self.env.close()
        except Exception as e:
            log('env.close error:', repr(e))
