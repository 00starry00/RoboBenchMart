"""
Full ReKep stage B: execute VLM-generated constraints on RoboBenchMart PickToBasket.

Loads outputs/rekep_full_query/seed{seed}/ containing:
  query_img.png, metadata.json (with bindings, num_stages, grasp/release_keypoints),
  stage{k}_subgoal_constraints.txt, stage{k}_path_constraints.txt  (written by VLM step)
and runs:
  - keypoint tracking via entity bindings (Actor/Link pose tracking)
  - ReKep SubgoalSolver + optional PathSolver per stage
  - RoboBenchMart official mplib FetchMotionPlanningSapienSolver for low-level execution
"""
import argparse, os, sys, time, json
from types import SimpleNamespace

import numpy as np
import sapien
import torch
from scipy.spatial.transform import Rotation as Rot

os.environ.setdefault('VK_ICD_FILENAMES', '/etc/vulkan/icd.d/nvidia_icd.json')
os.environ.setdefault('MS_ASSET_DIR', os.path.expanduser('~/.maniskill'))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
sys.path.insert(0, _REPO_ROOT)

import gymnasium as gym
from dsynth.envs import *
from dsynth.robots import *
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver
from dsynth.planning.utils import get_fcl_object_name, is_mesh_cylindrical
from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb, get_actor_obb)
from mani_skill.utils.wrappers.record import RecordEpisode

sys.path.insert(0, _REKEP_ROOT)
import transform_utils as T
from subgoal_solver import SubgoalSolver
import subgoal_solver as subgoal_mod
from path_solver import PathSolver
from utils import load_functions_from_txt

T0 = time.time()
def log(*a):
    print(f'[RekepFull exec {time.time()-T0:7.1f}s]', *a, flush=True)

class DummyIK:
    def __init__(self, qpos):
        self.qpos = np.asarray(qpos, dtype=float)
    def solve(self, target_pose_homo, max_iterations=20, initial_joint_pos=None, **kwargs):
        return SimpleNamespace(num_descents=0, success=True, position_error=0.0,
                               cspace_position=self.qpos)

def sp_pos_quat_xyzw(pose, agent_tcp=False):
    sp = pose.sp if agent_tcp else pose
    M = np.asarray(sp.to_transformation_matrix())
    if M.ndim == 3: M = M[0]
    return np.concatenate([sp.p, Rot.from_matrix(M[:3, :3]).as_quat()])

def pose_from_xyz_xyzw(sol):
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(sol[3:7]).as_matrix()
    M[:3, 3] = sol[:3]
    return sapien.Pose(M)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42000)
    ap.add_argument('--env-id', type=str, default='PickToBasketContNiveaEnv')
    ap.add_argument('--scene-dir', type=str, default=os.path.join(_REPO_ROOT, 'demo_envs', 'test_unseen_items_pick_to_basket'))
    ap.add_argument('--query-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rekep_full_query'))
    ap.add_argument('--query-suffix', type=str, default='')
    ap.add_argument('--robot-init-pose-seed', type=int, default=None)
    ap.add_argument('--sampling-maxfun', type=int, default=800)
    ap.add_argument('--maxiter', type=int, default=80)
    ap.add_argument('--use-path-solver', action='store_true', default=True)
    ap.add_argument('--base-distance', type=float, default=0.15)
    ap.add_argument('--save-video', action='store_true')
    ap.add_argument('--video-dir', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rekep_full_videos'))
    args = ap.parse_args()

    np.random.seed(args.seed % (2**31 - 1))
    torch.manual_seed(args.seed % (2**31 - 1))
    qdir = os.path.join(args.query_root, f'seed{args.seed}{args.query_suffix}')
    meta_path = os.path.join(qdir, 'metadata.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(meta_path)
    meta = json.load(open(meta_path))
    num_stages = meta.get('num_stages')
    grasp_keypoints = meta.get('grasp_keypoints')
    release_keypoints = meta.get('release_keypoints')
    if num_stages is None or grasp_keypoints is None or release_keypoints is None:
        raise RuntimeError('metadata missing VLM fields (num_stages/grasp_keypoints/release_keypoints)')
    bindings = meta['bindings']
    log('loaded query:', qdir, '| num_stages', num_stages, '| grasp_kps', grasp_keypoints,
        '| release_kps', release_keypoints, '| num_keypoints', meta['num_keypoints'])

    env = gym.make(args.env_id, robot_uids='ds_fetch_basket',
                   config_dir_path=args.scene_dir,
                   num_envs=1, control_mode='pd_joint_pos', obs_mode='none',
                   render_mode='rgb_array',
                   viewer_camera_configs={'shader_pack': 'default'},
                   human_render_camera_configs={'shader_pack': 'default'},
                   parallel_in_single_scene=False)
    if args.save_video:
        os.makedirs(args.video_dir, exist_ok=True)
        traj_name = time.strftime('rekepfull_%Y%m%d_%H%M%S') + f'_seed{args.seed}'
        env = RecordEpisode(env, output_dir=args.video_dir, trajectory_name=traj_name,
                            save_video=True, source_type='Policy',
                            source_desc='ReKep full pipeline (DINOv2 keypoints + VLM constraints)',
                            video_fps=30, record_reward=False, save_on_reset=False)
        log('RecordEpisode:', args.video_dir, traj_name)
    reset_options = {'reconfigure': True}
    if args.robot_init_pose_seed is not None:
        reset_options['robot_init_pose_seed'] = args.robot_init_pose_seed
    obs, info = env.reset(seed=args.seed, options=reset_options)
    u = env.unwrapped
    log('env reset done, language:', u.language_instructions)

    # resolve entities from bindings (name lookup first, seg_id fallback)
    segmap = {int(sid): o for sid, o in u.segmentation_id_map.items()}
    name2ent = {}
    for sid, o in segmap.items():
        nm = getattr(o, 'name', None)
        if nm is not None:
            name2ent.setdefault(nm, o)
    entities = []
    for b in bindings:
        ent = name2ent.get(b.get('name'), None)
        if ent is None or type(ent).__name__ != b.get('entity_type'):
            ent = segmap.get(int(b['seg_id']), None)
        if ent is None:
            raise RuntimeError(f'cannot resolve entity for binding {b}')
        entities.append(ent)
        log(f'  kp{b["kp"]}: {b["entity_type"]}:{b["name"]} -> resolved {type(ent).__name__}:{getattr(ent,"name",None)}')

    def entity_matrix(ent):
        M = np.asarray(ent.pose.to_transformation_matrix().detach().cpu().numpy())
        if M.ndim == 3: M = M[0]
        return M

    def get_keypoint_positions():
        kps = []
        for b in bindings:
            ent = entities[int(b['kp'])]
            M = entity_matrix(ent)
            kp = (M @ np.append(np.asarray(b['local_point'], dtype=float), 1.0))[:3]
            kps.append(kp)
        return np.array(kps)

    def is_grasping_entity(ent):
        if type(ent).__name__ == 'Actor':
            try:
                return bool(u.agent.is_grasping(ent).any().item())
            except Exception:
                return False
        return False

    # grasping keypoint -> target product actor
    gk0 = int(grasp_keypoints[0]) if num_stages > 0 and grasp_keypoints[0] != -1 else None
    target_actor = None; target_actor_name = meta.get('target_actor_name')
    if gk0 is not None and gk0 < len(entities) and type(entities[gk0]).__name__ == 'Actor':
        target_actor = entities[gk0]; target_actor_name = target_actor.name
    if target_actor is None:
        target_actor = u.actors['products'][target_actor_name]
    log('target actor for grasping:', target_actor_name)

    # cache grasp cost per solve (is_grasping does not depend on candidate pose)
    grasp_cache = {}
    def get_grasping_cost_by_keypoint_idx(i):
        i = int(i)
        if i not in grasp_cache:
            grasp_cache[i] = 0.0 if is_grasping_entity(entities[i]) else 1.0
        return grasp_cache[i]

    # load VLM constraint functions
    stage_fns = {}
    for s in range(1, num_stages + 1):
        d = {}
        for typ in ['subgoal', 'path']:
            path = os.path.join(qdir, f'stage{s}_{typ}_constraints.txt')
            d[typ] = load_functions_from_txt(path, get_grasping_cost_by_keypoint_idx) if os.path.exists(path) else []
        stage_fns[s] = d
        log(f'  stage{s}: subgoal={len(d["subgoal"])} path={len(d["path"])} constraints')

    # planner
    planner = FetchMotionPlanningSapienSolver(
        env, debug=False, vis=False, base_pose=u.agent.robot.pose,
        visualize_target_grasp_pose=False, print_env_info=False,
        disable_actors_collision=False, verbose=False)
    planner_ref = [planner]
    def call_retry(name, fn, *args, tries=5, **kwargs):
        last = -1
        for attempt in range(tries):
            try:
                res = fn(*args, **kwargs)
            except Exception as e:
                log(f'  {name} attempt {attempt+1} raised {e!r}')
                res = -1
            ok = not (isinstance(res, int) and res == -1)
            if ok:
                if attempt > 0: log(f'  {name} ok on attempt {attempt+1}')
                return res
            last = res
            log(f'  {name} attempt {attempt+1}/{tries} FAILED, retrying...')
            try: planner.planner.update_from_simulation()
            except Exception: pass
            time.sleep(0.5)
        return last

    def get_ee7():
        return sp_pos_quat_xyzw(u.agent.tcp.pose, agent_tcp=True)

    # ------------------------------------------------------------------ #
    # base approach + pre-grasp orientation (same low-level helper as before)
    # ------------------------------------------------------------------ #
    obb = get_actor_obb(target_actor)
    target_center = np.array(obb.primitive.transform)[:3, 3]
    log('target obb center', np.round(target_center, 3))
    directions_to_shelf = np.asarray(u.directions_to_shelf[0], dtype=float)
    shelf_name = u.active_shelves[0][0]
    shelf_pose = u.actors['fixtures']['shelves'][shelf_name].pose.sp
    origin = shelf_pose.p - 1.4 * directions_to_shelf
    call_retry('drive_base(origin)', planner.drive_base, origin)
    v = target_center - u.agent.base_link.pose.sp.p; v[2] = 0.
    call_retry('rotate_base_z(target)', planner.rotate_base_z, v)
    planner.planner.update_from_simulation()
    tcp_p, tcp_q = u.agent.tcp.pose.sp.p, u.agent.tcp.pose.sp.q
    lift_pos = np.array(tcp_p); lift_pos[2] = target_center[2]
    lift_pose = sapien.Pose(p=lift_pos, q=tcp_q) * sapien.Pose(p=[0, 0, 0.4])
    call_retry('lift EE', planner.static_manipulation, lift_pose, n_init_qpos=50, disable_lift_joint=False)
    planner.planner.update_from_simulation()
    trans = target_center - np.asarray(u.agent.tcp.pose.sp.p, dtype=float); trans[2] = 0.
    base_pos = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
    base_target = base_pos + (1 - args.base_distance / np.linalg.norm(trans)) * trans
    res_front = call_retry('drive_base(front)', planner.drive_base, base_target, tries=5)
    if isinstance(res_front, int) and res_front == -1:
        log('drive_base(front) failed; fallback to incremental move_forward_delta')
        for _ in range(3):
            r = call_retry('move_forward_delta(0.12)', planner.move_forward_delta, delta=0.12, tries=3)
            if isinstance(r, int) and r == -1:
                break
        planner.planner.update_from_simulation()
    v2 = target_center - u.agent.base_link.pose.sp.p; v2[2] = 0.
    call_retry('rotate_base_z(target2)', planner.rotate_base_z, v2)
    planner.planner.update_from_simulation()
    log('base pose after approach', np.round(u.agent.base_link.pose.sp.p, 3))

    FINGER_LENGTH = 0.04
    if is_mesh_cylindrical(target_actor):
        approaching = directions_to_shelf.copy(); approaching[2] = 0.
        approaching = approaching / np.linalg.norm(approaching)
        closing = np.cross(approaching, [0., 0., 1.])
        grasp_center = target_center
    else:
        T_tcp = np.asarray(u.agent.tcp.pose.sp.to_transformation_matrix())
        gi = compute_grasp_info_by_obb(obb, approaching=T_tcp[:3, 2], target_closing=T_tcp[:3, 1], depth=FINGER_LENGTH)
        closing, grasp_center, approaching = gi['closing'], gi['center'], gi['approaching']
    grasp_pose = u.agent.build_grasp_pose(approaching, closing, grasp_center)
    planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
        get_fcl_object_name(target_actor), True)
    pre_grasp_pose = grasp_pose * sapien.Pose(p=[0., 0., -0.10])
    call_retry('pre-grasp', planner.static_manipulation, pre_grasp_pose, n_init_qpos=400, disable_lift_joint=False)
    planner.planner.update_from_simulation()
    log('EE at pre-grasp:', np.round(get_ee7()[:3], 3))

    # ReKep solvers
    bmin = np.array(meta['bounds_min']); bmax = np.array(meta['bounds_max'])
    # expand slightly to be safe for optimization bounds
    bmin = bmin - 0.2; bmax = bmax + 0.2
    solver_cfg = {
        'bounds_min': bmin, 'bounds_max': bmax,
        'sampling_maxfun': args.sampling_maxfun, 'max_collision_points': 60,
        'constraint_tolerance': 1e-2, 'minimizer_options': {'maxiter': args.maxiter},
        'opt_pos_step_size': 0.20, 'opt_rot_step_size': 0.78,
        'opt_interpolate_pos_step_size': 0.02, 'opt_interpolate_rot_step_size': 0.10,
    }
    reset_joint_pos = np.zeros(8)
    ik_solver = DummyIK(reset_joint_pos)
    log('initializing ReKep SubgoalSolver + PathSolver')
    subgoal_solver = SubgoalSolver(solver_cfg, ik_solver, reset_joint_pos)
    if args.use_path_solver:
        # skip PathSolver._warmup (expensive dual_annealing with large maxfun); set attributes directly
        path_solver = PathSolver.__new__(PathSolver)
        path_solver.config = solver_cfg
        path_solver.ik_solver = ik_solver
        path_solver.reset_joint_pos = reset_joint_pos
        path_solver.last_opt_result = None
    else:
        path_solver = None
    log('solvers ready')
    dummy_sdf = np.zeros((10, 10, 10)); dummy_collision = np.zeros((1, 3))
    subgoal_mod.GRASP_PREFERRED_DIR = list(approaching)
    subgoal_mod.GRASP_AXIS_INDEX = 2

    # ------------------------------------------------------------------ #
    # generic stage loop driven by VLM metadata + constraint files
    # ------------------------------------------------------------------ #
    for s in range(1, num_stages + 1):
        is_grasp = grasp_keypoints[s-1] != -1
        is_release = release_keypoints[s-1] != -1
        log(f'================ STAGE {s}/{num_stages} (grasp={is_grasp}, release={is_release}) ================')
        if is_grasp:
            try: planner.open_gripper()
            except Exception: pass
        ee7 = get_ee7()
        kps = get_keypoint_positions()
        keypoints = np.vstack([ee7[:3], kps])
        movable = np.array([True] + [is_grasping_entity(entities[i]) for i in range(len(entities))])
        log('keypoints:', np.round(kps, 3).tolist(), 'movable:', movable.tolist())
        grasp_cache.clear()
        subgoal_fns = stage_fns[s]['subgoal']; path_fns = stage_fns[s]['path']
        best = None
        for attempt in range(1, 6):
            np.random.seed((args.seed + 101 * attempt + s * 7919) % (2**31 - 1))
            sol_try, dbg_try = subgoal_solver.solve(ee7, keypoints, movable, subgoal_fns, path_fns,
                                                    dummy_sdf, dummy_collision, is_grasp, reset_joint_pos,
                                                    from_scratch=True)
            viol = dbg_try.get('subgoal_violation')
            viol_max = max(viol) if viol else 0.0
            if best is None or viol_max < best[0]:
                best = (viol_max, sol_try, dbg_try)
            ok = (viol is None) or all(v <= solver_cfg['constraint_tolerance'] for v in viol)
            if ok:
                break
            log(f'  Stage{s} SubgoalSolver attempt {attempt} violation={viol} > tol, retrying...')
        _, sol, dbg = best
        log(f'Stage{s} SubgoalSolver sol pos={np.round(sol[:3], 3)} quat_xyzw={np.round(sol[3:], 3)} '
            f'| subgoal_violation={dbg.get("subgoal_violation")} | path_violation={dbg.get("path_violation")} '
            f'| msg={dbg.get("msg")}')
        if path_solver is not None:
            try:
                pth, pdbg = path_solver.solve(ee7, sol, keypoints, movable, path_fns,
                                              dummy_sdf, dummy_collision, reset_joint_pos,
                                              from_scratch=True)
                log(f'Stage{s} PathSolver control poses={pth.shape} dense={pdbg.get("num_poses")} '
                    f'| path_violation={None if pdbg.get("path_violation") is None else np.round(np.max(pdbg["path_violation"]), 4)}')
            except Exception as e:
                log('PathSolver error:', repr(e))

        target_pose = pose_from_xyz_xyzw(sol)
        executed_pose = target_pose
        res_exec = call_retry(f'Stage{s} static_manipulation', planner.static_manipulation, target_pose,
                              n_init_qpos=200, disable_lift_joint=False, tries=3)
        if isinstance(res_exec, int) and res_exec == -1 and is_grasp:
            log(f'Stage{s} ReKep grasp target infeasible in mplib (neighbor collision?); fallback to object-centered grasp pose')
            res_exec = call_retry(f'Stage{s} static_manipulation(fallback)', planner.static_manipulation, grasp_pose,
                                  n_init_qpos=400, disable_lift_joint=False, tries=5)
            executed_pose = grasp_pose
        planner.planner.update_from_simulation()

        if is_grasp:
            planner.close_gripper()
            grasped = is_grasping_entity(target_actor)
            log('  after close: is_grasping(target)=', grasped)
            if not grasped:
                planner.idle_steps(t=5)
                log('  after idle: is_grasping(target)=', is_grasping_entity(target_actor))
            try:
                kw = {"name": get_fcl_object_name(target_actor),
                      "art_name": 'scene-0_ds_fetch_basket_1',
                      "link_id": planner.planner.move_group_link_id}
                planner.planner.planning_world.attach_object(**kw)
                planner.planner.update_from_simulation()
                log('  attached object to planning world')
            except Exception as e:
                log('  attach_object error:', repr(e))
            # lift + retract base (as official expert)
            try:
                lift_after = executed_pose * sapien.Pose(p=[0.06, 0.0, 0.0])
                call_retry(f'Stage{s} lift', planner.static_manipulation, lift_after,
                           n_init_qpos=200, disable_lift_joint=False)
                planner.planner.update_from_simulation()
                call_retry('retract base', planner.move_forward_delta, delta=-0.4)
                planner.planner.update_from_simulation()
            except Exception as e:
                log('  lift/retract error:', repr(e))
        if is_release:
            log('  release: open gripper + idle')
            planner.open_gripper()
            for k in range(6):
                planner.idle_steps(t=5)
                log(f'  release+{(k+1)*5} steps: product_pos={np.round(target_actor.pose.sp.p, 3)} '
                    f'basket_target={np.round(u.calc_target_pose().p[0].detach().cpu().numpy(), 3)} '
                    f'is_grasping={is_grasping_entity(target_actor)}')

    ev = u.evaluate()
    log('FINAL evaluate:', {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in ev.items()})
    log('success =', bool(ev['success'].any().item()))
    if args.save_video:
        env.flush_video(str(args.seed))
        log('video flushed to', args.video_dir)
    env.close()

if __name__ == '__main__':
    main()
