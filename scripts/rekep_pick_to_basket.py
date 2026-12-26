"""
ReKep-style constraint-based policy adapter for RoboBenchMart (ManiSkill/SAPIEN).

This script ports ReKep's core ideas (keypoints + relational constraint functions +
SubgoalSolver optimization with collision/grasp/consistency costs) to the
RoboBenchMart retail PickToBasket task:
  - Stage 1 (grasp):   subgoal constraint aligns EE with target product keypoint
  - Stage 2 (place):   subgoal constraint moves target product keypoint above
                       the basket keypoint; path constraint keeps grasping
  - Stage 3 (release): release at basket
Low-level base/arm execution is delegated to RoboBenchMart's mplib-based
FetchMotionPlanningSapienSolver (used by the official scripted expert).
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
import transform_utils as T  # quaternion convention: xyzw
from subgoal_solver import SubgoalSolver
import subgoal_solver as subgoal_mod
from path_solver import PathSolver

T0 = time.time()
def log(*a):
    print(f'[RekepRBM {time.time()-T0:7.1f}s]', *a, flush=True)

class DummyIK:
    """IK placeholder: we skip ReKep's Lula-reachability term and leave collision-free
    arm trajectory planning to mplib (RoboBenchMart's official executor)."""
    def __init__(self, qpos):
        self.qpos = np.asarray(qpos, dtype=float)
    def solve(self, target_pose_homo, max_iterations=20, initial_joint_pos=None, **kwargs):
        return SimpleNamespace(num_descents=0, success=True, position_error=0.0,
                               cspace_position=self.qpos)

def sp_pos_quat_xyzw(pose, agent_tcp=False):
    """Return (pos (3,), quat_xyzw (4,)) from a ManiSkill/sapien pose."""
    sp = pose.sp if agent_tcp else pose
    M = np.asarray(sp.to_transformation_matrix())
    if M.ndim == 3:
        M = M[0]
    return np.concatenate([sp.p, Rot.from_matrix(M[:3, :3]).as_quat()])


def call_retry(name, fn, *args, tries=5, **kwargs):
    """mplib planning can fail stochastically; retry with world refresh."""
    last = -1
    for attempt in range(tries):
        try:
            res = fn(*args, **kwargs)
        except Exception as e:
            log(f'  {name} attempt {attempt+1} raised {e!r}')
            res = -1
        ok = not (isinstance(res, int) and res == -1)
        if ok:
            if attempt > 0:
                log(f'  {name} ok on attempt {attempt+1}')
            return res
        last = res
        log(f'  {name} attempt {attempt+1}/{tries} FAILED, retrying...')
        try:
            planner_ref[0].planner.update_from_simulation()
        except Exception:
            pass
        time.sleep(0.5)
    return last

planner_ref = [None]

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
    ap.add_argument('--max-stage', type=int, default=3)
    ap.add_argument('--robot-init-pose-seed', type=int, default=None)
    ap.add_argument('--out-dir', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rekep_rbm_logs'))
    ap.add_argument('--sampling-maxfun', type=int, default=800)
    ap.add_argument('--maxiter', type=int, default=80)
    ap.add_argument('--save-video', action='store_true')
    ap.add_argument('--video-dir', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rekep_rbm_videos'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log('creating env', args.env_id, args.scene_dir, 'seed', args.seed)
    env = gym.make(args.env_id, robot_uids='ds_fetch_basket',
                   config_dir_path=args.scene_dir,
                   num_envs=1, control_mode='pd_joint_pos',
                   obs_mode='none',
                   render_mode='rgb_array',
                   viewer_camera_configs={'shader_pack': 'default'},
                   human_render_camera_configs={'shader_pack': 'default'},
                   parallel_in_single_scene=False)
    if args.save_video:
        os.makedirs(args.video_dir, exist_ok=True)
        traj_name = time.strftime('rekep_%Y%m%d_%H%M%S') + f'_seed{args.seed}'
        env = RecordEpisode(env, output_dir=args.video_dir, trajectory_name=traj_name,
                            save_video=True, source_type='Policy',
                            source_desc='ReKep constraint policy',
                            video_fps=30, record_reward=False, save_on_reset=False)
        log('RecordEpisode enabled:', args.video_dir, traj_name)
    reset_options = {'reconfigure': True}
    if args.robot_init_pose_seed is not None:
        reset_options['robot_init_pose_seed'] = args.robot_init_pose_seed
    obs, info = env.reset(seed=args.seed, options=reset_options)
    u = env.unwrapped
    log('env reset done; target names:', u.target_product_names,
        '| language:', u.language_instructions)

    planner = FetchMotionPlanningSapienSolver(
        env, debug=False, vis=False, base_pose=u.agent.robot.pose,
        visualize_target_grasp_pose=False, print_env_info=False,
        disable_actors_collision=False, verbose=False)
    planner_ref[0] = planner

    # ------------------------------------------------------------------ #
    # 0) pick nearest target product actor + base approach (same as expert)
    # ------------------------------------------------------------------ #
    base_p = u.agent.base_link.pose.sp.p
    best = None
    for an in u.target_products_df['actor_name']:
        a = u.actors['products'][an]
        p = a.pose.sp.p
        d = np.linalg.norm((p - base_p)[:2])
        if best is None or d < best[0]:
            best = (d, an, a)
    _, target_actor_name, target_actor = best
    log('selected target actor', target_actor_name, 'dist', round(best[0], 3))

    obb = get_actor_obb(target_actor)
    target_center = np.array(obb.primitive.transform)[:3, 3]
    log('target obb center', np.round(target_center, 3), 'actor pose', np.round(target_actor.pose.sp.p, 3))

    def get_actor_matrix():
        M = target_actor.pose.to_transformation_matrix().detach().cpu().numpy()
        if M.ndim == 3:
            M = M[0]
        return M
    M0 = get_actor_matrix()
    local_center_h = np.linalg.inv(M0) @ np.append(target_center, 1.0)

    def get_product_keypoint():
        M = get_actor_matrix()
        return (M @ local_center_h)[:3]

    def get_basket_keypoint():
        return u.calc_target_pose().p[0].detach().cpu().numpy().astype(float)

    def get_ee_pose7():
        return sp_pos_quat_xyzw(u.agent.tcp.pose, agent_tcp=True)

    directions_to_shelf = np.asarray(u.directions_to_shelf[0], dtype=float)
    shelf_name = u.active_shelves[0][0]
    shelf_pose = u.actors['fixtures']['shelves'][shelf_name].pose.sp
    origin = shelf_pose.p - 1.4 * directions_to_shelf

    log('base approach: drive_base to origin')
    res = call_retry('drive_base(origin)', planner.drive_base, origin)
    view_to_target = target_center - u.agent.base_link.pose.sp.p
    view_to_target[2] = 0.
    res = call_retry('rotate_base_z(target)', planner.rotate_base_z, view_to_target)
    planner.planner.update_from_simulation()

    log('base approach: lift EE')
    tcp_p, tcp_q = u.agent.tcp.pose.sp.p, u.agent.tcp.pose.sp.q
    lift_ee_pos = np.array(tcp_p); lift_ee_pos[2] = target_center[2]
    lift_ee_pose = sapien.Pose(p=lift_ee_pos, q=tcp_q) * sapien.Pose(p=[0, 0, 0.4])
    res = call_retry('static_manipulation(lift)', planner.static_manipulation, lift_ee_pose, n_init_qpos=50, disable_lift_joint=False)
    planner.planner.update_from_simulation()

    log('base approach: move base 0.15m in front of target')
    tcp_c = np.asarray(u.agent.tcp.pose.sp.p, dtype=float)
    trans = target_center - tcp_c; trans[2] = 0.
    base_pos = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
    base_target = base_pos + (1 - 0.15 / np.linalg.norm(trans)) * trans
    res = call_retry('drive_base(front)', planner.drive_base, base_target)
    v2 = target_center - u.agent.base_link.pose.sp.p; v2[2] = 0.
    res = call_retry('rotate_base_z(target2)', planner.rotate_base_z, v2)
    planner.planner.update_from_simulation()
    base_now2 = u.agent.base_link.pose.sp.p
    log('base pose after approach', np.round(base_now2, 3), 'xy dist to target center', round(float(np.linalg.norm((target_center - base_now2)[:2])), 3))

    # ------------------------------------------------------------------ #
    # build grasp target with RoboBenchMart's official grasp heuristic
    # ------------------------------------------------------------------ #
    FINGER_LENGTH = 0.04
    if is_mesh_cylindrical(target_actor):
        approaching = directions_to_shelf.copy(); approaching[2] = 0.
        approaching = approaching / np.linalg.norm(approaching)
        closing = np.cross(approaching, [0., 0., 1.])
        grasp_center = target_center
    else:
        T_tcp = np.asarray(u.agent.tcp.pose.sp.to_transformation_matrix())
        grasp_info = compute_grasp_info_by_obb(
            obb, approaching=T_tcp[:3, 2], target_closing=T_tcp[:3, 1], depth=FINGER_LENGTH)
        closing, grasp_center, approaching = (grasp_info['closing'], grasp_info['center'], grasp_info['approaching'])
    grasp_pose = u.agent.build_grasp_pose(approaching, closing, grasp_center)
    log('grasp pose p', np.round(grasp_pose.p, 3), 'q(wxyz)', np.round(grasp_pose.q, 3))

    planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
        get_fcl_object_name(target_actor), True)

    pre_grasp_pose = grasp_pose * sapien.Pose(p=[0., 0., -0.10])
    log('move to pre-grasp')
    res = call_retry('static_manipulation(pre-grasp)', planner.static_manipulation, pre_grasp_pose, n_init_qpos=400, disable_lift_joint=False)
    planner.planner.update_from_simulation()
    log('EE at pre-grasp:', np.round(get_ee_pose7()[:3], 3))

    # ------------------------------------------------------------------ #
    # ReKep solver setup
    # ------------------------------------------------------------------ #
    base_now = np.asarray(u.agent.base_link.pose.sp.p, dtype=float)
    bounds_min = np.array([base_now[0] - 1.5, base_now[1] - 1.0, 0.02])
    bounds_max = np.array([base_now[0] + 1.5, base_now[1] + 2.0, 1.6])
    solver_cfg = {
        'bounds_min': bounds_min, 'bounds_max': bounds_max,
        'sampling_maxfun': args.sampling_maxfun,
        'max_collision_points': 60,
        'constraint_tolerance': 1e-2,
        'minimizer_options': {'maxiter': args.maxiter},
        'opt_pos_step_size': 0.20, 'opt_rot_step_size': 0.78,
        'opt_interpolate_pos_step_size': 0.02, 'opt_interpolate_rot_step_size': 0.10,
    }
    reset_joint_pos = np.zeros(8)
    ik_solver = DummyIK(reset_joint_pos)
    log('initializing ReKep SubgoalSolver (global search maxfun=%d, SLSQP maxiter=%d)' % (args.sampling_maxfun, args.maxiter))
    subgoal_solver = SubgoalSolver(solver_cfg, ik_solver, reset_joint_pos)
    log('SubgoalSolver ready; initializing ReKep PathSolver')
    path_solver = PathSolver(solver_cfg, ik_solver, reset_joint_pos)
    log('PathSolver ready')

    dummy_sdf = np.zeros((10, 10, 10))
    dummy_collision = np.zeros((1, 3))
    def is_grasping_target():
        try:
            return bool(u.agent.is_grasping(target_actor).any().item())
        except Exception:
            return False

    # --- Stage 1: grasp (subgoal constraint: align EE with product keypoint) ---
    ee7 = get_ee_pose7()
    kps = np.vstack([get_product_keypoint(), get_basket_keypoint()])
    keypoints0 = np.vstack([ee7[:3], kps])
    movable0 = np.array([True, False, False])
    def stage1_subgoal(ee, kps_):
        return np.linalg.norm(ee - kps_[0])
    subgoal_mod.GRASP_PREFERRED_DIR = list(approaching)
    subgoal_mod.GRASP_AXIS_INDEX = 2  # ManiSkill Fetch TCP frame: z = approaching axis
    log('Stage1 ReKep solving: target product kp', np.round(kps[0], 3))
    sol1, dbg1 = subgoal_solver.solve(
        ee7, keypoints0, movable0,
        [stage1_subgoal], [], dummy_sdf, dummy_collision,
        is_grasp_stage=True, initial_joint_pos=reset_joint_pos, from_scratch=True)
    log('Stage1 sol pos', np.round(sol1[:3], 3), 'quat_xyzw', np.round(sol1[3:], 3),
        '| constraint violation', dbg1.get('subgoal_violation'), '| total_cost', round(dbg1.get('total_cost', -1), 4),
        '| msg', dbg1.get('msg'))
    try:
        path1, pdbg1 = path_solver.solve(ee7, sol1, keypoints0, movable0, [], dummy_sdf, dummy_collision,
                                         reset_joint_pos, from_scratch=True)
        log('Stage1 ReKep PathSolver: control poses', path1.shape,
            '| dense poses', pdbg1.get('num_poses'), '| path_len_cost', round(pdbg1.get('path_length_cost', -1), 4),
            '| msg', pdbg1.get('msg'))
    except Exception as e:
        log('Stage1 PathSolver error:', repr(e))

    if args.max_stage >= 1:
        grasp_target_pose = pose_from_xyz_xyzw(sol1)
        log('execute ReKep grasp pose via mplib')
        res = call_retry('static_manipulation(rekep grasp)', planner.static_manipulation, grasp_target_pose, n_init_qpos=200, disable_lift_joint=False)
        log('close gripper')
        planner.close_gripper()
        log('  is_grasping(target) =', is_grasping_target())
        if not is_grasping_target():
            log('WARNING: is_grasping False after close; try a few idle steps')
            planner.idle_steps(t=5)
            log('  is_grasping(target) =', is_grasping_target())
        try:
            kw = {"name": get_fcl_object_name(target_actor),
                  "art_name": 'scene-0_ds_fetch_basket_1',
                  "link_id": planner.planner.move_group_link_id}
            planner.planner.planning_world.attach_object(**kw)
            log('attached target object to planning world')
        except Exception as e:
            log('attach_object failed:', repr(e))
        planner.planner.update_from_simulation()

    if args.max_stage < 2:
        log('max-stage < 2, stop after stage 1')
        if args.save_video:
            env.flush_video(str(args.seed)); log('video flushed')
        env.close(); return

    # --- Lift & retract (as official expert) ---
    log('lift product & retract base')
    try:
        lift_pose = grasp_pose * sapien.Pose(p=[0.06, 0.0, 0.0])
        res = call_retry('lift', planner.static_manipulation, lift_pose, n_init_qpos=200, disable_lift_joint=False)
        planner.planner.update_from_simulation()
        res = call_retry('move_forward_delta(-0.4)', planner.move_forward_delta, delta=-0.4)
        planner.planner.update_from_simulation()
    except Exception as e:
        log('lift/retract error:', repr(e))

    # --- Stage 2: place (subgoal: product kp above basket kp; path: keep grasping) ---
    ee7 = get_ee_pose7()
    kps = np.vstack([get_product_keypoint(), get_basket_keypoint()])
    keypoints2 = np.vstack([ee7[:3], kps])
    movable2 = np.array([True, True, False])
    above = np.array([0., 0., 0.35])
    def stage2_subgoal(ee, kps_):
        return np.linalg.norm(kps_[0] - (kps_[1] + above))
    grasping_now = is_grasping_target()  # ReKep's grasp cost is env-state based (constant across candidate poses)
    log('grasping before stage2:', grasping_now)
    def stage2_path(ee, kps_):
        return 0.0 if grasping_now else 1.0
    log('Stage2 ReKep solving: product kp', np.round(kps[0], 3), 'basket kp', np.round(kps[1], 3))
    sol2, dbg2 = subgoal_solver.solve(
        ee7, keypoints2, movable2,
        [stage2_subgoal], [stage2_path], dummy_sdf, dummy_collision,
        is_grasp_stage=False, initial_joint_pos=reset_joint_pos, from_scratch=False)
    log('Stage2 sol pos', np.round(sol2[:3], 3), 'quat_xyzw', np.round(sol2[3:], 3),
        '| subgoal_violation', dbg2.get('subgoal_violation'),
        '| path_violation', dbg2.get('path_violation'),
        '| total_cost', round(dbg2.get('total_cost', -1), 4))
    try:
        path2, pdbg2 = path_solver.solve(ee7, sol2, keypoints2, movable2, [stage2_path], dummy_sdf, dummy_collision,
                                         reset_joint_pos, from_scratch=True)
        log('Stage2 ReKep PathSolver: control poses', path2.shape,
            '| dense poses', pdbg2.get('num_poses'), '| path_len_cost', round(pdbg2.get('path_length_cost', -1), 4),
            '| path_violation', pdbg2.get('path_violation'), '| msg', pdbg2.get('msg'))
    except Exception as e:
        log('Stage2 PathSolver error:', repr(e))

    log('execute ReKep place pose via mplib')
    place_pose = pose_from_xyz_xyzw(sol2)
    res = call_retry('static_manipulation(rekep place)', planner.static_manipulation, place_pose, n_init_qpos=100, disable_lift_joint=False)

    # --- Stage 3: release ---
    log('Stage3 release: open gripper + idle')
    planner.open_gripper()
    planner.idle_steps(t=30)
    ev = u.evaluate()
    log('FINAL evaluate:', {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ev.items()})
    log('success =', bool(ev['success'].any().item()))
    if args.save_video:
        env.flush_video(str(args.seed))
        log('video flushed to', args.video_dir)
    env.close()

if __name__ == '__main__':
    main()
