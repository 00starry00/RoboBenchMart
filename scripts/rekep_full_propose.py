"""
Full ReKep stage A: task-relevant keypoint proposal on RoboBenchMart PickToBasket.

Runs real KeypointProposer (DINOv2 + PCA + KMeans + MeanShift) on a camera RGB-D
observation with segmentation masks restricted to the target product instance and
the robot basket (the shelf contains 122 product instances; restricting masks is
an adaptation for cluttered retail scenes so the VLM sees a small keypoint set).

Outputs query_img.png + metadata.json (with per-keypoint entity bindings) to
outputs/rekep_full_query/seed{seed}/
"""
import os, sys, time, json, argparse
from pathlib import Path
import numpy as np
import torch
import cv2

os.environ.setdefault('VK_ICD_FILENAMES', '/etc/vulkan/icd.d/nvidia_icd.json')
os.environ.setdefault('MS_ASSET_DIR', os.path.expanduser('~/.maniskill'))
os.environ.setdefault('TORCH_HOME', os.path.expanduser('~/.torch'))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _REKEP_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'scripts'))

import gymnasium as gym
from dsynth.envs import *
from dsynth.robots import *
from rekep_full_keypoint_proposal import KeypointProposer

def log(*a):
    print(f'[RekepFull propose {time.strftime("%H:%M:%S")}]', *a, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42000)
    ap.add_argument('--env-id', type=str, default='PickToBasketContNiveaEnv')
    ap.add_argument('--scene-dir', type=str, default=os.path.join(_REPO_ROOT, 'demo_envs', 'test_unseen_items_pick_to_basket'))
    ap.add_argument('--query-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rekep_full_query'))
    ap.add_argument('--camera', type=str, default='auto')
    ap.add_argument('--num-candidates', type=int, default=5)
    ap.add_argument('--min-dist', type=float, default=0.06)
    ap.add_argument('--out-suffix', type=str, default='')
    args = ap.parse_args()

    qdir = os.path.join(args.query_root, f'seed{args.seed}{args.out_suffix}')
    os.makedirs(qdir, exist_ok=True)

    log('creating env for observation', args.env_id, 'seed', args.seed)
    env = gym.make(args.env_id, robot_uids='ds_fetch_basket',
                   config_dir_path=args.scene_dir,
                   num_envs=1, control_mode='pd_joint_pos',
                   obs_mode='rgb+depth+segmentation',
                   render_mode='rgb_array',
                   viewer_camera_configs={'shader_pack': 'default'},
                   human_render_camera_configs={'shader_pack': 'default'},
                   parallel_in_single_scene=False)
    obs, info = env.reset(seed=args.seed, options={'reconfigure': True})
    u = env.unwrapped
    log('reset done. language:', u.language_instructions, 'target:', u.target_product_names)

    target_name = list(u.target_product_names.values())[0]
    target_df = u.products_df[u.products_df['product_name'] == target_name]
    log('target product name:', target_name, 'instances in scene:', len(target_df))

    # map seg id -> entity
    segmap = {int(sid): o for sid, o in u.segmentation_id_map.items()}
    name2sid = {}
    for sid, o in segmap.items():
        nm = getattr(o, 'name', None)
        if nm is not None:
            name2sid[nm] = sid

    target_actor_names = list(target_df['actor_name'])
    target_sids = {name2sid[n]: n for n in target_actor_names if n in name2sid}
    basket_sids = [sid for sid, o in segmap.items() if type(o).__name__ == 'Link' and 'basket' in getattr(o, 'name', '').lower()]
    log('target seg ids found:', len(target_sids), '/', len(target_actor_names), 'basket seg ids:', basket_sids)

    cameras = [args.camera] if args.camera != 'auto' else ['left_base_camera_link', 'right_base_camera_link', 'fetch_hand']
    base_p = u.agent.base_link.pose.sp.p
    candidates = []
    for cam in cameras:
        sd = obs['sensor_data'][cam]
        seg_np = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
        ids, cnt = np.unique(seg_np, return_counts=True)
        cnt_map = {int(i): int(c) for i, c in zip(ids, cnt)}
        basket_px = max([cnt_map.get(b, 0) for b in basket_sids] or [0])
        for tsid, tname in target_sids.items():
            tpx = cnt_map.get(tsid, 0)
            try:
                apos = u.actors['products'][tname].pose.sp.p
                dist = float(np.linalg.norm((apos - base_p)[:2]))
            except Exception:
                dist = 1e9
            candidates.append((cam, int(tsid), tname, int(tpx), int(basket_px), dist))
        log(f'  camera {cam}: basket_px={basket_px}, best target_px=', max([cnt_map.get(t, 0) for t in target_sids] or [0]))
    valid = [c for c in candidates if c[3] >= 10 and c[4] >= 10]
    if valid:
        # prefer the target instance nearest to the robot base (same as official scripted expert)
        valid.sort(key=lambda c: (c[5], -c[3]))
        cam, target_sid, target_actor_name, tpx, bpx, dist = valid[0]
    else:
        candidates.sort(key=lambda c: (-min(c[3], c[4]), -c[3]))
        cam, target_sid, target_actor_name, tpx, bpx, dist = candidates[0]
    log('selected camera:', cam, '| target actor:', target_actor_name, 'px=', tpx, '| basket px=', bpx, '| dist_to_base=', round(dist, 3))
    if tpx < 10 or bpx < 10:
        log('WARNING: target or basket pixels are very small; keypoint proposal may be poor')

    sd = obs['sensor_data'][cam]
    sp = obs['sensor_param'][cam]
    rgb_t = sd['rgb'][0]                                    # (H,W,3) uint8 torch
    depth = sd['depth'][0, :, :, 0].detach().cpu().numpy().astype(np.float32) / 1000.0  # meters
    seg = sd['segmentation'][0, :, :, 0].detach().cpu().numpy()
    K = sp['intrinsic_cv'][0].detach().cpu().numpy().astype(np.float64)
    E = sp['extrinsic_cv'][0].detach().cpu().numpy().astype(np.float64)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    H, W = depth.shape
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    pts_cam = np.stack([(uu - cx) / fx * depth, (vv - cy) / fy * depth, depth], axis=-1)
    R, t = E[:3, :3], E[:3, 3]
    points = (pts_cam - t) @ R   # world points: R^T (p_cam - t), row-vector form
    points = points.astype(np.float64)

    # restrict masks to target product + basket
    keep_ids = {int(target_sid)} | {int(b) for b in basket_sids}
    seg_f = np.zeros_like(seg)
    for sid in keep_ids:
        seg_f[seg == sid] = sid
    sel = seg_f > 0
    log('selected mask px:', int(sel.sum()), 'valid depth px:', int((sel & (depth > 0) & (depth < 10)).sum()))
    sel_pts = points[sel & (depth > 0) & (depth < 10)]
    if sel_pts.shape[0] < 10:
        log('ERROR: too few valid 3D points in selected masks'); env.close(); return
    bounds_min = sel_pts.min(0) - np.array([0.08, 0.08, 0.08])
    bounds_max = sel_pts.max(0) + np.array([0.08, 0.08, 0.08])
    log('dynamic bounds:', np.round(bounds_min, 3), np.round(bounds_max, 3))

    cfg = {
        'num_candidates_per_mask': args.num_candidates,
        'min_dist_bt_keypoints': args.min_dist,
        'max_mask_ratio': 0.5,
        'device': 'cuda',
        'bounds_min': bounds_min.tolist(),
        'bounds_max': bounds_max.tolist(),
        'seed': 0,
    }
    log('running KeypointProposer (DINOv2 + PCA + KMeans + MeanShift)...')
    t0 = time.time()
    proposer = KeypointProposer(cfg)
    seg_t = torch.from_numpy(seg_f)
    kps, projected, rigid_ids = proposer.get_keypoints(rgb_t, points, seg_t)
    log(f'KeypointProposer done in {time.time()-t0:.1f}s: {len(kps)} keypoints')
    if len(kps) == 0:
        log('ERROR: no keypoints proposed'); env.close(); return

    bindings = []
    for i, (kp, rid) in enumerate(zip(kps, rigid_ids)):
        uid = int(proposer._last_uids[int(rid)])
        obj = segmap.get(uid, None)
        if obj is None:
            bindings.append({'kp': i, 'seg_id': uid, 'entity_type': 'None', 'name': None,
                             'local_point': kp.tolist()})
            log(f'  kp{i}: pos={np.round(kp,3)} uid={uid} entity=None')
            continue
        etype = type(obj).__name__
        ename = getattr(obj, 'name', None)
        try:
            M = np.asarray(obj.pose.to_transformation_matrix().detach().cpu().numpy())
            if M.ndim == 3: M = M[0]
            local = (np.linalg.inv(M) @ np.append(kp, 1.0))[:3]
        except Exception as e:
            log('  binding pose error', etype, ename, repr(e)); local = kp
        bindings.append({'kp': i, 'seg_id': uid, 'entity_type': etype, 'name': ename,
                         'local_point': np.asarray(local).tolist()})
        log(f'  kp{i}: pos={np.round(kp,3)} -> {etype}:{ename}')

    # append a synthetic keypoint at the basket opening center (so VLM drops into the basket, not on its rim)
    basket_center_kp = None
    try:
        if len(basket_sids) > 0:
            basket_ent = segmap.get(int(basket_sids[0]), None)
            if basket_ent is not None:
                M_b = np.asarray(basket_ent.pose.to_transformation_matrix().detach().cpu().numpy())
                if M_b.ndim == 3: M_b = M_b[0]
                # basket_full.obj bounds in basket-link frame: x[0.149,0.474] y[0.078,0.411] z[0.102,0.262]
                local_center = np.array([0.3115, 0.2445, 0.22])
                world_center = (M_b @ np.append(local_center, 1.0))[:3]
                p_cam = R @ world_center + t
                if p_cam[2] > 0.05:
                    uv = K @ p_cam
                    u_px, v_px = uv[0] / uv[2], uv[1] / uv[2]
                    if 0 <= u_px < W and 0 <= v_px < H:
                        idx = int(len(kps))
                        txt = str(idx); tl = len(txt); bw = 30 + 10 * (tl - 1); bh = 30
                        x1, y1 = int(u_px - bw // 2), int(v_px - bh // 2)
                        x2, y2 = int(u_px + bw // 2), int(v_px + bh // 2)
                        cv2.rectangle(projected, (x1, y1), (x2, y2), (255, 255, 255), -1)
                        cv2.rectangle(projected, (x1, y1), (x2, y2), (0, 0, 0), 2)
                        cv2.putText(projected, txt, (x1 + 5, y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                        kps = np.vstack([kps, world_center])
                        bindings.append({'kp': idx, 'seg_id': int(basket_sids[0]), 'entity_type': 'Link',
                                         'name': getattr(basket_ent, 'name', 'basket'),
                                         'local_point': local_center.tolist()})
                        basket_center_kp = idx
                        log(f'  kp{idx}: pos={np.round(world_center,3)} -> Link:basket [synthetic basket-opening center] uv=({u_px:.1f},{v_px:.1f})')
                    else:
                        log('basket center projects outside image; skip synthetic keypoint')
                else:
                    log('basket center behind camera; skip synthetic keypoint')
    except Exception as e:
        log('basket center keypoint error:', repr(e))

    # save query files
    cv2.imwrite(os.path.join(qdir, 'query_img.png'), projected[..., ::-1])
    cv2.imwrite(os.path.join(qdir, 'raw_img.png'), rgb_t.detach().cpu().numpy()[..., ::-1])
    metadata = {
        'init_keypoint_positions': np.asarray(kps).tolist(),
        'num_keypoints': int(len(kps)),
        'bindings': bindings,
        'seed': args.seed,
        'env_id': args.env_id,
        'scene_dir': args.scene_dir,
        'camera': cam,
        'instruction': u.language_instructions[0],
        'target_product_name': target_name,
        'target_actor_name': target_actor_name,
        'basket_seg_ids': [int(b) for b in basket_sids],
        'basket_center_kp': basket_center_kp,
        'bounds_min': bounds_min.tolist(),
        'bounds_max': bounds_max.tolist(),
    }
    with open(os.path.join(qdir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    log('saved query to', qdir, '| query_img.png + metadata.json')
    env.close()

if __name__ == '__main__':
    main()
