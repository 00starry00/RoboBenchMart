"""Declarative task specs for generic RUA.

A TaskSpec describes *what* the task is in terms of env-provided selectors —
never how the agent loop works.  Adding a new task family = adding a small spec
subclass here (or a config entry); the runtime / tools stay unchanged.

Spec API used by the toolbox:
  name / family / task_label
  target_name(u)
  target_actor_names(u, target_name)          (pick_place)
  goal_world_point(u, target_actor_name=None) (pick_place, optional)
  perception_roles(u, segmap, target_name)    -> {'goal_seg_sids': [...],
                                                   'synthetic': [{role, seg_id, entity,
                                                                  local_point, world_point}]}
  geometry_hints(u, target_name, goal_kp, num_kps) -> str for the constraint VLM
  success_description -> str for the agent prompt
  state_summary(u)                            -> task-specific state dict (e.g. door angle)
  planning_roles(u)                           -> roles dict exposed in observe receipt
"""
import numpy as np


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def _as_xyz(p):
    if p is None:
        return None
    if hasattr(p, 'detach'):
        p = p.detach().cpu().numpy()
    p = np.asarray(p, dtype=float)
    if p.ndim > 1:
        p = p[0]
    return p[:3]


def _pose_matrix(pose_like):
    sp = getattr(pose_like, 'sp', pose_like)
    if hasattr(sp, 'to_transformation_matrix'):
        M = sp.to_transformation_matrix()
        if hasattr(M, 'detach'):
            M = M.detach().cpu().numpy()
        M = np.asarray(M)
    else:
        M = np.asarray(sp)
    if M.ndim == 3:
        M = M[0]
    return M.astype(float)


def _pose_p(pose_like):
    p = getattr(pose_like, 'p', None)
    if p is not None:
        return _as_xyz(p)
    return _pose_matrix(pose_like)[:3, 3]


def _first_val(d, default=None):
    if d is None:
        return default
    if isinstance(d, dict):
        return next(iter(d.values()), default)
    if isinstance(d, (list, tuple)):
        return d[0] if d else default
    return d


def _match_seg_entity(segmap, ent):
    """Find the segmentation id (and matched seg entity) for an env entity object."""
    if ent is None:
        return None, None
    for sid, o in segmap.items():
        if o is ent:
            return int(sid), o
    nm = getattr(ent, 'name', None)
    try:
        p = _pose_p(getattr(ent, 'pose', None))
    except Exception:
        p = None
    best, best_d = None, 1e9
    for sid, o in segmap.items():
        if getattr(o, 'name', None) != nm:
            continue
        try:
            q = _pose_p(getattr(o, 'pose', None))
            d = float(np.linalg.norm((p - q))) if (p is not None and q is not None) else 0.0
        except Exception:
            d = 0.0
        if d < best_d:
            best, best_d = (int(sid), o), d
    if best is not None and best_d < 0.05:
        return best
    return None, None


def _segmap(u):
    return {int(sid): o for sid, o in u.segmentation_id_map.items()}


def _shelf_actor(u):
    """Return the active shelf/fixture actor for the current scene (generic)."""
    try:
        shelves = u.actors['fixtures']['shelves']
    except Exception:
        return None
    try:
        act = getattr(u, 'active_shelves', None)
        if act is not None:
            name = act[0][0]
            if name in shelves:
                return shelves[name]
    except Exception:
        pass
    # fallback: target_actor_name (doors)
    try:
        name = _first_val(getattr(u, 'target_actor_name', None))
        if name in shelves:
            return shelves[name]
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# base class
# --------------------------------------------------------------------------- #
class TaskSpec:
    name = 'generic'
    family = 'pick_place'
    task_label = 'generic task'
    goal_dynamic = False  # True if the goal region moves with the robot (e.g. attached basket)
    success_description = 'satisfy the environment success predicate (env.evaluate()["success"]).'

    def instruction(self, u):
        try:
            return u.language_instructions[0]
        except Exception:
            return ''

    def target_name(self, u):
        return None

    def target_actor_names(self, u, target_name):
        return []

    def goal_world_point(self, u, target_actor_name=None):
        return None

    def goal_label(self):
        return 'goal'

    def perception_roles(self, u, segmap, target_name, target_actor_name=None):
        return {'goal_seg_sids': [], 'synthetic': []}

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        return ''

    def state_summary(self, u):
        return {}

    def planning_roles(self, u, target_name):
        return {'target_role': 'target_object', 'goal_role': self.goal_label()}


# --------------------------------------------------------------------------- #
# pick & place family
# --------------------------------------------------------------------------- #
class PickPlaceSpec(TaskSpec):
    family = 'pick_place'
    success_description = ('the target object must end at the goal region, the robot must be static at the end, '
                           'and no non-target products may be displaced (see env.evaluate()).')

    def target_name(self, u):
        return _first_val(getattr(u, 'target_product_names', None))

    def target_actor_names(self, u, target_name):
        try:
            df = u.products_df[u.products_df['product_name'] == target_name]
            return list(df['actor_name'])
        except Exception:
            return []

    def _shelf_synthetic_goal(self, u, goal_world, role='goal_center'):
        """Bind a synthetic keypoint at the goal world point to the active shelf fixture actor."""
        shelf = _shelf_actor(u)
        if shelf is None or goal_world is None:
            return None
        try:
            M = _pose_matrix(shelf.pose)
            local = (np.linalg.inv(M) @ np.append(np.asarray(goal_world, dtype=float), 1.0))[:3]
        except Exception:
            return None
        segmap = _segmap(u)
        sid, ent = _match_seg_entity(segmap, shelf)
        return {'role': role, 'seg_id': sid, 'entity': ent if ent is not None else shelf,
                'local_point': np.asarray(local, dtype=float), 'world_point': np.asarray(goal_world, dtype=float),
                'include_in_mask': False}  # do not DINOv2-propose on the whole shelf mask

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        g = f'keypoint {goal_kp}' if goal_kp is not None else 'the goal keypoint'
        return (f"pick up the {target_name} and place it at the goal region ({g}). "
                f"Move the object to about 8 cm above {g} and release it there; avoid knocking other products.")


class PickToBasketSpec(PickPlaceSpec):
    name = 'pick_to_basket'
    task_label = 'PickToBasket (pick product -> robot basket)'
    goal_dynamic = True

    def goal_label(self):
        return 'basket'

    def goal_world_point(self, u, target_actor_name=None):
        try:
            p = u.calc_target_pose().p
            return _as_xyz(p)
        except Exception:
            return None

    def perception_roles(self, u, segmap, target_name, target_actor_name=None):
        basket_sids = [sid for sid, o in segmap.items()
                       if type(o).__name__ == 'Link' and 'basket' in (getattr(o, 'name', '') or '').lower()]
        syn = []
        if basket_sids:
            basket_ent = segmap[int(basket_sids[0])]
            try:
                M_b = _pose_matrix(basket_ent.pose)
                # local offset of the basket-opening centre in the ds_fetch_basket basket link frame
                local_center = np.array([0.3115, 0.2445, 0.22], dtype=float)
                world_center = (M_b @ np.append(local_center, 1.0))[:3]
                syn.append({'role': 'basket_opening_center', 'seg_id': int(basket_sids[0]),
                            'entity': basket_ent, 'local_point': local_center,
                            'world_point': world_center, 'include_in_mask': True})
            except Exception:
                pass
        return {'goal_seg_sids': [int(s) for s in basket_sids], 'synthetic': syn}

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        if goal_kp is not None:
            return (f"pick up the {target_name} from the shelf and put it into the basket attached to the robot. "
                    f"Important geometry: the basket is attached to the robot on its left side and keypoint {goal_kp} "
                    f"is the center of the basket opening. After grasping, move the product to 30 cm above keypoint {goal_kp} "
                    f"and release it there (do not lower the product down to the basket keypoint; release from 30 cm above it).")
        return (f"pick up the {target_name} from the shelf and put it into the basket attached to the robot's left side. "
                f"After grasping, move the product about 30 cm above the basket center opening keypoint and release it there.")


class MoveFromBoardToBoardSpec(PickPlaceSpec):
    name = 'move_from_board_to_board'
    task_label = 'MoveFromBoardToBoard (pick product -> empty board above)'

    def goal_label(self):
        return 'empty_board'

    def goal_world_point(self, u, target_actor_name=None):
        try:
            if target_actor_name is not None:
                p = u.calc_target_pose(target_actor_name).p
            else:
                p = u.calc_target_pose().p
            return _as_xyz(p)
        except Exception:
            return None

    def perception_roles(self, u, segmap, target_name, target_actor_name=None):
        goal_w = None
        if target_actor_name is not None:
            goal_w = self.goal_world_point(u, target_actor_name)
        if goal_w is None:
            names = self.target_actor_names(u, target_name)
            for nm in names:
                goal_w = self.goal_world_point(u, nm)
                if goal_w is not None:
                    break
        syn = []
        if goal_w is not None:
            s = self._shelf_synthetic_goal(u, goal_w, role='goal_center')
            if s is not None:
                syn.append(s)
        return {'goal_seg_sids': [], 'synthetic': syn}

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        g = f'keypoint {goal_kp}' if goal_kp is not None else 'the goal keypoint'
        return (f"pick up the {target_name} and place it on the empty board above it. The centre of the target placement "
                f"position is {g}. After grasping, move the product to about 6-10 cm above {g} and release it there; "
                f"do not knock other products.")


class PickFromFloorSpec(PickPlaceSpec):
    name = 'pick_from_floor'
    task_label = 'PickFromFloor (pick product from floor -> shelf)'

    def goal_label(self):
        return 'shelf_slot'

    def goal_world_point(self, u, target_actor_name=None):
        try:
            p = u.calc_target_pose().p
            return _as_xyz(p)
        except Exception:
            return None

    def perception_roles(self, u, segmap, target_name, target_actor_name=None):
        goal_w = self.goal_world_point(u, target_actor_name)
        syn = []
        if goal_w is not None:
            s = self._shelf_synthetic_goal(u, goal_w, role='goal_center')
            if s is not None:
                syn.append(s)
        return {'goal_seg_sids': [], 'synthetic': syn}

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        g = f'keypoint {goal_kp}' if goal_kp is not None else 'the goal keypoint'
        return (f"pick up the {target_name} from the floor and place it on the shelf at the goal region ({g}). "
                f"After grasping, move the product to about 6-10 cm above {g} and release it there; "
                f"avoid knocking other products.")


# --------------------------------------------------------------------------- #
# articulated (doors) family
# --------------------------------------------------------------------------- #
class ArticulatedDoorSpec(TaskSpec):
    family = 'articulated'
    task_label = 'Open/Close door (articulated)'
    close = False
    target_angle_open = 1.57

    def __init__(self, close=False):
        self.close = bool(close)

    @property
    def success_description(self):
        key = 'is_door_closed' if self.close else 'is_door_opened'
        return (f'the target door must reach its {"closed" if self.close else "open"} configuration '
                f'(env.evaluate()["{key}"]) and the robot must be static at the end.')

    def _door_info(self, u):
        raise NotImplementedError

    def target_name(self, u):
        try:
            info = self._door_info(u)
            return info.get('label')
        except Exception:
            return 'door'

    def target_actor_names(self, u, target_name):
        return []

    def goal_world_point(self, u, target_actor_name=None):
        return None

    def goal_label(self):
        return 'target door'

    def state_summary(self, u):
        try:
            info = self._door_info(u)
            if not info:
                return {}
            joint = info.get('joint')
            q = None
            try:
                q = float(np.asarray(joint.qpos.detach().cpu()).ravel()[0])
            except Exception:
                pass
            return {'door_joint_qpos': q,
                    'target_joint_qpos': info.get('target_angle'),
                    'door_motion': 'close' if self.close else 'open'}
        except Exception:
            return {}

    def perception_roles(self, u, segmap, target_name, target_actor_name=None):
        try:
            info = self._door_info(u)
        except Exception:
            return {'goal_seg_sids': [], 'synthetic': []}
        if not info:
            return {'goal_seg_sids': [], 'synthetic': []}
        handle = info.get('handle')
        door = info.get('door')
        handle_sid, handle_seg_ent = _match_seg_entity(segmap, handle)
        door_sid, door_seg_ent = _match_seg_entity(segmap, door)
        goal_sids = [s for s in (door_sid,) if s is not None]
        syn = []
        try:
            hp = _pose_p(handle.pose)
            syn.append({'role': 'door_handle', 'seg_id': handle_sid,
                        'entity': handle_seg_ent if handle_seg_ent is not None else handle,
                        'local_point': np.zeros(3), 'world_point': np.asarray(hp, dtype=float),
                        'include_in_mask': True})
        except Exception:
            pass
        try:
            dp = _pose_p(door.pose)
            syn.append({'role': 'door_hinge_anchor', 'seg_id': door_sid,
                        'entity': door_seg_ent if door_seg_ent is not None else door,
                        'local_point': np.zeros(3), 'world_point': np.asarray(dp, dtype=float),
                        'include_in_mask': False})
        except Exception:
            pass
        return {'goal_seg_sids': goal_sids, 'synthetic': syn}

    def geometry_hints(self, u, target_name, goal_kp, num_kps):
        # roles are described in the generic instruction; specifics can be added per spec
        verb = 'close' if self.close else 'open'
        return (f"{verb} the target door. Keypoints include the door handle and a door/hinge anchor keypoint. "
                f"Grasp the handle keypoint, then move the end-effector along the arc around the hinge anchor keypoint "
                f"(keep the end-effector at constant distance from the hinge) to {verb} the door, and release it when done.")


class ShowcaseDoorSpec(ArticulatedDoorSpec):
    name = 'showcase_door'
    task_label = 'Showcase open/close'

    def _door_info(self, u):
        actor_name = _first_val(getattr(u, 'target_actor_name', None))
        door_name = _first_val(getattr(u, 'target_door_names', None))
        if actor_name is None or door_name is None:
            return None
        show = u.actors['fixtures']['shelves'][actor_name]
        idx = u.DOOR_NAMES_2_IDX[door_name]
        handle = show.links_map[f'door{idx}_handle_link']
        door = show.links_map[f'door{idx}_link']
        joint = show.joints_map[f'door{idx}_link_joint']
        return {'actor_name': actor_name, 'door_idx': idx, 'door_name': door_name,
                'show': show, 'handle': handle, 'door': door,
                'joint': joint, 'target_angle': 1.57, 'label': f'{door_name} door handle'}


class FridgeDoorSpec(ArticulatedDoorSpec):
    name = 'fridge_door'
    task_label = 'Fridge open/close'

    def _door_info(self, u):
        actor_name = _first_val(getattr(u, 'target_actor_name', None))
        if actor_name is None:
            return None
        show = u.actors['fixtures']['shelves'][actor_name]
        handle = show.links_map.get('handle')
        door = show.links_map.get('right_cover')
        joint = show.joints_map.get('right_cover_joint')
        if handle is None or door is None or joint is None:
            return None
        return {'actor_name': actor_name, 'show': show, 'handle': handle, 'door': door,
                'joint': joint, 'target_angle': 0.624, 'label': 'fridge door handle'}


# --------------------------------------------------------------------------- #
# resolver
# --------------------------------------------------------------------------- #
SPEC_CLASSES = [
    ('PickToBasket', PickToBasketSpec),
    ('MoveFromBoardToBoard', MoveFromBoardToBoardSpec),
    ('PickFromFloor', PickFromFloorSpec),
    ('Showcase', ShowcaseDoorSpec),
    ('Fridge', FridgeDoorSpec),
]


def make_spec_for_class_name(cls_name):
    close = 'Close' in cls_name
    for key, cls in SPEC_CLASSES:
        if key in cls_name:
            spec = cls()
            if isinstance(spec, ArticulatedDoorSpec):
                spec.close = close
            return spec
    return PickPlaceSpec()


def resolve_task_spec(u):
    """Resolve the TaskSpec for the *current* (sub)task from env attributes."""
    composite = bool(getattr(u, 'num_subtasks', None)) and hasattr(u, 'CUR_TASK_IDX')
    if composite:
        idx = int(u.CUR_TASK_IDX)
        envs = list(getattr(u, 'TASK_ENVS', []))
        idx = min(max(idx, 0), max(len(envs) - 1, 0))
        cls_name = envs[idx].__name__ if envs else type(u).__name__
    else:
        cls_name = type(u).__name__
    spec = make_spec_for_class_name(cls_name)
    spec.env_class_name = cls_name
    return spec
