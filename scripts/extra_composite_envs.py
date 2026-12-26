"""
Extra (non-official) composite task definitions for RUA experiments.

The official composite task `PickNiveaFantaStarsEnv` (Nivea -> Fanta -> Nestle Honey Stars)
has its 3rd sub-task on a box product (Nestle Honey Stars) whose grasp is problematic in
mplib.  These variants swap the 3rd sub-task for other registered PickToBasket envs
that exist in the `composite_pick_to_basket` scene (Duff beer can / Slam luncheon meat /
Nestle Fitness cereal box), keeping the same composite machinery.

Registered via `get_composite_task` (same as official PickNiveaFantaEnv etc.).
"""
from dsynth.envs.pick_to_basket import (
    PickToBasketContNiveaEnv,
    PickToBasketContFantaEnv,
    PickToBasketContStarsEnv,
    PickToBasketContNestleEnv,
    PickToBasketContSlamEnv,
    PickToBasketContDuffEnv,
)
from dsynth.envs.composite_tasks import get_composite_task

# 3 sub-tasks: Nivea -> Fanta -> Duff Beer Can (cylinder/can -> cylindrical grasp path)
PickNiveaFantaDuffEnv = get_composite_task(
    'PickNiveaFantaDuffEnv',
    PickToBasketContNiveaEnv, PickToBasketContFantaEnv, PickToBasketContDuffEnv)

# 3 sub-tasks: Nivea -> Fanta -> SLAM luncheon meat (can)
PickNiveaFantaSlamEnv = get_composite_task(
    'PickNiveaFantaSlamEnv',
    PickToBasketContNiveaEnv, PickToBasketContFantaEnv, PickToBasketContSlamEnv)

# 3 sub-tasks: Nivea -> Fanta -> Nestle Fitness Chocolate Cereals (box, top shelf)
PickNiveaFantaCerealEnv = get_composite_task(
    'PickNiveaFantaCerealEnv',
    PickToBasketContNiveaEnv, PickToBasketContFantaEnv, PickToBasketContNestleEnv)

# 2 sub-tasks (same as official PickNiveaFantaEnv, re-exported for convenience)
PickNiveaFantaEnv = get_composite_task(
    'PickNiveaFantaEnv',
    PickToBasketContNiveaEnv, PickToBasketContFantaEnv)

# C6: 4 sub-tasks chain: Nivea -> Fanta -> Duff -> Nestle Fitness (4 items)
PickNiveaFantaDuffNestleEnv = get_composite_task(
    'PickNiveaFantaDuffNestleEnv',
    PickToBasketContNiveaEnv, PickToBasketContFantaEnv, PickToBasketContDuffEnv, PickToBasketContNestleEnv)
