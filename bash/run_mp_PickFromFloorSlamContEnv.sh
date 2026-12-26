#! /bin/bash

DATA_PATH="${DATA_PATH:-.}"

python scripts/run_mp.py -e PickFromFloorSlamContEnv --scene-dir \
$DATA_PATH/demo_envs/pick_from_floor --only-count-success --num-procs 4 --num-traj 248 \
--traj-name pick_from_floor_slam_248traj_4workers  


