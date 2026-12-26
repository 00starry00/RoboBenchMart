#!/usr/bin/env python
"""CLI entry for RUA.

Example (from the repository root):
  export DEEPSEEK_API_KEY=...
  export MS_ASSET_DIR=$HOME/.maniskill TORCH_HOME=$HOME/.torch
  python -u scripts/run_rua_agent.py \
      --env-id PickNiveaFantaDuffNestleEnv \
      --scene-dir demo_envs/composite_pick_to_basket \
      --model deepseek-flash --exec-backend direct --save-video
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
for _p in (_HERE, _REPO_ROOT, _REKEP_ROOT):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from rua_agent.runtime import main

if __name__ == '__main__':
    sys.exit(main())
