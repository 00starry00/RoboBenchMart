"""Generic RUA (Robot-Use Agent) package for RoboBenchMart.

Layers:
  rua.common     - helpers, pose utilities, OpenAI-compatible LLM client
  rua.task_specs - declarative task specs (target/goal roles, hints, success desc)
  rua.toolbox    - generic tool primitives bound to a ManiSkill env
  rua.runtime    - task-agnostic agent runtime (parallel tool dispatch, context compaction,
                   caching, telemetry) + CLI entry
"""
