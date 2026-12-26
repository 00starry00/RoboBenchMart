"""Task-agnostic RUA agent runtime.

Features (all generic across tasks):
  * parallel tool dispatch: observe (DINOv2 in worker thread) || approach (main thread env),
    generate_constraints (VLM HTTP in worker thread) || approach
  * per-subtask caches (toolbox side) + dedupe of identical failing tool calls
  * compact receipts in the LLM context (full receipts still go to trace.jsonl)
  * composite subtask context reset with a compact running summary
  * optional streaming (SSE) chat completions with TTFT telemetry
  * full telemetry: per-tool time, calls, cache hits, first-action latency, tokens
"""
import argparse
import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# make package importable and set env paths
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
for _p in (_SCRIPTS_DIR, _REPO_ROOT, _REKEP_ROOT):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from .common import log, json_default, configure_llm, call_chat_completions
from .toolbox import GenericRUAToolbox

# --------------------------------------------------------------------------- #
# Tool schemas (generic names)
# --------------------------------------------------------------------------- #
TOOL_SCHEMAS = [
    {'type': 'function', 'function': {
        'name': 'get_state',
        'description': 'Read the current robot/proprioception state, instruction, task spec, step budget and episode progress.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'observe',
        'description': ('Capture RGB-D + segmentation from the robot cameras, pick the camera that sees the target '
                        'and goal entities best, run DINOv2 keypoint proposal on their masks, bind numbered keypoints '
                        'to scene entities (target, goal region, synthetic goal center / door handle / hinge) and save '
                        'an annotated query image (shown to you). Returns numbered keypoints with 3D positions, roles '
                        'and entity bindings. Call this before generating constraints. Calling it again with unchanged '
                        'target returns cached perception unless refresh=true; refresh=true resets constraints/solutions.'),
        'parameters': {'type': 'object', 'properties': {
            'camera': {'type': 'string', 'enum': ['auto', 'left_base_camera_link', 'right_base_camera_link', 'fetch_hand'],
                       'description': 'Camera to use. Default auto picks the camera that sees the relevant entities best.'},
            'refresh': {'type': 'boolean', 'description': 'Force recomputation and reset constraints/solutions. Default false.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'generate_constraints',
        'description': ('Ask the VLM to write ReKep stage constraint functions (subgoal + path constraints, num_stages, '
                        'grasp_keypoints, release_keypoints) from the annotated query image and task instruction; parses '
                        'them into stage files and metadata. Can run in parallel with approach() (call both in the same '
                        'turn after observe()). Cached if already generated for the current sub-task unless force=true '
                        'or extra_hint is given.'),
        'parameters': {'type': 'object', 'properties': {
            'extra_hint': {'type': 'string', 'description': 'Optional extra guidance appended to the instruction.'},
            'force': {'type': 'boolean', 'description': 'Ignore the cached constraints and regenerate.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'approach',
        'description': ('Navigate the mobile base to the approach point in front of the target, lift the arm, move '
                        'forward to grasp range and move the end-effector to the pre-grasp pose using motion planning. '
                        'Does not require observe()/constraints; after observe() you can call approach() and '
                        'generate_constraints() in the same turn to run them in parallel. Returns per-step status, '
                        'grasp pose info and final robot positions.'),
        'parameters': {'type': 'object', 'properties': {
            'base_distance': {'type': 'number', 'description': 'Final horizontal distance (m) from base to target. Default 0.15.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'solve_stage',
        'description': ('Run the ReKep SubgoalSolver (+ optional PathSolver) for one stage using the loaded constraints '
                        'and the current keypoint positions/bindings. Returns the target end-effector pose (pos/quat), '
                        'constraint violations and solver diagnostics. Must be called before execute_stage for that stage.'),
        'parameters': {'type': 'object', 'properties': {
            'stage': {'type': 'integer', 'description': 'Stage index (1-based).'}},
            'required': ['stage']}}},
    {'type': 'function', 'function': {
        'name': 'execute_stage',
        'description': ('Execute the solved pose of a stage with the mplib motion planner. Grasp stage: move to pose '
                        '(falls back to an object-centered grasp pose if the ReKep pose is infeasible), close gripper, '
                        'check grasping, attach object, lift and retract base. Release stage: open gripper, idle until '
                        'settled (adaptive) and report object position vs goal. Returns detailed receipt.'),
        'parameters': {'type': 'object', 'properties': {
            'stage': {'type': 'integer', 'description': 'Stage index (1-based).'},
            'allow_fallback': {'type': 'boolean', 'description': 'Allow fallback to object-centered grasp pose on grasp stages. Default true.'}},
            'required': ['stage']}}},
    {'type': 'function', 'function': {
        'name': 'verify',
        'description': ('Evaluate environment success indicators (ALL env.evaluate() keys: e.g. success, is_obj_placed, '
                        'is_robot_static, is_non_target_produncts_displaced, is_door_opened/closed, composite '
                        'task_flags/success_length) and geometry (target position vs goal, is_grasping, step counts). '
                        'Call after risky steps; on composite tasks it also reports sub-task switching.'),
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'navigate_to',
        'description': ('Closed-loop mobile-base navigation using small closed-loop steps (rotate chunks + forward '
                        'chunks). Give (x, y) to drive to that world position, and/or yaw (radians) to face a heading. '
                        'Use when approach() fails at base navigation; the receipt reports origin_xy.'),
        'parameters': {'type': 'object', 'properties': {
            'x': {'type': 'number', 'description': 'Target world x for the robot base (optional).'},
            'y': {'type': 'number', 'description': 'Target world y for the robot base (optional).'},
            'yaw': {'type': 'number', 'description': 'Target heading in radians (optional).'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'turn',
        'description': 'Rotate the mobile base in place by angle radians (closed-loop small steps). Positive = counter-clockwise.',
        'parameters': {'type': 'object', 'properties': {
            'angle': {'type': 'number', 'description': 'Relative heading change in radians.'}},
            'required': ['angle']}}},
    {'type': 'function', 'function': {
        'name': 'drive',
        'description': 'Drive the mobile base straight along its current heading by delta meters (closed-loop small steps; negative = backward).',
        'parameters': {'type': 'object', 'properties': {
            'delta': {'type': 'number', 'description': 'Distance in meters along current heading (negative = backward).'}},
            'required': ['delta']}}},
    {'type': 'function', 'function': {
        'name': 'recover',
        'description': ('Low-level recovery primitives: open_gripper, close_gripper, move_base_forward '
                        '(delta meters, negative = backward), home_arm, retract_arm, idle (steps), refresh_planner.'),
        'parameters': {'type': 'object', 'properties': {
            'action': {'type': 'string', 'enum': ['open_gripper', 'close_gripper', 'move_base_forward', 'home_arm', 'retract_arm', 'idle', 'refresh_planner']},
            'delta': {'type': 'number', 'description': 'Displacement in meters for move_base_forward / retract_arm (default 0.1; negative = backward).'},
            'steps': {'type': 'integer', 'description': 'Number of idle steps for idle (default 10).'}},
            'required': ['action']}}},
    {'type': 'function', 'function': {
        'name': 'finish',
        'description': 'End the episode: report whether the task succeeded and a short summary of what happened.',
        'parameters': {'type': 'object', 'properties': {
            'success': {'type': 'boolean', 'description': 'Final success judgement (should agree with verify()).'},
            'summary': {'type': 'string', 'description': 'Short summary of the episode.'}},
            'required': ['success', 'summary']}}},
]

COMPOSITE_PROMPT_ADDENDUM = """

This episode is a COMPOSITE task with several sequential sub-tasks (the target switches automatically after each success).
- The environment advances to the next sub-task as soon as the current sub-task succeeds: verify() reports success_length (0..1), cur_task_idx, task flags, completed_items and the new target/instruction.
- For EACH sub-task repeat: observe() -> (approach() + generate_constraints() in the same turn) -> solve_stage(k)/execute_stage(k) for k=1..num_stages -> verify().
- After a sub-task completes, call verify()/get_state() to confirm the new target and call observe() again for the NEW target.
- If verify() shows the current sub-task just completed while is_grasping_target is still true (product still held above the goal), immediately call recover(action="open_gripper") to drop it before starting the next sub-task.
- Only call finish(success=true, ...) when verify() reports success=true and success_length == 1.0 (all sub-tasks done).
"""


def build_system_prompt(tb):
    try:
        hints = tb.spec.geometry_hints(tb.u, tb._current_target_name(), None, None)
    except Exception:
        hints = ''
    success_desc = getattr(tb.spec, 'success_description', '')
    try:
        hints = tb.spec.geometry_hints(tb.u, tb._current_target_name(), tb.meta.get('goal_center_kp') if tb.meta else None,
                                       tb.meta.get('num_keypoints') if tb.meta else None) or hints
    except Exception:
        pass
    prompt = f"""You are a Robot-Use Agent (RUA) controlling a Fetch mobile manipulator in the RoboBenchMart retail simulation.
Task: {tb.spec.task_label} (task spec: {tb.spec.name}).
Success requires: {success_desc}

How you operate:
- You cannot act on the robot directly; every action is a tool call, and every tool returns a JSON receipt describing what actually happened (including failures).
- Observation: call observe() to capture the scene and obtain numbered keypoints bound to scene entities (target object, goal region, synthetic goal center / door handle etc.). You will receive the annotated image.
- Constraints: call generate_constraints() to have a VLM write ReKep stage constraint functions from the annotated image + task instruction. Read the generated code; if it is wrong, call generate_constraints(extra_hint=...) again.
- Parallelism: batch independent tool calls in the SAME assistant turn: (a) observe() and approach() can run in parallel (approach does not depend on the observation); (b) after observe(), approach() and generate_constraints() can run in parallel (the robot moves while the VLM writes constraints). Recommended: after get_state, call observe() and approach() together in one turn; then generate_constraints(). Do not call solve_stage/execute_stage in the same turn as observe/generate_constraints — wait for their results first.
- Execution: for each stage call solve_stage(k) (ReKep optimizer) then execute_stage(k) (motion planner + gripper). Stage order matters (grasp first, then move/place, release last). Solve/execute stage k+1 after stage k has been executed (keypoint positions change when the target is held). If execute_stage on a release stage returns moved_to_solution=false, the arm did NOT reach the release pose and the gripper stays closed: re-solve / regenerate constraints with an easier (lower or closer) release pose via generate_constraints(extra_hint=...) instead of retrying the identical call.
- Verification: call verify() after risky steps (grasp, placement). It returns the environment success indicators (all env.evaluate() keys) and geometry (target position vs goal).
- Recovery: when something fails, read the error in the receipt and adapt: retry the failed call, use recover(action=...) primitives (open_gripper / close_gripper / move_base_forward / home_arm / retract_arm / idle / refresh_planner), re-approach, navigate_to/turn/drive, or regenerate constraints. Do not repeat an identical failing call without changing something.
- Geometry hints for this task: {hints}
- Budget: keep the episode efficient; receipts report env steps used / remaining. Avoid unnecessary idle steps or repeated identical calls.
- When the task is done (or judged impossible within budget), call finish(success=<true|false>, summary=<short summary>). success should honestly reflect the verify() results.
"""
    if getattr(tb, 'is_composite', False):
        prompt += COMPOSITE_PROMPT_ADDENDUM
    return prompt


def build_user_prompt(tb, args, reset_note=''):
    instruction = tb._current_instruction()
    composite_note = ''
    if getattr(tb, 'is_composite', False):
        composite_note = (f"Task type: COMPOSITE with {int(tb.u.num_subtasks)} sequential sub-tasks "
                          f"(targets switch automatically after each success).\n")
    completed = list(getattr(tb.u, 'target_items_names', []) or [])
    parts = []
    if reset_note:
        parts.append(reset_note.strip() + '\n')
    parts.append(f"Instruction: {instruction}\n"
                 f"Environment: {args.env_id}, seed={args.seed}, step_budget={args.step_budget}\n"
                 f"Task spec: {tb.spec.name} ({tb.spec.task_label})\n"
                 f"{composite_note}"
                 f"Completed items so far: {completed}\n"
                 f"Steps used so far: {tb.elapsed_steps()}.\n\n"
                 f"Start by inspecting the state and the scene, then proceed step by step. "
                 f"Remember to call finish(...) at the end.")
    return ''.join(parts)


# --------------------------------------------------------------------------- #
# compact receipts for the LLM context (full receipts still in trace.jsonl)
# --------------------------------------------------------------------------- #
_COMPACT_KEYS = {
    'get_state': None,
    'observe': ['ok', 'cached', 'camera', 'task_spec', 'target_product_name', 'target_actor_name', 'target_px',
                'goal_px', 'num_keypoints', 'keypoints', 'goal_center_kp', 'basket_center_kp', 'handle_kp',
                'hinge_kp', 'bounds_min', 'bounds_max', 'instruction', 'image_file', 'note', 'time_s',
                'elapsed_steps', 'composite', 'num_subtasks', 'cur_task_idx', 'success_length_estimate'],
    'generate_constraints': ['ok', 'cached', 'num_stages', 'grasp_keypoints', 'release_keypoints',
                             'constraint_files', 'constraint_code', 'usage', 'latency_s', 'loaded_constraints',
                             'next', 'error', 'suggestion', 'restored_previous_constraints'],
    'approach': ['ok', 'steps', 'target_actor', 'target_name', 'target_obb_center', 'base_pos', 'tcp_pos',
                 'grasp_pose_pos', 'grasp_approach_dir', 'pre_grasp_reached', 'failed_at', 'origin_xy', 'base_xy',
                 'error', 'suggestions', 'elapsed_steps', 'time_s', 'next'],
    'solve_stage': ['ok', 'stage', 'is_grasp_stage', 'sol_pos', 'sol_quat_xyzw', 'subgoal_violation', 'solver_msg',
                    'attempts', 'keypoints', 'movable_mask', 'path_solver', 'solve_time_s', 'elapsed_steps', 'next',
                    'error'],
    'execute_stage': ['ok', 'stage', 'is_grasp_stage', 'is_release_stage', 'moved_to_solution', 'fallback_used',
                      'fallback_reason', 'refined_lateral_align', 'refine_shift_xy', 'executed_pos',
                      'grasped_after_close', 'checked_after_idle', 'attached_to_planner', 'lifted_ok',
                      'retracted_base', 'object_displaced', 'object_shift_after_failed_grasp', 'hint',
                      'release_idle_steps', 'goal_target', 'goal_dist_xy', 'product_pos', 'basket_target',
                      'xy_dist_to_basket_target', 'elapsed_steps', 'time_s', 'suggestions', 'next', 'error'],
    'verify': ['ok', 'evaluate', 'success', 'is_obj_placed', 'is_robot_static', 'is_non_target_displaced',
               'success_length', 'task_flags', 'subtask_switched', 'cur_task_idx', 'num_subtasks', 'completed_items',
               'current_subtask_evaluate', 'current_subtask_evaluate_error',
               'current_instruction', 'target_product_name', 'target_name', 'target_product', 'target_pos',
               'is_grasping_target', 'goal_target', 'goal_dist_xy', 'goal_dist_z', 'basket_target', 'basket_dist_xy',
               'basket_dist_z', 'task_state', 'task_spec', 'hint', 'elapsed_steps', 'steps_remaining',
               'stages_executed'],
    'recover': None, 'navigate_to': None, 'turn': None, 'drive': None, 'finish': None,
}


def compact_result(name, result):
    name = {'look': 'observe', 'approach_shelf': 'approach'}.get(name, name)
    if not isinstance(result, dict):
        return result
    keys = _COMPACT_KEYS.get(name, None)
    if keys is None:
        return result
    out = {k: result.get(k) for k in keys if k in result}
    if name == 'execute_stage' and isinstance(result.get('release_trace'), list) and result['release_trace']:
        out['release_trace_last'] = result['release_trace'][-1]
        out['release_trace_len'] = len(result['release_trace'])
    return out


# --------------------------------------------------------------------------- #
# agent loop
# --------------------------------------------------------------------------- #
_ENV_ACTING = {'approach', 'approach_shelf', 'solve_stage', 'execute_stage', 'navigate_to', 'turn', 'drive', 'recover'}
_FAST_WITH_OBSERVE = {'approach', 'approach_shelf', 'get_state', 'navigate_to', 'turn', 'drive', 'recover'}
_FAST_WITH_GEN = {'approach', 'approach_shelf', 'get_state', 'navigate_to', 'turn', 'drive', 'recover'}
_ALIAS = {'look': 'observe', 'approach_shelf': 'approach'}


def _canon(name):
    return _ALIAS.get(name, name)


def run_agent(tb, args, run_dir):
    trace_path = os.path.join(run_dir, 'trace.jsonl')
    transcript_path = os.path.join(run_dir, 'transcript.txt')
    trace_f = open(trace_path, 'a', encoding='utf-8')
    trans_f = open(transcript_path, 'a', encoding='utf-8')

    def trace(rec):
        rec = {'wall_t': round(time.time() - T0, 2), **rec}
        trace_f.write(json.dumps(rec, ensure_ascii=False, default=json_default) + '\n')
        trace_f.flush()

    def say(s):
        log(s)
        trans_f.write(s + '\n')
        trans_f.flush()

    exec_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='rua')
    dedupe_cache = {}
    tool_time_by_name = {}
    calls_by_name = {}
    parallel_batches = 0
    dedupe_hits = 0
    context_resets = 0
    sent_images = set()
    llm_ttft = []
    telemetry = {'t_episode': time.time(), 'first_action_latency_s': None, 'first_tool_start_s': None}

    def execute_call(name, targs, turn, tc_id):
        """Execute one tool call (with dedupe), record telemetry + trace. Returns (result, images)."""
        nonlocal dedupe_hits
        cname = _canon(name)
        epoch_before = getattr(tb, 'epoch', 0)
        key = (cname, json.dumps(targs, sort_keys=True, default=json_default), epoch_before)
        ignore_dedupe = cname in ('verify', 'get_state', 'finish', 'observe', 'generate_constraints')
        if getattr(args, 'dedupe_failures', True) and not ignore_dedupe:
            cached = dedupe_cache.get(key)
            if cached is not None and isinstance(cached, dict) and cached.get('ok') is False:
                dedupe_hits += 1
                res = dict(cached)
                res['deduplicated'] = True
                return res, []
        if telemetry['first_action_latency_s'] is None and cname in _ENV_ACTING:
            telemetry['first_action_latency_s'] = round(time.time() - telemetry['t_episode'], 2)
        t0 = time.time()
        res, imgs = tb.dispatch(name, targs)
        dtt = time.time() - t0
        if telemetry['first_tool_start_s'] is None:
            telemetry['first_tool_start_s'] = round(time.time() - telemetry['t_episode'], 2)
        tool_time_by_name[cname] = round(tool_time_by_name.get(cname, 0.0) + dtt, 2)
        calls_by_name[cname] = calls_by_name.get(cname, 0) + 1
        if getattr(args, 'dedupe_failures', True) and not ignore_dedupe and isinstance(res, dict) and res.get('ok') is False:
            dedupe_cache[key] = res
        return res, imgs

    def record_result(turn, idx, tc, name, targs, res, imgs, dt):
        res_json_full = json.dumps(res, ensure_ascii=False, default=json_default)
        say(f'[turn {turn}] tool {name}({json.dumps(targs, ensure_ascii=False, default=json_default)[:300]}) '
            f'-> {res_json_full[:1200]}{"..." if len(res_json_full) > 1200 else ""} ({dt:.1f}s)')
        trace({'type': 'tool_result', 'turn': turn, 'call_idx': idx, 'name': name, 'args': targs,
               'result': res, 'latency_s': round(dt, 2), 'deduplicated': bool(isinstance(res, dict) and res.get('deduplicated'))})
        if args.context_mode == 'compact':
            content_obj = compact_result(name, res)
        else:
            content_obj = res
        content = json.dumps(content_obj, ensure_ascii=False, default=json_default)
        if len(content) <= 12000:
            pass
        else:
            content = content[:12000] + '...[truncated]...'
        messages.append({'role': 'tool', 'tool_call_id': tc.get('id'), 'content': content})
        # collect annotated images; they must be attached AFTER all tool messages of this turn
        pending_imgs = []
        if _canon(name) == 'observe' and isinstance(res, dict) and res.get('ok') and not res.get('cached'):
            for img in imgs:
                if img in sent_images and args.context_mode == 'compact':
                    continue
                pending_imgs.append((name, img))
        return pending_imgs

    def append_images(pending):
        for name, img in pending:
            try:
                b64 = base64.b64encode(open(img, 'rb').read()).decode()
                messages.append({'role': 'user', 'content': [
                    {'type': 'text', 'text': f'Image returned by tool {name} ({os.path.basename(img)}):'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                ]})
                sent_images.add(img)
            except Exception as e:
                log('image attach error:', repr(e))

    # initial prompt / context
    def fresh_messages(reset_note=''):
        sent_images.clear()
        return [{'role': 'system', 'content': build_system_prompt(tb)},
                {'role': 'user', 'content': build_user_prompt(tb, args, reset_note=reset_note)}]

    messages = fresh_messages()

    llm_calls = 0
    tool_calls = 0
    usage_total = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    llm_time_s = 0.0
    tool_time_s = 0.0
    finished = False
    turns_used = 0
    t_episode = time.time()
    telemetry['t_episode'] = t_episode

    for turn in range(1, int(args.max_turns) + 1):
        turns_used = turn
        prev_subtask_key = tb.cur_subtask_key()
        t0 = time.time()
        meta_llm = {}
        try:
            resp = call_chat_completions(messages, model=args.model, tools=TOOL_SCHEMAS,
                                         temperature=float(args.temperature), max_tokens=args.max_tokens,
                                         stream=bool(getattr(args, 'stream', False)), extra_meta=meta_llm)
        except Exception as e:
            say(f'[turn {turn}] LLM error: {e!r}')
            trace({'type': 'llm_error', 'turn': turn, 'error': repr(e)})
            break
        dt = time.time() - t0
        llm_time_s += dt
        llm_calls += 1
        if meta_llm.get('ttft_s') is not None:
            llm_ttft.append(round(float(meta_llm['ttft_s']), 2))
        u = resp.get('usage') or {}
        for k in usage_total:
            usage_total[k] += int(u.get(k, 0) or 0)
        trace({'type': 'llm_response', 'turn': turn, 'latency_s': round(dt, 2), 'ttft_s': meta_llm.get('ttft_s'),
               'usage': u, 'request_messages': _redact_messages_for_log(messages)[-8:],
               'response_message': resp['choices'][0]['message']})

        msg = resp['choices'][0]['message']
        assistant_msg = {'role': 'assistant', 'content': msg.get('content')}
        if msg.get('tool_calls'):
            assistant_msg['tool_calls'] = msg['tool_calls']
        messages.append(assistant_msg)
        if msg.get('content'):
            say(f'[turn {turn}] assistant: {msg["content"].strip()[:1200]}')

        if not msg.get('tool_calls'):
            messages.append({'role': 'user', 'content':
                             'You did not call a tool. Continue by calling tools (e.g. get_state / observe / ...). '
                             'When the task is complete or impossible, call finish(success=..., summary=...).'})
            continue

        # parse tool calls
        calls = []
        for idx, tc in enumerate(msg['tool_calls']):
            fn = tc.get('function') or {}
            name = fn.get('name')
            raw_args = fn.get('arguments')
            try:
                targs = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
            except Exception as e:
                targs = {}
                say(f'[turn {turn}] bad tool args for {name}: {raw_args!r} ({e!r})')
            calls.append({'idx': idx, 'tc': tc, 'name': name, 'args': targs})

        names = [_canon(c['name']) for c in calls]
        results_by_idx = {}
        times_by_idx = {}
        imgs_by_idx = {}

        def run_seq(call_list):
            nonlocal tool_time_s, tool_calls
            for c in call_list:
                t0c = time.time()
                res, imgs = execute_call(c['name'], c['args'], turn, c['tc'].get('id'))
                dtc = time.time() - t0c
                tool_time_s += dtc
                tool_calls += 1
                results_by_idx[c['idx']] = res
                times_by_idx[c['idx']] = dtc
                imgs_by_idx[c['idx']] = imgs

        if getattr(args, 'parallel_tools', True) and len(calls) >= 2 and 'observe' in names and any(n in _FAST_WITH_OBSERVE and n != 'observe' for n in names):
            # ---- Pattern A: observe compute (thread) || independent env tools (main) ----
            parallel_batches += 1
            obs_call = next(c for c in calls if _canon(c['name']) == 'observe')
            t0c = time.time()
            prep = tb.prepare_observe(camera=obs_call['args'].get('camera', 'auto'),
                                      refresh=bool(obs_call['args'].get('refresh', False)))
            if prep.get('cache_hit'):
                results_by_idx[obs_call['idx']] = prep['result']
                times_by_idx[obs_call['idx']] = time.time() - t0c
                imgs_by_idx[obs_call['idx']] = [prep['image_file']] if prep.get('image_file') else []
                tool_time_s += times_by_idx[obs_call['idx']]
                tool_calls += 1
                run_seq([c for c in calls if c['idx'] != obs_call['idx']])
            elif prep.get('error'):
                results_by_idx[obs_call['idx']] = {'ok': False, 'error': prep['error']}
                times_by_idx[obs_call['idx']] = time.time() - t0c
                imgs_by_idx[obs_call['idx']] = []
                tool_time_s += times_by_idx[obs_call['idx']]
                tool_calls += 1
                run_seq([c for c in calls if c['idx'] != obs_call['idx']])
            else:
                t_submit = time.time()
                fut = exec_pool.submit(tb.compute_observe, prep)
                fast_calls = [c for c in calls if c['idx'] != obs_call['idx'] and _canon(c['name']) in _FAST_WITH_OBSERVE]
                slow_calls = [c for c in calls if c['idx'] != obs_call['idx'] and _canon(c['name']) not in _FAST_WITH_OBSERVE]
                run_seq(fast_calls)
                comp = fut.result()
                t_wait = time.time()
                res = tb.finalize_observe(prep, comp)
                t_fin = time.time()
                # per-tool latency = own work only (overlapped waiting not double-counted)
                dt_obs = (t_submit - t0c) + float((comp or {}).get('compute_time_s', 0.0)) + max(0.0, t_fin - t_wait)
                if telemetry['first_tool_start_s'] is None:
                    telemetry['first_tool_start_s'] = round(time.time() - t_episode, 2)
                if telemetry['first_action_latency_s'] is None and any(_canon(c['name']) in _ENV_ACTING for c in fast_calls):
                    pass  # set inside execute_call already
                tool_time_by_name['observe'] = round(tool_time_by_name.get('observe', 0.0) + dt_obs, 2)
                calls_by_name['observe'] = calls_by_name.get('observe', 0) + 1
                results_by_idx[obs_call['idx']] = res
                times_by_idx[obs_call['idx']] = dt_obs
                imgs_by_idx[obs_call['idx']] = [res['image_file']] if isinstance(res, dict) and res.get('image_file') else []
                tool_calls += 1
                tool_time_s += dt_obs
                run_seq(slow_calls)
        elif getattr(args, 'parallel_tools', True) and len(calls) >= 2 and 'generate_constraints' in names and any(n in _FAST_WITH_GEN and n != 'generate_constraints' for n in names):
            # ---- Pattern B: VLM constraints (thread) || independent env tools (main) ----
            parallel_batches += 1
            gen_call = next(c for c in calls if _canon(c['name']) == 'generate_constraints')
            t0c = time.time()
            prep = tb.prepare_constraints(extra_hint=gen_call['args'].get('extra_hint'),
                                          force=bool(gen_call['args'].get('force', False)))
            if prep.get('cache_hit'):
                results_by_idx[gen_call['idx']] = prep['result']
                times_by_idx[gen_call['idx']] = time.time() - t0c
                imgs_by_idx[gen_call['idx']] = []
                tool_time_s += times_by_idx[gen_call['idx']]
                tool_calls += 1
                run_seq([c for c in calls if c['idx'] != gen_call['idx']])
            elif prep.get('error'):
                results_by_idx[gen_call['idx']] = {'ok': False, 'error': prep['error']}
                times_by_idx[gen_call['idx']] = time.time() - t0c
                imgs_by_idx[gen_call['idx']] = []
                tool_time_s += times_by_idx[gen_call['idx']]
                tool_calls += 1
                run_seq([c for c in calls if c['idx'] != gen_call['idx']])
            else:
                t_submit = time.time()
                fut = exec_pool.submit(tb.compute_constraints, prep)
                fast_calls = [c for c in calls if c['idx'] != gen_call['idx'] and _canon(c['name']) in _FAST_WITH_GEN]
                slow_calls = [c for c in calls if c['idx'] != gen_call['idx'] and _canon(c['name']) not in _FAST_WITH_GEN]
                run_seq(fast_calls)
                comp = fut.result()
                t_wait = time.time()
                res = tb.finalize_constraints(prep, comp)
                t_fin = time.time()
                dt_gen = (t_submit - t0c) + float((comp or {}).get('latency_s', 0.0)) + max(0.0, t_fin - t_wait)
                tool_time_by_name['generate_constraints'] = round(tool_time_by_name.get('generate_constraints', 0.0) + dt_gen, 2)
                calls_by_name['generate_constraints'] = calls_by_name.get('generate_constraints', 0) + 1
                results_by_idx[gen_call['idx']] = res
                times_by_idx[gen_call['idx']] = dt_gen
                imgs_by_idx[gen_call['idx']] = []
                tool_calls += 1
                tool_time_s += dt_gen
                run_seq(slow_calls)
        else:
            run_seq(calls)

        # record results in original tool_call order (all tool messages first, then images)
        pending_imgs = []
        for c in calls:
            res = results_by_idx.get(c['idx'], {'ok': False, 'error': 'tool not executed'})
            imgs = imgs_by_idx.get(c['idx'], [])
            pending_imgs.extend(record_result(turn, c['idx'], c['tc'], c['name'], c['args'], res, imgs,
                                              times_by_idx.get(c['idx'], 0.0)))
            if c['name'] == 'finish' and isinstance(res, dict) and res.get('ok'):
                finished = True
        append_images(pending_imgs)

        if finished:
            break
        if tb.elapsed_steps() >= args.step_budget:
            say('step budget exhausted -> stopping agent loop')
            break

        # composite subtask context reset (generic)
        new_key = tb.cur_subtask_key()
        if args.context_mode == 'compact' and new_key != prev_subtask_key:
            completed = list(getattr(tb.u, 'target_items_names', []) or [])
            reset_note = (f"Context reset after sub-task switch.\nCompleted items so far: {completed}.\n"
                          f"Current instruction: {tb._current_instruction()}\n"
                          f"Current target: {tb._current_target_name()}\n"
                          f"Steps used so far: {tb.elapsed_steps()}.")
            messages = fresh_messages(reset_note)
            context_resets += 1
            trace({'type': 'context_reset', 'turn': turn, 'completed_items': completed,
                   'new_target': tb._current_target_name()})
            say(f'[turn {turn}] context reset for new subtask: target={tb._current_target_name()} completed={completed}')

    exec_pool.shutdown(wait=False)
    final = tb.final_verify()
    video_path = tb.flush_video()
    options = {k: getattr(args, k, None) for k in ('path_solver', 'observe_cache', 'constraints_cache',
                                                   'parallel_tools', 'stream', 'context_mode',
                                                   'dedupe_failures', 'adaptive_release', 'max_turns',
                                                   'step_budget')}
    result = {
        'agent': 'RUA (generic runtime + TaskSpec tools)',
        'model': args.model,
        'vlm_model': getattr(args, 'vlm_model', args.model),
        'seed': args.seed,
        'env_id': args.env_id,
        'scene_dir': args.scene_dir,
        'robot_init_pose_seed': args.robot_init_pose_seed,
        'task_spec': tb.spec.name,
        'success': final.get('success'),
        'evaluate': final.get('evaluate'),
        'agent_finish': tb.finished_info,
        'finished_flag': finished,
        'llm_calls': llm_calls,
        'tool_calls': tool_calls,
        'usage': usage_total,
        'llm_time_s': round(llm_time_s, 1),
        'tool_time_s': round(tool_time_s, 1),
        'tool_time_by_name': tool_time_by_name,
        'calls_by_name': calls_by_name,
        'cache_hits': dict(tb.cache_hits),
        'dedupe_hits': dedupe_hits,
        'parallel_batches': parallel_batches,
        'context_resets': context_resets,
        'first_action_latency_s': telemetry['first_action_latency_s'],
        'llm_ttft_s': llm_ttft,
        'episode_elapsed_steps': tb.elapsed_steps(),
        'wall_time_s': round(time.time() - t_episode, 1),
        'turns': turns_used,
        'query_dir': tb.qdir,
        'run_dir': run_dir,
        'video_file': video_path,
        'trace_file': trace_path,
        'options': options,
    }
    with open(os.path.join(run_dir, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=json_default)
    say('RESULT: ' + json.dumps({k: result[k] for k in ('success', 'finished_flag', 'llm_calls', 'tool_calls',
                                                         'usage', 'episode_elapsed_steps', 'wall_time_s',
                                                         'first_action_latency_s', 'cache_hits', 'dedupe_hits')},
                                ensure_ascii=False, default=json_default))
    trace({'type': 'final', 'result': result})
    trace_f.close()
    trans_f.close()
    return result


def _redact_messages_for_log(messages):
    out = []
    for m in messages:
        mm = dict(m)
        c = mm.get('content')
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get('type') == 'image_url':
                    parts.append({'type': 'image_url', 'image_url': {'url': '<image base64 omitted>'}})
                else:
                    parts.append(p)
            mm['content'] = parts
        out.append(mm)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Generic RUA agent for RoboBenchMart')
    ap.add_argument('--seed', type=int, default=42000)
    ap.add_argument('--env-id', type=str, default='PickToBasketContNiveaEnv')
    ap.add_argument('--scene-dir', type=str, default=os.path.join(_REPO_ROOT, 'demo_envs', 'test_unseen_items_pick_to_basket'))
    ap.add_argument('--robot-init-pose-seed', type=int, default=None)
    ap.add_argument('--model', type=str, default='gpt-4o')
    ap.add_argument('--vlm-model', type=str, default=None,
                    help='Model for generate_constraints (defaults to --model)')
    ap.add_argument('--llm-provider', type=str, default='auto', help='auto | openai | gemini | deepseek')
    ap.add_argument('--llm-base-url', type=str, default=None)
    ap.add_argument('--llm-key-file', type=str, default=None)
    ap.add_argument('--prompt-template', type=str, default=os.path.join(_REKEP_ROOT, 'vlm_query', 'prompt_template.txt'))
    ap.add_argument('--max-turns', type=int, default=24)
    ap.add_argument('--step-budget', type=int, default=3000)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--max-tokens', type=int, default=None)
    ap.add_argument('--vlm-max-tokens', type=int, default=8192)
    ap.add_argument('--sampling-maxfun', type=int, default=3000)
    ap.add_argument('--maxiter', type=int, default=200)
    ap.add_argument('--num-candidates', type=int, default=5)
    ap.add_argument('--min-dist', type=float, default=0.12)
    ap.add_argument('--query-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_query'))
    ap.add_argument('--query-suffix', type=str, default='')
    ap.add_argument('--query-dir', type=str, default=None)
    ap.add_argument('--out-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_runs'))
    ap.add_argument('--run-name', type=str, default=None)
    ap.add_argument('--video-dir', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_videos'))
    ap.add_argument('--save-video', action='store_true')
    # generic optimization switches
    ap.add_argument('--path-solver', choices=['off', 'info', 'full'], default='off')
    ap.add_argument('--observe-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--constraints-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--parallel-tools', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--stream', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--context-mode', choices=['full', 'compact'], default='compact')
    ap.add_argument('--dedupe-failures', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--adaptive-release', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--require-move-for-release', action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args(argv)


T0 = time.time()


def main(argv=None):
    args = parse_args(argv)
    run_ts = time.strftime('%Y%m%d_%H%M%S')
    run_name = args.run_name or f'seed{args.seed}_{run_ts}'
    run_dir = os.path.join(args.out_root, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log('=' * 30, 'RUA', '=' * 30)
    log('args:', vars(args))
    log('run_dir:', run_dir)
    configure_llm(args)
    tb = GenericRUAToolbox(args, run_dir)
    try:
        result = run_agent(tb, args, run_dir)
    finally:
        tb.close()
    log('DONE success =', result.get('success'), '| llm_calls =', result.get('llm_calls'),
        '| tool_calls =', result.get('tool_calls'), '| wall =', result.get('wall_time_s'),
        '| result:', os.path.join(run_dir, 'result.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
