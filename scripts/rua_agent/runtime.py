"""RUA runtime: LLM brain + explore/preview tools + safe skills.

Run via scripts/run_rua_agent.py.  Unlike the ReKep pipeline runtime, there is no mandatory
ReKep constraint-generation / pose-solver pipeline: the LLM explores the scene, plans
candidate grasps, pre-checks IK/collision, calls bounded skills, verifies, and adapts.
"""
import argparse
import base64
import json
import os
import signal
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))
for _p in (_SCRIPTS_DIR, _REPO_ROOT, _REKEP_ROOT):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from rua.common import log, json_default, configure_llm, call_chat_completions
from .agent_toolbox import AgentRUAToolbox

T0 = time.time()

TOOL_SCHEMAS = [
    {'type': 'function', 'function': {
        'name': 'scan_scene',
        'description': ('EXPLORE the environment. Capture the current scene and return: instruction, task/target, '
                        'goal (basket/board) point, robot base/tcp pose, target OBB center/extents, nearby objects '
                        'with positions/extents, composite progress, and an annotated camera image (target/goal boxes). '
                        'Call this first, after every sub-task switch, and whenever the scene may have changed.'),
        'parameters': {'type': 'object', 'properties': {
            'include_image': {'type': 'boolean', 'description': 'Return annotated camera image. Default true.'},
            'include_objects': {'type': 'boolean', 'description': 'Include nearby object list. Default true.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'approach_object',
        'description': ('SAFE SKILL (default executed via the verified ReKep pipeline): perceive current '
                        'target (observe), drive the base and arm to the pre-grasp pose, and generate keypoint '
                        'constraints. Must succeed before pick_object. Returns ok, base_pos, pre_grasp_reached, '
                        'num_stages and failure evidence; does not grasp.'),
        'parameters': {'type': 'object', 'properties': {
            'base_distance': {'type': 'number', 'description': 'Final horizontal base distance to target (m). Default 0.15.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'plan_grasp_candidates',
        'description': ('PLAN/PREVIEW tool. By default solves and previews the ReKep stage-1 grasp solution from the '
                        'current keypoint constraints (no robot motion), returning candidate c0 with pose, constraint '
                        'violation, static IK/collision precheck as diagnostic evidence. In direct mode it instead '
                        'generates IK-prechecked candidate poses. Choose the recommended candidate id (c0).'),
        'parameters': {'type': 'object', 'properties': {
            'include_yaw': {'type': 'boolean', 'description': 'Include +/-15 degree yaw candidates. Default true.'},
            'max_candidates': {'type': 'integer', 'description': 'Maximum candidates to evaluate (default 6).'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'check_pose',
        'description': 'Re-check one stored grasp candidate with IK + collision pre-check (no motion).',
        'parameters': {'type': 'object', 'properties': {
            'candidate_id': {'type': 'string', 'description': 'Candidate id from plan_grasp_candidates, e.g. c0.'}},
            'required': ['candidate_id']}}},
    {'type': 'function', 'function': {
        'name': 'pick_object',
        'description': ('SAFE SKILL (default executed via the verified ReKep pipeline): run ReKep stage-1 '
                        'grasp at the previewed solution, close gripper, verify grasp, attach object, lift and retract. '
                        'Requires approach_object.ok == true. Returns structured error_code/evidence on failure '
                        '(not_approached / target_moved / rekep_solve_failed / rekep_grasp_failed).'),
        'parameters': {'type': 'object', 'properties': {
            'candidate_id': {'type': 'string', 'description': 'Feasible candidate id from plan_grasp_candidates, e.g. c0.'},
            'object_name': {'type': 'string', 'description': 'Optional target name (defaults to current target).'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'place_at_goal',
        'description': ('SAFE SKILL (default executed via the verified ReKep pipeline): run ReKep stage-2 '
                        'release above the current goal (basket/board), open gripper, wait to settle, and report '
                        'release position and drop distance. Call after pick_object succeeded.'),
        'parameters': {'type': 'object', 'properties': {
            'release_height': {'type': 'number', 'description': 'Release height above goal point (m). Default 0.30.'}},
            'required': []}}},
    {'type': 'function', 'function': {
        'name': 'verify',
        'description': ('Verify environment success (all env.evaluate() keys, success_length, task flags, composite '
                        'progress, target/goal geometry, is_grasping_target). Call after pick/place and to confirm '
                        'sub-task switching in composite tasks.'),
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'safe_recover',
        'description': ('Small bounded recovery primitive: open_gripper, close_gripper, move_base_forward, retract_arm, '
                        'home_arm, idle, refresh_planner. Use after failures; does not plan a task.'),
        'parameters': {'type': 'object', 'properties': {
            'action': {'type': 'string', 'enum': ['open_gripper', 'close_gripper', 'move_base_forward', 'retract_arm', 'home_arm', 'idle', 'refresh_planner']},
            'delta': {'type': 'number', 'description': 'Displacement for base/arm recovery (m). Default 0.15.'},
            'steps': {'type': 'integer', 'description': 'Idle steps. Default 10.'}},
            'required': ['action']}}},
    {'type': 'function', 'function': {
        'name': 'write_notes',
        'description': ('Write a concise note into persistent agent memory (scene facts, chosen plan, tried candidates, '
                        'failure reasons). Notes survive composite context resets; keep notes short.'),
        'parameters': {'type': 'object', 'properties': {
            'text': {'type': 'string', 'description': 'Note text.'},
            'key': {'type': 'string', 'description': 'Optional short key, e.g. plan / attempt / scene.'}},
            'required': ['text']}}},
    {'type': 'function', 'function': {
        'name': 'get_state',
        'description': 'Read robot/task state, composite progress, notes and recent attempts/candidates.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'finish',
        'description': 'End the episode: report final success and a short summary. Only claim success when verify() shows success / success_length == 1.0.',
        'parameters': {'type': 'object', 'properties': {
            'success': {'type': 'boolean', 'description': 'Final success judged from verify().'},
            'summary': {'type': 'string', 'description': 'Short summary of what happened.'}},
            'required': ['success', 'summary']}}},
]


def build_system_prompt(tb):
    target = tb._current_target_name()
    instruction = tb._current_instruction()
    comp = ''
    if getattr(tb, 'is_composite', False):
        try:
            n = int(tb.u.num_subtasks)
            idx = int(tb.u.CUR_TASK_IDX)
        except Exception:
            n, idx = None, None
        comp = (f"\nCOMPOSITE TASK: {n} sequential sub-tasks; current idx={idx}. The target switches automatically "
                f"after each sub-task succeeds (verify() reports success_length, cur_task_idx, task_flags, completed_items). "
                f"Repeat the per-subtask workflow for each new target and call finish(success=true) only when "
                f"verify() shows success and success_length == 1.0.\n")
    backend = getattr(tb.args, 'exec_backend', 'direct')
    if backend == 'rekep':
        _approach_desc = ('runs the verified ReKep pipeline internally: observe current target, drive base/lift arm '
                          'to pre-grasp, generate keypoint constraints. If ok=false do NOT call pick_object; use '
                          'safe_recover()/scan_scene() and retry approach_object or finish honestly.')
        _plan_desc = ('solves and previews the ReKep stage-1 grasp solution (candidate c0) from current keypoint constraints '
                      'without moving; returns pose, constraint violation and static IK/collision precheck as diagnostic evidence. '
                      'Use recommended_id c0.')
        _pick_desc = ('executes the verified ReKep stage-1 executor at the previewed solution: moves, closes gripper, verifies '
                      'grasp, attaches, lifts and retracts. Requires approach_object.ok=true.')
        _place_desc = ('executes ReKep stage-2: moves the held object above the goal, opens gripper, waits to settle and reports '
                       'drop distance to goal. Call after a successful pick.')
    else:
        _approach_desc = ('verified approach sequence (shelf-origin base -> rotate -> lift arm -> base-front -> pre-grasp) '
                          'using the fast dry-run planner; ok=true means the pre-grasp pose was actually reached. If ok=false '
                          'do NOT call pick_object; read steps/failed_at, use safe_recover()/retry approach_object or finish honestly.')
        _plan_desc = ('generates candidate grasp poses (body/upper/neck x yaw) and pre-checks each with IK/collision without '
                      'moving (accurate when approach reached pre-grasp). Pick a feasible candidate id; use check_pose(candidate_id) to re-check.')
        _pick_desc = ('dry-run preflights the pre-grasp + grasp poses with the same mplib planner (screw first, small RRT fallback) '
                      'BEFORE moving, then executes the cached trajectory: close gripper, verify grasp, lift and retract. '
                      'error_code=preflight_failed means the planner rejected the pose without moving the robot.')
        _place_desc = ('dry-run preflights release poses (downward/current orientations x heights) before moving, executes the '
                       'first feasible one, opens gripper, settles and reports drop distance. Call after pick.')
    return f"""You are the high-level brain of an Robot-Use Agent (RUA) controlling a Fetch mobile manipulator in the RoboBenchMart retail simulation.
Current instruction: {instruction}
Current target: {target}
Task spec: {tb.spec.name} ({tb.spec.task_label})
Success requires: {getattr(tb.spec, 'success_description', '')}
{comp}
Backend mode: {backend}. The RUA layer keeps EXPLORATION, scene scanning, planning preview, persistent notes, failure diagnosis and self-rescue. Default backend `direct` uses TaskSpec geometry only (no VLM/DINOv2 calls): approach -> plan_grasp_candidates -> dry-run preflight + cached-trajectory pick_object -> dry-run preflight + release place_at_goal -> verify. `--exec-backend rekep` keeps the legacy ReKep chain as an optional tool for unknown tasks. Everything you do is a tool call; each receipt reports what actually happened.

Recommended workflow for each pick-and-place sub-task:
1. scan_scene() — inspect instruction, target OBB center/extents, goal (basket/board) point, robot base/tcp pose, nearby objects and annotated image. Record important facts with write_notes(key='scene', text=...) when useful.
2. approach_object() — {_approach_desc}
3. plan_grasp_candidates() — {_plan_desc}
4. pick_object(candidate_id=...) — {_pick_desc}
   If ok=false, read error_code/evidence:
   - not_approached → call approach_object() first and only pick if approach_object.ok == true.
   - preflight_failed → the dry-run planner rejected the pose BEFORE moving; choose another feasible candidate or re-approach.
   - target_moved → call scan_scene(), then approach_object(), plan_grasp_candidates(), pick_object() again (self-rescue).
   - rekep_solve_failed / rekep_grasp_failed / grasp_failed → inspect evidence (object_displaced, fallback_used, shift); use scan_scene()/safe_recover() (retract_arm / refresh_planner) then re-approach and retry; never repeat the identical failed call blindly. Record diagnosis with write_notes(key='attempt', ...).
5. place_at_goal() — {_place_desc}
6. verify() — check environment success / success_length / next target. In composite tasks, after the current sub-task succeeds the target switches; go back to step 1 for the new target.
7. When the whole task is done (or judged impossible), call finish(success=<true|false>, summary=<short summary>). Success should honestly agree with verify().

Rules:
- Be an intelligent planner: use the object positions/extents, candidate feasibility and collision evidence to choose safe grasps; think about orientation and neighbors instead of blindly retrying.
- Safety: tools are bounded; never call pick_object before approach_object ok=true; never repeat an identical failed call; use another candidate or recover.
- Memory: write_notes() persists across composite context resets. Keep notes concise (scene target/goal, planned candidate, attempts/failures).
- Budget: receipts include steps used/remaining; avoid unnecessary calls.
"""


def build_user_prompt(tb, args, reset_note=''):
    completed = []
    try:
        completed = list(getattr(tb.u, 'target_items_names', []) or [])
    except Exception:
        pass
    parts = []
    if reset_note:
        parts.append(reset_note.strip() + '\n')
    parts.append(
        f"Instruction: {tb._current_instruction()}\n"
        f"Environment: {args.env_id}, seed={args.seed}, step_budget={args.step_budget}\n"
        f"Task spec: {tb.spec.name} ({tb.spec.task_label})\n"
        f"Current target: {tb._current_target_name()}\n"
        f"Completed items so far: {completed}\n"
        f"Steps used so far: {tb.elapsed_steps()}\n"
        f"Persistent notes:\n{tb.get_notes_text()}\n\n"
        f"Start by calling scan_scene() to explore the environment, then proceed step by step. "
        f"Remember to call finish(success=..., summary=...) at the end."
    )
    return ''.join(parts)


def _compact_result(name, res):
    if not isinstance(res, dict):
        return res
    if name == 'verify':
        keep = ['ok', 'evaluate', 'success', 'is_obj_placed', 'is_robot_static', 'is_non_target_displaced',
                'success_length', 'task_flags', 'subtask_switched', 'cur_task_idx', 'num_subtasks',
                'completed_items', 'current_subtask_evaluate', 'target_name', 'is_grasping_target',
                'goal_dist_xy', 'steps_remaining', 'notes', 'recent_attempts', 'hint']
        return {k: res.get(k) for k in keep if k in res}
    if name == 'place_at_goal':
        keep = ['ok', 'skill', 'target_name', 'error_code', 'reached_release_pose', 'release_pos',
                'goal_target', 'product_pos', 'goal_dist_xy', 'time_s', 'elapsed_steps', 'next', 'hint',
                'evidence']
        out = {k: res.get(k) for k in keep if k in res}
        if isinstance(res.get('release_trace'), list):
            out['release_trace_last'] = res['release_trace'][-1] if res['release_trace'] else None
        return out
    return res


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

    def send_images_for(res, name):
        out = []
        if name == 'scan_scene' and isinstance(res, dict) and res.get('ok') and res.get('image_file'):
            p = res['image_file']
            if p not in sent_images and os.path.exists(p):
                sent_images.add(p)
                out.append(p)
        return out

    sent_images = set()
    tool_time_by_name = {}
    calls_by_name = {}
    usage_total = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    llm_calls = 0
    tool_calls = 0
    llm_time_s = 0.0
    tool_time_s = 0.0
    context_resets = 0
    turns_used = 0
    finished = False
    stopped_by = None

    def _on_signal(signum, frame):
        nonlocal stopped_by
        stopped_by = stopped_by or f'signal_{signum}'
        say(f'[signal] received {signum}; will stop after current tool call and write partial result')

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except Exception:
        pass

    def fresh_messages(reset_note=''):
        return [{'role': 'system', 'content': build_system_prompt(tb)},
                {'role': 'user', 'content': build_user_prompt(tb, args, reset_note=reset_note)}]

    messages = fresh_messages()
    t_episode = time.time()

    for turn in range(1, int(args.max_turns) + 1):
        turns_used = turn
        if stopped_by:
            say(f'[turn {turn}] stopping due to {stopped_by}')
            break
        if args.time_budget and args.time_budget > 0 and (time.time() - t_episode) > args.time_budget:
            stopped_by = stopped_by or 'time_budget'
            say(f'[turn {turn}] time budget {args.time_budget}s exceeded -> stopping')
            break
        prev_subtask_key = tb.cur_subtask_key()
        t0 = time.time()
        try:
            resp = call_chat_completions(messages, model=args.model, tools=TOOL_SCHEMAS,
                                         temperature=float(args.temperature), max_tokens=args.max_tokens,
                                         stream=False)
        except Exception as e:
            say(f'[turn {turn}] LLM error: {e!r}')
            trace({'type': 'llm_error', 'turn': turn, 'error': repr(e)})
            break
        dt = time.time() - t0
        llm_time_s += dt
        llm_calls += 1
        u = resp.get('usage') or {}
        for k in usage_total:
            usage_total[k] += int(u.get(k, 0) or 0)
        msg = resp['choices'][0]['message']
        assistant_msg = {'role': 'assistant', 'content': msg.get('content')}
        if msg.get('tool_calls'):
            assistant_msg['tool_calls'] = msg['tool_calls']
        messages.append(assistant_msg)
        trace({'type': 'llm_response', 'turn': turn, 'latency_s': round(dt, 2), 'usage': u,
               'assistant_content': msg.get('content'),
               'tool_calls': [tc.get('function', {}).get('name') for tc in (msg.get('tool_calls') or [])]})
        if msg.get('content'):
            say(f'[turn {turn}] brain: {msg["content"].strip()[:1500]}')

        if not msg.get('tool_calls'):
            messages.append({'role': 'user', 'content':
                             'You did not call a tool. Continue by calling tools (e.g. scan_scene / approach_object / '
                             'plan_grasp_candidates / pick_object / place_at_goal / verify). When done, call finish(...).'})
            continue

        pending_imgs = []
        for idx, tc in enumerate(msg['tool_calls']):
            fn = tc.get('function') or {}
            name = fn.get('name')
            raw_args = fn.get('arguments')
            try:
                targs = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
            except Exception as e:
                targs = {}
                say(f'[turn {turn}] bad args for {name}: {raw_args!r} ({e!r})')
            t0c = time.time()
            res, imgs = tb.dispatch(name, targs)
            dtc = time.time() - t0c
            tool_time_s += dtc
            tool_calls += 1
            tool_time_by_name[name] = round(tool_time_by_name.get(name, 0.0) + dtc, 2)
            calls_by_name[name] = calls_by_name.get(name, 0) + 1
            res_full = json.dumps(res, ensure_ascii=False, default=json_default)
            say(f'[turn {turn}] tool {name}({json.dumps(targs, ensure_ascii=False, default=json_default)[:250]}) '
                f'-> {res_full[:1400]}{"..." if len(res_full) > 1400 else ""} ({dtc:.1f}s)')
            trace({'type': 'tool_result', 'turn': turn, 'call_idx': idx, 'name': name, 'args': targs,
                   'result': res, 'latency_s': round(dtc, 2)})
            content_obj = _compact_result(name, res) if args.context_mode == 'compact' else res
            content = json.dumps(content_obj, ensure_ascii=False, default=json_default)
            if len(content) > 14000:
                content = content[:14000] + '...[truncated]...'
            messages.append({'role': 'tool', 'tool_call_id': tc.get('id'), 'content': content})
            for im in send_images_for(res, name):
                pending_imgs.append((name, im))
            if name == 'finish' and isinstance(res, dict) and res.get('ok'):
                finished = True
            if stopped_by:
                break
        # attach images after all tool messages
        for name, img in pending_imgs:
            try:
                b64 = base64.b64encode(open(img, 'rb').read()).decode()
                messages.append({'role': 'user', 'content': [
                    {'type': 'text', 'text': f'Image returned by {name} ({os.path.basename(img)})'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                ]})
            except Exception as e:
                log('image attach error:', repr(e))
        if finished:
            break
        if stopped_by:
            say(f'[turn {turn}] stopping due to {stopped_by}')
            break
        if tb.elapsed_steps() >= args.step_budget:
            stopped_by = stopped_by or 'step_budget'
            say('step budget exhausted -> stopping agent loop')
            break
        # composite subtask switch: context reset, but notes persist in toolbox
        new_key = tb.cur_subtask_key()
        if args.context_mode == 'compact' and new_key != prev_subtask_key:
            completed = []
            try:
                completed = list(getattr(tb.u, 'target_items_names', []) or [])
            except Exception:
                pass
            reset_note = (f"Context reset after sub-task switch.\nCompleted items so far: {completed}.\n"
                          f"Current instruction: {tb._current_instruction()}\n"
                          f"Current target: {tb._current_target_name()}\n"
                          f"Steps used so far: {tb.elapsed_steps()}.\n"
                          f"Use scan_scene() to observe the new target, and keep using write_notes() for memory.")
            messages = fresh_messages(reset_note)
            context_resets += 1
            say(f'[turn {turn}] context reset for new subtask: target={tb._current_target_name()} completed={completed}')
            trace({'type': 'context_reset', 'turn': turn, 'completed_items': completed,
                   'new_target': tb._current_target_name(), 'notes': tb.notes[-10:]})

    try:
        final = tb.final_verify()
    except Exception as e:
        log('final_verify failed:', repr(e))
        final = {}
    try:
        video_path = tb.flush_video()
    except Exception as e:
        log('flush_video failed:', repr(e))
        video_path = None
    result = {
        'agent': 'RUA (explore + preview + safe skills)',
        'exec_backend': getattr(args, 'exec_backend', 'direct'),
        'stopped_by': stopped_by,
        'model': args.model,
        'seed': int(args.seed),
        'env_id': args.env_id,
        'scene_dir': args.scene_dir,
        'task_spec': tb.spec.name,
        'success': final.get('success'),
        'evaluate': final.get('evaluate'),
        'success_length': final.get('success_length'),
        'agent_finish': tb.finished_info,
        'finished_flag': bool(finished),
        'llm_calls': llm_calls,
        'tool_calls': tool_calls,
        'turns': turns_used,
        'usage': usage_total,
        'llm_time_s': round(llm_time_s, 1),
        'tool_time_s': round(tool_time_s, 1),
        'tool_time_by_name': tool_time_by_name,
        'calls_by_name': calls_by_name,
        'context_resets': context_resets,
        'episode_elapsed_steps': tb.elapsed_steps(),
        'wall_time_s': round(time.time() - t_episode, 1),
        'query_dir': tb.qdir,
        'run_dir': run_dir,
        'video_file': video_path,
        'trace_file': trace_path,
        'notes_file': tb.notes_path,
        'notes': tb.notes,
        'attempts': tb.attempts,
        'demo_perturbation': bool(getattr(args, 'demo_perturbation', False)),
        'perturbation_done': bool(tb.perturbation_done),
    }
    with open(os.path.join(run_dir, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=json_default)
    say('RESULT: ' + json.dumps({k: result.get(k) for k in ('success', 'success_length', 'finished_flag',
                                                             'llm_calls', 'tool_calls', 'usage',
                                                             'episode_elapsed_steps', 'wall_time_s',
                                                             'context_resets')}, ensure_ascii=False, default=json_default))
    trace({'type': 'final', 'result': result})
    trace_f.close()
    trans_f.close()
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='RUA (explore + preview + safe skills)')
    ap.add_argument('--seed', type=int, default=42000)
    ap.add_argument('--env-id', type=str, default='PickNiveaFantaDuffNestleEnv')
    ap.add_argument('--scene-dir', type=str, default=os.path.join(_REPO_ROOT, 'demo_envs', 'composite_pick_to_basket'))
    ap.add_argument('--robot-init-pose-seed', type=int, default=None)
    ap.add_argument('--model', type=str, default='deepseek-flash')
    ap.add_argument('--vlm-model', type=str, default=None)
    ap.add_argument('--llm-provider', type=str, default='auto')
    ap.add_argument('--llm-base-url', type=str, default=None)
    ap.add_argument('--llm-key-file', type=str, default=None)
    ap.add_argument('--prompt-template', type=str, default=os.path.join(_REKEP_ROOT, 'vlm_query', 'prompt_template.txt'))
    ap.add_argument('--max-turns', type=int, default=40)
    ap.add_argument('--step-budget', type=int, default=4500)
    ap.add_argument('--time-budget', type=float, default=1500.0, help='Wall-clock budget in seconds (0=off)')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--max-tokens', type=int, default=None)
    ap.add_argument('--sampling-maxfun', type=int, default=3000)
    ap.add_argument('--maxiter', type=int, default=200)
    ap.add_argument('--num-candidates', type=int, default=5)
    ap.add_argument('--min-dist', type=float, default=0.12)
    ap.add_argument('--query-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_agent_query'))
    ap.add_argument('--query-suffix', type=str, default='')
    ap.add_argument('--query-dir', type=str, default=None)
    ap.add_argument('--out-root', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_agent_runs'))
    ap.add_argument('--run-name', type=str, default=None)
    ap.add_argument('--video-dir', type=str, default=os.path.join(_REPO_ROOT, 'outputs', 'rua_agent_videos'))
    ap.add_argument('--save-video', action='store_true')
    ap.add_argument('--context-mode', choices=['full', 'compact'], default='compact')
    ap.add_argument('--parallel-tools', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--stream', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--observe-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--constraints-cache', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--dedupe-failures', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--path-solver', choices=['off', 'info', 'full'], default='off')
    ap.add_argument('--adaptive-release', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--require-move-for-release', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--exec-backend', choices=['rekep', 'direct'], default='direct',
                    help='Low-level execution backend for approach/pick/place (default: direct TaskSpec geometry '
                         '+ dry-run preflight; rekep = legacy ReKep chain as optional tool)')
    ap.add_argument('--rekep-fallback', action=argparse.BooleanOptionalAction, default=False,
                    help='(direct mode only) fallback to the verified ReKep pipeline if direct pick_object fails')
    ap.add_argument('--demo-perturbation', action='store_true',
                    help='Hero-demo self-rescue hook: nudge target sideways on first pick of subtask --perturb-subtask')
    ap.add_argument('--perturb-subtask', type=int, default=1)
    ap.add_argument('--perturb-delta', type=float, default=0.045)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_ts = time.strftime('%Y%m%d_%H%M%S')
    run_name = args.run_name or f'agent_seed{args.seed}_{run_ts}'
    run_dir = os.path.join(args.out_root, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log('=' * 28, 'RUA', '=' * 28)
    log('args:', vars(args))
    log('run_dir:', run_dir)
    configure_llm(args)
    tb = AgentRUAToolbox(args, run_dir)
    try:
        result = run_agent(tb, args, run_dir)
    finally:
        tb.close()
    log('DONE success =', result.get('success'), '| success_length =', result.get('success_length'),
        '| llm_calls =', result.get('llm_calls'), '| tool_calls =', result.get('tool_calls'),
        '| wall =', result.get('wall_time_s'), '| result:', os.path.join(run_dir, 'result.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
