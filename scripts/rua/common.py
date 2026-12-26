"""Shared helpers for generic RUA (LLM API, pose helpers, logging)."""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

T0 = time.time()


def log(*a):
    print(f'[RUA {time.time() - T0:7.1f}s]', *a, flush=True)


def to_py(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, dict):
        return {k: to_py(v) for k, v in x.items()}
    return x


def json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


class DummyIK:
    """IK placeholder (collision/IK costs are handled by the mplib executor)."""

    def __init__(self, qpos):
        self.qpos = np.asarray(qpos, dtype=float)

    def solve(self, target_pose_homo, max_iterations=20, initial_joint_pos=None, **kwargs):
        return SimpleNamespace(num_descents=0, success=True, position_error=0.0,
                               cspace_position=self.qpos)


def sp_pos_quat_xyzw(pose, agent_tcp=False):
    sp = pose.sp if agent_tcp else pose
    M = np.asarray(sp.to_transformation_matrix())
    if M.ndim == 3:
        M = M[0]
    return np.concatenate([sp.p, Rot.from_matrix(M[:3, :3]).as_quat()])


def pose_from_xyz_xyzw(sol):
    import sapien
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(sol[3:7]).as_matrix()
    M[:3, 3] = sol[:3]
    return sapien.Pose(M)


def get_pose_matrix(pose_like):
    """Return 4x4 np matrix from a sapien Pose / mani_skill Pose / object with .pose / .sp."""
    sp = getattr(pose_like, 'sp', pose_like)
    if hasattr(sp, 'to_transformation_matrix'):
        M = np.asarray(sp.to_transformation_matrix().detach().cpu().numpy() if hasattr(sp.to_transformation_matrix(), 'detach') else sp.to_transformation_matrix())
    else:
        M = np.asarray(sp)
    if M.ndim == 3:
        M = M[0]
    return M.astype(float)


def pose_p(pose_like):
    p = getattr(pose_like, 'p', None)
    if p is None:
        return get_pose_matrix(pose_like)[:3, 3]
    p = np.asarray(p.detach().cpu().numpy() if hasattr(p, 'detach') else p)
    return p.reshape(-1, 3)[0] if p.ndim > 1 else p


# --------------------------------------------------------------------------- #
# LLM API helpers (OpenAI-compatible chat/completions; works with OpenAI, Gemini
# and DeepSeek). Supports optional streaming (SSE) + records TTFT.
# --------------------------------------------------------------------------- #
LLM = {'controller': None, 'vlm': None}


def _read_key_file(path):
    if path and os.path.exists(path):
        try:
            return open(path).read().strip()
        except Exception:
            return None
    return None


def _detect_provider(model):
    m = (model or '').lower()
    if 'gemini' in m:
        return 'gemini'
    if 'deepseek' in m:
        return 'deepseek'
    return 'openai'


def resolve_llm_settings(model, provider='auto', base_url=None, key_file=None):
    if provider in (None, 'auto'):
        provider = _detect_provider(model)
    key = _read_key_file(key_file)
    if provider == 'gemini':
        base_url = base_url or 'https://generativelanguage.googleapis.com/v1beta/openai'
        key = key or os.environ.get('GEMINI_API_KEY') or _read_key_file(os.path.expanduser('~/.gemini_key'))
    elif provider == 'deepseek':
        base_url = base_url or 'https://api.deepseek.com/v1'
        key = key or os.environ.get('DEEPSEEK_API_KEY') or _read_key_file(os.path.expanduser('~/.ds_key'))
    else:
        base_url = base_url or 'https://api.openai.com/v1'
        key = key or os.environ.get('OPENAI_API_KEY') or _read_key_file(os.path.expanduser('~/.oa_key'))
    if not key:
        raise RuntimeError(f'no API key found for provider {provider!r} (model {model!r})')
    return {'provider': provider, 'base_url': base_url.rstrip('/'), 'api_key': key}


def configure_llm(args):
    LLM['controller'] = resolve_llm_settings(args.model, args.llm_provider, args.llm_base_url, args.llm_key_file)
    vlm_model = getattr(args, 'vlm_model', None) or args.model
    args.vlm_model = vlm_model
    if vlm_model == args.model:
        LLM['vlm'] = LLM['controller']
    else:
        try:
            LLM['vlm'] = resolve_llm_settings(vlm_model, args.llm_provider, args.llm_base_url, args.llm_key_file)
        except Exception as e:
            log('WARN: could not resolve separate vlm settings; using controller settings:', repr(e))
            LLM['vlm'] = LLM['controller']
    if LLM['controller']['provider'] in ('openai', 'gemini'):
        # only set proxies if a local tunnel is configured AND the model provider needs it
        proxy = os.environ.get('RUA_HTTP_PROXY')
        if proxy:
            os.environ.setdefault('HTTPS_PROXY', proxy)
            os.environ.setdefault('HTTP_PROXY', proxy)
    log('LLM settings: controller=%s (%s) | vlm=%s (%s)' % (
        args.model, LLM['controller']['base_url'], vlm_model, LLM['vlm']['base_url']))


def _post_chat(payload, settings, timeout=240):
    key = settings['api_key']
    url = settings['base_url'] + '/chat/completions'
    data = json.dumps(payload, default=json_default).encode('utf-8')
    req = urllib.request.Request(
        url, data=data,
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    return req


def _stream_chat_completions(payload, settings, timeout=240):
    """SSE streaming chat completion. Returns (assistant_message_dict, usage, meta)."""
    t0 = time.time()
    payload = dict(payload)
    payload['stream'] = True
    try:
        payload['stream_options'] = {'include_usage': True}
    except Exception:
        pass
    req = _post_chat(payload, settings, timeout)
    content_parts = []
    tool_calls = {}
    finish_reason = None
    usage = {}
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8', 'ignore').strip()
            if not line or not line.startswith('data:'):
                continue
            data_s = line[5:].strip()
            if data_s == '[DONE]':
                break
            try:
                chunk = json.loads(data_s)
            except Exception:
                continue
            if ttft is None:
                ttft = time.time() - t0
            u = chunk.get('usage')
            if u:
                usage = u
            chs = chunk.get('choices') or []
            if not chs:
                continue
            ch = chs[0]
            delta = ch.get('delta') or {}
            if ch.get('finish_reason'):
                finish_reason = ch.get('finish_reason')
            if delta.get('content'):
                content_parts.append(delta['content'])
            for tc in (delta.get('tool_calls') or []):
                idx = int(tc.get('index', 0))
                slot = tool_calls.setdefault(idx, {'id': None, 'type': 'function',
                                                   'function': {'name': '', 'arguments': ''}})
                if tc.get('id'):
                    slot['id'] = tc['id']
                fn = tc.get('function') or {}
                if fn.get('name'):
                    slot['function']['name'] += fn['name']
                if fn.get('arguments'):
                    slot['function']['arguments'] += fn['arguments']
    msg = {'role': 'assistant', 'content': ''.join(content_parts) if content_parts else None}
    if tool_calls:
        msg['tool_calls'] = [tool_calls[k] for k in sorted(tool_calls.keys())]
    meta = {'latency_s': time.time() - t0, 'ttft_s': ttft, 'streamed': True}
    return {'choices': [{'message': msg, 'finish_reason': finish_reason or 'stop'}], 'usage': usage}, meta


def call_chat_completions(messages, model='gpt-4o', tools=None, temperature=0.0,
                          max_tokens=None, timeout=240, retries=3, role='controller',
                          stream=False, extra_meta=None):
    settings = LLM.get(role) or LLM.get('controller')
    if settings is None:
        raise RuntimeError('LLM not configured: call configure_llm(args) first')
    payload = {'model': model, 'messages': messages, 'temperature': temperature}
    if tools is not None:
        payload['tools'] = tools
        payload['tool_choice'] = 'auto'
    if max_tokens is not None:
        payload['max_tokens'] = max_tokens
    last_err = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            if stream:
                resp, meta = _stream_chat_completions(payload, settings, timeout=timeout)
                if extra_meta is not None:
                    extra_meta.update(meta)
                return resp
            req = _post_chat(payload, settings, timeout)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode('utf-8'))
            if extra_meta is not None:
                extra_meta['latency_s'] = time.time() - t0
                extra_meta['streamed'] = False
            return resp
        except urllib.error.HTTPError as e:
            body = ''
            try:
                body = e.read().decode('utf-8', 'ignore')[:800]
            except Exception:
                pass
            last_err = RuntimeError(f'HTTPError {e.code}: {body}')
            log(f'  LLM HTTP error {e.code} (attempt {attempt + 1}/{retries}): {body[:300]}')
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:
            last_err = e
            log(f'  LLM call error (attempt {attempt + 1}/{retries}): {e!r}')
        time.sleep(2 * (attempt + 1))
    # streaming failed -> fallback to non-stream once
    if stream:
        log('  streaming failed; falling back to non-stream request')
        return call_chat_completions(messages, model=model, tools=tools, temperature=temperature,
                                     max_tokens=max_tokens, timeout=timeout, retries=retries,
                                     role=role, stream=False, extra_meta=extra_meta)
    raise RuntimeError(f'LLM call failed after {retries} attempts: {last_err!r}')
