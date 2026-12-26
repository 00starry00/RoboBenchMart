"""
Server-side VLM constraint generation for the ReKep full pipeline.

Supports any OpenAI-compatible chat-completions endpoint with image input:
  - OpenAI GPT-4o: `--model gpt-4o`, key from $OPENAI_API_KEY
  - DeepSeek: `--model deepseek-flash --base-url https://api.deepseek.com/v1`,
    key from $DEEPSEEK_API_KEY

API keys are read from the environment first, then from optional files
~/.oa_key or ~/.ds_key.  Set REKEP_ROOT (or place a ReKep checkout beside this
repository) to provide the default prompt template.

Usage:
  python scripts/vlm_gen_constraints.py --query-dir outputs/rekep_full_query/seed_nestle
  python scripts/vlm_gen_constraints.py --query-dir ... --model deepseek-flash --base-url https://api.deepseek.com/v1
"""
import os, sys, json, base64, re, argparse, urllib.request, time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REKEP_ROOT = os.environ.get('REKEP_ROOT', os.path.join(os.path.dirname(_REPO_ROOT), 'ReKep'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query-dir', required=True)
    ap.add_argument('--model', default='gpt-4o')
    ap.add_argument('--base-url', default=None,
                    help='OpenAI-compatible base URL; defaults to OpenAI or DeepSeek based on model name')
    ap.add_argument('--prompt-template', default=os.path.join(_REKEP_ROOT, 'vlm_query', 'prompt_template.txt'))
    ap.add_argument('--task-hint', default=None)
    ap.add_argument('--max-tokens', type=int, default=8192,
                    help='max completion tokens (reasoning models may need a large budget)')
    args = ap.parse_args()
    if args.base_url is None:
        args.base_url = ('https://api.deepseek.com/v1' if 'deepseek' in args.model.lower()
                         else 'https://api.openai.com/v1')
    qdir = args.query_dir
    meta_path = os.path.join(qdir, 'metadata.json')
    meta = json.load(open(meta_path, encoding='utf-8'))
    target_name = meta.get('target_product_name') or 'the target product'
    task_type = meta.get('task_type', 'pick_to_basket')
    prompt_tpl = open(args.prompt_template, encoding='utf-8').read()
    if task_type == 'pick_to_basket':
        instruction = (f"pick up the {target_name} from the shelf and put it into the basket attached to the robot. "
                       "Important geometry: the basket is attached to the robot on its left side and its keypoint is inside the basket. "
                       "After grasping, move the product to 30 cm above the basket keypoint and release it there "
                       "(do not lower the product down to the basket keypoint; release from 30 cm above it).")
    elif task_type == 'move_to_board':
        instruction = (f"pick up the {target_name} from the shelf and place it on the target shelf position marked by the target keypoint. "
                       "After grasping, move the product to the target keypoint and release it there.")
    else:
        instruction = meta.get('instruction') or f"pick up {target_name}"
        if args.task_hint:
            instruction += " " + args.task_hint
    if task_type == 'pick_to_basket' and meta.get('basket_center_kp') is not None:
        instruction += (f" The center of the basket opening is keypoint {meta['basket_center_kp']}; "
                        f"use keypoint {meta['basket_center_kp']} as the basket keypoint, move the product to 30 cm above "
                        f"keypoint {meta['basket_center_kp']} and release it there.")
    prompt = prompt_tpl.format(instruction=instruction)
    print('PROMPT INSTRUCTION:', instruction)

    if 'deepseek' in args.model.lower():
        key = os.environ.get('DEEPSEEK_API_KEY')
        _ds_key = os.path.expanduser('~/.ds_key')
        if not key and os.path.exists(_ds_key):
            key = open(_ds_key).read().strip()
        if not key:
            key = os.environ.get('OPENAI_API_KEY')
        _oa_key = os.path.expanduser('~/.oa_key')
        if not key and os.path.exists(_oa_key):
            key = open(_oa_key).read().strip()
        if not key:
            raise RuntimeError('no DEEPSEEK_API_KEY / ~/.ds_key')
    else:
        key = os.environ.get('OPENAI_API_KEY')
        _oa_key = os.path.expanduser('~/.oa_key')
        if not key and os.path.exists(_oa_key):
            key = open(_oa_key).read().strip()
        if not key:
            raise RuntimeError('no OPENAI_API_KEY / ~/.oa_key')
    print('model:', args.model, 'base_url:', args.base_url)
    print('proxy env:', {k: os.environ.get(k) for k in ['HTTPS_PROXY', 'HTTP_PROXY', 'https_proxy', 'http_proxy'] if os.environ.get(k)})

    img_path = os.path.join(qdir, 'query_img.png')
    img_b64 = base64.b64encode(open(img_path, 'rb').read()).decode()
    payload = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img_b64}'}},
        ]}],
        'temperature': 0,
        'max_tokens': args.max_tokens,
    }
    req = urllib.request.Request(args.base_url.rstrip('/') + '/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    out = d['choices'][0]['message']['content']
    print('time', round(time.time() - t0, 1), 'tokens', d.get('usage'))
    print('=' * 40)
    print(out)
    print('=' * 40)
    open(os.path.join(qdir, 'output_raw.txt'), 'w', encoding='utf-8').write(out)
    open(os.path.join(qdir, 'prompt.txt'), 'w', encoding='utf-8').write(prompt)

    # remove stale stage files from previous runs
    for fn in os.listdir(qdir):
        if re.match(r'stage\d+_(subgoal|path)_constraints\.txt$', fn):
            os.remove(os.path.join(qdir, fn))

    lines = out.split('\n')
    functions = dict(); current = None; start = 0
    for i, line in enumerate(lines):
        if line.startswith('def '):
            start = i
            current = line.split('(')[0].split('def ')[1]
        if line.startswith('    return ') and current is not None:
            functions[current] = lines[start:i + 1]
            current = None
    groupings = {}
    for name in functions:
        k = '_'.join(name.split('_')[:-1])
        groupings.setdefault(k, []).append(name)
    for k, names in groupings.items():
        with open(os.path.join(qdir, f'{k}_constraints.txt'), 'w', encoding='utf-8') as f:
            for name in names:
                f.write('\n'.join(functions[name]) + '\n\n')
    print('saved constraint groups:', list(groupings.keys()))

    def pint(out, var):
        m = re.search(rf'^\s*{var}\s*=\s*(\d+)\s*$', out, re.M)
        return int(m.group(1)) if m else None
    def plist(out, var):
        m = re.search(rf'^\s*{var}\s*=\s*\[([^\]]*)\]', out, re.M)
        return [int(x.strip()) for x in m.group(1).split(',') if x.strip() != ''] if m else None
    meta['num_stages'] = pint(out, 'num_stages')
    meta['grasp_keypoints'] = plist(out, 'grasp_keypoints')
    meta['release_keypoints'] = plist(out, 'release_keypoints')
    json.dump(meta, open(meta_path, 'w', encoding='utf-8'), indent=2)
    print('metadata:', {k: meta.get(k) for k in ['num_stages', 'grasp_keypoints', 'release_keypoints', 'num_keypoints']})

if __name__ == '__main__':
    main()
