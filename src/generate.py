"""문제와 프롬프트 전략(arm)마다 응답 k개를 생성한다.

전략, 답안 형식, 샘플링 설정은 config.json에서 읽는다. 응답은 프롬프트와 생성 설정의 해시와
함께 캐시에 저장하므로 끊겨도 이어서 할 수 있고, 설정이 바뀌면 옛 캐시와 섞이지 않는다.
"""

import argparse
import ast
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get('CODEEVAL_CONFIG', ROOT / 'config.json')).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
DEFAULT_MODEL = CONFIG['model']
ARMS = CONFIG['arms']
ANSWER_FORMAT = CONFIG['answer_format']
SAMPLING = CONFIG['sampling']
K = int(SAMPLING['samples_per_arm'])
MAX_NEW_TOKENS = int(SAMPLING['max_new_tokens'])
FENCE = re.compile(r'```[ \t]*([\w.+-]*)[^\n]*\n(.*?)(?:```|\Z)', re.S)


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def problem_text(task):
    # 생성기에는 지문과 공개 인터페이스만 보여 준다.
    problem, interface = task['problem'], task['interface']
    if not isinstance(problem, str) or not isinstance(interface, str):
        raise ValueError(f"Expected text for problem and interface of {task['task_id']}")
    label = 'Class interface' if task.get('raw', {}).get('object') == 'class' else 'Function interface'
    return f'{problem}\n\n{label}:\n{interface}'


def user_message(task, arm):
    return f'{problem_text(task)}\n\n{ARMS[arm]}\n\n{ANSWER_FORMAT}'


def _parses(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def _defines(code, name):
    return bool(name) and re.search(rf'^\s*(?:(?:async\s+)?def\s+{re.escape(name)}\s*\(|class\s+{re.escape(name)}\b)', code, re.M) is not None


def extract_code(response, name=None):
    """(코드, 추출 방법)을 돌려준다. 모든 전략에 같은 규칙을 쓴다.

    1. 코드 블록이 있으면(닫히지 않은 마지막 블록 포함) python 블록 가운데 요구 함수를
       정의한 마지막 블록, 없으면 마지막 블록
    2. 코드 블록이 없으면 전체가 파싱될 때는 전체, 아니면 함수를 정의하면서 파싱되는
       가장 긴 뒷부분 (앞의 설명 글을 버림)
    3. 그래도 안 되면 응답 원문 (채점에서 오답 처리됨)
    """
    blocks = [(m.group(1).casefold(), m.group(2)) for m in FENCE.finditer(response)]
    if blocks:
        python = [code for lang, code in blocks if lang in ('python', 'py', 'python3', '')]
        pool = python or [code for _, code in blocks]
        named = [code for code in pool if _defines(code, name)]
        if named:
            return named[-1], 'fence_named'
        return pool[-1], 'fence_last'
    if _parses(response):
        return response, 'raw_parses'
    lines = response.splitlines(keepends=True)
    for start in range(1, len(lines)):
        candidate = ''.join(lines[start:])
        if _defines(candidate, name) and _parses(candidate):
            return candidate, 'prose_stripped'
    return response, 'unparsed'


def atomic_write(path, contents):
    # 같은 폴더의 임시 파일에 쓴 뒤 교체한다. 도중에 끊겨도 이전 파일은 남는다.
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def in_scope(task, scope):
    return scope == 'full' or bool(task[scope])


def job_list(tasks, tokenizer, scope):
    """(문제, 전략)마다 작업 하나, 작업마다 응답 K개. 파일럿 문제를 먼저 처리한다."""
    seen = set()
    jobs, names, requested = {}, {}, []
    for task in sorted(tasks, key=lambda t: (not t['pilot'], str(t['task_id']))):
        task_id = task['task_id']
        if task_id in seen:
            raise ValueError(f'Duplicate task ID {task_id}')
        seen.add(task_id)
        names[task_id] = task['raw']['name']
        for arm in ARMS:
            messages = [{'role': 'user', 'content': user_message(task, arm)}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            jobs[(task_id, arm)] = rendered
            if in_scope(task, scope):
                requested.append((task_id, arm))
    if not requested:
        raise ValueError(f'No tasks in scope {scope}')
    return jobs, names, requested


def read_cache(path, jobs, settings_hash):
    cache = {}
    for row in read_rows(path) if path.exists() else []:
        key = row['task_id'], row['arm'], row['sample']
        if key in cache:
            raise ValueError(f'Duplicate cached generation {key}')
        if ((key[0], key[1]) not in jobs or row.get('settings_hash') != settings_hash
                or row.get('prompt_hash') != digest(jobs[(key[0], key[1])])):
            raise ValueError(f'Cached generation {key} conflicts with current inputs/settings. '
                             'Use a separate work directory.')
        if not isinstance(row.get('code'), str) or not isinstance(row.get('tokens'), int):
            raise ValueError(f'Malformed cached generation {key}')
        cache[key] = row
    return cache


def generate_batch(model, tokenizer, torch, batch, jobs, names, device):
    start = time.perf_counter()
    # 배치마다 시드를 따로 줘서, 이어서 실행해도 결과가 달라지지 않게 한다.
    torch.manual_seed(int(digest([SAMPLING['seed'], batch])[:15], 16))
    encoded = tokenizer([jobs[key] for key in batch], padding=True, add_special_tokens=False,
                        return_tensors='pt').to(device)
    prompt_width = encoded['input_ids'].shape[1]
    context_limit = getattr(model.config, 'max_position_embeddings', None)
    if context_limit and prompt_width + MAX_NEW_TOKENS > context_limit:
        raise ValueError(f'Prompt plus output budget exceeds model context {context_limit} in batch {batch}')
    with torch.inference_mode():
        sequences = model.generate(**encoded, do_sample=True, temperature=SAMPLING['temperature'],
                                   top_p=SAMPLING['top_p'], top_k=SAMPLING['top_k'],
                                   repetition_penalty=SAMPLING['repetition_penalty'], num_return_sequences=K,
                                   max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id)
    completions = sequences[:, prompt_width:].tolist()
    prompt_lengths = encoded['attention_mask'].sum(dim=1).tolist()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    results = []
    for index, token_ids in enumerate(completions):
        key = batch[index // K]
        # 첫 EOS까지만 쓴다 (그 뒤는 패딩).
        stop = next((i + 1 for i, token in enumerate(token_ids) if token in stop_ids), None)
        n_tokens = stop if stop is not None else len(token_ids)
        response = tokenizer.decode(token_ids[:n_tokens], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
        code, method = extract_code(response, names[key[0]])
        results.append({'task_id': key[0], 'arm': key[1], 'sample': index % K, 'code': code,
                        'extract_method': method, 'tokens': n_tokens, 'truncated': stop is None,
                        'input_tokens': prompt_lengths[index // K], 'raw_response': response})
    return results, time.perf_counter() - start


def checkpoint_batches(work, scope, jobs, requested, cache, settings, batch_size, infer):
    done = lambda key: all((key[0], key[1], s) in cache for s in range(K))
    # 길이가 비슷한 것끼리 배치되도록 전략별로 묶는다.
    pending = sorted((key for key in requested if not done(key)), key=lambda k: (k[1], k[0]))
    print(f'{scope}: {len(requested) - len(pending)} task/arm jobs reused, {len(pending)} to generate '
          f'({K} samples each)', flush=True)
    settings_hash = digest(settings)
    started = time.perf_counter()
    for begin in range(0, len(pending), batch_size):
        batch = pending[begin:begin + batch_size]
        results, seconds = infer(batch)
        if len(results) != len(batch) * K:
            raise RuntimeError('Generator returned an incomplete batch')
        for result in results:
            key = result['task_id'], result['arm'], result['sample']
            cache[key] = dict(result, model=settings['model'], revision=settings['revision'],
                              settings_hash=settings_hash, prompt_hash=digest(jobs[key[:2]]),
                              batch_size=len(batch), batch_seconds=seconds,
                              amortized_seconds=seconds / len(results))
        serialized = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in cache.values())
        atomic_write(work / 'generations.jsonl', serialized)
        elapsed = time.perf_counter() - started
        eta = elapsed / (begin + len(batch)) * (len(pending) - begin - len(batch))
        print(f'Committed {begin + len(batch)}/{len(pending)} jobs ({seconds:.1f}s latest batch, '
              f'{sum(r["tokens"] for r in results)} tokens, ETA {eta / 60:.1f} min)', flush=True)


def load_model(model_id, revision_hint):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id, revision=revision_hint or 'main')
    revision = getattr(config, '_commit_hash', None) or revision_hint
    if not revision or not re.fullmatch('[0-9a-fA-F]{40}', revision):
        raise ValueError('An immutable model commit is required. Use a Hugging Face repository ID and revision.')
    if Path(model_id).is_dir():
        raise ValueError('Use the Hugging Face repository ID, including with HF_HUB_OFFLINE=1 and a cached snapshot.')
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == 'cuda' else torch.float32
    loader = lambda: AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype).to(device).eval()
    return torch, tokenizer, loader, revision, device, dtype


def run(args):
    import transformers

    work = args.work
    cache_path = work / 'generations.jsonl'
    manifest = work / 'generation_config.json'
    prior = json.loads(manifest.read_text()) if manifest.exists() else {}
    if cache_path.exists() and not prior:
        raise ValueError('Generation cache has no settings manifest. Use a separate work directory.')
    # 처음 받은 모델 revision을 기록해 두고 이후에도 같은 것을 쓴다.
    hint = args.revision or (prior.get('revision') if prior.get('model') == args.model else None)
    torch, tokenizer, loader, revision, device, dtype = load_model(args.model, hint)
    try:
        tokenizer_version = version('tokenizers')
    except PackageNotFoundError:
        tokenizer_version = None
    settings = {'schema': 2, 'model': args.model, 'revision': revision, 'tokenizer_revision': revision,
                'tokenizer': type(tokenizer).__name__, 'chat_template_hash': digest(tokenizer.chat_template),
                'arms': ARMS, 'answer_format': ANSWER_FORMAT, 'sampling': SAMPLING,
                'pad_token_id': tokenizer.pad_token_id, 'padding_side': tokenizer.padding_side,
                'dtype': str(dtype), 'device': device, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
                'cuda': torch.version.cuda, 'torch': str(torch.__version__), 'transformers': transformers.__version__,
                'tokenizers': tokenizer_version, 'python': platform.python_version()}
    jobs, names, requested = job_list(read_rows(work / 'tasks.jsonl'), tokenizer, args.scope)
    if prior and prior != settings and cache_path.exists():
        changed = sorted(k for k in set(prior) | set(settings) if prior.get(k) != settings.get(k))
        raise ValueError(f'Generation configuration differs from the existing cache ({changed}). '
                         'Use a separate work directory.')
    cache = read_cache(cache_path, jobs, digest(settings))
    atomic_write(manifest, json.dumps(settings, indent=2, ensure_ascii=False) + '\n')
    if all((t, a, s) in cache for t, a in requested for s in range(K)):
        print(f'{args.scope}: all {len(requested) * K} samples verified and reused', flush=True)
        return
    model = loader()
    checkpoint_batches(work, args.scope, jobs, requested, cache, settings, args.batch_size,
                       lambda batch: generate_batch(model, tokenizer, torch, batch, jobs, names, device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--scope', choices=('pilot', 'full'), required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--revision', help='Hugging Face branch, tag or commit; the resolved commit is recorded')
    parser.add_argument('--batch-size', type=int, default=16, help='prompts per batch (each yields K samples)')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not (args.work / 'tasks.jsonl').is_file():
        parser.error('Prepare WORK/tasks.jsonl first')
    with (args.work / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == '__main__':
    main()
