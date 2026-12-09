"""F3 상태 특징에 쓰는 문제 임베딩.

생성기가 보는 것과 같은 지문 + 공개 인터페이스를 전략 지시문 없이 넣고, 마지막 은닉층을
attention mask로 평균한다. PCA는 learn.py에서 학습 분할로만 적합한다.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from generate import DEFAULT_MODEL, load_model, problem_text, read_rows


def generation_revision(work, model_id):
    """응답을 생성할 때 기록한 모델 commit. 임베딩도 같은 commit으로 만든다."""
    path = work / 'generations.jsonl'
    if path.exists():
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                if row.get('model') == model_id and row.get('revision'):
                    return row['revision']
    return None


def run(work, model_id, batch_size, revision=None):
    tasks = read_rows(work / 'tasks.jsonl')
    revision = revision or generation_revision(work, model_id)
    out = work / 'embeddings.npz'
    ids = [t['task_id'] for t in tasks]
    texts = [problem_text(t) for t in tasks]
    fingerprint = hashlib.sha256(json.dumps([model_id, ids, texts]).encode()).hexdigest()
    if out.exists():
        with np.load(out) as cached:
            if str(cached['fingerprint']) == fingerprint and revision in (None, str(cached['revision'])):
                print(f'embeddings: reused {len(ids)} vectors')
                return
    torch, tokenizer, loader, revision, device, _ = load_model(model_id, revision)
    model = loader()
    rendered = [tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                              add_generation_prompt=False) for text in texts]
    vectors = []
    with torch.inference_mode():
        for begin in range(0, len(rendered), batch_size):
            enc = tokenizer(rendered[begin:begin + batch_size], padding=True, add_special_tokens=False,
                            return_tensors='pt').to(device)
            hidden = model.model(**enc).last_hidden_state.float()
            mask = enc['attention_mask'].unsqueeze(-1).float()
            vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
    matrix = np.concatenate(vectors).astype(np.float32)
    np.savez(out, ids=np.array(ids), embeddings=matrix, fingerprint=np.array(fingerprint),
             model=np.array(model_id), revision=np.array(revision))
    print(f'embeddings: wrote {matrix.shape} to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--revision', help='모델 commit (기본: generations.jsonl에 기록된 값)')
    args = parser.parse_args()
    run(args.work, args.model, args.batch_size, args.revision)
