"""실패 판정을 보고 코드를 고친 수정본을 생성하고 채점한다 (수정 MDP용, 결과를 본 뒤 추가, config_repair.json).

    python src/repair.py generate --level 1 --main work --work work_repair
    python src/repair.py grade    --level 1 --main work --work work_repair
    python src/repair.py generate --level 2 --main work --work work_repair
    python src/repair.py grade    --level 2 --main work --work work_repair

응답 id: 'A3'은 본실험 전략 A의 3번 응답, 'A3.1'은 그 수정본 1번, 'A3.1.2'는 그 수정본의 수정본 2번.
수정 요청은 대화를 이어 가는 형태다: 원래 프롬프트 → 모델의 답 → 판정과 수정 요청 → (수정본 → 판정 …).
판정에는 통과한 테스트 수와 오류 범주(또는 예외 이름)만 넣고, 테스트 입력·기대값·오류 메시지는 넣지 않는다.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config_repair.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
REPAIR = CONFIG["repair"]
IMAGE = "codeeval-course-grader:local"
BASE_EXCEPTIONS = ("CancelledError", "KeyboardInterrupt", "SystemExit", "GeneratorExit")   # Exception이 아닌 예외


def read(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def verdict(passed, total, error_type):
    """채점 결과를 온라인 저지 수준의 판정 문장으로 바꾼다."""
    table = REPAIR["verdicts"]
    text = table.get(error_type) or table["default"].format(error_type=error_type)
    return REPAIR["feedback"].format(passed=passed, total=total, verdict=text)


def level(node):
    return node.count(".")


def load_nodes(main, work):
    """응답 id → (문제, 원래 전략, 응답 원문, 채점 결과). 본실험 응답과 지금까지 채점한 수정본."""
    tasks = {t["task_id"]: t for t in read(main / "tasks.jsonl")}
    graded = {(r["task_id"], r["arm"], r["sample"]): r for r in read(main / "analysis_rewards.jsonl")}
    nodes = {}
    for g in read(main / "generations.jsonl"):
        key = (g["task_id"], g["arm"], g["sample"])
        if key in graded:
            nodes[(g["task_id"], f"{g['arm']}{g['sample']}")] = {"raw": g["raw_response"], "result": graded[key]}
    if (work / "generations.jsonl").is_file():
        results = {(r["task_id"], r["node"]): r for r in read(work / "rewards.jsonl")} \
            if (work / "rewards.jsonl").is_file() else {}
        for g in read(work / "generations.jsonl"):
            node = f"{g['arm']}.{g['sample']}"          # generate.generate_batch는 부모 id를 'arm'에 넣는다
            nodes[(g["task_id"], node)] = {"raw": g["raw_response"], "result": results.get((g["task_id"], node))}
    return tasks, nodes


def conversation(task, node, nodes, arms, answer_format, user_message):
    """node까지의 대화와, node를 고쳐 달라는 마지막 요청."""
    chain = [node]
    while "." in chain[-1]:
        chain.append(chain[-1].rsplit(".", 1)[0])
    chain.reverse()
    messages = [{"role": "user", "content": user_message(task, chain[0][0])}]
    for step in chain:
        r = nodes[(task["task_id"], step)]["result"]
        messages += [{"role": "assistant", "content": nodes[(task["task_id"], step)]["raw"]},
                     {"role": "user", "content": f"{verdict(r['passed'], r['total'], r['error_type'])}\n\n"
                                                 f"{REPAIR['request']}\n\n{answer_format}"}]
    return messages


def failed_parents(nodes, depth):
    return sorted(key for key, v in nodes.items()
                  if level(key[1]) == depth - 1 and v["result"] is not None
                  and v["result"]["passed"] != v["result"]["total"])


def generate_level(main, work, depth, batch_size, limit=None):
    os.environ["CODEEVAL_CONFIG"] = str(CONFIG_PATH)      # generate.py가 이 설정의 샘플링과 K를 읽는다
    import generate
    import transformers

    revision = json.loads((main / "generation_config.json").read_text())["revision"]
    torch, tokenizer, loader, revision, device, dtype = generate.load_model(CONFIG["model"], revision)
    settings = {"schema": 2, "model": CONFIG["model"], "revision": revision,
                "chat_template_hash": generate.digest(tokenizer.chat_template),
                "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                "sampling": generate.SAMPLING, "pad_token_id": tokenizer.pad_token_id,
                "padding_side": tokenizer.padding_side, "dtype": str(dtype), "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None, "torch": str(torch.__version__),
                "transformers": transformers.__version__}
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "generation_config.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != settings:
        raise ValueError("generation settings differ from the existing repair cache; use a separate work directory")
    tasks, nodes = load_nodes(main, work)
    jobs, names, requested = {}, {}, []
    for d in range(1, depth + 1):
        for task_id, parent in failed_parents(nodes, d):
            task = tasks[task_id]
            names[task_id] = task["raw"]["name"]
            messages = conversation(task, parent, nodes, generate.ARMS, generate.ANSWER_FORMAT, generate.user_message)
            jobs[(task_id, parent)] = tokenizer.apply_chat_template(messages, tokenize=False,
                                                                    add_generation_prompt=True)
            if d == depth and (limit is None or task["split"] == "train"):
                requested.append((task_id, parent))
    if limit is not None:
        requested = requested[:limit]
    cache = generate.read_cache(work / "generations.jsonl", jobs, generate.digest(settings))
    manifest.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if all((t, p, s) in cache for t, p in requested for s in range(generate.K)):
        print(f"level {depth}: all {len(requested) * generate.K} repairs already generated")
        return
    model = loader()
    generate.checkpoint_batches(work, f"level {depth}", jobs, requested, cache, settings, batch_size,
                                lambda batch: generate.generate_batch(model, tokenizer, torch, batch, jobs, names,
                                                                      device))


def grade_all(main, work, workers):
    import grade as grader

    tasks = {t["task_id"]: t for t in read(main / "tasks.jsonl")}
    gens = read(work / "generations.jsonl")
    image_id = grader.get_image_id(IMAGE)
    version = hashlib.sha256(Path(grader.__file__).read_bytes()).hexdigest()
    jobs = [(tasks[g["task_id"]], g, f"repair-{g['arm']}") for g in gens]
    outcomes, errors = grader.run_jobs(jobs, work, workers, image_id, version)
    crashes = []
    for key, message in list(errors.items()):
        # 응답 코드가 BaseException(예: asyncio.CancelledError)을 테스트 밖으로 내보내면 공식 채점기의
        # `except Exception`을 빠져나가 채점기 자체가 끝난다. grade.py가 시간 초과를 다루듯 모든 테스트 실패로 둔다.
        last = message.rstrip().rstrip("')").replace("\\n", "\n").splitlines()[-1].strip()
        name = last.rsplit(".", 1)[-1]
        if "RunCodeEval returned 1, reports=0" in message and name in BASE_EXCEPTIONS:
            task = tasks[key[0]]
            outcomes[key] = {"passed": 0, "total": len(grader.tests_for(task["raw"])), "error_type": name}
            crashes.append({"task_id": key[0], "arm": key[1], "sample": key[2], "error_type": name})
            del errors[key]
    if errors:
        raise RuntimeError(f"{len(errors)} grading errors, rerun to resume: {list(errors.items())[:3]}")
    (work / "runner_crashes.json").write_text(json.dumps(sorted(crashes, key=lambda c: (c["task_id"], c["arm"],
                                                                                      c["sample"])), indent=2) + "\n",
                                             encoding="utf-8")
    rows = []
    for g in sorted(gens, key=lambda g: (g["task_id"], g["arm"], g["sample"])):
        r, t = outcomes[(g["task_id"], f"repair-{g['arm']}", g["sample"])], tasks[g["task_id"]]
        node = f"{g['arm']}.{g['sample']}"
        rows.append({"task_id": g["task_id"], "node": node, "parent": g["arm"], "level": level(node),
                     "passed": r["passed"], "total": r["total"], "error_type": r["error_type"],
                     "split": t["split"], "group": t["group"], "tokens": g["tokens"],
                     "truncated": bool(g.get("truncated")), "extract_method": g.get("extract_method")})
    (work / "rewards.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                        encoding="utf-8")
    for d in sorted({r["level"] for r in rows}):
        part = [r for r in rows if r["level"] == d]
        print(f"level {d}: graded {len(part)} repairs, {sum(r['passed'] == r['total'] for r in part)} pass all tests")
    if crashes:
        print(f"{len(crashes)} repairs crashed the official runner and were scored as failing every test: {crashes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("generate", "grade"))
    parser.add_argument("--level", type=int, choices=(1, 2), default=1)
    parser.add_argument("--main", type=Path, default=ROOT / "work")
    parser.add_argument("--work", type=Path, default=ROOT / "work_repair")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, help="generate only this many training-split parents (format check)")
    args = parser.parse_args()
    if args.stage == "generate":
        generate_level(args.main.resolve(), args.work.resolve(), args.level, args.batch_size, args.limit)
    else:
        grade_all(args.main.resolve(), args.work.resolve(), args.workers)


if __name__ == "__main__":
    main()
