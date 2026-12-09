"""결과를 본 뒤 추가한 실험: '경곗값 점검'(B) 지시문에 한 문장을 더한 B2.

B2 = B + "Do not add input validation or raise exceptions that the specification does not require."
(config_ablation.json). 모델, 샘플링 설정, 문제는 본실험과 같고, 본실험의 선택과 결과는 바꾸지 않는다.

  grade   : work_ablation/generations.jsonl을 본실험과 같은 채점기(grade.py, Docker)로 채점해 rewards.jsonl을 쓴다.
  analyze : 같은 문제에서 B2를 본실험의 A~D와 비교하고(문제 그룹 단위 paired bootstrap),
            응답 코드의 방어 코드(raise, isinstance)를 AST로 세어 B와 B2를 비교한다.
  swap    : B 대신 B2를 쓰는 세계에서 본실험 절차 전체(검증 선택 → 평가)를 다시 한다.
            본 분할(seed 2026) 한 번과, 같은 규칙의 재분할 200개(resplit.py와 같은 seed).
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn  # noqa: E402

ARM = "B2"


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def grade(work, workers, image):
    import grade as grader
    tasks = {t["task_id"]: t for t in read(work / "tasks.jsonl")}
    gens = read(work / "generations.jsonl")
    if {(g["task_id"], g["sample"]) for g in gens} != {(t, s) for t in tasks for s in range(grader.K)}:
        raise ValueError("generations.jsonl does not cover every task and sample")
    image_id = grader.get_image_id(image)
    version = hashlib.sha256(Path(grader.__file__).read_bytes()).hexdigest()
    outcomes, errors = grader.run_jobs([(tasks[g["task_id"]], g, ARM) for g in gens], work, workers, image_id, version)
    if errors:
        raise RuntimeError(f"{len(errors)} grading errors, rerun to resume: {list(errors.items())[:3]}")
    rows = []
    for g in sorted(gens, key=lambda g: (g["task_id"], g["sample"])):
        r = outcomes[(g["task_id"], ARM, g["sample"])]
        t = tasks[g["task_id"]]
        rows.append({"task_id": g["task_id"], "arm": ARM, "passed": r["passed"], "total": r["total"],
                     "error_type": r["error_type"], "sample": g["sample"], "split": t["split"], "group": t["group"],
                     "tokens": g["tokens"], "truncated": bool(g.get("truncated")), "extract_method": g.get("extract_method")})
    (work / "rewards.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"graded {len(rows)} responses")


def defensive(code):
    """응답 코드 하나의 raise 문 수와 isinstance 호출 수 (파싱이 안 되면 None)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    raises = sum(isinstance(n, ast.Raise) for n in ast.walk(tree))
    checks = sum(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "isinstance" for n in ast.walk(tree))
    return raises, checks


def analyze(main_work, work, out):
    rows = read(main_work / "analysis_rewards.jsonl") + read(work / "rewards.jsonl")
    tasks = sorted({r["task_id"] for r in rows if r["arm"] == "A"})
    index = {t: i for i, t in enumerate(tasks)}
    arms = ["A", "B", "C", "D", ARM]
    success, counts = np.zeros((len(tasks), len(arms))), np.zeros((len(tasks), len(arms)), dtype=int)
    meta = {}
    for r in rows:
        i, a = index[r["task_id"]], arms.index(r["arm"])
        success[i, a] += r["passed"] == r["total"]
        counts[i, a] += 1
        meta[r["task_id"]] = (r["split"], r["group"])
    if (counts != 5).any():
        raise ValueError("every task needs 5 graded responses per arm")
    success /= 5
    split = np.array([meta[t][0] for t in tasks])
    group = np.array([meta[t][1] for t in tasks])

    gens = read(main_work / "generations.jsonl") + read(work / "generations.jsonl")
    code = {}
    for g in gens:
        if g["task_id"] in index:
            code.setdefault(g["arm"], []).append(defensive(g["code"]))

    result, table = {"note": "added after seeing the main results; B2 = B plus one sentence (config_ablation.json)"}, []
    for name, mask in (("all", np.ones(len(tasks), bool)), ("test", split == "test")):
        interval = learn.bootstrap(group[mask])
        s = success[mask]
        for a, arm in enumerate(arms):
            row = {"subset": name, "n": int(mask.sum()), "arm": arm, "success_rate": float(s[:, a].mean())}
            for ref in ("B", "C"):
                diff = s[:, a] - s[:, arms.index(ref)]
                row[f"diff_vs_{ref}"] = float(diff.mean())
                row[f"diff_vs_{ref}_low"], row[f"diff_vs_{ref}_high"] = interval(diff)
            table.append(row)
        # B 대신 B2를 쓰는 환경이라면: 무작위 선택(기댓값)과 최선 고정 전략의 차이
        with_b2 = s[:, [0, 4, 2, 3]]
        result[name] = {"uniform_with_B": float(s[:, :4].mean()), "uniform_with_B2": float(with_b2.mean()),
                        "best_fixed_with_B2": float(with_b2.mean(axis=0).max())}
    for arm in arms:
        parsed = [c for c in code[arm] if c is not None]
        result.setdefault("defensive_code", {})[arm] = {
            "responses": len(code[arm]), "with_raise": float(np.mean([c[0] > 0 for c in parsed])),
            "raise_per_response": float(np.mean([c[0] for c in parsed])),
            "isinstance_per_response": float(np.mean([c[1] for c in parsed]))}
    out.mkdir(parents=True, exist_ok=True)
    learn.write_csv(out / "ablation_b2.csv", table)
    (out / "ablation_b2.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def swapped_rows(main_rows, b2_rows):
    """본실험 캐시에서 B의 채점 결과만 같은 문제·같은 응답 번호의 B2 결과로 바꾼다 (라벨은 B 그대로)."""
    b2 = {(r["task_id"], r["sample"]): r for r in b2_rows}
    keys = ("passed", "total", "error_type", "tokens", "truncated", "extract_method")
    return [{**r, **{k: b2[(r["task_id"], r["sample"])][k] for k in keys}} if r["arm"] == "B" else r
            for r in main_rows]


def swap(main_work, work, out, workers, splits=200, first_seed=5001):
    import resplit

    rows = swapped_rows(read(main_work / "analysis_rewards.jsonl"), read(work / "rewards.jsonl"))
    tasks = read(main_work / "tasks.jsonl")
    emb = main_work / "embeddings.npz"
    emb = emb if emb.exists() else None
    target = out / "b2_swap"
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "rewards.jsonl"
        cache.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        meta = learn.run(cache, main_work / "tasks.jsonl", target, emb, light=True)
    with ProcessPoolExecutor(workers) as pool:
        splits_out = list(pool.map(resplit.one_split, [(s, rows, tasks, emb)
                                                       for s in range(first_seed, first_seed + splits)]))
    learn.write_csv(target / "resplit.csv", [row for row, _ in splits_out])
    gaps = {ref: [r[f"test_{r['representative']}"] - r[f"test_{ref}"] for r, _ in splits_out]
            for ref in ("UniformExpected", "PrunedExpected")}
    summary = {
        "note": "added after seeing the main results: the main protocol rerun in a world where B's responses are "
                "replaced by B2's (same problems and sample numbers); results in b2_swap/",
        "representative": meta["primary"]["method"], "baseline": meta["primary"]["baseline"],
        "primary": meta["primary"], "uniform_expected": meta["uniform_expected"],
        "pruned_expected": meta["pruned_expected"],
        "resplit": {"n_splits": splits, "split_seeds": [first_seed, first_seed + splits - 1],
                    "representative_vs": {ref: resplit.describe(v) for ref, v in gaps.items()},
                    "primary_difference": resplit.describe([r["difference"] for r, _ in splits_out]),
                    "oracle_gap": resplit.describe([r["oracle_gap"] for r, _ in splits_out])}}
    (out / "ablation_swap.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("grade", "analyze", "swap"))
    parser.add_argument("--work", type=Path, required=True, help="B2 work directory (generations.jsonl, tasks.jsonl)")
    parser.add_argument("--main", type=Path, help="main work directory (analyze)")
    parser.add_argument("--out", type=Path, help="results directory (analyze)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--image", default="codeeval-course-grader:local")
    args = parser.parse_args()
    if args.stage == "grade":
        grade(args.work, args.workers, args.image)
    elif args.stage == "swap":
        print(json.dumps(swap(args.main, args.work, args.out, args.workers)["primary"], indent=2))
    else:
        print(json.dumps(analyze(args.main, args.work, args.out), indent=2, ensure_ascii=False))
