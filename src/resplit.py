"""분할 민감도 분석: 분할 시드만 바꿔 가며 같은 절차를 반복한다.

같은 캐시를 다른 시드로 다시 분할하고(prepare.make_splits와 같은 층화 규칙), learn.run의
검증 선택 → 평가 절차를 분할마다 되풀이한다. 재분할은 같은 문제를 공유하므로 서로 독립인
반복 실험은 아니다.
"""
import argparse
import csv
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import os

# BLAS를 단일 스레드로 고정한다. 스레드가 여러 개면 합산 순서가 달라져 결과 끝자리가 바뀌고
# 확률적 행동 선택까지 달라질 수 있다. numpy를 import하기 전에 설정해야 한다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import learn  # noqa: E402
import prepare  # noqa: E402


def one_split(args):
    seed, rewards, tasks, embeddings = args
    tasks = prepare.make_splits([dict(t) for t in tasks], seed)
    split = {t["task_id"]: t["split"] for t in tasks}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
        (d / "rewards.jsonl").write_text("".join(json.dumps({**r, "split": split[r["task_id"]]}) + "\n"
                                                 for r in rewards), encoding="utf-8")
        meta = learn.run(d / "rewards.jsonl", d / "tasks.jsonl", d / "out", embeddings, light=True)
        with (d / "out" / "summary.csv").open(encoding="utf-8") as handle:
            summary = {r["method"]: r for r in csv.DictReader(handle)}
        with (d / "out" / "policy_checks.csv").open(encoding="utf-8") as handle:
            checks = {r["method"]: r for r in csv.DictReader(handle)}
    p = meta["primary"]
    fixed = {m: float(r["success_rate"]) for m, r in summary.items() if r["kind"] == "fixed"}
    best_test_fixed = max(fixed, key=fixed.get)
    row = {"split_seed": seed, "representative": p["method"], "baseline": p["baseline"],
           "representative_setting": json.dumps(meta["selected"][p["method"]], sort_keys=True),
           "difference": p["difference"], "ci_low": p["ci_low"], "ci_high": p["ci_high"],
           "oracle_gap": p["oracle_gap"], "best_test_fixed": best_test_fixed,
           "selection_regret": fixed[best_test_fixed] - fixed[p["baseline"]]}
    for method, r in summary.items():
        row[f"diff_{method}"] = float(r["diff_vs_baseline"])
        row[f"test_{method}"] = float(r["success_rate"])
    row["test_UniformExpected"] = meta["uniform_expected"]["success_rate"]
    row["test_PrunedExpected"] = meta["pruned_expected"]["success_rate"]
    check = {"split_seed": seed, "representative": p["method"],
             "representative_assignment_gain": float(checks[p["method"]]["assignment_gain"]),
             "representative_same_rate_vs_baseline": float(checks[p["method"]]["same_rate_vs_baseline"]),
             "significant_95": sum(float(r["ci_low"]) > 0 for r in checks.values()),
             "significant_adjusted": sum(float(r["adjusted_ci_low"]) > 0 for r in checks.values())}
    for method, r in checks.items():
        check[f"assignment_{method}"] = float(r["assignment_gain"])
    # 대표 정책이 평가 분할에서 각 전략을 고른 비율과, 그 분할의 검증 최하위 전략을 고른 비율 (결과를 본 뒤 추가)
    worst = meta["pruned_expected"]["excluded"]
    check["validation_worst"] = worst
    for name in meta["arms"]:
        check[f"representative_rate_{name}"] = float(summary[p["method"]][f"rate_{name}"])
    check["representative_rate_validation_worst"] = check[f"representative_rate_{worst[len('Fixed'):]}"]
    return row, check


def describe(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "sd": float(v.std(ddof=1)),
            "p2.5": float(np.quantile(v, 0.025)), "p97.5": float(np.quantile(v, 0.975)),
            "fraction_positive": float(np.mean(v > 0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--splits", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=5001)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    work = args.work.resolve()
    rewards = learn.read_jsonl(work / "analysis_rewards.jsonl")
    tasks = learn.read_jsonl(work / "tasks.jsonl")
    emb = work / "embeddings.npz"
    seeds = list(range(args.first_seed, args.first_seed + args.splits))
    jobs = [(s, rewards, tasks, emb if emb.exists() else None) for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows, checks = zip(*pool.map(one_split, jobs))
    out = work / "results"
    learn.write_csv(out / "resplit.csv", rows)
    learn.write_csv(out / "resplit_checks.csv", checks)      # 분할별 점검: 문제별 배정의 이득, 보정 전후 유의 개수
    methods = [k[5:] for k in rows[0] if k.startswith("diff_")]
    summary = {
        "n_splits": len(rows), "split_seeds": [seeds[0], seeds[-1]],
        "rule": "prepare.make_splits (stratified systematic 50/20/30) with a different seed; "
                "full learn.run protocol (validation selection, then test) on each split",
        "caveat": "re-splits reuse the same problems and cached samples; this measures split "
                  "sensitivity of the protocol, not independent replication",
        "primary_difference": describe([r["difference"] for r in rows]),
        "primary_ci_excludes_zero_above": float(np.mean([r["ci_low"] > 0 for r in rows])),
        "primary_ci_excludes_zero_below": float(np.mean([r["ci_high"] < 0 for r in rows])),
        "representative_counts": {m: sum(r["representative"] == m for r in rows)
                                  for m in sorted({r["representative"] for r in rows})},
        "baseline_counts": {m: sum(r["baseline"] == m for r in rows) for m in sorted({r["baseline"] for r in rows})},
        "best_test_fixed_counts": {m: sum(r["best_test_fixed"] == m for r in rows)
                                   for m in sorted({r["best_test_fixed"] for r in rows})},
        "validation_selected_fixed_is_test_best": float(np.mean([r["baseline"] == r["best_test_fixed"] for r in rows])),
        "selection_regret": describe([r["selection_regret"] for r in rows]),
        "oracle_gap": describe([r["oracle_gap"] for r in rows]),
        "difference_vs_validation_selected_fixed": {m: describe([r[f"diff_{m}"] for r in rows]) for m in methods},
        "test_success": {m: describe([r[f"test_{m}"] for r in rows]) for m in methods},
        # 대표 정책 대 고정 전략 각각, 무작위 선택(기댓값), 검증 최하위 전략을 뺀 무작위 선택(기댓값, 결과를 본 뒤 추가)
        "representative_vs": {ref: describe([r[f"test_{r['representative']}"] - r[f"test_{ref}"] for r in rows])
                              for ref in [m for m in methods if m.startswith("Fixed")] + ["UniformExpected", "PrunedExpected"]},
    }
    # 대표 정책이 그 분할의 검증 최하위 전략을 무작위(1/전략 수)보다 덜 고른 분할 수 (결과를 본 뒤 추가)
    n_arms = sum(k.startswith("representative_rate_") and k != "representative_rate_validation_worst" for k in checks[0])
    summary["representative_rate_validation_worst"] = {
        **describe([c["representative_rate_validation_worst"] for c in checks]),
        "below_uniform": int(sum(c["representative_rate_validation_worst"] < 1 / n_arms for c in checks)),
        "validation_worst_counts": {m: sum(c["validation_worst"] == m for c in checks)
                                    for m in sorted({c["validation_worst"] for c in checks})}}
    (out / "resplit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("primary_difference", "primary_ci_excludes_zero_above",
                                              "representative_counts", "baseline_counts",
                                              "validation_selected_fixed_is_test_best")}, indent=2))


if __name__ == "__main__":
    main()
