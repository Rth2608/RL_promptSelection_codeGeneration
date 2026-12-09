"""캐시 전체(분할 구분 없이)로 하는 사후 분석. 여기서는 모델을 고르지 않는다.

1. 전략별 실패 유형: 스스로 넣은 입력 검사(메시지가 코드의 `raise`에서 나온 경우), 오답
   (assert), 시간 초과, 필수 구문 누락, 그 밖의 실행 오류. 채점 캐시의 첫 실패 메시지를 쓴다.
2. 문제별 전략 차이의 신호와 잡음: 문제 안의 샘플링 분산과 문제 사이의 분산, 그리고
   교차 oracle (응답 3개로 전략을 고르고 나머지 2개로 채점).
3. 특징으로 어느 전략이 좋은지 예측할 수 있는가: 전체 문제, 완전정보 10겹 교차검증 ridge.
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import os

# BLAS를 단일 스레드로 고정한다. 스레드가 여러 개면 합산 순서가 달라져 결과 끝자리가 바뀌고
# 확률적 행동 선택까지 달라질 수 있다. numpy를 import하기 전에 설정해야 한다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grade  # noqa: E402
import learn  # noqa: E402

CATEGORIES = ("self_raised_validation", "wrong_output", "timeout_or_resource",
              "required_construct_missing", "other_error", "nondeterministic_test")


def raise_strings(code):
    """코드의 `raise` 문에 쓰인 문자열 조각 (6자 이상)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            for sub in ast.walk(node.exc):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and len(sub.value.strip()) >= 6:
                    out.append(sub.value.strip())
    return out


def categorize(result, code):
    error = result.get("error_type") or ""
    failing = [t for t in result.get("test_details", []) if not t.get("passed")]
    message = (failing[0].get("error_message") or "") if failing else ""
    message = re.sub(r"^Test execution error:\s*", "", message)
    if error in ("HardTimeout", "KilledByResourceLimit") or "timed out" in message.lower():
        return "timeout_or_resource"
    if error == "InspectionFailure":
        return "required_construct_missing"
    if error == "AssertionError":
        return "wrong_output"
    if message and any(s in message or message in s for s in raise_strings(code)):
        return "self_raised_validation"
    return "other_error"


def failure_messages(work, tasks, gens, rewards):
    """실패한 응답마다 첫 실패 테스트 메시지를 채점 캐시에서 가져온다.

    work/failures.jsonl에 한 번 저장해 두므로, 용량이 커서 공개하지 않는 채점 캐시가
    없어도 분석을 다시 돌릴 수 있다.
    """
    path = work / "failures.jsonl"
    if path.is_file():
        return {(r["task_id"], r["arm"], r["sample"]): r for r in learn.read_jsonl(path)}
    image_id = json.loads((work / "grade_reference.json").read_text())["image"]
    version = hashlib.sha256((ROOT / "src" / "grade.py").read_bytes()).hexdigest()
    by_id = {t["task_id"]: t for t in tasks}
    out = {}
    for r in rewards:
        if r["passed"] == r["total"]:
            continue
        key = (r["task_id"], r["arm"], r["sample"])
        cached = grade.score(by_id[r["task_id"]], gens[key], r["arm"], work, image_id, version, cached_only=True)
        if cached is None:
            raise ValueError(f"grade cache miss for {key}; run grade.py first")
        failing = [t for t in cached.get("test_details", []) if not t.get("passed")]
        out[key] = {"task_id": key[0], "arm": key[1], "sample": key[2], "error_type": r["error_type"],
                    # 같은 코드는 캐시 항목 하나를 공유한다. 난수를 쓰는 테스트가 몇 개 있어서
                    # 같은 코드를 다시 채점하면 통과하는 경우도 있다.
                    "cache_rerun_passed": cached["passed"] == cached["total"],
                    "message": (failing[0].get("error_message") or "")[:500] if failing else ""}
    path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in out.values()), encoding="utf-8")
    return out


def failure_anatomy(work, tasks, gens, rewards, arms):
    failures = failure_messages(work, tasks, gens, rewards)
    per_arm = {a: Counter() for a in arms}
    style = {a: Counter() for a in arms}
    for r in rewards:
        key = (r["task_id"], r["arm"], r["sample"])
        code = gens[key]["code"]
        style[r["arm"]]["n"] += 1
        style[r["arm"]]["has_raise"] += "raise " in code
        style[r["arm"]]["has_isinstance"] += "isinstance(" in code
        style[r["arm"]]["lines"] += sum(1 for line in code.splitlines() if line.strip())
        if r["passed"] == r["total"]:
            continue
        f = failures[key]
        if f["cache_rerun_passed"]:
            per_arm[r["arm"]]["nondeterministic_test"] += 1
            continue
        per_arm[r["arm"]][categorize({"error_type": f["error_type"],
                                      "test_details": [{"passed": False, "error_message": f["message"]}]},
                                     code)] += 1
    rows = []
    for a in arms:
        n = style[a]["n"]
        row = {"arm": a, "samples": n, "failures": sum(per_arm[a].values()),
               "share_with_raise": style[a]["has_raise"] / n, "share_with_isinstance": style[a]["has_isinstance"] / n,
               "mean_code_lines": style[a]["lines"] / n}
        for c in CATEGORIES:
            row[f"{c}_per_100_samples"] = 100.0 * per_arm[a][c] / n
        rows.append(row)
    return rows


def harmed_by_b(rewards, gens, tasks_split, arms, k):
    """A는 잘 풀고(4/5 이상) B는 못 푸는(2/5 이하) 문제."""
    succ = defaultdict(lambda: np.zeros((len(arms), k)))
    for r in rewards:
        succ[r["task_id"]][arms.index(r["arm"]), r["sample"]] = float(r["passed"] == r["total"])
    a, b = arms.index("A"), arms.index("B")
    harmed = sorted(t for t, m in succ.items() if m[a].mean() >= 0.8 and m[b].mean() <= 0.4)
    helped = sorted(t for t, m in succ.items() if m[b].mean() >= 0.8 and m[a].mean() <= 0.4)
    return {"criterion": "A passes >= 4/5 samples and B <= 2/5 (and the reverse)",
            "harmed_by_B": len(harmed), "helped_by_B": len(helped),
            "harmed_examples": harmed[:12], "helped_examples": helped[:12],
            "harmed_by_split": dict(Counter(tasks_split[t] for t in harmed))}


def signal_vs_noise(correct, arms):
    """correct: [n, K, k] 0/1 배열. 분산 분해와 교차 oracle."""
    n, n_arms, k = correct.shape
    means = correct.mean(axis=2)
    var_mean = correct.var(axis=2, ddof=1) / k                      # 전략별 평균의 샘플링 분산
    a0 = arms.index("A")
    decomposition = []
    for a in range(n_arms):
        if a == a0:
            continue
        d = means[:, a] - means[:, a0]
        observed = float(d.var(ddof=1))
        noise = float((var_mean[:, a] + var_mean[:, a0]).mean())
        decomposition.append({"contrast": f"{arms[a]}-A", "mean_difference": float(d.mean()),
                              "observed_between_problem_var": observed, "mean_sampling_var": noise,
                              "implied_true_var": max(observed - noise, 0.0),
                              "reliability": max(observed - noise, 0.0) / observed if observed > 0 else 0.0,
                              "problems_with_any_difference": int(np.count_nonzero(np.abs(d) > 0))})
    rows = []
    for select in itertools.combinations(range(k), 3):
        evaluate = [s for s in range(k) if s not in select]
        m_sel, m_eval = correct[:, :, list(select)].mean(axis=2), correct[:, :, evaluate].mean(axis=2)
        default = int(np.argmax(m_sel.mean(axis=0)))                 # 선택용 응답만으로 고른 최선 전략
        best = m_sel == m_sel.max(axis=1, keepdims=True)
        crossfit = (m_eval * best).sum(axis=1) / best.sum(axis=1)       # 동점은 무작위로 고른다고 보고 기댓값 사용
        keep_default = np.where(best[:, default], m_eval[:, default], crossfit)
        rows.append({"select": "".join(map(str, select)), "default_arm": arms[default],
                     "fixed_default": float(m_eval[:, default].mean()),
                     "crossfit_oracle": float(crossfit.mean()),
                     "crossfit_oracle_default_on_ties": float(keep_default.mean()),
                     "insample_oracle_on_eval": float(m_eval.max(axis=1).mean())})
    summary = {key: float(np.mean([r[key] for r in rows]))
               for key in ("fixed_default", "crossfit_oracle", "crossfit_oracle_default_on_ties",
                           "insample_oracle_on_eval")}
    summary["default_arm_counts"] = dict(Counter(r["default_arm"] for r in rows))
    summary["insample_oracle_5_samples"] = float(means.max(axis=1).mean())
    summary["best_fixed_5_samples"] = float(means.mean(axis=0).max())
    return decomposition, rows, summary


def ridge(lam):
    return lambda xtr, ytr, xte: xte @ np.linalg.solve(xtr.T @ xtr + lam * np.eye(xtr.shape[1]), xtr.T @ ytr)


def squared_distance(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0.0)


def kernel_ridge(lam):
    """RBF 커널 ridge. 커널 폭은 학습 fold의 제곱 거리 중앙값이고, 0번 열(절편)은 거리에서 뺀다."""
    def predict(xtr, ytr, xte):
        d2 = squared_distance(xtr[:, 1:], xtr[:, 1:])
        width, mean = np.median(d2[d2 > 0]), ytr.mean(axis=0)
        alpha = np.linalg.solve(np.exp(-d2 / width) + lam * np.eye(len(xtr)), ytr - mean)
        return np.exp(-squared_distance(xte[:, 1:], xtr[:, 1:]) / width) @ alpha + mean
    return predict


def nearest(k):
    """k-최근접 이웃 평균. 거리가 같으면 학습 fold 안의 순서로 정한다 (numpy 버전과 무관하게 같은 결과)."""
    def predict(xtr, ytr, xte):
        d2 = np.round(squared_distance(xte[:, 1:], xtr[:, 1:]), 9)        # 부동소수점 끝자리 차이로 순서가 바뀌지 않게
        return ytr[np.argsort(d2, axis=1, kind="stable")[:, :k]].mean(axis=1)
    return predict


LINEAR = [({"lambda": lam}, ridge(lam)) for lam in (1.0, 10.0, 100.0)]
NONLINEAR = [({"model": "RBF kernel ridge", "setting": lam}, kernel_ridge(lam)) for lam in (0.1, 1.0, 10.0)] + \
            [({"model": "k-nearest neighbours", "setting": k}, nearest(k)) for k in (5, 15, 40)]


def feature_cv(data, arm_names, models=LINEAR, folds=10, seed=7):
    """전체 문제 교차검증: 특징으로 전략별 정답률을 예측한다 (완전정보). 기본은 ridge, NONLINEAR는 비선형 모델."""
    parts = [data[s] for s in ("train", "val", "test")]
    correct = np.concatenate([p["correct"] for p in parts]).mean(axis=2)
    groups = np.concatenate([p["group"] for p in parts])
    raw = {name: np.concatenate([p["raw"][name] for p in parts]) for name in ("F1", "F2")}
    emb = np.concatenate([p["emb"] for p in parts]) if "emb" in parts[0] else None
    n, n_arms = correct.shape
    fold = np.random.default_rng(seed).permutation(n) % folds
    a0 = arm_names.index("A")
    rows = []
    for feats in ["F1", "F2"] + (["F3"] if emb is not None else []):
        for label, predict in models:
            pred = np.zeros_like(correct)
            fixed_pick = np.zeros(n, dtype=int)
            for f in range(folds):
                tr, te = fold != f, fold == f
                if feats == "F3":
                    mean = emb[tr].mean(axis=0)
                    _, _, vt = np.linalg.svd(emb[tr] - mean, full_matrices=False)
                    xr = np.hstack([raw["F2"], (emb - mean) @ vt[:learn.PCA_DIM].T])
                else:
                    xr = raw[feats]
                (xtr, xte), _ = learn.standardize(xr[tr], [xr[te]])
                pred[te] = predict(xtr, correct[tr], xte)
                fixed_pick[te] = int(np.argmax(correct[tr].mean(axis=0)))
            row = {"features": feats, **label}
            for a in range(n_arms):
                if a == a0:
                    continue
                d_true = correct[:, a] - correct[:, a0]
                d_pred = pred[:, a] - pred[:, a0]
                row[f"cv_r2_{arm_names[a]}-A"] = float(1 - np.mean((d_true - d_pred) ** 2) / np.var(d_true))
            choice = np.argmax(pred, axis=1)
            value = correct[np.arange(n), choice]
            fixed_value = correct[np.arange(n), fixed_pick]
            interval = learn.bootstrap(groups)
            lo, hi = interval(value - fixed_value)
            row.update(policy_success=float(value.mean()), fixed_success=float(fixed_value.mean()),
                       difference=float((value - fixed_value).mean()), diff_ci_low=lo, diff_ci_high=hi,
                       arm_shares=json.dumps({arm_names[a]: float(np.mean(choice == a)) for a in range(n_arms)}))
            rows.append(row)
    return rows


def test_count_sensitivity(work, data, rewards, arms):
    """평가 문제를 공식 테스트 수(1~2개, 3개 이상)로 나눠 기준선 대비 차이를 다시 계산한다.
    테스트가 적으면 틀린 코드가 우연히 통과할 수 있어서 결론이 그쪽에 기대는지 보려는 기술 통계."""
    results = work / "results"
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    base = metrics["primary"]["baseline"]
    test = data["test"]
    total = {r["task_id"]: r["total"] for r in rewards}
    fixed = test["correct"].mean(axis=2)                       # (문제, 전략) 기대 정답률
    per_task = {f"Fixed{a}": fixed[:, i] for i, a in enumerate(arms)}
    picks = {}
    with open(results / "decisions.csv", newline="", encoding="utf-8") as f:
        decisions = list(csv.DictReader(f))
    for r in decisions:
        picks.setdefault(r["method"], {}).setdefault(r["task_id"], []).append(float(r["success"]))
    for method, by_task in picks.items():
        per_task[method] = np.array([np.mean(by_task[t]) for t in test["id"]])
    subsets = [("all", np.ones(len(test["id"]), bool)),
               ("tests_1_2", np.array([total[t] <= 2 for t in test["id"]])),
               ("tests_3_plus", np.array([total[t] >= 3 for t in test["id"]]))]
    rows = []
    for name, mask in subsets:
        interval = learn.bootstrap([g for g, keep in zip(test["group"], mask) if keep])
        for method in [m for m in per_task if m != base]:
            diff = (per_task[method] - per_task[base])[mask]
            low, high = interval(diff)
            rows.append({"subset": name, "n_problems": int(mask.sum()), "method": method, "baseline": base,
                         "difference": float(diff.mean()), "ci_low": low, "ci_high": high})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    args = parser.parse_args()
    work = args.work.resolve()
    out = work / "results"
    tasks = learn.read_jsonl(work / "tasks.jsonl")
    rewards = learn.read_jsonl(work / "analysis_rewards.jsonl")
    gens = {(g["task_id"], g["arm"], g["sample"]): g for g in learn.read_jsonl(work / "generations.jsonl")}
    data, arms, k = learn.load(work / "analysis_rewards.jsonl", work / "tasks.jsonl", work / "embeddings.npz")
    anatomy = failure_anatomy(work, tasks, gens, rewards, arms)
    learn.write_csv(out / "failure_anatomy.csv", anatomy)
    correct = np.concatenate([data[s]["correct"] for s in ("train", "val", "test")])
    decomposition, crossfit_rows, crossfit = signal_vs_noise(correct, arms)
    learn.write_csv(out / "noise_decomposition.csv", decomposition)
    learn.write_csv(out / "crossfit_oracle.csv", crossfit_rows)
    cv_rows = feature_cv(data, arms)
    learn.write_csv(out / "feature_cv.csv", cv_rows)
    learn.write_csv(out / "feature_cv_nonlinear.csv", feature_cv(data, arms, NONLINEAR))
    learn.write_csv(out / "test_count_sensitivity.csv", test_count_sensitivity(work, data, rewards, arms))
    result = {"n_problems": int(correct.shape[0]),
              "scope": "all splits pooled; descriptive only, no model or setting is selected from it",
              "failure_anatomy": anatomy,
              "b_harm": harmed_by_b(rewards, gens, {t["task_id"]: t["split"] for t in tasks}, arms, k),
              "noise_decomposition": decomposition, "crossfit_oracle": crossfit, "feature_cv": cv_rows}
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"failure_anatomy": anatomy, "b_harm": result["b_harm"], "noise": decomposition,
                      "crossfit": crossfit,
                      "feature_cv_best": max(cv_rows, key=lambda r: r["difference"])}, indent=1))


if __name__ == "__main__":
    main()
