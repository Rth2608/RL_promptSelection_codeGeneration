"""무작위 로깅 정책의 로그만으로 정책을 학습하는 오프라인 RL (IPS).

무작위 로깅 정책(propensity 1/K, seed 731)이 문제마다 전략 하나를 골라 응답 하나의 보상만
기록한다. 학습(IPS 목적)과 추정(IPS, SNIPS, DR)에는 이 로그만 쓰고, 전체 결과 표는 선택이
끝난 뒤 실제 기대 정답률을 계산할 때만 읽는다.

점검: 로그는 문제마다 응답 하나뿐이라 로깅 시드에 따라 결과가 달라질 수 있다. 로깅 시드만
CHECK_LOGGING_SEEDS로 바꿔 같은 절차를 되풀이한 결과를 offline_logging_seeds.csv에 남긴다.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import os

# BLAS를 단일 스레드로 고정한다. 스레드가 여러 개면 합산 순서가 달라져 결과 끝자리가 바뀌고
# 확률적 행동 선택까지 달라질 수 있다. numpy를 import하기 전에 설정해야 한다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

from learn import EPOCHS, SEEDS, bootstrap, build_features, choose, load, softmax, write_csv


LOGGING_SEED = 731
CHECK_LOGGING_SEEDS = range(1, 41)      # 로깅 시드 민감도 점검용
RATES = (0.01, 0.05)


@dataclass(frozen=True)
class BanditLog:
    x: dict
    action: np.ndarray
    reward: np.ndarray
    success: np.ndarray
    propensity: float


def collect_log(data, n_arms, destination=None, logging_seed=LOGGING_SEED):
    """무작위 로깅 정책을 시뮬레이션한다. 고른 행동의 보상만 로그에 남는다. destination이 있으면 CSV로도 쓴다."""
    logs, lines = {}, [("task_id", "group", "split", "arm_index", "sample", "propensity",
                        "observed_partial", "observed_success")]
    streams = np.random.SeedSequence(logging_seed).spawn(3)
    for key, stream in zip(("train", "val", "test"), streams):
        part = data[key]
        rng = np.random.default_rng(stream)
        n, k = len(part["id"]), part["partial"].shape[2]
        action = rng.integers(0, n_arms, size=n)
        sample = rng.integers(0, k, size=n)
        rows = np.arange(n)
        log = BanditLog(part["x"], action, part["partial"][rows, action, sample],
                        part["correct"][rows, action, sample], 1.0 / n_arms)
        logs[key] = log
        lines.extend((part["id"][i], part["group"][i], key, int(action[i]), int(sample[i]),
                      log.propensity, float(log.reward[i]), int(log.success[i])) for i in range(n))
    if destination is not None:
        with destination.open("w", newline="", encoding="utf-8") as output:
            csv.writer(output).writerows(lines)
    return logs


def fit(log, feats, n_arms, rate, seed):
    """softmax 선형 정책에서 mean r·π(a|x)/μ(a|x)를 SGD로 최대화한다 (a는 로그의 행동)."""
    x = log.x[feats]
    rng = np.random.default_rng(seed)
    theta = np.zeros((n_arms, x.shape[1]))
    for _ in range(EPOCHS):
        for i in rng.permutation(len(x)):
            pi = softmax(theta @ x[i])
            a = log.action[i]
            grad_log = -pi
            grad_log[a] += 1.0
            theta += rate * (log.reward[i] * pi[a] / log.propensity) * np.outer(grad_log, x[i])
    return {"policy": theta}


def reward_model(log, feats, n_arms, lam=1.0):
    """DR 추정에 쓰는 보상 모델: 로그의 정답 여부에 대한 전략별 ridge 회귀."""
    x = log.x[feats]
    d = x.shape[1]
    q = np.zeros((n_arms, d))
    for a in range(n_arms):
        m = log.action == a
        q[a] = np.linalg.solve(x[m].T @ x[m] + lam * np.eye(d), x[m].T @ log.success[m])
    return q


def estimates(actions, log, q_hat, feats):
    """로그만으로 결정적 목표 정책의 값을 추정한다 (IPS, SNIPS, DR)."""
    matched = (actions == log.action).astype(float)
    w = matched / log.propensity
    ips = float(np.mean(w * log.success))
    snips = float(np.sum(w * log.success) / np.sum(w)) if w.sum() else float("nan")
    q = log.x[feats] @ q_hat.T
    rows = np.arange(len(actions))
    dr = float(np.mean(q[rows, actions] + w * (log.success - q[rows, log.action])))
    return {"n": len(actions), "matches": int(matched.sum()), "match_rate": float(matched.mean()),
            "ips_success": ips, "snips_success": snips, "dr_success": dr,
            "ips_partial": float(np.mean(w * log.reward))}


def truth(actions, part):
    rows = np.arange(len(actions))
    return {"true_success": float(part["correct"].mean(2)[rows, actions].mean()),
            "true_partial": float(part["partial"].mean(2)[rows, actions].mean())}


def select(logs, feature_sets, n_arms):
    """검증 로그의 IPS 추정으로 특징과 학습률을 고른다. (선택 결과, 탐색 기록)을 돌려준다."""
    sweep, best = [], None
    for feats in feature_sets:
        q_val = reward_model(logs["train"], feats, n_arms)
        for rate in RATES:
            trials = [fit(logs["train"], feats, n_arms, rate, seed) for seed in SEEDS]
            metrics = [estimates(choose("Offline", w, logs["val"].x[feats], 0, n_arms), logs["val"], q_val, feats)
                       for w in trials]
            key = tuple(float(np.mean([m[k] for m in metrics])) for k in ("ips_success", "ips_partial"))
            sweep.append({"features": feats, "lr": rate, "val_ips_success": key[0], "val_ips_partial": key[1]})
            if best is None or key > best[0]:
                best = (key, feats, rate, trials)
    return best, sweep


def logging_seed_check(data, feature_sets, arm_names):
    """로깅 시드만 바꿔 학습과 선택을 되풀이하고, 얻은 정책의 실제 평가 정답률(시드 평균)을 모은다."""
    part, n_arms, rows = data["test"], len(arm_names), []
    success = part["correct"].mean(2)
    for logging_seed in (LOGGING_SEED, *CHECK_LOGGING_SEEDS):
        logs = collect_log(data, n_arms, logging_seed=logging_seed)
        (_, feats, rate, trials), _ = select(logs, feature_sets, n_arms)
        picks = np.array([choose("Offline", w, part["x"][feats], 0, n_arms) for w in trials])
        share = np.bincount(picks.ravel(), minlength=n_arms) / picks.size
        rows.append({"logging_seed": logging_seed, "main": int(logging_seed == LOGGING_SEED), "features": feats,
                     "lr": rate, "true_success": float(np.mean([success[np.arange(len(a)), a].mean() for a in picks])),
                     **{f"rate_{name}": float(share[a]) for a, name in enumerate(arm_names)}})
    return rows


def run(cache, tasks_path, out, embeddings=None):
    out.mkdir(parents=True, exist_ok=True)
    data, arm_names, _ = load(cache, tasks_path, embeddings)
    n_arms = len(arm_names)
    feature_sets, _ = build_features(data)
    logs = collect_log(data, n_arms, out / "offline_log.csv")
    (_, feats, rate, trials), sweep = select(logs, feature_sets, n_arms)
    q_test = reward_model(logs["train"], feats, n_arms)
    fixed_val = [estimates(np.full(len(logs["val"].action), a), logs["val"], q_test, feats) for a in range(n_arms)]
    fixed = max(range(n_arms), key=lambda a: (fixed_val[a]["ips_success"], fixed_val[a]["ips_partial"]))

    log, part = logs["test"], data["test"]
    per_seed, per_task, picks = [], [], []
    rows = np.arange(len(log.action))
    for seed, w in zip(SEEDS, trials):
        acts = choose("Offline", w, log.x[feats], 0, n_arms)
        per_seed.append({"seed": seed, **estimates(acts, log, q_test, feats), **truth(acts, part)})
        per_task.append(part["correct"].mean(2)[rows, acts])
        picks.append(acts)
    # 문제별 실제 정답률(시드 평균)을 고정 전략, 무작위 선택과 비교한다. 선택이 끝난 뒤 전체 결과
    # 표에서 읽고, learn.py와 같은 paired bootstrap을 쓴다.
    interval = bootstrap(part["group"])
    per_task = np.mean(per_task, axis=0)
    arm_success = part["correct"].mean(2)
    lo, hi = interval(per_task)
    comparison = {"success": float(per_task.mean()), "ci_low": lo, "ci_high": hi, "differences": {}}
    for ref, values in [(f"Fixed{name}", arm_success[:, a]) for a, name in enumerate(arm_names)] + \
            [("UniformExpected", arm_success.mean(1))]:
        lo, hi = interval(per_task - values)
        comparison["differences"][ref] = {"reference_success": float(values.mean()),
                                          "difference": float((per_task - values).mean()), "ci_low": lo, "ci_high": hi}
    share = np.bincount(np.concatenate(picks), minlength=n_arms) / sum(len(a) for a in picks)
    comparison["arm_rates"] = {name: float(share[a]) for a, name in enumerate(arm_names)}
    keys = ("match_rate", "ips_success", "snips_success", "dr_success", "ips_partial", "true_success", "true_partial")
    test = {k: float(np.mean([row[k] for row in per_seed])) for k in keys}
    test["n"] = len(log.action)
    fixed_acts = np.full(len(log.action), fixed)
    result = {"method": "OfflineIPS", "logging_policy": f"uniform over {n_arms} arms", "logging_seed": LOGGING_SEED,
              "propensity": 1.0 / n_arms, "seeds": list(SEEDS), "epochs": EPOCHS,
              "selected": {"features": feats, "lr": rate},
              "selection": "validation-log IPS success, then IPS partial",
              "training_objective": "IPS estimate of expected partial reward of the stochastic policy",
              "evaluation_policy": "greedy argmax of learned logits",
              "estimators": "IPS, self-normalised IPS, doubly robust (ridge reward model fit on the train log)",
              "test_reference": "true expected success from the full cache, opened only after selection",
              "split_counts": {k: int(len(v.action)) for k, v in logs.items()},
              "validation": sweep, "test": test, "per_seed": per_seed, "test_comparison": comparison,
              "fixed": {"arm": arm_names[fixed], **estimates(fixed_acts, log, q_test, feats),
                        **truth(fixed_acts, part)}}
    (out / "offline_ips.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(out / "offline_logging_seeds.csv", logging_seed_check(data, feature_sets, arm_names))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.tasks, args.out, args.embeddings)["test"], indent=2))
