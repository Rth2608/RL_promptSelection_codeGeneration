"""캐시된 CodeEval 환경에서 1-step contextual bandit 정책을 학습한다.

환경: 에피소드는 문제 하나. 상태 x는 문제 지문의 특징 벡터, 행동 a는 프롬프트 전략 K개 중
하나, 보상은 그 전략의 응답 하나가 통과한 테스트 비율이다. 캐시에는 (문제, 전략)마다 응답
k개가 있고 step마다 그중 하나를 무작위로 뽑는다. 알고리즘은 고른 행동의 보상만 본다.

선택: 방법별 하이퍼파라미터(특징 세트 포함)는 검증 정답률로 고른다. 대표 학습 정책과 기준선
(검증 최고 고정 전략)도 평가 분할을 읽기 전에 정한다. 평가 점수는 고른 전략의 응답 k개
평균인 기대 정답률(pass@1 추정)이다.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import os

# BLAS를 단일 스레드로 고정한다. 스레드가 여러 개면 합산 순서가 달라져 결과 끝자리가 바뀌고
# 확률적 행동 선택까지 달라질 수 있다. numpy를 import하기 전에 설정해야 한다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np


SEEDS = (11, 22, 33, 44, 55)
EPOCHS = 6
PPO_BATCH = 8
PPO_UPDATES = 4
PCA_DIM = 16
RIDGE = 1.0
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"
ARM_LABELS = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("arm_labels", {}) if CONFIG_PATH.exists() else {}
CONTEXTUAL = ("EpsilonGreedy", "LinUCB", "REINFORCE", "ActorCritic", "PPO")


def grids(feature_sets):
    return {
        "UCB1": [{}],
        "EpsilonGreedy": [{"epsilon": e, "features": f} for f in feature_sets for e in (0.05, 0.2)],
        "LinUCB": [{"alpha": a, "features": f} for f in feature_sets for a in (0.1, 0.5, 1.0)],
        "REINFORCE": [{"lr": lr, "features": f} for f in feature_sets for lr in (0.01, 0.05)],
        "ActorCritic": [{"lr": lr, "value_lr": 0.03, "features": f} for f in feature_sets for lr in (0.01, 0.05)],
        "PPO": [{"lr": 0.04, "value_lr": 0.03, "clip": c, "features": f} for f in feature_sets for c in (0.1, 0.2)],
    }


# ---------- 데이터

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load(cache, tasks_path, embeddings=None):
    """분할별 배열을 돌려준다: 특징, 결과 텐서 [n, K, k], 메타데이터."""
    tasks = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows = read_jsonl(cache)
    arms = sorted({r["arm"] for r in rows})
    k = 1 + max(r["sample"] for r in rows)
    ids = sorted({r["task_id"] for r in rows})
    index = {t: i for i, t in enumerate(ids)}
    shape = (len(ids), len(arms), k)
    partial, correct, tokens = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    for r in rows:
        i, a, s = index[r["task_id"]], arms.index(r["arm"]), r["sample"]
        if not np.isnan(partial[i, a, s]):
            raise ValueError(f"repeated outcome {r['task_id']} {r['arm']} {s}")
        if not (type(r["passed"]) is int and type(r["total"]) is int and 0 <= r["passed"] <= r["total"] > 0):
            raise ValueError(f"invalid score {r['task_id']} {r['arm']} {s}")
        if r["split"] != tasks[r["task_id"]]["split"] or r["group"] != tasks[r["task_id"]]["group"]:
            raise ValueError(f"metadata mismatch {r['task_id']}")
        partial[i, a, s] = r["passed"] / r["total"]
        correct[i, a, s] = float(r["passed"] == r["total"])
        tokens[i, a, s] = r["tokens"]
    if np.isnan(partial).any():
        raise ValueError("incomplete outcome table: every (task, arm, sample) is required")
    emb = None
    if embeddings is not None and Path(embeddings).exists():
        with np.load(embeddings) as z:
            lookup = {str(t): v for t, v in zip(z["ids"], z["embeddings"])}
        if all(t in lookup for t in ids):
            emb = np.stack([lookup[t] for t in ids]).astype(float)
    data = {}
    for split in ("train", "val", "test"):
        rows_i = [index[t] for t in ids if tasks[t]["split"] == split]
        if not rows_i:
            raise ValueError(f"no problems in split {split}")
        part = {
            "id": [ids[i] for i in rows_i],
            "group": [tasks[ids[i]]["group"] for i in rows_i],
            "topic": [tasks[ids[i]]["topic"] for i in rows_i],
            "complexity": [tasks[ids[i]]["complexity"] for i in rows_i],
            "raw": {"F1": np.asarray([tasks[ids[i]]["x"] for i in rows_i], dtype=float),
                    "F2": np.asarray([tasks[ids[i]]["x2"] for i in rows_i], dtype=float)},
            "partial": partial[rows_i], "correct": correct[rows_i], "tokens": tokens[rows_i],
        }
        if emb is not None:
            part["emb"] = emb[rows_i]
        data[split] = part
    groups = defaultdict(set)
    for split, part in data.items():
        for g in part["group"]:
            groups[g].add(split)
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError("a problem group appears in more than one split")
    return data, arms, k


def standardize(train, others):
    """학습 분할의 평균과 표준편차로 표준화한다. 0번 열(절편)은 그대로 둔다."""
    center, scale = train.mean(axis=0), train.std(axis=0)
    keep = scale > 1e-12
    center[0], scale[0], keep[0] = 0.0, 1.0, True
    scale[~keep] = 1.0
    out = []
    for x in (train, *others):
        z = (x - center) / scale
        z[:, ~keep] = 0.0
        out.append(z)
    return out, {"center": center, "scale": scale, "keep": keep}


def build_features(data):
    """tasks.jsonl의 F1, F2와 F3 = F2 + 생성기 임베딩 PCA (학습 분할로만 적합)."""
    sets = ["F1", "F2"]
    if "emb" in data["train"]:
        sets.append("F3")
    params = {}
    splits = ("train", "val", "test")
    for name in sets:
        if name == "F3":
            mean = data["train"]["emb"].mean(axis=0)
            _, _, vt = np.linalg.svd(data["train"]["emb"] - mean, full_matrices=False)
            comps = vt[:PCA_DIM]
            raws = [np.hstack([data[s]["raw"]["F2"], (data[s]["emb"] - mean) @ comps.T]) for s in splits]
            params["F3_pca"] = {"mean": mean, "components": comps}
        else:
            raws = [data[s]["raw"][name] for s in splits]
        scaled, scaler = standardize(raws[0], raws[1:])
        params[name] = scaler
        for s, x in zip(splits, scaled):
            data[s].setdefault("x", {})[name] = x
    return sets, params


# ---------- 정책

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def environment(partial, rng):
    """확률적 step 한 번: 고른 전략의 캐시 응답 중 하나를 무작위로 돌려준다."""
    k = partial.shape[2]

    def step(i, action):
        return float(partial[i, action, rng.integers(k)])
    return step


def ppo_update(weights, cfg, states, actions, old_prob, rewards):
    """현재 정책으로 모은 배치 하나에 clipped surrogate 갱신을 하고, 그 배치는 버린다."""
    policy, value = weights["policy"], weights["value"]
    n, n_arms = len(actions), policy.shape[0]
    onehot = np.eye(n_arms)[actions]
    advantages = rewards - states @ value          # 1-step TD 오차, V(종단) = 0
    old_dist = softmax(states @ policy.T)
    clipped = 0
    for _ in range(PPO_UPDATES):
        pi = softmax(states @ policy.T)
        ratio = pi[np.arange(n), actions] / np.maximum(old_prob, 1e-12)
        active = np.where(advantages >= 0, ratio <= 1 + cfg["clip"], ratio >= 1 - cfg["clip"])
        clipped += int(np.count_nonzero(~active & (advantages != 0)))
        coef = active * ratio * advantages            # d/dθ of ratio·A = ratio·A·∇log π
        policy += cfg["lr"] * ((coef[:, None] * (onehot - pi)).T @ states) / n
        value += cfg["value_lr"] * (states.T @ (rewards - states @ value)) / n
    post = softmax(states @ policy.T)
    ratio_after = post[np.arange(n), actions] / np.maximum(old_prob, 1e-12)
    outside = int(np.count_nonzero(np.abs(ratio_after - 1) > cfg["clip"]))
    kl = float(np.sum(old_dist * (np.log(np.maximum(old_dist, 1e-15)) - np.log(np.maximum(post, 1e-15)))))
    return clipped, outside, kl


def train(method, cfg, x, partial, seed, diagnostics=None, on_epoch=None, epochs=None, on_step=None):
    """on_epoch(epoch, w)는 에포크가 끝날 때마다, on_step(i, a)는 전략을 고를 때마다 호출한다
    (둘 다 난수를 쓰지 않으므로 학습 결과는 같다).
    cfg의 ridge, c(UCB1 탐색 상수), batch(PPO 배치)는 넓힌 탐색(supplement.py)에서만 바꾸고, 본실험은 기본값을 쓴다.
    epochs와 REINFORCEBaseline(보상의 이동 평균을 baseline으로 쓰는 REINFORCE)은 추가 분석(supplement.py)에서만 쓴다."""
    n, d = x.shape
    n_arms = partial.shape[1]
    order_rng, act_rng, env_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    draw = environment(partial, env_rng)

    def step(i, action):
        if on_step is not None:
            on_step(i, action)
        return draw(i, action)
    if method == "UCB1":
        w = {"counts": np.zeros(n_arms, dtype=int), "means": np.zeros(n_arms)}
    elif method in ("EpsilonGreedy", "LinUCB"):
        w = {"Vinv": np.tile(np.eye(d) / cfg.get("ridge", RIDGE), (n_arms, 1, 1)), "b": np.zeros((n_arms, d))}
    else:
        w = {"policy": np.zeros((n_arms, d))}
        if method in ("ActorCritic", "PPO"):
            w["value"] = np.zeros(d)
        if method == "REINFORCEBaseline":
            w["baseline"] = np.zeros(1)
    history = []
    batch = cfg.get("batch", PPO_BATCH)
    for epoch in range(EPOCHS if epochs is None else epochs):
        order = order_rng.permutation(n)
        total = 0.0
        if method == "PPO":
            clipped = outside = 0
            kl = 0.0
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                states = x[idx]
                dist = softmax(states @ w["policy"].T)
                actions = np.array([act_rng.choice(n_arms, p=p) for p in dist])
                old_prob = dist[np.arange(len(idx)), actions]
                rewards = np.array([step(i, a) for i, a in zip(idx, actions)])
                c, o, k = ppo_update(w, cfg, states, actions, old_prob, rewards)
                clipped, outside, kl, total = clipped + c, outside + o, kl + k, total + rewards.sum()
            if diagnostics is not None:
                diagnostics.append({"method": method, "setting": json.dumps(cfg, sort_keys=True), "seed": seed,
                                    "epoch": epoch + 1, "n_episodes": n, "gradient_evaluations": PPO_UPDATES * n,
                                    "clipped_gradient_fraction": clipped / (PPO_UPDATES * n),
                                    "post_ratio_outside_fraction": outside / n, "post_kl_old_new": kl / n})
        else:
            for i in order:
                s = x[i]
                if method == "UCB1":
                    counts, means = w["counts"], w["means"]
                    unseen = np.flatnonzero(counts == 0)
                    if unseen.size:
                        a = int(act_rng.choice(unseen))
                    else:
                        scores = means + np.sqrt(cfg.get("c", 2.0) * np.log(counts.sum() + 1) / counts)
                        a = int(act_rng.choice(np.flatnonzero(scores == scores.max())))
                    r = step(i, a)
                    counts[a] += 1
                    means[a] += (r - means[a]) / counts[a]
                elif method in ("EpsilonGreedy", "LinUCB"):
                    vinv, b = w["Vinv"], w["b"]
                    scores = np.einsum("aij,aj,i->a", vinv, b, s)
                    if method == "LinUCB":
                        scores = scores + cfg["alpha"] * np.sqrt(np.maximum(np.einsum("i,aij,j->a", s, vinv, s), 0))
                    if method == "EpsilonGreedy" and act_rng.random() < cfg["epsilon"]:
                        a = int(act_rng.integers(n_arms))
                    else:
                        a = int(act_rng.choice(np.flatnonzero(np.isclose(scores, scores.max()))))
                    r = step(i, a)
                    u = vinv[a] @ s                                   # Sherman-Morrison 갱신
                    vinv[a] -= np.outer(u, u) / (1.0 + s @ u)
                    b[a] += r * s
                else:
                    pi = softmax(w["policy"] @ s)
                    a = int(act_rng.choice(n_arms, p=pi))
                    r = step(i, a)
                    advantage = r
                    if method == "ActorCritic":
                        advantage = r - s @ w["value"]                 # TD 오차, V(종단) = 0
                        w["value"] += cfg["value_lr"] * advantage * s
                    elif method == "REINFORCEBaseline":
                        advantage = r - w["baseline"][0]              # 상태와 무관한 baseline (보상의 이동 평균)
                        w["baseline"][0] += cfg["baseline_lr"] * advantage
                    grad_log = -pi
                    grad_log[a] += 1.0
                    w["policy"] += cfg["lr"] * advantage * np.outer(grad_log, s)
                total += r
        history.append(float(total / n))
        if on_epoch is not None:
            on_epoch(epoch + 1, w)
    return w, history


def choose(method, w, x, seed, n_arms):
    """검증과 평가에 쓰는 greedy 정책 (탐색 없음)."""
    if method == "Uniform":
        return np.random.default_rng(seed + 10000).integers(0, n_arms, len(x))
    if method.startswith("Fixed"):
        return np.full(len(x), int(method[len("Fixed"):]))
    if method == "UCB1":
        return np.full(len(x), int(np.argmax(w["means"])))
    if "Vinv" in w:
        theta = np.einsum("aij,aj->ai", w["Vinv"], w["b"])
        return np.argmax(x @ theta.T, axis=1)
    if "ridge" in w:
        return np.argmax(x @ w["ridge"].T, axis=1)
    return np.argmax(x @ w["policy"].T, axis=1)


def score(split, arms_chosen):
    rows = np.arange(len(arms_chosen))
    return {"success": split["correct"].mean(axis=2)[rows, arms_chosen],
            "partial": split["partial"].mean(axis=2)[rows, arms_chosen],
            "tokens": split["tokens"].mean(axis=2)[rows, arms_chosen], "arms": arms_chosen}


def oracle_arms(split):
    """문제별 최선 전략: 기대 정답률, 부분 점수, 적은 토큰 수 순으로 정한다."""
    succ, part, tok = (split[k].mean(axis=2) for k in ("correct", "partial", "tokens"))
    return np.array([max(range(succ.shape[1]), key=lambda a: (succ[i, a], part[i, a], -tok[i, a]))
                     for i in range(succ.shape[0])])


def fit_full_information(x, partial, lam):
    """모든 전략의 기대 보상에 대한 ridge 회귀. 보상을 전부 볼 수 있을 때의 참고선."""
    d = x.shape[1]
    target = partial.mean(axis=2)
    return {"ridge": np.stack([np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ target[:, a])
                               for a in range(target.shape[1])])}


# ---------- 통계

ADJUSTED_DRAWS = 100_000      # 다중비교 보정 구간은 꼬리(0.4%)를 쓰므로 반복을 늘린다


def bootstrap(groups, draws=2000, seed=602):
    """문제 그룹 단위 paired bootstrap. 구간을 계산하는 함수를 돌려준다."""
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    picks = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))

    def interval(values, level=0.95):
        sums = np.bincount(inverse, weights=values, minlength=len(unique))
        reps = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        tails = (0.025, 0.975) if level == 0.95 else ((1 - level) / 2, (1 + level) / 2)
        return [float(v) for v in np.quantile(reps, tails)]
    return interval


def bootstrap_with_seeds(groups, n_seeds, draws=2000, seed=603):
    """문제 그룹과 학습 시드를 함께 리샘플하는 구간. 값은 [시드, 문제] 행렬로 받는다."""
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(unique), size=(draws, len(unique)))
    seed_picks = rng.integers(0, n_seeds, size=(draws, n_seeds))

    def interval(matrix):
        reps = np.empty(draws)
        for b in range(draws):
            values = matrix[seed_picks[b]].mean(axis=0)
            sums = np.bincount(inverse, weights=values, minlength=len(unique))
            reps[b] = sums[picks[b]].sum() / counts[picks[b]].sum()
        return [float(v) for v in np.quantile(reps, (0.025, 0.975))]
    return interval


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------- 실험

def search(grid, train_set, val, n_arms):
    """검증 세트로 방법마다 하이퍼파라미터(특징 세트 포함)를 고른다. 평가 분할은 쓰지 않는다.
    기준은 시드 평균 (검증 기대 정답률, 부분 점수)이고, 같으면 먼저 나온 설정을 둔다."""
    sweeps, diagnostics, selected, val_best, trained = [], [], {}, {}, {}
    for method, configs in grid.items():
        for cfg in configs:
            feats = cfg.get("features", "F1")
            weights, vals = {}, []
            for seed in SEEDS:
                w, _ = train(method, cfg, train_set["x"][feats], train_set["partial"], seed,
                             diagnostics if method == "PPO" else None)
                weights[seed] = w
                res = score(val, choose(method, w, val["x"][feats], seed, n_arms))
                vals.append((res["success"].mean(), res["partial"].mean()))
            key = tuple(float(v) for v in np.mean(vals, axis=0))
            sweeps.append({"method": method, "setting": json.dumps(cfg, sort_keys=True), "features": cfg.get("features", "none"),
                           "val_success_rate": key[0], "val_partial": key[1],
                           "val_seed_sd": float(np.std([v[0] for v in vals], ddof=1))})
            if method not in val_best or key > val_best[method]:
                val_best[method], selected[method], trained[method] = key, cfg, weights
    return sweeps, diagnostics, selected, val_best, trained


def full_information(feature_sets, train_set, val, n_arms, sweeps):
    """완전정보 참고선 (bandit 아님): 모든 전략의 결과로 전략별 ridge를 적합하고 검증으로 고른다."""
    best = None
    for feats in feature_sets:
        for lam in (1.0, 10.0, 100.0):
            w = fit_full_information(train_set["x"][feats], train_set["partial"], lam)
            res = score(val, choose("FullInfo", w, val["x"][feats], 0, n_arms))
            key = (float(res["success"].mean()), float(res["partial"].mean()))
            sweeps.append({"method": "FullInfoRidge", "setting": json.dumps({"lambda": lam, "features": feats}),
                           "features": feats, "val_success_rate": key[0], "val_partial": key[1], "val_seed_sd": 0.0})
            if best is None or key > best[0]:
                best = (key, {"lambda": lam, "features": feats}, w)
    return best[1], best[2]


def evaluate_test(test, arm_names, grid, selected, trained, fi_cfg, fi_w, interval):
    """평가 분할에서 고정 전략, 무작위 선택, 학습 정책, 참고선의 기대 정답률. 여기서는 아무것도 고르지 않는다."""
    n_arms = len(arm_names)
    per_task, summaries, decisions, seed_scores, chosen = {}, [], [], [], {}

    def record(method, kind, runs, setting=""):
        success = np.asarray([r["success"] for r in runs])
        per_task[method] = success.mean(axis=0)
        lo, hi = interval(per_task[method])
        arms_all = np.concatenate([r["arms"] for r in runs])
        row = {"method": method, "kind": kind, "setting": setting, "n": len(runs[0]["arms"]),
               "success_rate": float(success.mean()), "ci_low": lo, "ci_high": hi,
               "avg_partial": float(np.mean([r["partial"] for r in runs])),
               "avg_tokens": float(np.mean([r["tokens"] for r in runs])),
               "seed_sd": float(np.std(success.mean(axis=1), ddof=1)) if len(runs) > 1 else 0.0}
        for a, name in enumerate(arm_names):
            row[f"rate_{name}"] = float(np.mean(arms_all == a))
        summaries.append(row)

    for a in range(n_arms):
        record(f"Fixed{arm_names[a]}", "fixed", [score(test, choose(f"Fixed{a}", {}, test["x"]["F1"], 0, n_arms))])
    record("Uniform", "baseline", [score(test, choose("Uniform", {}, test["x"]["F1"], seed, n_arms)) for seed in SEEDS])
    for method in grid:
        cfg = selected[method]
        feats = cfg.get("features", "F1")
        runs = []
        for seed in SEEDS:
            res = score(test, choose(method, trained[method][seed], test["x"][feats], seed, n_arms))
            runs.append(res)
            chosen.setdefault(method, []).append(res["arms"])
            seed_scores.append({"method": method, "seed": seed, "n": len(res["arms"]),
                                "success_rate": float(res["success"].mean()),
                                "avg_partial": float(res["partial"].mean())})
            for i, a in enumerate(res["arms"]):
                decisions.append({"task_id": test["id"][i], "topic": test["topic"][i],
                                  "complexity": test["complexity"][i], "method": method, "seed": seed,
                                  "arm": arm_names[a], "success": float(res["success"][i]),
                                  "partial": float(res["partial"][i]), "tokens": float(res["tokens"][i])})
        record(method, "context-free bandit" if method == "UCB1" else "contextual learner", runs,
               json.dumps(cfg, sort_keys=True))
    record("FullInfoRidge", "reference (full feedback)",
           [score(test, choose("FullInfo", fi_w, test["x"][fi_cfg["features"]], 0, n_arms))],
           json.dumps(fi_cfg, sort_keys=True))
    record("Oracle", "reference (upper bound)", [score(test, oracle_arms(test))])
    return per_task, summaries, decisions, seed_scores, chosen


def policy_checks(chosen, per_task, base_name, test, n_arms, interval):
    """평가가 끝난 뒤의 서술용 점검 (아무것도 고르지 않음).
    1) 알고리즘 여러 개를 같은 기준선과 비교하므로 Bonferroni로 보정한 구간도 남긴다.
    2) 각 정책이 고른 전략 비율을 그대로 두고 문제와의 연결만 없앤 정책(문맥 없이 같은 비율로 무작위 선택)과
       비교한다. 차이가 문제별 배정의 이득이고, 나머지는 어떤 전략을 얼마나 자주 고르느냐의 효과다.
    3) 신뢰구간은 학습한 시드 5개를 고정한 조건부 구간이다. 시드도 함께 리샘플한 구간을 따로 남긴다."""
    family = 1 - 0.05 / len(chosen)
    wide = bootstrap(test["group"], draws=ADJUSTED_DRAWS)
    seeded = bootstrap_with_seeds(test["group"], len(SEEDS))
    arm_success = test["correct"].mean(axis=2)
    checks = []
    for method, picks in chosen.items():
        effect = per_task[method] - per_task[base_name]
        mixture = np.mean([arm_success @ (np.bincount(a, minlength=n_arms) / len(a)) for a in picks], axis=0)
        row = {"method": method, "n": len(mixture), "family_size": len(chosen), "family_level": family,
               "adjusted_draws": ADJUSTED_DRAWS, "diff_vs_baseline": float(effect.mean())}
        row["ci_low"], row["ci_high"] = interval(effect)
        row["adjusted_ci_low"], row["adjusted_ci_high"] = wide(effect, family)
        row["same_rate_success"] = float(mixture.mean())
        for key, diff in (("same_rate_vs_baseline", mixture - per_task[base_name]),
                          ("assignment_gain", per_task[method] - mixture)):
            row[key] = float(diff.mean())
            row[f"{key}_ci_low"], row[f"{key}_ci_high"] = interval(diff)
        by_seed = np.array([arm_success[np.arange(len(a)), a] for a in picks]) - per_task[base_name]
        row["seed_problem_ci_low"], row["seed_problem_ci_high"] = seeded(by_seed)
        checks.append(row)
    return checks


def training_process(grid, selected, trained, train_set, val, test, arm_names):
    """선택된 설정의 학습 과정 (기록만 함, 아무것도 고르지 않음).
    1) 정책 기울기 계열의 정책 분포: 평가 분할에서 greedy와, 정책 그대로 뽑을 때의 기대 정답률
    2) 에포크마다 탐색 없는 정책의 검증 기대 정답률과 전략 선택률 (평가 분할은 쓰지 않음)
    3) 학습 중 누적 pseudo-regret: 학습 분할에서 평균 부분 점수가 가장 높은 고정 전략을 같은 문제 순서로 냈을 때와
       비교한 기대 부분 점수의 차이 (보상 표본의 잡음은 빼고 기댓값으로 계산)"""
    n_arms = len(arm_names)
    arm_success = test["correct"].mean(axis=2)
    train_mean = train_set["partial"].mean(axis=2)
    best_fixed = int(np.argmax(train_mean.mean(axis=0)))
    every = max(1, len(train_mean) // 10)
    sharpness, curve, regret = [], [], []
    for method in grid:
        feats = selected[method].get("features", "F1")
        for seed in SEEDS:
            w = trained[method][seed]
            if "policy" in w:
                pi = softmax(test["x"][feats] @ w["policy"].T)
                top = pi.max(axis=1)
                sharpness.append({"method": method, "seed": seed, "mean_max_prob": float(top.mean()),
                                  "median_max_prob": float(np.median(top)),
                                  "greedy_success": float(arm_success[np.arange(len(top)), pi.argmax(axis=1)].mean()),
                                  "stochastic_success": float((pi * arm_success).sum(axis=1).mean())})
    for method in grid:
        cfg = selected[method]
        feats = cfg.get("features", "F1")
        for seed in SEEDS:
            def log(epoch, w, method=method, seed=seed, feats=feats):
                res = score(val, choose(method, w, val["x"][feats], seed, n_arms))
                curve.append({"method": method, "seed": seed, "epoch": epoch,
                              "val_success": float(res["success"].mean()),
                              **{f"rate_{name}": float(np.mean(res["arms"] == a)) for a, name in enumerate(arm_names)}})
            steps = []
            w, _ = train(method, cfg, train_set["x"][feats], train_set["partial"], seed, on_epoch=log,
                         on_step=lambda i, a, steps=steps: steps.append((i, a)))
            if any(not np.array_equal(w[key], trained[method][seed][key]) for key in w):
                raise RuntimeError(f"retraining {method} (seed {seed}) did not reproduce the selected policy")
            idx, acts = np.array(steps).T
            step_regret = train_mean[idx, best_fixed] - train_mean[idx, acts]
            uniform_regret = train_mean[idx, best_fixed] - train_mean[idx].mean(axis=1)
            total, total_uniform = np.cumsum(step_regret), np.cumsum(uniform_regret)
            for t in sorted(set(range(every - 1, len(total), every)) | {len(total) - 1}):
                regret.append({"method": method, "seed": seed, "step": t + 1, "comparator": f"Fixed{arm_names[best_fixed]}",
                               "cum_regret": float(total[t]), "cum_regret_uniform": float(total_uniform[t])})
    return sharpness, curve, regret


def arm_table(data, arm_names):
    """분할별 전략의 기대 정답률, 부분 점수, 토큰 수와 Oracle."""
    rows = []
    for split in ("train", "val", "test"):
        part = data[split]
        for a, name in enumerate(arm_names):
            rows.append({"split": split, "arm": name, "n": len(part["id"]),
                         "expected_success": float(part["correct"][:, a].mean()),
                         "partial": float(part["partial"][:, a].mean()), "tokens": float(part["tokens"][:, a].mean())})
        best = oracle_arms(part)
        rows.append({"split": split, "arm": "Oracle", "n": len(part["id"]),
                     "expected_success": float(part["correct"].mean(2)[np.arange(len(best)), best].mean()),
                     "partial": float(part["partial"].mean(2)[np.arange(len(best)), best].mean()),
                     "tokens": float(part["tokens"].mean(2)[np.arange(len(best)), best].mean())})
    return rows


def run(cache, tasks_path, out, embeddings=None, light=False, grid=None):
    """light=True면 학습 과정 기록을 건너뛰고 summary, pairwise, policy_checks 표와 metrics.json만 쓴다 (resplit.py에서 사용).
    grid(feature_sets, dims)를 주면 본실험 탐색 범위 대신 그 범위로 고른다 (supplement.py의 critic 점검)."""
    data, arm_names, k = load(cache, tasks_path, embeddings)
    n_arms = len(arm_names)
    feature_sets, _ = build_features(data)
    grid = grids(feature_sets) if grid is None else grid(feature_sets, {f: data["train"]["x"][f].shape[1]
                                                                         for f in feature_sets})
    out.mkdir(parents=True, exist_ok=True)
    train_set, val, test = data["train"], data["val"], data["test"]
    fixed = [f"Fixed{a}" for a in range(n_arms)]
    label = lambda m: f"Fixed{arm_names[int(m[5:])]}"

    # --- 검증 세트로 하이퍼파라미터 탐색 (평가 분할은 쓰지 않음)
    sweeps, diagnostics, selected, val_best, trained = search(grid, train_set, val, n_arms)
    fi_cfg, fi_w = full_information(feature_sets, train_set, val, n_arms, sweeps)

    # --- 평가 분할을 읽기 전에 주 비교의 양쪽(대표 정책, 기준선)을 정해 둔다
    fixed_val = {m: score(val, choose(m, {}, val["x"]["F1"], 0, n_arms)) for m in fixed}
    rank = lambda m: (fixed_val[m]["success"].mean(), fixed_val[m]["partial"].mean())
    baseline, worst = max(fixed, key=rank), min(fixed, key=rank)
    representative = max(CONTEXTUAL, key=lambda m: val_best[m])
    base_name = label(baseline)
    locked = {"representative": representative, "representative_setting": selected[representative],
              "baseline": base_name, "validation": {m: list(v) for m, v in val_best.items()},
              "fixed_validation": {label(m): float(v["success"].mean()) for m, v in fixed_val.items()}}

    # --- 평가
    interval = bootstrap(test["group"])
    per_task, summaries, decisions, seed_scores, chosen = evaluate_test(
        test, arm_names, grid, selected, trained, fi_cfg, fi_w, interval)
    for row in summaries:
        diff = per_task[row["method"]] - per_task[base_name]
        row["diff_vs_baseline"] = float(diff.mean())
        row["diff_ci_low"], row["diff_ci_high"] = interval(diff)
    # 참고선과의 비교 (다중 비교 보정 없음). 무작위 선택은 표본 실행(Uniform)과 기댓값(네 전략의 평균) 두 가지.
    # 단순 규칙(결과를 본 뒤 추가): 검증에서 가장 낮은 고정 전략 하나만 빼고 나머지를 균등하게 고른다 (기댓값).
    per_task["UniformExpected"] = test["correct"].mean(2).mean(1)
    per_task["PrunedExpected"] = test["correct"].mean(2)[:, [a for a in range(n_arms) if fixed[a] != worst]].mean(1)
    pairwise = []
    for row in summaries:
        for ref in [label(m) for m in fixed] + ["Uniform", "UniformExpected", "PrunedExpected"]:
            if row["method"] != ref:
                diff = per_task[row["method"]] - per_task[ref]
                lo_, hi_ = interval(diff)
                pairwise.append({"method": row["method"], "reference": ref, "difference": float(diff.mean()),
                                 "ci_low": lo_, "ci_high": hi_})
    checks = policy_checks(chosen, per_task, base_name, test, n_arms, interval)

    effect = per_task[representative] - per_task[base_name]
    gap = per_task["Oracle"] - per_task[base_name]
    lo, hi = interval(effect)
    reference = {}
    for name in ("UniformExpected", "PrunedExpected"):
        values = per_task[name]
        ci, diff_ci = interval(values), interval(values - per_task[base_name])
        reference[name] = {"success_rate": float(values.mean()), "ci_low": ci[0], "ci_high": ci[1],
                           "diff_vs_baseline": float((values - per_task[base_name]).mean()),
                           "diff_ci_low": diff_ci[0], "diff_ci_high": diff_ci[1]}
    pruned_rep_ci = interval(per_task[representative] - per_task["PrunedExpected"])
    meta = {"arms": arm_names, "arm_labels": ARM_LABELS, "samples_per_arm": k, "seeds": list(SEEDS), "epochs": EPOCHS,
            "ppo_batch_size": PPO_BATCH, "ppo_updates_per_batch": PPO_UPDATES, "pca_dim": PCA_DIM,
            "feature_sets": {f: int(train_set["x"][f].shape[1]) for f in feature_sets},
            "split_counts": {s: len(v["id"]) for s, v in data.items()},
            "selected": selected, "full_information": fi_cfg, "locked_before_test": locked,
            "primary": {"method": representative, "baseline": base_name, "difference": float(effect.mean()),
                        "ci_low": lo, "ci_high": hi, "oracle_gap": float(gap.mean()),
                        "fraction_of_oracle_gap_recovered": float(effect.mean() / gap.mean()) if gap.mean() > 0 else None},
            "uniform_expected": reference["UniformExpected"],
            "pruned_expected": {"excluded": label(worst), **reference["PrunedExpected"],
                                "representative_minus_rule": float((per_task[representative] - per_task["PrunedExpected"]).mean()),
                                "representative_minus_rule_ci_low": pruned_rep_ci[0],
                                "representative_minus_rule_ci_high": pruned_rep_ci[1],
                                "rule": "exclude the validation-worst fixed strategy, pick uniformly among the rest "
                                        "(expected value); added after seeing the results"},
            "metric": "expected all-tests-pass rate of one submission (mean over cached samples of the chosen arm)",
            "bootstrap": {"unit": "problem group (deduplication cluster)", "draws": 2000, "seed": 602,
                          "adjusted_draws": ADJUSTED_DRAWS,
                          "conditional_on": "fixed cache and trained seeds"},
            "ucb1": "context-free; each arm once, then mean + sqrt(2 log t / N_a); greedy mean at evaluation"}
    tables = {"summary": summaries, "pairwise": pairwise, "policy_checks": checks}
    if not light:
        sharpness, curve, regret = training_process(grid, selected, trained, train_set, val, test, arm_names)
        tables.update(sweep=sweeps, decisions=decisions, seed_scores=seed_scores, ppo_diagnostics=diagnostics, arm_stats=arm_table(data, arm_names), learning_curve=curve,
                      policy_sharpness=sharpness, training_regret=regret)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.tasks, args.out, args.embeddings)["primary"], indent=2))
