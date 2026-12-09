"""제출을 여러 번 할 수 있는 다단계 문제(MDP)에서 프롬프트 전략을 고르는 정책을 학습한다.

환경: 에피소드는 문제 하나이고 최대 HORIZON번 제출한다. 제출마다 전략을 하나 고르면 그 전략의
캐시 응답 중 이번 에피소드에서 아직 쓰지 않은 것 하나가 채점된다. 모든 테스트를 통과하면 보상
1을 받고 끝난다. 실패하면 보상은 0이고, 통과한 테스트 비율만 보고 다음 제출로 넘어간다. 반환은
할인율 GAMMA로 계산하므로 일찍 풀수록 크다.

상태: 전략별로 지금까지 실패한 횟수와 직전 제출이 통과한 테스트 비율(제출 이력). 여기에 문제 특징
F1을 더할지는 하이퍼파라미터로 본다.
평가: 탐색 없는 greedy 정책이 만날 수 있는 응답 조합을 모두 따져 기댓값을 계산한다.
선택: 하이퍼파라미터, 대표 정책, 기준선(같은 전략 반복, 고정 순서)은 검증 분할의 반환으로 고른다.
점검: 선택된 설정을 CHECK_EPOCHS까지, 시드를 CHECK_SEEDS로 늘려 학습하면서 실패한 뒤 전략을 바꾸는지를
epoch마다 기록한다. PPO는 GAE의 λ만 바꾼 설정도 같이 돌려 TD 오차와 반환 전체의 차이를 본다.
"""

import argparse
import itertools
import json
from pathlib import Path

from learn import SEEDS, bootstrap, build_features, load, softmax, write_csv   # learn이 BLAS 스레드를 고정한다

import numpy as np


HORIZON = 3
GAMMA = 0.9
EPOCHS = 50
CHECK_EPOCHS = 200        # 점검에서 쓰는 epoch 수 (본 실험의 4배)
CHECK_SEEDS = SEEDS + tuple(range(66, 166, 11))     # 점검에서 쓰는 시드: 본 실험의 5개 + 10개
CHECK_LAMBDAS = (0.0, 1.0)                          # PPO 점검: λ = 0은 TD 오차, λ = 1은 반환 − V
BATCH = 8                 # PPO: 묶음 하나의 에피소드 수
UPDATES = 4               # PPO: 묶음당 갱신 횟수
GAE_LAMBDA = 0.95
STATES = ("history", "F1+history")          # 제출 이력만 / 문제 특징 F1 + 제출 이력
GRID = {
    "QLearning": [{"epsilon": 0.2, "lr": lr, "state": s} for s in STATES for lr in (0.01, 0.05)],
    "REINFORCE": [{"lr": lr, "state": s} for s in STATES for lr in (0.01, 0.05)],
    "ActorCritic": [{"lr": lr, "value_lr": 0.03, "state": s} for s in STATES for lr in (0.01, 0.05)],
    "PPO": [{"clip": clip, "lr": 0.04, "value_lr": 0.03, "state": s} for s in STATES for clip in (0.1, 0.2)],
}


# 실패 피드백 상태(결과를 본 뒤 추가, extra.py): 직전 실패의 오류 범주를 one-hot으로 상태에 붙인다.
ERROR_KINDS = ("wrong_output", "exception", "timeout_or_resource", "required_construct_missing")


def error_kind(error_type):
    """채점기의 error_type을 오류 범주 번호로 바꾼다. 통과면 -1."""
    if not error_type:
        return -1
    if error_type == "AssertionError":
        return 0
    if error_type in ("HardTimeout", "KilledByResourceLimit"):
        return 2
    if error_type == "InspectionFailure":
        return 3
    return 1


def one_hot_error(kind):
    v = np.zeros(len(ERROR_KINDS))
    if kind >= 0:
        v[kind] = 1.0
    return v


def state(x, fails, last, err=None):
    return np.concatenate([x, fails, [last]] + ([] if err is None else [err]))


class Episode:
    """문제 하나의 제출 과정. step(전략)은 (보상, 종료 여부)를 돌려준다."""

    def __init__(self, x, correct, partial, rng, errors=None):
        self.x, self.correct, self.partial, self.rng = x, correct, partial, rng
        self.unused = [list(range(correct.shape[1])) for _ in range(correct.shape[0])]
        self.fails, self.last, self.t = np.zeros(correct.shape[0]), 0.0, 0
        self.errors = errors                                  # [전략, 응답]별 오류 범주 (실패 피드백 상태에서만)
        self.err = None if errors is None else np.zeros(len(ERROR_KINDS))

    def state(self):
        return state(self.x, self.fails, self.last, self.err)

    def step(self, arm):
        sample = self.unused[arm].pop(int(self.rng.integers(len(self.unused[arm]))))
        self.t += 1
        if self.correct[arm, sample]:
            return 1.0, True
        self.fails[arm] += 1
        self.last = float(self.partial[arm, sample])
        if self.errors is not None:
            self.err = one_hot_error(int(self.errors[arm, sample]))
        return 0.0, self.t >= HORIZON


def log_gradient(pi, action):
    grad = -pi
    grad[action] += 1.0
    return grad


def gae(rewards, values, lam=GAE_LAMBDA):
    """GAE(λ): A_t = δ_t + γλ A_{t+1}, δ_t = r_t + γ V(s_{t+1}) − V(s_t). values 끝에는 종단 상태의 0이 붙는다."""
    advantages, running = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + GAMMA * values[t + 1] - values[t] + GAMMA * lam * running
        advantages[t] = running
    return advantages


def ppo_update(w, cfg, episodes):
    """에피소드 묶음 하나에서 GAE로 advantage를 구해 clipped surrogate 갱신을 하고, 묶음은 버린다."""
    policy, value = w["policy"], w["value"]
    states, actions, old_prob, advantages, targets = [], [], [], [], []
    for steps in episodes:
        values = [float(s @ value) for s, _, _, _ in steps] + [0.0]
        advantage_list = gae([r for _, _, r, _ in steps], values, cfg.get("gae_lambda", GAE_LAMBDA))
        for (s, a, _, pi), advantage, v in zip(steps, advantage_list, values):
            states.append(s)
            actions.append(a)
            old_prob.append(pi[a])
            advantages.append(advantage)
            targets.append(advantage + v)
    states, actions, old_prob = np.asarray(states), np.asarray(actions), np.asarray(old_prob)
    advantages, targets = np.asarray(advantages), np.asarray(targets)
    n, onehot = len(actions), np.eye(policy.shape[0])[actions]
    for _ in range(UPDATES):
        pi = softmax(states @ policy.T)
        ratio = pi[np.arange(n), actions] / np.maximum(old_prob, 1e-12)
        active = np.where(advantages >= 0, ratio <= 1 + cfg["clip"], ratio >= 1 - cfg["clip"])
        coef = active * ratio * advantages
        policy += cfg["lr"] * ((coef[:, None] * (onehot - pi)).T @ states) / n
        value += cfg["value_lr"] * (states.T @ (targets - states @ value)) / n


def train(method, cfg, x, correct, partial, seed, epochs=EPOCHS, probe=None, errors=None):
    """probe가 있으면 epoch가 끝날 때마다 그때의 가중치로 probe(w)를 부른다 (학습에는 영향 없음).
    errors([문제, 전략, 응답]의 오류 범주)를 주면 실패 피드백 상태를 쓴다 (extra.py에서만)."""
    n, n_arms = correct.shape[:2]
    d = x.shape[1] + n_arms + 1 + (0 if errors is None else len(ERROR_KINDS))
    order_rng, act_rng, env_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    w = {"q": np.zeros((n_arms, d))} if method == "QLearning" else {"policy": np.zeros((n_arms, d))}
    if method in ("ActorCritic", "PPO"):
        w["value"] = np.zeros(d)
    history = []
    for _ in range(epochs):
        total, batch = 0.0, []
        for count, i in enumerate(order_rng.permutation(n), 1):
            episode = Episode(x[i], correct[i], partial[i], env_rng, None if errors is None else errors[i])
            s, steps, done = episode.state(), [], False
            while not done:
                if method == "QLearning":
                    q = w["q"] @ s
                    if act_rng.random() < cfg["epsilon"]:
                        a = int(act_rng.integers(n_arms))
                    else:
                        a = int(act_rng.choice(np.flatnonzero(np.isclose(q, q.max()))))
                else:
                    pi = softmax(w["policy"] @ s)
                    a = int(act_rng.choice(n_arms, p=pi))
                r, done = episode.step(a)
                s_next = episode.state()
                if method == "QLearning":                              # TD 목표: r + γ max Q(s', ·)
                    target = r if done else r + GAMMA * float(np.max(w["q"] @ s_next))
                    w["q"][a] += cfg["lr"] * (target - q[a]) * s
                elif method == "ActorCritic":                          # TD 오차: r + γ V(s') − V(s)
                    delta = r + (0.0 if done else GAMMA * (s_next @ w["value"])) - s @ w["value"]
                    w["value"] += cfg["value_lr"] * delta * s
                    w["policy"] += cfg["lr"] * delta * np.outer(log_gradient(pi, a), s)
                else:
                    steps.append((s, a, r, pi))
                s = s_next
            total += GAMMA ** (episode.t - 1) * r
            if method == "REINFORCE":                                  # 반환 G_t = r_t + γ G_{t+1}
                g = 0.0
                for s_t, a_t, r_t, pi_t in reversed(steps):
                    g = r_t + GAMMA * g
                    w["policy"] += cfg["lr"] * g * np.outer(log_gradient(pi_t, a_t), s_t)
            elif method == "PPO":
                batch.append(steps)
                if len(batch) == BATCH or count == n:
                    ppo_update(w, cfg, batch)
                    batch = []
        history.append(total / n)
        if probe is not None:
            probe(w)
    return w, history


def greedy(w):
    table = w["q"] if "q" in w else w["policy"]
    return lambda i, t, s: int(np.argmax(table @ s))


def switch_rate(w, split, x):
    """탐색 없는 정책이 첫 제출에 실패한 뒤 다른 전략으로 바꾸는 비율. evaluate의 moves로 구한 값과 같다."""
    act, (n, n_arms, _) = greedy(w), split["correct"].shape
    failed = switched = 0
    for i in range(n):
        first = act(i, 0, state(x[i], np.zeros(n_arms), 0.0))
        fails = np.zeros(n_arms)
        fails[first] = 1
        for j in np.flatnonzero(split["correct"][i, first] == 0):
            failed += 1
            switched += act(i, 1, state(x[i], fails, float(split["partial"][i, first, j]))) != first
    return switched / failed if failed else 0.0


def evaluate(act, split, x, errors=None):
    """정책 act(문제 번호, 제출 번호, 상태)의 문제별 기댓값. act는 전략 번호나 전략별 확률을 돌려준다.
    errors를 주면 실패 피드백 상태(직전 실패의 오류 범주)를 쓴다.

    돌려주는 값: 문제별 지표(해결 확률, 첫 제출 정답 확률, 제출 횟수, 할인 반환)와
    첫 제출이 실패했을 때 [첫 전략, 다음 전략]으로 이어진 확률 질량.
    """
    n, n_arms, k = split["correct"].shape
    out = {key: np.zeros(n) for key in ("solved", "first", "attempts", "return")}
    moves = np.zeros((n_arms, n_arms))
    for i in range(n):
        correct, partial = split["correct"][i], split["partial"][i]

        def visit(t, fails, used, last, prob, previous, err):
            choice = act(i, t, state(x[i], fails, last, err))
            options = [(choice, 1.0)] if np.isscalar(choice) else [(a, p) for a, p in enumerate(choice) if p > 0]
            for a, p_arm in options:
                if t == 1:
                    moves[previous, a] += prob * p_arm
                free = [j for j in range(k) if (a, j) not in used]
                for j in free:
                    p = prob * p_arm / len(free)
                    if correct[a, j]:
                        out["solved"][i] += p
                        out["attempts"][i] += p * (t + 1)
                        out["return"][i] += p * GAMMA ** t
                        if t == 0:
                            out["first"][i] += p
                    elif t + 1 == HORIZON:
                        out["attempts"][i] += p * HORIZON
                    else:
                        after = fails.copy()
                        after[a] += 1
                        visit(t + 1, after, used | {(a, j)}, float(partial[a, j]), p, a,
                              None if errors is None else one_hot_error(int(errors[i][a, j])))
        visit(0, np.zeros(n_arms), frozenset(), 0.0, 1.0, None, None if errors is None else np.zeros(len(ERROR_KINDS)))
    return out, moves


def after_failure(parts):
    """첫 제출이 실패한 뒤 같은 전략의 다른 응답과 다른 전략의 응답이 통과할 확률 (학습 없이 캐시에서 계산)."""
    correct = np.concatenate([p["correct"] for p in parts])
    n_arms, k = correct.shape[1:]
    fails = k - correct.sum(axis=2)
    rate = correct.mean(axis=2)
    rows = []
    for a in range(n_arms):
        weight = fails[:, a] / k                                        # 첫 제출이 실패할 확률
        again = np.where(fails[:, a] > 0, 1 - (fails[:, a] - 1) / (k - 1), 0.0)
        rows.append({"first": a, "fail_rate": float(weight.mean()),
                     "repeat": float(np.sum(weight * again) / weight.sum()),
                     "switch": {b: float(np.sum(weight * rate[:, b]) / weight.sum())
                                for b in range(n_arms) if b != a}})
    return rows


def run(cache, tasks_path, out):
    data, arm_names, k = load(cache, tasks_path)
    if HORIZON > k:
        raise ValueError("HORIZON이 (문제, 전략)당 응답 수보다 큼")
    build_features(data)
    out.mkdir(parents=True, exist_ok=True)
    train_set, val, test = (data[s] for s in ("train", "val", "test"))
    # 0번 열은 절편이다. 'history'는 절편만 남겨 제출 이력으로만 고르게 한다.
    x = {name: {s: data[s]["x"]["F1"][:, :None if name == "F1+history" else 1] for s in ("train", "val", "test")}
         for name in STATES}
    plain = x["history"]
    n_arms = len(arm_names)
    name = lambda seq: "".join(arm_names[a] for a in seq)
    plan = lambda seq: (lambda i, t, s: seq[t])

    # --- 검증 분할로 기준선과 하이퍼파라미터를 고른다 (평가 분할은 읽지 않음)
    sequences = list(itertools.product(range(n_arms), repeat=HORIZON))
    val_plan = {seq: float(evaluate(plan(seq), val, plain["val"])[0]["return"].mean()) for seq in sequences}
    train_plan = {seq: evaluate(plan(seq), train_set, plain["train"])[0] for seq in sequences}
    repeats = [seq for seq in sequences if len(set(seq)) == 1]
    repeat, sequence = max(repeats, key=val_plan.get), max(sequences, key=val_plan.get)
    selected, trained, val_best, sweep, curves = {}, {}, {}, [], []
    for method, configs in GRID.items():
        best = None
        for cfg in configs:
            setting = json.dumps(cfg, sort_keys=True)
            weights, vals, histories, inputs = {}, [], {}, x[cfg["state"]]
            for seed in SEEDS:
                weights[seed], histories[seed] = train(method, cfg, inputs["train"], train_set["correct"],
                                                       train_set["partial"], seed)
                vals.append(evaluate(greedy(weights[seed]), val, inputs["val"])[0])
            score = float(np.mean([v["return"].mean() for v in vals]))
            sweep.append({"method": method, "setting": setting, "val_return": score,
                          "val_solved_rate": float(np.mean([v["solved"].mean() for v in vals]))})
            if best is None or score > best[0]:
                best = (score, cfg, weights, histories)
        val_best[method], selected[method], trained[method] = best[0], best[1], best[2]
        curves.extend({"method": method, "seed": seed, "epoch": e + 1, "mean_return": r}
                      for seed, history in best[3].items() for e, r in enumerate(history))
    representative = max(GRID, key=val_best.get)

    # --- 점검 (학습 분할만 사용): 전환으로 얻는 이득의 크기와, 더 오래 학습했을 때 실패 뒤 선택의 변화
    switch_gain = {}
    for a in range(n_arms):
        again = train_plan[(a,) * HORIZON]
        best = max((seq for seq in sequences if seq[0] == a), key=lambda seq: train_plan[seq]["return"].mean())
        switch_gain[arm_names[a]] = {"repeat_solved": float(again["solved"].mean()), "best_sequence": name(best),
                                     "best_solved": float(train_plan[best]["solved"].mean()),
                                     "gain_solved": float((train_plan[best]["solved"] - again["solved"]).mean()),
                                     "gain_return": float((train_plan[best]["return"] - again["return"]).mean())}
    variants = [(method, selected[method]) for method in GRID]
    variants += [(f"PPO lambda={lam:g}", {**selected["PPO"], "gae_lambda": lam}) for lam in CHECK_LAMBDAS]
    stability = []
    for label, cfg in variants:
        inputs = x[cfg["state"]]["train"]
        for seed in CHECK_SEEDS:
            trace = []
            train(label.split()[0], cfg, inputs, train_set["correct"], train_set["partial"], seed, CHECK_EPOCHS,
                  lambda w: trace.append(switch_rate(w, train_set, inputs) > 0.5))
            late = np.array(trace[EPOCHS - 1:])                       # 본 실험이 끝난 시점부터
            stability.append({"variant": label, "setting": json.dumps(cfg, sort_keys=True), "seed": seed,
                              "main_seed": int(seed in SEEDS), f"switch_at_{EPOCHS}": int(late[0]),
                              f"switch_at_{CHECK_EPOCHS}": int(late[-1]),
                              "share_of_epochs_switching": float(late.mean()),
                              f"share_in_last_{EPOCHS}": float(late[-EPOCHS:].mean()),
                              "changes": int(np.sum(late[1:] != late[:-1]))})
    length_check = {"epochs": CHECK_EPOCHS, "seeds": list(CHECK_SEEDS), "split": "train",
                    "window": [EPOCHS, CHECK_EPOCHS], "gae_lambda": GAE_LAMBDA, "variants": {}}
    for label, _ in variants:
        runs = [r for r in stability if r["variant"] == label]
        share = np.array([r["share_of_epochs_switching"] for r in runs])
        length_check["variants"][label] = {
            "share_of_epochs_switching": float(share.mean()), "min": float(share.min()), "max": float(share.max()),
            f"share_in_last_{EPOCHS}": float(np.mean([r[f"share_in_last_{EPOCHS}"] for r in runs])),
            f"seeds_switching_at_{EPOCHS}": sum(r[f"switch_at_{EPOCHS}"] for r in runs),
            f"seeds_switching_at_{CHECK_EPOCHS}": sum(r[f"switch_at_{CHECK_EPOCHS}"] for r in runs),
            "seeds_that_changed": sum(r["changes"] > 0 for r in runs)}
    td, mc = ({r["seed"]: r["share_of_epochs_switching"] for r in stability if r["variant"] == f"PPO lambda={lam:g}"}
              for lam in CHECK_LAMBDAS)
    length_check["seeds_where_td_switches_more"] = sum(td[seed] > mc[seed] for seed in CHECK_SEEDS)

    # --- 평가 분할
    interval = bootstrap(np.asarray(test["group"]))
    per_task, rows = {}, []

    def record(method, kind, results, setting=""):
        values = {key: np.mean([r[0][key] for r in results], axis=0) for key in results[0][0]}   # 시드 평균
        moves = np.mean([r[1] for r in results], axis=0)
        per_task[method] = values
        lo, hi = interval(values["solved"])
        solved = [r[0]["solved"].mean() for r in results]
        rows.append({"method": method, "kind": kind, "setting": setting, "n": len(test["id"]),
                     "solved_rate": float(values["solved"].mean()), "ci_low": lo, "ci_high": hi,
                     "first_attempt_rate": float(values["first"].mean()),
                     "avg_attempts": float(values["attempts"].mean()),
                     "discounted_return": float(values["return"].mean()),
                     "seed_sd": float(np.std(solved, ddof=1)) if len(results) > 1 else 0.0,
                     "switch_after_failure": float(1 - np.trace(moves) / moves.sum()) if moves.sum() else 0.0})
        return moves

    for seq in repeats:
        record("Repeat" + arm_names[seq[0]], "same strategy repeated", [evaluate(plan(seq), test, plain["test"])])
    record("Sequence" + name(sequence), "fixed sequence", [evaluate(plan(sequence), test, plain["test"])])
    record("Uniform", "random (expected)",
           [evaluate(lambda i, t, s: np.full(n_arms, 1.0 / n_arms), test, plain["test"])])
    moves = {}
    for method in GRID:
        inputs = x[selected[method]["state"]]["test"]
        runs = [evaluate(greedy(trained[method][seed]), test, inputs) for seed in SEEDS]
        moves[method] = record(method, "learned policy", runs, json.dumps(selected[method], sort_keys=True))
    plans = [evaluate(plan(seq), test, plain["test"])[0] for seq in sequences]         # 문제별 최선 순서 (상한)
    pick = np.argmax([p["return"] for p in plans], axis=0)
    best_plan = {key: np.array([plans[s][key][i] for i, s in enumerate(pick)]) for key in plans[0]}
    record("OraclePlan", "reference (upper bound)", [(best_plan, np.zeros((n_arms, n_arms)))])

    references = {"repeat": "Repeat" + arm_names[repeat[0]], "sequence": "Sequence" + name(sequence)}
    for row in rows:
        for label, ref in references.items():
            diff = per_task[row["method"]]["solved"] - per_task[ref]["solved"]
            row[f"diff_vs_{label}"] = float(diff.mean())
            row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = interval(diff)

    def compare(method, ref, key):
        diff = per_task[method][key] - per_task[ref][key]
        lo, hi = interval(diff)
        return {"difference": float(diff.mean()), "ci_low": lo, "ci_high": hi}

    by_method = {row["method"]: row for row in rows}
    result = {
        "horizon": HORIZON, "gamma": GAMMA, "epochs": EPOCHS, "seeds": list(SEEDS), "arms": arm_names,
        "state": {"history": "전략별 실패 횟수 + 직전 제출이 통과한 테스트 비율", "F1+history": "문제 특징 F1 + 제출 이력"},
        "selection": "검증 분할의 할인 반환", "selected": selected, "val_return": val_best,
        "baseline_repeat": references["repeat"], "baseline_sequence": references["sequence"],
        "val_return_repeat": val_plan[repeat], "val_return_sequence": val_plan[sequence],
        "representative": representative,
        "test": {m: {key: by_method[m][key] for key in ("solved_rate", "ci_low", "ci_high", "first_attempt_rate",
                                                         "avg_attempts", "discounted_return",
                                                         "switch_after_failure")}
                 for m in by_method},
        "primary": {"method": representative, **{f"vs_{label}": {key: compare(representative, ref, key)
                                                               for key in ("solved", "return", "attempts")}
                                                 for label, ref in references.items()}},
        "moves_after_failure": {m: moves[m].tolist() for m in moves},
        "after_failure_all_problems": after_failure([train_set, val, test]),
        "switch_gain_train": switch_gain, "training_length_check": length_check,
    }
    write_csv(out / "multistep.csv", rows)
    write_csv(out / "multistep_sweep.csv", sweep)
    write_csv(out / "multistep_training.csv", curves)
    write_csv(out / "multistep_stability.csv", stability)
    (out / "multistep.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.cache, args.tasks, args.out)
    print(json.dumps({key: summary[key] for key in ("baseline_repeat", "baseline_sequence", "representative",
                                                    "primary")}, indent=2))
