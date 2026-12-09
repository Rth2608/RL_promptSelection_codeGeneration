"""실패 판정을 보고 코드를 고칠 수 있는 3단계 문제(수정 MDP)에서 정책을 학습한다 (config_repair.json의 mdp).

환경: 에피소드는 문제 하나이고 최대 3번 제출한다. 행동은 다섯 가지다.
  A, B, C, D : 그 전략으로 새로 생성한다 (본실험 캐시에서 이번 에피소드에 아직 쓰지 않은 응답 하나).
  R          : 직전 제출 코드를 판정을 보고 고친다 (그 코드의 수정본 3개 중 하나, src/repair.py로 생성·채점).
               첫 제출에서는 고칠 코드가 없으므로 고를 수 없다.
모든 테스트를 통과하면 보상 1을 받고 끝난다. 다음 코드가 직전 코드와 판정에 의존하므로 전이가 실제로 일어난다.

상태: 전략별 실패 수, 수정 횟수, 직전 제출의 통과 비율, 직전 제출이 수정본인지, 직전 실패의 판정 범주(4개).
문제 특징 F1을 더할지는 검증으로 고른다. 평가는 greedy 정책이 만날 수 있는 응답 조합을 모두 따진 기댓값이다.
하이퍼파라미터, 대표 정책, 규칙 기준선은 모두 검증 분할의 할인 반환으로 고른다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

from learn import SEEDS, bootstrap, build_features, load, read_jsonl, softmax, write_csv
from multistep import ERROR_KINDS, error_kind, gae, log_gradient, one_hot_error

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MDP = json.loads((ROOT / "config_repair.json").read_text(encoding="utf-8"))["mdp"]
HORIZON, GAMMA, EPOCHS = MDP["horizon"], MDP["gamma"], MDP["epochs"]
ARMS = ("A", "B", "C", "D")
REPAIR = len(ARMS)                       # 행동 번호 4 = R
N_ACTIONS = len(ARMS) + 1
PPO = MDP["algorithms"]["PPO"]
STATES = tuple(MDP["state_variants"])
GRID = {
    "QLearning": [{"epsilon": e, "lr": lr, "state": s} for s in STATES
                  for e in MDP["algorithms"]["QLearning"]["epsilon"] for lr in MDP["algorithms"]["QLearning"]["lr"]],
    "REINFORCE": [{"lr": lr, "state": s} for s in STATES for lr in MDP["algorithms"]["REINFORCE"]["lr"]],
    "ActorCritic": [{"lr": lr, "value_lr": v, "state": s} for s in STATES
                    for lr in MDP["algorithms"]["ActorCritic"]["lr"]
                    for v in MDP["algorithms"]["ActorCritic"]["value_lr"]],
    "PPO": [{"lr": lr, "clip": c, "value_lr": v, "state": s} for s in STATES for lr in PPO["lr"]
            for c in PPO["clip"] for v in PPO["value_lr"]],
}


def build_problems(split, repairs):
    """문제마다 응답 id → (정답 여부, 통과 비율, 판정 범주)."""
    problems = []
    for i, task_id in enumerate(split["id"]):
        nodes = {}
        for a, arm in enumerate(ARMS):
            for j in range(split["correct"].shape[2]):
                nodes[f"{arm}{j}"] = (bool(split["correct"][i, a, j]), float(split["partial"][i, a, j]),
                                      error_kind(split["errors"][i][a][j]))
        for node, r in repairs.get(task_id, {}).items():
            nodes[node] = (r["passed"] == r["total"], r["passed"] / r["total"], error_kind(r["error_type"]))
        for node, (ok, _, _) in nodes.items():         # 실패한 응답(수정본의 수정본 제외)은 수정본이 모두 있어야 한다
            if not ok and node.count(".") < HORIZON - 1 and f"{node}.0" not in nodes:
                raise ValueError(f"missing repairs of {task_id} {node}")
        problems.append(nodes)
    return problems


def children(nodes, node):
    out, c = [], 0
    while f"{node}.{c}" in nodes:
        out.append(f"{node}.{c}")
        c += 1
    return out


def state(x, fails, repairs, last, last_repair, err):
    return np.concatenate([x, fails, [repairs, last, last_repair], err])


def valid(t):
    mask = np.ones(N_ACTIONS, bool)
    mask[REPAIR] = t > 0
    return mask


def masked_softmax(logits, mask):
    z = np.where(mask, logits, -np.inf)
    return softmax(z)


class Episode:
    def __init__(self, x, nodes, k, rng):
        self.x, self.nodes, self.rng = x, nodes, rng
        self.unused = [list(range(k)) for _ in ARMS]
        self.fails, self.repairs, self.last, self.last_repair = np.zeros(len(ARMS)), 0.0, 0.0, 0.0
        self.err, self.node, self.t = np.zeros(len(ERROR_KINDS)), None, 0

    def state(self):
        return state(self.x, self.fails, self.repairs, self.last, self.last_repair, self.err)

    def step(self, action):
        if action == REPAIR:
            options = children(self.nodes, self.node)
            node = options[int(self.rng.integers(len(options)))]
            self.repairs += 1
        else:
            node = f"{ARMS[action]}{self.unused[action].pop(int(self.rng.integers(len(self.unused[action]))))}"
            self.fails[action] += 1
        self.t += 1
        ok, partial, kind = self.nodes[node]
        if ok:
            return 1.0, True
        self.node, self.last, self.last_repair, self.err = node, partial, float(action == REPAIR), one_hot_error(kind)
        return 0.0, self.t >= HORIZON


def ppo_update(w, cfg, episodes):
    """GAE(λ) advantage와 clipped surrogate. 행동 마스크를 저장해 두었다가 같은 마스크로 확률을 다시 계산한다."""
    states, masks, actions, old_prob, advantages, targets = [], [], [], [], [], []
    for steps in episodes:
        values = [float(s @ w["value"]) for s, _, _, _, _ in steps] + [0.0]
        for (s, m, a, _, pi), adv, v in zip(steps, gae([r for _, _, _, r, _ in steps], values, PPO["gae_lambda"]),
                                            values):
            states.append(s)
            masks.append(m)
            actions.append(a)
            old_prob.append(pi[a])
            advantages.append(adv)
            targets.append(adv + v)
    states, masks, actions = np.asarray(states), np.asarray(masks), np.asarray(actions)
    old_prob, advantages, targets = np.asarray(old_prob), np.asarray(advantages), np.asarray(targets)
    n, onehot = len(actions), np.eye(N_ACTIONS)[actions]
    for _ in range(PPO["updates"]):
        pi = np.array([masked_softmax(w["policy"] @ s, m) for s, m in zip(states, masks)])
        ratio = pi[np.arange(n), actions] / np.maximum(old_prob, 1e-12)
        active = np.where(advantages >= 0, ratio <= 1 + cfg["clip"], ratio >= 1 - cfg["clip"])
        coef = active * ratio * advantages
        w["policy"] += cfg["lr"] * ((coef[:, None] * (onehot - pi)).T @ states) / n
        w["value"] += cfg["value_lr"] * (states.T @ (targets - states @ w["value"])) / n


def train(method, cfg, x, problems, k, seed, epochs=EPOCHS):
    """학습 분할에서 정책을 학습한다. 돌려주는 값: 가중치, epoch별 평균 할인 반환, critic 점검 값."""
    n, d = len(problems), x.shape[1] + len(ARMS) + 3 + len(ERROR_KINDS)
    order_rng, act_rng, env_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    w = {"q": np.zeros((N_ACTIONS, d))} if method == "QLearning" else {"policy": np.zeros((N_ACTIONS, d))}
    if method in ("ActorCritic", "PPO"):
        w["value"] = np.zeros(d)
    history, max_norm = [], 0.0
    for _ in range(epochs):
        total, batch = 0.0, []
        for count, i in enumerate(order_rng.permutation(n), 1):
            episode = Episode(x[i], problems[i], k, env_rng)
            s, steps, done = episode.state(), [], False
            while not done:
                mask = valid(episode.t)
                max_norm = max(max_norm, float(s @ s))
                if method == "QLearning":
                    q = w["q"] @ s
                    if act_rng.random() < cfg["epsilon"]:
                        a = int(act_rng.choice(np.flatnonzero(mask)))
                    else:
                        best = np.where(mask, q, -np.inf)
                        a = int(act_rng.choice(np.flatnonzero(np.isclose(best, best.max()))))
                else:
                    pi = masked_softmax(w["policy"] @ s, mask)
                    a = int(act_rng.choice(N_ACTIONS, p=pi))
                r, done = episode.step(a)
                s_next = episode.state()
                if method == "QLearning":                              # TD 목표: r + γ max_a' Q(s', a')
                    target = r if done else r + GAMMA * float(np.max((w["q"] @ s_next)[valid(episode.t)]))
                    w["q"][a] += cfg["lr"] * (target - q[a]) * s
                elif method == "ActorCritic":                          # TD 오차: r + γ V(s') − V(s)
                    delta = r + (0.0 if done else GAMMA * (s_next @ w["value"])) - s @ w["value"]
                    w["value"] += cfg["value_lr"] * delta * s
                    w["policy"] += cfg["lr"] * delta * np.outer(log_gradient(pi, a), s)
                else:
                    steps.append((s, mask, a, r, pi))
                s = s_next
            total += GAMMA ** (episode.t - 1) * r
            if method == "REINFORCE":                                  # 반환 G_t = r_t + γ G_{t+1}
                g = 0.0
                for s_t, _, a_t, r_t, pi_t in reversed(steps):
                    g = r_t + GAMMA * g
                    w["policy"] += cfg["lr"] * g * np.outer(log_gradient(pi_t, a_t), s_t)
            elif method == "PPO":
                batch.append(steps)
                if len(batch) == PPO["batch"] or count == n:
                    ppo_update(w, cfg, batch)
                    batch = []
        history.append(total / n)
    check = {"max_state_norm2": max_norm}
    if "value" in w:
        check.update(critic_max_abs=float(np.abs(w["value"]).max()), step_times_norm2=cfg["value_lr"] * max_norm)
    return w, history, check


def greedy(w):
    table = w["q"] if "q" in w else w["policy"]
    return lambda i, t, s: int(np.argmax(np.where(valid(t), table @ s, -np.inf)))


def uniform(i, t, s):
    mask = valid(t)
    return mask / mask.sum()


def evaluate(act, x, problems, k):
    """정책 act(문제 번호, 제출 번호, 상태)의 문제별 기댓값. act는 행동 번호나 행동별 확률을 돌려준다.
    돌려주는 값: 문제별 지표와, 실패 뒤 [판정 범주, 행동]의 확률 질량."""
    n = len(problems)
    out = {key: np.zeros(n) for key in ("solved", "first", "attempts", "return")}
    after = np.zeros((len(ERROR_KINDS), N_ACTIONS))
    for i, nodes in enumerate(problems):

        def visit(t, fails, used, repairs, node, last, last_repair, kind, prob):
            err = one_hot_error(kind) if t else np.zeros(len(ERROR_KINDS))
            choice = act(i, t, state(x[i], fails, repairs, last, last_repair, err))
            options = [(choice, 1.0)] if np.isscalar(choice) else [(a, p) for a, p in enumerate(choice) if p > 0]
            for a, p_a in options:
                if t:
                    after[kind, a] += prob * p_a
                if a == REPAIR:
                    branches = children(nodes, node)
                else:
                    branches = [f"{ARMS[a]}{j}" for j in range(k) if (a, j) not in used]
                for b in branches:
                    p = prob * p_a / len(branches)
                    ok, partial, b_kind = nodes[b]
                    if ok:
                        out["solved"][i] += p
                        out["attempts"][i] += p * (t + 1)
                        out["return"][i] += p * GAMMA ** t
                        if t == 0:
                            out["first"][i] += p
                    elif t + 1 == HORIZON:
                        out["attempts"][i] += p * HORIZON
                    else:
                        f2, u2 = fails.copy(), used
                        if a != REPAIR:
                            f2[a] += 1
                            u2 = used | {(a, int(b[1:]))}
                        visit(t + 1, f2, u2, repairs + (a == REPAIR), b, partial, float(a == REPAIR), b_kind, p)

        visit(0, np.zeros(len(ARMS)), frozenset(), 0, None, 0.0, 0.0, -1, 1.0)
    return out, after


def plan(seq):
    return lambda i, t, s: seq[t]


def rule(first, kinds):
    """첫 제출은 first, 실패하면 판정 범주가 kinds에 들면 같은 전략으로 새로 생성하고 아니면 고친다."""
    def act(i, t, s):
        if t == 0:
            return first
        kind = int(np.argmax(s[-len(ERROR_KINDS):])) if s[-len(ERROR_KINDS):].any() else -1
        return first if kind in kinds else REPAIR
    return act


def fit(args):
    """설정 하나를 시드 5개로 학습하고 검증 분할에서 평가한다 (병렬 실행 단위)."""
    method, cfg, x_train, train_p, x_val, val_p, k = args
    weights, vals, curves, checks = {}, [], {}, []
    for seed in SEEDS:
        weights[seed], curves[seed], check = train(method, cfg, x_train, train_p, k, seed)
        checks.append(check)
        vals.append(evaluate(greedy(weights[seed]), x_val, val_p, k)[0])
    return {"method": method, "cfg": cfg, "weights": weights, "curves": curves,
            "val_return": float(np.mean([v["return"].mean() for v in vals])),
            "val_solved": float(np.mean([v["solved"].mean() for v in vals])),
            "critic_max_abs": max((c.get("critic_max_abs", 0.0) for c in checks), default=0.0),
            "step_times_norm2": max((c.get("step_times_norm2", 0.0) for c in checks), default=0.0)}


def repair_table(parts, k):
    """학습 없이 캐시에서 본 수정의 효과 (전체 문제). 실패한 응답마다 그 수정본이 통과할 확률과,
    (1단계만) 같은 전략으로 새로 냈을 때, 즉 같은 문제·같은 전략의 다른 응답이 통과할 확률."""
    rows = []
    for depth in (1, 2):
        for kind, name in [(None, "all")] + list(enumerate(ERROR_KINDS)):
            repaired, fresh = [], []
            for nodes in parts:
                for node, (ok, _, node_kind) in nodes.items():
                    if node.count(".") != depth - 1 or ok or (kind is not None and node_kind != kind):
                        continue
                    repaired.append(np.mean([nodes[c][0] for c in children(nodes, node)]))
                    if depth == 1:
                        fresh.append(np.mean([nodes[f"{node[0]}{j}"][0] for j in range(k) if f"{node[0]}{j}" != node]))
            if repaired:
                rows.append({"level": depth, "verdict": name, "parents": len(repaired),
                             "repair_pass_rate": float(np.mean(repaired)),
                             "fresh_pass_rate": float(np.mean(fresh)) if fresh else None})
    return rows


def run(cache, tasks_path, repair_rewards, out, workers=16):
    data, arm_names, k = load(cache, tasks_path)
    if tuple(arm_names) != ARMS:
        raise ValueError(f"expected arms {ARMS}, got {arm_names}")
    build_features(data)
    rows = read_jsonl(cache)
    errors = {(r["task_id"], r["arm"], r["sample"]): r["error_type"] for r in rows}
    repairs = {}
    for r in read_jsonl(repair_rewards):
        repairs.setdefault(r["task_id"], {})[r["node"]] = r
    problems, x = {}, {}
    for name in ("train", "val", "test"):
        part = data[name]
        part["errors"] = [[[errors[(t, a, j)] for j in range(k)] for a in ARMS] for t in part["id"]]
        problems[name] = build_problems(part, repairs)
        x[name] = {s: part["x"]["F1"][:, :None if s == "F1+history" else 1] for s in STATES}
    out.mkdir(parents=True, exist_ok=True)

    # --- 규칙 기준선: 모두 검증 분할의 할인 반환으로 고른다
    val_return = lambda act: float(evaluate(act, x["val"]["history"], problems["val"], k)[0]["return"].mean())
    sequences = [seq for seq in itertools.product(range(N_ACTIONS), repeat=HORIZON) if seq[0] != REPAIR]
    plan_val = {seq: val_return(plan(seq)) for seq in sequences}
    best_plan = max(sequences, key=plan_val.get)
    repeat = max([seq for seq in sequences if len(set(seq)) == 1], key=plan_val.get)
    always = max([seq for seq in sequences if seq[1:] == (REPAIR, REPAIR)], key=plan_val.get)
    timeout = (ERROR_KINDS.index("timeout_or_resource"),)
    hand_first = always[0]

    # --- 하이퍼파라미터 탐색 (학습 분할로 학습, 검증 분할로 선택)
    jobs = [(m, cfg, x["train"][cfg["state"]], problems["train"], x["val"][cfg["state"]], problems["val"], k)
            for m, configs in GRID.items() for cfg in configs]
    with ProcessPoolExecutor(workers) as pool:
        fits = list(pool.map(fit, jobs))
    sweep = [{"method": f["method"], "setting": json.dumps(f["cfg"], sort_keys=True), "val_return": f["val_return"],
              "val_solved_rate": f["val_solved"], "critic_max_abs": f["critic_max_abs"],
              "value_lr_times_max_norm2": f["step_times_norm2"]} for f in fits]
    selected = {m: max((f for f in fits if f["method"] == m), key=lambda f: f["val_return"]) for m in GRID}
    representative = max(GRID, key=lambda m: selected[m]["val_return"])

    # --- 평가 분할 (한 번만 읽는다)
    interval = bootstrap(np.asarray(data["test"]["group"]))
    per_task, table, behaviour = {}, [], {}
    names = lambda seq: "".join((ARMS + ("R",))[a] for a in seq)

    def record(method, kind, results, setting=""):
        values = {key: np.mean([r[0][key] for r in results], axis=0) for key in results[0][0]}
        moves = np.mean([r[1] for r in results], axis=0)
        per_task[method], behaviour[method] = values, moves
        lo, hi = interval(values["solved"])
        table.append({"method": method, "kind": kind, "setting": setting, "n": len(values["solved"]),
                      "solved_rate": float(values["solved"].mean()), "ci_low": lo, "ci_high": hi,
                      "first_attempt_rate": float(values["first"].mean()),
                      "avg_attempts": float(values["attempts"].mean()),
                      "discounted_return": float(values["return"].mean()),
                      "repair_share_after_failure": float(moves[:, REPAIR].sum() / moves.sum()) if moves.sum() else 0.0,
                      "seed_sd": float(np.std([r[0]["solved"].mean() for r in results], ddof=1)) if len(results) > 1 else 0.0})

    test_eval = lambda act, s="history": evaluate(act, x["test"][s], problems["test"], k)
    references = {"best_plan": "Plan" + names(best_plan), "repeat": "Repeat" + names(repeat),
                  "always_repair": "Plan" + names(always), "hand_rule": "HandRule" + ARMS[hand_first],
                  "uniform": "Uniform"}
    record(references["best_plan"], "fixed plan (validation best)", [test_eval(plan(best_plan))])
    if references["repeat"] != references["best_plan"]:
        record(references["repeat"], "same strategy repeated", [test_eval(plan(repeat))])
    if references["always_repair"] not in (references["best_plan"], references["repeat"]):
        record(references["always_repair"], "always repair", [test_eval(plan(always))])
    record(references["hand_rule"], "hand rule (regenerate after time/memory, repair otherwise)",
           [test_eval(rule(hand_first, timeout))])
    record("Uniform", "random valid action (expected)", [test_eval(uniform)])
    for method in GRID:
        f = selected[method]
        record(method, "learned policy",
               [test_eval(greedy(f["weights"][seed]), f["cfg"]["state"]) for seed in SEEDS],
               json.dumps(f["cfg"], sort_keys=True))
    plans = [test_eval(plan(seq))[0] for seq in sequences]
    pick = np.argmax([p["return"] for p in plans], axis=0)
    oracle = {key: np.array([plans[s][key][i] for i, s in enumerate(pick)]) for key in plans[0]}
    record("OraclePlan", "per-problem best fixed plan (upper bound)",
           [(oracle, np.zeros((len(ERROR_KINDS), N_ACTIONS)))])
    for row in table:
        for label, ref in references.items():
            diff = per_task[row["method"]]["solved"] - per_task[ref]["solved"]
            row[f"diff_vs_{label}"] = float(diff.mean())
            row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = interval(diff)
    rep = next(r for r in table if r["method"] == representative)
    result = {
        "note": "added after seeing the main results; design fixed in config_repair.json before any repair was generated",
        "horizon": HORIZON, "gamma": GAMMA, "epochs": EPOCHS, "seeds": list(SEEDS), "actions": list(ARMS) + ["R"],
        "references": references, "validation_return": {"best_plan": plan_val[best_plan], "repeat": plan_val[repeat],
                                                         "always_repair": plan_val[always]},
        "selected": {m: selected[m]["cfg"] for m in GRID},
        "validation": {m: selected[m]["val_return"] for m in GRID}, "representative": representative,
        "primary": {"method": representative, "reference": references["best_plan"],
                    "difference": rep["diff_vs_best_plan"], "ci_low": rep["diff_vs_best_plan_ci_low"],
                    "ci_high": rep["diff_vs_best_plan_ci_high"]},
        "action_after_failure": {m: {ERROR_KINDS[e]: (behaviour[m][e] / behaviour[m][e].sum()).tolist()
                                     for e in range(len(ERROR_KINDS)) if behaviour[m][e].sum() > 0}
                                 for m in list(GRID) + [references["best_plan"]]},
        "repair_pass_rates": repair_table(problems["train"] + problems["val"] + problems["test"], k),
    }
    curves = [{"method": m, "seed": seed, "epoch": e + 1, "mean_return": v}
              for m in GRID for seed, h in selected[m]["curves"].items() for e, v in enumerate(h)]
    write_csv(out / "repair_mdp.csv", table)
    write_csv(out / "repair_sweep.csv", sweep)
    write_csv(out / "repair_training.csv", curves)
    (out / "repair_mdp.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--repairs", type=Path, required=True, help="work_repair/rewards.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    summary = run(args.cache, args.tasks, args.repairs, args.out, args.workers)
    print(json.dumps({key: summary[key] for key in ("references", "representative", "primary")}, indent=2))
