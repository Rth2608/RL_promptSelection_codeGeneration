"""결과를 본 뒤 추가한 분석. 본실험의 선택과 결과는 바꾸지 않는다.

1) 이진 보상: 학습 보상을 부분 점수(통과한 테스트 비율) 대신 평가 지표와 같은 '모든 테스트 통과(1/0)'로
   바꿔 같은 절차(검증으로 선택 → 평가)를 반복한다.
2) 넓힌 탐색: 6종 모두 본실험에서 고정했던 값까지 범위를 넓힌다 (UCB1 탐색 상수, ε-greedy·LinUCB의 ε·α와
   ridge λ, 정책 기울기 계열의 학습률, PPO 배치 크기, 에포크 수). 보상의 이동 평균을 baseline으로 쓰는
   REINFORCE를 더해 같은 절차를 반복한다. greedy 평가와 함께 정책 그대로 뽑을 때의 기대 정답률도 남긴다.

3) critic 안정화: Actor-Critic의 critic 학습률 0.03은 특징이 많은 F2(44개)·F3(60개)에서 η‖s‖²가 2를 넘어
   critic이 발산한다 (F1은 7개라 안정). critic 학습률을 특징 수에 반비례하게(F1에서 0.03) 줄여 본실험과 같은 탐색
   범위(학습률 2개 × 특징 세트 3개)를 부분 점수 보상과 0/1 보상으로 다시 고른다. 설정마다 critic 가중치의 최대
   절댓값도 남긴다.

4) critic을 고친 범위로 본실험 선택 다시 하기: Actor-Critic과 PPO의 critic 학습률만 3)과 같이 줄이고 나머지는
   본실험 탐색 범위 그대로 두어, 본실험 절차 전체(6종 선택, 대표 정책, 기준선, 평가)를 다시 한다(critic_fixed/).
   두 방법의 critic 가중치 최대 절댓값을 원래 범위와 고친 범위에서 모두 남긴다.

네 분석 모두 기준선(검증 최고 고정 전략)과 단순 규칙(검증 최하위 전략을 뺀 무작위 선택, 기댓값)을 본실험과
같은 방식으로 정해 비교한다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn  # noqa: E402

WIDE_LR = (0.003, 0.01, 0.03, 0.05, 0.1, 0.3)
WIDE_EPOCHS = (6, 20)
WIDE_RIDGE = (0.1, 1.0, 10.0)


def wide_grids(feature_sets):
    return {
        "UCB1": [{"c": c, "epochs": e} for e in WIDE_EPOCHS for c in (0.25, 0.5, 1.0, 2.0, 4.0)],
        "EpsilonGreedy": [{"epsilon": eps, "ridge": lam, "epochs": e, "features": f}
                          for f in feature_sets for e in WIDE_EPOCHS for eps in (0.01, 0.05, 0.1, 0.2, 0.3)
                          for lam in WIDE_RIDGE],
        "LinUCB": [{"alpha": a, "ridge": lam, "epochs": e, "features": f}
                   for f in feature_sets for e in WIDE_EPOCHS for a in (0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0)
                   for lam in WIDE_RIDGE],
        "REINFORCE": [{"lr": lr, "epochs": e, "features": f}
                      for f in feature_sets for e in WIDE_EPOCHS for lr in WIDE_LR],
        "REINFORCEBaseline": [{"lr": lr, "baseline_lr": 0.05, "epochs": e, "features": f}
                              for f in feature_sets for e in WIDE_EPOCHS for lr in WIDE_LR],
        "ActorCritic": [{"lr": lr, "value_lr": v, "epochs": e, "features": f}
                        for f in feature_sets for e in WIDE_EPOCHS for lr in WIDE_LR for v in (0.03, 0.1)],
        "PPO": [{"lr": lr, "value_lr": 0.03, "clip": c, "batch": b, "epochs": e, "features": f}
                for f in feature_sets for e in WIDE_EPOCHS for lr in (0.01, 0.04, 0.1, 0.3) for c in (0.1, 0.2)
                for b in (8, 32)],
    }


def critic_grids(feature_sets, dims):
    """본실험 Actor-Critic 탐색 범위와, critic 학습률만 특징 수에 반비례하게 줄인 범위."""
    return {"original": learn.grids(feature_sets)["ActorCritic"],
            "scaled": [{"lr": lr, "value_lr": 0.03 * dims["F1"] / dims[f], "features": f}
                       for f in feature_sets for lr in (0.01, 0.05)]}


def fixed_critic_grid(feature_sets, dims):
    """본실험 탐색 범위에서 Actor-Critic과 PPO의 critic 학습률만 특징 수에 반비례하게(F1에서 0.03) 줄인다."""
    grid = learn.grids(feature_sets)
    for method in ("ActorCritic", "PPO"):
        grid[method] = [{**cfg, "value_lr": 0.03 * dims["F1"] / dims[cfg["features"]]} for cfg in grid[method]]
    return grid


def select(method, configs, train_set, val, reward_key, n_arms):
    """검증 기대 정답률(동률이면 부분 점수)이 가장 높은 설정과 시드별 가중치를 돌려준다."""
    best = None
    for cfg in configs:
        feats = cfg.get("features", "F1")
        weights, vals = {}, []
        for seed in learn.SEEDS:
            w, _ = learn.train(method, cfg, train_set["x"][feats], train_set[reward_key], seed, epochs=cfg.get("epochs"))
            weights[seed] = w
            res = learn.score(val, learn.choose(method, w, val["x"][feats], seed, n_arms))
            vals.append((res["success"].mean(), res["partial"].mean()))
        key = tuple(float(v) for v in np.mean(vals, axis=0))
        if best is None or key > best[0]:
            best = (key, cfg, weights)
    return best


def evaluate(method, cfg, weights, test, n_arms):
    """시드별 greedy 정답률(문제별), 정책 그대로 뽑을 때의 정답률(문제별), 최대 선택 확률, 전략 비율."""
    feats = cfg.get("features", "F1")
    arm_success = test["correct"].mean(axis=2)
    greedy, stochastic, top, picks = [], [], [], []
    for seed in learn.SEEDS:
        w = weights[seed]
        arms = learn.choose(method, w, test["x"][feats], seed, n_arms)
        greedy.append(arm_success[np.arange(len(arms)), arms])
        picks.append(arms)
        if "policy" in w:
            pi = learn.softmax(test["x"][feats] @ w["policy"].T)
            stochastic.append((pi * arm_success).sum(axis=1))
            top.append(pi.max(axis=1))
    return (np.mean(greedy, axis=0), np.mean(stochastic, axis=0) if stochastic else None,
            float(np.mean(top)) if top else None, np.concatenate(picks))


def run(cache, tasks_path, out, embeddings=None):
    data, arm_names, _ = learn.load(cache, tasks_path, embeddings)
    n_arms = len(arm_names)
    feature_sets, _ = learn.build_features(data)
    train_set, val, test = data["train"], data["val"], data["test"]
    interval = learn.bootstrap(test["group"])
    arm_success = test["correct"].mean(axis=2)

    # 기준선과 단순 규칙은 본실험과 같은 규칙으로 검증 분할에서 정한다.
    val_key = [(val["correct"][:, a].mean(), val["partial"][:, a].mean()) for a in range(n_arms)]
    baseline = max(range(n_arms), key=lambda a: val_key[a])
    worst = min(range(n_arms), key=lambda a: val_key[a])
    base = arm_success[:, baseline]
    rule = arm_success[:, [a for a in range(n_arms) if a != worst]].mean(axis=1)

    def row(method, cfg, val_key_, greedy, stochastic, top, picks, **extra):
        r = {"method": method, "setting": json.dumps(cfg, sort_keys=True), **extra,
             "val_success_rate": val_key_[0], "test_success_rate": float(greedy.mean())}
        r["ci_low"], r["ci_high"] = interval(greedy)
        r["diff_vs_baseline"] = float((greedy - base).mean())
        r["diff_ci_low"], r["diff_ci_high"] = interval(greedy - base)
        r["diff_vs_rule"] = float((greedy - rule).mean())
        r["rule_ci_low"], r["rule_ci_high"] = interval(greedy - rule)
        r["stochastic_success_rate"] = float(stochastic.mean()) if stochastic is not None else ""
        r["mean_max_prob"] = top if top is not None else ""
        for a, name in enumerate(arm_names):
            r[f"rate_{name}"] = float(np.mean(picks == a))
        return r

    # 1) 이진 보상, 본실험과 같은 탐색 범위
    binary, val_best = [], {}
    for method, configs in learn.grids(feature_sets).items():
        key, cfg, weights = select(method, configs, train_set, val, "correct", n_arms)
        val_best[method] = key
        binary.append(row(method, cfg, key, *evaluate(method, cfg, weights, test, n_arms), reward="all tests pass (0/1)"))
    representative = max(learn.CONTEXTUAL, key=lambda m: val_best[m])
    for r in binary:
        r["representative"] = r["method"] == representative

    # 2) 넓힌 탐색 (부분 점수 보상)
    wide = []
    for method, configs in wide_grids(feature_sets).items():
        key, cfg, weights = select(method, configs, train_set, val, "partial", n_arms)
        wide.append(row(method, cfg, key, *evaluate(method, cfg, weights, test, n_arms), n_configs=len(configs)))

    # 3) critic 안정화 (Actor-Critic)
    dims = {f: train_set["x"][f].shape[1] for f in feature_sets}
    critic = []
    for reward_key, reward in (("partial", "partial score"), ("correct", "all tests pass (0/1)")):
        for grid, configs in critic_grids(feature_sets, dims).items():
            best = None
            for cfg in configs:
                key, _, weights = select("ActorCritic", [cfg], train_set, val, reward_key, n_arms)
                size = max(float(np.abs(w["value"]).max()) for w in weights.values())
                critic.append({"reward": reward, "grid": grid, "setting": json.dumps(cfg, sort_keys=True),
                               "val_success_rate": key[0], "critic_max_abs": size, "selected": False})
                if best is None or key > best[0]:
                    best = (key, cfg, weights, len(critic) - 1)
            key, cfg, weights, at = best
            critic[at]["selected"] = True
            critic[at].update({k: v for k, v in row("ActorCritic", cfg, key, *evaluate("ActorCritic", cfg, weights, test, n_arms)).items()
                               if k not in critic[at]})

    columns = list(dict.fromkeys(k for r in critic for k in r))
    critic = [{k: r.get(k, "") for k in columns} for r in critic]

    # 4) critic을 고친 범위로 본실험 선택 전체를 다시 한다
    sizes = []
    for grid_name, grid in (("original", learn.grids(feature_sets)), ("fixed", fixed_critic_grid(feature_sets, dims))):
        for method in ("ActorCritic", "PPO"):
            for cfg in grid[method]:
                weights = [learn.train(method, cfg, train_set["x"][cfg["features"]], train_set["partial"], seed)[0]
                           for seed in learn.SEEDS]
                sizes.append({"grid": grid_name, "method": method, "setting": json.dumps(cfg, sort_keys=True),
                              "critic_max_abs": max(float(np.abs(w["value"]).max()) for w in weights)})
    refit = learn.run(cache, tasks_path, out / "critic_fixed", embeddings, light=True, grid=fixed_critic_grid)

    out.mkdir(parents=True, exist_ok=True)
    learn.write_csv(out / "supplement_critic.csv", critic)
    learn.write_csv(out / "supplement_critic_sizes.csv", sizes)
    learn.write_csv(out / "supplement_binary_reward.csv", binary)
    learn.write_csv(out / "supplement_wide_grid.csv", wide)
    meta = {"note": "added after seeing the main results; nothing here changes the main selection or results",
            "baseline": f"Fixed{arm_names[baseline]}", "rule_excludes": f"Fixed{arm_names[worst]}",
            "rule_success_rate": float(rule.mean()), "binary_representative": representative,
            "wide_learning_rates": list(WIDE_LR), "wide_epochs": list(WIDE_EPOCHS), "wide_ridge": list(WIDE_RIDGE),
            "reinforce_baseline": "running mean of rewards, b += 0.05 (r - b); state-independent",
            "critic_scaled": "Actor-Critic critic step 0.03 * 7 / (number of features); 0.03 for F1",
            "critic_fixed_selection": {"grid": "main grid with the Actor-Critic and PPO critic step scaled as above",
                                       "selected": refit["selected"], "primary": refit["primary"],
                                       "pruned_expected": refit["pruned_expected"],
                                       "uniform_expected": refit["uniform_expected"]}}
    (out / "supplement.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.tasks, args.out, args.embeddings), indent=2, ensure_ascii=False))
