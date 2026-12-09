"""결과를 본 뒤 추가한 실험: 맞춤 선택이 어려운 이유가 상태 정보인지 학습 문제 수인지 가른다.

1) 학습 문제 수 곡선: 학습 문제를 묶음 단위로 25/50/75/100%만 남기고, 본실험에서 고른 설정 그대로 6종을 다시
   학습한다 (비율마다 부분집합 20개 × 시드 5개, 에포크 수는 본실험과 같음). 기준선과 단순 규칙은 검증 분할로 정하므로
   학습 문제 수와 무관하다.
2) 정보가 있는 상태(양성 대조): 전략마다 응답 0번의 부분 점수 4개(P)를 상태로 준다. 채점 결과를 쓰므로 실제로는
   쓸 수 없는 상태지만, 상태에 정보가 있으면 같은 알고리즘이 같은 문제 수로 배울 수 있는지 확인하는 대조다.
   응답 0번을 상태로 쓰므로 이 실험에서는 모든 전략의 응답 1~4번만 보상과 평가에 쓴다. 특징 세트(F1, P, F1+P)와
   설정은 본실험과 같은 탐색 범위에서 검증 분할로 고르고, 같은 환경의 F1 정책, 기준선, 단순 규칙과 비교한다.
   학습 문제 수 곡선도 같은 방식으로 그린다.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra  # noqa: E402
import learn  # noqa: E402

FRACTIONS = (0.25, 0.5, 0.75)
SUBSETS = 20
PROBE_SAMPLE = 0
SPLITS = ("train", "val", "test")


def probe_env(data):
    """응답 0번을 뺀 보상 텐서와 상태 F1, P, F1+P (학습 분할로 표준화)."""
    env = {}
    for split in SPLITS:
        part = data[split]
        probe = part["partial"][:, :, PROBE_SAMPLE]
        keep = np.arange(part["partial"].shape[2]) != PROBE_SAMPLE
        env[split] = {**{k: part[k] for k in ("id", "group")},
                      **{k: part[k][:, :, keep] for k in ("partial", "correct", "tokens")},
                      "raw": {"F1": part["raw"]["F1"], "P": np.hstack([np.ones((len(probe), 1)), probe]),
                              "F1+P": np.hstack([part["raw"]["F1"], probe])}, "probe": probe}
    for name in ("F1", "P", "F1+P"):
        scaled, _ = learn.standardize(env["train"]["raw"][name], [env[s]["raw"][name] for s in ("val", "test")])
        for split, x in zip(SPLITS, scaled):
            env[split].setdefault("x", {})[name] = x
    return env


def main_env(data):
    return {s: {k: data[s][k] for k in ("id", "group", "partial", "correct", "tokens", "x")} for s in SPLITS}


def references(env, n_arms):
    """검증 분할로 정한 기준선(최고 고정 전략)과 단순 규칙(최하위 전략 제외 무작위, 기댓값)의 문제별 정답률."""
    val = env["val"]
    key = [(val["correct"][:, a].mean(), val["partial"][:, a].mean()) for a in range(n_arms)]
    best, worst = max(range(n_arms), key=lambda a: key[a]), min(range(n_arms), key=lambda a: key[a])
    out = {}
    for split in ("val", "test"):
        s = env[split]["correct"].mean(axis=2)
        out[split] = {"baseline": s[:, best], "rule": s[:, [a for a in range(n_arms) if a != worst]].mean(axis=1),
                      "uniform": s.mean(axis=1)}
    return out, best, worst


def select(env, feature_sets, n_arms):
    """본실험과 같은 탐색 범위에서 방법마다 검증 기대 정답률(동률이면 부분 점수)이 가장 높은 설정."""
    selected, val_best = {}, {}
    for method, configs in learn.grids(feature_sets).items():
        for cfg in configs:
            feats = cfg.get("features", "F1")
            vals = []
            for seed in learn.SEEDS:
                w, _ = learn.train(method, cfg, env["train"]["x"][feats], env["train"]["partial"], seed)
                res = learn.score(env["val"], learn.choose(method, w, env["val"]["x"][feats], seed, n_arms))
                vals.append((res["success"].mean(), res["partial"].mean()))
            key = tuple(float(v) for v in np.mean(vals, axis=0))
            if method not in val_best or key > val_best[method]:
                val_best[method], selected[method] = key, cfg
    return selected, val_best


_SHARED = {}


def _init(shared):
    _SHARED.update(shared)


def _job(job):
    """부분집합 하나에서 방법 하나를 시드 5개로 학습하고, 검증·평가 분할의 문제별 정답률(시드 평균)을 돌려준다."""
    env_name, method, cfg, rows = job
    env, n_arms = _SHARED[env_name], _SHARED["n_arms"]
    feats = cfg.get("features", "F1")
    x, partial = env["train"]["x"][feats][rows], env["train"]["partial"][rows]
    out = {"val": [], "test": []}
    for seed in learn.SEEDS:
        w, _ = learn.train(method, cfg, x, partial, seed)
        for split in out:
            out[split].append(learn.score(env[split], learn.choose(method, w, env[split]["x"][feats], seed, n_arms))["success"])
    return {split: np.mean(v, axis=0) for split, v in out.items()}


def subsets(groups, seed):
    """비율마다 학습 문제 묶음을 비복원으로 SUBSETS번 뽑은 문제 번호 목록 (+ 전체 1개)."""
    groups = np.asarray(groups)
    labels = sorted(set(groups.tolist()))
    rng = np.random.default_rng(seed)
    out = [(1.0, 0, np.arange(len(groups)))]
    for f in FRACTIONS:
        for d in range(SUBSETS):
            keep = rng.choice(len(labels), size=round(f * len(labels)), replace=False)
            out.append((f, d, np.flatnonzero(np.isin(groups, [labels[j] for j in keep]))))
    return out


def size_curve(envs, selections, refs, n_arms, workers):
    jobs, keys = [], []
    for env_name, env in envs.items():
        for f, d, rows in subsets(env["train"]["group"], seed=901):
            for method, cfg in selections[env_name].items():
                jobs.append((env_name, method, cfg, rows))
                keys.append((env_name, f, d, len(rows), method))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({**envs, "n_arms": n_arms},)) as pool:
        results = list(pool.map(_job, jobs, chunksize=4))
    rows = []
    for (env_name, f, d, n, method), res in zip(keys, results):
        row = {"state": env_name, "fraction": f, "subset": d, "n_problems": n, "method": method}
        for split in ("val", "test"):
            row[f"{split}_success_rate"] = float(res[split].mean())
            for ref in ("rule", "baseline"):
                row[f"{split}_diff_vs_{ref}"] = float((res[split] - refs[env_name][split][ref]).mean())
        rows.append(row)
    summary = []
    for env_name in envs:
        for method in selections[env_name]:
            for f in (*FRACTIONS, 1.0):
                sub = [r for r in rows if r["state"] == env_name and r["method"] == method and r["fraction"] == f]
                entry = {"state": env_name, "method": method, "fraction": f, "n_problems": int(np.mean([r["n_problems"] for r in sub]))}
                for col in ("val_diff_vs_rule", "test_diff_vs_rule", "test_diff_vs_baseline"):
                    d = extra.describe([r[col] for r in sub]) if len(sub) > 1 else {"mean": sub[0][col], "p2.5": sub[0][col], "p97.5": sub[0][col]}
                    entry.update({f"{col}": d["mean"], f"{col}_p2.5": d["p2.5"], f"{col}_p97.5": d["p97.5"]})
                summary.append(entry)
    return rows, summary


def run(cache, tasks_path, out, embeddings=None, workers=1):
    data, arm_names, _ = learn.load(cache, tasks_path, embeddings)
    n_arms = len(arm_names)
    learn.build_features(data)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    envs = {"F": main_env(data), "probe": probe_env(data)}
    refs, picks = {}, {}
    for name, env in envs.items():
        refs[name], best, worst = references(env, n_arms)
        picks[name] = {"baseline": arm_names[best], "rule_excludes": arm_names[worst]}

    # 2) 정보가 있는 상태: 검증으로 설정을 고르고 평가 분할에서 비교한다.
    probe = envs["probe"]
    selected, val_best = select(probe, ["F1", "P", "F1+P"], n_arms)
    f1_only, _ = select(probe, ["F1"], n_arms)
    representative = max(learn.CONTEXTUAL, key=lambda m: val_best[m])
    test = probe["test"]
    interval = learn.bootstrap(test["group"])
    arm_success = test["correct"].mean(axis=2)
    # 학습 없이 응답 0번 점수가 가장 높은 전략을 고르는 규칙 (동률이면 동률 전략 중 무작위, 기댓값)
    top = test["probe"] == test["probe"].max(axis=1, keepdims=True)
    probe_rule = (arm_success * top).sum(axis=1) / top.sum(axis=1)
    _init({"probe": probe, "n_arms": n_arms})
    probe_rows = []
    for method, cfg in selected.items():
        value = _job(("probe", method, cfg, np.arange(len(probe["train"]["id"]))))["test"]
        f1_value = _job(("probe", method, f1_only[method], np.arange(len(probe["train"]["id"]))))["test"]
        row = {"method": method, "setting": json.dumps(cfg, sort_keys=True), "features": cfg.get("features", "none"),
               "representative": method == representative, "val_success_rate": val_best[method][0],
               "test_success_rate": float(value.mean())}
        for label, ref in (("F1_only", f1_value), ("rule", refs["probe"]["test"]["rule"]),
                           ("baseline", refs["probe"]["test"]["baseline"]), ("probe_rule", probe_rule)):
            c = extra.compare(interval, value, ref)
            row[f"diff_vs_{label}"], row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = \
                c["difference"], c["ci_low"], c["ci_high"]
        probe_rows.append(row)
    probe_rule_vs = {ref: extra.compare(interval, probe_rule, refs["probe"]["test"][ref]) for ref in ("rule", "baseline")}

    # 1) 학습 문제 수 곡선 (본실험 상태 F, 정보가 있는 상태 probe)
    selections = {"F": metrics["selected"], "probe": selected}
    curve, curve_summary = size_curve(envs, selections, refs, n_arms, workers)

    learn.write_csv(out / "probe_state.csv", probe_rows)
    learn.write_csv(out / "training_size.csv", curve)
    learn.write_csv(out / "training_size_summary.csv", curve_summary)
    meta = {"note": "added after seeing the main results; nothing here changes the main selection or results",
            "fractions": [*FRACTIONS, 1.0], "subsets_per_fraction": SUBSETS, "subset_unit": "problem group, without replacement",
            "configs": "F: the main experiment's selected settings; probe: selected on validation in the probe environment",
            "probe": {"state": f"partial score of sample {PROBE_SAMPLE} for every strategy (not available in practice)",
                      "reward_samples": "samples 1-4 of every strategy", "representative": representative,
                      "probe_rule_success": float(probe_rule.mean()), "probe_rule_vs": probe_rule_vs,
                      **{f"{k}_success": float(v.mean()) for k, v in refs["probe"]["test"].items()}, **picks["probe"]},
            "main_state": {f"{k}_success": float(v.mean()) for k, v in refs["F"]["test"].items()} | picks["F"]}
    (out / "bottleneck.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.tasks, args.out, args.embeddings, args.workers), indent=2, ensure_ascii=False))
