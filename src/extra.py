"""결과를 본 뒤 추가한 분석과 실험. 본실험의 선택과 결과는 바꾸지 않는다.

1) avoidance: 손해가 큰 전략을 피한 것이 운인지 본다. 본실험에서 고른 설정을
   (a) 학습 문제마다 전략 라벨을 무작위로 섞은 데이터(귀무 대조)와 (b) 학습 문제를 복원추출한 데이터로
   다시 학습해, 검증 분할에서 '검증 최하위 전략'을 고르는 비율의 분포를 실제 값과 비교한다. 평가 분할은 쓰지 않는다.
2) selection: 검증 문제를 bootstrap해 각 방법과 설정이 검증 1위로 뽑히는 빈도를 센다.
3) draft: '바로 구현' 응답 0번(초안)의 정적 코드 특징을 상태로 쓰는 1-step 실험. 초안을 상태로 쓰므로 이
   실험에서는 모든 전략의 응답 1~4번만 보상과 평가에 쓴다. 특징 세트, 설정, 대표 정책, 기준선, 단순 규칙은
   검증 분할로 정한다.
4) feedback: 제출을 3번까지 허용하는 실험(multistep.py)에서 직전 실패의 오류 범주(오답, 예외, 시간·자원 초과,
   필수 구문 누락)를 상태에 더한다. 같은 탐색 범위를 검증 분할로 고르고, 본 다단계 실험의 정책과 비교한다.
"""
import argparse
import ast
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose  # noqa: E402
import learn  # noqa: E402
import multistep  # noqa: E402

REPLICATES = 200
SELECTION_DRAWS = 2000
DRAFT_ARM, DRAFT_SAMPLE = "A", 0
MODULES = ("datetime", "re", "collections", "itertools", "math", "json", "os", "typing", "random",
           "string", "functools", "asyncio", "threading", "concurrent", "heapq")
SPLITS = ("train", "val", "test")


# ---------- 공통

def group_draws(groups, draws, seed):
    """문제 묶음 단위 복원추출의 문제 번호 목록."""
    groups = np.asarray(groups)
    labels = sorted(set(groups.tolist()))
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[j] for j in rng.integers(len(labels), size=len(labels))]) for _ in range(draws)]


def describe(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "p2.5": float(np.quantile(v, 0.025)), "p97.5": float(np.quantile(v, 0.975))}


def compare(interval, a, b):
    lo, hi = interval(a - b)
    return {"difference": float((a - b).mean()), "ci_low": lo, "ci_high": hi}


# ---------- 1) 손해 전략 회피 검정

_SHARED = {}


def permute_arms(partial, r):
    """귀무 대조: 문제마다 전략 라벨을 무작위로 섞는다. 한 문제 안의 보상 값들은 그대로다."""
    rng = np.random.default_rng([7001, r])
    perm = np.argsort(rng.random(partial.shape[:2]), axis=1)
    return np.take_along_axis(partial, perm[:, :, None], axis=1)


def _init(shared):
    _SHARED.update(shared)


def _avoidance_job(job):
    """(방법, 설정, 종류, 반복 번호) → 시드 5개 평균의 검증 최하위 전략 선택률."""
    method, cfg, kind, r = job
    s = _SHARED
    feats = cfg.get("features", "F1")
    x, partial = s["train_x"][feats], s["train_partial"]
    if kind == "null":
        partial = permute_arms(partial, r)
    elif kind == "bootstrap":                # 학습 문제를 묶음 단위로 복원추출
        idx = s["train_draws"][r]
        x, partial = x[idx], partial[idx]
    rates = []
    for seed in learn.SEEDS:
        w, _ = learn.train(method, cfg, x, partial, seed)
        arms = learn.choose(method, w, s["val_x"][feats], seed, s["n_arms"])
        rates.append(float(np.mean(arms == s["worst"])))
    return float(np.mean(rates))


def avoidance(data, arm_names, metrics, workers):
    n_arms = len(arm_names)
    worst_name = metrics["pruned_expected"]["excluded"][len("Fixed"):]
    worst = arm_names.index(worst_name)
    shared = {"train_x": data["train"]["x"], "train_partial": data["train"]["partial"], "val_x": data["val"]["x"],
              "n_arms": n_arms, "worst": worst,
              "train_draws": group_draws(data["train"]["group"], REPLICATES, 7002)}
    methods = list(metrics["selected"])
    jobs = [(m, metrics["selected"][m], "observed", 0) for m in methods]
    jobs += [(m, metrics["selected"][m], kind, r) for m in methods for kind in ("null", "bootstrap")
             for r in range(REPLICATES)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(shared,)) as pool:
        values = list(pool.map(_avoidance_job, jobs, chunksize=8))
    result = {}
    for (method, _, kind, _), v in zip(jobs, values):
        result.setdefault(method, {}).setdefault(kind, []).append(v)
    rows = []
    for method in methods:
        obs, null, boot = result[method]["observed"][0], np.array(result[method]["null"]), np.array(result[method]["bootstrap"])
        rows.append({"method": method, "setting": json.dumps(metrics["selected"][method], sort_keys=True),
                     "validation_worst": f"Fixed{worst_name}", "observed_rate": obs,
                     "null_mean": float(null.mean()), "null_p2.5": float(np.quantile(null, 0.025)),
                     "null_p97.5": float(np.quantile(null, 0.975)),
                     "p_value_one_sided": float((1 + np.sum(null <= obs)) / (len(null) + 1)),
                     "bootstrap_mean": float(boot.mean()), "bootstrap_p2.5": float(np.quantile(boot, 0.025)),
                     "bootstrap_p97.5": float(np.quantile(boot, 0.975)),
                     "bootstrap_share_below_uniform": float(np.mean(boot < 1 / n_arms)),
                     "replicates": REPLICATES})
    return rows


# ---------- 2) 검증 선택의 안정성

def selection_stability(data, feature_sets, n_arms):
    val = data["val"]
    grid = learn.grids(feature_sets)
    configs = []
    for method, cfgs in grid.items():
        for cfg in cfgs:
            feats = cfg.get("features", "F1")
            succ, part = [], []
            for seed in learn.SEEDS:
                w, _ = learn.train(method, cfg, data["train"]["x"][feats], data["train"]["partial"], seed)
                res = learn.score(val, learn.choose(method, w, val["x"][feats], seed, n_arms))
                succ.append(res["success"])
                part.append(res["partial"])
            configs.append((method, json.dumps(cfg, sort_keys=True), np.mean(succ, axis=0), np.mean(part, axis=0)))
    draws = group_draws(val["group"], SELECTION_DRAWS, 604)
    s = np.array([[c[2][idx].mean() for idx in draws] for c in configs])        # [설정, 추출]
    p = np.array([[c[3][idx].mean() for idx in draws] for c in configs])
    methods = list(grid)
    within = np.zeros(len(configs))
    representative = {m: 0 for m in learn.CONTEXTUAL}
    rep_config = np.zeros(len(configs))
    for d in range(len(draws)):
        best = {}
        for m in methods:
            rows = [i for i, c in enumerate(configs) if c[0] == m]
            i = max(rows, key=lambda j: (s[j, d], p[j, d]))
            within[i] += 1
            best[m] = i
        rep = max(learn.CONTEXTUAL, key=lambda m: (s[best[m], d], p[best[m], d]))
        representative[rep] += 1
        rep_config[best[rep]] += 1
    rows = [{"method": c[0], "setting": c[1], "val_success_rate": float(c[2].mean()), "val_partial": float(c[3].mean()),
             "share_best_within_method": float(within[i] / len(draws)),
             "share_representative": float(rep_config[i] / len(draws))} for i, c in enumerate(configs)]
    return rows, {m: v / len(draws) for m, v in representative.items()}


# ---------- 3) 초안 기반 상태 (1-step)

def draft_features(code, tokens):
    try:
        tree, parsed = ast.parse(code), 1.0
    except (SyntaxError, ValueError):
        tree, parsed = None, 0.0
    nodes = list(ast.walk(tree)) if tree is not None else []
    count = lambda *types: sum(isinstance(n, types) for n in nodes)
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    imported = set()
    for n in nodes:
        if isinstance(n, ast.Import):
            imported |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            imported.add(n.module.split(".")[0])
    counts = {"lines": sum(1 for line in code.splitlines() if line.strip()), "tokens": tokens,
              "branches": count(ast.If, ast.IfExp), "loops": count(ast.For, ast.While, ast.AsyncFor),
              "raise": count(ast.Raise), "try": count(ast.Try),
              "isinstance": sum(isinstance(c.func, ast.Name) and c.func.id == "isinstance" for c in calls),
              "return": count(ast.Return), "functions": count(ast.FunctionDef, ast.AsyncFunctionDef),
              "classes": count(ast.ClassDef),
              "comprehensions": count(ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
              "calls": len(calls), "imports": len(imported)}
    names = ["parsed"] + [f"log1p_{k}" for k in counts] + [f"imports_{m}" for m in MODULES]
    values = [parsed] + [float(np.log1p(v)) for v in counts.values()] + [float(m in imported) for m in MODULES]
    return names, values


def without_draft(part):
    """초안으로 쓰는 응답 번호(DRAFT_SAMPLE)를 모든 전략의 보상과 평가에서 뺀다."""
    keep = np.arange(part["partial"].shape[2]) != DRAFT_SAMPLE
    return {**{k: part[k] for k in ("id", "group", "topic", "complexity")},
            **{k: part[k][:, :, keep] for k in ("partial", "correct", "tokens")}}


def draft_cv(env, arm_names, sets, folds=10, seed=7):
    """학습+검증 문제만으로 교차검증: 특징으로 전략별 정답률 차이를 예측하는 ridge의 R²."""
    parts = [env[s] for s in ("train", "val")]
    correct = np.concatenate([p["correct"] for p in parts]).mean(axis=2)
    n = len(correct)
    fold = np.random.default_rng(seed).permutation(n) % folds
    a0 = arm_names.index("A")
    rows = []
    for feats in sets:
        raw = np.concatenate([p["raw_extra"][feats] for p in parts])
        for lam in (1.0, 10.0, 100.0):
            pred = np.zeros_like(correct)
            for f in range(folds):
                tr, te = fold != f, fold == f
                (xtr, xte), _ = learn.standardize(raw[tr], [raw[te]])
                pred[te] = diagnose.ridge(lam)(xtr, correct[tr], xte)
            row = {"features": feats, "lambda": lam, "n_problems": n}
            for a in range(len(arm_names)):
                if a != a0:
                    d_true, d_pred = correct[:, a] - correct[:, a0], pred[:, a] - pred[:, a0]
                    row[f"cv_r2_{arm_names[a]}-A"] = float(1 - np.mean((d_true - d_pred) ** 2) / np.var(d_true))
            rows.append(row)
    return rows


def draft_experiment(data, arm_names, generations):
    n_arms = len(arm_names)
    gens = {(g["task_id"], g["arm"], g["sample"]): g for g in generations}
    names = None
    env = {}
    for split in SPLITS:
        part = data[split]
        feats = []
        for t in part["id"]:
            g = gens[(t, DRAFT_ARM, DRAFT_SAMPLE)]
            names, values = draft_features(g["code"] or "", g["tokens"])
            feats.append(values)
        feats = np.asarray(feats)
        env[split] = {**without_draft(part),
                      "raw_extra": {"F1": part["raw"]["F1"],
                                    "D": np.hstack([np.ones((len(feats), 1)), feats]),
                                    "F1+D": np.hstack([part["raw"]["F1"], feats])}}
    sets = ["F1", "D", "F1+D"]
    for name in sets:
        scaled, _ = learn.standardize(env["train"]["raw_extra"][name],
                                      [env[s]["raw_extra"][name] for s in ("val", "test")])
        for split, x in zip(SPLITS, scaled):
            env[split].setdefault("x", {})[name] = x
    cv_rows = draft_cv(env, arm_names, sets)

    train_set, val, test = (env[s] for s in SPLITS)
    grid = learn.grids(sets)
    selected, val_best, trained, best_f1 = {}, {}, {}, {}
    for method, configs in grid.items():
        for cfg in configs:
            feats = cfg.get("features", "F1")
            weights, vals = {}, []
            for seed in learn.SEEDS:
                w, _ = learn.train(method, cfg, train_set["x"][feats], train_set["partial"], seed)
                weights[seed] = w
                res = learn.score(val, learn.choose(method, w, val["x"][feats], seed, n_arms))
                vals.append((res["success"].mean(), res["partial"].mean()))
            key = tuple(float(v) for v in np.mean(vals, axis=0))
            if method not in val_best or key > val_best[method]:
                val_best[method], selected[method], trained[method] = key, cfg, weights
            if feats == "F1" and (method not in best_f1 or key > best_f1[method][0]):
                best_f1[method] = (key, cfg, weights)
    fixed_val = [(val["correct"][:, a].mean(), val["partial"][:, a].mean()) for a in range(n_arms)]
    baseline = max(range(n_arms), key=lambda a: fixed_val[a])
    worst = min(range(n_arms), key=lambda a: fixed_val[a])
    representative = max(learn.CONTEXTUAL, key=lambda m: val_best[m])

    interval = learn.bootstrap(test["group"])
    arm_success = test["correct"].mean(axis=2)
    base = arm_success[:, baseline]
    uniform = arm_success.mean(axis=1)
    rule = arm_success[:, [a for a in range(n_arms) if a != worst]].mean(axis=1)

    def per_task(method, cfg, weights):
        feats = cfg.get("features", "F1")
        picks = [learn.choose(method, weights[s], test["x"][feats], s, n_arms) for s in learn.SEEDS]
        return np.mean([arm_success[np.arange(len(a)), a] for a in picks], axis=0), np.concatenate(picks)

    rows = []
    for method in grid:
        value, picks = per_task(method, selected[method], trained[method])
        f1_value, _ = per_task(method, best_f1[method][1], best_f1[method][2]) if method in best_f1 else (value, None)
        lo, hi = interval(value)
        row = {"method": method, "setting": json.dumps(selected[method], sort_keys=True),
               "features": selected[method].get("features", "none"), "representative": method == representative,
               "val_success_rate": val_best[method][0], "test_success_rate": float(value.mean()),
               "ci_low": lo, "ci_high": hi}
        for label, ref in (("baseline", base), ("uniform", uniform), ("rule", rule), ("F1_only", f1_value)):
            c = compare(interval, value, ref)
            row[f"diff_vs_{label}"], row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = \
                c["difference"], c["ci_low"], c["ci_high"]
        for a, name in enumerate(arm_names):
            row[f"rate_{name}"] = float(np.mean(picks == a))
        rows.append(row)
    meta = {"feature_names": names, "draft": f"arm {DRAFT_ARM}, sample {DRAFT_SAMPLE}",
            "reward_samples": "samples 1-4 of every arm (sample 0 is excluded because arm A's sample 0 is the draft)",
            "baseline": f"Fixed{arm_names[baseline]}", "rule_excludes": f"Fixed{arm_names[worst]}",
            "baseline_success": float(base.mean()), "uniform_success": float(uniform.mean()),
            "rule_success": float(rule.mean()), "representative": representative,
            "cv_best": {f: max((r for r in cv_rows if r["features"] == f),
                               key=lambda r: np.mean([v for k, v in r.items() if k.startswith("cv_r2")]))
                        for f in sets}}
    return rows, cv_rows, meta


# ---------- 4) 실패 피드백 상태 (3-step)

def error_kinds(cache, data, arm_names):
    k = data["train"]["partial"].shape[2]
    lookup = {}
    for r in learn.read_jsonl(cache):
        lookup[(r["task_id"], r["arm"], r["sample"])] = multistep.error_kind(r.get("error_type"))
    return {s: np.array([[[lookup[(t, a, j)] for j in range(k)] for a in arm_names] for t in data[s]["id"]])
            for s in SPLITS}


def feedback_experiment(cache, data, arm_names, main):
    n_arms = len(arm_names)
    errors = error_kinds(cache, data, arm_names)
    # 0번 열은 절편이다. 'history'는 절편만 남겨 제출 이력으로만 고른다 (multistep.run과 같음).
    x = {name: {s: data[s]["x"]["F1"][:, :None if name == "F1+history" else 1] for s in SPLITS}
         for name in multistep.STATES}
    train_set, val, test = (data[s] for s in SPLITS)

    def fit(method, cfg, use_errors):
        inputs = x[cfg["state"]]
        return {seed: multistep.train(method, cfg, inputs["train"], train_set["correct"], train_set["partial"], seed,
                                      errors=errors["train"] if use_errors else None)[0] for seed in learn.SEEDS}

    def run_eval(method, cfg, weights, split, use_errors):
        return [multistep.evaluate(multistep.greedy(weights[s]), data[split], x[cfg["state"]][split],
                                   errors[split] if use_errors else None)[0] for s in learn.SEEDS]

    sweep, selected, val_best, trained = [], {}, {}, {}
    for method, configs in multistep.GRID.items():
        for cfg in configs:
            weights = fit(method, cfg, True)
            score = float(np.mean([v["return"].mean() for v in run_eval(method, cfg, weights, "val", True)]))
            sweep.append({"method": method, "setting": json.dumps(cfg, sort_keys=True), "state": cfg["state"] + "+error",
                          "val_return": score})
            if method not in val_best or score > val_best[method]:
                val_best[method], selected[method], trained[method] = score, cfg, weights
    representative = max(multistep.GRID, key=val_best.get)

    interval = learn.bootstrap(np.asarray(test["group"]))
    plain = x["history"]["test"]
    plan = lambda seq: (lambda i, t, s: seq[t])
    ref = {}
    repeat = [arm_names.index(c) for c in main["baseline_repeat"][len("Repeat"):]] * multistep.HORIZON
    sequence = [arm_names.index(c) for c in main["baseline_sequence"][len("Sequence"):]]
    ref[main["baseline_repeat"]] = multistep.evaluate(plan(repeat[:multistep.HORIZON]), test, plain)[0]
    ref[main["baseline_sequence"]] = multistep.evaluate(plan(sequence), test, plain)[0]
    ref["Uniform"] = multistep.evaluate(lambda i, t, s: np.full(n_arms, 1.0 / n_arms), test, plain)[0]
    without = {}
    for method, cfg in main["selected"].items():                 # 본 다단계 실험에서 고른 설정 (오류 범주 없음)
        runs = run_eval(method, cfg, fit(method, cfg, False), "test", False)
        without[method] = {key: np.mean([r[key] for r in runs], axis=0) for key in runs[0]}
    rows = []
    for method in multistep.GRID:
        runs = run_eval(method, selected[method], trained[method], "test", True)
        values = {key: np.mean([r[key] for r in runs], axis=0) for key in runs[0]}
        lo, hi = interval(values["solved"])
        row = {"method": method, "setting": json.dumps(selected[method], sort_keys=True),
               "state": selected[method]["state"] + "+error", "representative": method == representative,
               "val_return": val_best[method], "val_return_without_error": main["val_return"][method],
               "solved_rate": float(values["solved"].mean()), "ci_low": lo, "ci_high": hi,
               "discounted_return": float(values["return"].mean()),
               "solved_rate_without_error": float(without[method]["solved"].mean())}
        for label, other in (("without_error", without[method]["solved"]),
                             ("repeat", ref[main["baseline_repeat"]]["solved"]),
                             ("sequence", ref[main["baseline_sequence"]]["solved"]),
                             ("uniform", ref["Uniform"]["solved"])):
            c = compare(interval, values["solved"], other)
            row[f"diff_vs_{label}"], row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = \
                c["difference"], c["ci_low"], c["ci_high"]
        rows.append(row)
    meta = {"error_kinds": list(multistep.ERROR_KINDS), "representative": representative,
            "representative_without_error": main["representative"],
            "references": {name: float(v["solved"].mean()) for name, v in ref.items()}}
    return rows, sweep, meta


def run(cache, tasks_path, out, generations, embeddings=None, workers=1):
    data, arm_names, _ = learn.load(cache, tasks_path, embeddings)
    feature_sets, _ = learn.build_features(data)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    main_multistep = json.loads((out / "multistep.json").read_text(encoding="utf-8"))
    avoid = avoidance(data, arm_names, metrics, workers)
    selection, rep_share = selection_stability(data, feature_sets, len(arm_names))
    draft, draft_cv_rows, draft_meta = draft_experiment(data, arm_names, learn.read_jsonl(generations))
    feedback, feedback_sweep, feedback_meta = feedback_experiment(cache, data, arm_names, main_multistep)
    for name, rows in (("avoidance_test", avoid), ("selection_stability", selection), ("draft_state", draft),
                       ("draft_state_cv", draft_cv_rows), ("feedback_state", feedback),
                       ("feedback_state_sweep", feedback_sweep)):
        learn.write_csv(out / f"{name}.csv", rows)
    meta = {"note": "added after seeing the main results; nothing here changes the main selection or results",
            "avoidance": {"replicates": REPLICATES, "null": "arm labels permuted within each training problem",
                          "bootstrap": "training problem groups resampled with replacement",
                          "statistic": "validation share of the validation-worst strategy, mean of 5 training seeds"},
            "selection": {"draws": SELECTION_DRAWS, "representative_share": rep_share,
                          "actual_representative": metrics["primary"]["method"]},
            "draft": draft_meta, "feedback": feedback_meta}
    (out / "extra.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.tasks, args.out, args.generations, args.embeddings, args.workers),
                     indent=2, ensure_ascii=False))
