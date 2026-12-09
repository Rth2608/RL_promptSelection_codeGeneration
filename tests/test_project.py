"""합성 데이터로 하는 단위 테스트. 여기의 데이터는 CodeEval 결과가 아니다."""
import csv
import io
import json
import sys
import tempfile
import unittest
from math import comb
from pathlib import Path

import os

# BLAS를 단일 스레드로 고정한다. 스레드가 여러 개면 합산 순서가 달라져 결과 끝자리가 바뀌고
# 확률적 행동 선택까지 달라질 수 있다. numpy를 import하기 전에 설정해야 한다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import diagnose  # noqa: E402
import generate  # noqa: E402
import learn  # noqa: E402
import multistep  # noqa: E402
import offline  # noqa: E402
import prepare  # noqa: E402
from run import reward_subset  # noqa: E402

ARMS = "ABCD"


def synthetic(directory, n=200, k=5, seed=0, planted=True):
    """주제 4개. planted=True면 최선 전략의 번호가 주제 번호와 같다."""
    rng = np.random.default_rng(seed)
    pattern = ["train", "test", "val", "train", "test", "train", "val", "train", "test", "train"]
    tasks, rows = [], []
    for i in range(n):
        topic, split, tid = i % 4, pattern[i % 10], f"p{i}"
        x = [1.0, float(rng.normal()), float(rng.normal()), 0.0, 0.0, 0.0, 0.0]
        tasks.append({"task_id": tid, "split": split, "group": tid, "topic": f"t{topic}", "complexity": 1,
                      "x": x, "x2": x + [float(topic == t) for t in range(4)], "pilot": False})
        for a, arm in enumerate(ARMS):
            p = (0.8 if a == topic else 0.3) if planted else 0.5
            for s in range(k):
                ok = int(rng.random() < p)
                rows.append({"task_id": tid, "arm": arm, "sample": s, "passed": ok, "total": 1,
                             "error_type": None, "split": split, "group": tid, "tokens": 10})
    (directory / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (directory / "cache.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return directory / "cache.jsonl", directory / "tasks.jsonl"


class InterfaceAndExtraction(unittest.TestCase):
    def test_interface_does_not_contain_implementation(self):
        signature, count = prepare.entrypoint({
            "name": "choose", "canonical_solution": 'def choose(xs, *, k=0):\n    """private notes"""\n    return 123456789',
        })
        self.assertEqual(count, 2)
        self.assertIn("choose", signature)
        self.assertNotIn("123456789", signature)
        self.assertNotIn("private", signature)

    def test_extraction_is_format_robust(self):
        impl = "def f(x):\n    return x\n"
        cases = {
            "```python\n" + impl + "```": "fence_named",
            "Edge cases: empty -> [].\n\n```python\n" + impl + "```\nDone.": "fence_named",
            "```python\n>>> f(1)\n1\n```\n```python\n" + impl + "```": "fence_named",
            "```python\n" + impl + "```\n```python\nprint(f(1))\n```": "fence_named",
            "Plan: 1. return\n```python\n" + impl: "fence_named",      # 닫히지 않은 코드 블록
            impl: "raw_parses",
            "Here is the code:\n" + impl: "prose_stripped",
        }
        for response, method in cases.items():
            code, got = generate.extract_code(response, "f")
            self.assertEqual(got, method, response)
            self.assertEqual(code.strip(), impl.strip(), response)
        self.assertEqual(generate.extract_code("I cannot help.", "f")[1], "unparsed")

    def test_every_arm_shares_the_answer_format(self):
        task = {"task_id": "t", "problem": "Return x.", "interface": "def f(x):"}
        messages = [generate.user_message(task, arm) for arm in generate.ARMS]
        self.assertTrue(all(m.endswith(generate.ANSWER_FORMAT) for m in messages))
        self.assertEqual(len(set(messages)), len(messages))


class Splits(unittest.TestCase):
    def test_split_pattern_and_pilot_inside_train(self):
        tasks = [{"task_id": f"t{i}", "topic": f"x{i % 3}", "complexity": 1 + i % 3} for i in range(200)]
        out = prepare.make_splits(tasks, 2026)
        counts = {s: sum(t["split"] == s for t in out) for s in ("train", "val", "test")}
        self.assertEqual(counts, {"train": 100, "val": 40, "test": 60})
        self.assertTrue(all(t["split"] == "train" for t in out if t["pilot"]))
        self.assertEqual(sum(t["pilot"] for t in out), prepare.CONFIG["split"]["pilot_size"])
        again = prepare.make_splits([dict(t) for t in tasks], 2026)
        self.assertEqual([t["split"] for t in out], [t["split"] for t in again])


class Policies(unittest.TestCase):
    def test_softmax_policy_gradient_matches_numeric(self):
        rng = np.random.default_rng(1)
        theta, x, a = rng.normal(size=(4, 3)), rng.normal(size=3), 2
        analytic = -learn.softmax(theta @ x)
        analytic[a] += 1.0
        analytic = np.outer(analytic, x)
        numeric = np.zeros_like(theta)
        for idx in np.ndindex(theta.shape):
            step = np.zeros_like(theta)
            step[idx] = 1e-6
            numeric[idx] = (np.log(learn.softmax((theta + step) @ x)[a])
                            - np.log(learn.softmax((theta - step) @ x)[a])) / 2e-6
        np.testing.assert_allclose(analytic, numeric, atol=1e-6)

    def test_ppo_clip_blocks_positive_overstep(self):
        # advantage가 양수이고 ratio가 이미 1 + clip을 넘은 경우: 정책이 바뀌지 않아야 한다.
        w = {"policy": np.array([[0.0], [3.0]]), "value": np.zeros(1)}
        before = w["policy"].copy()
        learn.ppo_update(w, {"lr": .1, "value_lr": .01, "clip": .1},
                         np.ones((1, 1)), np.array([1]), np.array([.5]), np.array([1.]))
        np.testing.assert_allclose(before, w["policy"])
        self.assertGreater(w["value"][0], 0)

    def test_ridge_inverse_update_matches_direct_inverse(self):
        # Sherman-Morrison으로 갱신한 역행렬과 b가 직접 계산한 (λI + Σ x xᵀ)⁻¹, Σ r x와 같아야 한다.
        x = np.random.default_rng(2).normal(size=(12, 3))
        partial = np.random.default_rng(3).random((12, 4, 5))
        original, seen = learn.environment, []

        def recording(table, rng):
            step = original(table, rng)

            def wrapped(i, a):
                r = step(i, a)
                seen.append((int(i), int(a), r))
                return r
            return wrapped
        learn.environment = recording
        try:
            w, _ = learn.train("LinUCB", {"alpha": 0.5}, x, partial, 11)
        finally:
            learn.environment = original
        for arm in range(4):
            rows = [(i, r) for i, a, r in seen if a == arm]
            gram = learn.RIDGE * np.eye(3) + sum(np.outer(x[i], x[i]) for i, _ in rows)
            np.testing.assert_allclose(w["Vinv"][arm], np.linalg.inv(gram), atol=1e-8)
            np.testing.assert_allclose(w["b"][arm], sum((r * x[i] for i, r in rows), np.zeros(3)), atol=1e-10)

    def test_epoch_callback_does_not_change_training(self):
        # 에포크마다 정책을 들여다봐도 학습 결과는 그대로여야 하고, 호출은 에포크 수만큼이어야 한다.
        x = np.random.default_rng(4).normal(size=(12, 3))
        partial = np.random.default_rng(5).random((12, 4, 5))
        for name, configs in learn.grids(["F1"]).items():
            seen = []
            plain, _ = learn.train(name, configs[0], x, partial, 22)
            logged, _ = learn.train(name, configs[0], x, partial, 22, on_epoch=lambda e, w: seen.append(e))
            self.assertEqual(seen, list(range(1, learn.EPOCHS + 1)), name)
            for key in plain:
                np.testing.assert_array_equal(plain[key], logged[key], name)

    def test_step_callback_and_default_settings_do_not_change_training(self):
        # 전략 선택마다 기록해도, 넓힌 탐색용 설정(ridge, c, batch)에 기본값을 적어도 학습 결과는 같아야 한다.
        x = np.random.default_rng(6).normal(size=(12, 3))
        partial = np.random.default_rng(7).random((12, 4, 5))
        for name, configs in learn.grids(["F1"]).items():
            steps = []
            plain, _ = learn.train(name, configs[0], x, partial, 33)
            logged, _ = learn.train(name, configs[0], x, partial, 33, on_step=lambda i, a: steps.append((i, a)))
            explicit, _ = learn.train(name, {**configs[0], "ridge": learn.RIDGE, "c": 2.0, "batch": learn.PPO_BATCH},
                                      x, partial, 33)
            self.assertEqual(len(steps), len(x) * learn.EPOCHS, name)
            self.assertTrue(all(0 <= a < 4 for _, a in steps), name)
            for key in plain:
                np.testing.assert_array_equal(plain[key], logged[key], name)
                np.testing.assert_array_equal(plain[key], explicit[key], name)

    def test_learners_see_one_reward_per_step(self):
        x = np.array([[1., -1.], [1., 1.], [1., 0.]])
        partial = np.random.default_rng(0).random((3, 4, 5))
        original = learn.environment
        for name, configs in learn.grids(["F1"]).items():
            calls = []

            def counting(table, rng, calls=calls):
                step = original(table, rng)

                def wrapped(i, a):
                    calls.append((int(i), int(a)))
                    return step(i, a)
                return wrapped
            learn.environment = counting
            try:
                learn.train(name, configs[0], x, partial, 11)
            finally:
                learn.environment = original
            self.assertEqual(len(calls), len(x) * learn.EPOCHS, name)
            self.assertTrue(all(0 <= a < 4 for _, a in calls), name)


class EndToEnd(unittest.TestCase):
    def test_missing_cached_sample_is_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "tasks.jsonl").write_text('{"task_id":"t","pilot":true,"split":"train","group":"t"}\n')
            (d / "rewards.jsonl").write_text('{"task_id":"t","arm":"A","sample":0,"passed":1,"total":1,'
                                             '"split":"train","group":"t"}\n')
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                reward_subset(d, "pilot")

    def test_planted_signal_is_recovered_and_repeatable(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            result = learn.run(cache, tasks, d / "out")
            primary = result["primary"]
            self.assertIn(primary["baseline"], [f"Fixed{a}" for a in ARMS])
            self.assertGreater(primary["ci_low"], 0.0)
            self.assertGreater(primary["fraction_of_oracle_gap_recovered"], 0.5)
            with (d / "out" / "summary.csv").open() as stream:
                methods = [r["method"] for r in csv.DictReader(stream)]
            self.assertEqual(len([m for m in methods if not m.startswith(("Oracle", "FullInfo"))]), 4 + 1 + 6)
            first = (d / "out" / "metrics.json").read_bytes()
            learn.run(cache, tasks, d / "out")
            self.assertEqual(first, (d / "out" / "metrics.json").read_bytes())

    def test_policy_checks_split_choice_rate_from_assignment(self):
        # 문맥 없는 UCB1은 문제별 배정의 이득이 정확히 0이고, 신호를 심은 데이터에서는 학습 정책의 배정 이득이 양수.
        # 보정 구간은 95% 구간을 포함해야 한다.
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            learn.run(cache, tasks, d / "out", light=True)
            with (d / "out" / "policy_checks.csv").open(encoding="utf-8") as handle:
                rows = {r["method"]: r for r in csv.DictReader(handle)}
        self.assertEqual(set(rows), set(learn.grids(["F1"])))
        self.assertEqual(float(rows["UCB1"]["assignment_gain"]), 0.0)
        self.assertGreater(float(rows["REINFORCE"]["assignment_gain_ci_low"]), 0.0)
        for r in rows.values():
            total = float(r["same_rate_vs_baseline"]) + float(r["assignment_gain"])
            self.assertAlmostEqual(total, float(r["diff_vs_baseline"]))
            self.assertLessEqual(float(r["adjusted_ci_low"]), float(r["ci_low"]))
            self.assertGreaterEqual(float(r["adjusted_ci_high"]), float(r["ci_high"]))
            self.assertEqual(int(r["adjusted_draws"]), learn.ADJUSTED_DRAWS)

    def test_learning_curve_and_regret_use_no_test_data(self):
        # 학습 곡선은 검증 분할로 그린다: 마지막 에포크 값의 시드 평균은 검증 탐색에서 선택된 설정의 값과 같다.
        # 누적 regret은 학습의 모든 step까지 남고, 비교 대상은 학습 분할의 최선 고정 전략이다.
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            meta = learn.run(cache, tasks, d / "out")
            read = lambda name: list(csv.DictReader(io.StringIO((d / "out" / name).read_text(encoding="utf-8"))))
            curve, sweep, regret = read("learning_curve.csv"), read("sweep.csv"), read("training_regret.csv")
            n_train = sum(json.loads(line)["split"] == "train" for line in Path(tasks).read_text(encoding="utf-8").splitlines())
        self.assertNotIn("test_success", curve[0])
        for method, cfg in meta["selected"].items():
            last = [float(r["val_success"]) for r in curve if r["method"] == method and int(r["epoch"]) == learn.EPOCHS]
            chosen = next(r for r in sweep if r["method"] == method and r["setting"] == json.dumps(cfg, sort_keys=True))
            self.assertEqual(len(last), len(learn.SEEDS))
            self.assertAlmostEqual(np.mean(last), float(chosen["val_success_rate"]), msg=method)
            steps = [int(r["step"]) for r in regret if r["method"] == method]
            self.assertEqual(max(steps), n_train * learn.EPOCHS, method)
        self.assertTrue(all(r["comparator"].startswith("Fixed") for r in regret))

    def test_simple_rule_and_policy_records(self):
        # 단순 규칙(검증 최하위 전략을 뺀 무작위 선택)은 나머지 전략 정답률의 평균이고, 정책 분포 기록의 greedy 값은
        # 보고한 시드별 정답률과 같아야 한다. 시드까지 리샘플한 구간도 남는다. 추가 분석도 같은 규칙을 쓴다.
        import supplement
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            meta = learn.run(cache, tasks, d / "out")
            data, _, _ = learn.load(cache, tasks)
            val = data["val"]["correct"].mean(axis=2).mean(axis=0)
            worst = int(np.argmin(val))
            expected = np.delete(data["test"]["correct"].mean(axis=2), worst, axis=1).mean()
            self.assertAlmostEqual(meta["pruned_expected"]["success_rate"], expected)
            with (d / "out" / "policy_sharpness.csv").open(encoding="utf-8") as handle:
                sharp = list(csv.DictReader(handle))
            with (d / "out" / "seed_scores.csv").open(encoding="utf-8") as handle:
                scores = {(r["method"], r["seed"]): float(r["success_rate"]) for r in csv.DictReader(handle)}
            with (d / "out" / "policy_checks.csv").open(encoding="utf-8") as handle:
                checks = list(csv.DictReader(handle))
            saved = supplement.WIDE_LR, supplement.WIDE_EPOCHS
            supplement.WIDE_LR, supplement.WIDE_EPOCHS = (0.05,), (6,)
            try:
                extra = supplement.run(cache, tasks, d / "extra")
            finally:
                supplement.WIDE_LR, supplement.WIDE_EPOCHS = saved
        self.assertEqual({r["method"] for r in sharp}, {"REINFORCE", "ActorCritic", "PPO"})
        for r in sharp:
            self.assertAlmostEqual(float(r["greedy_success"]), scores[(r["method"], r["seed"])])
            self.assertTrue(0.25 <= float(r["mean_max_prob"]) <= 1.0)
            self.assertTrue(0.0 <= float(r["stochastic_success"]) <= 1.0)
        for r in checks:
            self.assertLessEqual(float(r["seed_problem_ci_low"]), float(r["seed_problem_ci_high"]))
        self.assertAlmostEqual(extra["rule_success_rate"], expected)
        self.assertIn(extra["binary_representative"], learn.CONTEXTUAL)

    def test_reinforce_baseline_damps_drift_without_signal(self):
        # 모든 전략의 보상이 같으면 배울 것이 없다. baseline 없는 REINFORCE는 보상이 늘 양수라 정책이 한 전략으로
        # 쏠리고, 보상의 이동 평균을 빼면 균등분포 근처에 머문다. epochs는 에포크 수를 정한다.
        x, partial = np.ones((40, 1)), np.ones((40, 4, 5))
        top = lambda w: float(learn.softmax(w["policy"] @ np.ones(1)).max())
        for seed in (11, 22, 33):
            plain, history = learn.train("REINFORCE", {"lr": 0.3}, x, partial, seed, epochs=10)
            damped, _ = learn.train("REINFORCEBaseline", {"lr": 0.3, "baseline_lr": 0.05}, x, partial, seed, epochs=10)
            self.assertEqual(len(history), 10)
            self.assertGreater(top(plain), 0.75)
            self.assertLess(top(damped), 0.5)
            self.assertAlmostEqual(float(damped["baseline"][0]), 1.0, places=3)

    def test_no_signal_gives_no_confident_gain(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d, planted=False)
            primary = learn.run(cache, tasks, d / "out")["primary"]
            self.assertLessEqual(primary["ci_low"], 0.0)

    def test_offline_log_is_repeatable_and_ips_unbiased(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            offline.run(cache, tasks, d / "out")
            logged = (d / "out" / "offline_log.csv").read_bytes()
            result = offline.run(cache, tasks, d / "out")
            self.assertEqual(logged, (d / "out" / "offline_log.csv").read_bytes())
            self.assertEqual(result["test"]["n"], 60)
        # Monte Carlo 확인: 고정 정책의 IPS 추정치 평균이 실제 값과 같아야 한다.
        rng = np.random.default_rng(3)
        truth = rng.random((50, 4))
        target = rng.integers(0, 4, 50)
        estimates = []
        for _ in range(4000):
            a = rng.integers(0, 4, 50)
            r = (rng.random(50) < truth[np.arange(50), a]).astype(float)
            estimates.append(np.mean((a == target) * 4.0 * r))
        self.assertAlmostEqual(np.mean(estimates), truth[np.arange(50), target].mean(), delta=0.01)

    def test_logging_seed_check_includes_the_main_log(self):
        seeds, offline.CHECK_LOGGING_SEEDS = offline.CHECK_LOGGING_SEEDS, range(1, 4)
        try:
            with tempfile.TemporaryDirectory() as t:
                d = Path(t)
                cache, tasks = synthetic(d)
                result = offline.run(cache, tasks, d / "out")
                with (d / "out" / "offline_logging_seeds.csv").open(encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
        finally:
            offline.CHECK_LOGGING_SEEDS = seeds
        self.assertEqual([r["main"] for r in rows], ["1", "0", "0", "0"])
        self.assertAlmostEqual(float(rows[0]["true_success"]), result["test"]["true_success"])
        self.assertGreater(len({r["true_success"] for r in rows}), 1)          # 로그가 바뀌면 정책도 달라진다
        for row in rows:
            self.assertAlmostEqual(sum(float(row[f"rate_{arm}"]) for arm in ARMS), 1.0)


class Multistep(unittest.TestCase):
    def test_episode_ends_on_a_pass_and_never_reuses_a_response(self):
        partial = np.arange(20).reshape(4, 5) / 20
        episode = multistep.Episode(np.ones(1), np.zeros((4, 5)), partial, np.random.default_rng(0))
        seen, done = [], False
        while not done:
            reward, done = episode.step(1)
            seen.append(episode.last)
            self.assertEqual(reward, 0.0)
        self.assertEqual(len(set(seen)), multistep.HORIZON)
        self.assertEqual(episode.fails.tolist(), [0, multistep.HORIZON, 0, 0])
        episode = multistep.Episode(np.ones(1), np.ones((4, 5)), np.ones((4, 5)), np.random.default_rng(0))
        self.assertEqual(episode.step(2), (1.0, True))

    def test_exact_evaluation_matches_closed_form(self):
        # 고정 순서의 해결 확률 = 1 − (전략별로 실패한 응답만 뽑힐 확률의 곱)
        correct = (np.random.default_rng(5).random((30, 4, 5)) < 0.5).astype(float)
        split, x = {"correct": correct, "partial": correct.copy()}, np.ones((30, 1))
        for seq in ((0, 0, 0), (0, 1, 1), (2, 3, 0)):
            values = multistep.evaluate(lambda i, t, s, seq=seq: seq[t], split, x)[0]
            miss = np.ones(30)
            for arm in set(seq):
                count, failed = seq.count(arm), 5 - correct[:, arm].sum(axis=1)
                miss *= [comb(int(f), count) / comb(5, count) for f in failed]
            np.testing.assert_allclose(values["solved"], 1 - miss, atol=1e-12)
            self.assertTrue(np.all((values["attempts"] >= 1) & (values["attempts"] <= multistep.HORIZON)))
            np.testing.assert_allclose(values["first"], correct[:, seq[0]].mean(axis=1), atol=1e-12)

    def test_gae_matches_definition(self):
        rewards, values = [0.0, 0.0, 1.0], [0.2, 0.5, 0.4, 0.0]
        decay = multistep.GAMMA * multistep.GAE_LAMBDA
        deltas = [rewards[t] + multistep.GAMMA * values[t + 1] - values[t] for t in range(3)]
        expected = [sum(decay ** j * deltas[t + j] for j in range(3 - t)) for t in range(3)]
        np.testing.assert_allclose(multistep.gae(rewards, values), expected)
        # λ = 0이면 TD 오차, λ = 1이면 반환 − V
        np.testing.assert_allclose(multistep.gae(rewards, values, 0.0), deltas)
        returns = [multistep.GAMMA ** (2 - t) for t in range(3)]
        np.testing.assert_allclose(multistep.gae(rewards, values, 1.0), np.subtract(returns, values[:3]))

    def test_switch_rate_matches_exact_evaluation(self):
        rng = np.random.default_rng(7)
        correct = (rng.random((30, 4, 5)) < 0.6).astype(float)
        partial = np.where(correct > 0, 1.0, rng.random((30, 4, 5)))
        split, x = {"correct": correct, "partial": partial}, np.ones((30, 1))
        for method, configs in multistep.GRID.items():
            probed = []
            w, _ = multistep.train(method, configs[0], x, correct, partial, 11, 4,
                                   lambda weights: probed.append(multistep.switch_rate(weights, split, x)))
            moves = multistep.evaluate(multistep.greedy(w), split, x)[1]
            self.assertEqual(len(probed), 4, method)
            self.assertAlmostEqual(probed[-1], 1 - np.trace(moves) / moves.sum(), msg=method)
            plain, _ = multistep.train(method, configs[0], x, correct, partial, 11, 4)     # 기록해도 학습은 같다
            for key in plain:
                np.testing.assert_array_equal(plain[key], w[key], method)

    def test_learners_switch_after_a_failure(self):
        # 문제의 절반은 전략 0만, 나머지는 전략 1만 통과한다. 실패한 뒤 전략을 바꿔야만 풀린다.
        correct = np.zeros((40, 4, 5))
        correct[:20, 0], correct[20:, 1] = 1, 1
        split, x = {"correct": correct, "partial": correct.copy()}, np.ones((40, 1))
        self.assertAlmostEqual(multistep.evaluate(lambda i, t, s: 0, split, x)[0]["solved"].mean(), 0.5)
        for method, configs in multistep.GRID.items():
            w, _ = multistep.train(method, configs[0], x, correct, correct, 11)
            self.assertGreater(multistep.evaluate(multistep.greedy(w), split, x)[0]["solved"].mean(), 0.95, method)


    def test_error_feedback_state(self):
        # 실패 피드백 상태: 실패한 응답의 오류 범주가 one-hot으로 상태 끝에 붙는다. 상태를 보지 않는 고정 순서의
        # 기댓값은 오류 범주가 있든 없든 같아야 한다.
        self.assertEqual([multistep.error_kind(e) for e in (None, "AssertionError", "TypeError", "Error",
                                                              "HardTimeout", "InspectionFailure")], [-1, 0, 1, 1, 2, 3])
        errors = np.full((4, 5), 1)
        errors[2] = 3
        episode = multistep.Episode(np.ones(1), np.zeros((4, 5)), np.zeros((4, 5)), np.random.default_rng(0), errors)
        self.assertEqual(episode.state()[-4:].tolist(), [0, 0, 0, 0])
        episode.step(2)
        self.assertEqual(episode.state()[-4:].tolist(), [0, 0, 0, 1])
        rng = np.random.default_rng(8)
        correct = (rng.random((20, 4, 5)) < 0.5).astype(float)
        split, x = {"correct": correct, "partial": correct.copy()}, np.ones((20, 1))
        kinds = np.where(correct > 0, -1, rng.integers(0, 4, size=correct.shape))
        plain = multistep.evaluate(lambda i, t, s: (0, 1, 2)[t], split, x)[0]
        fed = multistep.evaluate(lambda i, t, s: (0, 1, 2)[t], split, x, kinds)[0]
        for key in plain:
            np.testing.assert_allclose(plain[key], fed[key])
        for method, configs in multistep.GRID.items():
            w, _ = multistep.train(method, configs[0], x, correct, correct, 11, 2, errors=kinds)
            table = w["q"] if "q" in w else w["policy"]
            self.assertEqual(table.shape[1], 1 + 4 + 1 + len(multistep.ERROR_KINDS), method)


class Extra(unittest.TestCase):
    def test_label_permutation_stays_within_each_problem(self):
        import extra
        partial = np.random.default_rng(9).random((30, 4, 5))
        shuffled = extra.permute_arms(partial, 3)
        flat = lambda a: np.sort(a.reshape(len(a), -1), axis=1)
        np.testing.assert_array_equal(flat(partial), flat(shuffled))
        self.assertFalse(np.array_equal(partial, shuffled))
        np.testing.assert_array_equal(shuffled, extra.permute_arms(partial, 3))      # 같은 번호면 같은 결과

    def test_draft_features_and_excluded_sample(self):
        import extra
        code = "import datetime\n\ndef f(x):\n    if not isinstance(x, int):\n        raise ValueError\n    return x\n"
        names, values = extra.draft_features(code, 30)
        row = dict(zip(names, values))
        self.assertEqual(row["parsed"], 1.0)
        self.assertEqual(row["imports_datetime"], 1.0)
        self.assertAlmostEqual(row["log1p_raise"], np.log1p(1))
        self.assertAlmostEqual(row["log1p_isinstance"], np.log1p(1))
        self.assertEqual(dict(zip(*extra.draft_features("def f(:", 3)))["parsed"], 0.0)
        part = {"id": ["a"], "group": ["a"], "topic": ["t"], "complexity": [1],
                "partial": np.arange(20.0).reshape(1, 4, 5), "correct": np.zeros((1, 4, 5)), "tokens": np.ones((1, 4, 5))}
        kept = extra.without_draft(part)
        np.testing.assert_array_equal(kept["partial"], part["partial"][:, :, 1:])
        self.assertEqual(kept["correct"].shape, (1, 4, 4))

    def test_probe_state_is_kept_out_of_the_rewards(self):
        import bottleneck
        rng = np.random.default_rng(4)
        data = {s: {"id": [f"{s}{i}" for i in range(6)], "group": [f"{s}{i}" for i in range(6)],
                    "raw": {"F1": np.hstack([np.ones((6, 1)), rng.normal(size=(6, 2))])},
                    "partial": rng.random((6, 4, 5)), "correct": rng.integers(0, 2, (6, 4, 5)).astype(float),
                    "tokens": np.ones((6, 4, 5))} for s in ("train", "val", "test")}
        env = bottleneck.probe_env(data)
        for s in ("train", "val", "test"):
            np.testing.assert_array_equal(env[s]["probe"], data[s]["partial"][:, :, 0])
            np.testing.assert_array_equal(env[s]["partial"], data[s]["partial"][:, :, 1:])
            self.assertEqual(env[s]["x"]["P"].shape, (6, 5))                   # 절편 + 전략 4개
            np.testing.assert_array_equal(env[s]["x"]["P"][:, 0], 1.0)

    def test_training_subsets_keep_whole_groups(self):
        import bottleneck
        groups = [f"g{i // 2}" for i in range(40)]                              # 묶음마다 문제 2개
        subsets = bottleneck.subsets(groups, seed=1)
        self.assertEqual(len(subsets), 1 + len(bottleneck.FRACTIONS) * bottleneck.SUBSETS)
        self.assertEqual(len(subsets[0][2]), 40)
        for fraction, _, rows in subsets[1:]:
            kept = {groups[i] for i in rows}
            self.assertEqual(len(kept), round(fraction * 20))
            self.assertEqual(len(rows), 2 * len(kept))                          # 묶음은 통째로 들어가거나 빠짐
        self.assertEqual([r.tolist() for *_, r in subsets], [r.tolist() for *_, r in bottleneck.subsets(groups, seed=1)])

    def test_scaled_critic_step_keeps_the_critic_bounded(self):
        import supplement
        rng = np.random.default_rng(2)
        # F3처럼 특징 60개, 노름이 큰 문제가 섞인 경우: 0.03 × ‖s‖²가 2를 넘는다
        x = np.hstack([np.ones((150, 1)), 1.5 * rng.normal(size=(150, 59))])
        partial = rng.random((150, 4, 5))
        grids = supplement.critic_grids(["F1", "F3"], {"F1": 7, "F3": 60})
        size = lambda cfg: float(np.abs(learn.train("ActorCritic", cfg, x, partial, 11)[0]["value"]).max())
        original = next(c for c in grids["original"] if c["features"] == "F3")
        scaled = next(c for c in grids["scaled"] if c["features"] == "F3")
        self.assertAlmostEqual(scaled["value_lr"], 0.03 * 7 / 60)
        self.assertEqual([c for c in grids["scaled"] if c["features"] == "F1"],
                         [c for c in grids["original"] if c["features"] == "F1"])  # F1은 본실험과 같음
        self.assertGreater(size(original), 10.0)
        self.assertLess(size(scaled), 2.0)

    def test_defensive_code_counts(self):
        import ablation
        code = "def f(x):\n    if not isinstance(x, int) or isinstance(x, bool):\n        raise TypeError\n    return x\n"
        self.assertEqual(ablation.defensive(code), (1, 2))
        self.assertEqual(ablation.defensive("def f(x):\n    return x\n"), (0, 0))
        self.assertIsNone(ablation.defensive("def f(:"))


class Diagnostics(unittest.TestCase):
    def test_light_run_keeps_the_primary_result(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d)
            full = learn.run(cache, tasks, d / "full")["primary"]
            light = learn.run(cache, tasks, d / "light", light=True)["primary"]
            self.assertEqual(full, light)

    def test_failure_categories(self):
        code = 'def f(x):\n    if not isinstance(x, str):\n        raise ValueError("Input must be a string.")\n    return x\n'
        failed = lambda error, message: {"error_type": error, "test_details": [
            {"passed": False, "error_message": message}]}
        self.assertEqual(diagnose.categorize(failed("Error", "Test execution error: Input must be a string."), code),
                         "self_raised_validation")
        self.assertEqual(diagnose.categorize(failed("AssertionError", "Assertion failed: f(1) == 1"), code),
                         "wrong_output")
        self.assertEqual(diagnose.categorize(failed("Error", "Test execution error: Execution timed out"), code),
                         "timeout_or_resource")
        self.assertEqual(diagnose.categorize(failed("KeyError", "'k'"), code), "other_error")

    def test_nonlinear_models_fit_what_ridge_cannot(self):
        # 두 특징의 부호가 같을 때만 1인 목표: 선형 모델은 못 맞추고 RBF 커널 ridge와 k-NN은 맞춘다.
        rng = np.random.default_rng(1)
        x = np.hstack([np.ones((300, 1)), rng.normal(size=(300, 2))])
        y = (x[:, 1] * x[:, 2] > 0).astype(float)[:, None]
        error = lambda predict: float(np.mean((predict(x[:200], y[:200], x[200:]) - y[200:]) ** 2))
        self.assertGreater(error(diagnose.ridge(1.0)), 0.2)
        self.assertLess(error(diagnose.kernel_ridge(0.1)), 0.12)
        self.assertLess(error(diagnose.nearest(5)), 0.12)

    def test_nearest_neighbours_break_ties_by_order(self):
        # 거리가 같은 이웃이 많아도 학습 데이터의 앞쪽부터 고른다 (정렬 알고리즘과 무관).
        xtr = np.hstack([np.ones((6, 1)), np.zeros((6, 1))])
        ytr = np.arange(6, dtype=float)[:, None]
        np.testing.assert_allclose(diagnose.nearest(2)(xtr, ytr, xtr[:1]), [[0.5]])

    def test_crossfit_oracle_sees_no_gain_in_pure_noise(self):
        rng = np.random.default_rng(5)
        correct = (rng.random((4000, 4, 5)) < 0.7).astype(float)        # 모든 전략이 같은 경우
        decomposition, _, summary = diagnose.signal_vs_noise(correct, list(ARMS))
        self.assertAlmostEqual(summary["crossfit_oracle"], summary["fixed_default"], delta=0.01)
        self.assertGreater(summary["insample_oracle_on_eval"] - summary["fixed_default"], 0.1)
        self.assertTrue(all(r["reliability"] < 0.1 for r in decomposition))


def repair_problem(rng, p_fresh=0.4, p_fix=0.5):
    """수정 MDP용 합성 문제 하나: 본실험 응답 20개와, 실패한 응답마다 수정본 3개(수정본의 수정본까지)."""
    nodes = {}
    for arm in "ABCD":
        for j in range(5):
            ok = bool(rng.random() < p_fresh)
            nodes[f"{arm}{j}"] = (ok, 1.0 if ok else 0.5, -1 if ok else int(rng.integers(4)))
    for depth in (0, 1):
        for node in [n for n in list(nodes) if n.count(".") == depth and not nodes[n][0]]:
            for c in range(3):
                ok = bool(rng.random() < p_fix)
                nodes[f"{node}.{c}"] = (ok, 1.0 if ok else 0.2, -1 if ok else int(rng.integers(4)))
    return nodes


class Repair(unittest.TestCase):
    def test_swap_replaces_only_b(self):
        import ablation
        main = [{"task_id": "t", "arm": a, "sample": s, "passed": 0, "total": 2, "error_type": "AssertionError",
                 "split": "train", "group": "t", "tokens": 5, "truncated": False, "extract_method": "fence_named"}
                for a in "ABCD" for s in range(2)]
        b2 = [{"task_id": "t", "arm": "B2", "sample": s, "passed": 2, "total": 2, "error_type": None,
               "split": "train", "group": "t", "tokens": 9, "truncated": False, "extract_method": "fence_named"}
              for s in range(2)]
        out = ablation.swapped_rows(main, b2)
        self.assertEqual([r for r in out if r["arm"] != "B"], [r for r in main if r["arm"] != "B"])
        self.assertTrue(all(r["passed"] == 2 and r["tokens"] == 9 for r in out if r["arm"] == "B"))

    def test_grid_hook_with_the_main_grid_changes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            cache, tasks = synthetic(d, n=80)
            default = learn.run(cache, tasks, d / "a", light=True)
            hooked = learn.run(cache, tasks, d / "b", light=True, grid=lambda fs, dims: learn.grids(fs))
            self.assertEqual(default, hooked)

    def test_repair_is_masked_first_and_follows_the_last_submission(self):
        import repair_mdp as rm
        self.assertFalse(rm.valid(0)[rm.REPAIR])
        self.assertEqual(rm.masked_softmax(np.zeros(rm.N_ACTIONS), rm.valid(0))[rm.REPAIR], 0.0)
        nodes = {f"{a}{j}": (False, 0.0, 0) for a in "ABCD" for j in range(5)}
        nodes.update({f"C2.{c}": (c == 1, 1.0, -1) for c in range(3)})       # C2의 수정본만 있다
        nodes.update({f"{n}.{c}": (False, 0.0, 1) for n in nodes if "." not in n and n != "C2" for c in range(3)})
        rng = np.random.default_rng(0)
        for _ in range(20):
            episode = rm.Episode(np.ones(1), nodes, 5, rng)
            episode.unused[2] = [2]                                       # 첫 제출은 반드시 C2
            self.assertEqual(episode.step(2), (0.0, False))
            reward, _ = episode.step(rm.REPAIR)
            self.assertIn(episode.node if reward == 0 else "C2.1", ["C2.0", "C2.1", "C2.2"])

    def test_repair_exact_evaluation_matches_simulation(self):
        import repair_mdp as rm
        rng = np.random.default_rng(3)
        problems, x = [repair_problem(rng) for _ in range(6)], np.ones((6, 1))
        for seq in ((0, rm.REPAIR, rm.REPAIR), (1, 2, rm.REPAIR)):
            exact = rm.evaluate(rm.plan(seq), x, problems, 5)[0]["solved"]
            sim_rng, solved = np.random.default_rng(4), np.zeros(6)
            for i in range(6):
                for _ in range(3000):
                    episode, done = rm.Episode(x[i], problems[i], 5, sim_rng), False
                    while not done:
                        reward, done = episode.step(seq[episode.t])
                    solved[i] += reward / 3000
            np.testing.assert_allclose(solved, exact, atol=0.04)

    def test_repair_table_compares_repair_with_regenerating(self):
        import repair_mdp as rm
        nodes = {f"{a}{j}": (a != "A" or j > 1, 1.0, -1 if a != "A" or j > 1 else 0) for a in "ABCD" for j in range(5)}
        nodes.update({f"A0.{c}": (c == 0, 1.0, 0) for c in range(3)})              # A0의 수정본 3개 중 1개 통과
        nodes.update({f"A1.{c}": (True, 1.0, -1) for c in range(3)})                # A1의 수정본은 모두 통과
        nodes.update({f"A0.{c}.{d}": (False, 0.0, 0) for c in (1, 2) for d in range(3)})
        rows = {(r["level"], r["verdict"]): r for r in rm.repair_table([nodes], 5)}
        first = rows[(1, "all")]
        self.assertEqual(first["parents"], 2)
        self.assertAlmostEqual(first["repair_pass_rate"], (1 / 3 + 1) / 2)
        self.assertAlmostEqual(first["fresh_pass_rate"], 3 / 4)                     # A의 나머지 4개 중 3개 통과
        self.assertEqual(rows[(2, "all")]["parents"], 2)
        self.assertEqual(rows[(2, "all")]["repair_pass_rate"], 0.0)
        self.assertIsNone(rows[(2, "all")]["fresh_pass_rate"])

    def test_verdict_carries_no_test_content(self):
        import inspect
        import repair
        self.assertEqual(list(inspect.signature(repair.verdict).parameters), ["passed", "total", "error_type"])
        self.assertEqual(repair.verdict(1, 3, "AssertionError"),
                         "Your solution failed the hidden tests (1 of 3 passed): a test received a wrong result.")
        self.assertTrue(repair.verdict(0, 2, "TypeError").endswith("a test raised TypeError."))


def planted_executions(tasks_path, informative=True):
    """합성 실행 서명. informative=True면 주제 번호와 같은 전략(최선 전략)의 두 초안만 서로 일치한다."""
    import selfcheck
    rows = []
    for t in selfcheck.read(tasks_path):
        best = int(t["topic"][1]) if informative else -1
        sig = {f"{arm}{s}": [["ok", "same" if a == best else f"{arm}{s}"]] * 3 for a, arm in enumerate(ARMS) for s in (0, 1)}
        rows.append({"task_id": t["task_id"], "split": t["split"], "script_status": "fence", "steps": ["x"] * 3,
                     "signatures": sig})
    return rows


class SelfCheck(unittest.TestCase):
    def test_script_steps(self):
        import selfcheck
        response = ("Calls:\n```python\nimport asyncio\ndef f(x):\n    return 0\nxs = [1]\nf(xs)\n"
                    "await f([])\n```\nand\n```text\nignored\n```")
        steps, status = selfcheck.script_steps(response, "f")
        self.assertEqual(status, "fence")
        self.assertEqual(steps, ["import asyncio", "xs = [1]", "f(xs)", "await f([])"])     # f의 정의는 뺀다
        self.assertEqual(selfcheck.script_steps("f(1)\nf(2)", "f"), (["f(1)", "f(2)"], "raw"))
        self.assertEqual(selfcheck.script_steps("```text\nf(1)\n```", "f"), ([], "no_python_block"))
        self.assertEqual(selfcheck.script_steps("```python\nf(1\n```", "f"), ([], "unparsed"))
        many = "```python\n" + "\n".join(f"f({i})" for i in range(30)) + "\n```"
        self.assertEqual(len(selfcheck.script_steps(many, "f")[0]), selfcheck.MAX_STEPS)

    def test_executor_signatures(self):
        import selfcheck
        steps = ["xs = [3, 1, 2]", "f(xs)", "g = iter(f(xs))", "next(g)", "open('out.txt', 'w').write(str(f([])))"]
        drafts = [["A0", "def f(x):\n    return sorted(x)"],
                  ["A1", "def f(x):\n    return sorted(x)\n\n\n"],                       # 같은 동작, 다른 코드
                  ["B0", "def f(x):\n    print('hi')\n    return sorted(x)"],            # 출력이 다름
                  ["B1", "def f(x):\n    return sorted(x, reverse=bool(x))"],          # 값이 다름
                  ["C0", "def f(x) return"],                                            # 정의 실패
                  ["C1", "import asyncio\nasync def f(x):\n    return sorted(x)"],       # 코루틴은 실행해서 비교
                  ["D0", "def f(x):\n    return sorted(x) if x else [0]"],             # 파일 내용만 다름
                  ["D1", "def f(x):\n    raise ValueError"]]
        out = selfcheck.container_worker(selfcheck.payload_for(steps, drafts))
        hashes = {k: [h for _, h in v] for k, v in out.items()}
        self.assertEqual(hashes["A0"], hashes["A1"])
        self.assertEqual(hashes["A0"][:2], hashes["C1"][:2])
        self.assertEqual([k for k, _ in out["A0"]], ["ok"] * 5)
        self.assertEqual(out["A0"][3], out["A1"][3])                    # 이름에 묶인 반복자는 소비하지 않아 next가 동작
        self.assertNotEqual(hashes["B0"][1], hashes["A0"][1])
        self.assertNotEqual(hashes["B1"][1], hashes["A0"][1])
        self.assertEqual(hashes["D0"][:4], hashes["A0"][:4])
        self.assertNotEqual(hashes["D0"][4], hashes["A0"][4])
        self.assertEqual({k for k, _ in out["C0"]}, {"no_definition"})
        self.assertEqual(out["D1"][1][0], "exception")
        self.assertEqual(out["D1"][0], out["A0"][0])                     # 함수를 부르지 않는 단계는 같음

    def test_agreement_features(self):
        import selfcheck
        sig = {"A0": [["ok", "x"], ["ok", "y"]], "A1": [["ok", "x"], ["ok", "y"]],
               "B0": [["ok", "x"], ["exception", "e"]], "B1": [["ok", "z"], ["ok", "y"]],
               "C0": [["ok", "x"], ["ok", "y"]], "C1": [["ok", "x"], ["ok", "w"]],
               "D0": [["ok", "q"], ["ok", "q"]], "D1": [["ok", "x"], ["ok", "y"]]}
        agree = selfcheck.agreement(sig, list(ARMS))
        self.assertEqual(agree["arms"]["A"]["within"], 1.0)
        self.assertEqual(agree["arms"]["B"]["within"], 0.0)
        self.assertEqual(agree["arms"]["C"]["within"], 0.5)
        self.assertEqual(agree["arms"]["B"]["ok"], 0.75)
        # A0은 B0(1/2), B1(1/2), C0(1), C1(1/2), D0(0), D1(1)과 비교: 평균 7/12. A1도 같다.
        self.assertAlmostEqual(agree["arms"]["A"]["consensus"], 7 / 12)
        self.assertAlmostEqual(agree["drafts"]["A0"], (1 + 3.5) / 7)
        empty = {k: [] for k in sig}
        self.assertIsNone(selfcheck.agreement(empty, list(ARMS)))
        self.assertEqual(selfcheck.sc_vector(empty, list(ARMS)), [1.0, 1.0] + [0.0] * 12)
        self.assertEqual(len(selfcheck.sc_names(list(ARMS))), 14)
        scores, values = np.array([[0.2, 0.9, 0.9], [0.1, 0.0, 0.0]]), np.array([[1.0, 0.0, 1.0], [0.3, 1.0, 1.0]])
        np.testing.assert_allclose(selfcheck.expected_over_ties(scores, values), [0.5, 0.3])

    def test_probe_samples_stay_out_of_the_rewards_and_signal_is_found(self):
        import selfcheck
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cache, tasks = synthetic(directory)
            execs = {r["task_id"]: r for r in planted_executions(tasks)}
            data, arms, _ = learn.load(cache, tasks)
            env = selfcheck.environment(data, arms, execs)
            for s in ("train", "val", "test"):
                np.testing.assert_array_equal(env[s]["partial"], data[s]["partial"][:, :, 2:])
                np.testing.assert_array_equal(env[s]["probe_correct"][:, :2], data[s]["correct"][:, 0, :2])
                self.assertEqual(env[s]["x"]["SC"].shape[1], 14)
            (directory / "executions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in execs.values()))
            meta = selfcheck.analyze(cache, tasks, directory / "executions.jsonl", directory / "out")
            self.assertGreater(meta["primary"]["ci_low"], 0.2)              # 심어 둔 신호를 찾는다
            self.assertIn("SC", next(r for r in csv.DictReader((directory / "out" / "selfcheck.csv").read_text().splitlines())
                                     if r["representative"] == "True" and r["state"] == "SC")["features"])
            self.assertAlmostEqual(meta["sc_rule_success"], meta["uniform_success"])   # consensus가 모두 같으면 무작위

            (directory / "executions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in planted_executions(tasks, informative=False)))
            cache, tasks = synthetic(directory, planted=False, seed=3)
            null = selfcheck.analyze(cache, tasks, directory / "executions.jsonl", directory / "out")
            self.assertLess(null["primary"]["ci_low"], 0.0)                 # 정보가 없으면 확신할 이득도 없다
            self.assertEqual(null["significant_vs_rule_bonferroni"], [])


if __name__ == "__main__":
    unittest.main()
