"""실험 결과 파일(work/, work/results/)에서 그림을 만든다 (work/results/figures/).

발표 자료는 저장소의 PPTX가 최종본이다 (published/report/).
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("CODEEVAL_CONFIG", ROOT / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
# 그림 색: 남색(글자), 회청색(보조 글자), 청록(강조)
NAVY, TEAL = "1A2332", "2D8B8B"
INK, MUTED = NAVY, "5B6876"
# 전략 4개 전용 색 (순서 고정). 다른 범주에는 쓰지 않는다
ARM_COLORS = ["#34558f", "#e0623c", "#b0589a", "#d4a017"]
GRAY, GRID, AXIS = "#8f98a3", "#e6eaee", "#c2c8cf"
# 학습 과정 그림에서 방법을 구분하는 색 (전략 색과 겹치지 않게 고름). 대표 정책은 청록
# (OKLab 최소 거리: 정상 시각 16, 색각 이상 시뮬레이션 15 이상). 선 끝 이름은 글자색, 옆의 짧은 선이 색을 나타냄
METHOD_COLORS = {"UCB1": "#f0c419", "EpsilonGreedy": "#56b4e9", "LinUCB": "#2d8b8b", "REINFORCE": "#c98a00",
                 "ActorCritic": "#1a2332", "PPO": "#7b3fb0", "Uniform": "#3a4553"}
# 그림: 강조는 청록, 덜 중요한 것은 회색, 기준(Oracle 등)은 짙은 회색
FOCAL, FOCAL_DEEP, DARK, WARM = "#" + TEAL.lower(), "#1c6464", "#3a4553", "#e0623c"
METHOD_KO = {"UCB1": "UCB1", "EpsilonGreedy": "ε-greedy", "LinUCB": "LinUCB", "REINFORCE": "REINFORCE",
             "ActorCritic": "Actor-Critic", "PPO": "PPO", "Uniform": "무작위 선택",
             "FullInfoRidge": "완전정보 회귀(참고)", "Oracle": "Oracle(상한)", "OfflineIPS": "오프라인 RL",
             "QLearning": "Q-learning", "REINFORCEBaseline": "REINFORCE+baseline",
             "PrunedExpected": "단순 규칙", "UniformExpected": "무작위 선택(기댓값)"}
MULTISTEP = ["QLearning", "REINFORCE", "ActorCritic", "PPO"]      # 다단계 추가 실험의 알고리즘
# 그림에 쓰는 전략 이름 (config.json에는 A~D로 저장)
ARM_KO = {"A": "바로 구현", "B": "경곗값 점검", "C": "단계별 계획", "D": "예시로 검증"}
CONTEXTUAL_KO = ["UCB1", "EpsilonGreedy", "LinUCB", "REINFORCE", "ActorCritic", "PPO"]


# 입출력

def records(path):
    if not path.is_file():
        raise ValueError(f"Required results file is missing: {path}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def arm_ko(arm):
    return ARM_KO.get(arm, arm)


def name_of(method):
    if method.startswith("Fixed"):
        return f"고정: {arm_ko(method[5:])}"
    return METHOD_KO.get(method, method)


def label_color(fill):
    """색을 채운 막대 위에 올릴 글자색. 흰색과 남색 중 대비가 큰 쪽."""
    def lum(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    bg = lum(fill.lstrip("#")) + 0.05
    return "#ffffff" if 1.05 / bg > bg / (lum(INK) + 0.05) else "#" + INK


# 그림

CJK_FONT_FILES = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def plot_setup():
    """matplotlib(Agg) 설정. 한글 글꼴을 등록하고, 없는 글리프는 DejaVu Sans로 대체한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for path in CJK_FONT_FILES:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
    names = {f.name for f in font_manager.fontManager.ttflist}
    korean = next((n for n in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "NanumGothic",
                               "AppleGothic") if n in names), None)
    plt.rcParams.update({"font.family": ([korean] if korean else []) + ["DejaVu Sans"], "font.size": 10,
                         "axes.unicode_minus": False, "axes.edgecolor": AXIS,
                         "axes.labelcolor": "#" + MUTED, "xtick.color": "#" + MUTED, "ytick.color": "#" + MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "legend.frameon": False})
    return plt


DECK_FONT = 11.5        # 슬라이드에 1:1로 들어가는 그림의 글자 크기


def font_scale(plt, size):
    plt.rcParams.update({"font.size": size, "axes.titlesize": size + 1, "axes.labelsize": size,
                         "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size - 1})


def figures(results, metrics, summary, sweep, learning, arm_stats, decisions, offline, figdir):
    plt = plot_setup()
    from matplotlib.ticker import PercentFormatter

    figdir.mkdir(parents=True, exist_ok=True)
    arms = metrics["arms"]
    base = metrics["primary"]["baseline"]
    rep = metrics["primary"]["method"]
    comp = (offline or {}).get("test_comparison")
    out = {}
    D = DECK_FONT
    font_scale(plt, D)

    def save(fig, name):
        path = figdir / name
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        out[name.split(".")[0]] = path

    # 평균 정답률이 가장 낮은 전략 (전체 문제 기준). 정책별 선택 비율 그림에서 따로 표시한다
    pooled = defaultdict(lambda: [0.0, 0])
    for r in arm_stats:
        pooled[r["arm"]][0] += float(r["expected_success"]) * int(r["n"])
        pooled[r["arm"]][1] += int(r["n"])
    worst = min(arms, key=lambda a: pooled[a][0] / pooled[a][1])

    # 1. 하이퍼파라미터: 방법마다 작은 그림 하나. x = 탐색한 값, y = 검증 기대 정답률, 오차막대 = 시드 간 표준편차.
    #    특징 세트는 점 모양, 선택된 설정은 청록, 점선 = 기준선(검증 최고 고정 전략)의 검증 정답률
    knob = {"UCB1": None, "EpsilonGreedy": "epsilon", "LinUCB": "alpha", "REINFORCE": "lr", "ActorCritic": "lr",
            "PPO": "clip"}
    knob_label = {"UCB1": "탐색 상수 c = 2 고정", "EpsilonGreedy": "탐색 확률 ε", "LinUCB": "신뢰 폭 α",
                  "REINFORCE": "학습률 η", "ActorCritic": "학습률 η (η_V = 0.03)", "PPO": "clip (η = 0.04)"}
    fsets = sorted({r["features"] for r in sweep if r["features"].startswith("F")})
    chosen = metrics["selected"]
    shapes = ["o", "s", "^", "D"]
    fixed_val = (metrics.get("locked_before_test") or {}).get("fixed_validation", {}).get(base)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.7), sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, CONTEXTUAL_KO):
        rows = [r for r in sweep if r["method"] == m]
        key = knob[m]
        values = sorted({json.loads(r["setting"]).get(key) for r in rows}) if key else [None]
        for r in rows:
            cfg, f = json.loads(r["setting"]), r["features"]
            j = fsets.index(f) if f in fsets else 0
            x = (values.index(cfg.get(key)) if key else 0) + ((j - (len(fsets) - 1) / 2) * 0.2 if f in fsets else 0)
            picked = cfg == chosen.get(m)
            ax.errorbar(x, float(r["val_success_rate"]), yerr=float(r["val_seed_sd"]), fmt=shapes[j],
                        ms=8.5 if picked else 6, color=FOCAL if picked else GRAY, mec="white", mew=0.8,
                        elinewidth=1.3, zorder=4 if picked else 3)
        if fixed_val is not None:
            ax.axhline(fixed_val, color=DARK, ls="--", lw=1, zorder=1)
        ax.set_xticks(range(len(values)), ["—" if v is None else f"{v:g}" for v in values])
        ax.set_xlim(-0.7, len(values) - 0.3)
        ax.set_title(METHOD_KO[m], pad=3)
        ax.set_xlabel(knob_label[m], fontsize=D - 1.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=shapes[j], ls="", color=GRAY, ms=7, label=f"특징 {f}") for j, f in enumerate(fsets)]
    handles += [Line2D([], [], marker="o", ls="", color=FOCAL, ms=8, label="선택된 설정"),
                Line2D([], [], color=DARK, ls="--", lw=1, label="기준선(검증)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=D - 1.5, columnspacing=0.9,
               handletextpad=0.3)
    axes[0][0].set_ylabel("검증 기대 정답률")
    axes[1][0].set_ylabel("검증 기대 정답률")
    save(fig, "hyperparameters.png")

    # 2. 학습 과정 (평가 분할은 쓰지 않음): 왼쪽 = 학습 중 누적 pseudo-regret, 오른쪽 = 에포크별 검증 기대 정답률.
    #    선 = 시드 평균, 띠 = 시드 최소~최대, 선 끝에 방법 이름
    regret_path = results / "training_regret.csv"
    if regret_path.is_file() and learning and "val_success" in learning[0]:
        regret = records(regret_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.7), layout="constrained")

        def end_labels(ax, ends, fmt):
            """선 끝의 이름이 겹치지 않게 세로 위치를 벌린다."""
            lo, hi = ax.get_ylim()
            step = (hi - lo) * 0.075
            placed = []
            for m, y in sorted(ends, key=lambda e: e[1]):
                y_ = max(y, placed[-1] + step) if placed else y
                placed.append(y_)
                ax.plot([1.01, 1.04], [y_, y_], transform=ax.get_yaxis_transform(), color=METHOD_COLORS[m], lw=3,
                        ls="--" if m == "Uniform" else "-", clip_on=False, solid_capstyle="butt")
                ax.annotate(fmt(m), (1.05, y_), xycoords=("axes fraction", "data"), va="center", fontsize=D - 1.5,
                            color="#" + INK, fontweight="bold" if m == rep else "normal", annotation_clip=False)
        ends = []
        for m in CONTEXTUAL_KO:
            runs = defaultdict(dict)
            for r in regret:
                if r["method"] == m:
                    runs[int(r["step"])][r["seed"]] = float(r["cum_regret"])
            xs = sorted(runs)
            vals = np.array([[runs[x][sd] for sd in sorted(runs[x])] for x in xs])
            ax1.fill_between(xs, vals.min(axis=1), vals.max(axis=1), color=METHOD_COLORS[m], alpha=0.1, lw=0)
            ax1.plot(xs, vals.mean(axis=1), color=METHOD_COLORS[m], lw=2.4 if m == rep else 1.6, zorder=3)
            ends.append((m, vals.mean(axis=1)[-1]))
        uni_runs = defaultdict(list)
        for r in regret:
            uni_runs[int(r["step"])].append(float(r["cum_regret_uniform"]))
        xs = sorted(uni_runs)
        ax1.plot(xs, [np.mean(uni_runs[x]) for x in xs], color=DARK, ls="--", lw=1.2, zorder=2)
        ax1.axhline(0, color=AXIS, lw=1, zorder=1)
        ends.append(("Uniform", np.mean(uni_runs[xs[-1]])))
        comparator = regret[0]["comparator"]
        ax1.set_xlabel(f"학습 step (학습 문제 {metrics['split_counts']['train']}개 × {metrics['epochs']}에포크)")
        ax1.set_ylabel("누적 regret (부분 점수 합)")
        ax1.set_title(f"학습 중 누적 regret: 학습 분할 최선 고정 전략('{arm_ko(comparator[5:])}') 대비", fontsize=D)
        ax1.grid(color=GRID, lw=0.8)
        ax1.set_axisbelow(True)
        end_labels(ax1, ends, lambda m: "무작위 선택" if m == "Uniform" else METHOD_KO[m])
        curve = defaultdict(lambda: defaultdict(list))
        for r in learning:
            curve[r["method"]][int(r["epoch"])].append(float(r["val_success"]))
        ends = []
        for m in CONTEXTUAL_KO:
            xs = sorted(curve[m])
            vals = np.array([curve[m][x] for x in xs])
            ax2.fill_between(xs, vals.min(axis=1), vals.max(axis=1), color=METHOD_COLORS[m], alpha=0.1, lw=0)
            ax2.plot(xs, vals.mean(axis=1), marker="o", ms=4, color=METHOD_COLORS[m], lw=2.4 if m == rep else 1.6,
                     zorder=3)
            ends.append((m, vals.mean(axis=1)[-1]))
        if fixed_val is not None:
            ax2.axhline(fixed_val, color=DARK, ls="--", lw=1.2, zorder=2)
            ax2.annotate(f"기준선 {fixed_val * 100:.1f}%", (0.01, fixed_val), xycoords=("axes fraction", "data"),
                         xytext=(0, 3), textcoords="offset points", fontsize=D - 1.5, color="#" + MUTED)
        ax2.set_xticks(sorted({x for m in curve for x in curve[m]}))
        ax2.set_xlabel("학습 에포크")
        ax2.set_ylabel("검증 기대 정답률")
        ax2.set_title(f"에포크마다 탐색 없는 정책의 검증 정답률 ({metrics['split_counts']['val']}문제)", fontsize=D)
        ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax2.grid(color=GRID, lw=0.8)
        ax2.set_axisbelow(True)
        end_labels(ax2, ends, lambda m: METHOD_KO[m])
        save(fig, "learning_curve.png")

    # 3. 정책별 평가 정답률과 95% CI. 고정 전략과 무작위 선택 / 학습 정책 / Oracle 세 묶음으로 나눈다
    uni = metrics.get("uniform_expected")
    entries = []
    for r in summary:
        if r["method"] == "FullInfoRidge" or (r["method"] == "Uniform" and uni):
            continue
        group = 2 if r["method"] == "Oracle" else 0 if (r["kind"] == "fixed" or r["method"] == "Uniform") else 1
        entries.append({"method": r["method"], "group": group, "mid": float(r["success_rate"]),
                        "lo": float(r["ci_low"]), "hi": float(r["ci_high"]),
                        "sig": r["method"] != base and float(r["diff_ci_low"]) > 0})
    if uni:
        entries.append({"method": "UniformExpected", "group": 0, "mid": uni["success_rate"], "lo": uni["ci_low"],
                        "hi": uni["ci_high"], "sig": uni["diff_ci_low"] > 0})
    rule = metrics.get("pruned_expected")
    if rule:                                 # 검증 최하위 전략을 뺀 무작위 선택 (기댓값, 결과를 본 뒤 추가)
        entries.append({"method": "PrunedExpected", "group": 0, "mid": rule["success_rate"], "lo": rule["ci_low"],
                        "hi": rule["ci_high"], "sig": rule["diff_ci_low"] > 0})
    if comp:
        entries.append({"method": "OfflineIPS", "group": 1, "mid": comp["success"], "lo": comp["ci_low"],
                        "hi": comp["ci_high"], "sig": comp["differences"][base]["ci_low"] > 0})
    entries.sort(key=lambda e: e["group"])
    ys = []
    for i, e in enumerate(entries):
        ys.append((ys[-1] + (1.6 if e["group"] != entries[i - 1]["group"] else 1.0)) if i else 0.0)
    fig, ax = plt.subplots(figsize=(7.3, 0.27 * (ys[-1] + 1) + 0.8), layout="constrained")
    for e, y in zip(entries, ys):
        color = DARK if e["method"] == "Oracle" else FOCAL if e["sig"] else GRAY
        ax.hlines(y, e["lo"], e["hi"], color=color, lw=2)
        ax.plot(e["mid"], y, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
        ax.text(e["hi"] + 0.006, y, f"{e['mid'] * 100:.1f}%", va="center", color="#" + INK)
    ax.axvline(float(next(r["success_rate"] for r in summary if r["method"] == base)), color=GRAY, ls="--", lw=1)
    row_name = lambda m: ({"UniformExpected": "무작위 선택 (기댓값)", "PrunedExpected": "단순 규칙 (기댓값)"}.get(m)
                          or name_of(m)) \
        + (" (대표)" if m == rep else "") + (" (기준선)" if m == base else "")
    ax.set_yticks(ys, [row_name(e["method"]) for e in entries])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("평가 기대 정답률 (선 = 95% 신뢰구간)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    save(fig, "test_success.png")

    # 4. 정책별로 고른 전략의 비율 (평가 분할, 전체 시드). 무작위 선택은 기댓값으로 그린다
    by = {r["method"]: r for r in summary}
    mix = [("무작위 선택 (기댓값)", [1 / len(arms)] * len(arms))]
    rule = metrics.get("pruned_expected")
    if rule:
        dropped = rule["excluded"][len("Fixed"):]
        mix.append(("단순 규칙 (기댓값)", [0.0 if a == dropped else 1 / (len(arms) - 1) for a in arms]))
    mix += [(name_of(m), [float(by[m][f"rate_{a}"]) for a in arms]) for m in CONTEXTUAL_KO
            if m in by and by[m].get(f"rate_{arms[0]}") not in (None, "")]
    if comp and comp.get("arm_rates"):
        mix.append((name_of("OfflineIPS"), [comp["arm_rates"][a] for a in arms]))
    fig, ax = plt.subplots(figsize=(7.3, 0.44 * len(mix) + 1.3), layout="constrained")
    left = np.zeros(len(mix))
    for j, a in enumerate(arms):
        share = np.array([row[1][j] for row in mix])
        ax.barh(range(len(mix)), share, left=left, color=ARM_COLORS[j], edgecolor="white", linewidth=2,
                label=arm_ko(a), height=0.72)
        for i, v in enumerate(share):
            if v >= 0.07:
                ax.text(left[i] + v / 2, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=D - 1,
                        color=label_color(ARM_COLORS[j]))
        left += share
    w = arms.index(worst)                    # 가장 낮은 전략의 비율은 막대 오른쪽에 따로 적는다
    ax.text(1.02, -0.9, arm_ko(worst), fontsize=D - 1.5, color="#" + MUTED, va="center")
    for i, row in enumerate(mix):
        ax.text(1.02, i, f"{row[1][w] * 100:.0f}%", va="center", fontweight="bold")
    ax.set_yticks(range(len(mix)), [row[0] for row in mix])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("평가 문제에서 고른 전략의 비율 (시드 5개)")
    ax.legend(ncol=len(arms), loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.0,
              handlelength=1.2)
    save(fig, "policy_mix.png")
    return out


def analysis_figures(results, metrics, figdir, replication=None, split_seed=None):
    """사후 분석(resplit, diagnose, multistep, bottleneck, ablation)과 클래스형 추가 실험 그림."""
    plt = plot_setup()
    from matplotlib.ticker import PercentFormatter

    out = {}
    font_scale(plt, DECK_FONT)

    def save(fig, name):
        fig.savefig(figdir / name, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        out[name.split(".")[0]] = figdir / name

    def forest(ax, rows, keys, labels, highlight, fmt="{:+.1f}%p", size=None):
        for i, (r, lab) in enumerate(zip(rows, labels)):
            mid, lo, hi = (float(r[k]) for k in keys)
            color = FOCAL if lab in highlight else GRAY
            ax.hlines(i, lo, hi, color=color, lw=2)
            ax.plot(mid, i, "o", ms=7, color=color, mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.004, i, fmt.format(round(mid * 100, 1) + 0.0), va="center", fontsize=size or 8)
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(rows)), labels, fontsize=size or 8.5)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color=GRID, lw=0.8)

    resplit = load_json(results / "resplit_summary.json")
    if resplit:
        rows = records(results / "resplit.csv")
        # 슬라이드용: 분할마다 대표 정책 − 비교 대상. 가장 낮은·높은 고정 전략은 전체 문제 기준으로 정한다
        stats = records(results / "arm_stats.csv")
        pooled = {a: sum(float(r["expected_success"]) * int(r["n"]) for r in stats if r["arm"] == a)
                  / sum(int(r["n"]) for r in stats if r["arm"] == a) for a in metrics["arms"]}
        worst, top = min(pooled, key=pooled.get), max(pooled, key=pooled.get)
        prim = metrics["primary"]
        main = {r["reference"]: float(r["difference"]) for r in records(results / "pairwise.csv")
                if r["method"] == prim["method"]}
        refs = [(f"Fixed{worst}", f"'{arm_ko(worst)}' 고정\n(평균이 가장 낮은 전략)"),
                ("UniformExpected", "무작위 선택\n(기댓값)"),
                ("PrunedExpected", "단순 규칙 (기댓값)\n(검증 최하위 전략 제외)"),
                ("baseline", "기준선\n(검증으로 고른 고정 전략)"),
                (f"Fixed{top}", f"'{arm_ko(top)}' 고정\n(평균이 가장 높은 전략)")]
        refs = [(ref, lab) for ref, lab in refs if ref == "baseline" or f"test_{ref}" in rows[0]]
        jitter = np.random.default_rng(0)
        fig, ax = plt.subplots(figsize=(12.2, 0.8 * len(refs) + 0.05), layout="constrained")
        for i, (ref, _) in enumerate(refs):
            vals = np.array([float(r["difference"]) if ref == "baseline"
                             else float(r[f"test_{r['representative']}"]) - float(r[f"test_{ref}"]) for r in rows])
            ax.scatter(vals, i + jitter.uniform(-0.2, 0.2, len(vals)), s=13, color=GRAY, alpha=0.45, lw=0,
                       label="분할 하나" if i == 0 else None)
            ax.plot(vals.mean(), i, "D", ms=9, color=DARK, mec="white", mew=1.2, zorder=3,
                    label="분할 200개의 평균" if i == 0 else None)
            ax.plot(prim["difference"] if ref == "baseline" else main[ref], i, "o", ms=11, mfc="none",
                    mec=FOCAL_DEEP, mew=2.2, zorder=4, label=f"본실험 분할 (seed {split_seed})" if i == 0 else None)
            ax.text(1.01, i, f"평균 {vals.mean() * 100:+.1f}%p\n{int((vals > 0).sum())}/{len(vals)} 분할에서 양수",
                    transform=ax.get_yaxis_transform(), va="center", color="#" + INK)
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(refs)), [label for _, label in refs])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("대표 정책 − 비교 대상, 평가 기대 정답률 차이")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), frameon=False, borderaxespad=0.2)
        save(fig, "resplit_rep.png")

    diag = load_json(results / "diagnostics.json")
    if diag:
        cf = diag["crossfit_oracle"]
        cv = max(diag["feature_cv"], key=lambda r: r["policy_success"])
        items = [("특징 → 전략, 완전정보 학습\n(10겹 교차검증, 설정 9개 중 최고)", cv["difference"],
                  (cv["diff_ci_low"], cv["diff_ci_high"]), GRAY),
                 ("교차 Oracle\n(샘플 3개로 고르고 나머지 2개로 채점)",
                  cf["crossfit_oracle_default_on_ties"] - cf["fixed_default"], None, FOCAL),
                 ("표본 내 Oracle\n(같은 샘플로 고르고 채점)",
                  cf["insample_oracle_on_eval"] - cf["fixed_default"], None, DARK)]
        fig, ax = plt.subplots(figsize=(7.3, 3.5), layout="constrained")
        for i, (lab, v, ci, color) in enumerate(items):
            if ci:
                ax.hlines(i, ci[0], ci[1], color=color, lw=2)
            else:
                ax.hlines(i, 0, v, color=color, lw=2)
            ax.plot(v, i, "o", ms=9, color=color, mec="white", mew=1.5, zorder=3)
            ax.text(max(v, ci[1] if ci else v) + 0.003, i, f"{v * 100:+.1f}%p", va="center")
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(items)), [x[0] for x in items])
        ax.invert_yaxis()
        ax.set_xlim(-0.035, cf["insample_oracle_on_eval"] - cf["fixed_default"] + 0.03)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel(f"최선 고정 전략 대비 이득, {diag['n_problems']}문제 전체\n(교차검증 행: 95% CI)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        save(fig, "signal_noise.png")

    multi = load_json(results / "multistep.json")
    if multi:                                # 다단계 추가 실험: 실패 뒤 반복과 교체, 같은 전략 반복 대비 차이
        by = {r["method"]: r for r in records(results / "multistep.csv")}
        after = multi["after_failure_all_problems"]
        again = [r["repeat"] for r in after]
        other = [float(np.mean(list(r["switch"].values()))) for r in after]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.05), gridspec_kw={"width_ratios": [1, 1.1]},
                                       layout="constrained")
        pos = np.arange(len(after))
        for offset, values, color, text in ((-0.2, again, GRAY, "같은 전략으로 다시 제출"),
                                            (0.2, other, DARK, "다른 전략으로 교체 (세 전략 평균)")):
            bars = ax1.bar(pos + offset, values, 0.38, color=color, edgecolor="white", linewidth=2, label=text)
            for b, v in zip(bars, values):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v * 100:.0f}%", ha="center", color="#" + INK)
        ax1.set_xticks(pos, [arm_ko(multi["arms"][r["first"]]) for r in after])
        ax1.set_ylim(0, max(again + other) + 0.2)
        ax1.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax1.set_title("첫 제출이 실패한 뒤 다음 제출이 통과할 확률")
        ax1.set_xlabel("첫 제출에 쓴 전략")
        ax1.legend(loc="upper left", ncol=2, fontsize=DECK_FONT - 1.5, columnspacing=1.2, handlelength=1.2)
        ax1.grid(axis="y", color=GRID, lw=0.8)
        ax1.set_axisbelow(True)
        order = [multi["baseline_sequence"], "Uniform", *MULTISTEP]
        rows = [by[m] for m in order]
        labels = ["고정 순서 (검증으로 선택)", "무작위 선택 (기댓값)", *(METHOD_KO[m] for m in MULTISTEP)]
        forest(ax2, rows, ("diff_vs_repeat", "diff_vs_repeat_ci_low", "diff_vs_repeat_ci_high"), labels,
               {lab for lab, r in zip(labels, rows) if float(r["diff_vs_repeat_ci_low"]) > 0}, size=DECK_FONT)
        ax2.set_title(f"{multi['horizon']}번 안에 해결한 비율: 같은 전략 반복과의 차이")
        ax2.set_xlabel(f"'{arm_ko(multi['baseline_repeat'][len('Repeat'):])}'만 반복할 때 대비 "
                       f"(평가 {rows[0]['n']}문제, 선 = 95% 신뢰구간)")
        save(fig, "multistep.png")

    size = records(results / "training_size.csv") if (results / "training_size.csv").is_file() else []
    if size:                                 # 결과를 본 뒤 추가: 학습 문제 수와 상태 정보 (bottleneck.py)
        fig, ax = plt.subplots(figsize=(7.3, 3.7), layout="constrained")
        stateful = [m for m in CONTEXTUAL_KO if m != "UCB1"]
        for state, color, text in (("F", GRAY, "지문 특징 (본실험 상태)"),
                                    ("probe", FOCAL, "정답 정보가 섞인 상태\n(응답 0번의 점수, 진단용)")):
            rows = [r for r in size if r["state"] == state and r["method"] in stateful]
            xs, mids, los, his = [], [], [], []
            for f in sorted({float(r["fraction"]) for r in rows}):
                by_subset = defaultdict(list)
                for r in rows:
                    if float(r["fraction"]) == f:
                        by_subset[int(r["subset"])].append(float(r["test_diff_vs_rule"]))
                vals = [np.mean(v) for v in by_subset.values()]          # 알고리즘 5종 평균, 부분집합마다
                xs.append(np.mean([int(r["n_problems"]) for r in rows if float(r["fraction"]) == f]))
                mids.append(np.mean(vals))
                los.append(np.quantile(vals, 0.025))
                his.append(np.quantile(vals, 0.975))
            ax.fill_between(xs, los, his, color=color, alpha=0.18, lw=0)
            ax.plot(xs, mids, "o-", color=color, lw=2.2, ms=7, mec="white", mew=1.2)
            ax.text(xs[-1] + 4, mids[-1], text, va="center", color="#" + INK)
        ax.axhline(0, color="#" + INK, lw=1)
        ax.text(xs[0], 0.002, "단순 규칙", va="bottom", color="#" + MUTED)
        ax.set_xlim(xs[0] - 8, xs[-1] + 75)
        ax.set_xticks(xs, [f"{x:.0f}" for x in xs])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("학습 문제 수 (100% 미만은 부분집합 20개 평균, 띠 = 2.5–97.5%)")
        ax.set_ylabel("단순 규칙 대비 평가 정답률\n(상태를 쓰는 알고리즘 5종 평균)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        save(fig, "bottleneck.png")

    sc_csv = results / "selfcheck.csv"
    if sc_csv.is_file():                     # 결과를 본 뒤 설계, 입력 생성 전에 고정: 실행 일치도 상태 (selfcheck.py)
        sc_rows = records(sc_csv)
        series = [("실행 일치도 상태 (테스트 없이 계산)", "SC", FOCAL),
                  ("응답 0·1번의 점수 (진단용, 테스트 사용)", "P2", GRAY)]
        fig, ax = plt.subplots(figsize=(7.3, 3.9), layout="constrained")
        for j, (text, state, color) in enumerate(series):
            by = {r["method"]: r for r in sc_rows if r["state"] == state}
            for i, m in enumerate(CONTEXTUAL_KO):
                r, y = by[m], i + (j - 0.5) * 0.36
                mid, lo, hi = (float(r[k]) for k in ("diff_vs_rule", "diff_vs_rule_ci_low", "diff_vs_rule_ci_high"))
                ax.hlines(y, lo, hi, color=color, lw=2)
                ax.plot(mid, y, "o", ms=7.5, color=color, mfc=color if lo > 0 else "white", mew=2, zorder=3,
                        label=text if i == 0 else None)
                ax.text(hi + 0.002, y, f"{mid * 100:+.1f}%p", va="center", fontsize=DECK_FONT - 1.5)
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(CONTEXTUAL_KO)), [METHOD_KO[m] for m in CONTEXTUAL_KO])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("단순 규칙(검증 최하위 전략 제외, 기댓값) 대비 평가 정답률 차이\n"
                      "(응답 2~4번 기준, 선 = 95% CI, 속이 찬 점 = 0보다 유의, 보정 전)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, borderaxespad=0.2)
        save(fig, "selfcheck.png")

    ablation = records(results / "ablation_b2.csv") if (results / "ablation_b2.csv").is_file() else []
    if ablation:                             # 결과를 본 뒤 추가: '경곗값 점검'에 한 문장을 더한 B2 (ablation.py)
        meta_ = load_json(results / "ablation_b2.json")
        rows = {r["arm"]: r for r in ablation if r["subset"] == "all"}
        order = [a for a in ("A", "B", "B2", "C", "D") if a in rows]
        color = {**{a: c for a, c in zip(("A", "B", "C", "D"), ARM_COLORS)}, "B2": ARM_COLORS[1]}
        label_ = lambda a: "경곗값 점검\n+ 한 문장" if a == "B2" else arm_ko(a)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.3), gridspec_kw={"width_ratios": [1.25, 1]},
                                       layout="constrained")
        for i, a in enumerate(order):
            v = float(rows[a]["success_rate"])
            ax1.plot(v, i, "o", ms=11, color=color[a], mfc="white" if a == "B2" else color[a], mew=2.5)
            ax1.text(v + 0.003, i, f" {v * 100:.1f}%", va="center")
        ax1.set_yticks(range(len(order)), [label_(a) for a in order])
        ax1.invert_yaxis()
        ax1.set_xlim(0.75, 0.86)
        ax1.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax1.set_xlabel(f"전략별 기대 정답률 (전체 {rows[order[0]]['n']}문제, 응답 5개 평균)")
        ax1.grid(axis="x", color=GRID, lw=0.8)
        ax1.set_axisbelow(True)
        share = [meta_["defensive_code"][a]["with_raise"] for a in order]
        bars = ax2.bar(range(len(order)), share, color=[color[a] for a in order], width=0.6, edgecolor="white",
                       linewidth=2)
        bars[order.index("B2")].set_facecolor("white")
        bars[order.index("B2")].set_edgecolor(color["B2"])
        bars[order.index("B2")].set_hatch("///")
        for b, v in zip(bars, share):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v * 100:.0f}%", ha="center")
        ax2.set_xticks(range(len(order)), [label_(a) for a in order], fontsize=DECK_FONT - 2)
        ax2.set_ylim(0, 0.85)
        ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax2.set_title("코드에 raise가 들어간 응답 비율")
        ax2.grid(axis="y", color=GRID, lw=0.8)
        ax2.set_axisbelow(True)
        save(fig, "ablation_b2.png")

    swap_csv = results / "b2_swap" / "pairwise.csv"
    if swap_csv.is_file():                   # 결과를 본 뒤 추가: B 대신 B2를 쓰는 세계에서 본실험 절차를 다시 한 결과
        worlds = [("본실험 (원래 '경곗값 점검')", records(results / "pairwise.csv"), GRAY),
                  ("고친 지시문으로 바꾼 세계", records(swap_csv), FOCAL)]
        fig, ax = plt.subplots(figsize=(7.3, 3.9), layout="constrained")
        for j, (text, rows, color) in enumerate(worlds):
            by = {r["method"]: r for r in rows if r["reference"] == "UniformExpected"}
            for i, m in enumerate(CONTEXTUAL_KO):
                r, y = by[m], i + (j - 0.5) * 0.36
                mid, lo, hi = float(r["difference"]), float(r["ci_low"]), float(r["ci_high"])
                filled = lo > 0
                ax.hlines(y, lo, hi, color=color, lw=2)
                ax.plot(mid, y, "o", ms=7.5, color=color, mfc=color if filled else "white", mew=2, zorder=3,
                        label=text if i == 0 else None)
                ax.text(hi + 0.002, y, f"{mid * 100:+.1f}%p", va="center", fontsize=DECK_FONT - 1.5)
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(CONTEXTUAL_KO)), [METHOD_KO[m] for m in CONTEXTUAL_KO])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("무작위 선택(기댓값) 대비 평가 정답률 차이\n(선 = 95% CI, 속이 찬 점 = 0보다 유의, 보정 전)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
        save(fig, "b2_swap.png")

    repair = load_json(results / "repair_mdp.json")
    if repair:                               # 결과를 본 뒤 설계하고 생성 전에 고정한 수정 MDP (repair_mdp.py)
        rates = {(r["level"], r["verdict"]): r for r in repair["repair_pass_rates"]}
        cats = [c for c in ("all", "wrong_output", "exception", "timeout_or_resource", "required_construct_missing")
                if (1, c) in rates]
        cat_ko = {"all": "전체", "wrong_output": "오답", "exception": "예외", "timeout_or_resource": "시간·메모리\n초과",
                  "required_construct_missing": "필수 구성\n누락"}
        fig, ax = plt.subplots(figsize=(7.3, 3.7), layout="constrained")
        pos = np.arange(len(cats))
        series = [("같은 전략으로 새로 생성", [rates[(1, c)]["fresh_pass_rate"] for c in cats], GRAY),
                  ("판정을 보고 수정", [rates[(1, c)]["repair_pass_rate"] for c in cats], FOCAL)]
        for j, (text, vals, color) in enumerate(series):
            bars = ax.bar(pos + (j - 0.5) * 0.38, vals, 0.36, color=color, edgecolor="white", linewidth=2, label=text)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v * 100:.0f}%", ha="center",
                        fontsize=DECK_FONT - 1)
        ax.set_xticks(pos, [f"{cat_ko[c]}\n({rates[(1, c)]['parents']}개)" for c in cats])
        ax.set_ylim(0, min(1.0, max(r["repair_pass_rate"] for r in rates.values()) + 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("다음 제출이 통과할 확률")
        ax.set_xlabel("첫 응답이 실패한 판정 (전체 문제의 실패 응답 수)")
        ax.legend(loc="upper left", ncol=2, frameon=False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        save(fig, "repair_env.png")

        rows = {r["method"]: r for r in records(results / "repair_mdp.csv")}
        refs = repair["references"]
        plan_ko = lambda name: " → ".join("수정" if c == "R" else arm_ko(c) for c in name)
        label = {m: f"{METHOD_KO[m]} (학습)" for m in MULTISTEP}
        for key, text in reversed([(refs["best_plan"], f"최선 고정 계획\n({plan_ko(refs['best_plan'][4:])})"),
                                   (refs["repeat"], f"같은 전략 반복 ({arm_ko(refs['repeat'][6])})"),
                                   (refs["always_repair"], f"항상 수정 ({plan_ko(refs['always_repair'][4:])})"),
                                   (refs["hand_rule"], "손 규칙 (시간 초과면 재생성)"),
                                   ("Uniform", "무작위 (기댓값)")]):
            label[key] = text                # 같은 계획이 두 이름에 걸리면 앞의 이름을 쓴다
        order = [m for m in [refs["best_plan"], refs["repeat"], refs["always_repair"], refs["hand_rule"], "Uniform",
                             *MULTISTEP] if m in rows]
        order = list(dict.fromkeys(order))
        rep_m = repair["representative"]
        fig, ax = plt.subplots(figsize=(7.3, 0.42 * len(order) + 1.0), layout="constrained")
        for i, m in enumerate(order):
            r = rows[m]
            mid = float(r["diff_vs_best_plan"])
            lo, hi = float(r["diff_vs_best_plan_ci_low"]), float(r["diff_vs_best_plan_ci_high"])
            color = FOCAL if m == rep_m else (DARK if m in MULTISTEP else GRAY)
            if m != refs["best_plan"]:
                ax.hlines(i, lo, hi, color=color, lw=2)
            ax.plot(mid, i, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
            ax.text(max(hi, mid) + 0.004, i, f"{mid * 100:+.1f}%p  (해결 {float(r['solved_rate']) * 100:.1f}%)",
                    va="center", fontsize=DECK_FONT - 1.5)
        ax.axvline(0, color="#" + INK, lw=1)
        ax.set_yticks(range(len(order)), [label.get(m, m) for m in order], fontsize=DECK_FONT - 1)
        ax.invert_yaxis()
        ax.set_xlim(right=ax.get_xlim()[1] + 0.05)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("최선 고정 계획 대비 3번 안에 푼 비율의 차이 (선 = 95% CI)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        save(fig, "repair_result.png")

    if replication:                          # 클래스형 추가 실험의 기준선 대비 차이
        _, rep_metrics, rep_summary = replication[-1]
        base = rep_metrics["primary"]["baseline"]
        by = {r["method"]: r for r in rep_summary}
        rows = [by[m] for m in CONTEXTUAL_KO if m in by]
        labels = [METHOD_KO[r["method"]] for r in rows]
        fig, ax = plt.subplots(figsize=(7.3, 3.7), layout="constrained")
        forest(ax, rows, ("diff_vs_baseline", "diff_ci_low", "diff_ci_high"), labels,
               {lab for lab, r in zip(labels, rows) if float(r["diff_ci_low"]) > 0}, size=DECK_FONT)
        ax.set_xlabel(f"{name_of(base)} 대비 정답률 차이 (평가 {rep_metrics['split_counts']['test']}문제, "
                      "선 = 95% 신뢰구간)")
        save(fig, "replication.png")
    return out


def highlight_figure(panels, figdir):
    """학습 정책과 참고선의 차이. (제목, 비교 행, 참고선)마다 패널 하나."""
    plt = plot_setup()
    from matplotlib.ticker import PercentFormatter
    learners = CONTEXTUAL_KO
    font_scale(plt, DECK_FONT)
    fig, axes = plt.subplots(1, len(panels), figsize=(12.2, 3.3), sharex=True, sharey=True, layout="constrained")
    for k, (ax, (title, pairwise, ref)) in enumerate(zip(np.atleast_1d(axes), panels)):
        rows = [next(r for r in pairwise if r["method"] == m and r["reference"] == ref) for m in learners]
        for i, r in enumerate(rows):
            mid, lo, hi = (float(r[k_]) for k_ in ("difference", "ci_low", "ci_high"))
            color = FOCAL if lo > 0 else WARM if hi < 0 else GRAY
            ax.hlines(i, lo, hi, color=color, lw=2.2)
            ax.plot(mid, i, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
            ax.text(hi + 0.004, i, f"{round(mid * 100, 1) + 0.0:+.1f}%p", va="center")
        ax.axvline(0, color="#" + INK, lw=1)
        if k == 0:
            ax.set_yticks(range(len(rows)), [METHOD_KO[m] for m in learners])
            ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(title, fontsize=DECK_FONT)
        ax.set_xlabel("정답률 차이 (선 = 95% CI)")
    path = figdir / "highlights.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path

def make_figures(args):
    work = args.work.resolve()
    results = work / "results"
    metrics = load_json(results / "metrics.json")
    if metrics is None:
        raise ValueError(f"missing {results / 'metrics.json'}")
    summary, sweep, learning, decisions = (records(results / f"{n}.csv")
                                           for n in ("summary", "sweep", "learning_curve", "decisions"))
    arm_stats = records(results / "arm_stats.csv")
    offline = load_json(results / "offline_ips.json")
    figdir = results / "figures"
    figures(results, metrics, summary, sweep, learning, arm_stats, decisions, offline, figdir)
    replication = None
    rep_work = args.replication
    if rep_work is None and (ROOT / "work_class" / "results" / "metrics.json").is_file() \
            and (ROOT / "work_class").resolve() != work:
        rep_work = ROOT / "work_class"
    if rep_work is not None:
        rep_work = Path(rep_work).resolve()
        rep_metrics = load_json(rep_work / "results" / "metrics.json")
        rep_summary = records(rep_work / "results" / "summary.csv")
        replication = [("함수형", metrics, summary), ("클래스형", rep_metrics, rep_summary)]
    analysis_figures(results, metrics, figdir, replication, CONFIG["split"]["seed"])

    # 주 비교 요약 그림: 미리 정한 기준선, 결과를 본 뒤 추가한 단순 규칙, 무작위 선택(기댓값)
    pair_main = records(results / "pairwise.csv")
    base = metrics["primary"]["baseline"]
    uni_ref = "UniformExpected" if metrics.get("uniform_expected") else "Uniform"
    panels = [(f"주 비교: 기준선({name_of(base)}) 대비", pair_main, base)]
    if metrics.get("pruned_expected"):
        panels.append(("단순 규칙 대비 (결과를 본 뒤 추가)", pair_main, "PrunedExpected"))
    panels.append(("참고: 무작위 선택(기댓값) 대비, 보정 전", pair_main, uni_ref))
    highlight_figure(panels, figdir)
    print(figdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--replication", type=Path,
                        help="work directory of the replication run (default: work_class if it has results)")
    args = parser.parse_args()
    try:
        make_figures(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f"Figures could not load a complete recorded experiment: {error}\n")


if __name__ == "__main__":
    main()
