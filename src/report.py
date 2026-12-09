"""실험 결과 파일에서 그림과 발표 자료(PPTX, PDF)를 만든다.

슬라이드의 수치는 모두 work/와 work/results/에서 읽는다. 토의나 한계처럼 해석이 필요한 글은
report_notes.json에서 읽는다.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("CODEEVAL_CONFIG", ROOT / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
LINKS = {
    "paper": "https://aclanthology.org/2025.findings-ijcnlp.52/",
    "data": "https://doi.org/10.5281/zenodo.17495202",
    "grader": "https://github.com/dannybrahman/runcodeeval",
    "model": "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct",
    "linucb": "https://arxiv.org/abs/1003.0146",
    "ppo": "https://arxiv.org/abs/1707.06347",
}
# 슬라이드 색: 남색, 청록, 연청록, 크림
FONT = "Malgun Gothic"
NAVY, TEAL, SEAFOAM, CREAM = "1A2332", "2D8B8B", "A8DADC", "F1FAEE"
INK, MUTED, ACCENT = NAVY, "5B6876", "1F7A7A"     # ACCENT는 글자에 쓰므로 청록을 조금 어둡게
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
# 발표용 전략 이름 (config.json에는 A–D로 저장)
ARM_KO = {"A": "바로 구현", "B": "경곗값 점검", "C": "단계별 계획", "D": "예시로 검증"}
ARM_DESC = {"A": "설명 없이 코드만 작성",
            "B": "경곗값과 예외 상황을 먼저 정리한 뒤 구현",
            "C": "번호 매긴 계획을 먼저 적은 뒤 구현",
            "D": "예시 호출과 기대 결과를 먼저 적은 뒤 구현"}
SETTING_KO = {"epsilon": "ε", "alpha": "α", "lr": "η", "value_lr": "η_V", "clip": "clip", "features": "특징",
              "lambda": "λ", "ridge": "λ", "c": "c", "batch": "배치", "epochs": "에포크", "baseline_lr": "η_b"}
CONTEXTUAL_KO = ["UCB1", "EpsilonGreedy", "LinUCB", "REINFORCE", "ActorCritic", "PPO"]


# ---------- 입출력

def records(path):
    if not path.is_file():
        raise ValueError(f"Required results file is missing: {path}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def pct(value, places=1):
    return f"{float(value) * 100:.{places}f}%"


def pp(value, places=1):
    v = round(float(value) * 100, places) + 0.0          # + 0.0: -0.0을 0.0으로
    return f"{v:+.{places}f}%p"


def arm_ko(arm):
    return ARM_KO.get(arm, arm)


def name_of(method):
    if method.startswith("Fixed"):
        return f"고정: {arm_ko(method[5:])}"
    return METHOD_KO.get(method, method)


CODA = {"QLearning", "ActorCritic", "UCB1", "REINFORCEBaseline"}         # 읽을 때 받침으로 끝나는 이름 (Q-러닝, 크리틱, 원)


def josa(method, pair):
    """이름 뒤에 붙는 조사: pair = ("이", "가")처럼 (받침 있을 때, 없을 때)."""
    return name_of(method) + pair[0 if method in CODA else 1]


def setting_text(raw, only=None):
    cfg = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    order = ["features", "c", "epsilon", "alpha", "lr", "baseline_lr", "value_lr", "clip", "batch", "lambda", "ridge",
             "epochs"]
    keys = sorted(cfg, key=lambda k: (order.index(k) if k in order else len(order), k))
    value = lambda v: f"{v:.2g}" if isinstance(v, float) and v < 0.01 else v
    if only is not None:                     # 발표용: 특징 세트와 탐색한 값만
        parts = [str(cfg["features"])] if "features" in cfg else []
        return ", ".join(parts + [f"{SETTING_KO.get(k, k)}={value(cfg[k])}" for k in keys if k in only]) or "—"
    return ", ".join(f"{SETTING_KO.get(k, k)}={value(cfg[k])}" for k in keys) or "—"


def label_color(fill):
    """색을 채운 막대 위에 올릴 글자색. 흰색과 남색 중 대비가 큰 쪽."""
    def lum(c):
        v = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    bg = lum(fill.lstrip("#")) + 0.05
    return "#ffffff" if 1.05 / bg > bg / (lum(INK) + 0.05) else "#" + INK


# ---------- 그림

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


# ---------- 슬라이드
# 디자인 체계: 글자 크기·간격·색은 아래 값만 쓴다 (13.33 × 7.5 in 슬라이드 기준).

SLIDE_W, SLIDE_H = 13.333, 7.5
MX = 0.6                                     # 좌우 여백
CW = SLIDE_W - 2 * MX                        # 본문 폭
TOP, BOTTOM = 1.9, 6.55                      # 본문 영역의 위·아래
GAP = 0.3                                    # 블록 사이 간격
RADIUS = 0.08                                # 상자 모서리 반지름
LINE = 1.3                                   # 줄 높이 (글자 크기의 배수)
SIZE = {"kicker": 13, "title": 26, "lead": 20, "body": 18, "small": 16, "table": 14, "note": 12.5}
TINT, DARK_TILE, ON_DARK = CREAM, "25374B", SEAFOAM
MONO = "Courier New"


NO_LINE_START = {"→", "=", "÷", "×", "≥", "≤", "/"}     # 줄 첫머리에 두지 않는 기호
TOKEN = re.compile(r"[^ \[]*\[[^\]]*\][^ ]*|[^ ]+")         # 대괄호 구간([+0.6, +4.4])은 한 덩어리로 둔다
KEEP = ("policy gradient", "contextual bandit", "95% CI")   # 중간에서 줄을 바꾸지 않는 말
NB = "\u00a0"


@lru_cache(maxsize=None)
def glyph_font(bold):
    try:
        from PIL import ImageFont
        return ImageFont.truetype(CJK_FONT_FILES[1 if bold else 0], 200)
    except (ImportError, OSError):
        return None


@lru_cache(maxsize=None)
def char_em(ch, bold=False, mono=False):
    """글자 폭(em). 영문·숫자는 PC의 글꼴에 따라 폭이 달라서 10% 넉넉하게 잡는다."""
    wide = ord(ch) >= 0x1100
    if mono:
        return 1.0 if wide else 0.6
    font = glyph_font(bold)
    if font is None:
        return 1.0 if wide else 0.3 if ch == " " else 0.6
    em = font.getlength(ch) / 200
    return em if wide else em * 1.1


def text_width(text, size, bold=False, mono=False):
    return sum(char_em(c, bold, mono) for c in text) * size / 72


def wrap(text, size, width, bold=False, mono=False):
    """문단별로 단어 단위로 나눈 줄 목록.

    줄바꿈을 프로그램에 맡기면 PowerPoint는 단어 단위, LibreOffice는 글자 단위로 끊어서 PPTX와 PDF가 달라진다.
    그래서 여기서 나눈 줄을 그대로 줄바꿈으로 넣는다.
    """
    limit = max(width - 0.05, 0.1)
    measure = lambda s: text_width(s.replace(NB, " "), size, bold, mono)

    def fill(tokens, limit, indent=""):
        lines, cur = [], ""
        for tok in tokens:
            cand = f"{cur} {tok}" if cur else indent + tok
            if cur and measure(cand) > limit:
                lines.append(cur)
                cand = indent + ("    " if mono else "") + tok
            while measure(cand) > limit and len(cand) > 1:      # 한 단어가 줄보다 길면 글자 단위로 자름
                cut = max([i for i in range(1, len(cand)) if measure(cand[:i]) <= limit] or [1])
                soft = max((i + 1 for i in range(cut) if cand[i] in "/-_" and i + 1 >= cut * 0.6), default=cut)
                lines.append(cand[:soft])
                cand = cand[soft:]
            cur = cand
        return lines + [cur] if cur or not lines else lines

    out = []
    for para in str(text).split("\n"):
        indent = para[:len(para) - len(para.lstrip(" "))] if mono else ""
        if not mono:
            for phrase in KEEP:
                para = para.replace(phrase, phrase.replace(" ", NB))
            para = re.sub(r"'[^']{1,14}'", lambda m: m.group(0).replace(" ", NB), para)     # '바로 구현' 같은 이름
        tokens, glue = [], False
        for tok in TOKEN.findall(para):
            if tokens and (tok in NO_LINE_START or glue):
                tokens[-1] += NB + tok
            else:
                tokens.append(tok)
            glue = tok == "→" and len(tokens[-1]) < 16      # '0.84 → 0.89'는 한 줄에 둔다
        lines = fill(tokens, limit, indent)
        if not mono and len(lines) > 1 and measure(lines[-1]) < 0.2 * limit:
            # 마지막 줄에 짧은 말만 남으면 폭을 조금 줄여 다시 나눈다
            for f in (0.96, 0.92, 0.88, 0.84, 0.8, 0.76, 0.72):
                again = fill(tokens, limit * f)
                if len(again) != len(lines):
                    break
                if measure(again[-1]) >= 0.2 * limit:
                    lines = again
                    break
        out.append([line.replace(NB, " ") for line in lines])
    return out


def line_count(text, size, width, bold=False, mono=False):
    return sum(len(lines) for lines in wrap(text, size, width, bold, mono))


def text_height(text, size, width, **kw):
    return line_count(text, size, width, **kw) * size * LINE / 72


def plain(shape):
    """테마가 도형에 주는 기본 효과(그림자, 테두리)를 뺀다."""
    from pptx.oxml.ns import qn
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    shape.shadow.inherit = False
    shape.line.fill.background()
    return shape


def add_lines(paragraph, lines, size, bold, font, color):
    """한 문단에 줄들을 줄바꿈으로 이어 넣고, 만든 run들을 돌려준다."""
    from pptx.dml.color import RGBColor
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Pt
    runs = []
    for j, line in enumerate(lines):
        if j:
            paragraph.add_line_break()
            rpr = OxmlElement("a:rPr")
            rpr.set("sz", str(int(size * 100)))
            paragraph._p[-1].insert(0, rpr)
        run = paragraph.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.name = font
        run.font.color.rgb = RGBColor.from_string(color)
        ea = OxmlElement("a:ea")
        ea.set("typeface", FONT)
        run._r.get_or_add_rPr().append(ea)
        runs.append(run)
    return runs


class Deck:
    def __init__(self):
        from pptx import Presentation
        from pptx.util import Inches
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
        self.issues = []
        self.keys = {}               # 슬라이드 id → 이름 (순서를 바꿀 때 씀)
        self.pages = {}              # 슬라이드 id → 쪽 번호 글상자
        self.current = ""

    def issue(self, message):
        self.issues.append(f"slide '{self.current}': {message}")

    def reorder(self, keys):
        """만든 순서와 다른 발표 순서로 슬라이드를 놓고 쪽 번호를 다시 매긴다. 모든 슬라이드가 한 번씩 있어야 한다."""
        ids = self.prs.slides._sldIdLst
        by_key = {self.keys[int(el.get("id"))]: el for el in ids}
        missing, unknown = set(by_key) - set(keys), [k for k in keys if k not in by_key]
        if missing or unknown or len(keys) != len(set(keys)):
            raise ValueError(f"slide order mismatch: missing {sorted(missing)}, unknown {unknown}")
        for el in list(ids):
            ids.remove(el)
        for k in keys:
            ids.append(by_key[k])
        for page, slide in enumerate(self.prs.slides, 1):
            box = self.pages.get(slide.slide_id)
            if box is not None:
                box.text_frame.paragraphs[0].runs[0].text = str(page)

    def text(self, slide, x, y, w, h, text, size=SIZE["body"], color=INK, bold=False, link=None, font=FONT,
             align="left", bullet=False, anchor="top", spacing=LINE, number=False):
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.oxml.xmlchemy import OxmlElement
        from pptx.util import Inches, Pt
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE if anchor == "middle" else MSO_ANCHOR.TOP
        for side in ("left", "right", "top", "bottom"):
            setattr(frame, f"margin_{side}", 0)
        indent = (0.34 if number else 0.26) if bullet or number else 0
        for i, lines in enumerate(wrap(text, size, w - indent, bold, font == MONO)):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.line_spacing = Pt(size * spacing)
            p.space_after = Pt(size * 0.35) if bullet or number else Pt(0)
            if indent:
                ppr = p._p.get_or_add_pPr()
                ppr.set("marL", str(int(Inches(indent))))
                ppr.set("indent", str(-int(Inches(indent))))
                mark = OxmlElement("a:buAutoNum" if number else "a:buChar")
                mark.set(*(("type", "arabicPeriod") if number else ("char", "•")))
                ppr.append(mark)
            for run in add_lines(p, lines, size, bold, font, color):
                if link and i == 0:
                    run.hyperlink.address = link
        return box

    def new(self, kicker, title, source="", notes="", dark=False, key=None):
        """슬라이드 틀: 위에 구역 이름과 제목, 아래에 출처와 쪽 번호. key는 발표 순서를 정할 때 쓰는 이름."""
        from pptx.dml.color import RGBColor
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.current = key or title or kicker
        if self.current in self.keys.values():
            raise ValueError(f"duplicate slide key {self.current}")
        self.keys[slide.slide_id] = self.current
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(NAVY if dark else "FFFFFF")
        page = len(self.prs.slides)
        if kicker:
            self.text(slide, MX, 0.45, CW, 0.3, kicker, SIZE["kicker"], SEAFOAM if dark else ACCENT, True)
        if title:
            if line_count(title, SIZE["title"], CW, bold=True) > 2:
                self.issue("제목이 두 줄을 넘음")
            self.text(slide, MX, 0.76, CW, 0.9, title, SIZE["title"], CREAM if dark else INK, True, spacing=1.2)
        if source:
            if line_count(source, SIZE["note"], CW - 1.0) > 1:
                self.issue("출처가 한 줄을 넘음")
            self.text(slide, MX, 6.8, CW - 1.0, 0.25, source, SIZE["note"], ON_DARK if dark else MUTED)
        if page > 1:
            self.pages[slide.slide_id] = self.text(slide, SLIDE_W - MX - 0.8, 6.8, 0.8, 0.25, str(page), SIZE["note"],
                                                   ON_DARK if dark else MUTED, align="right")
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def box(self, slide, x, y, w, h, fill=TINT):
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Inches
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = RADIUS / min(w, h)
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill)
        return plain(shape)

    def dot(self, slide, x, y, d, color):
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Inches
        shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(color)
        plain(shape)

    def rows(self, slide, entries, y=TOP, bottom=BOTTOM, head_w=1.9, size=SIZE["body"], x=MX, w=CW, max_gap=0.5):
        """소제목과 본문이 나란한 줄들. 남는 높이는 줄 사이에 고르게 나눈다."""
        heights = [text_height(body, size, w - head_w) for _, body in entries]
        spare = bottom - y - sum(heights)
        if spare < -0.02:
            self.issue(f"rows가 {-spare:.2f}in 넘침")
        gap = min(max_gap, max(0.0, spare) / max(1, len(entries) - 1))
        for (head, body), h in zip(entries, heights):
            self.text(slide, x, y, head_w - 0.2, h, head, size, ACCENT, True)
            self.text(slide, x + head_w, y, w - head_w, h, body, size)
            y += h + gap
        return y - gap

    def stack(self, slide, blocks, x, w, y=TOP, bottom=BOTTOM, size=SIZE["small"], gap=0.34, color=INK,
              head_color=ACCENT):
        """(소제목, 본문) 블록을 위에서 아래로 쌓는다."""
        for head, body in blocks:
            if head:
                h = text_height(head, size, w, bold=True)
                self.text(slide, x, y, w, h, head, size, head_color, True)
                y += h + 0.05
            h = text_height(body, size, w)
            self.text(slide, x, y, w, h, body, size, color)
            y += h + gap
        if y - gap > bottom + 0.02:
            self.issue(f"stack이 {y - gap - bottom:.2f}in 넘침")
        return y - gap

    def columns(self, slide, blocks, y=TOP, cols=2, size=SIZE["small"], gap=0.45, space=0.7):
        """(소제목, 본문) 블록을 여러 단으로 나눠 놓는다. 한 줄이 너무 길어지지 않게 하려는 것."""
        w = (CW - space * (cols - 1)) / cols
        per = -(-len(blocks) // cols)
        for c in range(cols):
            self.stack(slide, blocks[c * per:(c + 1) * per], MX + c * (w + space), w, y=y, size=size, gap=gap)
        return w

    def bullets(self, slide, items, x, y, w, size=SIZE["small"], color=INK, bottom=BOTTOM):
        h = sum(text_height(t, size, w - 0.26) + size * 0.35 / 72 for t in items)
        if y + h > bottom + 0.1:
            self.issue(f"bullets가 {y + h - bottom:.2f}in 넘침")
        self.text(slide, x, y, w, h, "\n".join(items), size, color, bullet=True)
        return y + h

    def stats(self, slide, tiles, y, h=1.3, dark=False):
        """큰 숫자와 설명이 든 타일을 한 줄로 놓는다."""
        w = (CW - GAP * (len(tiles) - 1)) / len(tiles)
        for i, (value, label) in enumerate(tiles):
            x = MX + i * (w + GAP)
            self.box(slide, x, y, w, h, DARK_TILE if dark else TINT)
            self.text(slide, x + 0.25, y + 0.14, w - 0.5, 0.55, value, 30, CREAM if dark else ACCENT, True)
            if line_count(label, 13, w - 0.5) * 13 * LINE / 72 > h - 0.8:
                self.issue("타일 설명이 넘침")
            self.text(slide, x + 0.25, y + 0.14 + 30 * LINE / 72 + 0.03, w - 0.5, h - 0.8, label, 13,
                      ON_DARK if dark else MUTED)

    def flow(self, slide, labels, y=TOP, h=1.1, highlight=None, big=False):
        """상자와 화살표로 처리 흐름을 그린다. 라벨의 첫 줄은 굵게, 둘째 줄은 작게."""
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Inches
        gap = 0.34
        w = (CW - gap * (len(labels) - 1)) / len(labels)
        for i, label in enumerate(labels):
            x = MX + i * (w + gap)
            on = i == highlight
            self.box(slide, x, y, w, h, NAVY if on else TINT)
            head, _, sub = label.partition("\n")
            head_size = 24 if big else SIZE["small"]
            hh = text_height(head, head_size, w - 0.2, bold=True)
            sh = text_height(sub, SIZE["note"], w - 0.2) if sub else 0
            if hh + sh > h - 0.1:
                self.issue("flow 상자의 글이 넘침")
            top = y + (h - hh - sh) / 2
            self.text(slide, x + 0.1, top, w - 0.2, hh, head, head_size, CREAM if on else INK, True,
                      align="center")
            if sub:
                self.text(slide, x + 0.1, top + hh, w - 0.2, sh, sub, SIZE["note"], ON_DARK if on else MUTED,
                          align="center")
            if i < len(labels) - 1:
                arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.07), Inches(y + h / 2 - 0.11),
                                               Inches(gap - 0.14), Inches(0.22))
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = RGBColor.from_string("93A1AD")
                plain(arrow)

    def picture(self, slide, path, x, y, w, h, alt="", center=False):
        from PIL import Image
        from pptx.util import Inches
        with Image.open(path) as im:
            pw, ph = im.size
        width = min(w, h * pw / ph, pw / 200 * 1.03)        # 원래 크기(200dpi)보다 키우지 않음
        height = width * ph / pw
        pic = slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2 if center else x), Inches(y),
                                       width=Inches(width))
        if alt:
            pic._element.nvPicPr.cNvPr.set("descr", alt)
        return width, height

    def figure(self, slide, path, blocks, fig_w=7.3, alt="", size=SIZE["small"], gap=0.34):
        """왼쪽에 그림, 오른쪽에 해석."""
        width, _ = self.picture(slide, path, MX, TOP, fig_w, BOTTOM - TOP, alt)
        x = MX + width + 0.45
        self.stack(slide, blocks, x, SLIDE_W - MX - x, size=size, gap=gap)

    def figure_wide(self, slide, path, blocks, max_h=3.4, alt=""):
        """슬라이드 폭에 맞춘 넓은 그림. 아래에 설명을 여러 단으로 놓는다."""
        _, height = self.picture(slide, path, MX, TOP, CW, max_h, alt, center=True)
        top = TOP + height + 0.22
        col = (CW - GAP * (len(blocks) - 1)) / max(1, len(blocks))
        for i, block in enumerate(blocks):
            self.stack(slide, [block], MX + i * (col + GAP), col, y=top, size=SIZE["table"], gap=0)

    def table(self, slide, headers, rows, widths, top=TOP, size=SIZE["table"], highlight=None, left=MX, numeric=None):
        from pptx.dml.color import RGBColor
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
        data = [headers] + rows
        heights = [max(size * 2.25 / 72, max(text_height(v, size, w - 0.24, bold=i == 0 or (highlight is not None and i - 1 in highlight))
                                           for v, w in zip(items, widths)) + 0.16)
                   for i, items in enumerate(data)]
        if top + sum(heights) > BOTTOM + 0.02:
            self.issue(f"표가 {top + sum(heights) - BOTTOM:.2f}in 넘침")
        shape = slide.shapes.add_table(len(data), len(headers), Inches(left), Inches(top), Inches(sum(widths)),
                                       Inches(sum(heights)))
        table = shape.table
        for j, w in enumerate(widths):
            table.columns[j].width = Inches(w)
        for i, items in enumerate(data):
            table.rows[i].height = Inches(heights[i])
            for j, value in enumerate(items):
                cell = table.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.12)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                strong = highlight is not None and i - 1 in highlight
                cell.fill.fore_color.rgb = RGBColor.from_string(
                    NAVY if i == 0 else "D9EEEE" if strong else ("FFFFFF" if i % 2 else TINT))
                p = cell.text_frame.paragraphs[0]
                right = j > 0 if numeric is None else j in numeric
                p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
                p.line_spacing = Pt(size * LINE)
                strong_text = i == 0 or strong
                lines = [l for para in wrap(value, size, widths[j] - 0.24, strong_text) for l in para]
                add_lines(p, lines, size, strong_text, FONT, CREAM if i == 0 else INK)
        return top + sum(heights)


def win_loss_cases(work, metrics, decisions, tasks):
    """대표 정책이 기준선보다 가장 크게 이긴 평가 문제와 가장 크게 진 평가 문제.

    차이 = (시드마다 고른 전략의 기대 정답률 평균) − (기준선의 기대 정답률). 기대 정답률은 응답 5개로 계산한다.
    보여 줄 전략은 시드 5개 중 가장 많이 고른 것이고, 코드는 진 쪽의 실패한 첫 응답이다.
    """
    rep, base = metrics["primary"]["method"], metrics["primary"]["baseline"][5:]
    picks = defaultdict(list)
    for r in decisions:
        if r["method"] == rep:
            picks[r["task_id"]].append(r["arm"])
    rewards = defaultdict(lambda: defaultdict(list))
    for r in records(work / "rewards.jsonl"):
        rewards[r["task_id"]][r["arm"]].append(r)
    rate = lambda tid, a: float(np.mean([x["passed"] == x["total"] for x in rewards[tid][a]]))
    gains = sorted((float(np.mean([rate(tid, a) for a in arms])) - rate(tid, base), tid) for tid, arms in picks.items())
    gens = {(r["task_id"], r["arm"], r["sample"]): r["code"] for r in records(work / "generations.jsonl")}
    lookup = {t["task_id"]: t for t in tasks}
    out = {}
    for kind, (gain, tid) in (("win", gains[-1]), ("loss", gains[0])):
        if (gain > 0) != (kind == "win"):
            continue
        arm, votes = Counter(picks[tid]).most_common(1)[0]
        loser = base if kind == "win" else arm
        rs = sorted(rewards[tid][loser], key=lambda x: x["sample"])
        failed = next((x for x in rs if x["passed"] != x["total"]), rs[0])
        passes = lambda a: sum(x["passed"] == x["total"] for x in rewards[tid][a])
        out[kind] = {"task_id": tid, "topic": lookup[tid]["topic"], "problem": lookup[tid]["problem"], "gain": gain,
                     "arm": arm, "votes": votes, "seeds": len(picks[tid]), "base": base, "loser": loser,
                     "pass_arm": passes(arm), "pass_base": passes(base), "samples": len(rewards[tid][arm]),
                     "code_fail": gens.get((tid, loser, failed["sample"]), "")}
    return out


PDF_FONT_DIR = ROOT / "vendor" / "fonts"      # NotoSansKR-*.otf를 여기 두면 PDF에 그 글꼴을 쓴다


def export_pdf(binary, pptx, pdf):
    """PPTX를 PDF로 바꾼다. LibreOffice가 한글과 영문 사이에 넣는 자동 간격은 ODP를 거치면서 끈다.

    맑은 고딕이 없는 서버에서는 다른 글꼴로 대체되므로 PDF의 글꼴을 직접 정한다. vendor/fonts에 Noto Sans KR이
    있으면 그것을, 없으면 시스템의 Noto Sans CJK를 쓴다. 두 글꼴은 글자 모양과 폭이 같다.
    """
    local = any(PDF_FONT_DIR.glob("NotoSansKR-*.otf"))
    pdf_font = "Noto Sans KR" if local else "Noto Sans CJK KR" if any(Path(f).is_file() for f in CJK_FONT_FILES) \
        else None
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        env = dict(os.environ)
        if local:
            conf = tmp / "fonts.conf"
            conf.write_text('<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n'
                            '<include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
                            f'<dir>{PDF_FONT_DIR}</dir>\n<cachedir>{tmp / "fontcache"}</cachedir>\n</fontconfig>\n',
                            encoding="utf-8")
            env["FONTCONFIG_FILE"] = str(conf)

        def convert(fmt, source):
            subprocess.run([binary, "-env:UserInstallation=" + (tmp / "profile").as_uri(), "--headless",
                            "--convert-to", fmt, "--outdir", str(tmp), str(source)], check=True, timeout=300,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)

        convert("odp", pptx)
        clean = tmp / "clean.odp"
        with zipfile.ZipFile(tmp / (pptx.stem + ".odp")) as src, zipfile.ZipFile(clean, "w") as dst:
            for item in src.infolist():
                data = src.read(item.filename)
                if item.filename == "styles.xml":
                    data = data.replace(b'style:text-autospace="ideograph-alpha"', b'style:text-autospace="none"')
                if pdf_font and item.filename in ("styles.xml", "content.xml"):
                    data = data.replace(FONT.encode(), pdf_font.encode())
                dst.writestr(item, data, compress_type=item.compress_type)
        convert("pdf", clean)
        shutil.move(str(tmp / "clean.pdf"), str(pdf))


def make_report(args):
    from learn import RIDGE
    work = args.work.resolve()
    results = work / "results"
    metrics = load_json(results / "metrics.json")
    if metrics is None:
        raise ValueError(f"missing {results / 'metrics.json'}")
    summary, sweep, learning, decisions = (records(results / f"{n}.csv")
                                           for n in ("summary", "sweep", "learning_curve", "decisions"))
    arm_stats, seed_scores = (records(results / f"{n}.csv") for n in ("arm_stats", "seed_scores"))
    offline = load_json(results / "offline_ips.json")
    splits = load_json(work / "splits.json")
    pilot = load_json(work / "pilot.json", {})
    tasks = records(work / "tasks.jsonl")
    notes = load_json(ROOT / "report_notes.json", {})
    multi = load_json(results / "multistep.json")
    figs = figures(results, metrics, summary, sweep, learning, arm_stats, decisions, offline, results / "figures")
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
    arms = metrics["arms"]
    prim = metrics["primary"]
    rep, base = prim["method"], prim["baseline"]
    by_method = {r["method"]: r for r in summary}
    counts = metrics["split_counts"]
    excluded = Counter(e["reason"] for e in splits["excluded"])
    n_class = excluded.get("object type 'class' outside scope", 0)
    pair_main = records(results / "pairwise.csv")

    def sig_count(rows, ref):
        return sum(1 for r in rows if r["reference"] == ref and r["method"] in CONTEXTUAL_KO and float(r["ci_low"]) > 0)

    comp = (offline or {}).get("test_comparison")
    base_rate = float(by_method[base]["success_rate"])
    diag = load_json(results / "diagnostics.json")
    extra = analysis_figures(results, metrics, results / "figures", replication, CONFIG["split"]["seed"])
    if replication:
        rm_ = replication[1][1]
        rp_ = rm_["primary"]
        pair_rep = records(rep_work / "results" / "pairwise.csv")
        rep_results = rep_work / "results"

    # 분할을 200번 바꿔 같은 절차를 반복한 견고성 점검
    resplit_sum = load_json(results / "resplit_summary.json")
    resplit_rows = records(results / "resplit.csv") if resplit_sum else []
    rs = (resplit_sum or {}).get("primary_difference")
    checks = {r["method"]: r for r in records(results / "policy_checks.csv")}
    n_adj = sum(float(checks[m]["adjusted_ci_low"]) > 0 for m in CONTEXTUAL_KO)

    pilot_in_train = all(t["split"] == "train" for t in tasks if t["pilot"])
    span = lambda r, lo, hi: f"[{float(r[lo]) * 100:+.1f}, {float(r[hi]) * 100:+.1f}]"

    deck = Deck()
    n_all = sum(counts.values())
    n_sig = sig_count(pair_main, base)
    n_alg = len(CONTEXTUAL_KO)
    n_seed = len(metrics["seeds"])
    n_val, n_test = counts["val"], counts["test"]
    k = metrics["samples_per_arm"]
    searched = {"EpsilonGreedy": ["epsilon"], "LinUCB": ["alpha"], "REINFORCE": ["lr"], "ActorCritic": ["lr"],
                "PPO": ["clip"], "OfflineIPS": ["lr"]}
    picked = lambda m, cfg: setting_text(cfg, only=searched[m])
    ci_s = lambda r: f"[{float(r['ci_low']) * 100:+.1f}, {float(r['ci_high']) * 100:+.1f}]"
    link = args.repo if args.repo.startswith("http") else None
    base_arm = arm_ko(base[5:]) if base.startswith("Fixed") else name_of(base)
    uni = metrics.get("uniform_expected")              # 무작위 선택은 기댓값으로 비교 (없으면 표본 실행)
    uni_ref = "UniformExpected" if uni else "Uniform"
    vs_uniform = {r["method"]: r for r in pair_main if r["reference"] == uni_ref}
    # 전략별 값은 전체 문제 기준 (분할별 값을 문제 수로 가중 평균)
    pooled_n = {a: sum(int(r["n"]) for r in arm_stats if r["arm"] == a) for a in arms + ["Oracle"]}
    pool = lambda a, key: sum(float(r[key]) * int(r["n"]) for r in arm_stats if r["arm"] == a) / pooled_n[a]
    pooled = {a: pool(a, "expected_success") for a in arms}
    tokens = {a: pool(a, "tokens") for a in arms}
    top_arm, worst_arm = max(pooled, key=pooled.get), min(pooled, key=pooled.get)
    worst_ko = arm_ko(worst_arm)
    gap = float(prim["oracle_gap"])
    sel = metrics["selected"]
    learners5 = ["EpsilonGreedy", "LinUCB", "REINFORCE", "ActorCritic", "PPO"]
    feat_pick = Counter(sel[m].get("features") for m in learners5 if sel[m].get("features"))
    top_feat, top_feat_n = feat_pick.most_common(1)[0]
    rate = lambda m, a: float(by_method[m][f"rate_{a}"])

    # 여러 장에서 쓰는 핵심 수치
    pair = lambda m, ref: next(r for r in pair_main if r["method"] == m and r["reference"] == ref)
    worst_fixed = by_method[f"Fixed{worst_arm}"]
    rep_vs = (resplit_sum or {}).get("representative_vs", {})
    split_n = (resplit_sum or {}).get("n_splits", 0)
    wins = lambda ref: round(rep_vs[ref]["fraction_positive"] * split_n)
    rng_pp = lambda vals: f"{min(vals) * 100:+.1f}~{max(vals) * 100:+.1f}%p"
    reliab = [float(r["reliability"]) for r in records(results / "noise_decomposition.csv")]
    cv_rows = records(results / "feature_cv.csv") + records(results / "feature_cv_nonlinear.csv")
    max_r2 = max(float(v) for r in cv_rows for key, v in r.items() if key.startswith("cv_r2"))
    cross = diag["crossfit_oracle"] if diag else None
    cross_gain = cross["crossfit_oracle_default_on_ties"] - cross["fixed_default"] if cross else None
    uni_sig = [m for m in CONTEXTUAL_KO if float(vs_uniform[m]["ci_low"]) > 0]
    sig_list = lambda ms: ", ".join(name_of(m) for m in ms)
    pu = vs_uniform[rep]
    mde = 2.8 * (prim["ci_high"] - prim["ci_low"]) / (2 * 1.96)    # 80% 검정력, 양측 5%의 최소 검출 차이 (사후 계산)
    # 결과를 본 뒤 추가한 비교: 검증 최하위 전략만 빼고 무작위로 고르는 단순 규칙
    rule = metrics.get("pruned_expected")
    rule_up = [m for m in CONTEXTUAL_KO if float(pair(m, "PrunedExpected")["ci_low"]) > 0] if rule else []
    rule_below = [m for m in CONTEXTUAL_KO if float(pair(m, "PrunedExpected")["ci_high"]) < 0] if rule else []
    rule_span = (span(rule, "representative_minus_rule_ci_low", "representative_minus_rule_ci_high")
                 if rule else "")
    sharp = defaultdict(list)
    for r in records(results / "policy_sharpness.csv") if (results / "policy_sharpness.csv").is_file() else []:
        sharp[r["method"]].append({k_: float(v) for k_, v in r.items() if k_ != "method"})
    sharp = {m: {k_: np.mean([r[k_] for r in rows]) for k_ in rows[0]} for m, rows in sharp.items()}
    supp = load_json(results / "supplement.json")
    refit = (supp or {}).get("critic_fixed_selection")     # 발산 후보를 고친 그리드로 다시 한 선택 (supplement.py)
    swap = load_json(results / "ablation_swap.json")       # B 대신 B2를 쓰는 세계에서 다시 한 본실험 절차 (ablation.py)
    swap_pair = {r["method"]: r for r in records(results / "b2_swap" / "pairwise.csv")
                 if r["reference"] == "UniformExpected"} if swap else {}
    repair = load_json(results / "repair_mdp.json")        # 수정 MDP (repair_mdp.py, config_repair.json)
    repair_rows = {r["method"]: r for r in records(results / "repair_mdp.csv")} if repair else {}
    repair_cfg = load_json(ROOT / "config_repair.json", {}).get("mdp", {})
    repair_mde = re.findall(r"about ([0-9.]+)%p", repair_cfg.get("power_before_running", ""))
    sc_cfg_path = ROOT / "config_selfcheck.json"
    sc_mde = re.findall(r"about ([0-9.]+)%p", json.loads(sc_cfg_path.read_text(encoding="utf-8"))["comparisons"]
                        ["power_before_running"]) if sc_cfg_path.is_file() else []
    # 결과를 본 뒤 추가한 분석 (extra.py): 회피 검정, 선택 안정성, 초안 상태, 오류 유형 상태
    extra_json = load_json(results / "extra.json")
    avoid = {r["method"]: r for r in records(results / "avoidance_test.csv")} if extra_json else {}
    draft = {r["method"]: r for r in records(results / "draft_state.csv")} if extra_json else {}
    feedback = {r["method"]: r for r in records(results / "feedback_state.csv")} if extra_json else {}
    avoided = [m for m in CONTEXTUAL_KO if m in avoid and float(avoid[m]["p_value_one_sided"]) <= 0.05]
    shares = sorted(((m, v) for m, v in (extra_json or {}).get("selection", {}).get("representative_share", {}).items()),
                    key=lambda kv: -kv[1])
    share_text = ", ".join(f"{name_of(m)} {v * 100:.0f}%" for m, v in shares if v >= 0.1)
    # 결과를 본 뒤 추가한 실험: 상태와 학습 문제 수(bottleneck.py), 지시문 한 문장(ablation.py), critic 안정화(supplement.py)
    probe = {r["method"]: r for r in records(results / "probe_state.csv")} if (results / "probe_state.csv").is_file() else {}
    sc_meta = load_json(results / "selfcheck.json")        # 실행 일치도 상태 (selfcheck.py, 입력 생성 전에 설계 고정)
    sc_rows = {(r["state"], r["method"]): r for r in records(results / "selfcheck.csv")} if sc_meta else {}
    probe_up = [m for m in CONTEXTUAL_KO if m in probe and float(probe[m]["diff_vs_rule_ci_low"]) > 0]
    rep_probe_path = rep_work / "results" / "probe_state.csv" if replication else None
    rp_probe = next((r for r in records(rep_probe_path) if r["representative"] == "True"), None) \
        if rep_probe_path and rep_probe_path.is_file() else None          # 클래스형의 같은 진단 (대표 정책)
    abl_csv = results / "ablation_b2.csv"
    abl = {(r["subset"], r["arm"]): r for r in records(abl_csv)} if abl_csv.is_file() else {}
    abl_json = load_json(results / "ablation_b2.json")
    critic = records(results / "supplement_critic.csv") if (results / "supplement_critic.csv").is_file() else []
    test_file = ROOT / "tests" / "test_project.py"
    n_tests = len(re.findall(r"^\s+def test_", test_file.read_text(encoding="utf-8"), re.M)) if test_file.is_file() else 0
    # 시드별 정답률과 '가장 낮은 전략' 선택률 (평가 분할)
    per_seed = defaultdict(dict)
    for r in seed_scores:
        per_seed[r["method"]][int(r["seed"])] = float(r["success_rate"])
    for row in (offline or {}).get("per_seed", []):
        per_seed["OfflineIPS"][int(row["seed"])] = float(row["true_success"])
    picks_worst = defaultdict(lambda: defaultdict(list))
    for r in decisions:
        picks_worst[r["method"]][int(r["seed"])].append(r["arm"] == worst_arm)
    seed_worst = {m: {sd: float(np.mean(v)) for sd, v in runs.items()} for m, runs in picks_worst.items()}
    seeds = metrics["seeds"]
    shown = lambda v: round(v * 1000)            # 표에 보이는 자릿수(0.1%p)로 비교
    above_total = runs_total = 0
    for m in CONTEXTUAL_KO:
        above_total += sum(shown(per_seed[m][sd]) > shown(base_rate) for sd in seeds)
        runs_total += len(seeds)
    val_fixed = metrics.get("locked_before_test", {}).get("fixed_validation", {})
    train_arm = {r["arm"]: r for r in arm_stats if r["split"] == "train"}

    # 부록 목록 (본문은 메시지 하나씩, 상세 수치와 결과를 본 뒤 추가한 점검은 부록)
    cases = win_loss_cases(work, metrics, decisions, tasks)
    appendix = [("robust", "시드와 분할을 바꾼 견고성"), ("class", "클래스형 추가 실험"),
                ("cases", "사례: 대표 정책이 이긴 문제와 진 문제"),
                ("diagnosis", "원인 진단 상세: 잡음 분해, 특징의 예측력, 초안 코드 상태"),
                ("supp", "추가 점검: 넓힌 탐색, 0/1 보상, critic 안정화"),
                ("avoid", "손해 전략 회피 검정과 대표 선택의 안정성"), ("compare", "정책별 평가 정답률"),
                ("multistep", "캐시를 다시 쓰는 다단계 실험 (이전 버전)"),
                ("impl", "구현"), ("troubles", "시행착오"), ("references", "참고 문헌과 재현 방법")]
    ready = {"robust": bool(rs and "resplit_rep" in extra), "class": bool(replication), "cases": bool(cases),
             "diagnosis": bool(cross and "signal_noise" in extra), "supp": bool(supp and rule), "avoid": bool(avoid),
             "troubles": bool(notes.get("troubles")), "multistep": bool(multi and "multistep" in extra)}
    appendix = [(key, name) for key, name in appendix if ready.get(key, True)]
    kick = {key: f"부록 {i}" for i, (key, _) in enumerate(appendix, 1)}

    # 1 표지
    title_text = "코드 생성 LLM의 프롬프트 전략을\n문제마다 고르는 강화학습 에이전트"
    s = deck.new("", "", dark=True, key="cover")
    deck.text(s, 0.8, 1.0, 11.7, 0.4, "강화학습 프로젝트 보고서", SIZE["lead"], SEAFOAM, True)
    deck.text(s, 0.8, 1.6, 11.7, 1.5, title_text, 40, CREAM, True)
    scope_line = f"CodeEval 함수형 {n_all}문제"
    if replication:
        scope_line += f"와 클래스형 {sum(rm_['split_counts'].values())}문제"
    deck.text(s, 0.8, 3.5, 11.7, 0.7, f"{scope_line}, 생성기 {CONFIG['model'].split('/')[-1]}\n"
              f"프롬프트 전략 {len(arms)}개 중 하나를 bandit, policy gradient 알고리즘 {n_alg}종과 오프라인 RL로 선택",
              SIZE["body"], ON_DARK)
    deck.text(s, 0.8, 5.2, 11.7, 0.4, args.team, 22, CREAM, True)
    deck.text(s, 0.8, 5.75, 11.7, 0.35, args.repo, SIZE["body"], ON_DARK, link=link)
    deck.text(s, 0.8, 6.45, 11.7, 0.3, dt.date.today().strftime("%Y. %m."), SIZE["table"], SEAFOAM)

    # 2 요약: 미리 정한 주 비교를 먼저. 신뢰구간은 미리 정한 두 비교(본실험, 수정 MDP)에만 적는다
    b2_all = (abl.get(("all", "B2")) if abl else None)
    summary_rows = [
        ("주 비교", f"대표 {josa(rep, ('은', '는'))} 기준선('{base_arm}' 고정) 대비 {pp(prim['difference'])} {ci_s(prim)}. "
                   + (f"{n_alg}종 모두 유의하지 않음" if n_sig == 0 else f"{n_alg}종 중 {n_sig}종 유의")
                   + (", 단순 규칙('{0}'만 빼고 무작위)보다 유의하게 높은 방법도 없음".format(worst_ko) if rule and not rule_up
                      else "")),
    ]
    if b2_all:
        summary_rows.append(("배운 것", f"'{worst_ko}' 피하기. 이 지시문에 '명세에 없는 입력 검사는 넣지 말 것' 한 문장을 더하면 "
                                       f"정답률이 {pp(b2_all['diff_vs_B'])} 올라 다른 전략과 같아짐"))
    else:
        summary_rows.append(("배운 것", f"'{worst_ko}' 피하기"))
    if swap_pair:
        sw_vals = [float(swap_pair[m]["difference"]) for m in CONTEXTUAL_KO]
        sw_sig = [m for m in CONTEXTUAL_KO if float(swap_pair[m]["ci_low"]) > 0]
        summary_rows.append(("고친 뒤 재학습", f"같은 절차를 다시 하면 {n_alg}종 모두 무작위 선택과 {rng_pp(sw_vals)}, "
                                               + ("유의한 방법 없음" if not sw_sig else f"유의 {len(sw_sig)}종")
                                               + f". Oracle과의 차이 {pp(float(swap_pair['Oracle']['difference']))}는 남음"))
    if repair:
        rp = repair["primary"]
        r1 = next(r for r in repair["repair_pass_rates"] if r["level"] == 1 and r["verdict"] == "all")
        summary_rows.append(("수정 MDP", f"실패 판정을 보고 고칠 수 있는 3단계 문제(설계를 생성 전에 고정). 수정본은 같은 전략으로 새로 낼 때보다 "
                                        f"{abs(r1['repair_pass_rate'] - r1['fresh_pass_rate']) * 100:.0f}%p "
                                        + ("덜" if r1["repair_pass_rate"] < r1["fresh_pass_rate"] else "더")
                                        + f" 통과했고, 대표 {josa(rp['method'], ('은', '는'))} 최선 고정 계획 대비 {pp(rp['difference'])} "
                                        f"[{rp['ci_low'] * 100:+.1f}, {rp['ci_high'] * 100:+.1f}]"))
    if probe:
        summary_rows.append(("상태 정보", "정답 정보가 섞인 진단용 상태에서는 같은 알고리즘이 규칙을 넘었지만 지문 특징은 문제를 "
                                         "늘려도 규칙 수준"
                                         + (", 테스트 없이 계산한 실행 일치도로도 규칙 수준" if sc_meta and
                                            sc_meta["primary"]["ci_low"] <= 0 <= sc_meta["primary"]["ci_high"] else "")
                                         + ". 상태 정보 부족과 일치하는 결과"
                                         + ("(클래스형에서는 재현 안 됨)" if rp_probe and float(rp_probe["diff_vs_rule_ci_low"]) <= 0
                                            else "")))
    s = deck.new("요약", ("검증으로 고른 RL 정책은 기준선, 단순 규칙과 차이가 없었고,\n"
                          + ("정책이 배운 신호는 지시문 한 구절이 만든 손해를 피하는 것이었음" if b2_all else
                             "정책이 배운 것은 손해가 큰 전략을 피하는 것"))
                 if n_sig == 0 and not rule_up else
                 f"학습 정책 {n_alg}종 중 기준선보다 유의하게 높은 것은 {n_sig}종, 단순 규칙보다는 {len(rule_up)}종",
                 key="summary")
    deck.rows(s, summary_rows, size=SIZE["small"], head_w=1.95, max_gap=0.3)

    # 3 문제 정의: 목표와 MDP 요소
    fdim = metrics["feature_sets"]
    s = deck.new("문제 정의", "문제마다 프롬프트 전략을 고르는 정책을\n1-step contextual bandit으로 학습", key="goal")
    deck.flow(s, ["문제 설명 x\n상태", "정책 π(a|x)\n에이전트", "전략 a 선택\n행동", "LLM 코드 생성\n환경",
                  "테스트 채점\n환경", "보상 r\n통과한 테스트 비율"], h=1.1, highlight=1)
    deck.table(s, ["요소", "정의"], [
        ["상태 x", f"지문 특징 F1(길이, 매개변수 수, 키워드 4종, 7차원), F2(+주제·난이도·형식 단서, {fdim.get('F2', '?')}차원), "
                  f"F3(+생성기 은닉상태 PCA, {fdim.get('F3', '?')}차원). 정답 정보는 쓰지 않음"],
        ["행동 a", f"프롬프트 전략 {len(arms)}개 중 하나"],
        ["보상 r", f"고른 전략의 저장된 응답 {k}개 중 하나가 통과한 테스트 비율(0–1). 응답을 무작위로 뽑으므로 확률적"],
        ["1-step인 이유", "전략 선택이 다음 문제에 영향을 주지 않음. 실패 판정을 보고 코드를 고쳐 다시 내는 3단계 MDP"
                         "(다음 코드가 이전 코드와 판정에 의존)는 따로 실험" if repair else
         "전략 선택이 다음 문제에 영향을 주지 않음. 제출을 3번까지 허용해 상태가 바뀌는 다단계 MDP는 따로 실험"],
        ["평가 지표", "고른 전략의 응답이 모든 테스트를 통과할 확률(기대 정답률, pass@1 추정)"],
    ], [2.1, CW - 2.1], top=TOP + 1.1 + 0.4, numeric=set())

    # 6 행동(전략)과 전략별 정답률
    smp = CONFIG["sampling"]
    oracle_rate = pool("Oracle", "expected_success")
    s = deck.new("환경과 행동",
                 f"행동은 지시문만 다른 전략 {len(arms)}개. 평균 정답률은 "
                 f"{min(pooled.values()) * 100:.0f}~{max(pooled.values()) * 100:.0f}%로 비슷하지만\n"
                 f"문제마다 최선을 고르면(Oracle) {oracle_rate * 100:.0f}%",
                 source=f"데이터: CodeEval (CC BY 4.0). 생성기: {CONFIG['model'].split('/')[-1]} (Apache-2.0). "
                        f"정답률과 토큰 수는 {n_all}문제, 응답 {k}개 평균",
                 notes="\n\n".join(f"{arm_ko(a)}: {CONFIG['arms'][a]}" for a in arms) + "\n\n공통: " + CONFIG["answer_format"]
                       + f"\n\n논문 {LINKS['paper']}\n데이터 {LINKS['data']}\n채점기 {LINKS['grader']}",
                 key="actions")
    col_w = (CW - 0.5 * (len(arms) - 1)) / len(arms)
    descs = [ARM_DESC.get(a, CONFIG["arms"][a]) for a in arms]
    desc_h = max(text_height(d, SIZE["small"], col_w) for d in descs)
    for i, (a, desc) in enumerate(zip(arms, descs)):
        x = MX + i * (col_w + 0.5)
        deck.dot(s, x, TOP + 0.07, 0.24, ARM_COLORS[i].lstrip("#"))
        deck.text(s, x + 0.36, TOP, col_w - 0.36, 0.4, arm_ko(a), SIZE["lead"], INK, True)
        deck.text(s, x, TOP + 0.62, col_w, desc_h, desc, SIZE["small"])
        deck.text(s, x, TOP + 0.62 + desc_h + 0.12, col_w, 0.3, f"정답률 {pct(pooled[a])}", SIZE["small"],
                  ACCENT if a == top_arm else INK, True)
        deck.text(s, x, TOP + 0.62 + desc_h + 0.5, col_w, 0.3, f"평균 출력 {tokens[a]:.0f}토큰", SIZE["note"], MUTED)
    deck.rows(s, [
        ("데이터", f"CodeEval 함수형 문제에서 중복과 결함을 걸러 {n_all}문제. 주제·난이도로 층화해 학습 {counts['train']}, "
                   f"검증 {n_val}, 평가 {n_test}문제"),
        ("채점", "공식 RunCodeEval을 격리된 Docker(네트워크 차단, CPU 1, 메모리 512MB)에서 실행"),
        ("공통 조건", f"지문, 인터페이스, 답안 형식, 코드 추출 규칙, 샘플링(temperature {smp['temperature']}, "
                      f"전략당 응답 {smp['samples_per_arm']}개)"),
    ], y=TOP + 0.62 + desc_h + 1.2, size=SIZE["small"], max_gap=0.2)

    # 7 알고리즘과 고정값
    s = deck.new("알고리즘과 하이퍼파라미터", "알고리즘 7종을 numpy로 직접 구현해 같은 조건에서 비교",
                 source="출처: Auer et al. (2002), Li et al. (2010), Williams (1992), Schulman et al. (2017), Dudík et al. (2011)",
                 notes=f"LinUCB {LINKS['linucb']}\nPPO {LINKS['ppo']}", key="algorithms")
    ppo_cfg = sel["PPO"]
    ac_cfg = sel["ActorCritic"]
    end = deck.table(s, ["방법", "갱신 규칙", "탐색한 값 (× 특징 3종)", "고정값"], [
        ["UCB1", "평균 + √(c ln t / N_a), 문맥 미사용", "—", "c = 2"],
        ["ε-greedy", "행동별 ridge 회귀, 확률 ε로 무작위 선택", "ε ∈ {0.05, 0.2}", f"ridge λ = {RIDGE:g}"],
        ["LinUCB", "θ_a·x + α√(x·A_a^(−1)·x), disjoint", "α ∈ {0.1, 0.5, 1}", f"ridge λ = {RIDGE:g}"],
        ["REINFORCE", "θ ← θ + η r ∇log π(a|x), baseline 없음", "η ∈ {0.01, 0.05}", "—"],
        ["Actor-Critic", "δ = r − V(x)로 actor와 critic을 갱신", "η ∈ {0.01, 0.05}",
         f"η_V = {ac_cfg['value_lr']:g}"],
        ["PPO", "clipped surrogate, critic의 V(x)로 advantage 계산", "clip ∈ {0.1, 0.2}",
         f"η = {ppo_cfg['lr']:g}, η_V = {ppo_cfg['value_lr']:g}, 배치 {metrics.get('ppo_batch_size', 8)} × "
         f"갱신 {metrics['ppo_updates_per_batch']}회"],
        [f"{name_of('OfflineIPS')} (IPS)", f"무작위 로그(μ = 1/{len(arms)})의 보상을 1/μ로 가중해 최대화",
         "η ∈ {0.01, 0.05}", "—"],
    ], [2.2, 5.2, 2.35, CW - 9.75], numeric=set())
    algo_rows = [("공통", f"시드 {n_seed}개, 학습 {counts['train']}문제 × {metrics['epochs']}에포크"
                         f"(= {counts['train'] * metrics['epochs']} step), 특징 세트도 검증으로 선택. "
                         "평가는 탐색 없이 greedy")]
    if critic:
        algo_rows.append(("critic 발산", f"η_V = {ac_cfg['value_lr']:g}은 F2·F3에서 critic 발산(결과를 본 뒤 발견). "
                                         + (f"고쳐서 다시 골라도 결론 같음({kick.get('supp', '부록')})"
                                            if refit else f". 선택된 F1은 안정, 줄여도 결론 같음({kick.get('supp', '부록')})")))
    deck.rows(s, algo_rows, y=end + 0.25, size=SIZE["small"], max_gap=0.2)

    # 8 실험 셋업
    pilot_methods = Counter()
    for stats in pilot.get("per_arm", {}).values():
        pilot_methods.update(stats.get("extract_methods", {}))
    pilot_total = sum(pilot_methods.values())
    pilot_cut = max((stats.get("truncated_rate", 0.0) for stats in pilot.get("per_arm", {}).values()), default=0.0)
    pilot_line = f"본실험 전에 {'학습 분할 ' if pilot_in_train else ''}{pilot.get('n_tasks', '?')}문제로 점검"
    if pilot_total:
        named = pilot_methods.get("fence_named", 0)
        pilot_line += (f": 응답 {pilot_total}개" + (" 모두" if named == pilot_total else f" 중 {named}개")
                       + " 형식대로 추출, " + ("잘림 없음" if pilot_cut == 0 else f"잘림 {pilot_cut * 100:.0f}%"))
    pilot_line += ". 이후 설정 고정"
    s = deck.new("실험 셋업과 평가 지표", "설정과 기준선은 모두 검증 세트로 고르고, 평가 세트에서는 기대 정답률만 비교",
                 key="setup")
    deck.flow(s, [f"학습 {counts['train']}문제\n정책 학습 (시드 {n_seed}개 × {metrics['epochs']}에포크)",
                  f"검증 {n_val}문제\n하이퍼파라미터, 대표 정책, 기준선 선택",
                  f"평가 {n_test}문제\n기대 정답률과 95% 신뢰구간"], h=1.05, highlight=2)
    setup_rows = [
        ("파일럿", pilot_line),
        ("신뢰구간", f"평가 문제 단위 paired bootstrap 2,000회. {n_alg}종을 함께 볼 때는 Bonferroni 보정"),
        ("비교 대상", "기준선 = 검증 최고 고정 전략. 무작위 선택(기댓값), Oracle(상한)"
                     + (", 결과를 본 뒤 추가한 단순 규칙(검증 최하위 전략을 뺀 무작위 선택)" if rule else "")),
        ("검정력", f"본실험은 사전 계산 없음. 사후 계산한 최소 검출 차이는 약 {mde * 100:.1f}%p"
                  + (f". 수정 MDP는 생성 전에 계산해 설계 파일에 기록(고정 계획 대비 약 {repair_mde[0]}%p)"
                     if repair and repair_mde else "")
                  + (f", 실행 일치도 실험도 입력 생성 전에 계산(규칙 대비 약 {sc_mde[-1]}%p)" if sc_meta and sc_mde else "")),
    ]
    if swap or repair:
        setup_rows.append(("분석 구성", "① 사전 고정 본실험 ② 결과를 본 뒤 질문 하나씩에 답한 추가 실험 3개(지시문 한 문장과 "
                                       "교체 재학습, 상태 정보 대조와 실행 일치도, 수정 MDP) ③ 견고성 점검(부록)"
                                       if sc_meta else "교체 재학습, 상태 정보 대조, 수정 MDP) ③ 견고성 점검(부록)"))
    setup_rows.append(("실험 환경", notes.get("environment", "GPU 1대에서 BF16으로 응답 생성, Docker로 채점, 학습과 분석은 numpy(CPU)")))
    deck.rows(s, setup_rows, y=TOP + 1.05 + 0.4, size=SIZE["small"], max_gap=0.25)

    # 9 하이퍼파라미터
    chosen_lines = [f"{METHOD_KO[m]}: {picked(m, sel[m])}" for m in learners5]
    if offline:
        chosen_lines.append(f"{name_of('OfflineIPS')}: {picked('OfflineIPS', offline['selected'])}")
    wide = records(results / "supplement_wide_grid.csv") if supp else []
    s = deck.new("하이퍼파라미터 비교",
                 "설정 사이 차이는 대부분 시드 간 편차(오차막대)와 비슷한 크기이고,\n"
                 f"문맥을 쓰는 {len(learners5)}종 중 {top_feat_n}종이 "
                 + ("가장 작은 " if top_feat == "F1" else "") + f"{top_feat} 특징을 선택",
                 source=f"점 = 검증 기대 정답률(시드 {n_seed}개 평균), 오차막대 = 시드 간 표준편차, 점선 = 기준선"
                        + (". Actor-Critic의 F2·F3 점은 critic이 발산한 설정" if critic else ""), key="hyper")
    hyper_blocks = [("검증으로 고른 설정", "\n".join(chosen_lines))]
    if shares:
        hyper_blocks.append(("선택의 불확실성 (결과를 본 뒤 추가)",
                             f"검증 {n_val}문제를 bootstrap(2,000회)해 같은 규칙으로 다시 고르면 대표가 {share_text}로 "
                             "갈림"))
    deck.figure(s, figs["hyperparameters"], hyper_blocks, fig_w=6.9, size=SIZE["table"], gap=0.3,
                alt="알고리즘별 하이퍼파라미터 값에 따른 검증 정답률과 시드 간 표준편차")

    # 10 학습 과정: 누적 regret과 검증 정답률 (평가 세트는 쓰지 않음)
    regret = records(results / "training_regret.csv") if (results / "training_regret.csv").is_file() else []
    if regret and "val_success" in learning[0]:
        last = max(int(r["step"]) for r in regret)
        reg_end = {m: float(np.mean([float(r["cum_regret"]) for r in regret
                                     if r["method"] == m and int(r["step"]) == last])) for m in CONTEXTUAL_KO}
        uni_end = float(np.mean([float(r["cum_regret_uniform"]) for r in regret if int(r["step"]) == last]))
        comparator = regret[0]["comparator"][len("Fixed"):]
        curve = defaultdict(lambda: defaultdict(list))
        for r in learning:
            curve[r["method"]][int(r["epoch"])].append((float(r["val_success"]), float(r[f"rate_{worst_arm}"])))
        ends = {m: [[np.mean([v[c] for v in curve[m][e]]) for c in (0, 1)] for e in (min(curve[m]), max(curve[m]))]
                for m in CONTEXTUAL_KO}
        (_, w0), (_, w1) = ends[rep]
        gains = [b[0] - a[0] for a, b in ends.values()]
        overlap = max(b[0] for _, b in ends.values()) - min(b[0] for _, b in ends.values())
        s = deck.new("학습 과정",
                     f"학습하면서 '{worst_ko}' 선택은 줄었지만({name_of(rep)} {w0 * 100:.0f}% → {w1 * 100:.0f}%),\n"
                     f"검증 정답률의 변화({rng_pp(gains)})는 시드 범위와 겹쳐 학습의 근거로는 약함",
                     source=f"선 = 시드 {n_seed}개 평균, 띠 = 시드 최소~최대. 왼쪽은 학습 분할, 오른쪽은 검증 분할. "
                            "평가 세트는 쓰지 않음", key="learning")
        deck.figure_wide(s, figs["learning_curve"], [
            ("누적 regret (왼쪽)", f"학습 분할의 최선 고정 전략('{arm_ko(comparator)}') 대비 기대 부분 점수 차이의 누적. "
                                   f"{last} step 뒤 무작위 선택 {uni_end:.1f}, 알고리즘 "
                                   f"{min(reg_end.values()):.1f}~{max(reg_end.values()):.1f}. 음수면 문제마다 다른 전략을 "
                                   "잘 고른 것"),
            ("검증 정답률 (오른쪽)", f"마지막 에포크의 알고리즘 간 차이는 {overlap * 100:.1f}%p. 검증 {n_val}문제는 설정 "
                                    "선택에도 쓴 세트라 이 곡선은 낙관적"),
        ], max_h=2.8, alt="학습 중 누적 regret과 에포크별 검증 기대 정답률")

    # 11 주 비교: 미리 정한 기준선, 무작위 선택(기댓값), 결과를 본 뒤 추가한 단순 규칙
    panels = [(f"주 비교: 기준선({name_of(base)}) 대비", pair_main, base)]
    if rule:
        panels.append(("단순 규칙 대비 (결과를 본 뒤 추가)", pair_main, "PrunedExpected"))
    panels.append(("참고: 무작위 선택(기댓값) 대비, 보정 전", pair_main, uni_ref))
    hl = highlight_figure(panels, results / "figures")
    if n_sig == 0:
        title11 = (f"검증으로 고른 정책 {n_alg}종은 기준선, 단순 규칙과 차이가 없음\n"
                   + (f"(무작위 선택보다는 {len(uni_sig)}종이 높았지만 보정 전 참고 비교)" if uni_sig else "")
                   if not rule_up else
                   f"학습 정책 {n_alg}종은 기준선과 차이가 없고\n단순 규칙보다 유의하게 높은 것은 {len(rule_up)}종")
    else:
        title11 = (f"학습 정책이 기준선보다 유의하게 높음:\n{name_of(rep)} {pp(prim['difference'])}, "
                   f"알고리즘 {n_alg}종 중 {n_sig}종 유의")
    s = deck.new("주 비교", title11,
                 source="점 = 정답률 차이, 선 = 95% 신뢰구간(문제 단위 bootstrap). 청록 = 0보다 유의하게 큼, "
                        f"주황 = 유의하게 작음. 평가 {n_test}문제, 시드 {n_seed}개 평균", key="main")
    main_blocks = [
        ("기준선 대비 (미리 정한 주 비교)",
         f"대표 {name_of(rep)} {pp(prim['difference'])} {ci_s(prim)}, Bonferroni 보정 후 유의 {n_adj}종. "
         f"평가 {n_test}문제로 찾을 수 있는 최소 차이는 약 {mde * 100:.1f}%p라 그보다 작은 효과는 가릴 수 없음(사후 계산)"),
    ]
    if rule:
        main_blocks.append(("단순 규칙 대비",
                            f"'{arm_ko(rule['excluded'][5:])}'만 빼고 무작위로 고르는 규칙(기댓값 {pct(rule['success_rate'])}). "
                            "유의하게 높은 방법 " + (sig_list(rule_up) if rule_up else "없음")
                            + (f", {sig_list(rule_below)}는 유의하게 낮음" if rule_below else "")))
    main_blocks.append(("무작위 선택 대비 (참고, 보정 전)",
                        (f"{sig_list(uni_sig)} 유의. " if uni_sig else "유의한 방법 없음. ")
                        + f"무작위 선택은 '{worst_ko}'도 25% 고르므로 이 전략만 피해도 높아짐"))
    deck.figure_wide(s, hl, main_blocks, max_h=2.85,
                     alt="학습 정책과 기준선, 무작위 선택, 단순 규칙의 정답률 차이와 95% 신뢰구간")

    # 12 정책이 배운 것: '가장 낮은 전략' 피하기와 그 검정
    stuck = [(m, sd) for m in CONTEXTUAL_KO for sd, v in sorted(seed_worst.get(m, {}).items()) if v >= 0.9]
    by_rate = sorted(CONTEXTUAL_KO, key=lambda m: rate(m, worst_arm))
    mix_text = (f"무작위 {100 / len(arms):.0f}%에 비해 {name_of(by_rate[0])} {rate(by_rate[0], worst_arm) * 100:.0f}%"
                f"부터 {name_of(by_rate[-1])} {rate(by_rate[-1], worst_arm) * 100:.0f}%까지")
    for m, sd in stuck:
        if sum(m_ == m for m_, _ in stuck) == 1:
            mix_text += f". {name_of(m)}의 값은 시드 {sd} 하나가 모든 문제에 이 전략을 고른 결과"
    choice_blocks = [("평가 세트에서 고른 비율", mix_text)]
    if avoid:
        choice_blocks.append(("운인지 검정 (결과를 본 뒤 추가)",
                              f"학습 문제마다 전략 라벨을 섞어 {int(avoid[rep]['replicates'])}번 다시 학습한 대조보다 "
                              f"덜 고른 방법(p ≤ 0.05): {sig_list(avoided)}. 학습 문제를 다시 뽑으면 선택률이 크게 흔들림(부록)"))
    uni_vs_worst = (uni["success_rate"] if uni else float(by_method["Uniform"]["success_rate"])) \
        - float(worst_fixed["success_rate"])
    choice_blocks.append(("주의", f"'{worst_ko}' 고정보다는 무작위 선택도 {pp(uni_vs_worst)} 높아서, 이 전략보다 높다는 "
                                  "것만으로는 학습의 증거가 아님"))
    s = deck.new("정책이 배운 것",
                 (f"정책이 배운 것은 '{worst_ko}' 피하기: 전략 라벨을 섞어 학습한 대조보다\n"
                  f"이 전략을 덜 고른 방법은 {n_alg}종 중 {len(avoided)}종 (p ≤ 0.05)") if avoid else
                 f"학습된 정책은 손해가 큰 전략('{worst_ko}')을 덜 고름:\n무작위 선택 "
                 f"{100 / len(arms):.0f}% → {name_of(rep)} {rate(rep, worst_arm) * 100:.0f}%",
                 source=f"그림: 평가 {n_test}문제에서 고른 전략의 비율, 시드 {n_seed}개 합산. 검정은 검증 {n_val}문제의 "
                        f"선택률(시드 {n_seed}개 평균)로 함", key="choice")
    deck.figure(s, figs["policy_mix"], choice_blocks, fig_w=6.7, size=SIZE["table"], gap=0.28,
                alt="정책별로 고른 전략의 비율")

    # 결과를 본 뒤 추가한 실험 1: '경곗값 점검'에 한 문장을 더한 B2 (ablation.py)
    if b2_all and "ablation_b2" in extra:
        all_rows = {arm: r for (sub, arm), r in abl.items() if sub == "all"}
        c_row = all_rows[base[5:]] if base.startswith("Fixed") and base[5:] in all_rows else None
        defense = abl_json["defensive_code"]
        world = abl_json["all"]
        b2_rates = [float(all_rows[a]["success_rate"]) for a in all_rows if a != worst_arm]
        s = deck.new("지시문 한 문장",
                     f"'{worst_ko}'에 한 문장을 더해 명세에 없는 입력 검사를 막자\n"
                     f"정답률이 {pp(b2_all['diff_vs_B'])} 올라 다른 전략과 같아짐",
                     source=f"결과를 본 뒤 추가(ablation.py, config_ablation.json). 같은 모델·샘플링·문제, 응답 {k}개. "
                            f"전체 {b2_all['n']}문제, 95% CI는 문제 그룹 단위 bootstrap", key="ablation")
        deck.figure_wide(s, extra["ablation_b2"], [
            ("바꾼 것", "원래 지시문(빈 입력, 중복, 잘못된 인자, 필요한 예외 등을 먼저 정리)은 그대로 두고 'Do not add input "
                       "validation or raise exceptions that the specification does not require.' 한 문장만 추가"),
            ("결과", f"{pct(all_rows[worst_arm]['success_rate'])} → {pct(b2_all['success_rate'])}, "
                    f"{pp(b2_all['diff_vs_B'])} {span(b2_all, 'diff_vs_B_low', 'diff_vs_B_high')}"
                    + (f". 기준선 '{base_arm}'과의 차이 {pp(b2_all['diff_vs_C'])} "
                       f"{span(b2_all, 'diff_vs_C_low', 'diff_vs_C_high')}" if c_row else "")
                    + f". raise가 든 응답 {defense[worst_arm]['with_raise'] * 100:.0f}% → "
                      f"{defense['B2']['with_raise'] * 100:.0f}%"),
            ("의미", f"이 지시문을 쓰면 네 전략이 {min(b2_rates) * 100:.1f}~{pct(max(b2_rates))}로 모여, 무작위로 골라도 "
                    f"최선 고정 전략과 {(world['best_fixed_with_B2'] - world['uniform_with_B2']) * 100:.1f}%p 차이. "
                    "이 세계에서 학습을 다시 한 결과는 다음 장"),
        ], max_h=2.6, alt="전략별 기대 정답률과 raise가 들어간 응답 비율, 원래 '경곗값 점검'과 한 문장을 더한 지시문 비교")

    # 결과를 본 뒤 추가한 실험 1-2: B 대신 B2를 쓰는 세계에서 본실험 절차 전체를 다시 함 (ablation.py swap)
    if swap_pair and "b2_swap" in extra:
        sw_vals = [float(swap_pair[m]["difference"]) for m in CONTEXTUAL_KO]
        sw_sig = [m for m in CONTEXTUAL_KO if float(swap_pair[m]["ci_low"]) > 0]
        sw_rs = swap["resplit"]
        sw_n = sw_rs["n_splits"]
        sw_rep, sw_prim = swap["representative"], swap["primary"]
        s = deck.new("지시문을 고친 뒤 재학습",
                     f"'{worst_ko}'을 고친 지시문으로 바꿔 같은 절차를 다시 하면\n"
                     f"{n_alg}종 모두 무작위 선택과 {rng_pp(sw_vals)}로 "
                     + ("차이가 없음" if not sw_sig else f"{len(sw_sig)}종만 유의"),
                     source=f"결과를 본 뒤 추가(ablation.py swap). '{worst_ko}'의 응답만 같은 문제·번호의 B2 응답으로 바꿈. "
                            f"평가 {n_test}문제, 시드 {n_seed}개 평균", key="swap")
        deck.figure(s, extra["b2_swap"], [
            ("절차", f"모델, 문제, 분할(seed {CONFIG['split']['seed']}), 그리드, 시드, 검증 선택 규칙 모두 본실험과 같음"),
            ("결과", f"본실험에서 무작위보다 높던 {len(uni_sig)}종도 0 근처로 내려옴. 대표는 {name_of(sw_rep)}, "
                    f"기준선 '{arm_ko(sw_prim['baseline'][5:])}' 대비 {pp(sw_prim['difference'])}(유의하지 않음)"
                    if sw_prim["ci_low"] <= 0 else
                    f"본실험에서 무작위보다 높던 {len(uni_sig)}종도 0 근처로 내려옴. 대표 {name_of(sw_rep)}"),
            (f"재분할 {sw_n}개", f"대표 정책이 무작위보다 높은 분할 {round(sw_rs['representative_vs']['UniformExpected']['fraction_positive'] * sw_n)}개"
                               + (f"(본실험 세계 {wins(uni_ref)}개)" if uni_ref in rep_vs else "")
                               + f", 평균 {pp(sw_rs['representative_vs']['UniformExpected']['mean'])}"),
            ("남은 차이", f"Oracle은 무작위보다 {pp(float(swap_pair['Oracle']['difference']))} 높아 문제별 차이는 그대로 있지만 "
                         "학습 정책은 그 차이를 잡지 못함"),
        ], fig_w=6.6, size=SIZE["table"], gap=0.26,
            alt="본실험과 B2로 바꾼 세계에서 학습 정책의 무작위 선택 대비 정답률 차이")

    # 결과를 본 뒤 설계하고 생성 전에 고정한 실험: 실패 판정을 보고 고치는 3단계 MDP (repair.py, repair_mdp.py)
    if repair and "repair_env" in extra:
        rates = {(r["level"], r["verdict"]): r for r in repair["repair_pass_rates"]}
        r_all = rates[(1, "all")]
        lift = r_all["repair_pass_rate"] - r_all["fresh_pass_rate"]
        n_rep = sum(r["parents"] for (lv, v), r in rates.items() if v == "all") * 3
        cfg_sha = hashlib.sha256((ROOT / "config_repair.json").read_bytes()).hexdigest()[:12]
        rfb = load_json(ROOT / "config_repair.json")["repair"]
        s = deck.new("수정 MDP: 환경",
                     "실패 판정을 보고 고치는 행동 R을 넣은 3단계 MDP:\n"
                     f"수정본은 같은 전략으로 새로 낼 때보다 {abs(lift) * 100:.0f}%p "
                     + ("자주 통과" if lift > 0 else "덜 통과"),
                     source=f"결과를 본 뒤 설계, 수정본 생성 전에 config_repair.json(sha256 {cfg_sha}…) 고정. "
                            f"그림은 전체 {n_all}문제의 1차 수정", key="repair_env")
        deck.figure(s, extra["repair_env"], [
            ("행동", "A~D = 그 전략으로 새로 생성(캐시의 안 쓴 응답). R = 직전 코드를 판정을 보고 수정(첫 제출에서는 막힘)"),
            ("판정", "통과한 테스트 수와 오류 범주만 줌. 테스트 입력, 기대값, 오류 메시지는 주지 않음. 예: '"
                    + rfb["feedback"].format(passed=1, total=3, verdict=rfb["verdicts"]["AssertionError"]) + "'"),
            ("상태와 보상", f"전략별 실패 수, 수정 횟수, 직전 통과 비율, 직전이 수정본인지, 판정 범주 4종(+F1은 검증으로 선택). "
                          f"통과하면 1, 최대 {repair['horizon']}번, γ = {repair['gamma']}"),
            ("데이터", f"실패한 응답 {rates[(1, 'all')]['parents']:,}개마다 수정본 3개, 실패한 수정본마다 다시 3개 = "
                      f"{n_rep:,}개를 생성·채점"),
        ], fig_w=6.4, size=SIZE["table"], gap=0.22,
            alt="실패 판정별로 같은 전략으로 새로 생성했을 때와 판정을 보고 수정했을 때의 통과 확률")

    if repair and "repair_result" in extra:
        rp = repair["primary"]
        refs = repair["references"]
        plan_ko = lambda name: " → ".join("수정" if c == "R" else arm_ko(c) for c in name)
        tied = rp["ci_low"] <= 0 <= rp["ci_high"]
        rrow = repair_rows[rp["method"]]
        moves = repair["action_after_failure"][rp["method"]]
        sweep_r = records(results / "repair_sweep.csv")
        crit = max(float(r["critic_max_abs"]) for r in sweep_r if r["method"] in ("ActorCritic", "PPO"))
        crit_step = max(float(r["value_lr_times_max_norm2"]) for r in sweep_r if r["method"] in ("ActorCritic", "PPO"))
        vs = lambda ref: float(rrow[f"diff_vs_{ref}"])
        mde_r = 2.8 * (rp["ci_high"] - rp["ci_low"]) / (2 * 1.96)       # 실제 구간으로 거꾸로 계산한 최소 검출 차이
        def top_move(kind):                  # 그 판정 뒤에 가장 많이 고른 행동과 비율
            a = int(np.argmax(moves[kind]))
            return f"'{'수정' if a == 4 else arm_ko('ABCD'[a])}' {moves[kind][a] * 100:.0f}%"
        s = deck.new("수정 MDP: 결과",
                     (f"판정을 보고 행동을 바꾸는 학습 정책도 판정을 보지 않는\n최선 고정 계획과 차이 없음 "
                      f"({METHOD_KO[rp['method']]} {pp(rp['difference'])})" if tied else
                      f"학습 정책({METHOD_KO[rp['method']]})이 판정을 보지 않는 최선 고정 계획보다\n"
                      f"{pp(rp['difference'])} " + ("높음" if rp["difference"] > 0 else "낮음") + " (미리 정한 주 비교)"),
                     source=f"평가 {n_test}문제, 학습 정책은 시드 {len(repair['seeds'])}개 평균, 정책이 만날 수 있는 응답 조합을 모두 "
                            "따진 기댓값. 선택은 모두 검증 분할의 할인 반환으로 함", key="repair")
        deck.figure(s, extra["repair_result"], [
            ("주 비교 (미리 정함)", f"대표 {METHOD_KO[rp['method']]} − 최선 고정 계획('{plan_ko(refs['best_plan'][4:])}') = "
                                  f"{pp(rp['difference'])} [{rp['ci_low'] * 100:+.1f}, {rp['ci_high'] * 100:+.1f}]"
                                  + (f". 사전 계산한 최소 검출 차이는 약 {repair_mde[0]}%p였지만 실제 구간으로는 약 "
                                     f"{mde_r * 100:.1f}%p" if repair_mde else "")),
            ("보조 비교", f"같은 전략 반복 대비 {pp(vs('repeat'))}, 항상 수정 대비 {pp(vs('always_repair'))}, "
                         f"무작위 대비 {pp(vs('uniform'))}"),
            ("정책이 고른 행동", f"실패 뒤 수정을 고른 비율 {float(rrow['repair_share_after_failure']) * 100:.0f}%. "
                                "판정에 따라 다음 전략은 달랐음"
                                + (f"(오답 뒤 {top_move('wrong_output')}, 예외 뒤 {top_move('exception')})"
                                   if "wrong_output" in moves and "exception" in moves else "")),
            ("critic 점검", f"Actor-Critic·PPO의 critic 최대 |w| {crit:.1f}, η_V‖x‖² 최대 {crit_step:.1f}"
                           + (" < 2로 발산 없음" if crit_step < 2 else "")),
        ], fig_w=6.6, size=SIZE["table"], gap=0.22,
            alt="수정 MDP에서 학습 정책과 규칙 기준선의 최선 고정 계획 대비 해결률 차이")

    # 결과를 본 뒤 추가한 실험 2: 상태 정보와 학습 문제 수 (bottleneck.py)
    if probe and "bottleneck" in extra:
        size_sum = records(results / "training_size_summary.csv")
        f_full = [float(r["test_diff_vs_rule"]) for r in size_sum
                  if r["state"] == "F" and float(r["fraction"]) == 1.0 and r["method"] != "UCB1"]
        n_sizes = sorted({int(r["n_problems"]) for r in size_sum})
        s = deck.new("상태 정보 대조",
                     "상태 정보 부족과 일치하는 결과: 정답 정보가 섞인 상태에서는 같은\n"
                     "알고리즘이 단순 규칙을 넘었지만, 지문 특징은 문제를 늘려도 규칙 수준",
                     source=f"결과를 본 뒤 추가(bottleneck.py). 평가 {n_test}문제. 진단용 상태 실험은 응답 0번을 상태로 "
                            "쓰므로 모든 전략의 보상과 평가에 응답 1~4번만 사용", key="bottleneck")
        deck.figure(s, extra["bottleneck"], [
            ("문제별 차이는 실재", f"교차 Oracle {pp(cross_gain)}. 그러나 지문 특징의 교차검증 R²는 최대 {max_r2:.2f}"
                                  if cross else "—"),
            ("정답 정보가 섞인 상태 (진단용)", "응답 0번의 점수를 상태로 주면 규칙 대비 "
                                         + ", ".join(f"{name_of(m)} {pp(probe[m]['diff_vs_rule'])}" for m in probe_up)
                                         + "(보정 전 유의)"
                                         + (f". 클래스형에서는 대표 {name_of(rp_probe['method'])} {pp(rp_probe['diff_vs_rule'])}로 "
                                            "재현 안 됨" if rp_probe and float(rp_probe["diff_vs_rule_ci_low"]) <= 0 else "")),
            ("학습 문제 수", f"지문 특징은 {n_sizes[0]} → {n_sizes[-1]}문제에서 규칙 수준"
                            f"({min(f_full) * 100:+.1f}~{max(f_full) * 100:+.1f}%p)까지만 오름. 같은 문제 수에서는 "
                            "늘 진단용 상태가 위"),
            ("근거의 한계", "진단용 상태는 정답의 잡음 섞인 관측이라 쉬운 대조이고, 두 곡선 모두 아직 오르는 중"),
        ], fig_w=6.6, size=SIZE["table"], gap=0.2,
            alt="학습 문제 수에 따른 단순 규칙 대비 평가 정답률, 지문 특징과 정답 정보가 섞인 상태")

    # 결과를 본 뒤 설계하고 입력 생성 전에 고정한 실험: 실행 일치도 상태 (selfcheck.py, config_selfcheck.json)
    if sc_meta and "selfcheck" in extra:
        sc_prim, sc_rep = sc_meta["primary"], sc_meta["representative"]
        sc_vals = [float(sc_rows[("SC", m)]["diff_vs_rule"]) for m in CONTEXTUAL_KO]
        sc_up = [m for m in CONTEXTUAL_KO if float(sc_rows[("SC", m)]["diff_vs_rule_ci_low"]) > 0]
        p2_rep = sc_rows[("P2", sc_meta["positive_control"]["representative"])]
        p2_adj = [m for m in CONTEXTUAL_KO if float(sc_rows[("P2", m)]["diff_vs_rule_adj_low"]) > 0]
        draft_vs = sc_meta["same_cost_draft_selection_vs_rule"]
        cv = sc_meta["cv_best"]
        r2 = lambda f: max(v for k_, v in cv[f].items() if k_.startswith("cv_r2"))
        s = deck.new("상태 정보 대조 · 실행 일치도",
                     "테스트 없이 계산한 실행 일치도를 상태로 줘도 단순 규칙과 차이가 없었고,\n"
                     "일치도는 전략보다 응답을 고르는 데 쓸모가 있었음"
                     if not sc_up and draft_vs["ci_low"] > 0 else
                     "테스트 없이 계산한 실행 일치도를 상태로 준 결과",
                     source="결과를 본 뒤 설계, 입력 생성 전에 고정(config_selfcheck.json). 상태로 쓴 응답 0·1번은 빼고 "
                            f"2~4번으로 보상·평가. 평가 {n_test}문제, 시드 {n_seed}개 평균",
                     key="selfcheck")
        deck.figure(s, extra["selfcheck"], [
            ("상태", "생성기가 지문만 보고 쓴 입력 스크립트로 전략별 응답 0·1번(초안 8개)을 실행해, 두 초안끼리, 다른 전략 "
                    "초안과 동작이 같은 비율을 상태로 줌. 테스트는 쓰지 않음"),
            ("결과", f"대표 {josa(sc_rep, ('은', '는'))} 규칙 대비 {pp(sc_prim['difference'])} {ci_s(sc_prim)}. "
                    f"{n_alg}종 모두 {rng_pp(sc_vals)}로 "
                    + ("유의하지 않음" if not sc_up else f"{len(sc_up)}종만 유의(보정 전)")
                    + f". 같은 환경의 진단용 상태는 대표 {name_of(p2_rep['method'])} {pp(p2_rep['diff_vs_rule'])}"
                    f"({len(p2_adj)}종이 보정 후에도 유의)"),
            ("정보량", f"일치도로 전략 간 차이를 예측한 교차검증 R²는 최대 {max(r2('SC'), r2('F1+SC')):.2f}"
                      f"(지문 특징 {max(r2('F1'), 0):.2f}). 일치도가 가장 높은 전략을 고르는 규칙도 "
                      f"{pp(sc_meta['sc_rule_vs']['rule']['difference'])}"),
            ("일치도의 쓸모", f"같은 초안 8개 중 다른 초안과 가장 많이 일치하는 초안을 그대로 내면 "
                            f"{pct(sc_meta['same_cost_draft_selection_success'])}, 규칙 대비 {pp(draft_vs['difference'])} "
                            f"{ci_s(draft_vs)}(학습 없음, 초안 8개 비용)"),
        ], fig_w=6.6, size=SIZE["table"], gap=0.2,
            alt="실행 일치도 상태와 진단용 상태에서 학습 정책의 단순 규칙 대비 평가 정답률 차이")

    # 13 사례: 대표 정책이 기준선보다 가장 크게 이긴 문제와 진 문제
    if cases:
        titles = []
        if "win" in cases:
            titles.append(f"가장 크게 이긴 문제({pp(cases['win']['gain'], 0)})")
        if "loss" in cases:
            titles.append(f"진 문제({pp(cases['loss']['gain'], 0)})")
        s = deck.new(f"{kick['cases']} · 사례", f"{name_of(rep)}가 기준선보다 " + "와 ".join(titles)
                     + ":\n둘 다 입력을 해석하는 방식 하나의 차이로 갈림",
                     source=f"평가 문제. 차이 = 시드 {n_seed}개가 고른 전략의 기대 정답률 평균 − 기준선, 응답 {k}개 기준",
                     key="cases")
        half = (CW - 0.5) / 2
        for i, kind in enumerate(("win", "loss")):
            c = cases.get(kind)
            if not c:
                continue
            x, y = MX + i * (half + 0.5), TOP
            head = f"{'이긴' if kind == 'win' else '진'} 문제: {c['task_id']}"
            deck.text(s, x, y, half, 0.32, head, SIZE["small"], ACCENT if kind == "win" else INK, True)
            y += 0.4
            meta = (f"정책 '{arm_ko(c['arm'])}'(시드 {c['votes']}/{c['seeds']}) {c['pass_arm']}/{c['samples']} 통과, "
                    f"기준선 '{arm_ko(c['base'])}' {c['pass_base']}/{c['samples']} 통과")
            mh = text_height(meta, SIZE["note"], half)
            deck.text(s, x, y, half, mh, meta, SIZE["note"], MUTED)
            y += mh + 0.12
            problem = c["problem"] if len(c["problem"]) <= 150 else c["problem"][:150].rsplit(" ", 1)[0] + " …"
            ph = text_height(problem, SIZE["note"], half)
            deck.text(s, x, y, half, ph, problem, SIZE["note"])
            y += ph + 0.18
            label = f"실패한 응답: {'기준선' if c['loser'] == c['base'] else '정책'}의 '{arm_ko(c['loser'])}'"
            deck.text(s, x, y, half, 0.3, label, SIZE["note"], INK, True)
            y += 0.36
            code = c["code_fail"].expandtabs(4).strip("\n") or "(빈 응답)"
            longest = max(len(line) for line in code.split("\n"))
            code_size = float(np.clip(np.floor((half - 0.45) * 72 / (0.6 * longest) * 2) / 2, 9.5, 12.0))
            box_h = text_height(code, code_size, half - 0.4, mono=True) + 0.3
            deck.box(s, x, y, half, box_h, "F3F5F7")
            deck.text(s, x + 0.2, y + 0.15, half - 0.4, box_h - 0.3, code, code_size, INK, font=MONO)
            y += box_h + 0.18
            note = notes.get("case_notes", {}).get(c["task_id"], "")
            if note:
                nh = text_height(note, SIZE["note"], half)
                deck.text(s, x, y, half, nh, note, SIZE["note"])
                y += nh
            if y > BOTTOM + 0.1:
                deck.issue(f"사례 칸이 {y - BOTTOM:.2f}in 넘침")

    # 14 시드와 분할을 바꾼 견고성
    if ready.get("robust"):
        rep_counts = Counter(r["representative"] for r in resplit_rows)
        top_rep, top_rep_n = rep_counts.most_common(1)[0]
        n_up = sum(float(r["ci_low"]) > 0 for r in resplit_rows)
        n_down = sum(float(r["ci_high"]) < 0 for r in resplit_rows)
        pr = rep_vs.get("PrunedExpected")
        rw_ = (resplit_sum or {}).get("representative_rate_validation_worst")
        s = deck.new(f"{kick['robust']} · 시드와 분할",
                     f"분할을 {split_n}번 바꿔도 대표 정책은 무작위 선택보다 대체로 높았지만"
                     + (f"({wins(uni_ref)}/{split_n})" if uni_ref in rep_vs else "") + ",\n"
                     + ("기준선, 단순 규칙과는 비슷함" if pr else "기준선과는 비슷함"),
                     source=f"분할 seed {resplit_sum['split_seeds'][0]}–{resplit_sum['split_seeds'][1]}. 같은 문제와 응답을 "
                            "다시 나눈 것이라 독립적인 반복 실험은 아님", key="robust")
        robust_blocks = [
            ("시드", f"{n_alg}종 × 시드 {n_seed}개 = {runs_total}번 중 {above_total}번이 기준선보다 높음. "
                    + (f"시드까지 리샘플한 {name_of(rep)}의 기준선 대비 구간 "
                       f"{span(checks[rep], 'seed_problem_ci_low', 'seed_problem_ci_high')}"
                       if "seed_problem_ci_low" in checks[rep] else "")),
            ("분할", f"같은 절차를 반복(대표 정책은 분할마다 다름, 최다 {name_of(top_rep)} {top_rep_n}번). "
                    f"기준선 대비 95% 범위 [{rs['p2.5'] * 100:+.1f}, {rs['p97.5'] * 100:+.1f}], "
                    f"유의하게 높은 분할 {n_up}개, 낮은 분할 {n_down}개"),
            ("해석", (f"무작위 대비 평균은 {pp(rep_vs[uni_ref]['mean'])}로 본 분할({pp(pu['difference'])})보다 작음"
                      if uni_ref in rep_vs else "")
                    + (f". 검증 최하위 전략을 25% 미만으로 고른 분할 {rw_['below_uniform']}개" if rw_ else "")
                    + (f". 단순 규칙보다 높은 분할 {round(pr['fraction_positive'] * split_n)}개" if pr else "")),
        ]
        deck.figure_wide(s, extra["resplit_rep"], robust_blocks, max_h=2.95,
                         alt="분할 200개에서 대표 정책과 비교 대상의 정답률 차이")

    # 15 왜 문제별 맞춤이 어려운가 + 초안 상태로 검증 (결과를 본 뒤 추가)
    if ready.get("diagnosis"):
        cv_best = max(diag["feature_cv"], key=lambda r: r["policy_success"])
        nl_sig = any(float(r["diff_ci_low"]) > 0 for r in records(results / "feature_cv_nonlinear.csv"))
        pc = checks[rep]
        diag_blocks = [
            ("잡음을 빼도 남는 차이", f"응답 3개로 고르고 나머지 2개로 채점해도(교차 Oracle) {pp(cross_gain)}"),
            ("지문 특징으로 예측", f"교차검증 R² 최대 {max_r2:.2f}. 모든 전략의 결과로 학습해도 고정 전략 대비 "
                                 f"{pp(cv_best['difference'])}" + (", 비선형 모델도 같음" if not nl_sig else "")
                                 + f". {name_of(rep)}의 문제별 배정 이득 {pp(pc['assignment_gain'])} "
                                   f"{span(pc, 'assignment_gain_ci_low', 'assignment_gain_ci_high')}"),
        ]
        if draft:
            dj = extra_json["draft"]
            d_r2 = max(v for name, row in dj["cv_best"].items() if name != "F1"
                       for key, v in row.items() if key.startswith("cv_r2"))
            dr = next(r for r in draft.values() if r["representative"] == "True")
            diag_blocks.append(("초안 코드를 상태에 추가 (결과를 본 뒤 추가)",
                                f"'{arm_ko(dj['draft'].split(',')[0].split()[-1])}' 응답 하나의 AST 특징 "
                                f"{len(dj['feature_names'])}개. 교차검증 R² {d_r2:.2f} 이하, 대표 "
                                f"{josa(dr['method'], ('은', '는'))} 단순 규칙 대비 {pp(dr['diff_vs_rule'])} "
                                f"{span(dr, 'diff_vs_rule_ci_low', 'diff_vs_rule_ci_high')}"))
        diag_blocks.append(("교훈", "결과는 알고리즘 선택보다 상태 정보 부족과 일치. 특징이 전략 차이를 예측하는지 파일럿에서 "
                                   "먼저 확인했어야 함"))
        s = deck.new(f"{kick['diagnosis']} · 원인 진단",
                     f"문제마다 맞는 전략은 실제로 다르지만(차이의 {min(reliab) * 100:.0f}~{max(reliab) * 100:.0f}%가 실재),\n"
                     + ("지문 특징으로도 초안 코드로도 그 차이를 예측하지 못함" if draft
                        else "지금의 문제 특징으로는 그 차이를 예측하지 못함"),
                     source=f"전체 {diag['n_problems']}문제, 전략별 응답 {k}개, 교차검증 10겹. 선 = 95% CI(문제 그룹 단위 "
                            "bootstrap)", key="diagnosis")
        deck.figure(s, extra["signal_noise"], diag_blocks, fig_w=6.3, size=SIZE["table"], gap=0.26,
                    alt="교차검증 특징 학습, 교차 Oracle, 표본 내 Oracle의 최선 고정 전략 대비 이득")

    # 16 다단계 추가 실험 + 오류 유형 상태 (결과를 본 뒤 추가)
    if ready.get("multistep"):
        mrow = {r["method"]: r for r in records(results / "multistep.csv")}
        horizon, m_rep = multi["horizon"], multi["representative"]
        repeat_arm = arm_ko(multi["baseline_repeat"][len("Repeat"):])
        sequence = " → ".join(arm_ko(a) for a in multi["baseline_sequence"][len("Sequence"):])
        after = multi["after_failure_all_problems"]
        better = all(np.mean(list(r["switch"].values())) > r["repeat"] for r in after)
        vs_repeat, vs_sequence = (multi["primary"][key]["solved"] for key in ("vs_repeat", "vs_sequence"))
        tied = vs_repeat["ci_low"] <= 0 <= vs_repeat["ci_high"]
        s = deck.new(f"{kick['multistep']} · 캐시를 다시 쓰는 다단계",
                     f"제출을 {horizon}번까지 허용하면 실패 뒤 전략을 바꾸는 편이 다음 통과 확률은 "
                     + ("높지만,\n" if better else "대체로 높지만,\n")
                     + (f"학습 정책의 해결률은 같은 전략 반복과 차이 없음 ({METHOD_KO[m_rep]} {pp(vs_repeat['difference'])})"
                        if tied else f"학습 정책은 같은 전략 반복보다 {pp(vs_repeat['difference'])}"),
                     source=f"multistep.py. 왼쪽: 전체 {n_all}문제. 오른쪽: 평가 {n_test}문제, 시드 {n_seed}개 평균. "
                            f"고정 순서 = {sequence}", key="multistep")
        ms_blocks = [
            ("환경과 알고리즘", f"문제당 최대 {horizon}번 제출, 일찍 풀수록 큰 보상(γ = {multi['gamma']}). 다음 응답은 이전 "
                               "실패와 무관하게 캐시에서 뽑으므로 전이가 인위적(본문의 수정 MDP가 보완). Q-learning, "
                               "REINFORCE, Actor-Critic(TD), PPO(GAE)"),
            ("결과", f"대표 {METHOD_KO[m_rep]} {pct(mrow[m_rep]['solved_rate'])}. '{repeat_arm}' 반복 대비 "
                    f"{pp(vs_repeat['difference'])} {ci_s(vs_repeat)}, 고정 순서 대비 {pp(vs_sequence['difference'])} "
                    f"{ci_s(vs_sequence)}"),
        ]
        if feedback:
            fr = next(r for r in feedback.values() if r["representative"] == "True")
            f_sig = [m for m, r in feedback.items() if float(r["diff_vs_without_error_ci_low"]) > 0
                     or float(r["diff_vs_without_error_ci_high"]) < 0]
            ms_blocks.append(("오류 유형을 상태에 추가 (결과를 본 뒤 추가)",
                              "직전 실패가 오답, 예외, 시간 초과, 구성 누락 중 무엇인지 추가. 대표 "
                              f"{METHOD_KO[fr['method']]} {pp(fr['diff_vs_without_error'])} "
                              f"{span(fr, 'diff_vs_without_error_ci_low', 'diff_vs_without_error_ci_high')}, "
                              + (f"{len(feedback)}종 모두 유의한 차이 없음" if not f_sig
                                 else f"유의한 차이 {len(f_sig)}종")))
        deck.figure_wide(s, extra["multistep"], ms_blocks, max_h=2.8,
                         alt="실패 뒤 반복과 교체의 통과 확률, 같은 전략 반복 대비 해결률 차이")

    # 17 클래스형 추가 실험
    if replication:
        rc = rm_["split_counts"]
        rep_resplit = load_json(rep_results / "resplit_summary.json") or {}
        rep_rs = rep_resplit.get("primary_difference")
        rep_checks = {r["method"]: r for r in records(rep_results / "policy_checks.csv")}
        s = deck.new(f"{kick['class']} · 클래스형 추가 실험",
                     (f"클래스형 {sum(rc.values())}문제에서는 기준선보다 {pp(rp_['difference'])} "
                      + ("높았지만(유의),\n" if rp_["ci_low"] > 0 else "높았지만 유의하지 않았고,\n")
                      + f"분할 {rep_resplit.get('n_splits')}개의 평균은 {pp(rep_rs['mean'])}"
                      + ("로 기준선이 약했던 분할" if rp_["difference"] > rep_rs["p97.5"] else "")
                      if rep_rs else
                      f"설정을 그대로 둔 클래스형 {sum(rc.values())}문제에서도\n기준선보다 {pp(rp_['difference'])} 높음"
                      + (" (유의)" if rp_["ci_low"] > 0 else "")),
                     source=f"함수형에 쓰지 않은 클래스형 문제(학습 {rc['train']} / 검증 {rc['val']} / 평가 {rc['test']}). "
                            "청록 = 0보다 유의하게 큼", key="class")
        rep_blocks = [
            ("", f"대표 정책 {name_of(rp_['method'])}, 기준선 '{arm_ko(rp_['baseline'][5:])}'. 95% CI {ci_s(rp_)}. "
                 f"{n_alg}종 중 {sig_count(pair_rep, rp_['baseline'])}종 유의, 보정 시 "
                 f"{sum(float(rep_checks[m]['adjusted_ci_low']) > 0 for m in CONTEXTUAL_KO)}종"),
        ]
        vs_random = next((r for r in pair_rep if r["method"] == rp_["method"] and r["reference"] == "UniformExpected"),
                         None)
        rep_uni = rm_.get("uniform_expected")
        rep_by = {r["method"]: r for r in replication[1][2]}
        rep_top = max((m for m in rep_by if m.startswith("Fixed")), key=lambda m: float(rep_by[m]["success_rate"]))
        rep_rule = rm_.get("pruned_expected")
        if rep_rule:
            rep_blocks.append(("", f"단순 규칙도 기준선보다 {pp(rep_rule['diff_vs_baseline'])} 높아, 이득의 대부분은 "
                                   "약한 기준선에서 나옴. 대표 정책과 단순 규칙의 차이는 "
                                   f"{pp(rep_rule['representative_minus_rule'])} "
                                   f"{span(rep_rule, 'representative_minus_rule_ci_low', 'representative_minus_rule_ci_high')}"))
        elif vs_random and rep_uni:
            rep_blocks.append(("", f"무작위 선택(기댓값)과 비교하면 {pp(vs_random['difference'])} {ci_s(vs_random)}"
                                   + ("로 유의" if float(vs_random["ci_low"]) > 0 else "로 유의하지 않음")
                                   + f". 무작위 선택도 기준선보다 {pp(rep_uni['diff_vs_baseline'])}"
                                   + (f", 고정 '{arm_ko(rep_top[5:])}'은 {pp(rep_by[rep_top]['diff_vs_baseline'])}"
                                      if rep_top != rp_["baseline"] else "")
                                   + " 높아서, 이득의 일부는 기준선이 약했던 데서 나옴"))
        if rep_rs:
            rep_rows = records(rep_results / "resplit.csv")
            reach = sum(float(r["difference"]) >= rp_["difference"] for r in rep_rows)
            rep_blocks.append(("", f"재분할 {len(rep_rows)}개의 95% 범위 "
                                   f"[{rep_rs['p2.5'] * 100:+.1f}, {rep_rs['p97.5'] * 100:+.1f}], 이 분할의 값 이상은 "
                                   f"{reach}개"))
        if rp_probe:                         # 결과를 본 뒤 추가한 병목 진단을 클래스형에도 적용한 결과
            rep_blocks.append(("", f"상태 정보 대조(진단용 상태)의 대표 {josa(rp_probe['method'], ('은', '는'))} 단순 규칙 대비 "
                                   f"{pp(rp_probe['diff_vs_rule'])} "
                                   f"{span(rp_probe, 'diff_vs_rule_ci_low', 'diff_vs_rule_ci_high')}로 재현 안 됨"))
        deck.figure(s, extra["replication"], rep_blocks, size=SIZE["table"], gap=0.28,
                    alt="클래스형 문제에서 학습 정책과 기준선의 정답률 차이")

    # 18 토의와 한계. 수치는 결과 파일에서 채운다
    best_fixed = max(arms, key=lambda a: float(by_method[f"Fixed{a}"]["success_rate"]))
    bf = by_method[f"Fixed{best_fixed}"]
    facts = {"worst": worst_ko, "base": base_arm, "fixed_best": arm_ko(best_fixed),
             "fixed_best_rate": pct(bf["success_rate"]), "n_alg": n_alg, "gap": pp(gap),
             "split_n": split_n, "fixed_match": "", "n_test": n_test, "n_val": n_val,
             "mde": f"{mde * 100:.1f}", "epochs": metrics["epochs"], "k": k, "shares": share_text,
             "rep": name_of(rep), "uni_n": len(uni_sig),
             # 다음 단계의 수치: 주 비교의 차이를 80% 검정력으로 보려면 필요한 평가 문제 수 (SE ∝ 1/√n)
             "target": f"{abs(prim['difference']) * 100:.1f}",
             "n_needed": f"{round(n_test * (mde / abs(prim['difference'])) ** 2 / 10) * 10:,}" if prim["difference"] else "—",
             "noise": f"{(1 - max(reliab)) * 100:.0f}~{(1 - min(reliab)) * 100:.0f}%"}
    match = (resplit_sum or {}).get("validation_selected_fixed_is_test_best")
    if match is not None:
        facts["fixed_match"] = f"{match * 100:.0f}%"
    discussion = [(d["title"].format(**facts), d["text"].format(**facts)) for d in notes.get("discussion", [])]
    lim = [line.format(**facts) for line in notes.get("limitations", [])]
    imp = [line.format(**facts) for line in notes.get("improvements", [])]
    s = deck.new("토의와 한계", "이득은 손해가 큰 지시문을 피하는 데서 나왔고,\n문제별 맞춤이 안 된 결과는 상태 정보 부족과 일치",
                 key="discussion")
    left_w = (CW - 0.6) * 0.5
    right_x = MX + left_w + 0.6
    right_w = CW - left_w - 0.6
    deck.text(s, MX, TOP, left_w, 0.4, "토의", SIZE["lead"], INK, True)
    deck.stack(s, discussion, MX, left_w, y=TOP + 0.55, size=SIZE["table"], gap=0.22)
    deck.text(s, right_x, TOP, right_w, 0.4, "한계", SIZE["lead"], INK, True)
    y_ = deck.bullets(s, lim or ["—"], right_x, TOP + 0.55, right_w, size=SIZE["table"])
    deck.text(s, right_x, y_ + 0.15, right_w, 0.4, "다음 단계", SIZE["lead"], INK, True)
    deck.bullets(s, imp or ["—"], right_x, y_ + 0.7, right_w, size=SIZE["table"])

    # 19 결론: 신뢰구간은 타일 3개(미리 정한 두 비교와 지시문 한 문장)에만
    tiles = [(pp(prim["difference"]), f"{name_of(rep)}, 기준선 대비 (주 비교)\nCI {ci_s(prim)}")]
    if b2_all:
        tiles.append((pp(b2_all["diff_vs_B"]), f"'{worst_ko}'에 한 문장을 더했을 때\n"
                                               f"CI {span(b2_all, 'diff_vs_B_low', 'diff_vs_B_high')}"))
    if repair:
        rp = repair["primary"]
        tiles.append((pp(rp["difference"]), f"수정 MDP, {METHOD_KO[rp['method']]}\n최선 고정 계획 대비 (주 비교)\n"
                                            f"CI [{rp['ci_low'] * 100:+.1f}, {rp['ci_high'] * 100:+.1f}]"))
    elif rule:
        tiles.append((pp(rule["representative_minus_rule"]), f"{name_of(rep)}, 단순 규칙 대비\nCI {rule_span}"))
    s = deck.new("결론", "RL 정책은 손해가 큰 지시문을 피했을 뿐 단순 규칙과 같았고,\n"
                         "문제별 맞춤이 안 된 결과는 상태 정보 부족과 일치", dark=True, key="conclusion")
    deck.stats(s, tiles, y=TOP + 0.05, h=1.6, dark=True)
    closing = [f"정책이 배운 '{worst_ko}' 회피는 지시문 한 구절의 부작용이었고, 그 구절을 고친 세계에서 다시 학습하면 "
               f"{n_alg}종 모두 무작위 선택과 차이 없음" if swap_pair and b2_all else
               f"정책이 배운 '{worst_ko}' 회피는 지시문 한 구절의 부작용이었고, 그 구절을 고치면 고를 것이 거의 남지 않음"
               if b2_all else f"이득은 '{worst_ko}'을 덜 고르는 데서 나왔고, 그 효과는 단순 규칙과 같음"]
    if repair:
        rp = repair["primary"]
        closing.append("실패 판정을 보고 고칠 수 있는 3단계 MDP에서도 학습 정책은 판정을 보지 않는 최선 고정 계획과 "
                       + ("차이 없음" if rp["ci_low"] <= 0 <= rp["ci_high"] else
                          f"{pp(rp['difference'])} 차이"))
    if cross:
        closing.append(f"문제별 차이는 실재(교차 Oracle {pp(cross_gain)})하지만 지문 특징"
                       + (", 실행 일치도" if sc_meta and sc_meta["primary"]["ci_low"] <= 0 else "")
                       + "로는 예측되지 않음")
    if replication and rep_rs:
        rr_ = rm_.get("pruned_expected")
        closing.append(f"클래스형 {sum(rm_['split_counts'].values())}문제: 기준선 대비 {pp(rp_['difference'])}"
                       + ("(유의)" if rp_["ci_low"] > 0 else "")
                       + (f", 단순 규칙 대비 {pp(rr_['representative_minus_rule'])}" if rr_ else ""))
    deck.bullets(s, closing, MX, TOP + 2.0, CW, SIZE["small"], color=CREAM)
    deck.text(s, MX, 5.95, 3.4, 0.35, "코드, 데이터, 결과", SIZE["body"], SEAFOAM, True)
    deck.text(s, MX + 3.4, 5.95, CW - 3.4, 0.35, args.repo, SIZE["body"], CREAM, link=link)

    # 20 참고 문헌과 재현 방법
    s = deck.new(kick["references"], "참고 문헌과 재현 방법", notes="\n".join(f"{k_}: {v}" for k_, v in LINKS.items()), key="references")
    refs = [
        "Brahman, D., & Mahoor, M. (2025). CodeEval: A pedagogical approach for targeted evaluation of code-trained "
        "Large Language Models. Findings of IJCNLP-AACL 2025, 863–883. (데이터 CC BY 4.0)",
        "RunCodeEval (공식 채점기, MIT). github.com/dannybrahman/runcodeeval",
        "Qwen2.5-Coder-7B-Instruct (Apache-2.0). huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct",
        "Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. "
        "Machine Learning, 47.",
        "Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news "
        "article recommendation. WWW.",
        "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement "
        "learning. Machine Learning, 8.",
        "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization "
        "algorithms. arXiv:1707.06347.",
        "Dudík, M., Langford, J., & Li, L. (2011). Doubly robust policy evaluation and learning. ICML.",
    ]
    ref_w = 7.7
    ref_h = sum(text_height(r, SIZE["note"], ref_w - 0.34) + SIZE["note"] * 0.35 / 72 for r in refs)
    if TOP + ref_h > BOTTOM + 0.1:
        deck.issue(f"참고 문헌이 {TOP + ref_h - BOTTOM:.2f}in 넘침")
    deck.text(s, MX, TOP, ref_w, ref_h, "\n".join(refs), SIZE["note"], number=True)
    deck.stack(s, [
        ("재현 방법", "공개 캐시로 GPU 없이 분석 재현 (numpy 1.26.4 고정):\npython run.py analyze --work work\n"
                     "처음부터: setup → pilot → freeze → run\n자세한 명령은 저장소 README"),
        ("기여", args.contributions),
        ("AI 활용", notes.get("ai_use", "AI 코딩 도구의 도움을 받았으며, 핵심 갱신식과 평가 코드는 단위 테스트로 "
                                       "검증함").format(n_tests=n_tests)),
    ], MX + ref_w + 0.4, CW - ref_w - 0.4, size=SIZE["table"], gap=0.28)

    # ---------- 부록: 결과를 본 뒤 추가한 점검과 상세 자료
    s = deck.new("부록", "부록: 결과를 본 뒤 추가한 점검과 상세 자료", dark=True, key="appendix",
                 source="부록의 분석은 본실험 결과를 본 뒤 추가했고, 본실험의 선택과 결과는 바꾸지 않음")
    deck.text(s, MX, TOP, CW, 4.4, "\n".join(f"{kick[key]}. {name}" for key, name in appendix), SIZE["small"], CREAM)

    # 부록: 넓힌 탐색, baseline이 있는 REINFORCE, 0/1 보상
    if ready.get("supp"):
        binary = records(results / "supplement_binary_reward.csv")
        b_rep = next(r for r in binary if r["representative"] == "True")
        b_ctx = [r for r in binary if r["method"] in CONTEXTUAL_KO]
        vs_rule = lambda r: f"{pp(r['diff_vs_rule'])} {span(r, 'rule_ci_low', 'rule_ci_high')}"
        prob = lambda r: f"{float(r['mean_max_prob']):.2f}" if r["mean_max_prob"] else "—"
        knobs = {"UCB1": ["c", "epochs"], "EpsilonGreedy": ["epsilon", "ridge", "epochs"],
                 "LinUCB": ["alpha", "ridge", "epochs"], "REINFORCE": ["lr", "epochs"],
                 "REINFORCEBaseline": ["lr", "baseline_lr", "epochs"], "ActorCritic": ["lr", "value_lr", "epochs"],
                 "PPO": ["lr", "clip", "batch", "epochs"]}
        rows_ = [[name_of(r["method"]), setting_text(r["setting"], only=knobs[r["method"]]),
                  pct(r["val_success_rate"]), pct(r["test_success_rate"]), vs_rule(r), prob(r)] for r in wide]
        for r in critic:
            if r["grid"] == "scaled" and r["selected"] == "True" and not (refit and r["reward"] == "partial score"):
                rows_.append(["Actor-Critic, η_V 조정" + (", 0/1 보상" if r["reward"] != "partial score" else ""),
                              setting_text(r["setting"], only=["lr", "value_lr"]), pct(r["val_success_rate"]),
                              pct(r["test_success_rate"]), vs_rule(r), prob(r)])
        if refit and (results / "critic_fixed" / "summary.csv").is_file():
            rf_rep, rf_rule = refit["primary"]["method"], refit["pruned_expected"]
            rf_sum = {r["method"]: r for r in records(results / "critic_fixed" / "summary.csv")}
            rf_val = load_json(results / "critic_fixed" / "metrics.json")["locked_before_test"]["validation"][rf_rep][0]
            rows_.append(["η_V 조정, 선택 전체 재실행",
                          f"대표 {name_of(rf_rep)}: " + setting_text(refit["selected"][rf_rep], only=["value_lr"]),
                          pct(rf_val), pct(rf_sum[rf_rep]["success_rate"]),
                          f"{pp(rf_rule['representative_minus_rule'])} "
                          f"{span(rf_rule, 'representative_minus_rule_ci_low', 'representative_minus_rule_ci_high')}", "—"])
        rows_.append([f"0/1 보상, {len(b_ctx)}종", f"각각 검증으로 선택 (대표 {name_of(b_rep['method'])})", "—",
                      f"{min(float(r['test_success_rate']) for r in b_ctx) * 100:.1f}~"
                      f"{pct(max(float(r['test_success_rate']) for r in b_ctx))}",
                      rng_pp([float(r["diff_vs_rule"]) for r in b_ctx]), "—"])
        wide_up = [r for r in wide + binary if float(r["rule_ci_low"]) > 0]
        wide_down = [r for r in wide if float(r["rule_ci_high"]) < 0]
        s = deck.new(f"{kick['supp']} · 추가 점검",
                     f"탐색 범위를 넓히면 검증 정답률은 올랐지만(최고 "
                     f"{pct(max(float(r['val_success_rate']) for r in wide))}),\n평가에서 "
                     + (f"단순 규칙보다 유의하게 높은 설정은 {len(wide_up)}개" if wide_up
                        else "단순 규칙보다 높은 설정은 없었고")
                     + (f" {len(wide_down)}개는 유의하게 낮음" if wide_down else ""),
                     source=f"supplement.py. 넓힌 범위: η {min(supp['wide_learning_rates'])}–{max(supp['wide_learning_rates'])}, "
                            "ridge λ " + "·".join(f"{v:g}" for v in supp.get("wide_ridge", [])) + ", α 최대 3, UCB1 상수, "
                            "PPO 배치 8·32, 에포크 " + "·".join(str(e) for e in supp["wide_epochs"])
                            + f", 특징 3종. 평가 {n_test}문제", key="supp")
        end = deck.table(s, ["방법", "검증으로 고른 설정", "검증", "평가", "단순 규칙 대비", "최대 확률"], rows_,
                         [2.9, 3.6, 1.05, 1.5, 2.15, CW - 11.2], size=SIZE["note"], numeric={2, 3, 4, 5})
        ac, rf = sharp.get("ActorCritic"), sharp.get("REINFORCE")
        a_, b_ = train_arm[worst_arm], train_arm[top_arm]
        b_lin = next((r for r in binary if r["method"] == rep), None)
        same = pct(a_["expected_success"]) == pct(b_["expected_success"])
        supp_notes = [f"0/1 보상: 학습 분할에서 '{worst_ko}'의 정답률은 "
                      + (f"'{arm_ko(top_arm)}'과 같은 {pct(a_['expected_success'])}라" if same else
                         f"{pct(a_['expected_success'])}('{arm_ko(top_arm)}' {pct(b_['expected_success'])})라")
                      + " 이 전략을 덜 피함"
                      + (f" ({name_of(rep)} 선택률 {rate(rep, worst_arm) * 100:.0f}% → "
                         f"{float(b_lin[f'rate_{worst_arm}']) * 100:.0f}%)" if b_lin else "")]
        if ac and rf:
            supp_notes.append(f"본실험의 REINFORCE는 거의 결정적(최대 선택 확률 {rf['mean_max_prob']:.2f}), "
                              f"Actor-Critic은 거의 균등({ac['mean_max_prob']:.2f}). 정책 그대로 뽑으면 Actor-Critic "
                              f"{pct(ac['stochastic_success'])}, greedy {pct(ac['greedy_success'])}")
        if critic:
            b_ac = next((r for r in binary if r["method"] == "ActorCritic"), None)
            supp_notes.append("η_V 조정 = critic 학습률을 특징 수에 반비례하게 줄임(F1은 그대로). 0/1 보상의 Actor-Critic 대표 "
                              + (f"설정({json.loads(b_ac['setting']).get('features')})은 " if b_ac else "")
                              + "critic이 발산해 CPU(BLAS 커널)에 따라 결과가 달라짐")
        if end + 0.25 + sum(text_height(t, SIZE["note"], CW - 0.26) for t in supp_notes) < BOTTOM:
            deck.bullets(s, supp_notes, MX, end + 0.2, CW, size=SIZE["note"])

    # 부록: 손해 전략 회피 검정과 선택 안정성
    if ready.get("avoid"):
        stab = defaultdict(float)
        for r in records(results / "selection_stability.csv"):
            stab[r["method"]] += float(r["share_representative"])
        rows_ = []
        for m in CONTEXTUAL_KO:
            a = avoid[m]
            rows_.append([name_of(m), pct(a["observed_rate"], 0),
                          f"{float(a['null_mean']) * 100:.0f}% [{float(a['null_p2.5']) * 100:.0f}, "
                          f"{float(a['null_p97.5']) * 100:.0f}]",
                          f"{float(a['p_value_one_sided']):.3g}",
                          f"{float(a['bootstrap_mean']) * 100:.0f}% [{float(a['bootstrap_p2.5']) * 100:.0f}, "
                          f"{float(a['bootstrap_p97.5']) * 100:.0f}]",
                          f"{rate(m, worst_arm) * 100:.0f}%",
                          "— (문맥 없음)" if m == "UCB1" else f"{stab[m] * 100:.0f}%"])
        s = deck.new(f"{kick['avoid']} · 회피 검정과 선택 안정성",
                     f"'{worst_ko}' 회피가 라벨을 섞은 대조보다 뚜렷한 방법은 {n_alg}종 중 {len(avoided)}종이고,\n"
                     f"대표 정책 선택은 검증 {n_val}문제의 잡음에 민감함",
                     source=f"extra.py. 선택률 = 검증 {n_val}문제에서 고른 비율(시드 {n_seed}개 평균). 대조와 bootstrap은 "
                            f"각 {int(avoid[rep]['replicates'])}회, 선택 안정성은 검증 bootstrap 2,000회", key="avoid")
        end = deck.table(s, ["방법", "검증 선택률", "라벨을 섞은 대조 [95%]", "p (단측)", "학습 bootstrap [95%]",
                             "평가 선택률", "대표로 뽑힌 비율"], rows_,
                         [1.85, 1.35, 2.35, 1.1, 2.35, 1.35, CW - 10.35],
                         highlight={CONTEXTUAL_KO.index(m) for m in avoided})
        deck.rows(s, [
            ("대조", "학습 문제마다 네 전략의 보상 라벨을 무작위로 섞은 뒤 같은 설정으로 다시 학습. p = 대조에서 관측값 "
                    "이하가 나온 비율. 학습 bootstrap = 학습 문제를 복원 추출해 다시 학습. 강조한 행 = p ≤ 0.05"
                    + (f". {name_of('EpsilonGreedy')}는 경계값" if "EpsilonGreedy" in avoided
                       and float(avoid["EpsilonGreedy"]["p_value_one_sided"]) > 0.045 else "")),
            ("선택 안정성", f"검증 문제를 bootstrap해 같은 규칙으로 다시 고르면 대표가 {share_text}로 갈림. 상위 방법 "
                          "사이의 차이는 잡음 수준이라 결론은 6종 전체를 보고 냄"),
        ], y=end + 0.3, size=SIZE["table"], head_w=1.6, max_gap=0.2)

    # 부록: 정책별 평가 정답률
    learner_rates = {m: float(by_method[m]["success_rate"]) for m in CONTEXTUAL_KO}
    if comp:
        learner_rates["OfflineIPS"] = comp["success"]
    top2 = sorted(learner_rates, key=learner_rates.get, reverse=True)[:2]
    online_rates = [learner_rates[m] for m in CONTEXTUAL_KO]
    fixed_top = f"Fixed{best_fixed}" != base and float(bf["success_rate"]) > max(learner_rates.values())
    s = deck.new(f"{kick['compare']} · 정책별 평가 정답률",
                 f"학습 정책은 {min(online_rates) * 100:.1f}~{pct(max(online_rates))}로 "
                 + (f"단순 규칙({pct(rule['success_rate'])})과 비슷했고,\n" if rule else
                    f"기준선 {pct(base_rate)}" + ("보다 높았고,\n" if min(online_rates) > base_rate else " 근처였고,\n"))
                 + (f"평가 세트 1위는 검증으로 고르지 못한 고정 '{arm_ko(best_fixed)}'({pct(bf['success_rate'])})"
                    if fixed_top else f"가장 높은 것은 {name_of(top2[0])} {pct(learner_rates[top2[0]])}"),
                 source=f"평가 {n_test}문제. 학습 정책은 시드 {n_seed}개 평균. "
                        "청록 = 기준선보다 유의하게 높음, 점선 = 기준선", key="compare")
    compare = []
    if f"Fixed{best_fixed}" != base:
        compare.append(("고정 전략", f"'{arm_ko(best_fixed)}' 고정은 기준선보다 {pp(bf['diff_vs_baseline'])} "
                                    f"{span(bf, 'diff_ci_low', 'diff_ci_high')}"
                                    + (f". 검증에서는 '{base_arm}'({pct(val_fixed[base])})이 조금 높았음"
                                       if base in val_fixed else f". 검증에서는 '{base_arm}'이 더 높았음")
                                    + (f". 분할 {split_n}개 중 검증 1위가 평가 1위인 경우는 {match * 100:.0f}%"
                                       if match is not None else "")))
    compare.append(("Oracle과의 차이", f"기준선과 Oracle의 차이 {pp(gap)} 중 {josa(top2[0], ('이', '가'))} "
                                     f"{(learner_rates[top2[0]] - base_rate) / gap * 100:.0f}%를 좁힘"
                                     + (f", 단순 규칙은 {rule['diff_vs_baseline'] / gap * 100:.0f}%" if rule else "")))
    deck.figure(s, figs["test_success"], compare, alt="정책별 평가 기대 정답률과 95% 신뢰구간")

    # 부록: 구현
    n_resp = n_all * len(arms) * k
    s = deck.new(f"{kick['impl']} · 구현", "생성·채점 결과를 저장해 두고, 그 캐시를 확률적 bandit 환경으로 사용", key="impl")
    deck.flow(s, ["데이터 준비\nprepare.py", "응답 생성\ngenerate.py", "Docker 채점\ngrade.py", "보상 캐시\n= bandit 환경",
                  "학습과 선택\nlearn.py, offline.py", "평가·분석\nresplit.py, diagnose.py"], h=1.2, highlight=3)
    deck.rows(s, [
        ("데이터 정제", f"CodeEval 원본 {splits['source_rows']}문제에서 클래스형 {n_class}, 인터페이스 불명 "
                        f"{excluded.get('canonical entry point missing or ambiguous', 0)}, 거의 같은 지문 "
                        f"{excluded.get('near-duplicate', 0)}, 정답 채점 실패 {excluded.get('audited reference exclusion', 0)}"
                        f"문제를 빼고 {n_all}문제. 모델 출력을 보기 전에 확정"),
        ("환경", f"응답 {n_all}×{len(arms)}×{k} = {n_resp:,}개를 미리 생성·채점. step마다 고른 전략의 응답 하나를 "
                 "무작위로 반환"),
        ("직접 구현", "알고리즘 7종과 bootstrap은 numpy만으로 작성 (RL 라이브러리 미사용)"),
        ("코드 검증", f"단위 테스트 {n_tests}개: 정책 기울기는 수치 미분과, 역행렬 갱신은 직접 계산과 비교, PPO clip, "
                     "IPS, 라벨 섞기 등"),
        ("재현성", "numpy 1.26.4 고정. 2.x에서는 UCB1의 동률 처리로 시드 하나의 결과가 달라짐. BLAS 커널을 바꿔도 "
                   "본실험 결과는 같음(README)"),
    ], y=TOP + 1.2 + 0.4, size=SIZE["small"], max_gap=0.3)

    # 부록: 시행착오
    if ready.get("troubles"):
        s = deck.new(f"{kick['troubles']} · 시행착오", notes.get("troubles_title", "실험하면서 겪은 문제와 해결"),
                     source=notes.get("troubles_source", ""), key="troubles")
        troubles = notes["troubles"]
        deck.columns(s, [(t_["title"], t_["text"]) for t_ in troubles], cols=min(2, len(troubles)),
                     size=SIZE["body"])

    body = ["cover", "summary", "goal", "actions", "algorithms", "setup", "hyper", "learning", "main", "choice",
            "ablation", "swap", "repair_env", "repair", "bottleneck", "selfcheck", "discussion", "conclusion", "appendix"] \
        + [key for key, _ in appendix]
    made = set(deck.keys.values())
    deck.reorder([key for key in body if key in made])

    for message in deck.issues:
        print("layout:", message)

    # 파일 속성
    props = deck.prs.core_properties
    author = "" if args.team.startswith("[") else args.team
    props.title = title_text.replace("\n", " ")
    props.subject = "강화학습 프로젝트"
    props.author = props.last_modified_by = author
    props.comments = ""
    props.created = props.modified = dt.datetime.now()

    # 기본 템플릿에 딸려 오는 미리보기 그림, 프린터 설정, 템플릿의 문서 정보는 뺀다
    package = deck.prs.part.package
    for rels in (package._rels, deck.prs.part.rels):
        for rid, rel in list(rels.items()):
            if rel.reltype.endswith(("/thumbnail", "/printerSettings")):
                rels.pop(rid)
            elif rel.reltype.endswith("/extended-properties"):
                rel.target_part._blob = (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Properties xmlns="http://schemas.'
                    'openxmlformats.org/officeDocument/2006/extended-properties">'
                    f'<Slides>{len(deck.prs.slides)}</Slides></Properties>').encode("utf-8")

    # 어두운 배경(표지, 결론)의 링크가 보이도록 테마의 하이퍼링크 색을 연청록으로 바꾼다
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    theme = deck.prs.slide_master.part.part_related_by(RT.THEME)
    for tag, old in ((b"hlink", b"0000FF"), (b"folHlink", b"800080")):
        theme._blob = theme.blob.replace(b"<a:" + tag + b'><a:srgbClr val="' + old + b'"/>',
                                         b"<a:" + tag + b'><a:srgbClr val="' + SEAFOAM.encode() + b'"/>')

    out = work / "report"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "project_report.pptx"
    deck.prs.save(target)
    binary = shutil.which("libreoffice") or shutil.which("soffice")
    if binary:
        export_pdf(binary, target, out / "project_report.pdf")
    else:
        print("LibreOffice unavailable; PDF conversion skipped.")
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--team", default="[학번 이름]")
    parser.add_argument("--repo", default="[GitHub URL]")
    parser.add_argument("--replication", type=Path,
                        help="work directory of the replication run (default: work_class if it has results)")
    parser.add_argument("--contributions", default="1인 프로젝트 (문제 정의, 환경·채점 구현, 알고리즘 구현, 실험, 분석, 보고서)")
    args = parser.parse_args()
    try:
        make_report(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f"Report could not load a complete recorded experiment: {error}\n")


if __name__ == "__main__":
    main()
