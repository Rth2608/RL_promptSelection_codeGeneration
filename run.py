"""실험 단계 실행기 (setup → pilot → freeze → run / analyze / report). Linux 기준."""

import argparse
import collections
import datetime as dt
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
CONFIG_PATH = Path(os.environ.get("CODEEVAL_CONFIG", ROOT / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
# grade.py가 config.json의 전략과 샘플 수를 읽으므로, 추가 실험용 설정(config_class.json)도 이 둘은 같아야 한다.
_BASE = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
if list(CONFIG["arms"]) != list(_BASE["arms"]) or CONFIG["sampling"] != _BASE["sampling"]:
    raise SystemExit("CODEEVAL_CONFIG must keep the arms and sampling of config.json")
MODEL = CONFIG["model"]
ARMS = tuple(CONFIG["arms"])
K = int(CONFIG["sampling"]["samples_per_arm"])
UPSTREAM = "https://github.com/dannybrahman/runcodeeval.git"
UPSTREAM_COMMIT = "bac783ec19b20894edbdd5e85163bbe6adfbb2a2"     # 본실험 채점에 쓴 공식 채점기 commit
MODEL_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"      # 본실험 생성·임베딩에 쓴 모델 commit


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value, jsonl=False):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        if jsonl:
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    temp.replace(path)


def invoke(command, cwd=ROOT):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=cwd, check=True)


def tool(name, *args):
    invoke([sys.executable, SRC / (name + ".py"), *args])


def output(command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()


def setup(args):
    checkout = args.vendor
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        invoke(["git", "clone", UPSTREAM, checkout])
    if output(["git", "-C", str(checkout), "rev-parse", "HEAD"]) != UPSTREAM_COMMIT:
        invoke(["git", "-C", str(checkout), "checkout", "--detach", UPSTREAM_COMMIT])
    commit = output(["git", "-C", str(checkout), "rev-parse", "HEAD"])
    data = args.data or checkout / "dataset" / "generated"
    if not any(data.glob("*.jsonl")):
        if args.data:
            raise ValueError(f"No CodeEval JSONL files at --data {data}")
        invoke([sys.executable, "download.py"], cwd=checkout / "dataset")
    with tempfile.TemporaryDirectory(dir=args.work) as temp:
        staged = Path(temp)
        cmd = ["--data", data, "--work", staged]
        if args.exclude_ids:
            cmd += ["--exclude-ids", args.exclude_ids]
        tool("prepare", *cmd)
        prior = args.work / "tasks.jsonl"
        if (args.work / "generations.jsonl").exists() and (
                not prior.exists() or (staged / "tasks.jsonl").read_bytes() != prior.read_bytes()):
            raise ValueError("A different task manifest already has generations. Use --work with a fresh directory.")
        for name in ("tasks.jsonl", "splits.json"):
            (staged / name).replace(args.work / name)
    dockerfile = SRC / "Dockerfile.grader"
    invoke(["docker", "build", "-f", dockerfile, "-t", args.image, checkout / "runcodeeval"])
    save(args.work / "source.json", {"url": UPSTREAM, "commit": commit, "data": str(data)})
    print("Ready:", args.work)


def hardware(work):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available. Check nvidia-smi and the CUDA-enabled PyTorch installation.")
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    (torch.ones((8, 8), device="cuda") @ torch.ones((8, 8), device="cuda")).sum().item()
    info = {"gpu": props.name, "gpu_memory_gib": round(props.total_memory / 2**30, 1),
            "gpu_capability": list(torch.cuda.get_device_capability()), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "visible_cpu": len(os.sched_getaffinity(0)),
            "system_cpu": os.cpu_count(), "python": platform.python_version(),
            "platform": platform.platform(), "bf16_supported": torch.cuda.is_bf16_supported(),
            "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    if shutil.which("nvidia-smi"):
        info["nvidia_smi"] = output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    save(work / "hardware.json", info)
    (work / "requirements.actual.txt").write_text(output([sys.executable, "-m", "pip", "freeze"]) + "\n")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def revision(args):
    return args.revision or (MODEL_REVISION if args.model == MODEL else None)


def generate_grade(args, scope):
    shared = ["--work", args.work, "--scope", scope]
    grade = [*shared, "--workers", str(args.workers), "--image", args.image]
    tool("grade", *grade, "--reference-only")
    params = [*shared, "--model", args.model, "--batch-size", str(args.batch_size)]
    if revision(args):
        params += ["--revision", revision(args)]
    tool("generate", *params)
    tool("grade", *grade)


def reward_subset(work, scope):
    """범위 안의 (문제, 전략, 응답) 채점 결과를 모은다. 빠지거나 어긋난 항목이 있으면 중단."""
    tasks = {t["task_id"]: t for t in lines(work / "tasks.jsonl") if scope == "full" or t[scope]}
    rows = [r for r in lines(work / "rewards.jsonl") if r["task_id"] in tasks]
    expected = {(k, a, s) for k in tasks for a in ARMS for s in range(K)}
    got = {(r["task_id"], r["arm"], r["sample"]) for r in rows}
    if len(got) != len(rows) or expected != got or not rows:
        raise ValueError(f"Incomplete or repeated cache, expected {len(expected)} rows, found {len(rows)}")
    for r in rows:
        t = tasks[r["task_id"]]
        if any(r[k] != t[k] for k in ("group", "split")) or not 0 <= r["passed"] <= r["total"] or not r["total"]:
            raise ValueError(f"Invalid data or score: {r['task_id']} {r['arm']} {r['sample']}")
    return rows


def arm_summary(rows):
    """전략별 정답률 통계와, 최선 고정 전략 대비 oracle의 개선 여지."""
    success = collections.defaultdict(lambda: collections.defaultdict(list))
    stats = {a: collections.defaultdict(list) for a in ARMS}
    for r in rows:
        ok = int(r["passed"] == r["total"])
        success[r["task_id"]][r["arm"]].append(ok)
        s = stats[r["arm"]]
        s["success"].append(ok)
        s["partial"].append(r["passed"] / r["total"])
        s["tokens"].append(r["tokens"])
        s["truncated"].append(int(bool(r.get("truncated"))))
        s["method"].append(r.get("extract_method") or "unknown")
        s["error"].append(r.get("error_type") or "none")
    expected = {t: {a: sum(v) / len(v) for a, v in arms.items()} for t, arms in success.items()}
    n = len(expected)
    per_arm = {}
    for a in ARMS:
        s = stats[a]
        per_arm[a] = {"expected_success": sum(s["success"]) / len(s["success"]),
                      "partial": sum(s["partial"]) / len(s["partial"]),
                      "mean_tokens": sum(s["tokens"]) / len(s["tokens"]),
                      "truncated_rate": sum(s["truncated"]) / len(s["truncated"]),
                      "extract_methods": dict(collections.Counter(s["method"])),
                      "error_types": dict(collections.Counter(s["error"]).most_common(8))}
    best_fixed = max(ARMS, key=lambda a: per_arm[a]["expected_success"])
    oracle = sum(max(v.values()) for v in expected.values()) / n
    wins = {a: sum(1 for v in expected.values() if v[a] > max(v[b] for b in ARMS if b != a)) for a in ARMS}
    spread = sum(1 for v in expected.values() if max(v.values()) - min(v.values()) >= 0.4)
    return {"n_tasks": n, "samples_per_arm": K, "per_arm": per_arm, "best_fixed_arm": best_fixed,
            "best_fixed_success": per_arm[best_fixed]["expected_success"], "oracle_success": oracle,
            "headroom_pp": 100 * (oracle - per_arm[best_fixed]["expected_success"]),
            "tasks_where_arm_is_strictly_best": wins, "tasks_with_spread_ge_0.4": spread}


def pilot(args):
    start = time.monotonic()
    generate_grade(args, "pilot")
    elapsed = max(time.monotonic() - start, 0.001)
    rows = reward_subset(args.work, "pilot")
    path = args.work / "pilot.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    elapsed = max(elapsed, old.get("pilot_seconds", 0.0))
    total = len(lines(args.work / "tasks.jsonl"))
    result = arm_summary(rows)
    result.update(pilot_seconds=elapsed,
                  estimated_full_minutes=round(elapsed * total / result["n_tasks"] / 60, 1))
    save(path, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def config_hash():
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def freeze(work):
    """파일럿 뒤에 config.json을 고정한다. 이 기록이 없으면 본실험(run)이 시작되지 않는다."""
    if not (work / "pilot.json").exists():
        raise ValueError("Run the pilot before freezing the configuration.")
    path = work / "config.frozen.json"
    record = {"config_sha256": config_hash(), "config": CONFIG, "config_path": CONFIG_PATH.name,
              "pilot_sha256": hashlib.sha256((work / "pilot.json").read_bytes()).hexdigest(),
              "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    if path.exists() and json.loads(path.read_text())["config_sha256"] != record["config_sha256"]:
        raise ValueError("config.json differs from the frozen record; use a new --work directory.")
    if not path.exists():
        save(path, record)
    print("Frozen configuration", record["config_sha256"])


def check_frozen(work):
    path = work / "config.frozen.json"
    if not path.exists():
        raise ValueError("Freeze the configuration after the pilot: python run.py freeze")
    if json.loads(path.read_text())["config_sha256"] != config_hash():
        raise ValueError("config.json changed after it was frozen; use a new --work directory.")


def check_numpy():
    """결과를 바이트 단위로 재현하려면 requirements.txt의 numpy가 필요하다. 버전이 다르면 수학 함수의 끝자리
    차이로 동률 처리(예: UCB1)가 달라져 일부 시드의 선택이 바뀔 수 있다."""
    pinned = next((line.split("==")[1].strip() for line in (ROOT / "requirements.txt").read_text().splitlines()
                   if line.startswith("numpy==")), None)
    import numpy
    if pinned and numpy.__version__ != pinned:
        print(f"WARNING: numpy {numpy.__version__} is not the pinned {pinned}; some seeds may choose differently "
              "and published results may not be reproduced exactly.", file=sys.stderr)


def analyze(args):
    check_numpy()
    work = args.work
    rows = reward_subset(work, "full")
    cache = work / "analysis_rewards.jsonl"
    save(cache, rows, jsonl=True)
    save(work / "run_meta.json", {"scope": "full", "arms": list(ARMS), "samples_per_arm": K,
                                 "task_counts": collections.Counter(r["split"] for r in rows
                                                                    if r["arm"] == ARMS[0] and r["sample"] == 0),
                                 "full_table": arm_summary(rows)})
    out = work / "results"
    common = ["--cache", cache, "--tasks", work / "tasks.jsonl", "--out", out]
    embeddings = work / "embeddings.npz"
    if embeddings.exists():
        common += ["--embeddings", embeddings]
    tool("learn", *common)
    tool("offline", *common)
    tool("supplement", *common)
    tool("multistep", "--cache", cache, "--tasks", work / "tasks.jsonl", "--out", out)
    tool("extra", *common, "--generations", work / "generations.jsonl", "--workers", str(min(args.workers, 16)))
    tool("bottleneck", *common, "--workers", str(min(args.workers, 16)))
    if CONFIG_PATH == ROOT / "config.json" and (args.ablation / "rewards.jsonl").is_file():
        tool("ablation", "analyze", "--work", args.ablation, "--main", work, "--out", out)
        tool("ablation", "swap", "--work", args.ablation, "--main", work, "--out", out,
             "--workers", str(min(args.workers, 16)))
    if CONFIG_PATH == ROOT / "config.json" and (args.repair / "rewards.jsonl").is_file():
        tool("repair_mdp", "--cache", cache, "--tasks", work / "tasks.jsonl", "--repairs", args.repair / "rewards.jsonl",
             "--out", out, "--workers", str(min(args.workers, 16)))
    if CONFIG_PATH == ROOT / "config.json" and (args.selfcheck / "executions.jsonl").is_file():
        tool("selfcheck", "analyze", "--main", work, "--work", args.selfcheck, "--out", out)
    tool("diagnose", "--work", work)
    tool("resplit", "--work", work, "--workers", str(min(args.workers, 16)))
    report(args)


def report(args):
    cmd = ["--work", args.work]
    for key in ("team", "repo", "contributions", "replication"):
        if getattr(args, key):
            cmd += ["--" + key, getattr(args, key)]
    tool("report", *cmd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["setup", "pilot", "freeze", "run", "analyze", "report"])
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--ablation", type=Path, default=ROOT / "work_ablation",
                   help="B2 응답과 채점 결과 (결과를 본 뒤 추가한 실험, 있으면 함수형 analyze에서 비교)")
    p.add_argument("--repair", type=Path, default=ROOT / "work_repair",
                   help="수정본 응답과 채점 결과 (src/repair.py, 있으면 함수형 analyze에서 수정 MDP를 학습)")
    p.add_argument("--selfcheck", type=Path, default=ROOT / "work_selfcheck",
                   help="입력 스크립트와 초안 실행 서명 (src/selfcheck.py, 있으면 함수형 analyze에서 실행 일치도 상태를 학습)")
    p.add_argument("--vendor", type=Path, default=ROOT / "vendor" / "runcodeeval")
    p.add_argument("--data", type=Path)
    p.add_argument("--exclude-ids", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", help="모델 commit (기본 모델이면 본실험에서 쓴 MODEL_REVISION)")
    p.add_argument("--image", default="codeeval-course-grader:local")
    p.add_argument("--batch-size", type=int, default=16, help="prompts per generation batch")
    p.add_argument("--workers", type=int, default=min(32, len(os.sched_getaffinity(0))))
    for key in ("team", "repo", "contributions"):
        p.add_argument("--" + key)
    p.add_argument("--replication", type=Path, help="replication work directory shown in the report")
    args = p.parse_args()
    if min(args.workers, args.batch_size) < 1:
        p.error("--workers and --batch-size must be positive")
    for key in ("work", "ablation", "repair", "selfcheck", "vendor", "data", "exclude_ids", "replication"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    # 작업 폴더 하나는 한 번에 한 파이프라인만 쓴다.
    with (args.work / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "setup":
            setup(args)
        elif args.stage == "report":
            report(args)
        elif args.stage == "pilot":
            hardware(args.work)
            pilot(args)
        elif args.stage == "freeze":
            freeze(args.work)
        elif args.stage == "run":
            check_frozen(args.work)
            hardware(args.work)
            generate_grade(args, "full")
            tool("embed", "--work", args.work, "--model", args.model,
                 *(["--revision", revision(args)] if revision(args) else []))
            analyze(args)
        else:
            check_frozen(args.work)
            analyze(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, BlockingIOError, subprocess.CalledProcessError) as exc:
        sys.exit(f"CodeEval project: {exc}")
