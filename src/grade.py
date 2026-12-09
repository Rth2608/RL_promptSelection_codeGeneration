"""Run the official RunCodeEval CLI in disposable Docker containers.

Build first (from the course project):
  docker build -f src/Dockerfile.grader -t codeeval-course-grader:local vendor/runcodeeval/runcodeeval
No submitted code runs in the host Python process. A reference-only run needs tasks.jsonl only.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

IMAGE = "codeeval-course-grader:local"
CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))
ARMS = tuple(CONFIG["arms"])
K = int(CONFIG["sampling"]["samples_per_arm"])


def container_worker(upstream="/opt/runcodeeval/main.py"):
    """Executed inside Docker. Pass each case's unmodified ctx and assertion to upstream."""
    import json
    import re
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    job = json.load(sys.stdin)
    raw, code = job["benchmark"], job["code"]
    topic = str(raw["topic"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", topic):
        topic = "problems"
    model = "course-" + job["arm"]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        bench, solution, output = base / "bench", base / model, base / "output"
        bench.mkdir()
        solution.mkdir()
        (bench / (topic + ".jsonl")).write_text(json.dumps(raw) + "\n", encoding="utf-8")
        candidate = {"model": model, "task_id": raw["task_id"], "candidate_solution": code}
        (solution / (topic + ".jsonl")).write_text(json.dumps(candidate) + "\n", encoding="utf-8")
        cmd = [sys.executable, upstream, "--benchmark", str(bench), "--solutions", str(solution),
               "--output", str(output)]
        with (base / "official.log").open("w+b") as log:
            run = subprocess.run(cmd, cwd=tmp, stdout=log, stderr=subprocess.STDOUT)
            files = list(output.rglob("test_results.jsonl"))
            if run.returncode or len(files) != 1:
                log.seek(max(0, log.tell() - 1800))
                raise RuntimeError(f"RunCodeEval returned {run.returncode}, reports={len(files)}: "
                                   + log.read().decode(errors="replace"))
        with files[0].open(encoding="utf-8") as report:
            rows = [json.loads(line) for line in report if line.strip()]
        if len(rows) != 1 or str(rows[0].get("task_id")) != str(raw["task_id"]):
            raise RuntimeError("Official result has the wrong task ID or row count.")
        row = rows[0]
        # Emit only the fields needed downstream. Official error metadata may include test context.
        result = {key: row.get(key) for key in ("task_id", "tests_passed", "total_tests",
                                                "all_tests_passed", "error_type")}
        details = row.get("test_details", [])
        result["test_details"] = []
        if isinstance(details, list):
            for detail in details[:20]:
                encoded = json.dumps(detail, ensure_ascii=False)
                result["test_details"].append(detail if len(encoded) <= 2000 else encoded[:2000])
        print(json.dumps(result))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(value)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def write_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError(f"Duplicate key {key} in input; reconcile before grading.")
        result[key] = row
    return result


def tests_for(raw):
    tests = raw["tests"]
    if isinstance(tests, str):
        tests = json.loads(tests)
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"Missing test cases for {raw['task_id']}")
    return tests


def check_result(result, task_id, count):
    passed, total = result["tests_passed"], result["total_tests"]
    if (str(result["task_id"]) != str(task_id) or type(passed) is not int or type(total) is not int
            or total != count or not 0 <= passed <= total):
        raise RuntimeError(f"Unexpected RunCodeEval counts for {task_id}, expected {count}: {str(result)[:900]}")
    if type(result["all_tests_passed"]) is not bool or result["all_tests_passed"] != (passed == count):
        raise RuntimeError(f"Inconsistent official success flag for {task_id}: {str(result)[:900]}")
    return {"passed": passed, "total": count, "error_type": result.get("error_type"),
            "test_details": result.get("test_details", [])}


def run_container(image_id, payload, timeout):
    name = "codeeval-course-" + uuid.uuid4().hex
    cmd = ["docker", "run", "-i", "--rm", "--pull=never", "--name", name, "--init",
           "--network", "none", "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--pids-limit", "64", "--cpus", "1",
           "--memory", "512m", "--memory-swap", "512m", "--ulimit", "nofile=256:256",
           "--ulimit", "core=0:0", "--ulimit", "fsize=16777216:16777216", "--log-driver", "none",
           "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777", "--workdir", "/tmp",
           "--env", "HOME=/tmp", "--entrypoint", "python", image_id, "-I", "-c",
           inspect.getsource(container_worker) + "\ncontainer_worker()"]
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), text=True, capture_output=True,
                              timeout=timeout, errors="replace")
    except BaseException:
        # Killing a Docker client alone can leave the server-side container running.
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=30)
        raise
    if proc.returncode:
        raise RuntimeError(f"Docker/official runner exit {proc.returncode}: {proc.stderr[-2500:]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The grading container returned no usable result.") from exc


def score(task, generation, arm, work, image_id, version, *, cached_only=False):
    raw, task_id = task["raw"], task["task_id"]
    if str(raw["task_id"]) != str(task_id):
        raise ValueError(f"Inconsistent original task ID for {task_id}")
    count = len(tests_for(raw))
    candidate = generation["code"]
    if not isinstance(candidate, str):
        raise ValueError(f"Expected code string for {task_id}/{arm}")
    provenance = {field: generation.get(field) for field in ("model", "revision", "settings_hash", "prompt_hash")}
    key = digest([version, image_id, raw, arm, candidate, provenance])
    cache = work / ".grade-cache" / (key + ".json")
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("cache_key") != key or cached["total"] != count or not 0 <= cached["passed"] <= count:
            raise ValueError(f"Invalid grade cache for {task_id}/{arm}: {cache}")
        return cached
    if cached_only:
        return None
    if not candidate.strip() and arm != "reference":
        result = {"total": count, "passed": 0, "error_type": "NoCompletionError", "test_details": []}
    else:
        # Upstream expects a JSON-encoded test list. Keep every case unchanged.
        # Supply the same nonempty placeholder to upstream on candidate and reference runs.
        # This keeps the reference implementation out of candidate containers.
        benchmark = {name: raw[name] for name in ("task_id", "name", "problem", "topic", "object", "complexity")}
        benchmark.update(canonical_solution="# Reference implementation withheld during grading.",
                         tests=json.dumps(tests_for(raw)))
        try:
            result = check_result(run_container(image_id, {"benchmark": benchmark, "code": candidate,
                                  "arm": arm}, 90 + 65 * count), task_id, count)
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            # A candidate that hangs past the hard wall-clock limit, or that the sandbox kills
            # (e.g. out of memory: SIGKILL -9 / exit 137), fails every test, as in any real grader.
            # References never take this path: they must pass, so their failures still stop the run.
            message = str(exc)
            hard_timeout = isinstance(exc, subprocess.TimeoutExpired)
            killed = "RunCodeEval returned -9" in message or "runner exit 137" in message
            if arm == "reference" or not (hard_timeout or killed):
                raise
            result = {"total": count, "passed": 0, "test_details": [],
                      "error_type": "HardTimeout" if hard_timeout else "KilledByResourceLimit"}
    result.update(task_id=task_id, arm=arm, cache_key=key, grader_image=image_id, grader_sha256=version)
    result.update({k: v for k, v in provenance.items() if v is not None})
    # Recheck failed references on a retry to distinguish nondeterministic/infrastructure failures.
    if arm != "reference" or result["passed"] == count:
        write_json(cache, result)
    return result


def get_image_id(name):
    proc = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", name],
                          text=True, capture_output=True, timeout=30)
    if proc.returncode or not proc.stdout.startswith("sha256:"):
        raise RuntimeError(f"Grader image unavailable ({name}). Build src/Dockerfile.grader first. "
                           + proc.stderr.strip()[:700])
    return proc.stdout.strip()


def run_jobs(jobs, work, workers, image_id, version):
    results, errors = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score, task, gen, arm, work, image_id, version):
                   (task["task_id"], arm, gen.get("sample", 0)) for task, gen, arm in jobs}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
    return results, errors


def grade(work, scope, workers, image, reference_only=False):
    all_tasks = read_jsonl(work / "tasks.jsonl")
    indexed(all_tasks, ("task_id",))
    selected = [task for task in all_tasks if scope == "full" or task[scope]]
    if not selected:
        raise ValueError(f"No selected tasks for scope {scope}.")
    if workers < 1:
        raise ValueError("workers must be positive")
    image_id = get_image_id(image)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    jobs = [(t, {"code": t["raw"]["canonical_solution"]}, "reference") for t in selected]
    references, errors = run_jobs(jobs, work, workers, image_id, version)
    failures = [r for r in references.values() if r["passed"] != r["total"]]
    issues = [{"task_id": k[0], "arm": k[1], "sample": k[2], "error": msg} for k, msg in errors.items()]
    write_json(work / "grade_reference.json", {
        "scope": scope, "image": image_id, "grader_sha256": version, "n": len(selected),
        "passed": len(references) - len(failures), "failed_reference": failures, "runner_errors": issues,
    })
    if failures or errors:
        raise RuntimeError("Reference preflight failed. Inspect grade_reference.json, fix dependencies "
                           "or audit the affected IDs before preparing a new split.")
    if reference_only:
        print(f"Reference checks passed for {len(selected)} {scope} tasks.")
        return
    gens = indexed(read_jsonl(work / "generations.jsonl"), ("task_id", "arm", "sample"))
    keys = [(t["task_id"], a, s) for t in selected for a in ARMS for s in range(K)]
    missing = [key for key in keys if key not in gens]
    if missing:
        raise ValueError(f"Missing {len(missing)} generations, first entries: {missing[:12]}")
    by_id = {t["task_id"]: t for t in selected}
    jobs = [(by_id[key[0]], gens[key], key[1]) for key in keys]
    outcomes, errors = run_jobs(jobs, work, workers, image_id, version)
    issues = [{"task_id": k[0], "arm": k[1], "sample": k[2], "error": msg} for k, msg in errors.items()]
    write_json(work / "grade_errors.json", {"scope": scope, "errors": issues})
    if errors:
        raise RuntimeError("Grading interrupted. Inspect grade_errors.json. Repeat the same command "
                           "after recovery to reuse finished jobs.")
    rows = []
    # An accumulated export makes full -> pilot reruns reversible. Never start
    # grading out-of-scope tasks here. Export cached complete task tables only
    # when the current reference, candidates, input data and grader still match.
    for task in all_tasks:
        task_id = task["task_id"]
        if task_id not in by_id:
            ref = {"code": task["raw"]["canonical_solution"]}
            if not score(task, ref, "reference", work, image_id, version, cached_only=True):
                continue
        table = []
        for arm in ARMS:
            for sample in range(K):
                gen = gens.get((task_id, arm, sample))
                if gen is None:
                    break
                result = outcomes.get((task_id, arm, sample)) or score(
                    task, gen, arm, work, image_id, version, cached_only=True)
                if result is None:
                    break
                if type(gen["tokens"]) is not int or gen["tokens"] < 0:
                    raise ValueError(f"Invalid generated token count for {task_id}/{arm}/{sample}")
                row = {k: result[k] for k in ("task_id", "arm", "passed", "total", "error_type")}
                row.update(sample=sample, split=task["split"], group=task["group"], tokens=gen["tokens"],
                           truncated=bool(gen.get("truncated")), extract_method=gen.get("extract_method"))
                table.append(row)
        if len(table) == len(ARMS) * K:
            rows.extend(table)
    atomic_text(work / "rewards.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"Graded scope {scope}. Wrote {len(rows)} accumulated task/arm/sample scores to {work / 'rewards.jsonl'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scope", choices=("pilot", "full"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--reference-only", action="store_true", help="Check canonical solutions before generation.")
    args = parser.parse_args()
    with (args.work / ".grade.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Only publish the requested scope when every job succeeds. Preserve the last
        # complete snapshot separately while a changed candidate/image is regraded.
        previous = args.work / "rewards.jsonl"
        if not args.reference_only and previous.is_file():
            os.replace(previous, args.work / ".previous-rewards.jsonl")
        grade(args.work, args.scope, args.workers, args.image, args.reference_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Grading stopped: {exc}")
