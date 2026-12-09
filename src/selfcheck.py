"""실행 일치도 상태 실험 (결과를 본 뒤 설계, config_selfcheck.json은 입력 스크립트를 만들기 전에 고정).

정답 테스트 없이 계산할 수 있는 상태로 문제별 전략 선택이 나아지는지 본다.

    python src/selfcheck.py generate --main work --work work_selfcheck    # 문제마다 입력 스크립트 1개 (GPU)
    python src/selfcheck.py execute  --main work --work work_selfcheck    # 전략별 응답 0·1번을 그 스크립트로 실행 (Docker)
    python src/selfcheck.py analyze  --main work --work work_selfcheck --out work/results

1) 생성기에게 지문과 인터페이스만 주고, 함수를 구현하지 말고 입력 다섯 개로 호출하는 스크립트를 쓰게 한다.
2) 전략마다 본실험 응답 0·1번(초안 8개)을 그 스크립트로 실행해, 단계별 결과(반환값, 변수에 담긴 값, 예외, 출력,
   작업 폴더의 파일)의 서명을 남긴다.
   채점 이미지와 채점기와 같은 Docker 제한(네트워크 없음, 읽기 전용, CPU 1개, 512MB)에서 실행한다.
3) 전략마다 두 초안끼리의 일치(within), 다른 전략 초안과의 일치(consensus), 정상 반환 비율(ok)을 상태로 쓰고,
   보상·선택·평가에는 모든 전략의 응답 2~4번만 쓴다. 알고리즘 6종과 탐색 범위, 선택 절차는 본실험과 같다.
"""
import argparse
import ast
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra  # noqa: E402
import learn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config_selfcheck.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
IMAGE = "codeeval-course-grader:local"
PROBE_SAMPLES = (0, 1)
MAX_STEPS = 20
LIMITS = {"step_seconds": 3.0, "define_seconds": 5.0, "process_seconds": 90, "memory_bytes": 384 << 20}
SPLITS = ("train", "val", "test")
FENCE = re.compile(r"```[ \t]*([\w.+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)
TOP_LEVEL_AWAIT = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT


def read(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def config_sha():
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


# ---------- 1) 입력 스크립트

def prompt(task, problem_text):
    name = task["raw"]["name"]
    return f"{problem_text(task)}\n\n{CONFIG['arms']['S'].replace('{name}', name)}"


def script_steps(response, name):
    """(단계 소스 목록, 상태). 마지막 python 블록(없으면 파싱되는 응답 전체)의 최상위 문장들."""
    blocks = [(m.group(1).casefold(), m.group(2)) for m in FENCE.finditer(response)]
    python = [code for lang, code in blocks if lang in ("python", "py", "python3", "")]
    if python:
        source, status = python[-1], "fence"
    elif not blocks:
        source, status = response, "raw"
    else:
        return [], "no_python_block"
    try:
        tree = compile(source, "<script>", "exec", flags=ast.PyCF_ONLY_AST | TOP_LEVEL_AWAIT)
    except (SyntaxError, ValueError):
        return [], "unparsed"
    steps = [ast.unparse(node) for node in tree.body
             if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name)]
    return steps[:MAX_STEPS], status if steps else "empty"


def generate_stage(main, work, batch_size, limit=None):
    os.environ["CODEEVAL_CONFIG"] = str(CONFIG_PATH)        # generate.py가 이 설정의 샘플링과 K(=1)를 읽는다
    import generate
    import transformers

    revision = json.loads((main / "generation_config.json").read_text())["revision"]
    torch, tokenizer, loader, revision, device, dtype = generate.load_model(CONFIG["model"], revision)
    settings = {"schema": 2, "model": CONFIG["model"], "revision": revision,
                "chat_template_hash": generate.digest(tokenizer.chat_template), "config_sha256": config_sha(),
                "sampling": generate.SAMPLING, "pad_token_id": tokenizer.pad_token_id,
                "padding_side": tokenizer.padding_side, "dtype": str(dtype), "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None, "torch": str(torch.__version__),
                "transformers": transformers.__version__}
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "generation_config.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != settings:
        raise ValueError("generation settings differ from the existing cache; use a separate work directory")
    jobs, names, requested = {}, {}, []
    for task in sorted(read(main / "tasks.jsonl"), key=lambda t: t["task_id"]):
        names[task["task_id"]] = task["raw"]["name"]
        messages = [{"role": "user", "content": prompt(task, generate.problem_text)}]
        jobs[(task["task_id"], "S")] = tokenizer.apply_chat_template(messages, tokenize=False,
                                                                     add_generation_prompt=True)
        if limit is None or task["pilot"]:
            requested.append((task["task_id"], "S"))
    requested = requested[:limit] if limit is not None else requested
    cache = generate.read_cache(work / "generations.jsonl", jobs, generate.digest(settings))
    manifest.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if all((t, a, 0) in cache for t, a in requested):
        print(f"all {len(requested)} input scripts already generated")
        return
    model = loader()
    generate.checkpoint_batches(work, "input scripts", jobs, requested, cache, settings, batch_size,
                                lambda batch: generate.generate_batch(model, tokenizer, torch, batch, jobs, names,
                                                                      device))


# ---------- 2) 실행 (컨테이너 안)

def draft_runner():
    """새 Python 프로세스 안에서 실행: 초안 하나를 정의하고 단계를 차례로 실행해, 단계마다 표시 줄 하나를 쓴다."""
    import ast
    import asyncio
    import collections.abc
    import contextlib
    import hashlib
    import inspect
    import io
    import itertools
    import json
    import os
    import random
    import re
    import signal
    import sys

    job = json.loads(sys.stdin.read())
    marker = sys.__stdout__
    address = re.compile(r" at 0x[0-9a-fA-F]+")
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT

    class StepTimeout(BaseException):
        pass

    def on_alarm(signum, frame):
        raise StepTimeout()

    signal.signal(signal.SIGALRM, on_alarm)

    def settle(value):
        return asyncio.run(value) if inspect.iscoroutine(value) else value

    def short(text):
        return text if len(text) <= 2000 else hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()

    def canon(v, depth=0, consume=True):
        """consume=False(이름에 묶인 값)이면 반복자와 코루틴을 실행하지 않는다: 스크립트의 다음 단계가 쓸 수 있게."""
        if depth > 4:
            return "..."
        if v is None or isinstance(v, (bool, int, str, bytes)):
            return short(repr(v))
        if isinstance(v, float):
            return format(v, ".6g")
        if isinstance(v, (list, tuple)):
            return [type(v).__name__, [canon(x, depth + 1) for x in v[:50]], len(v)]
        if isinstance(v, dict):
            items = [[canon(k, depth + 1), canon(x, depth + 1)] for k, x in itertools.islice(v.items(), 50)]
            return [type(v).__name__, sorted(items, key=json.dumps), len(v)]
        if isinstance(v, (set, frozenset)):
            items = [canon(x, depth + 1) for x in itertools.islice(v, 50)]
            return [type(v).__name__, sorted(items, key=json.dumps), len(v)]
        if inspect.iscoroutine(v):
            return canon(settle(v), depth + 1) if consume else ["coroutine"]
        if isinstance(v, collections.abc.Iterator):
            return ["iterator", [canon(x, depth + 1) for x in itertools.islice(v, 50)] if consume else None]
        if callable(v):
            return ["callable", type(v).__name__]
        try:
            text = address.sub("", repr(v))
        except Exception:
            text = ""
        return [type(v).__name__, short(text)]

    namespace = {"__name__": "solution", "__builtins__": __builtins__}

    def files():
        """작업 폴더의 파일 목록과 내용 해시 (파일을 쓰는 함수의 동작도 서명에 넣는다)."""
        found = []
        for root, _, names in os.walk("."):
            for name in sorted(names):
                path = os.path.join(root, name)
                try:
                    with open(path, "rb") as handle:
                        found.append([path, hashlib.sha256(handle.read(1 << 20)).hexdigest()[:16]])
                except OSError:
                    found.append([path, "unreadable"])
        return sorted(found)[:50]

    def run(code, evaluate, seconds):
        """(종류, 값), 출력. 값은 식의 값(evaluate)과 이 단계가 새로 묶거나 바꾼 이름들의 값."""
        buffer = io.StringIO()
        before = dict(namespace)            # 참조를 잡아 두어 id가 재사용되지 않게 한다
        try:
            try:
                random.seed(0)
                signal.setitimer(signal.ITIMER_REAL, seconds)
                with contextlib.redirect_stdout(buffer):
                    value = settle(eval(code, namespace))
                    shown = canon(value) if evaluate else None
                    bound = [[k, canon(v, consume=False)] for k, v in sorted(namespace.items())
                             if not k.startswith("__") and (k not in before or before[k] is not v)]
                    result = ["ok", [shown, bound]]
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except StepTimeout:
            result = ["timeout", None]
        except BaseException as exc:
            result = ["exception", type(exc).__name__]
        return result, short(address.sub("", buffer.getvalue()))

    def emit(index, kind, value, printed):
        record = [index, kind, value, printed, files()]
        marker.write("@@SC@@" + json.dumps(record, ensure_ascii=False, default=str) + "\n")
        marker.flush()

    try:
        definition = compile(job["code"], "<solution>", "exec")
        (kind, value), _ = run(definition, False, job["define_seconds"])
    except BaseException as exc:
        kind, value = "exception", type(exc).__name__
    if kind != "ok":
        for index in range(len(job["steps"])):
            emit(index, "no_definition", value or kind, "")
        os._exit(0)
    for index, source in enumerate(job["steps"]):
        try:
            node = compile(source, "<step>", "exec", flags=ast.PyCF_ONLY_AST | flags).body[0]
            if isinstance(node, ast.Expr):
                code, evaluate = compile(ast.Expression(node.value), "<step>", "eval", flags=flags), True
            else:
                code, evaluate = compile(ast.Module([node], []), "<step>", "exec", flags=flags), False
        except BaseException as exc:
            emit(index, "exception", type(exc).__name__, "")
            continue
        (kind, value), printed = run(code, evaluate, job["step_seconds"])
        emit(index, kind, value, printed)
    os._exit(0)


def container_worker(payload=None):
    """컨테이너 안에서 실행: 초안마다 새 프로세스로 draft_runner를 돌리고 단계별 [종류, 서명 해시]를 모은다.
    payload를 주면(테스트) 결과를 돌려주고, 아니면 표준 입력에서 읽어 표준 출력에 쓴다."""
    import hashlib
    import json
    import resource
    import subprocess
    import sys
    import tempfile

    emit = payload is None
    if emit:
        payload = json.load(sys.stdin)
    limits, steps = payload["limits"], payload["steps"]
    job = {"steps": steps, "step_seconds": limits["step_seconds"], "define_seconds": limits["define_seconds"]}

    def cap():
        resource.setrlimit(resource.RLIMIT_AS, (limits["memory_bytes"], limits["memory_bytes"]))

    out = {}
    for draft, code in payload["drafts"]:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", payload["runner"]], input=json.dumps({**job, "code": code}),
                                      capture_output=True, text=True, errors="replace", cwd=tmp, preexec_fn=cap,
                                      timeout=limits["process_seconds"])
                printed = proc.stdout
            except subprocess.TimeoutExpired as exc:
                printed = exc.stdout or ""
                printed = printed.decode("utf-8", "replace") if isinstance(printed, bytes) else printed
        seen = {}
        for line in printed.splitlines():
            if line.startswith("@@SC@@"):
                try:
                    index, kind, value, shown, written = json.loads(line[len("@@SC@@"):])
                except (ValueError, TypeError):
                    continue
                if isinstance(index, int) and index not in seen:
                    text = json.dumps([kind, value, shown, written], sort_keys=True, ensure_ascii=False)
                    seen[index] = [kind, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]]
        out[draft] = [seen.get(i, ["killed", "killed"]) for i in range(len(steps))]
    if emit:
        print(json.dumps(out))
    return out


def payload_for(steps, drafts):
    return {"steps": steps, "drafts": drafts, "limits": LIMITS,
            "runner": inspect.getsource(draft_runner) + "\ndraft_runner()\n"}


def run_container(image_id, payload, timeout):
    """grade.py와 같은 Docker 제한으로 container_worker를 실행한다."""
    name = "codeeval-selfcheck-" + uuid.uuid4().hex
    cmd = ["docker", "run", "-i", "--rm", "--pull=never", "--name", name, "--init",
           "--network", "none", "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--pids-limit", "64", "--cpus", "1",
           "--memory", "512m", "--memory-swap", "512m", "--ulimit", "nofile=256:256",
           "--ulimit", "core=0:0", "--ulimit", "fsize=16777216:16777216", "--log-driver", "none",
           "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777", "--workdir", "/tmp",
           "--env", "HOME=/tmp", "--entrypoint", "python", image_id, "-I", "-c",
           inspect.getsource(container_worker) + "\ncontainer_worker()"]
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), text=True, capture_output=True, timeout=timeout,
                              errors="replace")
    except BaseException:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        raise
    if proc.returncode:
        raise RuntimeError(f"selfcheck container exit {proc.returncode}: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def execute_stage(main, work, workers, limit=None):
    import grade as grader

    image_id = grader.get_image_id(IMAGE)
    tasks = {t["task_id"]: t for t in read(main / "tasks.jsonl")}
    scripts = {g["task_id"]: g for g in read(work / "generations.jsonl")}
    settings = json.loads((work / "generation_config.json").read_text())
    if settings["config_sha256"] != config_sha():
        raise ValueError("input scripts were generated with a different config_selfcheck.json")
    drafts = {}
    for g in read(main / "generations.jsonl"):
        if g["sample"] in PROBE_SAMPLES:
            drafts.setdefault(g["task_id"], []).append([f"{g['arm']}{g['sample']}", g["code"]])
    path = work / "executions.jsonl"
    done = {r["task_id"]: r for r in read(path)} if path.is_file() else {}
    todo = [t for t in sorted(scripts) if t not in done]
    todo = todo[:limit] if limit is not None else todo

    def one(task_id):
        steps, status = script_steps(scripts[task_id]["raw_response"], tasks[task_id]["raw"]["name"])
        result = run_container(image_id, payload_for(steps, sorted(drafts[task_id])), timeout=900) if steps else \
            {d: [] for d, _ in drafts[task_id]}
        return {"task_id": task_id, "split": tasks[task_id]["split"], "script_status": status, "steps": steps,
                "signatures": result, "image_id": image_id, "config_sha256": config_sha()}

    with ThreadPoolExecutor(workers) as pool, path.open("a", encoding="utf-8") as handle:
        futures = [pool.submit(one, t) for t in todo]
        for count, future in enumerate(as_completed(futures), 1):
            handle.write(json.dumps(future.result(), ensure_ascii=False) + "\n")      # 끊겨도 이어서 실행
            handle.flush()
            if count % 25 == 0 or count == len(futures):
                print(f"executed {count}/{len(futures)} problems", flush=True)
    rows = sorted({r["task_id"]: r for r in read(path)}.values(), key=lambda r: r["task_id"])
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} problems executed; {sum(1 for r in rows if r['steps'])} with steps")


# ---------- 3) 상태와 학습

def agreement(signatures, arm_names):
    """전략별 (within, consensus, ok)와 초안별 일치도(다른 초안 7개와의 평균). 단계가 없으면 None."""
    keys = [f"{a}{s}" for a in arm_names for s in PROBE_SAMPLES]
    sig = {k: [h for _, h in signatures[k]] for k in keys}
    kinds = {k: [kind for kind, _ in signatures[k]] for k in keys}
    n = len(sig[keys[0]])
    if n == 0:
        return None
    same = lambda a, b: float(np.mean([x == y for x, y in zip(sig[a], sig[b])]))
    out = {}
    for arm in arm_names:
        own = [f"{arm}{s}" for s in PROBE_SAMPLES]
        others = [k for k in keys if k[:-1] != arm]
        out[arm] = {"within": same(*own), "consensus": float(np.mean([same(o, k) for o in own for k in others])),
                    "ok": float(np.mean([kind == "ok" for o in own for kind in kinds[o]]))}
    draft = {k: float(np.mean([same(k, j) for j in keys if j != k])) for k in keys}
    return {"arms": out, "drafts": draft}


def sc_vector(signatures, arm_names):
    agree = agreement(signatures, arm_names)
    if agree is None:
        return [1.0, 1.0] + [0.0] * (3 * len(arm_names))
    return [1.0, 0.0] + [agree["arms"][a][f] for f in ("within", "consensus", "ok") for a in arm_names]


def sc_names(arm_names):
    return ["intercept", "no_steps"] + [f"{f}_{a}" for f in ("within", "consensus", "ok") for a in arm_names]


def expected_over_ties(scores, values):
    """행마다 점수가 가장 높은 열들(동률 포함)의 values 평균 (동률이면 그중 무작위로 고르는 규칙의 기댓값)."""
    top = scores >= scores.max(axis=1, keepdims=True) - 1e-12
    return (values * top).sum(axis=1) / top.sum(axis=1)


def environment(data, arm_names, executions):
    """상태 F1, SC, F1+SC, P2, F1+P2와 응답 2~4번만 남긴 보상 텐서 (특징은 학습 분할로 표준화)."""
    k = data["train"]["partial"].shape[2]
    keep = [s for s in range(k) if s not in PROBE_SAMPLES]
    probe_index = [[arm_names.index(key[:-1]), int(key[-1])] for key in
                   [f"{a}{s}" for a in arm_names for s in PROBE_SAMPLES]]
    env = {}
    for split in SPLITS:
        part = data[split]
        sc = np.asarray([sc_vector(executions[t]["signatures"], arm_names) for t in part["id"]])
        p2 = part["partial"][:, :, list(PROBE_SAMPLES)].mean(axis=2)
        f1 = part["raw"]["F1"]
        consensus = np.asarray([[a["consensus"] for a in (agreement(executions[t]["signatures"], arm_names) or
                                                         {"arms": {b: {"consensus": 0.0} for b in arm_names}})["arms"].values()]
                                for t in part["id"]])
        drafts = []
        for t in part["id"]:
            agree = agreement(executions[t]["signatures"], arm_names)
            drafts.append([agree["drafts"][f"{a}{s}"] if agree else 0.0 for a in arm_names for s in PROBE_SAMPLES])
        probe_correct = np.stack([part["correct"][:, a, s] for a, s in probe_index], axis=1)
        env[split] = {"id": part["id"], "group": part["group"],
                      **{key: part[key][:, :, keep] for key in ("partial", "correct", "tokens")},
                      "raw_extra": {"F1": f1, "SC": sc, "F1+SC": np.hstack([f1, sc[:, 1:]]),
                                    "P2": np.hstack([np.ones((len(p2), 1)), p2]), "F1+P2": np.hstack([f1, p2])},
                      "consensus": consensus, "draft_agreement": np.asarray(drafts), "probe_correct": probe_correct}
    for name in env["train"]["raw_extra"]:
        scaled, _ = learn.standardize(env["train"]["raw_extra"][name],
                                      [env[s]["raw_extra"][name] for s in ("val", "test")])
        for split, x in zip(SPLITS, scaled):
            env[split].setdefault("x", {})[name] = x
    return env


def fit_select(env, sets, n_arms):
    """방법마다 검증 기대 정답률(동률이면 부분 점수)이 가장 높은 설정, 그 가중치(시드 5개), F1만 쓴 최선 설정."""
    train_set, val = env["train"], env["val"]
    chosen, f1_only = {}, {}
    for method, configs in learn.grids(sets).items():
        for cfg in configs:
            feats = cfg.get("features", "F1")
            weights, vals = {}, []
            for seed in learn.SEEDS:
                w, _ = learn.train(method, cfg, train_set["x"][feats], train_set["partial"], seed)
                weights[seed] = w
                res = learn.score(val, learn.choose(method, w, val["x"][feats], seed, n_arms))
                vals.append((res["success"].mean(), res["partial"].mean()))
            key = tuple(float(v) for v in np.mean(vals, axis=0))
            if method not in chosen or key > chosen[method][0]:
                chosen[method] = (key, cfg, weights)
            if feats == "F1" and (method not in f1_only or key > f1_only[method][0]):
                f1_only[method] = (key, cfg, weights)
    return chosen, f1_only


def on_test(env, method, cfg, weights, n_arms):
    test = env["test"]
    feats = cfg.get("features", "F1")
    success = test["correct"].mean(axis=2)
    picks = [learn.choose(method, weights[s], test["x"][feats], s, n_arms) for s in learn.SEEDS]
    return np.mean([success[np.arange(len(a)), a] for a in picks], axis=0), np.concatenate(picks)


def method_rows(state, env, chosen, f1_only, refs, arm_names, extra_refs):
    n_arms = len(arm_names)
    test = env["test"]
    interval = learn.bootstrap(test["group"])
    wide = learn.bootstrap(test["group"], draws=learn.ADJUSTED_DRAWS)
    level = 1 - 0.05 / len(chosen)
    representative = max(learn.CONTEXTUAL, key=lambda m: chosen[m][0])
    rows, values = [], {}
    for method, (key, cfg, weights) in chosen.items():
        value, picks = on_test(env, method, cfg, weights, n_arms)
        values[method] = value
        f1_value = on_test(env, method, *f1_only[method][1:], n_arms)[0] if method in f1_only else value
        lo, hi = interval(value)
        row = {"state": state, "method": method, "setting": json.dumps(cfg, sort_keys=True),
               "features": cfg.get("features", "none"), "representative": method == representative,
               "val_success_rate": key[0], "test_success_rate": float(value.mean()), "ci_low": lo, "ci_high": hi}
        for label, ref in (("rule", refs["rule"]), ("baseline", refs["baseline"]), ("uniform", refs["uniform"]),
                           ("F1_only", f1_value), *extra_refs):
            c = extra.compare(interval, value, ref)
            row[f"diff_vs_{label}"], row[f"diff_vs_{label}_ci_low"], row[f"diff_vs_{label}_ci_high"] = \
                c["difference"], c["ci_low"], c["ci_high"]
        row["diff_vs_rule_adj_low"], row["diff_vs_rule_adj_high"] = wide(value - refs["rule"], level=level)
        for a, name in enumerate(arm_names):
            row[f"rate_{name}"] = float(np.mean(picks == a))
        rows.append(row)
    return rows, representative, values


def references(env, n_arms):
    """검증으로 정한 기준선(최고 고정 전략)과 단순 규칙(최하위 전략 제외, 기댓값). 평가 분할의 문제별 정답률."""
    val = env["val"]
    key = [(val["correct"][:, a].mean(), val["partial"][:, a].mean()) for a in range(n_arms)]
    best, worst = max(range(n_arms), key=lambda a: key[a]), min(range(n_arms), key=lambda a: key[a])
    s = env["test"]["correct"].mean(axis=2)
    return {"baseline": s[:, best], "rule": s[:, [a for a in range(n_arms) if a != worst]].mean(axis=1),
            "uniform": s.mean(axis=1), "oracle": s.max(axis=1)}, best, worst


def coverage(executions, arm_names):
    rows = list(executions.values())
    with_steps = [r for r in rows if r["steps"]]
    statuses = {}
    for r in rows:
        statuses[r["script_status"]] = statuses.get(r["script_status"], 0) + 1
    kinds = {}
    for r in with_steps:
        for sig in r["signatures"].values():
            for kind, _ in sig:
                kinds[kind] = kinds.get(kind, 0) + 1
    agree = [agreement(r["signatures"], arm_names) for r in with_steps]
    return {"problems": len(rows), "with_steps": len(with_steps), "script_status": statuses,
            "mean_steps": float(np.mean([len(r["steps"]) for r in with_steps])) if with_steps else 0.0,
            "step_kinds": kinds,
            "all_eight_agree_on_every_step": int(sum(min(a["drafts"].values()) == 1.0 for a in agree)),
            **{f"mean_{f}_{arm}": float(np.mean([a["arms"][arm][f] for a in agree]))
               for f in ("within", "consensus", "ok") for arm in arm_names}}


def analyze(cache, tasks_path, executions_path, out):
    data, arm_names, _ = learn.load(cache, tasks_path)
    n_arms = len(arm_names)
    executions = {r["task_id"]: r for r in read(executions_path)}
    env = environment(data, arm_names, executions)
    refs, best, worst = references(env, n_arms)
    test = env["test"]
    interval = learn.bootstrap(test["group"])
    success = test["correct"].mean(axis=2)

    # 학습 없는 참고선: 일치도가 가장 높은 전략(규칙), 같은 비용으로 일치도가 가장 높은 초안을 그대로 제출
    sc_rule = expected_over_ties(test["consensus"], success)
    mbr = expected_over_ties(test["draft_agreement"], test["probe_correct"])

    chosen, f1_only = fit_select(env, ["F1", "SC", "F1+SC"], n_arms)
    rows, representative, values = method_rows("SC", env, chosen, f1_only, refs, arm_names, [("sc_rule", sc_rule)])
    p_chosen, p_f1 = fit_select(env, ["F1", "P2", "F1+P2"], n_arms)
    p_rows, p_representative, _ = method_rows("P2", env, p_chosen, p_f1, refs, arm_names, [])
    cv_rows = extra.draft_cv(env, arm_names, ["F1", "SC", "F1+SC"])

    primary = extra.compare(interval, values[representative], refs["rule"])
    significant = [r["method"] for r in rows if r["diff_vs_rule_adj_low"] > 0]
    meta = {"note": CONFIG["note"], "config_sha256": config_sha(),
            "probe_drafts": f"samples {PROBE_SAMPLES} of every strategy", "reward_samples": "samples 2-4",
            "feature_names": sc_names(arm_names), "representative": representative,
            "primary": {"comparison": "representative vs rule", "representative_success": float(values[representative].mean()),
                        **primary},
            "significant_vs_rule_bonferroni": significant,
            "baseline": arm_names[best], "rule_excludes": arm_names[worst],
            **{f"{k}_success": float(v.mean()) for k, v in refs.items()},
            "sc_rule_success": float(sc_rule.mean()),
            "sc_rule_vs": {k: extra.compare(interval, sc_rule, refs[k]) for k in ("rule", "baseline")},
            "same_cost_draft_selection_success": float(mbr.mean()),
            "same_cost_draft_selection_vs_rule": extra.compare(interval, mbr, refs["rule"]),
            "positive_control": {"state": "P2 = mean partial score of samples 0 and 1 (uses the tests)",
                                 "representative": p_representative,
                                 **{k: v for k, v in next(r for r in p_rows if r["representative"]).items()
                                    if k.startswith(("test_success", "diff_vs_rule", "features"))}},
            "cv_best": {f: max((r for r in cv_rows if r["features"] == f),
                               key=lambda r: np.mean([v for k, v in r.items() if k.startswith("cv_r2")]))
                        for f in ("F1", "SC", "F1+SC")},
            "coverage": coverage(executions, arm_names)}
    out.mkdir(parents=True, exist_ok=True)
    learn.write_csv(out / "selfcheck.csv", rows + p_rows)
    learn.write_csv(out / "selfcheck_cv.csv", cv_rows)
    (out / "selfcheck.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("generate", "execute", "analyze"))
    parser.add_argument("--main", type=Path, default=ROOT / "work")
    parser.add_argument("--work", type=Path, default=ROOT / "work_selfcheck")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, help="only this many pilot (training) problems: format check")
    args = parser.parse_args()
    main_dir, work = args.main.resolve(), args.work.resolve()
    if args.stage == "generate":
        generate_stage(main_dir, work, args.batch_size, args.limit)
    elif args.stage == "execute":
        execute_stage(main_dir, work, args.workers, args.limit)
    else:
        meta = analyze(main_dir / "analysis_rewards.jsonl", main_dir / "tasks.jsonl", work / "executions.jsonl",
                       (args.out or main_dir / "results").resolve())
        print(json.dumps({k: meta[k] for k in ("representative", "primary", "significant_vs_rule_bonferroni",
                                                "sc_rule_success", "same_cost_draft_selection_success")}, indent=2))


if __name__ == "__main__":
    main()
