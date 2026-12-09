"""CodeEval 문제를 실험용으로 준비한다 (표준 라이브러리만 사용).

범위(객체 종류, 난이도)와 분할 규칙은 config.json에서 읽는다. 문제 지문과 정답 코드의
메타데이터만 쓰고 모델 출력은 읽지 않는다.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("CODEEVAL_CONFIG", ROOT / "config.json")).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

# F1: 직접 정한 특징 7개
FEATURE_NAMES = ["intercept", "log1p_word_count", "parameter_count", "empty_or_single",
                 "ordering", "duplicates", "error_handling"]
KEYWORDS = [
    {"empty", "none", "single", "singleton", "zero"},
    {"order", "ordered", "ordering", "sort", "sorted", "ascending", "descending"},
    {"duplicate", "duplicates", "unique", "distinct", "repeated"},
    {"exception", "exceptions", "invalid", "error", "errors", "raise", "raises"},
]
# F2: 주제·난이도와, 지문·인터페이스에서 찾는 단서를 추가
CUES = {
    "cue_generator": {"yield", "yields", "generator", "generators", "iterator", "iterate", "lazily"},
    "cue_async": {"async", "asynchronous", "await", "asyncio", "thread", "threads", "concurrent",
                  "concurrently", "parallel", "lock"},
    "cue_file_io": {"file", "files", "path", "paths", "directory", "json", "csv", "read", "write"},
    "cue_decorator": {"decorator", "decorate", "wraps", "wrapper"},
    "cue_return_collection": {"list", "dict", "dictionary", "tuple", "set", "mapping"},
    "cue_string": {"string", "strings", "str", "text", "characters", "format", "formatted"},
    "cue_numeric": {"number", "numbers", "integer", "integers", "float", "sum", "average", "round"},
    "cue_example": {"example", "e", "g", "such", "like"},
}
SPLITS = ("train", "val", "test")


def eligible_objects():
    return {str(o).casefold() for o in CONFIG["data"]["objects"]}


def eligible_levels():
    return {str(level) for level in CONFIG["data"]["complexity"]}


def entrypoint(row):
    """공개 시그니처만 만든다. 데코레이터, docstring, 본문은 넣지 않는다."""
    tree = ast.parse(row["canonical_solution"])
    name = str(row.get("name", "")).strip()
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    matches = [node for node in functions if node.name == name]
    if len(matches) != 1:
        raise ValueError("canonical entry point missing or ambiguous")
    function = matches[0]
    args = function.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults

    def annotation(node):
        # 호출, 컴프리헨션, 람다 등은 임의 코드가 될 수 있어 허용하지 않는다.
        allowed = (ast.Name, ast.Attribute, ast.Subscript, ast.Tuple, ast.List, ast.Constant,
                   ast.BinOp, ast.BitOr, ast.Load, ast.Starred)
        if node is None or not all(isinstance(n, allowed) for n in ast.walk(node)):
            return ""
        if any(isinstance(n, ast.Constant) and isinstance(n.value, str) and
               not re.fullmatch(r"[\w., |\[\]-]{1,80}", n.value) for n in ast.walk(node)):
            return ""
        value = ast.unparse(node)
        return value if len(value) <= 120 else ""

    def parameter(arg, default):
        hint = annotation(arg.annotation)
        label = f"{arg.arg}: {hint}" if hint else arg.arg
        if default is None:
            return label
        if isinstance(default, ast.Constant) and len(repr(default.value)) <= 48:
            return label + "=" + repr(default.value)
        return label + "=..."

    parameters = []
    for index, (arg, default) in enumerate(zip(positional, defaults), 1):
        parameters.append(parameter(arg, default))
        if index == len(args.posonlyargs):
            parameters.append("/")
    if args.vararg:
        parameters.append("*" + parameter(args.vararg, None))
    elif args.kwonlyargs:
        parameters.append("*")
    parameters.extend(parameter(arg, default) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        parameters.append("**" + parameter(args.kwarg, None))
    prefix = "async def" if isinstance(function, ast.AsyncFunctionDef) else "def"
    count = len(positional) + len(args.kwonlyargs) + bool(args.vararg) + bool(args.kwarg)
    result_type = annotation(function.returns)
    suffix = f" -> {result_type}" if result_type else ""
    return f"{prefix} {function.name}({', '.join(parameters)}){suffix}:", count



def class_interface(row):
    """클래스는 원 논문 프롬프트처럼 이름만 공개한다 (메서드 시그니처는 설계 힌트가 됨)."""
    tree = ast.parse(row["canonical_solution"])
    name = str(row.get("name", "")).strip()
    matches = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError("canonical entry point missing or ambiguous")
    return f"class {name}:", 0


def valid_task(row):
    kind = str(row.get("object", "")).strip().casefold()
    if kind not in eligible_objects():
        raise ValueError(f"object type {kind!r} outside scope")
    if str(row.get("complexity", "")).strip() not in eligible_levels():
        raise ValueError("difficulty outside scope")
    statement = row.get("problem")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("missing problem")
    if not isinstance(row.get("canonical_solution"), str):
        raise ValueError("missing canonical solution")
    tests = row.get("tests")
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except json.JSONDecodeError as exc:
            raise ValueError("invalid tests JSON") from exc
    if not isinstance(tests, list) or not tests:
        raise ValueError("missing test cases")
    try:
        interface, count = class_interface(row) if kind == "class" else entrypoint(row)
    except SyntaxError as exc:
        raise ValueError("invalid canonical Python syntax") from exc
    words = re.findall(r"[^\W\d_]+", statement.casefold())
    wordset = set(words) | set(re.findall(r"[^\W\d_]+", interface.casefold()))
    features = [1.0, math.log1p(len(words)), float(count)]
    features.extend(float(bool(wordset & group)) for group in KEYWORDS)
    return {"task_id": str(row["task_id"]), "problem": statement, "interface": interface,
            "topic": str(row.get("topic", "")), "complexity": int(row["complexity"]),
            "x": features, "raw": row}


def extra_features(task, topics):
    """F2 추가 특징. 지문, 공개 인터페이스, 데이터셋 메타데이터만 사용."""
    statement, interface = task["problem"], task["interface"]
    words = set(re.findall(r"[^\W\d_]+", statement.casefold()))
    names, values = [], []
    for topic in topics:
        names.append("topic=" + topic)
        values.append(float(task["topic"] == topic))
    for level in (2, 3):
        names.append(f"complexity={level}")
        values.append(float(task["complexity"] == level))
    for name, group in CUES.items():
        names.append(name)
        values.append(float(bool(words & group)))
    signature = interface.split("(", 1)[1] if "(" in interface else ""
    structure = {
        "interface_annotated": float(":" in signature.rsplit(")", 1)[0] or "->" in interface),
        "interface_defaults": float("=" in signature),
        "interface_varargs": float("*" in signature),
        "interface_async": float(interface.startswith("async ")),
        "quoted_literals": math.log1p(len(re.findall(r"'[^']*'|\"[^\"]*\"|`[^`]*`", statement))),
        "digits": math.log1p(len(re.findall(r"\d+", statement))),
        "sentences": math.log1p(len(re.findall(r"[.!?](?:\s|$)", statement))),
    }
    names.extend(structure)
    values.extend(structure.values())
    return names, values


def normalized_words(task):
    """대소문자, 구두점, 숫자 표기, 요구 함수 이름은 무시하고 단어열로 바꾼다."""
    text = task["problem"].casefold()
    name = str(task["raw"]["name"]).casefold()
    text = re.sub(r"\b" + re.escape(name) + r"\b", " entrypoint ", text)
    text = re.sub(r"`[^`\n]+`", " identifier ", text)
    return tuple(re.findall(r"[^\W\d_]+|\d+", re.sub(r"\b\d+\b", " number ", text)))


def distinct_tasks(tasks, excluded):
    # 중복 그룹에서는 ID가 가장 작은 문제 하나만 남긴다 (점수와 무관한 기준).
    tasks.sort(key=lambda item: item["task_id"])
    words = [normalized_words(t) for t in tasks]
    wordsets = [set(w) for w in words]
    pairs = [set(zip(w, w[1:])) for w in words]
    parents = list(range(len(tasks)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for j, right in enumerate(words):
        for i in range(j):
            left = words[i]
            related = left == right
            if not related and left and right and min(len(left), len(right)) >= 0.75 * max(len(left), len(right)):
                common = len(wordsets[i] & wordsets[j])
                if common >= 0.6 * len(wordsets[i] | wordsets[j]):
                    bigrams = pairs[i] | pairs[j]
                    related = (bool(bigrams) and len(pairs[i] & pairs[j]) >= 0.80 * len(bigrams))
                    if not related:
                        related = SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.88
            if related:
                a, b = root(i), root(j)
                parents[max(a, b)] = min(a, b)
    selected, groups = [], {}
    for i, task in enumerate(tasks):
        first = root(i)
        group = tasks[first]["task_id"]
        groups[task["task_id"]] = group
        if i == first:
            task["group"] = group
            selected.append(task)
        else:
            excluded.append({"task_id": task["task_id"], "reason": "near-duplicate", "representative": group})
    return selected, groups




def replace_text(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)




def make_splits(tasks, seed):
    """(주제, 난이도)로 층화한 50/20/30 분할.

    주제, 난이도, 시드 난수 순으로 정렬한 뒤 config.json의 10칸 패턴을 차례로 적용한다.
    파일럿 문제는 학습 분할에서 시드로 뽑는다.
    """
    rng = random.Random(seed)
    tasks = sorted(tasks, key=lambda t: t["task_id"])
    key = {t["task_id"]: rng.random() for t in tasks}
    ordered = sorted(tasks, key=lambda t: (t["topic"], t["complexity"], key[t["task_id"]]))
    pattern = CONFIG["split"]["pattern"]
    if set(pattern) != set(SPLITS):
        raise ValueError("split pattern must use train, val and test")
    for i, task in enumerate(ordered):
        task["split"] = pattern[i % len(pattern)]
    train = [t for t in ordered if t["split"] == "train"]
    size = min(int(CONFIG["split"]["pilot_size"]), len(train))
    pilot = {t["task_id"] for t in random.Random(seed + 1).sample(train, size)}
    for task in ordered:
        task["pilot"] = task["task_id"] in pilot
    return ordered


def prepare(data, work, seed, exclude_ids=None):
    if not data.is_dir():
        raise ValueError(f"dataset directory missing: {data}; run the official dataset/download.py first")
    if work.resolve().is_relative_to(data.resolve()):
        raise ValueError("choose a --work directory outside the source --data directory")
    files = sorted(data.rglob("*.jsonl"))
    if not files:
        raise ValueError(f"no official JSONL files under {data}; pass the extracted dataset directory")
    rows, hashes, excluded = {}, {}, []
    totals = 0
    for path in files:
        content = path.read_bytes()
        hashes[str(path.relative_to(data))] = hashlib.sha256(content).hexdigest()
        for line_no, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            totals += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or not str(row.get("task_id") or "").strip():
                raise ValueError(f"{path}:{line_no}: missing task_id")
            key = str(row["task_id"])
            if key in rows:
                if row != rows[key]:
                    raise ValueError(f"{path}:{line_no}: conflicting source rows for task_id {key!r}")
                excluded.append({"task_id": key, "reason": "repeated identical ID"})
            else:
                rows[key] = row
    audited = {}
    if exclude_ids is not None:
        for line in exclude_ids.read_text(encoding="utf-8-sig").splitlines():
            text = line.split("#", 1)
            task_id = text[0].strip()
            if task_id:
                audited[task_id] = text[1].strip() if len(text) > 1 else "audited reference exclusion"
        unknown = sorted(set(audited) - rows.keys())
        if unknown:
            raise ValueError(f"unknown task_id in {exclude_ids}: {', '.join(unknown[:8])}")
    tasks = []
    for key, row in rows.items():
        if key in audited:
            excluded.append({"task_id": key, "reason": "audited reference exclusion", "detail": audited[key]})
            continue
        try:
            tasks.append(valid_task(row))
        except ValueError as exc:
            excluded.append({"task_id": key, "reason": str(exc)})
    distinct, groups = distinct_tasks(tasks, excluded)
    topics = sorted({t["topic"] for t in distinct})
    extra_names = None
    for task in distinct:
        extra_names, values = extra_features(task, topics)
        task["x2"] = task["x"] + values
    selected = make_splits(distinct, seed)
    ids = {split: [t["task_id"] for t in selected if t["split"] == split] for split in SPLITS}
    manifest = {"seed": seed, "config_data": CONFIG["data"], "config_split": CONFIG["split"],
                "source_sha256": hashes, "source_rows": totals, "unique_ids": len(rows),
                "eligible_before_deduplication": len(tasks), "distinct_eligible": len(distinct),
                "feature_names": {"F1": FEATURE_NAMES, "F2": FEATURE_NAMES + extra_names},
                "topics": topics, "splits": ids,
                "pilot": [t["task_id"] for t in selected if t["pilot"]], "groups": groups,
                "split_strata": {split: dict(Counter(f"{t['topic']}|c{t['complexity']}" for t in selected
                                                     if t["split"] == split)) for split in SPLITS},
                "excluded_counts": dict(Counter(e["reason"] for e in excluded)), "excluded": excluded}
    work.mkdir(parents=True, exist_ok=True)
    replace_text(work / "tasks.jsonl", "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in selected))
    replace_text(work / "splits.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(selected)} of {totals} rows: " +
          ", ".join(f"{split}={len(ids[split])}" for split in SPLITS) +
          f", pilot={len(manifest['pilot'])}. See {work / 'splits.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Official extracted CodeEval JSONL directory")
    parser.add_argument("--work", type=Path, required=True, help="Directory for tasks.jsonl and splits.json")
    parser.add_argument("--seed", type=int, default=CONFIG["split"]["seed"])
    parser.add_argument("--exclude-ids", type=Path,
                        help="Audited source exclusions, one task ID per line, optional '# reason'")
    options = parser.parse_args()
    try:
        prepare(options.data, options.work, options.seed, options.exclude_ids)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"prepare: {exc}\n")
