"""published/ 폴더를 만든다: GPU 없이 분석을 재현할 캐시, 결과, 발표 자료를 복사.

    python src/publish.py --work work --name function --report
    python src/publish.py --work work_class --name class
    python src/publish.py --work work_ablation --name ablation --cache-only
    python src/publish.py --work work_repair --name repair --cache-only
    python src/publish.py --work work_selfcheck --name selfcheck --cache-only
"""
import argparse
import gzip
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ["tasks.jsonl", "splits.json", "pilot.json", "config.frozen.json", "rewards.jsonl", "embeddings.npz",
         "failures.jsonl", "generation_config.json", "grade_reference.json", "source.json",
         "requirements.actual.txt"]
CACHE_ONLY = ["rewards.jsonl", "generation_config.json", "runner_crashes.json",   # 결과를 본 뒤 추가한 생성: B2, 수정본,
              "executions.jsonl", "frozen.json"]                                    # 입력 스크립트와 실행 서명


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--report", action="store_true", help="also copy the PPTX/PDF report")
    parser.add_argument("--cache-only", action="store_true",
                        help="generated responses and grades or executions only (B2, repairs, input scripts)")
    args = parser.parse_args()
    work, out = args.work.resolve(), ROOT / "published" / args.name
    if out.exists():
        shutil.rmtree(out)
    cache = out if args.cache_only else out / "cache"
    cache.mkdir(parents=True)
    for name in CACHE_ONLY if args.cache_only else CACHE:
        if (work / name).is_file():
            shutil.copy2(work / name, cache / name)
    source = cache / "source.json"
    if source.is_file():                    # 로컬 경로가 저장소에 들어가지 않게 한다.
        record = json.loads(source.read_text(encoding="utf-8"))
        data = Path(record.get("data", ""))
        if data.is_absolute() and data.is_relative_to(ROOT):
            record["data"] = str(data.relative_to(ROOT))
        source.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    manifest = cache / "generation_config.json"
    if manifest.is_file():                  # 장비 이름은 공개본에 넣지 않는다 (분석에는 쓰지 않음).
        record = json.loads(manifest.read_text(encoding="utf-8"))
        record.pop("gpu", None)
        manifest.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (work / "generations.jsonl").open("rb") as src, gzip.GzipFile(cache / "generations.jsonl.gz",
                                                                       "wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    if not args.cache_only:
        shutil.copytree(work / "results", out / "results")
    if args.report:
        dest = ROOT / "published" / "report"
        dest.mkdir(parents=True, exist_ok=True)
        for path in (work / "report").glob("project_report.*"):
            shutil.copy2(path, dest / path.name)
    print(out)


if __name__ == "__main__":
    main()
