from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from ontology import MIGRATION_VERSION, normalized_record
from settings import PATHS


IGNORED = {"_ignored", "_logs", "_qc", "_reports", "__pycache__"}


def json_files(root: Path):
    return sorted(
        path for path in root.rglob("*.json")
        if not any(part.startswith(".") or part in IGNORED for part in path.relative_to(root).parts)
    )


def signature(data: dict) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_progress(path: Path) -> dict:
    if not path.exists():
        return {"version": MIGRATION_VERSION, "processed": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != MIGRATION_VERSION:
        raise RuntimeError("迁移进度版本不一致，请使用新的进度文件")
    return data


def atomic_write(path: Path, data: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def migrate(root: Path, state_dir: Path, dry_run: bool = False) -> dict:
    state_dir.mkdir(parents=True, exist_ok=True)
    progress_path = state_dir / "progress.json"
    log_path = state_dir / "events.jsonl"
    progress = load_progress(progress_path)
    counts = {"total": 0, "processed": 0, "skipped": 0, "failed": 0, "changed": 0}

    for path in json_files(root):
        counts["total"] += 1
        rel = path.relative_to(root).as_posix()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            before = signature(raw)
            done = progress["processed"].get(rel)
            if done and done.get("output_signature") == before:
                counts["skipped"] += 1
                continue
            normalized, changes = normalized_record(raw)
            after = signature(normalized)
            if before != after:
                counts["changed"] += 1
                if not dry_run:
                    atomic_write(path, normalized)
            counts["processed"] += 1
            event = {
                "time": datetime.now().isoformat(), "path": rel, "status": "ok",
                "input_signature": before, "output_signature": after,
                "change_fields": sorted(changes),
            }
            if not dry_run:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
                progress["processed"][rel] = event
                atomic_write(progress_path, progress)
        except Exception as error:
            counts["failed"] += 1
            event = {
                "time": datetime.now().isoformat(), "path": rel,
                "status": "failed", "error": str(error),
            }
            if not dry_run:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
    report = {
        **counts, "version": MIGRATION_VERSION, "dry_run": dry_run,
        "finished_at": datetime.now().isoformat(),
    }
    if not dry_run:
        atomic_write(state_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PATHS["dataset_root"])
    parser.add_argument("--state-dir", type=Path, default=PATHS["migration_dir"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(migrate(args.root.resolve(), args.state_dir.resolve(), args.dry_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
