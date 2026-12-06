from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OPERA_ROOT = BASE.parent
SOURCE = OPERA_ROOT / "qinqiang" / "角色去重精选_去水印_desc"
DATASET = BASE / "data" / "dataset"
JINGJU = DATASET / "jingju_desc"
QIN = DATASET / "qinqiang_desc"
MANIFEST = BASE / "data" / "qinqiang_import_manifest.json"
PATH_KEYS = ("image_path", "head_crop_path", "clothing_crop_path")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prefixed(value: str, prefix: str) -> str:
    value = str(value or "").replace("\\", "/").lstrip("/")
    return value if value.startswith(prefix + "/") else (f"{prefix}/{value}" if value else "")


def update_records(root: Path, prefix: str, genre: str, namespace_ids: bool) -> int:
    changed = 0
    for path in sorted(root.rglob("*.json")):
        if any(part.startswith("_") or part.startswith(".") for part in path.relative_to(DATASET).parts):
            continue
        item = read_json(path)
        before = json.dumps(item, ensure_ascii=False, sort_keys=True)
        for key in PATH_KEYS:
            if item.get(key):
                item[key] = prefixed(item[key], prefix)
        item["genre"] = genre
        item["data_source"] = prefix
        if namespace_ids:
            for key in ("role_id", "appearance_id"):
                if item.get(key) and not str(item[key]).startswith(prefix + ":"):
                    item[key] = f"{prefix}:{item[key]}"
        after = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if before != after:
            write_json(path, item)
            changed += 1
    return changed


def create_link(name: str, target: Path) -> None:
    link = BASE / name
    if link.is_symlink() or link.exists():
        if link.is_symlink() and os.readlink(link) == str(target.relative_to(BASE)):
            return
        raise RuntimeError(f"refusing to replace existing path: {link}")
    os.symlink(str(target.relative_to(BASE)), link, target_is_directory=True)


def import_data() -> dict:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Qin source not found: {SOURCE}")
    DATASET.mkdir(parents=True, exist_ok=True)
    moved = []
    JINGJU.mkdir(exist_ok=True)

    for child in sorted(DATASET.iterdir()):
        if child.name in {"jingju_desc", "qinqiang_desc"} or child.name.startswith("_") or not child.is_dir():
            continue
        if not any(child.rglob("*.json")):
            continue
        target = JINGJU / child.name
        if target.exists():
            raise RuntimeError(f"Jingju target already exists: {target}")
        shutil.move(str(child), str(target))
        moved.append(child.name)

    if not QIN.exists():
        shutil.copytree(SOURCE, QIN)
    elif not QIN.is_dir():
        raise RuntimeError(f"Qin target is not a directory: {QIN}")

    jingju_changed = update_records(JINGJU, "jingju_desc", "京剧", False)
    qin_changed = update_records(QIN, "qinqiang_desc", "秦腔", True)

    old_link = BASE / "all_desc"
    if old_link.is_symlink():
        old_link.unlink()
    elif old_link.exists():
        raise RuntimeError(f"refusing to replace non-symlink all_desc: {old_link}")
    create_link("jingju_desc", JINGJU)
    create_link("qinqiang_desc", QIN)

    result = {
        "finished_at": datetime.now().isoformat(),
        "source": str(SOURCE),
        "dataset_root": str(DATASET),
        "jingju_root": str(JINGJU),
        "qinqiang_root": str(QIN),
        "moved_jingju_folders": len(moved),
        "jingju_changed_json": jingju_changed,
        "qinqiang_changed_json": qin_changed,
        "jingju_json": len(list(JINGJU.rglob("*.json"))),
        "qinqiang_json": len(list(QIN.rglob("*.json"))),
        "jingju_link": str(BASE / "jingju_desc"),
        "qinqiang_link": str(BASE / "qinqiang_desc"),
    }
    MANIFEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(import_data(), ensure_ascii=False, indent=2))
