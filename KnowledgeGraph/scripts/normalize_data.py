import json
import re
import shutil
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "all_desc"
MANIFEST = BASE_DIR / "data" / "normalize_manifest.json"
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp"]
NORMAL_DIR = re.compile(r"^\d{4}_.+(?:_\d{2})?$")
OLD_DIR = re.compile(r"^(?:opera_)?(\d{1,4})(?:_.+)?_v?(\d{1,2})$|^(\d+)_.*_(\d+)$")


def clean(value, fallback):
    value = str(value or fallback).strip().strip("《》")
    value = re.sub(r"[\\/:*?\"<>|\s]+", "", value)
    return value[:40] or fallback


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def is_data_dir(path):
    if not path.is_dir() or path.name.startswith("_") or path.name.startswith("."):
        return False
    return any(child.suffix.lower() == ".json" for child in path.rglob("*.json"))


def number_version(path, fallback_index):
    if NORMAL_DIR.fullmatch(path.name):
        return path.name.split("_", 1)[0], "01"
    match = OLD_DIR.fullmatch(path.name)
    if match:
        number = match.group(1) or match.group(3)
        version = match.group(2) or match.group(4)
        return f"{int(number):04d}", f"{int(version):02d}"
    return f"{fallback_index:04d}", "01"


def find_image(json_path, item):
    candidates = []
    image_path = item.get("image_path") if isinstance(item, dict) else None
    if image_path:
        candidates.append(DATA_ROOT / str(image_path))
    for ext in IMAGE_EXTS:
        candidates.append(json_path.with_suffix(ext))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def existing_ref(value):
    if not value:
        return None
    path = (DATA_ROOT / str(value)).resolve()
    return path if path.is_file() else None


def unique_path(path):
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"cannot allocate target path: {path}")


def move_file(src, dst):
    dst = unique_path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return dst


def archive_misc(root):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = root / "_ignored" / f"misc_{stamp}"
    moved = 0
    for path in list(root.iterdir()):
        if path.name == "_ignored" or NORMAL_DIR.fullmatch(path.name):
            continue
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(unique_path(target / path.name)))
        moved += 1
    return moved


def normalize():
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(DATA_ROOT)
    data_dirs = [path for path in sorted(DATA_ROOT.iterdir()) if is_data_dir(path)]
    normalized = [path for path in data_dirs if NORMAL_DIR.fullmatch(path.name)]
    if data_dirs and len(normalized) == len(data_dirs):
        print("all_desc already uses normalized data folders")
        print(f"archived misc entries: {archive_misc(DATA_ROOT)}")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_root = DATA_ROOT / f"_normalized_{stamp}"
    ignored = DATA_ROOT / "_ignored" / f"source_{stamp}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    ignored.mkdir(parents=True, exist_ok=True)

    manifest = {"created_at": datetime.now().isoformat(), "items": [], "skipped": []}
    folder_counts = {}
    for folder_index, folder in enumerate(data_dirs, 1):
        number, version = number_version(folder, folder_index)
        first_opera = ""
        json_files = sorted(path for path in folder.rglob("*.json") if "_ignored" not in path.parts)
        for json_path in json_files:
            try:
                first_opera = read_json(json_path).get("opera") or first_opera
                if first_opera:
                    break
            except (OSError, ValueError, TypeError):
                pass
        target_folder_name = f"{number}_{clean(first_opera, '未知剧目')}"
        folder_counts.setdefault(target_folder_name, 0)
        for json_path in json_files:
            try:
                item = read_json(json_path)
            except (OSError, ValueError, TypeError) as error:
                manifest["skipped"].append({"json": str(json_path), "reason": str(error)})
                continue
            if not isinstance(item, dict) or not item.get("role"):
                manifest["skipped"].append({"json": str(json_path), "reason": "missing role"})
                continue
            image = find_image(json_path, item)
            if not image:
                manifest["skipped"].append({"json": str(json_path), "reason": "missing image"})
                continue

            folder_counts[target_folder_name] += 1
            role = clean(item.get("role"), "未知角色")
            stem = f"img_{folder_counts[target_folder_name]:06d}_{role}"
            target_folder = tmp_root / target_folder_name
            target_image = move_file(image, target_folder / f"{stem}{image.suffix.lower()}")

            target_crop_dir = target_folder / stem
            head = existing_ref(item.get("head_crop_path"))
            clothing = existing_ref(item.get("clothing_crop_path"))
            if head:
                move_file(head, target_crop_dir / f"head{head.suffix.lower()}")
                item["head_crop_path"] = f"{target_folder_name}/{stem}/head{head.suffix.lower()}"
            else:
                item["head_crop_path"] = ""
            if clothing:
                move_file(clothing, target_crop_dir / f"clothing{clothing.suffix.lower()}")
                item["clothing_crop_path"] = f"{target_folder_name}/{stem}/clothing{clothing.suffix.lower()}"
            else:
                item["clothing_crop_path"] = ""

            item["image_path"] = f"{target_folder_name}/{target_image.name}"
            item["source_json_path"] = str(json_path)
            target_json = target_folder / f"{stem}.json"
            write_json(target_json, item)
            manifest["items"].append({
                "old_json": str(json_path),
                "new_json": f"{target_folder_name}/{target_json.name}",
                "new_image": item["image_path"],
                "role": item.get("role", ""),
                "opera": item.get("opera", ""),
            })

    for folder in data_dirs:
        shutil.move(str(folder), str(unique_path(ignored / folder.name)))
    for folder in sorted(tmp_root.iterdir()):
        shutil.move(str(folder), str(DATA_ROOT / folder.name))
    tmp_root.rmdir()

    write_json(MANIFEST, manifest)
    print(f"normalized items: {len(manifest['items'])}")
    print(f"skipped items: {len(manifest['skipped'])}")
    print(f"old folders moved to: {ignored}")
    print(f"archived misc entries: {archive_misc(DATA_ROOT)}")


if __name__ == "__main__":
    normalize()
