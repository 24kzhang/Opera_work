import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
KG_FILE = BASE_DIR / "data" / "knowledge_graph.json"
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp"]
IGNORED_PARTS = {"_ignored", "_logs", "_qc", "_reports", "__pycache__"}

INDEX_FIELDS = [
    "genre", "role_category", "role_subtype", "costume_type",
    "costume_color_primary", "costume_color_secondary", "costume_pattern",
    "costume_formality", "headdress_type", "headdress_color", "makeup_type",
    "face_pattern", "face_color", "beard_type", "scene_type", "scene_mood",
    "scene_time", "gender", "age_group", "view_angle", "composition",
    "emotion", "body_type", "action_type", "quality_grade",
    "character_type_generic", "朝代",
]
STATS_FIELDS = [
    "genre", "role_category", "role_subtype", "costume_type",
    "costume_color_primary", "headdress_type", "makeup_type", "scene_type",
    "scene_mood", "gender", "age_group", "emotion", "body_type",
    "action_type", "quality_grade", "view_angle", "composition", "朝代",
]
PATH_FIELDS = ["image_path", "head_crop_path", "clothing_crop_path"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def ignored(path):
    return any(part.startswith(".") or part in IGNORED_PARTS for part in path.parts)


def rel(root, path):
    return path.resolve().relative_to(root).as_posix()


def resolve_path(root, json_path, value, required=False):
    candidates = []
    if value:
        value = str(value).replace("\\", "/").strip()
        candidates.append(root / value)
        candidates.append(json_path.parent / Path(value).name)
    if required:
        for ext in IMAGE_EXTS:
            candidates.append(json_path.with_suffix(ext))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def infer_role_from_name(path):
    stem = path.stem
    if "_" in stem:
        role = stem.rsplit("_", 1)[-1].strip()
        if role and not role.isdigit():
            return role
    return ""


def normalize_record(root, json_path, warnings):
    try:
        item = load_json(json_path)
    except (OSError, ValueError, TypeError) as error:
        warnings.append(f"skip {json_path}: {error}")
        return None
    if not isinstance(item, dict):
        warnings.append(f"skip {json_path}: JSON is not an object")
        return None

    role = str(
        item.get("role")
        or item.get("character_name")
        or item.get("name")
        or item.get("人物名称")
        or item.get("角色")
        or infer_role_from_name(json_path)
    ).strip()
    head = resolve_path(
        root,
        json_path,
        item.get("head_crop_path") or item.get("head_image") or item.get("头部图片"),
    )
    clothing = resolve_path(
        root,
        json_path,
        item.get("clothing_crop_path")
        or item.get("clothing_image")
        or item.get("服装图片"),
    )
    image = resolve_path(
        root,
        json_path,
        item.get("image_path") or item.get("main_image") or item.get("人物图片"),
        required=True,
    )
    image = image or head or clothing
    if not image or not role:
        warnings.append(f"skip {json_path}: missing usable image or role")
        return None

    item["role"] = role
    item["opera"] = str(
        item.get("opera")
        or item.get("opera_name")
        or item.get("play")
        or item.get("剧名")
        or item.get("剧目")
        or ""
    ).strip()
    item["image_path"] = rel(root, image)
    item["head_crop_path"] = rel(root, head) if head else ""
    item["clothing_crop_path"] = rel(root, clothing) if clothing else ""
    aliases = item.get("character_aliases", item.get("aliases", []))
    if isinstance(aliases, str):
        aliases = [
            value.strip()
            for value in aliases.replace("，", ",").replace("、", ",").split(",")
            if value.strip()
        ]
    item["character_aliases"] = aliases if isinstance(aliases, list) else []
    if "has_multiple_characters" not in item:
        item["has_multiple_characters"] = False
    return item


def find_json_files(root):
    return sorted(
        path for path in root.rglob("*.json")
        if not ignored(path.relative_to(root))
    )


def load_images(root):
    images = []
    warnings = []
    seen = set()
    for path in find_json_files(root):
        item = normalize_record(root, path, warnings)
        if not item:
            continue
        image_path = item["image_path"]
        if image_path in seen:
            warnings.append(f"skip {path}: duplicate image_path {image_path}")
            continue
        seen.add(image_path)
        images.append(item)
    return images, warnings


def add_index(index, field, value, path):
    values = value if isinstance(value, list) else [value]
    for current in values:
        if current not in (None, "", "无"):
            index[field][str(current)].append(path)


def build_kg(data_root):
    root = Path(data_root).resolve()
    images, warnings = load_images(root)

    characters = defaultdict(
        lambda: {"aliases": set(), "operas": set(), "image_paths": []}
    )
    operas = defaultdict(
        lambda: {"folders": set(), "characters": set(), "image_paths": []}
    )
    type_index = {field: defaultdict(list) for field in INDEX_FIELDS}

    for image in images:
        path = image["image_path"]
        role = image["role"].strip()
        opera = image.get("opera", "").strip()
        char = characters[role]
        char["image_paths"].append(path)
        aliases = image.get("character_aliases", [])
        if not isinstance(aliases, list):
            aliases = [aliases]
        char["aliases"].update(
            str(alias).strip() for alias in aliases
            if alias and str(alias).strip() != role
        )
        if opera:
            char["operas"].add(opera)
            item = operas[opera]
            item["folders"].add(path.split("/", 1)[0])
            item["characters"].add(role)
            item["image_paths"].append(path)
        for field in INDEX_FIELDS:
            add_index(type_index, field, image.get(field), path)

    character_index = {
        name: {
            "aliases": sorted(info["aliases"]),
            "operas": sorted(info["operas"]),
            "image_paths": info["image_paths"],
        }
        for name, info in characters.items()
    }
    alias_index = {
        alias: name
        for name, info in character_index.items()
        for alias in [name, *info["aliases"]]
    }
    opera_index = {
        name: {
            "folders": sorted(info["folders"]),
            "characters": sorted(info["characters"]),
            "image_paths": info["image_paths"],
        }
        for name, info in operas.items()
    }

    nodes = []
    edges = []
    for name, info in opera_index.items():
        nodes.append({
            "id": f"opera:{name}", "name": name, "type": "opera",
            "image_count": len(info["image_paths"]),
            "character_count": len(info["characters"]),
        })
        edges.extend({
            "source": f"opera:{name}", "target": f"char:{role}",
            "relation": "HAS_CHARACTER",
        } for role in info["characters"])
    for name, info in character_index.items():
        nodes.append({
            "id": f"char:{name}", "name": name, "type": "character",
            "image_count": len(info["image_paths"]),
            "opera_count": len(info["operas"]),
            "aliases": info["aliases"][:5],
        })

    statistics = {}
    for field in STATS_FIELDS:
        counter = Counter()
        for image in images:
            value = image.get(field)
            values = value if isinstance(value, list) else [value]
            counter.update(str(v) for v in values if v not in (None, "", "无"))
        statistics[field] = dict(counter.most_common(20))
    statistics["top_characters"] = Counter(
        image["role"] for image in images
    ).most_common(20)

    single_paths = [
        image["image_path"]
        for image in images
        if image.get("has_multiple_characters") is False
    ]
    return {
        "metadata": {
            "total_images": len(images),
            "single_person_images": len(single_paths),
            "total_characters": len(character_index),
            "total_operas": len(opera_index),
            "total_aliases": len(alias_index),
            "skipped_json_files": len(warnings),
            "warnings": warnings[:200],
            "build_time": datetime.now().isoformat(),
            "dataset_root": str(root),
        },
        "images": images,
        "character_index": character_index,
        "alias_index": alias_index,
        "single_person_paths": single_paths,
        "type_index": {field: dict(values) for field, values in type_index.items()},
        "opera_index": opera_index,
        "statistics": statistics,
        "graph": {"nodes": nodes, "edges": edges},
    }


def main():
    from settings import CONFIG
    config = CONFIG
    configured = os.getenv("OPERA_DATA_ROOT", config["paths"]["dataset_root"])
    root = Path(sys.argv[1] if len(sys.argv) > 1 else configured)
    if not root.is_absolute():
        root = BASE_DIR / root
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    print(f"Building knowledge graph from: {root.resolve()}")
    kg = build_kg(root)
    write_json(KG_FILE, kg)
    meta = kg["metadata"]
    print(f"Knowledge graph saved to: {KG_FILE}")
    print(f"Images: {meta['total_images']} (single person: {meta['single_person_images']})")
    print(f"Characters: {meta['total_characters']}, operas: {meta['total_operas']}, aliases: {meta['total_aliases']}")
    print(f"Skipped/warnings: {meta['skipped_json_files']}")


if __name__ == "__main__":
    main()
