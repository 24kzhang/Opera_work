import json
import re
from pathlib import Path

import requests
from settings import PATHS

BASE_DIR = Path(__file__).resolve().parents[1]
KG_FILE = Path(PATHS["graph_json"])
IMAGE_KIND_MAP = {
    "main_image": "原图",
    "head_image": "头部",
    "clothing_image": "服装",
}

FIELDS = {
    "opera": 12,
    "role_category": 12,
    "role_subtype": 14,
    "character_type": 18,
    "character_type_generic": 18,
    "costume_type": 22,
    "costume_color_primary": 14,
    "costume_color_secondary": 7,
    "costume_pattern": 10,
    "costume_formality": 7,
    "headdress_type": 12,
    "makeup_type": 10,
    "face_pattern": 8,
    "face_color": 7,
    "beard_type": 7,
    "scene_type": 22,
    "scene_mood": 12,
    "emotion": 10,
    "action_type": 8,
    "gender": 8,
    "age_group": 5,
}
PART_FIELDS = {
    "head": {
        "role_category": 10,
        "role_subtype": 14,
        "character_type": 14,
        "character_type_generic": 14,
        "headdress_type": 26,
        "makeup_type": 22,
        "face_pattern": 16,
        "face_color": 12,
        "beard_type": 12,
        "gender": 6,
        "age_group": 5,
        "emotion": 5,
    },
    "clothing": {
        "role_category": 10,
        "role_subtype": 14,
        "character_type": 14,
        "character_type_generic": 14,
        "costume_type": 28,
        "costume_color_primary": 20,
        "costume_color_secondary": 10,
        "costume_pattern": 14,
        "costume_formality": 10,
        "gender": 5,
        "action_type": 4,
    },
}
PART_TEXT_FIELDS = {
    "head": ["headwear", "face", "description", "key_visual_features", "similarity_tags"],
    "clothing": ["clothing", "description", "key_visual_features", "similarity_tags"],
}
TEXT_FIELDS = [
    "genre", "description", "clothing", "headwear", "face", "action", "props",
    "scene_description", "similarity_tags", "key_visual_features",
]
_kg = None
_config = None


def _load(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _data():
    global _kg, _config
    if _kg is None:
        _kg = _load(KG_FILE)
    if _config is None:
        from settings import CONFIG
        _config = CONFIG
    return _kg, _config


def _fallback(prompt, kg):
    result = {
        "character": None, "opera": None, "role_category": None,
        "role_subtype": None, "character_type": [],
        "character_type_generic": None, "costume_type": None,
        "costume_color_primary": None, "costume_color_secondary": None,
        "costume_pattern": None, "costume_formality": None,
        "headdress_type": None, "makeup_type": None,
        "face_pattern": None, "face_color": None, "beard_type": None,
        "scene_type": None,
        "scene_mood": None, "emotion": None, "action_type": None,
        "gender": None, "age_group": None, "keywords": [],
    }
    aliases = sorted(kg["alias_index"], key=len, reverse=True)
    for alias in aliases:
        if alias in prompt:
            result["character"] = kg["alias_index"][alias]
            break

    keyword_fields = {
        "role_category": ["旦角", "净角", "丑角"],
        "role_subtype": [
            "老生", "武生", "小生", "青衣", "花旦", "刀马旦",
            "武旦", "老旦", "花脸", "架子花脸",
        ],
        "costume_type": [
            "蟒", "靠", "帔", "褶", "宫装", "箭袖", "开氅",
            "官服", "袄裤", "短打",
        ],
        "costume_color_primary": [
            "黑", "红", "黄", "蓝", "绿", "白", "紫", "粉",
        ],
        "scene_type": [
            "帐中", "战场", "法场", "登殿", "家中", "公堂", "营寨",
        ],
        "gender": ["男", "女"],
        "age_group": ["老年", "中年", "青年", "少年"],
    }
    for field, values in keyword_fields.items():
        result[field] = next((value for value in values if value in prompt), None)
    result["role_category"] = {
        "旦角": "旦", "净角": "净", "丑角": "丑",
    }.get(result["role_category"], result["role_category"])
    if result["role_subtype"]:
        result["role_category"] = {
            "青衣": "旦", "花旦": "旦", "刀马旦": "旦",
            "武旦": "旦", "老旦": "旦", "花脸": "净",
            "架子花脸": "净",
        }.get(result["role_subtype"], "生")
    return result


def _analyze(prompt, kg, config):
    analysis = _fallback(prompt, kg)
    system = """你是戏曲人物三视图参考图检索器。把提示词解析为JSON，只输出JSON。
字段：character、opera、role_category、role_subtype、character_type（数组）、
character_type_generic、costume_type、costume_color_primary、
costume_color_secondary、costume_pattern、costume_formality、
headdress_type、makeup_type、face_pattern、face_color、beard_type、scene_type、
scene_mood、emotion、action_type、gender、age_group、keywords（数组）。
character只填明确出现的人名；战胜、战败、出征、落难等状态放入keywords，
并尽量映射到scene_mood、emotion、action_type。无法判断的字段填null或空数组。"""
    try:
        from bailian_client import chat_completion, message_text
        response = chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=0.1, response_format={"type": "json_object"},
        )
        content = message_text(response)
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            parsed = json.loads(match.group())
            analysis.update({
                key: value for key, value in parsed.items()
                if value not in (None, "", [])
            })
    except (requests.RequestException, KeyError, ValueError) as error:
        print(f"[search] prompt analysis fallback: {error}")

    aliases = kg["alias_index"]
    exact = next(
        (alias for alias in sorted(aliases, key=len, reverse=True)
         if alias in prompt),
        None,
    )
    if exact:
        analysis["character"] = aliases[exact]
    else:
        character = analysis.get("character")
        analysis["character"] = aliases.get(character)
    return analysis


def _same(left, right):
    if not left or not right:
        return False
    left_values = left if isinstance(left, list) else [left]
    right_values = right if isinstance(right, list) else [right]
    for first in left_values:
        for second in right_values:
            first = str(first).replace("色", "").strip()
            second = str(second).replace("色", "").strip()
            if first == second or first in second or second in first:
                return True
    return False


def _text(image):
    values = []
    for field in TEXT_FIELDS:
        value = image.get(field, "")
        values.extend(value if isinstance(value, list) else [value])
    return " ".join(str(value) for value in values if value)


def _score(image, analysis, character_hit):
    score = 100 if character_hit else 0
    reasons = ["角色名命中"] if character_hit else []
    for field, weight in FIELDS.items():
        value = analysis.get(field)
        if _same(image.get(field), value):
            score += weight
            reasons.append(f"{field}匹配")

    searchable = _text(image)
    keyword_hits = [
        word for word in analysis.get("keywords", [])
        if word and str(word) in searchable
    ]
    score += min(len(keyword_hits), 5) * 5
    reasons.extend(f"关键词匹配({word})" for word in keyword_hits[:3])
    score += {"A": 9, "B": 5, "C": 1}.get(image.get("quality_grade"), 3)
    score += {"全身": 8, "中景": 4, "半身": 2}.get(
        image.get("composition"), 0
    )
    score += {"正面": 3, "半侧面": 2, "侧面": 1}.get(
        image.get("view_angle"), 0
    )
    return score, reasons


def _score_part(image, analysis, part):
    score = 0
    reasons = []
    for field, weight in PART_FIELDS[part].items():
        if _same(image.get(field), analysis.get(field)):
            score += weight
            reasons.append(f"{field}匹配")
    searchable = " ".join(
        str(value)
        for field in PART_TEXT_FIELDS[part]
        for value in (
            image.get(field, [])
            if isinstance(image.get(field, []), list)
            else [image.get(field, "")]
        )
        if value
    )
    keyword_hits = [
        str(word)
        for word in analysis.get("keywords", [])
        if word and str(word) in searchable
    ]
    score += min(len(keyword_hits), 5) * 5
    reasons.extend(f"关键词匹配({word})" for word in keyword_hits[:3])
    score += {"A": 8, "B": 5, "C": 2}.get(image.get("quality_grade"), 3)
    score += {"正面": 4, "半侧面": 2, "侧面": 1}.get(image.get("view_angle"), 0)
    return score, reasons


def _item(image, rank, score, reasons):
    metadata_fields = [
        "role_category", "role_subtype", "character_type",
        "character_type_generic", "costume_type", "costume_color_primary",
        "costume_color_secondary", "costume_pattern", "headdress_type",
        "headdress_color", "makeup_type", "face_pattern", "face_color",
        "beard_type", "scene_type", "scene_description", "scene_mood",
        "emotion", "action_type", "gender", "age_group", "composition",
        "view_angle", "quality_grade", "similarity_tags",
        "key_visual_features", "description",
    ]
    return {
        "rank": rank,
        "score": round(score, 2),
        "character": image.get("role", ""),
        "opera": image.get("opera", ""),
        "main_image": image.get("image_path", ""),
        "head_image": image.get("head_crop_path", ""),
        "clothing_image": image.get("clothing_crop_path", ""),
        "single_person": image.get("has_multiple_characters") is False,
        "metadata": {
            field: image.get(field, "") for field in metadata_fields
        },
        "match_reason": " + ".join(reasons[:6]) or "高质量单人物参考",
    }


def _reference_image(item, image_key, kind):
    path = item.get(image_key)
    if not path:
        return None
    return {
        "path": path,
        "kind": kind,
        "rank": item.get("rank"),
        "character": item.get("character", ""),
        "opera": item.get("opera", ""),
        "score": item.get("score", 0),
        "match_reason": item.get("match_reason", ""),
        "metadata": item.get("metadata", {}),
    }


def _reference_images(results, exact, search_config):
    mode = "exact" if exact else "fuzzy"
    mode_config = search_config[mode]
    ref_top = mode_config["reference_top"]
    ref_types = mode_config["reference_types"]

    if not results:
        return []

    refs = []
    for item in results[:ref_top]:
        for key in ref_types:
            kind = IMAGE_KIND_MAP.get(key, key)
            ref = _reference_image(item, key, kind)
            if ref:
                refs.append(ref)
    return refs


def _independent_part_references(candidates, analysis, search_config):
    fuzzy = search_config["fuzzy"]
    specs = [
        ("head", "head_image", "头部", int(fuzzy.get("head_top", 1))),
        (
            "clothing",
            "clothing_image",
            "服装",
            int(fuzzy.get("clothing_top", 1)),
        ),
    ]
    refs = []
    for part, image_key, kind, top_n in specs:
        scored = []
        for image in candidates:
            if not image.get(
                "head_crop_path" if part == "head" else "clothing_crop_path"
            ):
                continue
            score, reasons = _score_part(image, analysis, part)
            scored.append((score, image, reasons))
        scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (score, image, reasons) in enumerate(scored[: max(top_n, 0)], 1):
            item = _item(image, rank, score, reasons)
            ref = _reference_image(item, image_key, kind)
            if ref:
                ref["part"] = part
                ref["selection_strategy"] = "independent_part"
                refs.append(ref)
    return refs

def search(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt不能为空")
    kg, config = _data()
    search_config = config.get("search", {
        "top_k": 5,
        "exact": {"reference_top": 1, "reference_types": ["main_image", "head_image", "clothing_image"]},
        "fuzzy": {
            "independent_parts": True,
            "head_top": 1,
            "clothing_top": 1,
            "reference_top": 1,
            "reference_types": ["head_image", "clothing_image"],
        },
    })
    analysis = _analyze(prompt.strip(), kg, config)
    character = analysis.get("character")
    single_paths = set(kg.get("single_person_paths", []))
    single_images = [
        image for image in kg["images"]
        if image["image_path"] in single_paths
        and image.get("has_multiple_characters") is False
    ]

    all_images = kg["images"]

    if character:
        candidates = [
            image for image in single_images if image.get("role") == character
        ]
        strategy = "character_scene"
        if not candidates:
            candidates = [
                image for image in all_images if image.get("role") == character
            ]
            strategy = "character_multi_scene"
        if not candidates:
            candidates = single_images
            strategy = "type_similarity_fallback"
            character = None
    else:
        candidates = single_images
        strategy = "type_similarity"

    scored = []
    for image in candidates:
        score, reasons = _score(image, analysis, bool(character))
        scored.append((score, image, reasons))
    scored.sort(key=lambda item: item[0], reverse=True)

    selected = []
    seen_roles = set()
    for item in scored:
        role = item[1].get("role")
        if not character and role in seen_roles:
            continue
        selected.append(item)
        seen_roles.add(role)
        if len(selected) == search_config["top_k"]:
            break

    results = [
        _item(image, rank, score, reasons)
        for rank, (score, image, reasons) in enumerate(selected, 1)
    ]
    exact = strategy in {"character_scene", "character_multi_scene"}
    independent_parts = (
        not exact and search_config["fuzzy"].get("independent_parts", False)
    )
    references = (
        _independent_part_references(candidates, analysis, search_config)
        if independent_parts
        else _reference_images(results, exact, search_config)
    )
    focus_name = analysis.get("character") or (
        results[0].get("character", "") if results else ""
    )
    return {
        "query": prompt,
        "analysis": analysis,
        "focus_name": focus_name,
        "strategy": strategy,
        "reference_mode": (
            f"exact_top{search_config['exact']['reference_top']}_full"
            if exact
            else (
                "fuzzy_independent_parts"
                if independent_parts
                else f"fuzzy_top{search_config['fuzzy']['reference_top']}_parts"
            )
        ),
        "total_matches": len(candidates),
        "results": results,
        "reference_images": references,
        "reference_image_count": len(references),
    }


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "生成穿黑色靠的花脸武将三视图"
    print(json.dumps(search(query), ensure_ascii=False, indent=2))
