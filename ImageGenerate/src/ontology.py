from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable


ONTOLOGY_VERSION = "opera-kg2-ontology-v1"
MIGRATION_VERSION = "opera-kg2-data-v1"

NODE_TYPES = (
    "Dynasty", "Opera", "Character", "DramaticRole", "Appearance",
    "CostumeStyle", "HeaddressStyle", "MakeupStyle", "RoleCategory",
    "RoleSubtype", "CharacterType", "CostumeType", "CostumeFormality",
    "Color", "Pattern", "Accessory", "HeaddressType", "Decoration",
    "FacePattern", "BeardType", "Prop", "SceneContext", "SceneType",
    "SceneMood", "SceneTime", "Action", "Emotion", "Gender", "AgeGroup",
    "BodyType", "View", "Composition", "Quality", "Image", "Crop",
)

EDGE_TYPES = (
    "OPERA_SET_IN_DYNASTY", "OPERA_HAS_ROLE", "ROLE_REPRESENTS_CHARACTER",
    "ROLE_HAS_APPEARANCE", "ROLE_BELONGS_TO_CATEGORY",
    "ROLE_BELONGS_TO_SUBTYPE", "ROLE_HAS_CHARACTER_TYPE",
    "APPEARANCE_WEAR_COSTUME", "APPEARANCE_USE_HEADDRESS",
    "APPEARANCE_USE_MAKEUP", "APPEARANCE_USE_PROP",
    "IMAGE_DEPICTS_APPEARANCE", "IMAGE_OBSERVED_IN_SCENE",
    "IMAGE_HAS_ACTION", "IMAGE_HAS_EMOTION", "IMAGE_HAS_VIEW",
    "IMAGE_HAS_COMPOSITION", "IMAGE_HAS_QUALITY", "IMAGE_HAS_GENDER",
    "IMAGE_HAS_AGE", "IMAGE_HAS_BODY_TYPE", "CROP_DERIVED_FROM_IMAGE",
    "VISUALLY_SIMILAR_TO", "OBSERVED_WITH",
)

CHARACTER_TYPE_RULES = (
    ("帝王", ("帝王", "皇帝", "君王", "国君", "王侯", "君主", "霸王")),
    ("后妃", ("皇后", "王后", "妃", "贵妃", "太后", "公主", "后妃")),
    ("武将", ("武将", "将军", "元帅", "将领", "大将", "武官", "猛将")),
    ("军士", ("军士", "士兵", "兵卒", "校尉", "军官")),
    ("文官", ("文官", "官员", "宰相", "大臣", "谋士", "忠臣", "清官")),
    ("书生", ("书生", "才子", "儒生", "秀才", "文人", "学士")),
    ("侠义人物", ("侠客", "义士", "豪杰", "英雄", "好汉")),
    ("宗教人物", ("和尚", "僧", "道士", "道人", "尼姑", "方丈")),
    ("神仙", ("神仙", "神祇", "仙人", "天神", "菩萨", "佛")),
    ("精怪", ("妖", "魔", "精怪", "鬼", "妖怪")),
    ("闺门女性", ("仕女", "小姐", "闺秀", "少女", "夫人", "民女", "女子")),
    ("平民", ("百姓", "平民", "农民", "村民", "渔夫", "樵夫")),
    ("商贾", ("商人", "员外", "财主", "店主", "掌柜")),
    ("仆从", ("仆", "丫鬟", "家丁", "侍女", "随从", "太监")),
    ("老者", ("老者", "老人", "老妇", "老翁")),
    ("儿童", ("儿童", "孩童", "少年", "娃娃")),
)

PROP_RULES = (
    ("剑", ("宝剑", "长剑", "短剑", "剑")),
    ("刀", ("大刀", "朴刀", "单刀", "双刀", "刀")),
    ("枪", ("长枪", "花枪", "枪")),
    ("戟", ("方天画戟", "戟")),
    ("斧", ("板斧", "斧")),
    ("锤", ("铜锤", "金锤", "锤")),
    ("鞭", ("钢鞭", "双鞭", "鞭")),
    ("棍", ("棍", "棒")),
    ("矛", ("矛", "槊")),
    ("弓箭", ("弓箭", "弓", "箭")),
    ("扇", ("折扇", "团扇", "羽扇", "扇")),
    ("马鞭", ("马鞭",)),
    ("令旗", ("令旗", "靠旗", "旗")),
    ("笏板", ("笏板", "朝笏", "笏")),
    ("印玺", ("印玺", "官印", "玉玺", "印")),
    ("拐杖", ("龙头拐", "拐杖", "手杖")),
    ("拂尘", ("拂尘",)),
    ("酒器", ("酒杯", "酒壶", "酒盏")),
    ("灯笼", ("灯笼", "灯")),
    ("书卷", ("书卷", "书信", "奏折", "文书", "卷轴")),
    ("乐器", ("琴", "鼓", "锣", "琵琶", "笛", "箫")),
)


def clean_text(value: Any) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    if isinstance(value, dict):
        return "；".join(
            f"{clean_text(key)}：{clean_text(item)}"
            for key, item in value.items() if clean_text(item)
        )
    if isinstance(value, (list, tuple, set)):
        return "；".join(filter(None, (clean_text(item) for item in value)))
    return str(value).strip()


def as_unique_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    values: Iterable[Any]
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = re.split(r"[,，、;；/|]+", clean_text(value))
    result = []
    for item in values:
        text = clean_text(item)
        if text and text not in result:
            result.append(text)
    return result


def normalize_opera(value: Any) -> str:
    text = clean_text(value)
    text = re.sub(r"^[《〈]|[》〉]$", "", text)
    return text.strip()


def normalize_aliases(value: Any, role: str) -> list[str]:
    return [item for item in as_unique_list(value) if item != role]


def map_controlled(values: Any, rules: tuple) -> tuple[list[str], list[dict]]:
    originals = as_unique_list(values)
    mapped = []
    evidence = []
    for original in originals:
        matches = [canonical for canonical, words in rules if any(word in original for word in words)]
        canonical = matches[0] if matches else "其他人物"
        if rules is PROP_RULES and not matches:
            canonical = "其他道具"
        if canonical not in mapped:
            mapped.append(canonical)
        evidence.append({
            "raw": original,
            "normalized": canonical,
            "basis": "keyword_rule" if matches else "fallback",
        })
    return mapped, evidence


def stable_id(kind: str, *parts: Any, length: int = 20) -> str:
    payload = json.dumps(
        [clean_text(part) for part in parts], ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]
    return f"{kind.lower()}:{digest}"


def role_id(record: dict) -> str:
    return stable_id("role", normalize_opera(record.get("opera")), record.get("role"))


def appearance_id(record: dict) -> str:
    fields = (
        "costume_type", "costume_color_primary", "costume_color_secondary",
        "costume_pattern", "costume_formality", "headdress_type",
        "headdress_color", "makeup_type", "face_pattern", "face_color",
        "beard_type",
    )
    return stable_id(
        "appearance", role_id(record), *(record.get(field, "") for field in fields)
    )


def normalized_record(record: dict, source: str = "migration") -> tuple[dict, dict]:
    item = dict(record)
    changes = {}
    duplicate_aliases = {
        "动作": "action", "头饰": "headwear", "服装": "clothing",
        "脸谱": "face", "行当": "profession", "道具": "props",
        "剧名": "opera", "剧目": "opera", "角色": "role",
    }
    for duplicate, target in duplicate_aliases.items():
        if duplicate in item:
            if not item.get(target):
                item[target] = item[duplicate]
            changes[duplicate] = {"moved_to": target, "raw": item[duplicate]}
            item.pop(duplicate, None)

    for field in ("description", "clothing", "headwear", "face", "action", "props"):
        value = item.get(field, "")
        flattened = clean_text(value)
        if value != flattened:
            changes[field] = {"raw": value, "normalized": flattened}
        item[field] = flattened

    item["role"] = clean_text(item.get("role"))
    item["opera"] = normalize_opera(item.get("opera"))
    item["character_aliases"] = normalize_aliases(item.get("character_aliases"), item["role"])
    raw_types = item.get("character_type", [])
    normalized_types, type_evidence = map_controlled(raw_types, CHARACTER_TYPE_RULES)
    normalized_props, prop_evidence = map_controlled(item.get("props", ""), PROP_RULES)
    item["character_type_raw"] = as_unique_list(raw_types)
    item["character_type_normalized"] = normalized_types
    item["props_normalized"] = normalized_props
    item["normalization_evidence"] = {
        "character_type": type_evidence,
        "props": prop_evidence,
    }
    item["role_id"] = role_id(item)
    item["appearance_id"] = appearance_id(item)
    item["evidence_scope"] = {
        "identity": "direct_image_evidence",
        "appearance": "direct_image_evidence",
        "scene": "image_observation",
        "side_view": "direct" if item.get("view_angle") == "侧面" else "not_observed",
        "back_view": "not_observed",
    }
    item["data_quality"] = {
        "grade": item.get("quality_grade", "B"),
        "single_person": item.get("has_multiple_characters") is False,
        "view": item.get("view_angle", ""),
        "composition": item.get("composition", ""),
    }
    item["ontology_version"] = ONTOLOGY_VERSION
    item["migration_source"] = {
        "version": MIGRATION_VERSION,
        "method": source,
        "changes": changes,
    }
    return item, changes
