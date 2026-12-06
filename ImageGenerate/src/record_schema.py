from copy import deepcopy
import re


LIST_FIELDS = {
    "character_aliases",
    "character_type",
    "costume_accessories",
    "headdress_decoration",
    "similarity_tags",
    "key_visual_features",
}
BOOL_FIELDS = {"has_multiple_characters"}
FLEX_FIELDS = {"action", "clothing", "description", "headwear", "props"}
SERVER_FIELDS = {
    "image_id",
    "image_path",
    "head_crop_path",
    "clothing_crop_path",
    "source_json_path",
}
ONTOLOGY_FIELDS = {
    "character_type_raw",
    "character_type_normalized",
    "props_normalized",
    "normalization_evidence",
    "role_id",
    "appearance_id",
    "evidence_scope",
    "data_quality",
    "ontology_version",
    "migration_source",
}
FIELD_ALIASES = {
    "role": ["name", "character_name", "人物名称", "角色"],
    "opera": ["opera_name", "play", "剧名", "剧目"],
    "description": ["desc", "描述"],
    "character_aliases": ["aliases", "别名"],
}

ENUM_VALUES = {
    "gender": ("男", "女"),
    "age_group": ("中年", "青年", "老年", "无年龄特征", "少年"),
    "role_category": ("生", "旦", "净", "丑"),
    "role_subtype": (
        "老生", "青衣", "架子花脸", "文丑", "小生", "铜锤花脸", "武生", "花旦",
        "花衫", "老旦", "刀马旦", "武净", "武旦", "武丑", "丑旦", "娃娃生",
        "红净", "红生",
    ),
    "costume_type": (
        "蟒", "褶", "帔", "衣", "靠", "官服", "箭袖", "短打", "宫装", "开氅",
        "袄裤", "罪衣", "八卦衣", "道袍", "僧袍", "法衣", "马褂", "鹤氅",
    ),
    "costume_color_primary": (
        "蓝", "红", "黑", "白", "绿", "黄", "紫", "粉", "混合色", "橙", "银", "金",
    ),
    "costume_color_secondary": (
        "白", "金", "蓝", "黑", "红", "黄", "无", "绿", "粉", "混合色", "紫", "银", "橙",
    ),
    "costume_pattern": ("龙", "花卉", "素面", "团花", "其他", "云纹", "几何", "凤", "兽纹", "铜钱"),
    "costume_formality": ("礼服", "常服", "便装", "官服"),
    "headdress_type": (
        "头面", "纱帽", "帅盔", "其他", "凤冠", "王帽", "相纱", "毡帽", "巾", "帽",
        "夫子盔", "高方巾", "七星额子", "紫金冠", "员外巾", "罗帽", "翎子冠",
        "太监帽", "八卦巾", "鞑帽", "盔头", "额子", "渔翁罩", "文阳盔", "霸王盔",
        "钻天盔", "侯帽", "如意冠", "解元巾", "鸭尾巾",
    ),
    "headdress_color": (
        "黑", "混合色", "蓝", "红", "白", "绿", "金", "紫", "银", "黄", "粉", "橙", "无",
    ),
    "makeup_type": ("旦角妆", "脸谱", "老生妆", "俊扮", "丑角妆"),
    "face_pattern": (
        "无", "碎脸", "整脸", "三块瓦", "十字门", "象形脸", "神仙脸", "太监脸",
        "僧道脸", "六分脸", "蝴蝶脸", "英雄脸", "元宝脸", "妖魔脸", "歪脸", "花元宝脸",
    ),
    "face_color": ("无", "白", "红", "混合色", "粉", "黑", "紫", "蓝", "绿", "黄", "金"),
    "beard_type": ("无", "黑满", "白满", "黑三绺", "八字髯", "红髯", "白三绺", "虬髯", "黑扎"),
    "scene_type": ("其他", "家中", "登殿", "公堂", "营寨", "帐中", "山野", "行路", "花园", "战场", "法场", "水边", "牢狱"),
    "scene_mood": ("庄重", "威严", "平静", "欢快", "悲壮", "凄凉", "紧张", "柔美", "肃穆"),
    "scene_time": ("不明确", "日", "夜", "黄昏"),
    "view_angle": ("正面", "半侧面", "侧面"),
    "composition": ("半身", "全身", "群像(主角居中)", "中景", "群像(主角非居中)", "特写"),
    "character_position": ("居中", "右侧", "左侧"),
    "emotion": ("威严", "沉稳", "喜悦", "愁苦", "坚定", "忧思", "娇媚", "柔美", "狂傲", "悲痛", "平静", "惊恐", "豪迈", "愤怒激昂", "凄凉", "愤怒"),
    "body_type": ("挺拔", "魁梧", "柔美", "佝偻", "矫健", "威武", "纤细", "稚嫩"),
    "action_type": ("站立", "亮相", "端坐", "行走", "抖袖", "持扇", "独唱", "武打", "挥舞兵器", "沉思", "跪", "撩袍", "对唱"),
    "quality_grade": ("A", "B"),
}

ENUM_ALIASES = {
    "role_category": {
        "生角": "生", "旦角": "旦", "净角": "净", "花脸": "净", "丑角": "丑",
    },
    "costume_type": {
        "蟒袍": "蟒", "褶子": "褶", "帔风": "帔", "披风": "帔", "霸王靠": "靠",
        "女靠": "靠", "硬靠": "靠", "软靠": "靠", "宫衣": "宫装",
    },
    "makeup_type": {"花脸": "脸谱", "净角脸谱": "脸谱", "旦妆": "旦角妆"},
    "view_angle": {"正脸": "正面", "正视": "正面", "半侧": "半侧面", "侧脸": "侧面"},
    "composition": {"半身像": "半身", "全身像": "全身", "近景": "特写"},
    "character_position": {"中央": "居中", "中间": "居中", "左边": "左侧", "右边": "右侧"},
    "scene_time": {"白天": "日", "日间": "日", "夜晚": "夜", "傍晚": "黄昏", "未知": "不明确"},
    "quality_grade": {"a": "A", "b": "B"},
}

for _color_field in (
    "costume_color_primary", "costume_color_secondary", "headdress_color", "face_color"
):
    ENUM_ALIASES[_color_field] = {
        "红色": "红", "蓝色": "蓝", "黑色": "黑", "白色": "白", "绿色": "绿",
        "黄色": "黄", "紫色": "紫", "粉色": "粉", "橙色": "橙", "银色": "银",
        "金色": "金", "彩色": "混合色", "多色": "混合色", "没有": "无",
    }

STANDARD_DEFAULTS = {
    "role": "",
    "description": "",
    "opera": "",
    "clothing": "",
    "props": "",
    "profession": "",
    "face": "",
    "action": "",
    "headwear": "",
    "character_aliases": [],
    "gender": "",
    "age_group": "",
    "character_type": [],
    "character_type_generic": "",
    "role_category": "",
    "role_subtype": "",
    "costume_type": "",
    "costume_color_primary": "",
    "costume_color_secondary": "",
    "costume_pattern": "",
    "costume_formality": "",
    "costume_accessories": [],
    "headdress_type": "",
    "headdress_decoration": [],
    "headdress_color": "",
    "makeup_type": "",
    "face_pattern": "",
    "face_color": "",
    "beard_type": "",
    "scene_type": "",
    "scene_description": "",
    "scene_mood": "",
    "scene_time": "",
    "view_angle": "正面",
    "composition": "全身",
    "has_multiple_characters": False,
    "character_position": "居中",
    "emotion": "",
    "body_type": "",
    "action_type": "站立",
    "similarity_tags": [],
    "key_visual_features": [],
    "quality_grade": "B",
    "image_id": "",
    "image_path": "",
    "head_crop_path": "",
    "clothing_crop_path": "",
    "source_json_path": "",
}
STANDARD_FIELDS = tuple(STANDARD_DEFAULTS)
STRING_FIELDS = set(STANDARD_FIELDS) - LIST_FIELDS - BOOL_FIELDS - FLEX_FIELDS
USER_JSON_FIELDS = tuple(
    field for field in STANDARD_FIELDS if field not in SERVER_FIELDS and field != "role"
)
ANALYSIS_FIELDS = tuple(
    field
    for field in USER_JSON_FIELDS
    if field not in {"opera", "character_aliases"}
)


def normalize_enum_value(field, value):
    if value in (None, ""):
        return ""
    text = str(value).strip()
    text = ENUM_ALIASES.get(field, {}).get(text, text)
    return text if text in ENUM_VALUES.get(field, ()) else ""


def normalize_enum_fields(raw):
    normalized = dict(raw or {})
    invalid = {}
    for field in ENUM_VALUES:
        if field not in normalized or normalized[field] in (None, ""):
            continue
        original = normalized[field]
        value = normalize_enum_value(field, original)
        if not value:
            invalid[field] = original
        normalized[field] = value
    return normalized, invalid


def validate_strict_record(raw):
    if not isinstance(raw, dict):
        return ["JSON根节点必须是对象"]

    errors = []
    actual_fields = set(raw)
    expected_fields = set(STANDARD_FIELDS)
    missing = sorted(expected_fields - actual_fields)
    extra = sorted(actual_fields - expected_fields - ONTOLOGY_FIELDS)
    if missing:
        errors.append("缺少字段: " + ", ".join(missing))
    if extra:
        errors.append("包含未知字段: " + ", ".join(extra))

    for field in ("character_type_raw", "character_type_normalized", "props_normalized"):
        if field in raw and (
            not isinstance(raw[field], list)
            or any(not isinstance(item, str) for item in raw[field])
        ):
            errors.append(f"{field}必须是字符串数组")
    for field in ("normalization_evidence", "evidence_scope", "data_quality", "migration_source"):
        if field in raw and not isinstance(raw[field], dict):
            errors.append(f"{field}必须是对象")
    for field in ("role_id", "appearance_id", "ontology_version"):
        if field in raw and not isinstance(raw[field], str):
            errors.append(f"{field}必须是字符串")

    for field in LIST_FIELDS:
        if field not in raw:
            continue
        value = raw[field]
        if not isinstance(value, list) or any(
            not isinstance(item, str) for item in value
        ):
            errors.append(f"{field}必须是字符串数组")
    for field in BOOL_FIELDS:
        if field in raw and not isinstance(raw[field], bool):
            errors.append(f"{field}必须是布尔值")
    for field in FLEX_FIELDS:
        if field in raw and not isinstance(raw[field], (str, list, dict)):
            errors.append(f"{field}必须是字符串、数组或对象")
    for field in STRING_FIELDS:
        if field in raw and not isinstance(raw[field], str):
            errors.append(f"{field}必须是字符串")

    for field, allowed in ENUM_VALUES.items():
        value = raw.get(field)
        if isinstance(value, str) and value and value not in allowed:
            errors.append(f"{field}不是允许的枚举值: {value}")

    if isinstance(raw.get("role"), str) and not raw["role"].strip():
        errors.append("role不能为空")
    for field in (
        "image_id",
        "image_path",
        "head_crop_path",
        "clothing_crop_path",
        "source_json_path",
    ):
        if isinstance(raw.get(field), str) and not raw[field].strip():
            errors.append(f"{field}不能为空")
    return errors


def as_list(value):
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [
        item.strip()
        for item in re.split(r"[,，、;；]", str(value))
        if item.strip()
    ]


def normalize_input_fields(raw):
    normalized = dict(raw or {})
    for target, candidates in FIELD_ALIASES.items():
        if normalized.get(target) not in (None, ""):
            continue
        for candidate in candidates:
            if normalized.get(candidate) not in (None, ""):
                normalized[target] = normalized[candidate]
                break
    return normalized


def inspect_uploaded_json(raw):
    normalized = normalize_input_fields(raw)
    missing = [field for field in USER_JSON_FIELDS if field not in normalized]
    recognized_aliases = {
        alias
        for aliases in FIELD_ALIASES.values()
        for alias in aliases
    }
    ignored = sorted(
        key
        for key in normalized
        if key not in STANDARD_DEFAULTS and key not in recognized_aliases
    )
    invalid_types = []
    for field in LIST_FIELDS:
        if field in normalized and normalized[field] not in (None, "") and not isinstance(
            normalized[field], (list, str)
        ):
            invalid_types.append(field)
    for field in BOOL_FIELDS:
        if field in normalized and not isinstance(normalized[field], (bool, str, int)):
            invalid_types.append(field)
    for field in STRING_FIELDS:
        if field in normalized and normalized[field] is not None and not isinstance(
            normalized[field], str
        ):
            invalid_types.append(field)
    for field in FLEX_FIELDS:
        if field in normalized and normalized[field] is not None and not isinstance(
            normalized[field], (str, list, dict)
        ):
            invalid_types.append(field)
    normalized, invalid_enums = normalize_enum_fields(normalized)
    return normalized, {
        "original_complete": not missing and not invalid_types and not invalid_enums,
        "missing_fields": missing,
        "invalid_type_fields": sorted(set(invalid_types)),
        "invalid_enum_fields": invalid_enums,
        "ignored_fields": ignored,
    }


def build_standard_record(raw, role, original_role, opera):
    raw, _ = normalize_enum_fields(normalize_input_fields(raw))
    record = deepcopy(STANDARD_DEFAULTS)
    for field in STANDARD_FIELDS:
        if field in SERVER_FIELDS or field in {"role", "opera"}:
            continue
        if field in raw:
            record[field] = raw[field]

    aliases = as_list(record.get("character_aliases"))
    if original_role != role and original_role not in aliases:
        aliases.append(original_role)
    record["character_aliases"] = aliases
    for field in LIST_FIELDS - {"character_aliases"}:
        record[field] = as_list(record.get(field))

    multiple = record.get("has_multiple_characters", False)
    if isinstance(multiple, str):
        multiple = multiple.strip().lower() in {"1", "true", "yes", "是"}
    record["has_multiple_characters"] = bool(multiple)
    for field in STRING_FIELDS:
        value = record.get(field, "")
        record[field] = "" if value is None else str(value)
    record["role"] = role
    record["opera"] = opera
    if not record["similarity_tags"]:
        record["similarity_tags"] = [
            value for value in [role, opera.strip("《》")] if value
        ]
    return record
