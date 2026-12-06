from __future__ import annotations

import copy
import random
import re

_FALLBACK_ATTRIBUTES = frozenset({
    "character", "opera", "dynasty", "gender", "age_group", "character_type",
    "role_category", "role_subtype", "body_type",
    "costume_type", "costume_formality", "costume_color_primary", "costume_color_secondary",
    "costume_pattern", "costume_accessories",
    "headdress_type", "headdress_color", "headdress_decoration",
    "makeup_type", "face_pattern", "face_color", "beard_type",
    "props_normalized", "scene_type", "scene_mood", "scene_time", "action_type", "emotion",
})
try:
    from prompt_template import FIELD_DOMAINS as _FIELD_DOMAINS
except Exception:
    _FIELD_DOMAINS = {}

GROUPS = (
    {"key": "character", "label": "角色", "hint": "角色名（匿名提示词本就没有这一段）",
     "attributes": ("character",)},
    {"key": "role", "label": "行当", "hint": "行当大类、行当细分",
     "attributes": ("role_category", "role_subtype")},
    {"key": "identity", "label": "身份", "hint": "剧目、年龄、性别、人物类型、体型",
     "attributes": ("opera", "dynasty", "age_group", "gender", "character_type", "body_type")},
    {"key": "costume", "label": "服饰", "hint": "服装形制／正式度／颜色／纹样／配件，头饰形制／颜色／装饰",
     "attributes": ("costume_type", "costume_formality", "costume_color_primary",
                    "costume_color_secondary", "costume_pattern", "costume_accessories",
                    "headdress_type", "headdress_color", "headdress_decoration")},
    {"key": "makeup", "label": "脸谱/妆容", "hint": "妆容类型、脸谱谱式、脸部主色、髯口形制",
     "attributes": ("makeup_type", "face_pattern", "face_color", "beard_type")},
)

ALL_GROUPS = tuple(group["key"] for group in GROUPS)
GROUP_LABELS = {group["key"]: group["label"] for group in GROUPS}
GROUP_ATTRS = {group["key"]: group["attributes"] for group in GROUPS}

SEGMENT_GROUPS = {
    "角色": "character", "行当": "role", "身份": "identity",
    "服饰": "costume", "服装": "costume",
    "脸谱/妆容": "makeup", "脸谱": "makeup", "妆容": "makeup",
}
PURPOSE_GROUPS = {"identity": "character", "costume": "costume",
                  "headdress": "costume", "makeup": "makeup"}
CONSISTENCY_KEYWORDS = (("脸谱", "makeup"), ("妆面", "makeup"), ("冠帽", "costume"),
                        ("头面", "costume"), ("服装", "costume"))

KNOWN_ATTRIBUTES = frozenset(_FIELD_DOMAINS) or _FALLBACK_ATTRIBUTES
ATTRIBUTE_GROUP = {attribute: group["key"] for group in GROUPS for attribute in group["attributes"]}
GROUPED_ATTRIBUTES = frozenset(ATTRIBUTE_GROUP)


def normalize_groups(value) -> tuple:
    if value is None:
        return ALL_GROUPS
    if isinstance(value, str):
        value = [item.strip() for item in value.replace("，", ",").split(",") if item.strip()]
    picked = [str(item).strip() for item in value if str(item).strip()]
    if not picked:
        return ALL_GROUPS
    invalid = [item for item in picked if item not in ALL_GROUPS]
    if invalid:
        raise ValueError(f"未知的提示词字段组：{'、'.join(invalid)}")
    return tuple(group for group in ALL_GROUPS if group in set(picked))


def allowed_attributes(groups) -> set:
    selected = normalize_groups(groups)
    return {attribute for key in selected for attribute in GROUP_ATTRS[key]}


def describe(groups) -> str:
    return "、".join(GROUP_LABELS[key] for key in normalize_groups(groups))


def _segment_group(name: str):
    return SEGMENT_GROUPS.get(name.strip())


def _trim_consistency_line(line: str, selected: set) -> str:
    marker = "同一位演员，"
    if marker not in line or "完全一致" not in line:
        return line
    head, rest = line.split(marker, 1)
    body, tail = rest.split("完全一致", 1)
    clauses = [clause.strip() for clause in body.split("、") if clause.strip()]
    kept = []
    for clause in clauses:
        groups = {group for word, group in CONSISTENCY_KEYWORDS if word in clause}
        if not groups or (groups & selected):
            kept.append(clause)
    if kept:
        return head + marker + "、".join(kept) + "完全一致" + tail
    return head + "同一位演员" + tail


def trim_prompt(prompt: str, groups) -> str:
    selected = set(normalize_groups(groups))
    if selected >= set(ALL_GROUPS):
        return prompt
    lines = str(prompt).split("\n")
    for index, line in enumerate(lines):
        stripped = line.strip()
        head = stripped.split("：", 1)[0].strip() if "：" in stripped else ""
        if head not in SEGMENT_GROUPS:
            continue
        body = stripped[:-1] if stripped.endswith("。") else stripped
        segments = [part for part in body.split("；") if part.strip()]
        kept = []
        for segment in segments:
            name = segment.split("：", 1)[0].strip()
            group = _segment_group(name)
            if group is None or group in selected:
                kept.append(segment.strip())
        if kept:
            lines[index] = "；".join(kept) + "。"
        else:
            del lines[index]
        break
    return "\n".join(_trim_consistency_line(line, selected) for line in lines)


def filter_analysis(analysis: dict, groups) -> dict:
    selected = set(normalize_groups(groups))
    if selected >= set(ALL_GROUPS):
        return analysis
    allowed = allowed_attributes(selected)
    out = copy.deepcopy(analysis or {})
    requirements = []
    for requirement in out.get("requirements") or []:
        attribute = str(requirement.get("attribute") or "")
        if attribute in GROUPED_ATTRIBUTES and attribute not in allowed:
            continue
        requirements.append(requirement)
    out["requirements"] = requirements
    for field in {"character", "opera", "dynasty", "gender", "age_group", "character_type",
                  "body_type", "role_category", "role_subtype"}:
        if field not in allowed:
            out.pop(field, None)
    out.pop("effective_prompt", None)
    return out


_ATTR_PATTERN = re.compile(r"([a-z][a-z_]{2,})\s*=")


def _text_groups(text: str) -> set:
    found = set()
    for attribute in _ATTR_PATTERN.findall(text):
        group = ATTRIBUTE_GROUP.get(attribute)
        if group:
            found.add(group)
    if found:
        return found
    if any(word in text for word in ("面部", "五官", "脸部轮廓", "脸型")):
        found.add("character")
    if "头饰" in text or "冠" in text or "盔" in text:
        found.add("costume")
    if "服装" in text or "衣" in text:
        found.add("costume")
    if "髯口" in text or "妆" in text or "脸谱" in text:
        found.add("makeup")
    return found


def _keep_text(text: str, selected: set) -> bool:
    groups = _text_groups(str(text))
    return (not groups) or bool(groups & selected)


def filter_reference(reference: dict, groups):
    selected = set(normalize_groups(groups))
    if selected >= set(ALL_GROUPS):
        return reference
    purpose_group = PURPOSE_GROUPS.get(str(reference.get("purpose") or ""))
    if purpose_group and purpose_group not in selected:
        return None
    use_for = [item for item in reference.get("use_for") or [] if _keep_text(item, selected)]
    if reference.get("use_for") and not use_for:
        return None
    ignore = [item for item in reference.get("ignore") or [] if _keep_text(item, selected)]
    missing = [item for item in reference.get("missing_requirements") or []
               if str(item.get("attribute") or "") not in GROUPED_ATTRIBUTES
               or str(item.get("attribute") or "") in allowed_attributes(selected)]
    filtered = {**reference, "use_for": use_for, "ignore": ignore,
                "missing_requirements": missing}
    filtered.pop("annotation", None)
    return filtered


def filter_references(references, groups):
    out = []
    for reference in references or []:
        kept = filter_reference(reference, groups)
        if kept is not None:
            out.append(kept)
    return out


REFERENCE_LIMIT_DROPS = {-1: 1, -2: 3}


def resolve_reference_limit(setting, available: int) -> tuple:
    available = max(0, int(available))
    if available <= 0:
        return 0, False
    if setting is None or setting == "":
        return available, False
    value = int(setting)
    if value < 0:
        drop = REFERENCE_LIMIT_DROPS.get(value)
        if drop is None:
            raise ValueError(f"参考图数量只支持 {describe_limit()} 或非负整数")
        target = max(1, available - drop)
        return target, target < available
    target = min(value, available)
    return target, False


def describe_limit() -> str:
    return "、".join(f"{value} 少用 {drop} 条" for value, drop in sorted(
        REFERENCE_LIMIT_DROPS.items(), key=lambda pair: -pair[0]))


def limit_label(setting) -> str:
    if setting is None or setting == "":
        return "全部"
    value = int(setting)
    drop = REFERENCE_LIMIT_DROPS.get(value)
    return f"{value}（随机少用 {drop} 条）" if drop else str(value)


def parse_limit(setting):
    if setting is None or setting == "":
        return None
    if isinstance(setting, bool):
        raise ValueError("参考图数量必须是整数")
    text = str(setting).strip()
    if text in {"", "全部", "all"}:
        return None
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"参考图数量必须是整数，{describe_limit()} 表示随机减少参考图") from error
    if value < min(REFERENCE_LIMIT_DROPS):
        raise ValueError(f"参考图数量不能小于 {min(REFERENCE_LIMIT_DROPS)}；负数取值：{describe_limit()}")
    return value


def apply_reference_limit(references, setting, seed=None):
    refs = list(references or [])
    target, shuffle = resolve_reference_limit(setting, len(refs))
    if target >= len(refs):
        return refs, len(refs), []
    if shuffle:
        rng = random.Random(seed if seed is not None else "ablation")
        keep = sorted(rng.sample(range(len(refs)), target))
    else:
        keep = list(range(target))
    chosen = [refs[index] for index in keep]
    dropped = [ref for index, ref in enumerate(refs) if index not in set(keep)]
    return chosen, target, dropped
