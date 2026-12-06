from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from ontology import CHARACTER_TYPE_RULES, PROP_RULES, clean_text
from record_schema import ENUM_ALIASES, ENUM_VALUES, normalize_enum_value
from settings import PATHS

TEMPLATE_VERSION = "opera-generation-template-v2"
VOCABULARY_VERSION = "graph-query-vocabulary-v1"

ROLE_SUBTYPE_CATEGORY = {
    "老生": "生",
    "小生": "生",
    "武生": "生",
    "娃娃生": "生",
    "红生": "生",
    "青衣": "旦",
    "花旦": "旦",
    "花衫": "旦",
    "老旦": "旦",
    "刀马旦": "旦",
    "武旦": "旦",
    "丑旦": "旦",
    "架子花脸": "净",
    "铜锤花脸": "净",
    "武净": "净",
    "红净": "净",
    "文丑": "丑",
    "武丑": "丑",
}

SECTION_ALIASES = {
    "character": ("戏曲角色", "角色", "人物"),
    "role": ("行当",),
    "identity": ("身份", "人物身份"),
    "costume": ("服饰", "服装"),
    "makeup": ("脸谱/妆容", "脸谱／妆容", "脸谱\\妆容", "脸谱妆容", "妆容/脸谱", "妆容"),
    "poem": ("定场诗",),
}
REQUIRED_TEMPLATE_SECTIONS = {"role", "identity", "costume", "makeup"}
GENERATION_HEADINGS = ("三视图生图提示词", "生图提示词", "三视图生成提示词")


FIELD_DOMAINS = {
    "character": "identity",
    "opera": "identity",
    "dynasty": "identity",
    "gender": "identity",
    "age_group": "identity",
    "character_type": "identity",
    "role_category": "identity",
    "role_subtype": "identity",
    "body_type": "identity",
    "costume_type": "costume",
    "costume_formality": "costume",
    "costume_color_primary": "costume",
    "costume_color_secondary": "costume",
    "costume_pattern": "costume",
    "costume_accessories": "costume",
    "headdress_type": "headdress",
    "headdress_color": "headdress",
    "headdress_decoration": "headdress",
    "makeup_type": "makeup",
    "face_pattern": "makeup",
    "face_color": "makeup",
    "beard_type": "makeup",
    "props_normalized": "prop",
    "scene_type": "scene",
    "scene_mood": "scene",
    "scene_time": "scene",
    "action_type": "scene",
    "emotion": "scene",
}
FIELD_LABELS = {
    "character": "角色",
    "opera": "剧目",
    "dynasty": "朝代",
    "gender": "性别",
    "age_group": "年龄",
    "character_type": "人物类型",
    "role_category": "行当大类",
    "role_subtype": "行当细分",
    "body_type": "体型",
    "costume_type": "服装形制",
    "costume_formality": "服装正式度",
    "costume_color_primary": "服装主色",
    "costume_color_secondary": "服装辅色",
    "costume_pattern": "服装纹样",
    "costume_accessories": "服装配件",
    "headdress_type": "头饰形制",
    "headdress_color": "头饰颜色",
    "headdress_decoration": "头饰装饰",
    "makeup_type": "妆容类型",
    "face_pattern": "脸谱谱式",
    "face_color": "脸部主色",
    "beard_type": "髯口形制",
    "props_normalized": "道具",
    "scene_type": "场景类型",
    "scene_mood": "场景氛围",
    "scene_time": "场景时间",
    "action_type": "动作",
    "emotion": "情绪",
}

ATTRIBUTE_ALIASES = {field: field for field in FIELD_DOMAINS}
ATTRIBUTE_ALIASES.update({label: field for field, label in FIELD_LABELS.items()})
ATTRIBUTE_ALIASES.update(
    {
        "角色名": "character",
        "人物名称": "character",
        "剧名": "opera",
        "行当": "role_subtype",
        "主色": "costume_color_primary",
        "辅色": "costume_color_secondary",
        "服装颜色": "costume_color_primary",
        "纹样": "costume_pattern",
        "头饰": "headdress_type",
        "头饰类型": "headdress_type",
        "妆容": "makeup_type",
        "脸谱": "face_pattern",
        "脸谱类型": "face_pattern",
        "脸谱颜色": "face_color",
        "髯口": "beard_type",
        "道具类型": "props_normalized",
    }
)

ATTRIBUTE_ALIASES.update(
    {
        "年龄段": "age_group",
        "妆容类型": "makeup_type",
        "年龄组": "age_group",
        "人物类别": "character_type",
        "角色类型": "character_type",
        "行当类别": "role_category",
        "行当类型": "role_subtype",
        "行当细类": "role_subtype",
        "服装类型": "costume_type",
        "服饰类型": "costume_type",
        "服装款式": "costume_type",
        "服装正式程度": "costume_formality",
        "服装主颜色": "costume_color_primary",
        "服装辅助色": "costume_color_secondary",
        "服装次色": "costume_color_secondary",
        "服装图案": "costume_pattern",
        "服装饰品": "costume_accessories",
        "冠帽类型": "headdress_type",
        "冠帽颜色": "headdress_color",
        "头饰配件": "headdress_decoration",
        "脸谱图案": "face_pattern",
        "脸谱样式": "face_pattern",
        "面部颜色": "face_color",
        "脸部颜色": "face_color",
        "髯口类型": "beard_type",
        "髯口形制": "beard_type",
    }
)

GRAPH_NODE_FIELDS = {
    "dynasty": "Dynasty",
    "character_type": "CharacterType",
    "role_category": "RoleCategory",
    "role_subtype": "RoleSubtype",
    "costume_type": "CostumeType",
    "costume_formality": "CostumeFormality",
    "costume_color_primary": "Color",
    "costume_color_secondary": "Color",
    "costume_pattern": "Pattern",
    "costume_accessories": "Accessory",
    "headdress_type": "HeaddressType",
    "headdress_color": "Color",
    "headdress_decoration": "Decoration",
    "face_pattern": "FacePattern",
    "face_color": "Color",
    "beard_type": "BeardType",
    "props_normalized": "Prop",
    "scene_type": "SceneType",
    "scene_mood": "SceneMood",
    "scene_time": "SceneTime",
    "action_type": "Action",
    "emotion": "Emotion",
    "gender": "Gender",
    "age_group": "AgeGroup",
    "body_type": "BodyType",
}

EXTRA_VALUE_ALIASES = {
    "makeup_type": {
        "淡妆": "旦角妆",
        "旦角淡妆": "旦角妆",
        "花旦妆": "旦角妆",
        "小花脸": "丑角妆",
        "小花脸妆": "丑角妆",
        "花脸妆": "脸谱",
    },
    "costume_pattern": {"龙纹": "龙", "团龙": "龙", "龙纹样": "龙", "凤纹": "凤", "云纹样": "云纹"},
    "costume_type": {"戏服": "衣", "短衣": "衣", "裙子": "衣", "蟒袍": "蟒", "团龙蟒袍": "蟒"},
    "headdress_type": {"头巾": "巾", "黑巾": "巾"},
    "gender": {
        "男性": "男",
        "男子": "男",
        "男儿": "男",
        "丈夫": "男",
        "驸马": "男",
        "女性": "女",
        "女子": "女",
        "妇人": "女",
        "妇女": "女",
        "贫妇": "女",
        "夫人": "女",
    },
    "beard_type": {"不佩髯口": "无", "无髯口": "无", "不戴髯口": "无", "无须": "无"},
}


def _label_pattern() -> re.Pattern:
    pairs = []
    for key, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            pairs.append((alias, key))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    alternatives = "|".join(re.escape(alias) for alias, _ in pairs)
    return re.compile(rf"(?P<label>{alternatives})\s*[：:]\s*")


LABEL_PATTERN = _label_pattern()
ALIAS_TO_SECTION = {alias: key for key, aliases in SECTION_ALIASES.items() for alias in aliases}


def _trim_value(prompt: str, start: int, end: int, section: str) -> tuple[str, int, int]:
    raw = prompt[start:end]
    if section == "poem":
        marker = re.search(
            r"(?:\n|。)\s*(?:请|生成|输出|要求|必须|确保|保持|画面|构图|三视图必须|"
            r"正面、?侧面、?背面|纯净浅色背景|无文字|不要|不得|禁止)",
            raw,
        )
        if marker:
            raw = raw[: marker.start()]
            end = start + marker.start()
    leading = len(raw) - len(raw.lstrip())
    raw = raw.lstrip()
    start += leading
    stripped = raw.rstrip(" \t\r\n；;")
    end = start + len(stripped)
    value = stripped.strip()
    value = re.sub(r"^[，,；;。]+|[，,；;。]+$", "", value).strip()
    return value, start, start + len(value)


def _parse_colon_sections(prompt: str, offset: int = 0) -> dict[str, list[dict]]:
    matches = list(LABEL_PATTERN.finditer(prompt))
    result: dict[str, list[dict]] = {}
    for index, match in enumerate(matches):
        section = ALIAS_TO_SECTION[match.group("label")]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt)
        value, start_at, end_at = _trim_value(prompt, match.end(), end, section)
        if not value:
            continue
        item = {
            "label": match.group("label"),
            "value": value,
            "span": [offset + start_at, offset + end_at],
            "source_span": [offset + match.start(), offset + end_at],
            "source": prompt[match.start() : end_at].strip(),
        }
        result.setdefault(section, []).append(item)
    return result


def _merge_occurrences(target: dict[str, list[dict]], source: dict[str, list[dict]]) -> None:
    for key, values in source.items():
        target.setdefault(key, []).extend(values)


def _remove_source_spans(text: str, spans: list[list[int]]) -> str:
    normalized = []
    for span in spans:
        if len(span) != 2:
            continue
        start, end = span
        while start > 0 and text[start - 1] in " \t":
            start -= 1
        if start > 0 and text[start - 1] in "；;":
            start -= 1
        else:
            while end < len(text) and text[end] in " \t":
                end += 1
            if end < len(text) and text[end] in "；;":
                end += 1
        normalized.append((start, end))
    result = text
    for start, end in sorted(set(normalized), reverse=True):
        result = result[:start] + result[end:]
    result = re.sub(r"[；;]\s*[；;]+", "；", result)
    result = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", result)
    return result.strip(" \t\r\n；;")


def parse_generation_template(prompt: str) -> dict:
    text = str(prompt or "")
    heading = re.search(
        rf"(?m)^\s*(?:{'|'.join(re.escape(item) for item in GENERATION_HEADINGS)})\s*[：:]?\s*$",
        text,
    )
    occurrences: dict[str, list[dict]] = {}
    if heading:
        before = text[: heading.start()]
        after = text[heading.end() :]
        _merge_occurrences(occurrences, _parse_colon_sections(before))
        _merge_occurrences(occurrences, _parse_colon_sections(after, heading.end()))
    else:
        _merge_occurrences(occurrences, _parse_colon_sections(text))

    detected = REQUIRED_TEMPLATE_SECTIONS.issubset(occurrences)
    selected = {}
    duplicates = {}
    for key, values in occurrences.items():

        chosen = values[0]
        selected[key] = chosen
        if len(values) > 1:
            duplicates[key] = len(values)

    if "character" not in selected and heading:
        prefix_lines = [line.strip() for line in text[: heading.start()].splitlines() if line.strip()]
        if (
            prefix_lines
            and len(prefix_lines[0]) <= 24
            and not any(term in prefix_lines[0] for term in ("行当", "身份", "服饰"))
        ):
            value = prefix_lines[0]
            position = text.index(value)
            selected["character"] = {
                "label": "标题",
                "value": value,
                "span": [position, position + len(value)],
                "source": value,
            }

    ignored = []
    removed_spans = []
    for poem in occurrences.get("poem", []):
        ignored.append(
            {
                "section": "定场诗",
                "reason": "文学文本不作为视觉检索、参考图审核或生图条件",
                "source": poem["source"],
                "span": poem["source_span"],
            }
        )
        removed_spans.append(poem["source_span"])
    if detected:
        for key, values in occurrences.items():
            if key == "poem":
                continue
            for duplicate in values[1:]:
                ignored.append(
                    {
                        "section": duplicate["label"],
                        "reason": "重复字段采用首个值，忽略后续冲突值",
                        "source": duplicate["source"],
                        "span": duplicate["source_span"],
                    }
                )
                removed_spans.append(duplicate["source_span"])
    analysis_text = _remove_source_spans(text, removed_spans) if removed_spans else text.strip()
    if not detected:
        result = {"detected": False, "version": TEMPLATE_VERSION}
        if removed_spans:
            result.update(analysis_text=analysis_text, ignored_sections=ignored)
        return result
    return {
        "detected": True,
        "version": TEMPLATE_VERSION,
        "sections": selected,
        "duplicate_sections": duplicates,
        "analysis_text": analysis_text,
        "ignored_sections": ignored,
    }


def canonical_attribute(attribute: Any, domain: str = "") -> str:
    text = clean_text(attribute)
    if text == "行当":
        return "role_subtype"
    if text in {"主色", "颜色"}:
        return {"headdress": "headdress_color", "makeup": "face_color"}.get(domain, "costume_color_primary")
    return ATTRIBUTE_ALIASES.get(text, "")


def _db_signature(path: Path) -> tuple[str, int, int]:
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(path), 0, 0


@lru_cache(maxsize=4)
def _load_vocabulary(signature: tuple[str, int, int]) -> dict:
    path = Path(signature[0])
    values = {field: list(items) for field, items in ENUM_VALUES.items()}
    values["character_type"] = [canonical for canonical, _ in CHARACTER_TYPE_RULES] + ["其他人物"]
    values["props_normalized"] = [canonical for canonical, _ in PROP_RULES] + ["其他道具"]
    values["character"] = []
    values["opera"] = []
    aliases: dict[str, dict[str, str]] = {"character": {}, "opera": {}}
    if path.is_file():
        try:
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            values["character"] = [
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT role FROM records WHERE role<>'' ORDER BY role"
                )
            ]
            values["opera"] = [
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT opera FROM records WHERE opera<>'' ORDER BY opera"
                )
            ]
            for field, node_type in GRAPH_NODE_FIELDS.items():
                observed = [
                    row[0]
                    for row in connection.execute(
                        "SELECT DISTINCT name FROM nodes WHERE type=? AND name<>'' ORDER BY name",
                        (node_type,),
                    )
                ]
                if observed:
                    values[field] = list(dict.fromkeys([*values.get(field, []), *observed]))
            for row in connection.execute(
                "SELECT a.alias,a.kind,n.name FROM aliases a JOIN nodes n ON n.id=a.node_id WHERE a.kind IN ('character','opera')"
            ):
                aliases[row["kind"]][row["alias"]] = row["name"]
        except sqlite3.Error:
            pass
        finally:
            try:
                connection.close()
            except (NameError, sqlite3.Error):
                pass
    digest = hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return {"version": f"{VOCABULARY_VERSION}-{digest}", "values": values, "aliases": aliases}


def query_vocabulary() -> dict:
    return _load_vocabulary(_db_signature(Path(PATHS["graph_db"])))


def canonical_value(field: str, value: Any, vocabulary: dict | None = None) -> str:
    text = clean_text(value)
    if not text or field not in FIELD_DOMAINS:
        return ""
    vocabulary = vocabulary or query_vocabulary()
    allowed = set(vocabulary["values"].get(field, []))
    if text in allowed:
        return text
    if field in {"character", "opera"}:
        candidate = vocabulary["aliases"].get(field, {}).get(text, "")
        return candidate if candidate in allowed else ""
    normalized = normalize_enum_value(field, text)
    if normalized in allowed:
        return normalized
    candidate = EXTRA_VALUE_ALIASES.get(field, {}).get(text, "")
    if candidate in allowed:
        return candidate
    rules = (
        CHARACTER_TYPE_RULES
        if field == "character_type"
        else PROP_RULES if field == "props_normalized" else ()
    )
    matches = [canonical for canonical, words in rules if text == canonical or text in words]
    return matches[0] if len(set(matches)) == 1 and matches[0] in allowed else ""


def value_has_source_evidence(
    field: str, canonical: str, source: str, vocabulary: dict | None = None
) -> bool:
    vocabulary = vocabulary or query_vocabulary()
    terms = {canonical}
    for alias, target in ENUM_ALIASES.get(field, {}).items():
        if target == canonical:
            terms.add(alias)
    for alias, target in EXTRA_VALUE_ALIASES.get(field, {}).items():
        if target == canonical:
            terms.add(alias)
    if field in {"character", "opera"}:
        terms.update(
            alias for alias, target in vocabulary["aliases"].get(field, {}).items() if target == canonical
        )
    rules = (
        CHARACTER_TYPE_RULES
        if field == "character_type"
        else PROP_RULES if field == "props_normalized" else ()
    )
    for target, aliases in rules:
        if target == canonical:
            terms.update(aliases)
    return any(term and term in source for term in terms)


def _find_matches(text: str, field: str, vocabulary: dict) -> list[tuple[int, int, str, str]]:
    terms = {
        value: value
        for value in vocabulary["values"].get(field, [])
        if value not in {"无", "其他", "其他人物", "其他道具", "不明确"}
        and not (field == "gender" and len(value) == 1)
    }
    for alias, canonical in ENUM_ALIASES.get(field, {}).items():
        terms[alias] = canonical
    for alias, canonical in EXTRA_VALUE_ALIASES.get(field, {}).items():
        terms[alias] = canonical
    if field == "character_type":
        for canonical, aliases in CHARACTER_TYPE_RULES:
            for alias in aliases:
                terms[alias] = canonical
    if field == "props_normalized":
        for canonical, aliases in PROP_RULES:
            for alias in aliases:
                terms[alias] = canonical
    found = []
    occupied = []
    for term in sorted(terms, key=len, reverse=True):
        for match in re.finditer(re.escape(term), text):
            if any(match.start() < end and match.end() > start for start, end in occupied):
                continue
            canonical = canonical_value(field, terms[term], vocabulary)
            if canonical:
                found.append((match.start(), match.end(), term, canonical))
                occupied.append((match.start(), match.end()))
    return sorted(found)


def template_seed_payload(template: dict) -> dict:
    if not template.get("detected"):
        return {"fields": {}, "requirements": []}
    vocabulary = query_vocabulary()
    sections = template["sections"]
    fields: dict[str, Any] = {}
    requirements = []

    def add(
        field: str,
        values: list[str],
        source: str,
        domain: str | None = None,
        polarity: str = "positive",
        source_span: list[int] | None = None,
    ):
        unique = list(dict.fromkeys(value for value in values if value))
        if not unique:
            return
        if polarity == "positive":
            if field in {"character_type", "costume_accessories", "props_normalized"}:
                fields[field] = list(dict.fromkeys([*(fields.get(field) or []), *unique]))
            else:
                fields.setdefault(field, unique[0])
        requirements.append(
            {
                "domain": domain or FIELD_DOMAINS[field],
                "attribute": field,
                "values": unique,
                "source": source,
                "polarity": polarity,
                "priority": "required",
                "region": FIELD_LABELS[field],
                **({"source_span": source_span} if source_span else {}),
            }
        )

    def match_context(section: dict, match: tuple[int, int, str, str]) -> tuple[str, str, list[int]]:
        before = section["value"][max(0, match[0] - 12) : match[0]]
        negative = re.search(
            r"(?:不要|不使用|不采用|禁止|避免|不得|不能使用|不穿|不戴)[^，。；,;]{0,8}$", before
        )
        if negative:
            start = max(0, match[0] - 12) + negative.start()
            return (
                section["value"][start : match[1]],
                "negative",
                [section["span"][0] + start, section["span"][0] + match[1]],
            )
        return (
            section["value"][match[0] : match[1]],
            "positive",
            [section["span"][0] + match[0], section["span"][0] + match[1]],
        )

    if "character" in sections:
        value = canonical_value("character", sections["character"]["value"], vocabulary)
        add(
            "character",
            [value],
            sections["character"]["source"],
            source_span=sections["character"]["source_span"],
        )

    role_text = sections.get("role", {}).get("value", "")
    if role_text:
        subtype = canonical_value("role_subtype", role_text, vocabulary)
        category = canonical_value("role_category", role_text, vocabulary)
        if subtype:
            add(
                "role_subtype",
                [subtype],
                sections["role"]["source"],
                source_span=sections["role"]["source_span"],
            )
            derived = ROLE_SUBTYPE_CATEGORY.get(subtype, "")
            if derived:
                fields["role_category"] = derived
        elif category:
            add(
                "role_category",
                [category],
                sections["role"]["source"],
                source_span=sections["role"]["source_span"],
            )

    scan_plan = {
        "identity": ("opera", "gender", "age_group", "character_type", "body_type", "emotion"),
        "costume": (
            "costume_type",
            "costume_formality",
            "costume_accessories",
            "headdress_type",
            "headdress_decoration",
            "props_normalized",
        ),
        "makeup": ("makeup_type", "face_pattern", "beard_type"),
    }
    for section_key, scan_fields in scan_plan.items():
        section = sections.get(section_key)
        if not section:
            continue
        for field in scan_fields:
            matches = _find_matches(section["value"], field, vocabulary)
            for match in matches:
                source, polarity, source_span = match_context(section, match)
                add(field, [match[3]], source, polarity=polarity, source_span=source_span)

    makeup = sections.get("makeup")
    if makeup:
        colors = _find_matches(makeup["value"], "face_color", vocabulary)
        beards = _find_matches(makeup["value"], "beard_type", vocabulary)
        for color in colors:
            if any(color[0] < beard[1] and color[1] > beard[0] for beard in beards):
                continue
            nearby = makeup["value"][max(0, color[0] - 5) : min(len(makeup["value"]), color[1] + 5)]
            if any(marker in nearby for marker in ("面部", "脸部", "脸色", "底色", "面色", "妆")):
                source, polarity, source_span = match_context(makeup, color)
                add("face_color", [color[3]], source, polarity=polarity, source_span=source_span)

    costume = sections.get("costume")
    if costume:
        colors = _find_matches(costume["value"], "costume_color_primary", vocabulary)
        headdress = _find_matches(costume["value"], "headdress_type", vocabulary)
        head_ranges = []
        for item in headdress:
            prefix_start = max(0, item[0] - 12)
            prefix = costume["value"][prefix_start : item[0]]
            markers = list(re.finditer(r"头戴|佩戴|戴|头上", prefix))
            if markers:
                start = prefix_start + markers[-1].start()
            else:
                start = max(0, item[0] - 4)
            head_ranges.append((start, item[1]))
        patterns = _find_matches(costume["value"], "costume_pattern", vocabulary)
        for pattern in patterns:
            if any(pattern[0] < end and pattern[1] > start for start, end in head_ranges):
                continue
            source, polarity, source_span = match_context(costume, pattern)
            add("costume_pattern", [pattern[3]], source, polarity=polarity, source_span=source_span)

        head_colors, clothing_colors = [], []
        for color in colors:
            source, polarity, source_span = match_context(costume, color)
            belongs_to_head = any(start <= color[0] <= end for start, end in head_ranges)
            (head_colors if belongs_to_head else clothing_colors).append(
                (color[3], source, polarity, source_span)
            )
        positive_clothing = [item for item in clothing_colors if item[2] == "positive"]
        if positive_clothing:
            add(
                "costume_color_primary",
                [positive_clothing[0][0]],
                positive_clothing[0][1],
                source_span=positive_clothing[0][3],
            )
        if len(positive_clothing) > 1:
            add(
                "costume_color_secondary",
                [positive_clothing[1][0]],
                positive_clothing[1][1],
                source_span=positive_clothing[1][3],
            )
        for value, source, polarity, source_span in clothing_colors:
            if polarity == "negative":
                add("costume_color_primary", [value], source, polarity=polarity, source_span=source_span)
        for value, source, polarity, source_span in head_colors:
            add("headdress_color", [value], source, polarity=polarity, source_span=source_span)
    return {"fields": fields, "requirements": requirements}


def vocabulary_prompt(vocabulary: dict | None = None) -> str:
    vocabulary = vocabulary or query_vocabulary()
    displayed = {}
    for field in FIELD_DOMAINS:
        if field in {"character", "opera", "costume_accessories", "headdress_decoration"}:
            continue
        displayed[field] = vocabulary["values"].get(field, [])
    return json.dumps(displayed, ensure_ascii=False, separators=(",", ":"))
