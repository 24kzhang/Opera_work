from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from typing import Any
from threading import RLock

import requests

from graph_store import GraphStore, re_split
from ontology import clean_text, normalize_opera
from query_spec import parse_requirements
from prompt_template import ROLE_SUBTYPE_CATEGORY
from settings import BAILIAN, RETRIEVAL, require_api_key
from vector_index import MultimodalVectorIndex, VectorIndexError


QUERY_FIELDS = (
    "character", "opera", "dynasty", "gender", "age_group", "character_type",
    "role_category", "role_subtype", "costume_type", "costume_formality",
    "costume_color_primary", "costume_color_secondary", "costume_pattern",
    "costume_accessories", "headdress_type", "headdress_color", "headdress_decoration", "makeup_type",
    "face_pattern", "face_color", "beard_type", "props_normalized", "scene_type",
    "scene_mood", "scene_time", "action_type", "emotion", "body_type", "output",
)

FIELD_KEYWORDS = {
    "role_category": ("生", "旦", "净", "丑"),
    "role_subtype": ("老生", "青衣", "架子花脸", "文丑", "小生", "铜锤花脸", "武生", "花旦", "花衫", "老旦", "刀马旦", "武净", "武旦", "武丑", "丑旦", "娃娃生", "红净", "红生"),
    "costume_type": ("蟒", "褶", "帔", "靠", "官服", "箭袖", "短打", "宫装", "开氅", "袄裤", "罪衣", "八卦衣", "道袍", "僧袍", "法衣", "马褂", "鹤氅"),
    "costume_formality": ("礼服", "常服", "便装", "官服"),
    "costume_color_primary": ("蓝", "红", "黑", "白", "绿", "黄", "紫", "粉", "橙", "银", "金"),
    "costume_pattern": ("龙", "花卉", "素面", "团花", "云纹", "几何", "凤", "兽纹", "铜钱"),
    "headdress_type": ("头面", "纱帽", "帅盔", "凤冠", "王帽", "相纱", "毡帽", "巾", "帽", "夫子盔", "紫金冠", "翎子冠", "盔头", "额子", "霸王盔"),
    "makeup_type": ("旦角妆", "脸谱", "老生妆", "俊扮", "丑角妆"),
    "scene_type": ("家中", "登殿", "公堂", "营寨", "帐中", "山野", "行路", "花园", "战场", "法场", "水边", "牢狱"),
    "scene_mood": ("庄重", "威严", "平静", "欢快", "悲壮", "凄凉", "紧张", "柔美", "肃穆"),
    "action_type": ("站立", "亮相", "端坐", "行走", "抖袖", "持扇", "独唱", "武打", "挥舞兵器", "沉思", "跪", "撩袍", "对唱"),
    "emotion": ("威严", "沉稳", "喜悦", "愁苦", "坚定", "忧思", "娇媚", "柔美", "狂傲", "悲痛", "平静", "惊恐", "豪迈", "愤怒", "凄凉"),
    "gender": ("男", "女"),
    "age_group": ("中年", "青年", "老年", "少年"),
    "body_type": ("挺拔", "魁梧", "柔美", "佝偻", "矫健", "威武", "纤细", "稚嫩"),
}

CHARACTER_TYPE_KEYWORDS = (
    "武将", "文官", "帝王", "后妃", "公主", "平民", "商人", "僧道",
    "神话人物", "侠客", "儿童", "老年人", "侍从", "军士",
)

APPEARANCE_FIELDS = (
    "costume_type", "costume_formality", "costume_color_primary",
    "costume_color_secondary", "costume_pattern", "headdress_type",
    "headdress_color", "headdress_decoration", "makeup_type", "face_pattern", "face_color", "beard_type",
)

RELATION_ENTITY_WEIGHTS = {"RoleSubtype": 5.0, "RoleCategory": 3.0, "CharacterType": 2.5}
NEGATIVE_PREFIX = r"(?:不要|不含|排除|避免|不使用|不能使用|禁止使用|不可使用)"
EMPTY_MARKERS = {"未指定", "未说明", "未知", "不限", "不适用", "null", "none"}

VALUE_ALIASES = {
    "male": "男", "man": "男", "female": "女", "woman": "女",
    "middle_aged": "中年", "middle-aged": "中年", "young": "青年",
    "elderly": "老年", "old": "老年", "teen": "少年",
    "laosheng": "老生", "wusheng": "武生", "xiaosheng": "小生",
    "qingyi": "青衣", "huadan": "花旦", "laodan": "老旦",
    "jing": "净", "chou": "丑", "dan": "旦", "sheng": "生",
    "formal": "礼服", "ceremonial": "礼服", "casual": "常服",
    "civilian": "便装", "official": "官服", "plain": "素面",
    "red": "红", "blue": "蓝", "dark_blue": "深蓝", "black": "黑",
    "white": "白", "green": "绿", "yellow": "黄", "purple": "紫",
}


def _extract_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    raise ValueError("模型未返回 JSON 对象")


class QueryParser:
    persist_requirements = True
    def __init__(self, graph: GraphStore):
        self.graph = graph

    def local(self, prompt: str) -> dict:
        result = {field: None for field in QUERY_FIELDS}
        result.update({
            "character_type": [], "costume_accessories": [], "headdress_decoration": [], "props_normalized": [],
            "output": {"type": "三视图", "full_body": True, "reference_count": 4, "variants": 1},
            "hard_constraints": [], "soft_constraints": [], "negative_constraints": [],
            "relaxable_constraints": [], "keywords": re_split(prompt),
        })
        negatives = re.findall(NEGATIVE_PREFIX + r"([^，。；,;]+)", prompt)
        positive_prompt = re.sub(NEGATIVE_PREFIX + r"[^，。；,;]+", " ", prompt)
        opera_match = re.search(r"《([^》]+)》", positive_prompt)
        if opera_match:
            result["opera"] = normalize_opera(opera_match.group(1))
        with closing(self.graph.connect()) as db:
            role_params = []
            role_where = ""
            if result["opera"]:
                role_where = "WHERE opera = ?"
                role_params.append(result["opera"])
            primary_roles = db.execute(
                f"SELECT DISTINCT role FROM records {role_where} ORDER BY length(role) DESC",
                role_params,
            ).fetchall()
            dynasties = db.execute(
                "SELECT name FROM nodes WHERE type='Dynasty' ORDER BY length(name) DESC"
            ).fetchall()
            aliases = db.execute(
                "SELECT a.alias, a.kind, n.name FROM aliases a JOIN nodes n ON n.id=a.node_id ORDER BY length(a.alias) DESC"
            ).fetchall()
        role_prompt = re.sub(r"《[^》]+》", " ", positive_prompt)
        result["dynasty"] = next(
            (row["name"] for row in dynasties if row["name"] and row["name"] in role_prompt),
            None,
        )
        if not result["dynasty"]:
            result["dynasty"] = next(
                (
                    row["name"] for row in dynasties
                    if row["name"].endswith("朝") and f"{row['name'][:-1]}代" in role_prompt
                ),
                None,
            )
        result["character"] = next(
            (row["role"] for row in primary_roles if row["role"] and row["role"] in role_prompt),
            None,
        )
        for row in aliases:
            if row["alias"] and row["alias"] in role_prompt:
                if row["kind"] == "character" and not result["character"]:
                    result["character"] = row["name"]
                elif row["kind"] == "opera" and not result["opera"]:
                    result["opera"] = row["name"]
        attribute_prompt = positive_prompt
        for entity in (result.get("opera"), result.get("character")):
            if entity:
                attribute_prompt = attribute_prompt.replace(entity, " ")
        attribute_prompt = re.sub(r"《[^》]+》", " ", attribute_prompt)
        for field, values in FIELD_KEYWORDS.items():
            hit = next((value for value in sorted(values, key=len, reverse=True) if value in attribute_prompt), None)
            if hit:
                result[field] = hit
        result["character_type"] = [value for value in CHARACTER_TYPE_KEYWORDS if value in attribute_prompt]
        result["negative_constraints"] = [clean_text(item) for item in negatives]
        self._remove_negated_values(result)
        for field in ("character", "opera", "gender"):
            if result.get(field):
                result["hard_constraints"].append({"field": field, "value": result[field]})
        for field in QUERY_FIELDS:
            if field in {"character", "opera", "gender", "output"}:
                continue
            value = result.get(field)
            if value not in (None, "", []):
                result["soft_constraints"].append({"field": field, "value": value})
        return result

    def parse(self, prompt: str, use_model: bool = True, *, progress=None) -> dict:
        if not RETRIEVAL.get("precision_enabled") or not use_model:
            return self.parse_legacy(prompt, use_model)
        options = {'progress': progress} if progress else {}
        if not self.persist_requirements:
            options['persist'] = False
        spec = parse_requirements(prompt, **options)
        result = {field: None for field in QUERY_FIELDS}
        result.update({"character_type": [], "costume_accessories": [], "headdress_decoration": [], "props_normalized": [],
            "output": {"type": "三视图", "full_body": True, "reference_count": 4, "variants": 1},
            "hard_constraints": [], "soft_constraints": [], "negative_constraints": [],
            "relaxable_constraints": [], "keywords": re_split(spec.get("effective_prompt", prompt)), "query_spec": spec,
            "requirements": spec["requirements"], "parser_model": spec["model"], "raw_prompt": prompt,
            "effective_prompt": spec.get("effective_prompt", prompt),
            "template": spec.get("template"), "closed_vocabulary": spec.get("closed_vocabulary", False),
            "vocabulary_version": spec.get("vocabulary_version"),
            "unmapped_values": spec.get("unmapped_values", [])})
        fields = spec["fields"]
        for field in QUERY_FIELDS:
            value = fields.get(field)
            if value in (None, "", []):
                continue
            if field in {"character", "opera"}:
                if isinstance(value, str) and value in prompt:
                    result[field] = normalize_opera(value) if field == "opera" else value
            elif field != "output":
                result[field] = value
        for req in spec["requirements"]:
            field = req["attribute"]
            if req["polarity"] == "negative":
                result["negative_constraints"].append(req["source"])
                continue
            if field in QUERY_FIELDS and field != "output":
                if field in {"character_type", "costume_accessories", "headdress_decoration", "props_normalized"}:
                    existing = result.get(field)
                    existing = existing if isinstance(existing, list) else ([existing] if existing else [])
                    result[field] = list(dict.fromkeys([*existing, *req["values"]]))
                else:
                    result[field] = req["values"] if len(req["values"]) > 1 else req["values"][0]
            target = "hard_constraints" if req["priority"] == "required" else "soft_constraints"
            result[target].append({"field": field, "value": req["values"], "requirement_id": req["id"]})
        for field in ("character_type", "costume_accessories", "headdress_decoration", "props_normalized"):
            if not isinstance(result.get(field), list):
                result[field] = [result[field]] if result.get(field) else []
        aliases = {**VALUE_ALIASES, "youth": "青年", "young": "青年", "junban": "俊扮", "休闲": "常服"}
        for field in ("gender", "age_group", "role_category", "role_subtype", "makeup_type", "costume_formality"):
            value = result.get(field)
            if isinstance(value, str):
                result[field] = aliases.get(value, value)
        subtype = result.get("role_subtype") or result.get("role_category")
        if subtype in FIELD_KEYWORDS["role_subtype"]:
            result["role_subtype"] = subtype
            result["role_category"] = ROLE_SUBTYPE_CATEGORY.get(subtype)
        result["negative_constraints"] = list(dict.fromkeys(result["negative_constraints"]))
        return result

    def parse_legacy(self, prompt: str, use_model: bool = True) -> dict:
        local = self.local(prompt)
        if not use_model:
            return local
        baseline = {
            field: list(value) if isinstance(value, list) else value
            for field, value in local.items()
        }
        system = """你是戏曲多模态知识图谱的查询解析器。只输出JSON对象，不得虚构角色、剧目或戏曲规制事实。
字段：character, opera, dynasty, gender, age_group, character_type(数组), role_category,
role_subtype, costume_type, costume_formality, costume_color_primary,
costume_color_secondary, costume_pattern, costume_accessories(数组), headdress_type,
headdress_color, headdress_decoration(数组), makeup_type, face_pattern, face_color, beard_type,
props_normalized(数组), scene_type, scene_mood, scene_time, action_type, emotion,
output={type,full_body,reference_count,variants}, hard_constraints(数组),
soft_constraints(数组), negative_constraints(数组), relaxable_constraints(数组), keywords(数组)。
明确人物、剧目、性别、否定项是硬约束；期望服装、场景和气氛通常是软约束，可在证据不足时解释后放宽。
参考证据按人物身份、完整扮相、服装局部、头饰妆容分类，不按三视图方向分类。"""
        try:
            from bailian_client import chat_completion, message_text
            response = chat_completion(
                [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                temperature=0.05, response_format={"type": "json_object"},
            )
            parsed = _extract_json(message_text(response))
            for field in QUERY_FIELDS:
                if parsed.get(field) not in (None, "", []):
                    local[field] = parsed[field]
            for field in ("hard_constraints", "soft_constraints", "relaxable_constraints", "keywords"):
                if isinstance(parsed.get(field), list):
                    local[field] = parsed[field]
            if isinstance(parsed.get("negative_constraints"), list):
                local["negative_constraints"] = list(dict.fromkeys([
                    *local["negative_constraints"], *parsed["negative_constraints"],
                ]))
        except Exception as error:
            local["parser_warning"] = f"模型解析失败，已使用本地解析: {error}"
        if local.get("opera"):
            local["opera"] = normalize_opera(local["opera"])
        for field in ("character_type", "costume_accessories", "headdress_decoration", "props_normalized"):
            value = local.get(field)
            if value not in (None, "", []) and not isinstance(value, list):
                local[field] = [value]
        for field in ("character", "opera", "dynasty", "gender", "age_group"):
            if baseline.get(field) not in (None, "", []):
                local[field] = baseline[field]
        for field, allowed in FIELD_KEYWORDS.items():
            if baseline.get(field) not in (None, "", []):
                local[field] = baseline[field]
                continue
            value = clean_text(local.get(field))
            if not value:
                continue
            if value in allowed:
                continue
            contained = [item for item in allowed if item in value]
            local[field] = contained[0] if len(contained) == 1 else None
        color_values = FIELD_KEYWORDS["costume_color_primary"]
        for field in ("costume_color_secondary", "headdress_color", "face_color"):
            if baseline.get(field) not in (None, "", []):
                local[field] = baseline[field]
                continue
            value = clean_text(local.get(field))
            if not value:
                continue
            contained = [item for item in color_values if item in value]
            local[field] = contained[0] if len(contained) == 1 else None
        if baseline.get("character_type"):
            local["character_type"] = baseline["character_type"]
        else:
            local["character_type"] = [
                value for value in local.get("character_type", [])
                if value in CHARACTER_TYPE_KEYWORDS and clean_text(value).lower() not in EMPTY_MARKERS
            ]
        for field in ("character", "opera", "dynasty", "gender", "age_group", "role_category", "role_subtype"):
            if clean_text(local.get(field)).lower() in EMPTY_MARKERS:
                local[field] = None
        self._remove_negated_values(local)
        return local

    @staticmethod
    def _remove_negated_values(values: dict):
        negative_text = " ".join(
            clean_text(item if not isinstance(item, dict) else item.get("value"))
            for item in values.get("negative_constraints", [])
        )
        for field in FIELD_KEYWORDS:
            value = values.get(field)
            if value and clean_text(value) in negative_text:
                values[field] = None
        if values.get("character_type"):
            values["character_type"] = [
                value for value in values["character_type"] if clean_text(value) not in negative_text
            ]


def _same(left: Any, right: Any) -> bool:
    if right in (None, "", []):
        return True
    lefts = left if isinstance(left, list) else [left]
    rights = right if isinstance(right, list) else [right]
    def canonical(value: Any) -> str:
        text = clean_text(value).replace("色", "")
        key = text.lower().replace(" ", "_")
        if key in VALUE_ALIASES:
            return VALUE_ALIASES[key]
        parts = [VALUE_ALIASES.get(part, part) for part in re.split(r"[/|]", key)]
        return "/".join(parts)

    return any(
        canonical(a) == canonical(b)
        or canonical(a) in canonical(b) or canonical(b) in canonical(a)
        for a in lefts for b in rights if clean_text(a) and clean_text(b)
    )


def quality_score(metadata: dict) -> float:
    score = {"A": 1.0, "B": 0.65}.get(metadata.get("quality_grade"), 0.4)
    score += {"全身": 0.35, "中景": 0.2, "半身": 0.05}.get(metadata.get("composition"), 0.0)
    if metadata.get("has_multiple_characters"):
        score -= 0.5
    return max(0.0, score)


@dataclass
class Candidate:
    image_id: str
    record: dict
    scores: dict
    channels: list[str]
    reasons: list[str]

    @property
    def final(self) -> float:
        return float(self.scores.get("final", 0.0))

    def as_dict(self) -> dict:
        return {
            "image_id": self.image_id, "image_path": self.record["image_path"],
            "head_path": self.record.get("head_path", ""),
            "clothing_path": self.record.get("clothing_path", ""),
            "role": self.record["role"], "opera": self.record["opera"],
            "role_id": self.record["role_id"], "appearance_id": self.record["appearance_id"],
            "scores": self.scores, "channels": self.channels, "reasons": self.reasons,
            "metadata": self.record["metadata"],
            "graph_relation": self.record.get("graph_relation"),
        }


class RetrievalEngine:
    def __init__(self, graph: GraphStore | None = None, vectors: MultimodalVectorIndex | None = None):
        self.graph = graph or GraphStore()
        self._vectors = vectors
        self._vector_lock = RLock()
        self.parser = QueryParser(self.graph)
        self.config = dict(RETRIEVAL)

    @property
    def vectors(self):
        with self._vector_lock:
            if self._vectors is None:
                self._vectors = MultimodalVectorIndex()
            return self._vectors

    @vectors.setter
    def vectors(self, value):
        self._vectors = value

    def analyze(self, prompt: str, use_model: bool = True) -> dict:
        if not clean_text(prompt):
            raise ValueError("prompt不能为空")
        notify = getattr(self, 'progress', None)
        return self.parser.parse(prompt, use_model, **({'progress': lambda note: notify(0, note)} if notify else {}))

    def _direct_records(self, analysis: dict, limit: int = 200) -> list[dict]:
        where = {}
        if analysis.get("character"):
            where["role"] = analysis["character"]
        if analysis.get("opera"):
            where["opera"] = analysis["opera"]
        records = self.graph.records(where, limit)
        if not where:
            concept_fields = {
                "dynasty": "朝代",
                "role_category": "role_category",
                "role_subtype": "role_subtype",
                "costume_type": "costume_type",
                "costume_formality": "costume_formality",
                "scene_type": "scene_type",
            }
            requested = [
                (analysis[field], metadata_field)
                for field, metadata_field in concept_fields.items()
                if analysis.get(field)
            ]
            if requested:
                candidates = self.graph.records(limit=2000)
                matched = [
                    record
                    for record in candidates
                    if all(_same(record["metadata"].get(field), value) for value, field in requested)
                ]
                if matched:
                    records = matched[:limit]
        if not records and where.get("role"):
            records = self.graph.records({"role": where["role"]}, limit)
        if not records and where.get("opera"):
            records = self.graph.records({"opera": where["opera"]}, limit)
        if not records and not (where.get("role") or where.get("opera")):
            records = self.graph.records(limit=limit)
        return records

    def _fallback_records(self, direct: list[dict], analysis: dict, limit: int = 120) -> list[dict]:
        target_character = analysis.get("character")
        anchors = [item for item in direct if target_character and item["role"] == target_character]
        if anchors:
            related = self.graph.related_role_records(
                [item["role_id"] for item in anchors], limit=max(limit * 6, 600)
            )
        else:
            concepts = {
                "RoleCategory": [analysis.get("role_category")] if analysis.get("role_category") else [],
                "RoleSubtype": [analysis.get("role_subtype")] if analysis.get("role_subtype") else [],
                "CharacterType": analysis.get("character_type") or [],
            }
            related = self.graph.concept_role_records(concepts, limit=max(limit * 6, 600))
        anchor_metadata = [item["metadata"] for item in anchors]
        anchor_gender = {item.get("gender") for item in anchor_metadata if item.get("gender")}
        anchor_dynasty = {
            value for item in anchor_metadata
            for value in (item.get("朝代") if isinstance(item.get("朝代"), list) else [item.get("朝代")])
            if value
        }
        anchor_age = {item.get("age_group") for item in anchor_metadata if item.get("age_group")}
        scored = []
        direct_ids = {item["image_id"] for item in direct}
        for record in related:
            if record["image_id"] in direct_ids:
                continue
            metadata = record["metadata"]
            shared = record.get("graph_relation", {}).get("shared_entities", [])
            score = sum(RELATION_ENTITY_WEIGHTS.get(item["type"], 0.0) for item in shared)
            requested_character_types = analysis.get("character_type") or []
            if requested_character_types:
                if _same(metadata.get("character_type_normalized"), requested_character_types):
                    score += 7.0
                else:
                    score -= 3.0
            if analysis.get("gender") and _same(metadata.get("gender"), analysis["gender"]):
                score += 5.0
            elif anchor_gender and metadata.get("gender") in anchor_gender:
                score += 4.0
            if analysis.get("dynasty") and _same(metadata.get("朝代"), analysis["dynasty"]):
                score += 2.0
            elif anchor_dynasty and any(_same(metadata.get("朝代"), value) for value in anchor_dynasty):
                score += 1.5
            if analysis.get("age_group") and _same(metadata.get("age_group"), analysis["age_group"]):
                score += 1.5
            elif anchor_age and metadata.get("age_group") in anchor_age:
                score += 0.8
            appearance_weights = {
                "costume_formality": 6.0, "costume_type": 5.0,
                "costume_color_primary": 2.5, "costume_color_secondary": 1.0,
                "costume_pattern": 2.5, "headdress_type": 3.5,
                "headdress_color": 1.0, "makeup_type": 3.0,
                "face_pattern": 3.0, "face_color": 1.0, "beard_type": 2.0,
            }
            for field, weight in appearance_weights.items():
                if analysis.get(field) and _same(metadata.get(field), analysis[field]):
                    score += weight
            if metadata.get("composition") == "全身":
                score += 0.8
            if metadata.get("has_multiple_characters"):
                score -= 1.5
            if score > 0:
                record["relation_score"] = score
                record["relation_reasons"] = [f"共享{item['type']}:{item['name']}" for item in shared]
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:limit]]

    def _channel_vectors(self, prompt: str, analysis: dict) -> tuple[dict[str, list[dict]], list[str]]:
        channels: dict[str, list[dict]] = {}
        warnings = []
        specs = {
            "identity": {"kind": ["joint"]},
            "appearance": {"kind": ["main"]},
            "costume": {"kind": ["clothing"]},
            "headdress_makeup": {"kind": ["head"]},
        }
        if analysis.get("requirements"):
            domains = {"identity": {"identity"}, "appearance": {"costume", "headdress", "makeup"},
                       "costume": {"costume"}, "headdress_makeup": {"headdress", "makeup"}}
            self.vectors.connect()
            for channel, filters in specs.items():
                parts = [req["source"] for req in analysis["requirements"]
                         if req["domain"] in domains[channel] and req["polarity"] == "positive"]
                if not parts:
                    channels[channel] = []
                    continue
                scoped_prompt = "\u620f\u66f2\u4eba\u7269\u53c2\u8003，" + prompt + "；" + "；".join(dict.fromkeys(parts))
                try:
                    vector = self.vectors.embed_text_cached(scoped_prompt)
                    channels[channel] = self.vectors.search_vector(vector, filters, self.config["candidate_limit"])
                except Exception as error:
                    channels[channel] = []
                    warnings.append(f"{channel}视觉需求召回失败：{error}")
            return channels, warnings
        try:
            vector = self.vectors.embed_text_cached(prompt)
            self.vectors.connect()
            with ThreadPoolExecutor(max_workers=len(specs)) as executor:
                futures = {
                    channel: executor.submit(
                        self.vectors.search_vector,
                        vector,
                        filters,
                        self.config["candidate_limit"],
                    )
                    for channel, filters in specs.items()
                }
                channels.update(
                    (channel, futures[channel].result()) for channel in specs
                )
        except Exception as error:
            channels.update({channel: [] for channel in specs})
            warnings.append(f"多通道向量召回不可用: {error}")
        return channels, warnings

    def graph_pool(self, prompt: str, analysis: dict | None = None) -> dict:
        analysis = analysis or self.analyze(prompt, use_model=bool(self.config.get("precision_enabled")))
        pools: dict[str, list[dict]] = defaultdict(list)
        warnings = []
        direct = self._direct_records(analysis)
        target_records = [
            item for item in direct
            if analysis.get("character") and item["role"] == analysis["character"]
        ]
        requested_appearance = [field for field in APPEARANCE_FIELDS if analysis.get(field)]
        direct_matches = [
            item for item in target_records
            if self._appearance_match(item, analysis) and self._style_allowed(item, analysis)
        ]
        exact_role = any(
            item["role"] == analysis.get("character")
            and (not analysis.get("opera") or item["opera"] == analysis.get("opera"))
            for item in direct
        )
        decision = {
            "target_character": analysis.get("character"),
            "requested_opera": analysis.get("opera"),
            "role_resolved": bool(target_records),
            "exact_role_in_requested_opera": exact_role,
            "target_record_count": len(target_records),
            "requested_appearance_fields": requested_appearance,
            "direct_appearance_match_count": len(direct_matches),
            "appearance_status": (
                "not_requested" if not requested_appearance
                else "direct" if direct_matches else "missing"
            ),
            "relation_fallback_activated": bool(
                (analysis.get("character") and not direct_matches and requested_appearance)
                or (not target_records)
            ),
        }
        pools["graph"] = direct
        pools["relation"] = self._fallback_records(direct, analysis)
        if analysis.get("character") and not target_records:
            warnings.append(f"无法在图谱中定位角色“{analysis['character']}”，已改用行当、性别、人物类型和造型概念检索")
        elif analysis.get("opera") and target_records and not exact_role:
            warnings.append(f"角色已定位，但在剧目“{analysis['opera']}”中没有直接记录；身份使用该角色现有证据")
        return {"analysis": analysis, "pools": dict(pools), "warnings": warnings, "decision": decision}

    def record_pool(self, prompt: str, analysis: dict) -> dict:
        try:
            rows = self.graph.fts_records(analysis.get("effective_prompt", prompt), self.config["candidate_limit"])
            return {"pools": {"fts": rows}, "warnings": []}
        except Exception as error:
            return {"pools": {"fts": []}, "warnings": [f"FTS召回不可用: {error}"]}

    def vector_pool(self, prompt: str, analysis: dict) -> dict:
        if not self.config.get("vectors_enabled", True):
            raise ValueError("向量检索已关闭")
        pools, warnings = self._channel_vectors(analysis.get("effective_prompt", prompt), analysis)
        return {"pools": pools, "warnings": warnings}

    def pools(self, prompt: str, analysis: dict | None = None, use_vectors: bool = True) -> dict:
        result = self.graph_pool(prompt, analysis)
        analysis = result["analysis"]
        records = self.record_pool(prompt, analysis)
        result["pools"].update(records["pools"])
        warnings = records["warnings"]
        if use_vectors and self.config.get("vectors_enabled", True):
            vectors = self.vector_pool(prompt, analysis)
            result["pools"].update(vectors["pools"])
            warnings += vectors["warnings"]
        result["warnings"] = warnings + result["warnings"]
        return result

    def _hard_conflicts(self, record: dict, analysis: dict, mode: str) -> list[str]:
        metadata = record["metadata"]
        conflicts = []
        if mode == "strict" and analysis.get("opera") and record["opera"] != analysis["opera"]:
            conflicts.append("剧目不一致")
        if mode == "strict" and analysis.get("character") and record["role"] != analysis["character"]:
            conflicts.append("角色不一致")
        for field in ("gender",):
            if analysis.get(field) and not _same(metadata.get(field), analysis[field]):
                conflicts.append(f"{field}硬约束不一致")
        return conflicts

    def _attribute(self, record: dict, analysis: dict) -> tuple[float, list[str]]:
        metadata = record["metadata"]
        fields = (
            "dynasty", "role_category", "role_subtype", "character_type", "costume_type",
            "costume_formality", "costume_color_primary", "costume_color_secondary",
            "costume_pattern", "headdress_type", "headdress_color", "makeup_type",
            "face_pattern", "face_color", "beard_type", "scene_type", "scene_mood",
            "scene_time", "action_type", "emotion", "age_group", "body_type",
        )
        score = 0.0
        reasons = []
        requested = 0
        for field in fields:
            value = analysis.get(field)
            observed_field = {"dynasty": "朝代", "character_type": "character_type_normalized"}.get(field, field)
            observed = metadata.get(observed_field)
            if value in (None, "", []):
                continue
            requested += 1
            if _same(observed, value):
                score += 1.0
                reasons.append(f"{field}匹配")
        if analysis.get("character") and record["role"] == analysis["character"]:
            score += 3.0
            reasons.insert(0, "角色身份直接证据")
            requested += 3
        if analysis.get("opera") and record["opera"] == analysis["opera"]:
            score += 1.5
            reasons.append("剧目匹配")
            requested += 1.5
        return (score / max(1.0, requested), reasons)

    def rank(self, prompt: str, analysis: dict | None = None, mode: str = "grounded", use_vectors: bool = True) -> dict:
        if mode not in {"strict", "grounded", "creative"}:
            raise ValueError("mode必须为 strict、grounded 或 creative")
        notify = getattr(self, "progress", None) or (lambda stage, note: None)
        notify(0, "正在解析角色、剧目和造型要求")
        if analysis is None:
            analysis = self.analyze(prompt, use_model=bool(self.config.get("precision_enabled")))
        notify(1, "需求已解析，正在召回直接扮相与关联证据")
        pool_result = self.pools(prompt, analysis, use_vectors)
        notify(4, "候选召回完成，正在核验图片与造型约束")
        result = self.rank_pools(prompt, pool_result, mode)
        notify(6, "参考包编排完成")
        return result

    def rank_pools(self, prompt: str, pool_result: dict, mode: str = "grounded") -> dict:
        if mode not in {"strict", "grounded", "creative"}:
            raise ValueError("mode必须为 strict、grounded 或 creative")
        analysis = pool_result["analysis"]
        pools = pool_result["pools"]
        decision = pool_result["decision"]
        records_by_id = {record["image_id"]: record for record in self.graph.records(limit=500)}
        for rows in pools.values():
            for row in rows:
                image_id = row.get("image_id")
                if image_id and image_id not in records_by_id:
                    found = self.graph.records({"image_id": image_id}, 1)
                    if found:
                        records_by_id[image_id] = found[0]

        merged: dict[str, dict] = defaultdict(lambda: {
            "rrf": 0.0, "vector": 0.0, "channels": [], "reasons": [],
            "relation_score": 0.0, "graph_relation": None,
        })
        rrf_k = self.config["rrf_k"]
        for channel, rows in pools.items():
            seen_images = set()
            for rank, row in enumerate(rows, 1):
                image_id = row.get("image_id")
                if not image_id or image_id in seen_images:
                    continue
                seen_images.add(image_id)
                merged[image_id]["rrf"] += 1.0 / (rrf_k + rank)
                merged[image_id]["vector"] = max(merged[image_id]["vector"], float(row.get("vector_score", 0.0)))
                merged[image_id]["channels"].append(channel)
                if float(row.get("relation_score", 0.0)) > merged[image_id]["relation_score"]:
                    merged[image_id]["relation_score"] = float(row.get("relation_score", 0.0))
                    merged[image_id]["graph_relation"] = row.get("graph_relation")
                    merged[image_id]["reasons"] = list(row.get("relation_reasons", []))

        candidates = []
        for image_id, acquired in merged.items():
            record = records_by_id.get(image_id)
            if not record:
                continue
            conflicts = self._hard_conflicts(record, analysis, mode)
            if conflicts:
                continue
            attribute, reasons = self._attribute(record, analysis)
            quality = quality_score(record["metadata"])
            identity = 1.0 if analysis.get("character") and record["role"] == analysis["character"] else 0.0
            relation = min(1.0, acquired["relation_score"] / 20.0)
            final = (
                acquired["rrf"] * 0.7 + max(0.0, acquired["vector"]) * 0.5
                + attribute * 0.8 + quality * 0.2 + identity * 0.8 + relation * 0.9
            )
            candidate_record = dict(record)
            if acquired["graph_relation"]:
                candidate_record["graph_relation"] = acquired["graph_relation"]
            candidates.append(Candidate(
                image_id=image_id, record=candidate_record,
                scores={
                    "rrf": round(acquired["rrf"], 6), "vector": round(acquired["vector"], 6),
                    "attribute": round(attribute, 6), "quality": round(quality, 6),
                    "identity": identity, "relation": round(relation, 6),
                    "relation_raw": round(acquired["relation_score"], 3), "final": round(final, 6),
                },
                channels=sorted(set(acquired["channels"])),
                reasons=[*reasons, *acquired["reasons"]],
            ))
        candidates.sort(key=lambda item: item.final, reverse=True)
        bundle = self.bundle(analysis, candidates, mode, decision)
        diversified = self._mmr(
            candidates,
            self.config["result_limit"],
            mode,
            analysis.get("character"),
            analysis.get("opera"),
        )
        return {
            "query": prompt, "analysis": analysis, "mode": mode,
            "pipeline": ["resolve_target", "check_direct_appearance", "traverse_role_relations", "retrieve_local_evidence", "rank_and_validate",
                         *(["inspect_visual_evidence", "verify_prepared_crops"] if bundle.get("version") == "reference-pack-v2" else []),
                         "compose_reference_bundle"],
            "retrieval_decision": decision,
            "candidates": [item.as_dict() for item in diversified],
            "reference_bundle": bundle,
            "relaxed_constraints": bundle["relaxed_constraints"],
            "conflicts": bundle["conflicts"],
            "warnings": pool_result["warnings"],
        }

    def rank_image(self, image: bytes, prompt: str = "", mode: str = "grounded") -> dict:
        if not self.config.get("vectors_enabled", True):
            raise ValueError("图片检索需要启用向量检索")
        analysis = self.analyze(prompt, use_model=bool(self.config.get("precision_enabled"))) if prompt else self.parser.local("三视图全身参考")
        hits = (
            self.vectors.search_text_image(prompt, image, limit=self.config["candidate_limit"])
            if prompt else self.vectors.search_image(image, limit=self.config["candidate_limit"])
        )
        candidates = []
        seen = set()
        for hit in hits:
            if str(hit.get("kind") or "main") != "main":
                continue
            image_id = hit.get("image_id")
            if not image_id or image_id in seen:
                continue
            seen.add(image_id)
            records = self.graph.records({"image_id": image_id}, 1)
            if not records:
                continue
            record = records[0]
            conflicts = self._hard_conflicts(record, analysis, mode)
            if conflicts:
                continue
            attribute, reasons = self._attribute(record, analysis)
            vector_score = float(hit.get("vector_score", 0.0))
            final = vector_score + attribute * 0.75 + quality_score(record["metadata"]) * 0.2
            candidates.append(Candidate(
                image_id=image_id, record=record,
                scores={"vector": round(vector_score, 6), "attribute": round(attribute, 6), "final": round(final, 6)},
                channels=["text_image" if prompt else "image"], reasons=reasons,
            ))
        candidates.sort(key=lambda item: item.final, reverse=True)
        candidates = self._mmr(candidates, self.config["result_limit"], mode)
        decision = {
            "target_character": analysis.get("character"), "role_resolved": False,
            "appearance_status": "image_query", "relation_fallback_activated": False,
        }
        bundle = self.bundle(analysis, candidates, mode, decision)
        return {
            "query": prompt, "analysis": analysis, "mode": mode,
            "pipeline": ["image_embedding", "milvus_filter", "graph_rerank", "conflict_validation", "mmr"],
            "candidates": [item.as_dict() for item in candidates],
            "reference_bundle": bundle, "relaxed_constraints": bundle["relaxed_constraints"],
            "conflicts": bundle["conflicts"], "warnings": [],
        }

    def _mmr(
        self,
        candidates: list[Candidate],
        limit: int,
        mode: str,
        required_character: str | None = None,
        required_opera: str | None = None,
    ) -> list[Candidate]:
        selected = []
        remaining = list(candidates)
        appearance_counts = defaultdict(int)
        role_counts = defaultdict(int)
        lam = float(self.config["mmr_lambda"])
        if mode == "creative":
            lam = min(lam, 0.58)
        identity = next(
            (
                item
                for item in remaining
                if required_character
                and item.record["role"] == required_character
                and (not required_opera or item.record["opera"] == required_opera)
            ),
            None,
        )
        if identity is None:
            identity = next(
                (item for item in remaining if required_character and item.record["role"] == required_character),
                None,
            )
        if identity is not None and limit > 0:
            selected.append(identity)
            remaining.remove(identity)
            appearance_counts[identity.record["appearance_id"]] += 1
            role_counts[identity.record["role_id"]] += 1
        while remaining and len(selected) < limit:
            best = None
            best_value = -math.inf
            for item in remaining:
                appearance = item.record["appearance_id"]
                role = item.record["role_id"]
                penalty = appearance_counts[appearance] * 0.55 + role_counts[role] * 0.08
                value = lam * item.final - (1.0 - lam) * penalty
                if value > best_value:
                    best, best_value = item, value
            selected.append(best)
            appearance_counts[best.record["appearance_id"]] += 1
            role_counts[best.record["role_id"]] += 1
            remaining.remove(best)
        if selected and not any(item.record["metadata"].get("composition") == "全身" for item in selected):
            full_body = next(
                (item for item in candidates if item.record["metadata"].get("composition") == "全身"),
                None,
            )
            if full_body and full_body not in selected:
                if len(selected) >= limit:
                    selected[-1] = full_body
                else:
                    selected.append(full_body)
        return selected

    def bundle(self, analysis: dict, candidates: list[Candidate], mode: str, decision: dict | None = None) -> dict:
        if self.config.get("precision_enabled"):
            from reference_pack import build_bundle
            return build_bundle(self.graph, analysis, candidates, mode, progress=getattr(self, "progress", None))
        decision = decision or {}
        character = analysis.get("character")
        target_candidates = [item for item in candidates if character and item.record["role"] == character]
        related_candidates = [
            item for item in candidates
            if (not character or item.record["role"] != character)
            and (item.scores.get("relation", 0) > 0 or not decision.get("role_resolved"))
        ]
        direct_appearance = [
            item for item in target_candidates
            if self._appearance_match(item.record, analysis) and self._style_allowed(item.record, analysis)
        ]
        selected: list[dict] = []
        used_paths = set()
        used_source_images = set()
        relaxed = []

        def add(
            item: Candidate | None, purpose: str, path_field: str,
            inherit: list[str], ignore: list[str], compare_fields: tuple[str, ...],
        ):
            if not item or len(selected) >= self.config["reference_limit"]:
                return
            path = item.record.get(path_field) or item.record["image_path"]
            if not path or path in used_paths:
                return
            used_paths.add(path)
            used_source_images.add(item.record["image_path"])
            metadata = item.record["metadata"]
            mismatches = [
                {"field": field, "requested": analysis[field], "observed": metadata.get(field)}
                for field in compare_fields
                if analysis.get(field) and not _same(metadata.get(field), analysis[field])
            ]
            direct = bool(character and item.record["role"] == character)
            evidence = "direct" if direct else "analogy"
            selected.append({
                "order": len(selected) + 1, "purpose": purpose, "path": path,
                "source_image": item.record["image_path"], "character": item.record["role"],
                "opera": item.record["opera"], "appearance_id": item.record["appearance_id"],
                "inherit": inherit, "ignore": ignore, "evidence_level": evidence,
                "conflicts": mismatches, "relaxation_path": self._relaxation(item.record, analysis),
                "graph_path": self._graph_path(item.record, analysis), "scores": item.scores,
                "shared_entities": item.record.get("graph_relation", {}).get("shared_entities", []),
                "annotation": self._annotation(purpose, item.record, inherit, ignore, evidence, mismatches),
            })

        def choose(values: list[Candidate], fields: tuple[str, ...], path_field: str) -> Candidate | None:
            allowed = [item for item in values if self._style_allowed(item.record, analysis)]
            with_path = [
                item for item in allowed
                if item.record.get(path_field) or path_field == "image_path"
            ]
            if with_path:
                allowed = with_path
            requested_types = analysis.get("character_type") or []
            if requested_types:
                same_type = [
                    item for item in allowed
                    if _same(item.record["metadata"].get("character_type_normalized"), requested_types)
                ]
                if same_type:
                    allowed = same_type
            unused_sources = [item for item in allowed if item.record["image_path"] not in used_source_images]
            if unused_sources:
                allowed = unused_sources
            return max(allowed, key=lambda item: self._purpose_score(item, analysis, fields), default=None)

        identity = target_candidates[0] if decision.get("role_resolved") and target_candidates else None
        add(
            identity, "identity", "head_path",
            ["目标人物脸部身份", "年龄", "体型", "稳定妆容"],
            ["该图服装", "该图头饰变化", "场景", "动作"], (),
        )

        source_pool = direct_appearance if direct_appearance else related_candidates
        if not source_pool and not character:
            source_pool = candidates
        if not direct_appearance and decision.get("appearance_status") == "missing":
            relaxed.append("目标角色没有符合要求的直接扮相，沿共享行当、行当细分、人物类型等实体检索其他角色")
        if character and not decision.get("role_resolved"):
            relaxed.append("无法定位具体角色，不生成身份锚点，改用查询中的行当、性别、人物类型和造型概念定位证据")

        costume_fields = (
            "costume_type", "costume_formality", "costume_color_primary",
            "costume_color_secondary", "costume_pattern",
        )
        head_fields = ("headdress_type", "headdress_color", "makeup_type", "face_pattern", "face_color", "beard_type")
        appearance = choose(source_pool, APPEARANCE_FIELDS, "image_path")

        add(
            appearance, "complete_appearance", "image_path",
            ["整套服装与头饰的搭配关系", "整体轮廓", "穿戴层次"],
            ["非目标人物脸部", "原场景", "原动作"], APPEARANCE_FIELDS,
        )
        costume = choose(source_pool, costume_fields, "clothing_path")
        add(
            costume, "costume", "clothing_path",
            ["服装形制", "正式度", "配色", "纹样", "配饰与材质"],
            ["非目标人物脸部", "头饰", "背景", "构图"], costume_fields,
        )
        head = choose(related_candidates or source_pool, head_fields, "head_path")
        add(
            head, "headdress_makeup", "head_path",
            ["同类型角色适用的头饰", "妆容", "脸谱或髯口类别"],
            ["非目标人物身份", "服装", "背景"], head_fields,
        )

        return {
            "references": selected, "reference_count": len(selected),
            "relaxed_constraints": relaxed,
            "conflicts": [item for ref in selected for item in ref["conflicts"]],
            "selection_basis": {
                "role_resolved": decision.get("role_resolved", False),
                "direct_appearance": bool(direct_appearance),
                "relation_fallback": decision.get("relation_fallback_activated", False),
            },
            "generation_note": "参考图按人物身份、完整扮相、服装局部、头饰妆容职责组织，不按正面、侧面或背面视角检索。三视图方向由生成指令统一控制。",
        }

    @staticmethod
    def _appearance_match(record: dict, analysis: dict) -> bool:
        requested = [field for field in APPEARANCE_FIELDS if analysis.get(field)]
        return bool(requested) and all(_same(record["metadata"].get(field), analysis[field]) for field in requested)

    @staticmethod
    def _purpose_score(item: Candidate, analysis: dict, fields: tuple[str, ...]) -> float:
        weights = {
            "costume_formality": 5.0, "costume_type": 4.0,
            "costume_pattern": 2.5, "costume_color_primary": 1.5,
            "costume_color_secondary": 1.0, "headdress_type": 4.0,
            "makeup_type": 3.0, "face_pattern": 3.0, "beard_type": 2.5,
            "headdress_color": 1.0, "face_color": 1.0,
        }
        requested = [(field, weights.get(field, 1.0)) for field in fields if analysis.get(field)]
        matched = sum(
            weight for field, weight in requested
            if _same(item.record["metadata"].get(field), analysis[field])
        )
        fit = matched / sum(weight for _, weight in requested) if requested else 0.0
        relation = min(2.0, float(item.scores.get("relation_raw", 0)) / 15.0)
        return fit * 8.0 + relation * 4.0 + item.final

    @staticmethod
    def _style_allowed(record: dict, analysis: dict) -> bool:
        metadata = record["metadata"]
        for raw in analysis.get("negative_constraints", []):
            value = clean_text(raw if not isinstance(raw, dict) else raw.get("value"))
            if not value:
                continue
            if "礼服" in value and metadata.get("costume_formality") == "礼服":
                return False
            if "华丽" in value and (
                metadata.get("costume_formality") == "礼服"
                or metadata.get("costume_type") in {"蟒", "靠", "宫装"}
            ):
                return False
            prohibited = {
                "蟒袍": metadata.get("costume_type") == "蟒",
                "蟒": metadata.get("costume_type") == "蟒",
                "官服": metadata.get("costume_type") == "官服" or metadata.get("costume_formality") == "官服",
                "靠甲": metadata.get("costume_type") == "靠",
                "靠": metadata.get("costume_type") == "靠",
                "纱帽": metadata.get("headdress_type") == "纱帽",
            }
            if any(term in value and matched for term, matched in prohibited.items()):
                return False
        return True

    @staticmethod
    def _relaxation(record: dict, analysis: dict) -> list[str]:
        relation = record.get("graph_relation", {})
        shared = relation.get("shared_entities", [])
        if analysis.get("character") and record["role"] != analysis["character"] and shared:
            names = "、".join(f"{item['type']}={item['name']}" for item in shared)
            return [f"目标角色→共享实体（{names}）→{record['role']}"]
        if not analysis.get("character") and shared:
            names = "、".join(f"{item['type']}={item['name']}" for item in shared)
            return [f"查询概念（{names}）→{record['role']}"]
        return ["无放宽"]

    @staticmethod
    def _graph_path(record: dict, analysis: dict) -> list[str]:
        shared = record.get("graph_relation", {}).get("shared_entities", [])
        path = []
        if analysis.get("character") and record["role"] != analysis["character"]:
            path.append(f"QueryCharacter:{analysis['character']}")
        elif not analysis.get("character"):
            path.append("QueryConcepts")
        path.extend(f"{item['type']}:{item['name']}" for item in shared)
        path.extend([
            f"DramaticRole:{record['opera']}·{record['role']}",
            f"Appearance:{record['appearance_id']}", f"Image:{record['image_id']}",
        ])
        return path

    @staticmethod
    def _annotation(purpose: str, record: dict, inherit: list[str], ignore: list[str], evidence: str, conflicts: list[dict]) -> str:
        metadata = record["metadata"]
        conflict_text = "；".join(f"{item['field']}请求{item['requested']}但图中为{item['observed']}" for item in conflicts) or "无显式冲突"
        return (
            f"用途={purpose}；证据={evidence}；图片人物={record['role']}，剧目={record['opera']}；"
            f"图中扮相={metadata.get('costume_color_primary', '')}{metadata.get('costume_type', '')}/"
            f"{metadata.get('costume_formality', '')}，头饰={metadata.get('headdress_type', '')}，"
            f"妆容={metadata.get('makeup_type', '')}；允许继承={'、'.join(inherit)}；"
            f"必须忽略={'、'.join(ignore)}；冲突={conflict_text}。"
        )

    def validate_bundle(self, bundle: dict, analysis: dict) -> dict:
        violations = []
        references = bundle.get("references") or []
        if len(references) > self.config["reference_limit"]:
            violations.append("参考图超过4张")
        for ref in references:
            if not ref.get("path") or not ref.get("annotation"):
                violations.append("参考图缺少路径或逐图标注")
            if any(item.get("field") in {"gender"} for item in ref.get("conflicts", [])):
                violations.append("存在硬约束冲突")
        return {"valid": not violations, "violations": violations, "reference_count": len(references)}
