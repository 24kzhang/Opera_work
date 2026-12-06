from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from uuid import uuid4

import requests

from bailian_client import chat_completion, message_text
from prompt_template import (
    FIELD_DOMAINS,
    FIELD_LABELS,
    canonical_attribute,
    canonical_value,
    parse_generation_template,
    query_vocabulary,
    value_has_source_evidence,
)
from settings import BAILIAN, MODELS, PATHS


VERSION = "requirements-v9"
DOMAINS = {"identity", "costume", "headdress", "makeup", "prop", "scene", "output"}
OPERATION_TERMS = ("参考", "借鉴", "约束", "证据", "推演", "复制", "继承", "检索", "匹配", "一致性", "生成", "可见面部")


CLAUSE_ENDS = "，；。！？\n"


def repair_enumerated_source(source: str, prompt: str, values):
    text = str(source or "").strip()
    if "为" not in text:
        return None
    prefix, _, tail = text.partition("为")
    prefix, tail = prefix.strip(), tail.strip()
    if not prefix or not tail:
        return None
    for match in re.finditer(re.escape(prefix + "为"), prompt):
        end = len(prompt)
        for mark in CLAUSE_ENDS:
            found = prompt.find(mark, match.end())
            if 0 <= found < end:
                end = found
        clause = prompt[match.start():end]
        parts = [part.strip() for part in clause[len(prefix) + 1:].split("、") if part.strip()]
        if len(parts) < 2 or tail not in parts:
            continue
        merged = list(dict.fromkeys([*parts, *(values or [])]))
        return clause, merged, "按原文枚举子句补全 source 与 values"
    return None


def visual_requirement(req):
    return (req.get("domain") in {"costume", "headdress", "makeup", "prop"}
            and not any(term in req.get("attribute", "") for term in OPERATION_TERMS)
            and not any(term in " ".join(req.get("values", [])) for term in ("不能改变", "不应", "不得", "不要把", "不能把", "保留可见")))


def requirement_scope(req):
    source = req.get("source", "")
    return source if any(term in source for term in ("只能", "仅限", "只用于", "少量", "少许", "局部点", "不超过", "至多", "至少")) else ""


SYSTEM = """你是戏曲视觉检索需求解析器，只输出 JSON，不补写用户没说的事实。
输出 {fields:{}, requirements:[], ambiguities:[]}。
fields 使用这些字段：character,opera,dynasty,gender,age_group,character_type(数组),
role_category,role_subtype,costume_type,costume_formality,costume_color_primary,
costume_color_secondary,costume_pattern,costume_accessories(数组),headdress_type,headdress_color,
headdress_decoration,makeup_type,face_pattern,face_color,beard_type,props_normalized(数组),
scene_type,scene_mood,scene_time,action_type,emotion,body_type。
所有属性值、region、说明必须用简体中文，禁止 male/casual/kao 等英文值；字段名可用英文。
未明确要求的字段为 null。不要凭历史常识添加剧目、行当、朝代。作品标题不代表场景。
每个 requirement 为 {domain,attribute,values:[可接受值],source:用户原文连续片段,
polarity:positive或negative,priority:required或preferred,region:具体作用部位}。
domain 只能是 identity,costume,headdress,makeup,prop,scene,output。
按独立可检查属性拆分：服装形制、主色、领型、袖型、衣长、纹样题材、纹样位置、靠旗数量、
靠旗纹样、肩部结构、材质、正式度、头饰形制与装饰、妆容、髯口等不能混为一个属性。
复合名词也须拆分：黑靴拆为鞋履颜色=黑、鞋履形制=靴；黑巾拆为头饰颜色=黑、头饰形制=巾。
颜色必须标明作用部位，不能把鞋子颜色归入服装主色。颜色吻合不等于具体品类吻合。
同一个属性的“或/均可”只生成一个 requirements，values 存备选值，不当作同时满足。
明确要求默认 required；只有“最好、可选、优先”等才是 preferred；禁止自行放宽服装。
否定要求独立生成 negative，不能把“不要靠”解析为需要靠。
分清作用域：扎白靠的白属于服装；印堂红和眼梢微红属于妆容，不得污染服装主色。
“头面说明：低调黑巾”的头面只是标题，不能当作珠翠头面要求。
“脸谱：俊扮”的脸谱只是标题，妆容应该是俊扮。正侧背是输出角度，不是检索图片视角硬过滤。
叙事场景不自动要求照片背景相同。类比人物只作为回退说明，不取代主目标人物。
检索操作规则属于output，例如“不能因女性身份相似忽略服装结构”“不合适图片不要凑数”，
它们不是服装、头饰的可见属性。不得生成“服装结构=刀马旦”等没有明确形状的视觉需求。
source 必须逐字复制用户原文，不能改写、不能使用省略号。
source 选最短且能证明该属性的连续片段，通常2到30字，不能把整段用户输入作为每一项source。
“只借鉴褶子剪裁”是output规则，不是另一个服装属性；“妆容不能改变服装颜色”也是output。
“利落、自然、少量、可见、端正”不能代替具体部件和形制，但不得丢失修饰范围。
例如“红色只能用于腰带与少量妆容”，少量与排他区域必须保留在相关需求source和region中，不能改成整脸红妆。
例如“不要蟒袍、官服礼服、扎靠和金刺绣”拆分后，每一项 source 都可复制完整这句话，
不能生成不存在的“不要...扎靠”。values 可以规范化，但不得添加不存在的细节。
老生、武生、刀马旦等是 role_subtype，不是 role_category；后者只能生、旦、净、丑。
三视图、视角、画布、摄影棚、背景、光照、人物数量、无文字、无标签、无边框等都是最终生图输出说明，
原文会自动完整保留给生图模型；不得把这些说明写入 fields、requirements 或 ambiguities，也不要放进 scene_type。
常服写常服，不写休闲。
原文采用“字段为A、B、C”列出多个值时，values 必须完整保留全部值，禁止只取第一项。
原文值已经逐字存在于该字段有限集时必须使用该原值，禁止擅自改成更具体或更宽泛的近义值；例如“道具为鞭”只能输出“鞭”，不能输出“马鞭”。
最多48条 requirements；不要漏掉否定项、数量和位置。"""

MODEL_CLOSED_PARSER = "model-closed-vocabulary-v5"


def closed_vocabulary_system(vocabulary: dict) -> str:
    allowed = {
        field: vocabulary.get("values", {}).get(field, [])
        for field in FIELD_DOMAINS
    }
    compact_system = SYSTEM.replace('输出 {fields:{}, requirements:[], ambiguities:[]}。',
        '唯一输出格式为 {"requirements":[["attribute",["value"],"source","polarity","priority"]],"ambiguities":[]}。')
    compact_system = compact_system.replace('未明确要求的字段为 null。', '未明确要求的字段不输出。')
    compact_system = compact_system.replace(
        '每个 requirement 为 {domain,attribute,values:[可接受值],source:用户原文连续片段,\npolarity:positive或negative,priority:required或preferred,region:具体作用部位}。\ndomain 只能是 identity,costume,headdress,makeup,prop,scene,output。',
        '每个 requirement 是五元素数组：[attribute,values数组,原文连续片段,positive或negative,required或preferred]。\n属性作用部位、用量与范围保留在原文片段内；不生成 domain 或 region 等结构字段。')
    return compact_system + """

本次分析必须严格使用下方知识图谱有限集。fields 的字段名和 requirement.attribute 只能取对象键；字段值和每条 requirement.values
只能逐字取自对应数组，禁止输出同义词、翻译词、组合新词或数组外描述。原文使用近义表达时，只能在语义唯一明确时
选择同字段数组中的标准值；无法唯一确定则省略该字段并写入 ambiguities。每个非空 field 都必须有一条 positive
requirement，source 必须逐字复制用户原文中支持该映射的最短连续片段。不得从文学性内容推断造型。
知识图谱字段有限集：""" + json.dumps(allowed, ensure_ascii=False, separators=(",", ":")) + """

最后检查（优先于通用输出域说明）：本次仅解析检索属性，禁止 domain=output，禁止 attribute=output、output_rule 等数组外键。
三视图、正侧背、全身、灰背景、鞋履完整、光照和排版要求均由生成器原样使用，不需要你提取，也不要写入 ambiguities。
输出紧凑 JSON，不缩进、不换行，省略空字段；不要重复扩写 source 和 region。
原文用顿号列举多个值时（如“服装配件为绦带、战裙、宝剑”），必须由一条 requirement 承载全部值、
source 复制整句，禁止拆成“服装配件为战裙”这种原文里并不连续的片段。
fields 可只包含有原文证据的非空字段；不得根据角色名补写性别、行当或服装。每个非空字段必须对应正向 requirement。
输出前逐项自查：attribute 是有限集键，values 中每个值属于该键的数组，source 是输入中连续出现的原文。
无法符合有限集的造型描述放入 ambiguities，不能创造新键；每个可映射的正向或否定要求必须保留。
唯一允许的输出格式是紧凑协议：{"requirements":[["字段英文键",["标准值"],"原文连续片段","positive或negative","required或preferred"]],"ambiguities":[]}。
每一项必须完整保留上述五个位置，不输出 fields、domain、region、id；这些仅是结构映射，由服务端展开，不需要重复生成。
不要缩进或换行。完整分析全部身份与造型字段，必须保留否定要求和多个值。禁止将完整流程简化成只提取角色名。
"""


def validate_spec(
    prompt: str, payload: dict, template: dict | None = None, vocabulary: dict | None = None,
    *, closed_vocabulary: bool | None = None, allow_semantic_mapping: bool = False,
    require_field_evidence: bool = False,
) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("需求解析结果必须是 JSON 对象")
    template = template or {"detected": False}
    closed = bool(template.get("detected")) if closed_vocabulary is None else closed_vocabulary
    vocabulary = vocabulary or (query_vocabulary() if closed else None)
    requirements, rejected = [], []
    unmapped = []
    seen = set()
    for raw in payload.get("requirements", [])[:64]:
        if not isinstance(raw, dict):
            continue
        source = str(raw.get("source", "")).strip()
        original_source = source
        source_repair = ""
        if source and source not in prompt and ("..." in source or "…" in source):
            fragments = [part for part in re.split(r"\.{3,}|…+", source) if part]
            if len(fragments) >= 2:
                expression = r"[^\n]{0,160}?".join(re.escape(part) for part in fragments)
                matches = list(re.finditer(expression, prompt))
                if len(matches) == 1:
                    source = matches[0].group(0)
                    source_repair = "按唯一字面片段展开省略号"
        if source and source not in prompt:
            negative = next((prefix for prefix in ("不要", "不使用", "不采用", "禁止", "不能使用")
                             if source.startswith(prefix)), "")
            literal = source[len(negative):].strip() if negative else ""
            positions = [match.start() for match in re.finditer(re.escape(literal), prompt)] if literal else []
            if len(positions) == 1:
                position = positions[0]
                clause_start = max(prompt.rfind(mark, 0, position) for mark in "。；！？\n") + 1
                prefix_position = max(prompt.rfind(prefix, clause_start, position + 1)
                                      for prefix in ("不要", "不使用", "不采用", "禁止", "不能使用"))
                if prefix_position >= clause_start and position - prefix_position <= 80:
                    source = prompt[prefix_position:position + len(literal)]
                    source_repair = "按唯一字面位置扩展否定枚举前缀"
        domain = raw.get("domain")
        attribute = str(raw.get("attribute", "")).strip()
        values = raw.get("values")
        attribute_label = attribute
        semantic_mapped = False
        if source:
            repaired = repair_enumerated_source(source, prompt, values)
            if repaired:
                source, values, source_repair = repaired
        if closed and source:
            ignored_spans = [
                item.get("span", []) for item in template.get("ignored_sections", [])
                if len(item.get("span", [])) == 2
            ]
            occurrences = list(re.finditer(re.escape(source), prompt))
            if occurrences and all(
                any(start <= match.start() and match.end() <= end for start, end in ignored_spans)
                for match in occurrences
            ):
                unmapped.append({
                    "attribute": attribute, "values": values, "source": source,
                    "reason": "内容来自已忽略的模板区块（定场诗或重复字段），未用于视觉处理",
                })
                continue
        if closed:
            canonical = canonical_attribute(attribute, str(domain or ""))
            if not canonical:
                unmapped.append({
                    "attribute": attribute, "values": values, "source": source,
                    "reason": "字段不在知识图谱查询字段有限集中",
                })
                continue
            canonical_values, unknown_values = [], []
            if isinstance(values, list):
                for value in values:
                    normalized = canonical_value(canonical, value, vocabulary)
                    source_backed = normalized and value_has_source_evidence(
                        canonical, normalized, source, vocabulary
                    )
                    literal_values = {
                        item for item in vocabulary.get("values", {}).get(canonical, [])
                        if item not in {"无", "其他", "不明确"} and value_has_source_evidence(canonical, item, source, vocabulary)
                    }
                    contradicts_literal = bool(normalized and not source_backed and literal_values)
                    inferred_color = bool("color" in canonical and not source_backed and not re.search(r"红|橙|黄|绿|青|蓝|紫|粉|白|黑|灰|金|银|棕|褐|靛|湖|香|色", source))
                    if normalized and (source_backed or allow_semantic_mapping) and not contradicts_literal and not inferred_color:
                        if normalized not in canonical_values:
                            canonical_values.append(normalized)
                        semantic_mapped = semantic_mapped or not source_backed
                    else:
                        unknown_values.append(value)
            if unknown_values:
                unmapped.append({
                    "attribute": canonical, "values": unknown_values, "source": source,
                    "reason": "取值不在当前有限集或与原文字面证据冲突，未用于检索",
                })
            if not canonical_values:
                continue
            attribute = canonical
            attribute_label = FIELD_LABELS[canonical]
            values = canonical_values
            domain = FIELD_DOMAINS[canonical]
        if (domain not in DOMAINS or not attribute or not source or source not in prompt
                or not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)):
            rejected.append({"source": source, "domain": domain, "attribute": attribute, "values": values,
                             "reason": "domain只能用约定枚举；values须为非空字符串数组；source须为原文连续片段"})
            continue
        polarity = raw.get("polarity", "positive")
        if polarity not in {"positive", "negative"}:
            rejected.append({"source": source, "reason": "否定标记无效"})
            continue
        normalized_requirement = {"domain": domain, "attribute": attribute, "values": values}
        if domain in {"costume", "headdress", "makeup", "prop"} and not visual_requirement(normalized_requirement):
            domain = "output"
        signature = json.dumps([domain, attribute, values, polarity], ensure_ascii=False)
        if signature in seen:
            continue
        seen.add(signature)
        provided_span = raw.get("source_span")
        if (
            source == original_source and isinstance(provided_span, list) and len(provided_span) == 2
            and all(isinstance(value, int) for value in provided_span)
            and 0 <= provided_span[0] <= provided_span[1] <= len(prompt)
            and prompt[provided_span[0]:provided_span[1]] == source
        ):
            start = provided_span[0]
        else:
            start = prompt.index(source)
        requirements.append({
            "id": "req-" + hashlib.sha256(signature.encode()).hexdigest()[:12],
            "domain": domain, "attribute": attribute, "values": values,
            **({"attribute_label": attribute_label} if closed else {}),
            "source": source, "source_span": [start, start + len(source)],
            "polarity": polarity,
            "priority": "preferred" if raw.get("priority") == "preferred" else "required",
            "region": FIELD_LABELS[attribute] if closed else str(raw.get("region") or attribute),
            "origin": "explicit",
            **({"normalization": "model_finite_choice" if semantic_mapped else "literal_or_registered_alias"}
               if closed else {}),
            **({"model_source": original_source, "source_repair": source_repair} if source != original_source else {}),
        })
    positive_evidence = {}
    for requirement in requirements:
        if requirement["polarity"] == "positive":
            positive_evidence.setdefault(requirement["attribute"], set()).update(requirement["values"])
    raw_fields = payload.get("fields") if isinstance(payload.get("fields"), dict) else {}
    fields = raw_fields
    if closed:
        fields = {}
        for raw_field, raw_value in raw_fields.items():
            field = canonical_attribute(raw_field)
            if raw_value in (None, "", []):
                continue
            if not field:
                unmapped.append({
                    "attribute": str(raw_field), "values": raw_value, "source": "",
                    "reason": "fields 字段不在知识图谱查询字段有限集中",
                })
                continue
            values = raw_value if isinstance(raw_value, list) else [raw_value]
            candidate_values = list(dict.fromkeys(filter(None, (
                canonical_value(field, value, vocabulary) for value in values
            ))))
            normalized = candidate_values
            if require_field_evidence:
                normalized = [value for value in candidate_values if value in positive_evidence.get(field, set())]
            if normalized:
                fields[field] = normalized if field in {"character_type", "costume_accessories", "props_normalized"} else normalized[0]
            else:
                unmapped.append({
                    "attribute": field, "values": values, "source": "",
                    "reason": ("字段缺少同值的正向原文需求证据，未用于检索" if candidate_values
                               else "字段值不在当前知识图谱有限集中，未用于检索"),
                })
    public_template = {key: value for key, value in template.items() if key != "analysis_text"}
    ambiguities = payload.get("ambiguities", [])
    if not isinstance(ambiguities, list):
        ambiguities = []
    return {
        "version": VERSION, "requirements": requirements,
        "fields": fields,
        "ambiguities": ambiguities, "rejected_requirements": rejected,
        "unmapped_values": unmapped,
        "closed_vocabulary": closed,
        **({"vocabulary_version": vocabulary["version"], "template": public_template,
            "effective_prompt": template.get("analysis_text", prompt)} if closed else {}),
        "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def parse_requirements(prompt: str, model: str | None = None, *, refresh: bool = False, progress=None, persist=True) -> dict:
    model = model or (MODELS["local_model"] if MODELS["analysis_provider"] == "local" else BAILIAN["analysis_model"])
    template = parse_generation_template(prompt)
    vocabulary = query_vocabulary()
    system = closed_vocabulary_system(vocabulary)
    model_prompt = template.get("analysis_text", prompt)
    root = Path(PATHS["graph_db"]).parent / "query_parser"
    if persist:
        root.mkdir(parents=True, exist_ok=True)
    parser_identity = f"{MODEL_CLOSED_PARSER}:{MODELS['analysis_provider']}:{model}:{MODELS['local_chat_url'] if MODELS['analysis_provider'] == 'local' else BAILIAN['chat_url']}"
    cache_key = hashlib.sha256(json.dumps(
        [VERSION, system, parser_identity, prompt, template.get("version"),
         vocabulary.get("version") if vocabulary else None],
        ensure_ascii=False,
    ).encode()).hexdigest()
    cached = root / f"{cache_key}.json"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": model_prompt}]
    for attempt in range(2):
        spec = None
        invalid_error = None
        assistant_reply = None
        for retry in range(3):
            begin = time.monotonic()
            log = {"model": model, "prompt_hash": cache_key, "repair_attempt": attempt, "network_attempt": retry,
                   "created_at": time.time()}
            try:
                if progress:
                    progress(f"本地需求解析请求已提交，正在等待模型响应（解析第 {attempt + 1} 次）")
                spec = _request(prompt, model, messages, template, vocabulary, **({'progress': progress} if progress else {}))
                assistant_reply = spec.pop("_raw_reply", None)
                log['model_request'] = spec.pop('_model_request', None)
                gaps = spec["rejected_requirements"] + spec["unmapped_values"]
                log.update(status=_contract_status(spec, gaps), result=spec)
                break
            except requests.RequestException as error:
                log.update(status="failed", error=str(error))
                status = getattr(error.response, "status_code", None)
                if MODELS['analysis_provider'] == 'local':
                    reason = str(error) if status else '连接中断或等待超时'
                    raise RuntimeError(f"本地模型需求解析未完成：{reason}。已停止本次请求，未重复提交推理；请稍后重试。") from error
                if status == 504:
                    raise RuntimeError("本地模型需求解析超时，已停止本次任务；请减少开放式描述或使用完整字段模板后重试。") from error
                if retry == 2 or (status and status < 500 and status != 429):
                    raise
                time.sleep(2 ** (retry + 1))
            except (TypeError, ValueError) as error:
                invalid_error = error
                log.update(status="invalid_response", error=str(error))
                break
            finally:
                log["seconds"] = time.monotonic() - begin
                if persist:
                    (root / f"attempt-{uuid4().hex}.json").write_text(
                        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        if spec is None:
            if attempt == 0:
                messages.append({
                    "role": "user",
                    "content": "上次输出不是有效的需求 JSON 对象。请严格按系统约定重新输出完整 JSON。",
                })
                continue
            raise ValueError(f"需求解析模型连续返回无效 JSON：{invalid_error}")
        fatal = structural_issues(spec)
        if not fatal:
            spec["model"] = model
            spec["ambiguities"] = record_vocabulary_gaps(spec.get("ambiguities"), spec.get("unmapped_values"))
            if persist:
                temporary = root / f"{cache_key}-{uuid4().hex}.tmp"
                temporary.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(cached)
            return spec
        if attempt == 0:
            if assistant_reply is not None:
                messages.append({"role": "assistant", "content": assistant_reply})
            messages.append({
                "role": "user",
                "content": (
                    "上次输出存在结构性违规（字段不属于有限集、values 结构无效、source 不是原文连续片段，"
                    "或没有产出任何可用需求）。请重新输出完整结果；"
                    "fields 与 requirement.attribute 必须使用系统列出的英文键，source 必须逐字复制原文，"
                    "也不得删除有效否定要求。注意：若原文值确实不在有限集内，直接省略该条并写入 ambiguities 即可，"
                    "这不是结构性违规。若原文用顿号列举多个值（如“服装配件为绦带、战裙、宝剑”），"
                    "必须由一条 requirement 承载全部值、source 复制整句，不要拆成“服装配件为战裙”这种原文里不存在的片段。"
                    "问题：" + json.dumps(fatal, ensure_ascii=False)
                ),
            })
    raise ValueError(
        "需求解析连续两次结构性违规（字段不在有限集、values 结构无效或 source 非原文片段），未将不完整约束用于检索："
        + json.dumps(fatal[:4], ensure_ascii=False)[:600]
    )


def structural_issues(spec: dict) -> list:
    fatal = list(spec.get("rejected_requirements") or [])
    if not (spec.get("requirements") or []):
        fatal.append({"reason": "模型没有返回可用于检索且有原文证据的有限集需求"})
    return fatal


def record_vocabulary_gaps(ambiguities, unmapped) -> list:
    rows = list(ambiguities or []) if isinstance(ambiguities, list) else []
    seen, items = set(), []
    for row in unmapped or []:
        key = (str(row.get("attribute")), json.dumps(row.get("values"), ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        items.append({"attribute": row.get("attribute"), "values": row.get("values"),
                      "source": row.get("source") or "", "reason": row.get("reason")})
    if items:
        rows.append({
            "kind": "vocabulary_gap",
            "reason": "以下原文值不在知识图谱有限集内，未用于检索；其余需求已正常执行",
            "total": len(items),
            "items": items[:12],
        })
    return rows


def _contract_status(spec: dict, gaps: list) -> str:
    if structural_issues(spec):
        return "invalid_contract"
    return "success_with_vocabulary_gaps" if gaps else "success"


def expand_requirements(payload):
    if not isinstance(payload, dict):
        raise ValueError("需求解析结果必须是对象")
    rows = payload.get("requirements")
    if not isinstance(rows, list):
        raise ValueError("需求列表必须是数组")
    if not rows or isinstance(rows[0], dict):
        return payload
    requirements, fields = [], {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError("需求条目必须完整包含五个位置")
        attribute, values, source, polarity, priority = row
        if attribute not in FIELD_DOMAINS or not isinstance(values, list) or not values:
            raise ValueError("需求字段或取值结构无效")
        if polarity not in {"positive", "negative"} or priority not in {"required", "preferred"}:
            raise ValueError("需求正反标记或优先级无效")
        requirements.append({"attribute": attribute, "values": values, "source": source,
            "domain": FIELD_DOMAINS[attribute], "polarity": polarity, "priority": priority})
        if polarity == "positive":
            if attribute in {"character_type", "costume_accessories", "props_normalized", "headdress_decoration"}:
                fields.setdefault(attribute, []).extend(values)
            elif attribute not in fields:
                fields[attribute] = values[0]
    return {**payload, "fields": fields, "requirements": requirements}


def _request(prompt, model, messages, template, vocabulary, *, progress=None):
    def model_progress(state):
        phase = state.get('phase')
        if state.get('state') == 'queued':
            progress(f"等待本地模型：排队第 {state.get('queue_position', 0)} 位，已等待 {int(state.get('queue_seconds', 0))} 秒")
        elif state.get('state') == 'running':
            label = {'loading':'加载模型','preparing':'准备输入','prefill':'处理输入上下文','generating':'生成解析结果'}.get(phase, '推理')
            tokens = state.get('generated_tokens', 0)
            progress(f"本地模型正在{label}：已推理 {int(state.get('inference_seconds', 0))} 秒，已输出 {tokens} 个令牌")
    response = chat_completion(
        messages,
        model=model,
        temperature=0.05,
        enable_thinking=False,
        response_format={"type": "json_object"},
        max_tokens=4096,
        timeout=BAILIAN["analysis_timeout"],
        **({'progress': model_progress} if progress else {}),
    )
    if response["choices"][0].get("finish_reason") == "length":
        raise ValueError("需求解析响应被截断，不能用于检索")
    content = message_text(response)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    spec = validate_spec(
        prompt, expand_requirements(json.loads(content)), template, vocabulary,
        closed_vocabulary=True, allow_semantic_mapping=True, require_field_evidence=True,
    )
    spec["_raw_reply"] = content
    spec['_model_request'] = {k:response.get(k) for k in ['request_id','elapsed_s','queue_seconds','usage']}
    return spec
