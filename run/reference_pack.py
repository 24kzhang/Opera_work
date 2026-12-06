from __future__ import annotations

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from settings import VISION, RETRIEVAL
from visual_review import VisualReviewer, VisualUnavailable, validate_review, valid_box
from query_spec import visual_requirement

VERSION = "reference-pack-v2"
VISUAL_DOMAINS = {"costume", "headdress", "makeup", "prop"}
DOMAIN_NAMES = {
    "identity": "身份",
    "appearance": "服装、头饰与妆容",
    "costume": "服装",
    "headdress": "头饰",
    "makeup": "妆容",
    "prop": "道具",
}
IDENTITY_VISUAL_ATTRIBUTES = {"gender", "age_group"}

FIELD_DOMAINS = {
    "costume": ("costume_type", "costume_formality", "costume_color_primary", "costume_pattern"),
    "headdress": ("headdress_type", "headdress_color"),
    "makeup": ("makeup_type", "face_pattern", "beard_type"),
    "prop": ("props_normalized",),
}
COSTUME_FAMILIES = {
    "靠甲": {"靠", "硬靠", "软靠", "短靠", "长靠", "盔甲", "靠甲", "甲胄"},
    "蟒袍": {"蟒", "蟒袍"},
    "帔": {"帔", "对襟帔"},
    "褶子": {"褶子", "长褶子"},
    "箭衣": {"箭衣", "箭袖"},
    "短打": {"短打"},
    "宫装": {"宫装"},
    "开氅": {"开氅", "大氅"},
    "现代装": {"现代装", "现代服装", "中山装", "衬衫", "工装"},
}


def costume_family(value):
    if isinstance(value, str):
        for prefix in ("银白", "雪白", "藏蓝", "深蓝", "白", "黑", "红", "蓝", "绿", "黄", "紫"):
            if value.startswith(prefix):
                value = value[len(prefix) :]
                break
    for family, names in COSTUME_FAMILIES.items():
        if value in names:
            return family
    return None


def reconcile_review(review, requirements, record):
    metadata = record.get("metadata", {})
    observed_family = costume_family(metadata.get("costume_type"))
    reqs = {req["id"]: req for req in requirements}
    checked = []
    for original in review["checks"]:
        check = dict(original)
        req = reqs[check["requirement_id"]]
        requested = set(filter(None, (costume_family(value) for value in req["values"])))
        armor_detail = any(term in " ".join(req["values"]) for term in ("护肩", "肩甲", "甲片", "靠旗"))
        type_attribute = req["attribute"] in {
            "服装形制",
            "服装类型",
            "服装品类",
            "costume_type",
            "形制",
            "品类",
        }
        disputed = (
            req["domain"] == "costume"
            and req["polarity"] == "positive"
            and observed_family
            and (
                (type_attribute and requested and observed_family not in requested)
                or (armor_detail and observed_family != "靠甲")
            )
        )
        if check["status"] == "match" and disputed:
            check.update(
                status="unknown",
                metadata_disagreement={"field": "costume_type", "value": metadata["costume_type"]},
                observed=f"视觉结论与资料服装标签“{metadata['costume_type']}”冲突，暂不采用该项",
                bbox=None,
            )
        checked.append(check)
    return {**review, "checks": checked}


def corroborate_review(review, requirements, observation):
    facts = observation.get("facts", [])
    reqs = {req["id"]: req for req in requirements}
    checked = []
    for original in review["checks"]:
        check = dict(original)
        req = reqs[check["requirement_id"]]
        terms = [
            term
            for term in (
                "麒麟",
                "团龙",
                "凤凰",
                "八卦",
                "海水江崖",
                "银钉",
                "肩甲",
                "护肩",
                "甲片",
                "靴",
                "凤冠",
                "帅盔",
                "额子",
            )
            if any(term in value for value in req["values"])
        ]
        if any(term in req["attribute"] for term in ("纹样题材", "纹样类型", "图案题材")):
            terms = list(req["values"])
        aliases = {"素面": ["素面", "无纹样", "无图案", "无刺绣"], "银钉": ["银钉", "银色铆钉", "银色钉"]}
        terms = [alias for term in terms for alias in aliases.get(term, [term])]
        if check["status"] == "match" and req["polarity"] == "positive" and terms:
            relevant = [fact for fact in facts if fact.get("domain") == req["domain"]]
            if "旗" in req["region"] or "靠旗" in req["attribute"]:
                relevant = [
                    fact
                    for fact in relevant
                    if "旗" in str(fact.get("region", "")) + str(fact.get("attribute", ""))
                ]
            if not any(any(term in str(fact.get("value", "")) for term in terms) for fact in relevant):
                check.update(
                    status="unknown",
                    independent_support=False,
                    observed="独立图片观察未证实该具体形制或纹样，不采用定向问答的单独结论",
                    bbox=None,
                )
            else:
                check["independent_support"] = True
        checked.append(check)
    return {
        **review,
        "checks": checked,
        "independent_observation": {
            key: observation.get(key) for key in ("cache_key", "image_hash", "version", "model", "revision")
        },
    }


def text_values(value):
    if value is None:
        return []
    return [str(item).replace("色", "") for item in (value if isinstance(value, list) else [value])]


def purpose_requirement(req, purpose):
    if purpose == "identity":
        return (req.get("domain") == "makeup" and visual_requirement(req)) or (
            req.get("domain") == "identity"
            and req.get("attribute") in IDENTITY_VISUAL_ATTRIBUTES
            and req.get("polarity") == "positive"
        )
    return req.get("domain") == purpose and visual_requirement(req)


def meaningful_requirement(req):
    return (
        visual_requirement(req)
        and not any(
            term in req["attribute"].lower()
            for term in ("color", "颜色", "主色", "配色", "发色", "formality", "正式度", "风格")
        )
        and not set(req["values"])
        <= {
            "常服",
            "便装",
            "戏曲服装",
            "素雅",
            "素面",
            "朴素",
            "低调",
            "无纹样",
            "无装饰",
            "自然",
            "利落",
            "少量",
            "端正",
            "可见",
            "保留可见面部",
            "宽松",
            "服装",
            "武将",
            "刀马旦",
            "武生",
            "老生",
            "青衣",
            "花旦",
        }
    )


def attribute_annotation(check, req):
    attribute = str(req.get("attribute") or "").lower()
    domain = req.get("domain")
    if domain == "costume":
        feature = (
            "服装颜色"
            if any(term in attribute for term in ("颜色", "主色", "配色", "color"))
            else (
                "服装纹饰"
                if any(term in attribute for term in ("纹样", "图案", "pattern"))
                else "服装局部形制"
            )
        )
    elif domain == "headdress":
        feature = (
            "头饰颜色"
            if any(term in attribute for term in ("颜色", "主色", "配色", "color"))
            else (
                "头饰纹饰"
                if any(term in attribute for term in ("纹样", "图案", "装饰", "decoration"))
                else "头饰形制"
            )
        )
    elif domain == "makeup":
        feature = (
            "妆容颜色"
            if any(term in attribute for term in ("颜色", "主色", "配色", "color"))
            else (
                "妆容纹饰"
                if any(term in attribute for term in ("脸谱", "纹样", "图案", "pattern"))
                else "妆造局部特征"
            )
        )
    elif domain == "prop":
        feature = "道具局部特征"
    else:
        feature = "身份局部特征"
    is_color = any(term in attribute for term in ("颜色", "主色", "配色", "color"))
    region = str(check.get("region") or "当前可见局部").strip()

    if is_color or region in {"当前可见局部", "局部", "可见局部"}:
        return f"仅参考{feature}"
    return f"仅参考{region}的{feature}"


def proposal_score(candidate, domain, analysis):
    metadata = candidate.record["metadata"]
    matched, total = 0.0, 0.0
    for field in FIELD_DOMAINS.get(domain, ()):
        requested = text_values(analysis.get(field))
        if not requested:
            continue
        weight = 1 if "color" in field else 3
        total += weight
        observed = text_values(metadata.get(field))
        if set(requested) & set(observed):
            matched += weight
        elif field == "costume_type" and {costume_family(item) for item in requested} - {None} & (
            {costume_family(item) for item in observed} - {None}
        ):
            matched += weight * 0.65
        elif "color" in field and any(
            color in item and color in seen
            for item in requested
            for seen in observed
            for color in ("白", "黑", "红", "蓝", "青", "绿", "灰", "黄", "紫", "粉")
        ):
            matched += weight * 0.5
    description = str(
        metadata.get(
            {"costume": "clothing", "headdress": "headwear", "makeup": "face", "prop": "props"}.get(
                domain, ""
            ),
            "",
        )
    )
    detail_hits = sum(
        any(value in description for value in req["values"])
        for req in analysis.get("requirements", [])
        if req["domain"] == domain and req["polarity"] == "positive" and meaningful_requirement(req)
    )

    return (
        matched / max(total, 1) * 10
        + min(detail_hits, 4) * 0.8
        + max(0, candidate.scores.get("vector", 0))
        + candidate.scores.get("quality", 0) * 0.15
    )


def propose_images(candidates, analysis, limit=8):
    proposed, seen = [], set()
    character, opera = analysis.get("character"), analysis.get("opera")

    def add(candidate, field, domain):
        path = candidate.record.get(field)
        if path in seen:
            previous = next(item for item in proposed if item["path"] == path)
            if domain not in previous["domains"]:
                previous["domains"].append(domain)
            return
        if not path or len(proposed) >= limit:
            return
        proposed.append({"candidate": candidate, "path": path, "domain": domain, "domains": [domain]})
        seen.add(path)

    direct = [
        item
        for item in candidates
        if character and item.record["role"] == character and (not opera or item.record["opera"] == opera)
    ]
    for item in direct[:2]:
        add(item, "image_path", "identity")
    domains = list(
        dict.fromkeys(
            req["domain"]
            for req in analysis.get("requirements", [])
            if visual_requirement(req) and req["polarity"] == "positive"
        )
    )
    queues = {
        domain: sorted(candidates, key=lambda item: proposal_score(item, domain, analysis), reverse=True)
        for domain in domains
    }
    for rank in range(limit):
        for domain in domains:
            if rank >= len(queues[domain]):
                continue
            item = queues[domain][rank]

            add(item, "image_path", domain)
    return proposed


def assess_reference(proposal, review, requirements, analysis):
    candidate, domain = proposal["candidate"], proposal["domain"]
    record = candidate.record
    if review.get("quality") != "clear" or not review.get("subject_clear") or review.get("person_count") != 1:
        return None, "主体不唯一、裁剪混入多人或图像不够清晰"
    direct = record["role"] == analysis.get("character") and (
        not analysis.get("opera") or record["opera"] == analysis["opera"]
    )
    req_by_id = {req["id"]: req for req in requirements}
    checks = {check["requirement_id"]: check for check in review["checks"]}
    usable = []
    for req in requirements:
        check = checks[req["id"]]
        if purpose_requirement(req, domain) and req["polarity"] == "positive" and check["status"] == "match":
            usable.append({**check, "requirement": req})
    if domain == "identity":
        if not direct or not review.get("face_visible"):
            return None, "没有目标剧目角色的清晰面部直接证据"
        use_for = ["资料库所标记目标角色的可见脸部轮廓与五官，不证明不可见身体比例"]
        use_for += review.get("identity_traits", [])
        use_for += [attribute_annotation(check, check["requirement"]) for check in usable]
        purpose, grade = "identity", "direct"
    else:
        specific = [check for check in usable if meaningful_requirement(check["requirement"])]
        if domain == "makeup" and analysis.get("character") and not direct:
            specific = [
                check
                for check in specific
                if not set(check["requirement"]["values"]) <= {"俊扮", "旦角妆", "旦角眼妆", "戏曲妆"}
            ]
        if not specific:
            return None, "仅有颜色或泛化类型相似，没有可独立使用的具体造型证据"
        use_for = [attribute_annotation(check, check["requirement"]) for check in usable]
        purpose, grade = domain, "direct" if direct else "analogy"
    conflicts = [
        {
            **check,
            "requested": req_by_id[check["requirement_id"]]["values"],
            "polarity": req_by_id[check["requirement_id"]]["polarity"],
            "domain": req_by_id[check["requirement_id"]]["domain"],
        }
        for check in checks.values()
        if check["status"] == "conflict"
    ]
    ignores = ["背景、光照、动作和构图", "没有列入允许参考清单的所有属性", "不可见侧面、背面和被遮挡区域"]
    if domain == "identity":
        ignores += ["原图服装、头饰，以及未列入白名单的髯口和妆容方案；这些必须按本次要求生成"]
    else:
        ignores += ["参考人物的身份和五官，不替换目标角色的脸"]
        ignores += [f"{DOMAIN_NAMES.get(other, other)}整体方案" for other in VISUAL_DOMAINS - {domain}]
    ignores += [
        f"{check.get('region') or '该区域'}的冲突内容不继承，按用户文字要求生成" for check in conflicts
    ]
    missing = [
        req
        for req in requirements
        if purpose_requirement(req, domain)
        and req["polarity"] == "positive"
        and checks[req["id"]]["status"] != "match"
    ]
    scope = "身份局部" if domain == "identity" else "局部属性" if missing or conflicts else "指定属性"
    annotation = (
        f"本图只作{DOMAIN_NAMES[domain]}参考，证据范围={scope}。"
        f"允许参考：{'；'.join(use_for)}。必须忽略：{'；'.join(ignores)}。"
        + (
            f"本图不能提供：{'；'.join(req.get('attribute_label') or req['attribute'] for req in missing)}的直接图片证据。"
            if missing
            else ""
        )
    )
    return {
        "purpose": purpose,
        "path": proposal["path"],
        "source_image": record["image_path"],
        "image_id": record["image_id"],
        "character": record["role"],
        "opera": record["opera"],
        "appearance_id": record["appearance_id"],
        "evidence_level": grade,
        "scope": scope,
        "use_for": use_for,
        "feature_regions": use_for,
        "inherit": use_for,
        "ignore": ignores,
        "annotation": annotation,
        "matched_requirements": [check["requirement_id"] for check in usable],
        "regions": [
            {"label": check["observed"], "bbox": check["bbox"]} for check in usable if check.get("bbox")
        ],
        "checks": list(checks.values()),
        "excluded_conflicts": conflicts,
        "conflicts": [],
        "missing_requirements": missing,
        "relaxation_path": [] if direct else ["目标造型证据不足，仅借鉴已核验的同类局部，不放宽用户要求"],
        "scores": {**candidate.scores, "verified_attributes": len(usable)},
        "image_hash": review["image_hash"],
        "visual_evidence": {
            key: review.get(key)
            for key in ("cache_key", "version", "model", "revision", "cached", "thinking", "usage")
        },
        "independent_observation": review.get("independent_observation"),
        "identity_bbox": review.get("identity_bbox"),
        "identity_traits": review.get("identity_traits", []),
    }, None


def restrict_reference(reference, identifiers, requirements):
    reqs = {req["id"]: req for req in requirements}
    all_checks = {check["requirement_id"]: check for check in reference["checks"]}
    checks = [
        check
        for check in reference["checks"]
        if check["requirement_id"] in identifiers and check["status"] == "match"
    ]

    def overlaps_source(left, right):
        a, b = left.get("source_span"), right.get("source_span")
        return (
            isinstance(a, list)
            and len(a) == 2
            and isinstance(b, list)
            and len(b) == 2
            and max(a[0], b[0]) < min(a[1], b[1])
        )

    def atomic_phrase_verified(req):
        qualifiers = [
            other
            for other in requirements
            if other["id"] != req["id"]
            and other["domain"] == req["domain"]
            and other["polarity"] == "positive"
            and visual_requirement(other)
            and overlaps_source(req, other)
        ]
        return all(all_checks.get(other["id"], {}).get("status") == "match" for other in qualifiers)

    checks = [check for check in checks if atomic_phrase_verified(reqs[check["requirement_id"]])]
    specific = [check for check in checks if meaningful_requirement(reqs[check["requirement_id"]])]
    boxes = [valid_box(check.get("bbox")) for check in specific]
    boxes = [box for box in boxes if box]

    def overlaps_specific(check):
        box = valid_box(check.get("bbox"))
        if not box:
            return False
        area = (box[2] - box[0]) * (box[3] - box[1])
        for target in boxes:
            overlap = max(0, min(box[2], target[2]) - max(box[0], target[0])) * max(
                0, min(box[3], target[3]) - max(box[1], target[1])
            )
            target_area = (target[2] - target[0]) * (target[3] - target[1])
            if overlap >= 0.8 * min(area, target_area):
                return True
        return False

    retained = []
    for check in checks:
        req = reqs[check["requirement_id"]]
        if meaningful_requirement(req):
            retained.append(check)
        elif not set(req["values"]) <= {"常服", "便装", "朴素", "低调", "素雅"} and overlaps_specific(check):
            retained.append({**check, "region": "当前参考局部"})
    checks = retained
    uses = [attribute_annotation(check, reqs[check["requirement_id"]]) for check in checks]
    return {
        **reference,
        "use_for": uses,
        "feature_regions": uses,
        "inherit": uses,
        "matched_requirements": [check["requirement_id"] for check in checks],
        "regions": [
            {"label": reqs[check["requirement_id"]]["attribute"], "bbox": check["bbox"]}
            for check in specific
            if check.get("bbox")
        ],
        "annotation": f"本图只作{DOMAIN_NAMES[reference['purpose']]}的指定局部参考。允许参考：{'；'.join(uses)}。"
        f"必须忽略：{'；'.join(reference['ignore'])}。不允许沿用整个人物五官或整套造型。",
    }


def merge_main_image_references(references, requirements):
    groups = {}
    order = []
    for reference in references:
        if reference.get("purpose") == "identity":
            order.append(reference)
            continue
        key = (reference.get("source_image") or reference.get("path"), reference.get("image_hash"))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(reference)
    merged = []
    for item in order:
        if not isinstance(item, tuple):
            merged.append(item)
            continue
        refs = groups[item]
        if len(refs) == 1:
            merged.append(refs[0])
            continue
        domains = sorted({ref.get("purpose") for ref in refs if ref.get("purpose")})
        uses = list(dict.fromkeys(use for ref in refs for use in ref.get("use_for", [])))
        ignores = list(dict.fromkeys(ignore for ref in refs for ignore in ref.get("ignore", [])))
        checks = []
        matched = []
        regions = []
        for ref in refs:
            for check in ref.get("checks", []):
                if check.get("requirement_id") not in {item.get("requirement_id") for item in checks}:
                    checks.append(check)
            for identifier in ref.get("matched_requirements", []):
                if identifier not in matched:
                    matched.append(identifier)
            regions.extend(ref.get("regions", []))
        missing = [
            req
            for req in requirements
            if req.get("polarity") == "positive"
            and req.get("domain") in domains
            and req.get("id") not in matched
        ]
        primary = refs[0]
        merged.append(
            {
                **primary,
                "purpose": "appearance",
                "domains": domains,
                "scope": "多部位局部",
                "use_for": uses,
                "feature_regions": uses,
                "inherit": uses,
                "ignore": ignores,
                "matched_requirements": matched,
                "missing_requirements": missing,
                "checks": checks,
                "regions": regions,
                "annotation": f"本图只作服装、头饰与妆容的多部位局部参考。允许参考：{'；'.join(uses)}。"
                f"必须忽略：{'；'.join(ignores)}。",
                "evidence_level": (
                    "direct" if any(ref.get("evidence_level") == "direct" for ref in refs) else "analogy"
                ),
            }
        )
    return merged


def evidence_path(graph, record):
    ids = [record["role_id"], record["appearance_id"], record["image_id"]]
    with closing(graph.connect()) as db:
        placeholders = ",".join("?" for _ in ids)
        nodes = [
            dict(row)
            for row in db.execute(
                f"SELECT id,type,name,evidence_count FROM nodes WHERE id IN ({placeholders})", ids
            )
        ]
        edges = [
            dict(row)
            for row in db.execute(
                f"SELECT source,target,type FROM edges WHERE source IN ({placeholders}) AND target IN ({placeholders})",
                ids + ids,
            )
        ]
    return {"nodes": nodes, "edges": edges}


def verify_prepared(reference, requirements, reviewer):
    ids = set(reference["matched_requirements"])
    allowed_domains = set(reference.get("domains") or [])
    if not allowed_domains and reference.get("purpose") in VISUAL_DOMAINS:
        allowed_domains = {reference["purpose"]}

    scoped = [
        req
        for req in requirements
        if req["id"] in ids
        or (allowed_domains and req.get("domain") in allowed_domains)
        or purpose_requirement(req, reference["purpose"])
    ]
    result = reviewer.review_prepared(reference["path"], reference["purpose"], scoped)
    result = validate_review(result, scoped)
    if result["quality"] != "clear" or not result["subject_clear"] or result["person_count"] != 1:
        return None, "实际裁剪图主体或清晰度不合格", result
    if result.get("visible_text"):
        return None, "实际裁剪含有可见文字或仿写文字，会污染要求无文字的生成结果", result

    if reference["purpose"] in {"costume", "headdress", "prop"} and result["face_visible"]:
        return None, "实际非身份裁剪仍含其他人物五官", result
    if reference["purpose"] == "identity" and result.get("face_complete") is not True:
        return None, "实际身份裁剪未完整包含可辨认五官", result
    if reference["purpose"] in {"costume", "headdress", "prop", "appearance"}:
        warning_parts = [str(item) for item in result.get("warnings", [])]
        contamination_terms = ("髯", "胡须", "五官", "脸部", "面部", "妆容")
        visible_contamination = [
            part
            for part in warning_parts
            if reference["purpose"] != "appearance"
            and any(term in part for term in contamination_terms)
            and not any(term in part for term in ("未见", "没有", "不含", "不可见", "未包含"))
        ]
        if visible_contamination:
            return (
                None,
                "实际裁剪仍含其他人物的显著面部或髯口信息，会污染局部参考："
                + "；".join(visible_contamination),
                result,
            )
        foreign_objects = [
            part
            for part in warning_parts
            if "注意区分" in part
            or "额外" in part
            or ("非" in part and "固有" in part)
            or "不属于目标" in part
        ]
        if foreign_objects:
            return (
                None,
                "实际裁剪仍含非目标固有的显著物件，会污染局部参考：" + "；".join(foreign_objects),
                result,
            )
    reqs = {req["id"]: req for req in scoped}
    forbidden = [
        check
        for check in result["checks"]
        if reqs[check["requirement_id"]]["polarity"] == "negative" and check["status"] == "conflict"
    ]
    if forbidden and reference["purpose"] != "identity":
        return (
            None,
            "实际裁剪仍含目标禁用内容，不能仅靠文字要求忽略："
            + "；".join(check["observed"] for check in forbidden),
            result,
        )
    positive_conflicts = [
        check
        for check in result["checks"]
        if reqs[check["requirement_id"]]["polarity"] == "positive" and check["status"] == "conflict"
    ]
    if positive_conflicts:
        prefix = "实际身份裁剪" if reference["purpose"] == "identity" else "实际裁剪"
        return (
            None,
            prefix
            + "含有与目标要求冲突的可见造型，文字说明不足以消除图像污染："
            + "；".join(check["observed"] for check in positive_conflicts),
            result,
        )
    invalid = [
        check for check in result["checks"] if check["requirement_id"] in ids and check["status"] != "match"
    ]
    if invalid and reference["purpose"] == "identity":
        identity_invalid = [
            check for check in invalid if reqs[check["requirement_id"]].get("domain") == "identity"
        ]
        if identity_invalid:
            return (
                None,
                "实际身份裁剪不能清楚证明目标视觉性别或年龄："
                + "；".join(check["observed"] for check in identity_invalid),
                result,
            )
        matched = [
            check
            for check in result["checks"]
            if check["requirement_id"] in ids and check["status"] == "match"
        ]
        uses = [reference["use_for"][0], *reference.get("identity_traits", [])]
        uses += [attribute_annotation(check, reqs[check["requirement_id"]]) for check in matched]
        ignores = reference["ignore"] + [
            f"{reqs[check['requirement_id']]['attribute']}不能由本图证明，按用户文字要求生成"
            for check in invalid
        ]
        return (
            {
                **reference,
                "use_for": uses,
                "feature_regions": uses,
                "inherit": uses,
                "ignore": ignores,
                "matched_requirements": [check["requirement_id"] for check in matched],
                "annotation": f"本图只作目标角色身份参考。允许参考：{'；'.join(uses)}。必须忽略：{'；'.join(ignores)}。",
                "prepared_review": result,
            },
            None,
            result,
        )
    if invalid:
        return (
            None,
            "实际裁剪不能证明全部允许属性：" + "；".join(check["observed"] for check in invalid),
            result,
        )

    prepared_matches = [
        check
        for check in result["checks"]
        if check["status"] == "match"
        and check.get("bbox")
        and reqs[check["requirement_id"]]["polarity"] == "positive"
        and visual_requirement(reqs[check["requirement_id"]])
    ]
    matched_ids = list(
        dict.fromkeys(
            [
                *reference.get("matched_requirements", []),
                *(check["requirement_id"] for check in prepared_matches),
            ]
        )
    )
    additions = [
        attribute_annotation(check, reqs[check["requirement_id"]])
        for check in prepared_matches
        if check["requirement_id"] not in ids
    ]
    if additions:
        uses = list(dict.fromkeys([*reference.get("use_for", []), *additions]))
        missing = [req for req in reference.get("missing_requirements", []) if req["id"] not in matched_ids]
        purpose_name = DOMAIN_NAMES.get(reference["purpose"], reference["purpose"])
        annotation = (
            f"本图只作{purpose_name}的指定局部参考。允许参考：{'；'.join(uses)}。"
            f"必须忽略：{'；'.join(reference.get('ignore', []))}。"
            + (
                f"本图不能提供：{'；'.join(req['attribute'] + '=' + '或'.join(req['values']) for req in missing)}。"
                if missing
                else ""
            )
        )
        reference = {
            **reference,
            "use_for": uses,
            "feature_regions": uses,
            "inherit": uses,
            "annotation": annotation,
            "matched_requirements": matched_ids,
            "missing_requirements": missing,
        }
    return {**reference, "prepared_review": result}, None, result


def build_bundle(graph, analysis, candidates, mode, reviewer=None, progress=None, *, crop_directory=None):
    reviewer = reviewer or VisualReviewer()
    requirements = analysis.get("requirements", [])
    proposed = propose_images(candidates, analysis, min(8, int(VISION.get("online_limit", 8))))
    accepted, rejected, warnings = [], [], []
    inspected = 0
    completed_images = 0
    progress_lock = Lock()
    notify = progress or (lambda stage, note: None)

    def inspect(proposal, shared_review):
        try:
            domain = proposal["domain"]
            ids = {req["id"] for req in requirements if purpose_requirement(req, domain)}
            scoped_review = {
                **shared_review,
                "checks": [check for check in shared_review["checks"] if check["requirement_id"] in ids],
            }
            review = validate_review(scoped_review, requirements)
            review = reconcile_review(review, requirements, proposal["candidate"].record)
            reference, reason = assess_reference(proposal, review, requirements, analysis)
            if reference and domain == "makeup":
                requested_patterns = {
                    req["id"]
                    for req in requirements
                    if req.get("domain") == "makeup"
                    and req.get("attribute") == "face_pattern"
                    and req.get("polarity") == "positive"
                }
                if requested_patterns and not requested_patterns <= set(reference["matched_requirements"]):
                    return (
                        None,
                        {
                            "path": proposal["path"],
                            "reason": "指定脸谱谱式未被图片直接核实，妆容图会产生误导",
                            "review": review,
                        },
                        None,
                    )
            if reference:
                reference["evidence_graph"] = evidence_path(graph, proposal["candidate"].record)
                reference["graph_path"] = [node["name"] for node in reference["evidence_graph"]["nodes"]]
                return reference, None, None
            else:
                return None, {"path": proposal["path"], "reason": reason, "review": review}, None
        except (VisualUnavailable, ValueError) as error:
            return None, {"path": proposal["path"], "reason": str(error)}, str(error)

    def inspect_image(proposal, shared=None):
        nonlocal completed_images
        scoped = [
            req
            for req in requirements
            if any(purpose_requirement(req, domain) for domain in proposal["domains"])
        ]
        try:

            if isinstance(shared, Exception):
                raise shared
            if shared is None:
                shared = reviewer.review(
                    proposal["path"], analysis.get("effective_prompt", analysis.get("raw_prompt", "")), scoped
                )
            results = [inspect({**proposal, "domain": domain}, shared) for domain in proposal["domains"]]
        except (VisualUnavailable, ValueError) as error:
            results = [(None, {"path": proposal["path"], "reason": str(error)}, str(error))]
        with progress_lock:
            completed_images += 1
            notify(4, f"候选图片核验已完成 {completed_images}/{len(proposed)} 张；全部用途均已逐属性检查")
        return results

    def inspection_results():
        if (
            getattr(reviewer, "supports_batch", False) is True
            and getattr(reviewer, "config", {}).get("provider") == "local"
        ):
            from visual_review import BATCH_SIZE

            for start in range(0, len(proposed), BATCH_SIZE):
                group = proposed[start : start + BATCH_SIZE]
                notify(4, f"正在一次核验第 {start+1}–{start+len(group)} 张候选图片（共 {len(proposed)} 张）")
                items = [
                    {
                        "path": proposal["path"],
                        "requirements": [
                            req
                            for req in requirements
                            if any(purpose_requirement(req, domain) for domain in proposal["domains"])
                        ],
                    }
                    for proposal in group
                ]
                try:
                    reviews = reviewer.review_many(items)
                except (VisualUnavailable, ValueError) as error:
                    reviews = [error] * len(group)
                if len(reviews) != len(group):
                    reviews = [VisualUnavailable("多图核验图片数量不完整")] * len(group)
                for proposal, review in zip(group, reviews):
                    yield inspect_image(proposal, review)
        else:
            workers = 1 if getattr(reviewer, "config", {}).get("provider") == "local" else 2
            with ThreadPoolExecutor(max_workers=workers) as pool:

                yield from pool.map(inspect_image, proposed)

    for results in inspection_results():
        for reference, rejection, warning in results:
            inspected += int(warning is None)
            if reference:
                accepted.append(reference)
            if rejection:
                rejected.append(rejection)

    if proposed and not inspected:
        raise VisualUnavailable("候选图片均未完成视觉审核，不能将服务故障当作没有匹配资源")

    accepted = merge_main_image_references(accepted, requirements)
    selected, covered, used_hashes = [], set(), set()
    prepared_calls, prepared_checked = 0, 0
    from reference_crop import prepare_reference

    def add_verified(reference):
        nonlocal prepared_calls, prepared_checked
        used_hashes.add((reference["image_hash"], reference["purpose"]))
        try:
            prepared = prepare_reference(
                reference, **({"directory": crop_directory} if crop_directory else {})
            )
            prepared_calls += 1
            notify(
                4,
                f"候选核验已完成 {len(proposed)}/{len(proposed)} 张，正在重新核验第 {prepared_calls} 张实际裁剪",
            )
            verified, reason, check = verify_prepared(prepared, requirements, reviewer)
            prepared_checked += 1
            if verified:
                selected.append(verified)
                covered.update(verified["matched_requirements"])
            else:
                rejected.append(
                    {
                        "path": reference["path"],
                        "prepared_path": prepared["path"],
                        "reason": reason,
                        "prepared_review": check,
                    }
                )
        except (ValueError, VisualUnavailable) as error:
            rejected.append({"path": reference["path"], "reason": str(error)})

    for identity in (ref for ref in accepted if ref["purpose"] == "identity"):
        add_verified(identity)
        if selected:
            break
    while len(selected) < int(RETRIEVAL["reference_limit"]):
        meaningful_ids = {req["id"] for req in requirements if meaningful_requirement(req)}
        viable = [
            ref
            for ref in accepted
            if ref["purpose"] != "identity"
            and (ref["image_hash"], ref["purpose"]) not in used_hashes
            and (set(ref["matched_requirements"]) - covered) & meaningful_ids
        ]
        if not viable:
            break
        best = max(
            viable,
            key=lambda ref: (
                len((set(ref["matched_requirements"]) - covered) & meaningful_ids),
                len(set(ref["matched_requirements"]) - covered),
                -len(ref["excluded_conflicts"]),
            ),
        )
        add_verified(restrict_reference(best, set(best["matched_requirements"]) - covered, requirements))
    if not selected and prepared_calls and not prepared_checked:
        raise VisualUnavailable("发送前视觉复核未完成，请重试，不能据此改成无参考图生成")
    covered = {identifier for ref in selected for identifier in ref["matched_requirements"]}
    for index, ref in enumerate(selected, 1):
        ref["order"] = index
    requested = [req for req in requirements if visual_requirement(req) and req["polarity"] == "positive"]
    missing = [req for req in requested if req["id"] not in covered]
    bundle = {
        "version": VERSION,
        "references": selected,
        "reference_count": len(selected),
        "grounding_status": "none" if not selected else "partial" if missing else "full",
        "generation_mode": "reference_guided" if selected else "text_only",
        "coverage": {"covered": sorted(covered), "requested": len(requested), "missing": missing},
        "rejected_candidates": rejected,
        "visual_warnings": list(dict.fromkeys(warnings)),
        "relaxed_constraints": list(
            dict.fromkeys(item for ref in selected for item in ref["relaxation_path"])
        ),
        "conflicts": [],
        "selection_basis": {"verified_candidates": len(proposed), "mode": mode},
        "generation_note": "资料库没有直接背面参考；侧面与背面由模型推演，不属于图片直接证据。"
        + (
            "本次没有合格参考图，使用纯文本生成，不能声称造型已有图片佐证。"
            if not selected
            else "只继承逐图明确允许的属性，其余按用户原始要求生成。"
        ),
    }
    return bundle
