from __future__ import annotations

import base64
import json
import mimetypes
import random
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import requests
from PIL import Image

from opera_visual_terms import definitions_for
from prompt_fields import ALL_GROUPS, apply_reference_limit, filter_analysis, filter_references
from prompt_fields import normalize_groups, trim_prompt
from settings import BASE_DIR, BAILIAN, MODELS, GENERATION, PATHS, require_api_key


class GenerationAPIError(RuntimeError):
    code = "generation_api_error"

    def __init__(self, response: requests.Response):
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        api_code = str(payload.get("code") or "http_error")
        message = str(payload.get("message") or response.text or response.reason).strip()
        message = re.sub(r"https?://\S+", "[参考图片地址]", message)
        request_id = str(payload.get("request_id") or response.headers.get("x-request-id") or "").strip()
        detail = f"百炼生图请求失败（HTTP {response.status_code}，{api_code}）：{message}"
        if request_id:
            detail += f"；请求编号 {request_id}"
        super().__init__(detail)


def _legacy_references(result: dict) -> list[dict]:
    references = []
    for ref in result.get("reference_images", []):
        metadata = ref.get("metadata", {})
        references.append({
            "order": len(references) + 1,
            "purpose": {"头部": "identity", "服装": "detail", "原图": "appearance"}.get(ref.get("kind"), "appearance"),
            "path": ref.get("path", ""), "source_image": ref.get("path", ""),
            "character": ref.get("character", ""), "opera": ref.get("opera", ""),
            "appearance_id": "", "inherit": ["图中可见的戏曲造型信息"],
            "ignore": ["背景", "构图", "非目标人物"], "evidence_level": "legacy",
            "conflicts": [], "relaxation_path": ["旧检索兼容入口"],
            "graph_path": [], "scores": {"legacy": ref.get("score", 0)},
            "annotation": "只参考主图中已定位的服装、头饰或妆造区域特征；其余内容不继承。",
        })
    return references[: GENERATION["reference_limit"]]


def _references(result: dict) -> list[dict]:
    if "reference_bundle" in result:
        return (result["reference_bundle"].get("references") or [])[: GENERATION["reference_limit"]]
    return _legacy_references(result)


def _image_content(path: Path) -> dict:
    mime_type = mimetypes.guess_type(path)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"image": f"data:{mime_type};base64,{encoded}"}


def _visual_checklist(result: dict) -> str:
    from query_spec import visual_requirement, requirement_scope
    requirements = (result.get("analysis") or {}).get("requirements", [])
    face_patterns = {value for req in requirements
                     if req.get("attribute") == "face_pattern" and req.get("polarity") == "positive"
                     for value in req.get("values", [])}
    lines = []
    definitions = {"圆领": "领口为圆弧开口，不画成V形交领、斜领或左右交叠",
                   "三绺髯": "髯口必须能数出左、中央、右三束：左右两束较细、中央一束较长；中下段至少有两条清楚的背景间隙，禁止融合成胸前一整片浓密满髯", "黑三绺髯": "髯口必须能数出左、中央、右三束：左右两束较细、中央一束较长；中下段至少有两条清楚的背景间隙，禁止融合成胸前一整片浓密满髯",
                   "三绺髯口": "髯口必须能数出左、中央、右三束：左右两束较细、中央一束较长；中下段至少有两条清楚的背景间隙，禁止融合成胸前一整片浓密满髯",
                   "八字髯": "上唇左右各一小束黑色八字形短髯，左右分开、末端微向外下方，下唇、下巴、下颌线、颈部和衣领全部清楚可见",
                   "元宝脸": "白色元宝形块只覆盖双眼周围、鼻梁和上颊，边界清楚；嘴部、下巴和下颊完整呈现自然肤色",
                   "褶": "采用中国戏曲褶子结构：宽松斜领大襟长袍、衣身自然下垂、袖口连接水袖，领口平贴",
                   "巾": "采用中国戏曲软巾结构：软布贴合头部包扎，前额为简洁折叠布带，脑后整齐收束",
                   "靠": "采用中国戏曲武将靠甲结构，清楚表现护肩、靠肚和甲片层次，不得简化成普通直身绣袍；未明确要求时不要自行添加靠旗",
                   "夫子盔": "采用戏曲红生所戴的夫子盔结构，不得用清代官帽、普通软巾或现代帽形替代",
                   "帅盔": "采用中国戏曲武将帅盔结构，盔体、额饰和两侧装饰层次清楚，不得简化成便帽或普通头巾",
                   "发髻": "头上只盘一个简单黑色圆髻，不戴珠花、点翠、银饰、金属件、凤冠或任何头面装饰；头发全部为黑色，不掺其他颜色",
                   "小巧": "发髻必须小而紧贴头部，不超过拳头大小，不要大髻、高髻或夸张造型",
                   "朴素": "服装无大面积刺绣、珠饰或华丽装饰，不要满身花纹、金线或珠翠"}
    field_definitions = {
        ("beard_type", "无"): "三个视角的上唇、双颊和下巴均保持干净光洁，完整露出下颌与衣领",
        ("costume_accessories", "折扇"): "展开的折扇使用纯白空白扇面和素色扇骨",
        ("props_normalized", "扇"): "扇面保持纯白空白，只呈现扇骨与折叠结构",
    }
    for req in requirements:
        if not visual_requirement(req):
            continue
        prefix = "禁止" if req["polarity"] == "negative" else "优先" if req.get("priority") == "preferred" else "要求"
        attribute = req.get("attribute_label") or req["attribute"]
        line = f"{req['region']}：{prefix}{attribute}={'或'.join(req['values'])}"
        if requirement_scope(req):
            line += f"；原文范围限定：{requirement_scope(req)}"
        if req["polarity"] == "positive" and req.get("attribute") in {
            "costume_accessories", "headdress_decoration", "props_normalized",
        } and len(req["values"]) > 1:
            line += "；上述各项均须同时出现，不是任选其一"
        if req["polarity"] == "positive" and len(req["values"]) == 1:
            details = list(dict.fromkeys(definitions[value] for value in req["values"] if value in definitions))
            details += [field_definitions[(req["attribute"], value)] for value in req["values"]
                        if (req["attribute"], value) in field_definitions]
            if req.get("attribute") == "face_color" and "元宝脸" in face_patterns:
                details.append("该颜色只填入双眼周围、鼻梁和上颊的元宝形块；嘴部、下巴和下颊保持自然肤色")
            if details:
                line += "；" + "；".join(details)
        if req["polarity"] == "positive":
            shared_details = definitions_for(req["attribute"], req["values"])
            if shared_details:
                line += "；" + "；".join(shared_details)
        lines.append(line)
    return "\n".join(lines)


def _identity_checklist(result: dict) -> str:
    analysis = result.get("analysis") or {}
    gender = analysis.get("gender")
    labels = {
        "character": "角色", "opera": "剧目", "gender": "角色视觉性别",
        "age_group": "年龄段", "character_type": "人物类型", "body_type": "体型",
        "role_category": "行当大类", "role_subtype": "行当细分",
    }
    lines = []
    for field, label in labels.items():
        value = analysis.get(field)
        if value in (None, "", []):
            continue
        values = value if isinstance(value, list) else [value]
        if field == "character_type" and gender == "女":
            values = ["老年女性" if item == "老者" else item for item in values]
        line = f"{label}={'、'.join(str(item) for item in values)}"
        if field == "gender":
            if gender == "女":
                line += "；使用柔和的老年女性面部轮廓、较细眉形、女性体态与手部，明确呈现女性角色"
            elif gender == "男":
                line += "；成品的面部轮廓、体态和手部均明确呈现男性角色特征"
        elif field in {"role_category", "role_subtype"}:
            line += "；妆面、神态和穿戴必须符合该行当"
            if field == "role_subtype" and "老旦" in values:
                line += "；老旦按老年女性旦角塑造，采用柔和女性脸型、旦角眉眼与老年女性体态"
        lines.append(line)
    return "\n".join(lines)


def _join_zh(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "、".join(items[:-1]) + "和" + items[-1]


def _beard_instruction(result: dict, enabled: bool = True) -> str:
    if not enabled:
        return ""
    requirements = (result.get("analysis") or {}).get("requirements", [])
    values = []
    for req in requirements:
        attribute = str(req.get("attribute", ""))
        if req.get("polarity") == "positive" and (attribute == "beard_type" or "髯" in attribute):
            values.extend(req.get("values", []))
    if any(value in {"无", "无髯", "无髯口"} for value in values):
        return "三个视角的上唇、双颊和下巴都保持干净光洁，完整露出下颌线、颈部与衣领。"
    if set(values) == {"八字髯"}:
        return "三个视角的上唇左右各保留一小束黑色八字形短髯，左右分开；下唇、下巴、下颌线、颈部和衣领全部清楚可见。"
    if values:
        return f"三个视角必须使用同一种{'或'.join(values)}，其分束、长度和颜色完全一致。"
    return "三个视角的面部与髯口状态保持一致，不自行增加原文没有的面部附着物。"


def _generation_instruction(prompt: str, result: dict, annotations_enabled: bool = True,
                            has_images: bool = True, beard_enabled: bool = True,
                            groups=None) -> str:
    bundle = result.get("reference_bundle") or {}
    note = bundle.get("generation_note") or ""
    effective_prompt = (result.get("analysis") or {}).get("effective_prompt") or prompt
    selected = set(normalize_groups(groups))
    costume = "costume" in selected
    makeup = "makeup" in selected
    parts = [f"用户需求：{effective_prompt.strip()}"]
    identity = _identity_checklist(result)
    if identity:
        parts.append("角色身份硬约束（与逐部位目标同等优先）：\n" + identity)
    checklist = _visual_checklist(result)
    if checklist:
        parts.append("逐部位目标清单（用于核对形状，不覆盖用户原文）：\n" + checklist)
    if has_images and annotations_enabled:
        parts.append("如果提供参考图片，图片后的统一文本按图号逐一标注。必须严格按逐图标注决定可继承区域，禁止把身份参考图中的错误服装、场景或动作混入目标扮相，也禁止把类比服装图中的脸替换目标人物身份。没有图片时仅按文字要求生成，不得声称有图片证据。")
    elif has_images:
        parts.append("如果提供参考图片，它们没有逐图用途说明，只作为不区分用途的整体造型参考；不得假定某一张图专门提供身份、服装、头饰或妆容，也不得把参考人物的脸当作目标角色的脸。没有图片时仅按文字要求生成，不得声称有图片证据。")
    head = "\n\n".join(parts)
    if note:
        head += "\n" + note
    aspects = ["同一角色身份"]
    if costume:
        aspects.append("同一套服装、同一头饰")
    if makeup:
        aspects.append("同一妆容")
    span = "头饰" if costume else "头顶"
    tail = [
        "生成一张横向的中国戏曲人物专业三视图，从左到右依次为同一人物的正面、左侧面、背面全身像。",
        "三个人像必须保持" + "、".join(aspects) + f"和一致身体比例，完整展示{span}至鞋履，不裁切。",
        "三视图中的人物均须自然站立，双脚自然落地，双臂放松下垂、双手自然置于身体两侧，不摆戏曲亮相、舞台身段或表演动作。",
        "双手必须空手，不得拿取、握持、托举或夹持任何道具，也不复制参考图中的持物动作；即使用户原文、目标清单或参考图包含持物要求，也以本条自然站立和空手要求为准。",
    ]
    if has_images and makeup:
        tail.append("身份锚点决定五官与脸型，其他人的妆容局部只决定颜色和画法，不得替换鼻型、嘴型或面部轮廓。")
    beard_note = _beard_instruction(result, beard_enabled)
    if beard_note:
        tail.append(beard_note)
    styled = [word for word, enabled in (("服装", costume), ("头饰", costume), ("妆容", makeup)) if enabled]
    back = ("侧面与背面必须符合正面服装的结构连续性、纹样延续和戏曲穿戴逻辑"
            if costume else "侧面与背面必须符合正面的身体结构连续性与穿戴逻辑")
    if has_images:
        clause = "正面优先保持身份锚点"
        if styled:
            clause += "；" + _join_zh(styled) + "严格按逐部位目标清单生成，清单外的装饰一律不加"
            if costume:
                clause += "；没有头饰参考图时只按文字描述的最简形式生成，严禁用默认华丽头面或珠翠头面填充"
            clause += "。"
        else:
            clause += "。"
        tail.append(clause + back + "，不得伪造为资料库中的直接背面证据。")
    else:
        clause = ""
        if styled:
            clause = (_join_zh(styled) + "严格按逐部位目标清单与用户原文生成，清单外的装饰一律不加，"
                      "严禁用默认华丽头面或珠翠头面填充。")
        tail.append(clause + back + "。")
    sharp = ["脸部", "眼线", "瞳孔", "眉眼"]
    if makeup:
        sharp += ["脸谱", "髯口"]
    if costume:
        sharp += ["头饰", "刺绣和纹样"]
    background = "采用中性纯色摄影棚背景、均匀柔光。" + "、".join(sharp) + "清晰锐利。"
    tail.append(background)
    tail.append("用户未指定画风时，采用照片级写实的人物与真实布料质感，不擅自改成卡通、动画或线稿；用户明确指定其他画风时遵循用户要求。")
    tail.append("画面只能出现一个目标角色，不要群像、遮挡、分镜边框、标题、标签、水印、文字或字母"
                + ("；服装、头饰及其表面也不得出现任何汉字、字母、数字或类似文字的符号。" if costume else "。"))
    return head + "\n\n" + "\n".join(tail)


def _request_content(images: list[dict], annotations: list[str], prompt: str, result: dict,
                     annotations_enabled: bool = True,
                     beard_enabled: bool = True, groups=None) -> tuple[list[dict], str]:
    if annotations_enabled and len(images) != len(annotations):
        raise ValueError("参考图数量与逐图说明数量不一致")
    if images and annotations_enabled:
        prefix = "以下编号仅用于输入图片与标注对应，不能绘制在成品中。必须分别理解，不能互相混用：\n"
        block = prefix + "\n".join(annotations) + "\n\n"
    elif images:
        block = (f"以下提供 {len(images)} 张参考图片，没有逐图用途说明；它们只作为整体造型参考，"
                 "图片中的人物身份、背景、动作与构图都不属于用户文字要求。\n\n")
    else:
        block = "本次没有参考图片，直接按下方文字生成，不绘制任何编号或标签。\n"
    instruction = block + _generation_instruction(prompt, result, annotations_enabled, bool(images),
                                                 beard_enabled, groups)
    if len(instruction) > 5000:
        raise ValueError("完整需求和参考图标注超过模型5000字符限制；不能截断约束，请减少参考项或缩短提示词")
    return [*images, {"text": instruction}], instruction


def gen_photo(prompt: str, search_result: dict, output_subdir: str = "api_images", on_submit=None,
              *, annotations_enabled: bool = True, field_groups=None, reference_limit=None,
              reference_seed=None, bundle_prompt: str | None = None,
              persist_manifest=True, bundle_store=None, image_model=None) -> dict:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt不能为空")
    if not isinstance(search_result, dict):
        raise ValueError("高级生图必须提供检索结果")
    groups = normalize_groups(field_groups)
    trimmed = set(groups) != set(ALL_GROUPS)
    prompt_used = trim_prompt(prompt, groups) if trimmed else prompt
    bundle = search_result.get("reference_bundle") or {}
    if bundle.get("version") == "reference-pack-v2":
        from reference_pack import BundleStore
        stored_prompt = bundle_prompt if isinstance(bundle_prompt, str) and bundle_prompt.strip() else prompt
        search_result = {**search_result,
                         "reference_bundle": (bundle_store or BundleStore()).load(bundle.get("bundle_id"), stored_prompt)}
    if trimmed:
        search_result = {**search_result,
                         "analysis": filter_analysis(search_result.get("analysis") or {}, groups)}

    dataset_root = Path(PATHS["dataset_root"]).resolve()
    output_dir = Path(PATHS["generated_dir"]).resolve()
    if output_subdir:
        output_dir = output_dir / output_subdir

    candidates = filter_references(_references(search_result), groups) if trimmed else _references(search_result)
    effective_limit = reference_limit
    if image_model is not None:
        from ablation_image_models import MODELS_BY_ID, QWEN, require_model
        require_model(image_model)
        if image_model != QWEN:
            maximum = MODELS_BY_ID[image_model]["max_references"]
            effective_limit = min(maximum, reference_limit) if reference_limit is not None else maximum
    selected, wanted, dropped = apply_reference_limit(
        candidates, effective_limit,
        seed=reference_seed if reference_seed is not None else f"{prompt_used[:32]}|{','.join(groups)}")
    beard_enabled = "makeup" in set(groups)

    images = []
    accepted = []
    annotations = []
    for ref in selected:
        image_path = (dataset_root / ref.get("path", "")).resolve()
        from ablation_storage import retrieval_assets, runtime_dir
        transient_reference = (bundle_store is not None and bundle_store.memory is not None
                               and any(image_path.is_relative_to(directory) for directory in
                                       (runtime_dir(Path(BASE_DIR)) / "references",
                                        retrieval_assets(Path(PATHS["generated_dir"])))))
        if not image_path.is_file() or (dataset_root not in image_path.parents and not transient_reference):
            raise ValueError("参考图片丢失或路径无效，请重新检索")
        with Image.open(image_path) as reference_image:
            if min(reference_image.size) < 240:
                raise ValueError("参考局部未满足生图接口240×240最低画布尺寸，请重新检索生成合规参考包")
        if ref.get("image_hash"):
            import hashlib
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != ref["image_hash"]:
                raise ValueError("参考图片在核验后已发生变化，请重新检索")
        annotation = generation_reference_annotation(ref)
        images.append(_image_content(image_path))
        if annotations_enabled:
            annotations.append(f"[图{len(accepted) + 1}] 独立标注：{annotation}")
        accepted.append({**ref, "resolved_path": str(image_path), "annotation": annotation})
    content, instruction = _request_content(images, annotations, prompt_used, search_result,
                                            annotations_enabled, beard_enabled, groups)

    provider = "local" if image_model is not None else MODELS["image_provider"]
    local_metadata = {}
    generation_model = None
    if image_model is not None:
        from ablation_image_models import generate, model_info
        image_bytes, local_metadata = generate(image_model, instruction, accepted, on_submit)
        generation_model = model_info(image_model, local_metadata)
    elif provider == "local":
        from local_image import generate
        image_bytes, local_metadata = generate(instruction, accepted, on_submit)
    else:
        body = {
            "model": BAILIAN["image_model"],
            "input": {"messages": [{"role": "user", "content": content}]},
            "parameters": {"size": BAILIAN["image_size"], "n": 1, "enable_sequential": False, "watermark": False},
        }
        if on_submit:
            on_submit()
        try:
            response = requests.post(
                BAILIAN["image_url"], json=body,
                headers={"Authorization": f"Bearer {require_api_key()}", "Content-Type": "application/json"},
                timeout=BAILIAN["image_timeout"],
            )
        except (requests.Timeout, requests.ConnectionError) as error:
            pending = RuntimeError("远程生图请求结果待确认，请勿自动重复提交")
            pending.code = "submitted_unknown"
            raise pending from error
        if not response.ok:
            raise GenerationAPIError(response)
        payload = response.json()
        choices = payload.get("output", {}).get("choices") or []
        generated_url = next((
            entry.get("image") for choice in choices
            for entry in choice.get("message", {}).get("content", []) if entry.get("image")
        ), None)
        if not generated_url:
            raise RuntimeError(payload.get("message") or payload.get("code") or "生图接口未返回图片")
        if generated_url.startswith("data:"):
            image_bytes = base64.b64decode(generated_url.split(",", 1)[1])
        else:
            download = requests.get(generated_url, timeout=120)
            download.raise_for_status()
            image_bytes = download.content
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"opera_views_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output_path = output_dir / f"{stem}.png"
    manifest_path = output_dir / f"{stem}.json"
    output_path.write_bytes(image_bytes)
    manifest = {
        "created_at": datetime.now().isoformat(), "prompt": prompt,
        "prompt_used": prompt_used, "field_groups": list(groups),
        "reference_limit_setting": reference_limit,
        "reference_candidates": len(candidates), "references_planned": wanted,
        "references_dropped": [ref.get("path") or ref.get("source_image") for ref in dropped],
        "provider": provider, "model": generation_model["id"] if generation_model else (
            MODELS["local_image_model"] if provider == "local" else BAILIAN["image_model"]),
        "size": f"{local_metadata['width']}*{local_metadata['height']}" if provider == "local" else BAILIAN["image_size"],
        "requested_size": f"{MODELS['local_width']}*{MODELS['local_height']}" if provider == "local" else BAILIAN["image_size"],
        "local_result": local_metadata,
        "image_path": str(output_path), "references": accepted,
        "search_result": search_result,
        "generation_mode": "reference_guided" if accepted else "text_only",
        "annotations_enabled": bool(annotations_enabled),
        "request_content_order": [
            *({"type": "image", "path": ref["path"]} for ref in accepted),
            {"type": "text", "annotations": annotations, "instruction": instruction},
        ],
    }
    if persist_manifest:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"image_path": str(output_path), "manifest_path": str(manifest_path) if persist_manifest else None, "search_result": search_result,
            "references": accepted, "generation_mode": manifest["generation_mode"],
            "field_groups": list(groups), "prompt_used": prompt_used,
            "references_planned": wanted, "references_dropped": len(dropped),
            "instance": local_metadata.get("instance"),
            **({"generation_model": generation_model} if generation_model else {})}


def generation_reference_annotation(reference: dict) -> str:
    purpose = {"identity": "目标角色身份", "appearance": "服装、头饰与妆容",
               "costume": "服装局部", "headdress": "头饰局部",
               "makeup": "妆容局部", "prop": "道具局部"}.get(reference.get("purpose"), "指定局部")
    allowed = [clean_annotation(item) for item in reference.get("use_for", []) if str(item).strip()]
    if not allowed:
        allowed = ["图中已经逐项核实的目标属性"]
    missing = [str(req.get('attribute_label') or req.get('attribute') or '指定属性')
               for req in reference.get("missing_requirements", [])]
    annotation = f"本图只作{purpose}参考。只允许继承：{'；'.join(allowed)}。图中其余造型、人物、背景、动作和构图均不继承。"
    if reference.get("reference_scope") == "full":
        annotation = ("本图为原图整幅（未做视觉区域切割），只作" + purpose
                      + f"参考。只允许继承：{'；'.join(allowed)}。图中其余造型、人物、背景、动作和构图均不继承。")
    if missing:
        annotation += f"本图不提供{'；'.join(missing)}的直接图片证据，这些属性只按用户文字目标生成。"
    return annotation


def clean_annotation(value: str) -> str:
    text = " ".join(str(value).split()).strip()
    return text or "只参考图中与目标任务一致的明确视觉信息，忽略背景、其他人物和未标注属性。"
