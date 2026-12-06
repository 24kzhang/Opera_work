import base64
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from PIL import Image
import requests

import image_channels
from image_channels import FLUX
from settings import BASE_DIR, MODELS


QWEN = "qwen-image-2.1"
MINIMAX = "minimax-h3-image"
MODELS_BY_ID = {
    QWEN: {"label": "Qwen-Image 2.1", "channels": True, "max_references": 10},
    FLUX: {"label": "FLUX.2 [klein] 4B", "channels": True, "max_references": 4},
    MINIMAX: {"label": "MiniMax H3 Image", "channels": False, "max_references": 9},
}
ENDPOINTS = {
    FLUX: ("OPERA_KG2_FLUX_IMAGE_URL", "flux2-klein-4b.json"),
    MINIMAX: ("OPERA_KG2_MINIMAX_IMAGE_URL", "minimax.json"),
}


def endpoint(model, cid="b"):
    variable, filename = ENDPOINTS[model]
    key = "url"
    if model == FLUX and cid == "a":
        variable += "_PRIMARY"
        key = "url_primary"
    url = os.environ.get(variable, "").strip()
    if not url:
        try:
            config_path = Path(BASE_DIR) / "runtime" / "model-runtime" / filename
            url = json.loads(config_path.read_text(encoding="utf-8")).get(key, "")
        except (OSError, ValueError, AttributeError):
            return None
    parts = urlsplit(url) if isinstance(url, str) else None
    if not parts or parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        return None
    return url.rstrip("/")


def model_info(model, metadata=None):
    if model not in MODELS_BY_ID:
        return None
    info = {"id": model, "label": MODELS_BY_ID[model]["label"], "provider": "local"}
    for key in ("instance", "seed", "width", "height", "id"):
        value = (metadata or {}).get(key)
        if value is not None:
            info["request_id" if key == "id" else key] = value
    return info


def _available(model):
    if model == FLUX:
        return bool(image_channels.enabled_ids(FLUX))
    return model == QWEN or bool(endpoint(model))


def catalog():
    return [{**model_info(model), **spec, "available": _available(model)}
            for model, spec in MODELS_BY_ID.items()
            if model != MINIMAX or endpoint(model)]


def require_model(model):
    if not isinstance(model, str) or model not in MODELS_BY_ID:
        raise ValueError("未知的生图模型")
    if not _available(model):
        raise ValueError(f"{MODELS_BY_ID[model]['label']} 尚未配置")
    return model


def _openai_image(model, instruction, references, on_submit):
    label = MODELS_BY_ID[model]["label"]
    if model == FLUX:
        order = image_channels.candidates("", model=FLUX)
        targets = [(cid, image_channels.base_url(cid, FLUX)) for cid in order]
        targets = [(cid, base) for cid, base in targets if base]
    else:
        base = endpoint(model)
        targets = [(None, base)] if base else []
    if not targets:
        raise ValueError(f"{label} 所选实例尚未配置")
    width, height = int(MODELS["local_width"]), int(MODELS["local_height"])
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError(f"{label} 的输出宽高必须是正的 32 倍数")
    if model == MINIMAX and references:

        instruction = re.sub(r"\[图(\d+)\]", r"<Picture \1>", instruction)
        instruction = "参考图（依次对应）：" + " ".join(
            f"<Picture {index}>" for index in range(1, len(references) + 1)
        ) + "\n" + instruction
    payload = {"model": model, "prompt": instruction, "size": f"{width}x{height}",
               "response_format": "b64_json"}
    timeout = (5, MODELS["local_image_timeout"])
    with ExitStack() as stack:
        files = []
        for index, reference in enumerate(references, 1):
            with Image.open(reference["resolved_path"]) as image:
                buffer = stack.enter_context(BytesIO())
                image.convert("RGB").save(buffer, format="PNG")
            files.append(("image", (f"ref_{index}.png", buffer, "image/png")))
        for index, (cid, base) in enumerate(targets):
            for _, (_, buffer, _) in files:
                buffer.seek(0)
            if on_submit:
                on_submit()
            try:
                if files:
                    response = requests.post(base + "/v1/images/edits", data=payload, files=files, timeout=timeout)
                else:
                    response = requests.post(base + "/v1/images/generations", json=payload, timeout=timeout)
            except requests.Timeout as error:
                pending = RuntimeError(f"{label} 请求超时，结果待确认")
                pending.code = "submitted_unknown"
                raise pending from error
            except requests.ConnectionError as error:
                if cid:
                    image_channels.note_failure(cid, str(error), FLUX)
                if index + 1 < len(targets):
                    continue
                raise RuntimeError(f"{label} 服务不可用，请先在本地模型面板启动") from error
            if cid and response.ok:
                image_channels.note_success(cid, FLUX)
            elif cid and (response.status_code == 429 or 500 <= response.status_code < 600):
                image_channels.note_failure(cid, f"HTTP {response.status_code}", FLUX)
                if index + 1 < len(targets):
                    continue
            break
    if not response.ok:
        if response.status_code in {502, 503}:
            raise RuntimeError(f"{label} 未就绪（HTTP {response.status_code}），请检查模型面板")
        try:
            detail = response.json().get("error") or response.json().get("detail")
            if isinstance(detail, dict):
                detail = detail.get("message")
        except (ValueError, AttributeError):
            detail = None
        raise RuntimeError(f"{label} 生图失败（HTTP {response.status_code}）"
                           + (f"：{str(detail)[:220]}" if detail else ""))
    try:
        result = response.json()
        image = result["data"][0]
        content = base64.b64decode(image["b64_json"], validate=True)
        with Image.open(BytesIO(content)) as decoded:
            width, height = decoded.size
            decoded.verify()
    except (ValueError, IndexError, KeyError, TypeError, OSError) as error:
        raise RuntimeError(f"{label} 返回了无效图片") from error
    return content, {"id": result.get("id"), "seed": image.get("seed"),
                     "width": width, "height": height, "instance": cid}


def generate(model, instruction, references, on_submit=None):
    require_model(model)
    maximum = MODELS_BY_ID[model]["max_references"]
    if len(references) > maximum:
        raise ValueError(f"{MODELS_BY_ID[model]['label']} 最多支持 {maximum} 张输入图片")
    if model == QWEN:
        from local_image import generate as local_generate
        return local_generate(instruction, references, on_submit)
    return _openai_image(model, instruction, references, on_submit)
