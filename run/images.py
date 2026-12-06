import hashlib
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image, ImageOps

from instructions import _request_content, generation_reference_annotation
from settings import MODELS, reference_file


def reference_path(reference):
    path = reference_file(reference["path"])
    digest = reference.get("image_hash")
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"参考图片在核验后发生变化：{reference['path']}")
    return path


def generate(prompt, retrieval, destination):
    references = []
    annotations = []
    for source in retrieval["reference_bundle"]["references"]:
        reference = {**source}
        try:
            path = reference_path(reference)
        except ValueError:
            if reference.get("image_hash") or not reference.get("source_image"):
                raise
            reference["path"] = reference["source_image"]
            path = reference_path(reference)
        reference["use_for"] = reference.get("use_for") or reference.get("inherit") or []
        annotation = generation_reference_annotation(reference)
        annotations.append(f"[图{len(references) + 1}] {annotation}")
        references.append({**reference, "resolved_path": str(path), "annotation": annotation})
    _, instruction = _request_content([None] * len(references), annotations, prompt, retrieval)
    draw(instruction, [Path(ref["resolved_path"]) for ref in references], destination)
    return {"image_path": str(destination), "references": references, "instruction": instruction}


def draw(instruction, paths, destination):
    if len(instruction) > 4000:
        raise ValueError("生图指令超过本地模型的 4000 字符限制")
    width, height = MODELS["image_width"], MODELS["image_height"]
    base = MODELS["image_url"].rstrip("/")
    params = {"prompt": instruction, "steps": 30, "guidance_scale": 4.0}
    timeout = (10, MODELS["image_timeout"])
    try:
        if paths:
            files = []
            for index, path in enumerate(paths, 1):
                with Image.open(path) as image, BytesIO() as buffer:
                    canvas = ImageOps.pad(image.convert("RGB"), (width, height), color="#eeeeee")
                    canvas.save(buffer, format="PNG")
                    files.append(("image", (f"ref_{index}.png", buffer.getvalue(), "image/png")))
            response = requests.post(base + "/api/edit", data=params, files=files, timeout=timeout)
        else:
            response = requests.post(
                base + "/api/generate", json={**params, "width": width, "height": height}, timeout=timeout
            )
    except (requests.Timeout, requests.ConnectionError) as error:
        raise RuntimeError("未能确认生图请求的结果，请检查模型服务后再决定是否重试") from error
    response.raise_for_status()
    location = response.json().get("url")
    if not isinstance(location, str) or not location:
        raise ValueError("生图服务未返回图片地址")
    image_url = urljoin(base + "/", location)
    output_origin = urlsplit(image_url)
    configured_origin = urlsplit(base)
    if (output_origin.scheme, output_origin.netloc) != (configured_origin.scheme, configured_origin.netloc):
        raise ValueError("生图结果地址与所配置的模型服务不一致")
    image_response = requests.get(image_url, timeout=(10, 120), allow_redirects=False)
    image_response.raise_for_status()
    with Image.open(BytesIO(image_response.content)) as image, BytesIO() as buffer:
        image.save(buffer, format="PNG")
        with destination.open("xb") as file:
            file.write(buffer.getbuffer())
