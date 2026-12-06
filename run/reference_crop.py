import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

from settings import PATHS
from visual_review import valid_box


def prepare_reference(reference, *, directory=None):
    root = Path(PATHS["dataset_root"]).resolve()
    source = (root / reference["path"]).resolve()
    if root not in source.parents or not source.is_file():
        raise ValueError("参考来源不在资料库中")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != reference["image_hash"]:
        raise ValueError("原始图片在核验后发生变化")
    boxes = [valid_box(region.get("bbox")) for region in reference.get("regions", [])]
    boxes = [box for box in boxes if box]

    if reference.get("purpose") in {"headdress", "makeup"} and len(boxes) == 1:
        x1, y1, x2, y2 = boxes[0]
        pad_x = max(4, int((x2 - x1) * 0.02))
        pad_y = max(4, int((y2 - y1) * 0.02))
        boxes = [[max(0, x1 - pad_x), max(0, y1 - pad_y), min(1000, x2 + pad_x), min(1000, y2 + pad_y)]]
    if reference["purpose"] == "identity":
        box = valid_box(reference.get("identity_bbox"))
        boxes = [box] if box else []
        if box:
            beard = [
                valid_box(check.get("bbox"))
                for check in reference.get("checks", [])
                if check.get("requirement_id") in reference.get("matched_requirements", [])
                and any(
                    term in check.get("region", "") + check.get("observed", "") for term in ("髯", "胡须")
                )
            ]
            boxes += [item for item in beard if item]
    if not boxes:
        raise ValueError("允许参考的局部尚未可靠定位，未把整张图代替局部发送")
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    if reference["purpose"] == "headdress":
        face = valid_box(reference.get("identity_bbox"))
        if face and x1 < face[2] and x2 > face[0] and y1 < face[1] < y2:
            y2 = face[1]
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        width, height = image.size
        pixels = (
            int(x1 * width / 1000),
            int(y1 * height / 1000),
            min(width, int(x2 * width / 1000) + 1),
            min(height, int(y2 * height / 1000) + 1),
        )
        if min(pixels[2] - pixels[0], pixels[3] - pixels[1]) < 24:
            raise ValueError("允许借鉴的局部像素过少，改用文字要求，不放大伪造细节")
        crop_width, crop_height = pixels[2] - pixels[0], pixels[3] - pixels[1]
        canvas_width, canvas_height = max(240, crop_width), max(240, crop_height)
        offset_x, offset_y = (canvas_width - crop_width) // 2, (canvas_height - crop_height) // 2
        key = hashlib.sha256(json.dumps([digest, pixels, "reference-crop-v2"]).encode()).hexdigest()
        target = (directory or root / "_references") / f"{key}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            canvas = Image.new("RGB", (canvas_width, canvas_height), (128, 128, 128))
            canvas.paste(image.crop(pixels), (offset_x, offset_y))
            canvas.save(target, format="PNG")
    transformed = []
    for region in reference.get("regions", []):
        box = valid_box(region.get("bbox"))
        if box:
            transformed.append(
                {
                    **region,
                    "bbox": [
                        max(
                            0,
                            min(
                                1000,
                                (
                                    (box[i] / 1000 * (width if i % 2 == 0 else height))
                                    - pixels[i % 2]
                                    + (offset_x if i % 2 == 0 else offset_y)
                                )
                                / (canvas_width if i % 2 == 0 else canvas_height)
                                * 1000,
                            ),
                        )
                        for i in range(4)
                    ],
                }
            )
    return {
        **reference,
        "source_path": reference["path"],
        "source_image_hash": digest,
        "path": target.relative_to(root).as_posix() if target.is_relative_to(root) else str(target),
        "image_hash": hashlib.sha256(target.read_bytes()).hexdigest(),
        "source_regions": reference.get("regions", []),
        "regions": transformed,
        "preparation": {
            "method": "exact_crop",
            "source_bbox": [x1, y1, x2, y2],
            "pixels": list(pixels),
            "crop_size": [crop_width, crop_height],
            "canvas_size": [canvas_width, canvas_height],
            "padding": [offset_x, offset_y],
            "note": "灰色留白仅满足接口尺寸限制，不属于参考证据；局部像素未缩放",
        },
    }
