from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from bailian_client import chat_completion, message_text
from settings import BAILIAN, PATHS


FIELDS = (
    "role", "opera", "role_category", "role_subtype", "profession", "gender",
    "character_type", "character_type_normalized", "costume_type",
    "costume_color_primary", "costume_color_secondary", "costume_pattern",
    "costume_formality", "costume_accessories", "headdress_type",
    "headdress_color", "headdress_decoration", "makeup_type", "face_pattern",
    "face_color", "beard_type", "props", "action_type", "emotion",
    "body_type", "scene_type", "scene_description", "view_angle", "composition",
    "description",
)

SYSTEM_PROMPT = """你是京剧图片 JSON 描述字段规范化助手，只改写 description 字段。
目标是让同一类行当、服装、头饰、妆容、髯口、道具使用同一套术语，减少同义异写。
必须遵守：
1. 只输出 JSON 对象：{"items":[{"path":"相对路径","description":"新描述"}]}。
2. 不新增图片里或字段里没有依据的事实；不识别人脸；不凭剧目常识补细节。
3. description 使用四段式：行当与身份：...。扮相妆容：...。服饰道具：...。身形体态与台步：...。
4. 术语按参考规范统一：生旦净丑；蟒、帔、靠、褶、衣及具体细类；俊扮、脸谱、丑扮；黑三、白三、黑满、白满、红扎等髯口。
5. 道具只写砌末；水袖、髯口、翎子、云肩、玉带不要写成道具。
6. 颜色用红、绿、黄、白、黑、紫、粉、蓝、湖、香等规范色；金银只作纹样或刺绣装饰色。
7. 每条新描述控制在 120 到 260 个汉字，语言客观，使用简体中文。
8. path 必须逐字复制输入 path；items 数量和输入 records 数量一致。"""


def iter_json_files(root: Path, include_ignored: bool = False) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*.json")):
        parts = set(path.relative_to(root).parts)
        if not include_ignored and "_ignored" in parts:
            continue
        files.append(path)
    return files


def compact_record(root: Path, path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    record = {key: data.get(key) for key in FIELDS if key in data}
    return {"path": path.relative_to(root).as_posix(), "record": record}


def parse_response(text: str, expected_paths: set[str]) -> dict[str, str]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    payload = json.loads(text)
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("模型响应缺少 items 数组")
    result = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path", "")).strip()
        description = normalize_text(item.get("description", ""))
        if path in expected_paths and description:
            result[path] = description
    missing = sorted(expected_paths - set(result))
    if missing:
        raise ValueError("模型响应缺少路径: " + ", ".join(missing[:5]))
    return result


def normalize_text(value) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", "", text)
    text = text.replace("；", "。").replace(";", "。")
    text = re.sub(r"。+", "。", text)
    return text


def normalize_batch(records: list[dict], guide: str, model: str) -> dict[str, str]:
    paths = {item["path"] for item in records}
    response = chat_completion(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({
                "guide": guide[:18000],
                "records": records,
            }, ensure_ascii=False)},
        ],
        model=model,
        temperature=0.0,
        max_tokens=7000,
        response_format={"type": "json_object"},
        timeout=BAILIAN.get("description_timeout", 120),
        enable_thinking=False,
    )
    return parse_response(message_text(response), paths)


def report_line(path: Path, payload: dict):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_done(report: Path) -> set[str]:
    done = set()
    if not report.exists():
        return done
    for line in report.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("status") == "updated":
            done.add(str(item.get("path", "")))
    return done


def apply_update(root: Path, backup_root: Path, rel_path: str, description: str) -> tuple[str, str]:
    path = root / rel_path
    data = json.loads(path.read_text(encoding="utf-8"))
    before = normalize_text(data.get("description", ""))
    after = normalize_text(description)
    if before == after:
        return before, after
    backup = backup_root / rel_path
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    data["description"] = after
    temp = path.with_suffix(path.suffix + f".{uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    return before, after


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PATHS["dataset_root"])
    parser.add_argument("--guide", type=Path, default=Path("docs/description_normalization_guide.md"))
    parser.add_argument("--model", default=BAILIAN.get("description_model", "qwen3.8-flash"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-ignored", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    guide = args.guide.read_text(encoding="utf-8")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root.parent / "data" / "description_normalization"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "report.jsonl"
    backup_root = root.parent / "backups" / f"description_normalization_{run_id}"
    done = load_done(report) if args.resume else set()
    files = [path for path in iter_json_files(root, args.include_ignored) if path.relative_to(root).as_posix() not in done]
    if args.limit:
        files = files[:args.limit]

    total = len(files)
    print(json.dumps({"total": total, "model": args.model, "apply": args.apply}, ensure_ascii=False))
    for start in range(0, total, max(1, args.batch_size)):
        batch_files = files[start:start + max(1, args.batch_size)]
        records = [compact_record(root, path) for path in batch_files]
        begin = time.monotonic()
        try:
            normalized = normalize_batch(records, guide, args.model)
            for item in records:
                rel_path = item["path"]
                before = normalize_text(item["record"].get("description", ""))
                after = normalized[rel_path]
                changed = before != after
                if args.apply and changed:
                    before, after = apply_update(root, backup_root, rel_path, after)
                report_line(report, {
                    "time": datetime.now().isoformat(), "status": "updated" if args.apply else "planned",
                    "path": rel_path, "changed": changed, "model": args.model,
                    "seconds": round(time.monotonic() - begin, 3),
                    "before_length": len(before), "after_length": len(after),
                    "description": after,
                })
        except Exception as error:
            for item in records:
                report_line(report, {
                    "time": datetime.now().isoformat(), "status": "failed",
                    "path": item["path"], "model": args.model, "error": str(error),
                    "seconds": round(time.monotonic() - begin, 3),
                })
            print(json.dumps({"batch_start": start, "status": "failed", "error": str(error)}, ensure_ascii=False))
            continue
        print(json.dumps({"done": min(start + len(batch_files), total), "total": total}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
