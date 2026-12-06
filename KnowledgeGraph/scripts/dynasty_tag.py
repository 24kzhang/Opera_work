"""为戏曲图片 JSON 添加规范化的朝代字段，支持断点续跑。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


DEFAULT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_MODEL = "qwen3.7-flash"
FIELD_NAME = "朝代"
IGNORED_PARTS = {"_ignored", "_logs", "_qc", "_reports", "__pycache__"}

CANONICAL_DYNASTIES = (
    "上古", "夏朝", "商朝", "西周", "春秋", "战国", "秦朝",
    "西汉", "东汉", "三国", "西晋", "东晋", "南北朝", "隋朝",
    "唐朝", "五代十国", "北宋", "南宋", "辽朝", "西夏", "金朝",
    "元朝", "明朝", "清朝", "民国", "现代", "神话时期", "年代不详",
)

ALIASES = {
    "夏": "夏朝", "商": "商朝", "殷商": "商朝", "周": "西周",
    "春秋时期": "春秋", "战国时期": "战国", "秦": "秦朝",
    "汉朝": "西汉", "汉": "西汉", "西汉时期": "西汉", "东汉时期": "东汉",
    "魏晋": "三国", "魏国": "三国", "蜀汉": "三国", "东吴": "三国",
    "三国时期": "三国", "晋朝": "西晋", "两晋": "西晋",
    "魏晋南北朝": "南北朝", "南北朝时期": "南北朝", "隋": "隋朝",
    "唐": "唐朝", "盛唐": "唐朝", "五代": "五代十国",
    "宋朝": "北宋", "宋": "北宋", "北宋时期": "北宋", "南宋时期": "南宋",
    "辽": "辽朝", "西夏时期": "西夏", "金": "金朝", "金国": "金朝",
    "元": "元朝", "明": "明朝", "明代": "明朝", "明朝时期": "明朝",
    "清": "清朝", "清代": "清朝", "清朝时期": "清朝",
    "民国时期": "民国", "近现代": "现代", "当代": "现代",
    "神话": "神话时期", "传说时期": "神话时期", "未知": "年代不详",
    "不详": "年代不详", "时代不详": "年代不详",
}

SYSTEM_PROMPT = f"""你是中国戏曲剧目时代背景标注专家。根据角色名和剧名判断该角色在该剧中的故事发生朝代。
要求：
1. 只返回 JSON，不要解释，格式为 {{"dynasties":["明朝"],"reason":"简短依据"}}。
2. dynasties 只能从以下规范名称选择：{json.dumps(CANONICAL_DYNASTIES, ensure_ascii=False)}。
3. 必须优先依据剧名对应的故事背景，而不是角色的演员年代、剧目创作年代或图片年代。
4. 同名角色可能出现在不同剧目，必须结合本次剧名判断。
5. 若加上剧名后仍合理对应多个朝代，返回多个不同名称；否则只返回一个。
6. 只有神话故事且无法映射历史朝代时用“神话时期”；确实不能判断才用“年代不详”。"""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
            except json.JSONDecodeError:
                continue
    return rows


def normalize_dynasties(values: Any) -> list[str]:
    if isinstance(values, str):
        values = re.split(r"[,，、;/；]|\s+或\s+|\s+至\s+", values)
    if not isinstance(values, list):
        raise ValueError("dynasties必须为字符串数组")
    result = []
    for item in values:
        text = str(item).strip().strip("《》[]【】")
        text = ALIASES.get(text, text)
        if text not in CANONICAL_DYNASTIES:
            raise ValueError(f"模型返回非规范朝代: {text}")
        if text not in result:
            result.append(text)
    if not result:
        raise ValueError("模型没有返回朝代")
    return result


def parse_model_content(content: Any) -> tuple[list[str], str]:
    if not isinstance(content, str):
        raise ValueError("模型响应内容不是字符串")
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("模型响应中没有JSON对象")
        data = json.loads(match.group())
    if not isinstance(data, dict):
        raise ValueError("模型响应JSON根节点不是对象")
    return normalize_dynasties(data.get("dynasties")), str(data.get("reason") or "").strip()


def group_key(role: str, opera: str) -> str:
    identity = ["opera", opera] if opera else ["role", role, opera]
    raw = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def extract_pair(data: dict[str, Any]) -> tuple[str, str]:
    role = str(
        data.get("role") or data.get("character_name") or data.get("name")
        or data.get("人物名称") or data.get("角色") or ""
    ).strip()
    opera = str(
        data.get("opera") or data.get("opera_name") or data.get("play")
        or data.get("剧名") or data.get("剧目") or ""
    ).strip()
    return role, opera


def call_model(
    session: requests.Session,
    api_key: str,
    url: str,
    model: str,
    roles: list[str],
    opera: str,
    timeout: int,
) -> tuple[list[str], str]:
    response = session.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"剧名：{opera or '未提供'}\n"
                        f"剧中角色示例：{'、'.join(roles[:20]) or '未提供'}\n"
                        "请判断该剧故事背景覆盖的朝代，并对该剧所有角色使用同一结果。"
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 300,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return parse_model_content(payload["choices"][0]["message"]["content"])


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_name(path.name + ".dynasty.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


def load_records(root: Path) -> tuple[list[tuple[Path, dict[str, Any], str, str]], list[dict[str, str]]]:
    records = []
    errors = []
    for path in sorted(root.rglob("*.json")):
        relative = path.relative_to(root)
        if any(part.startswith(".") or part in IGNORED_PARTS for part in relative.parts):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise TypeError("JSON根节点不是对象")
            role, opera = extract_pair(data)
            records.append((path, data, role, opera))
        except Exception as error:
            errors.append({"path": str(path), "error": str(error)})
    return records, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="all_desc")
    parser.add_argument("--state-dir", default="data/dynasty_task")
    parser.add_argument("--url", default=os.getenv("DASHSCOPE_URL", DEFAULT_URL))
    parser.add_argument("--model", default=os.getenv("DASHSCOPE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        print("缺少环境变量 DASHSCOPE_API_KEY", file=sys.stderr)
        return 2

    root = Path(args.root).resolve()
    state_dir = Path(args.state_dir).resolve()
    success_log = state_dir / "success.jsonl"
    failure_log = state_dir / "failure.jsonl"
    progress_file = state_dir / "progress.json"
    records, load_errors = load_records(root)

    success_rows = read_jsonl(success_log)
    cache: dict[str, dict[str, Any]] = {
        str(row.get("key")): row
        for row in success_rows
        if row.get("key") and row.get("dynasties")
    }
    groups: dict[str, list[tuple[Path, dict[str, Any], str, str]]] = defaultdict(list)
    for record in records:
        groups[group_key(record[2], record[3])].append(record)

    stats = Counter()
    stats["json_files"] = len(records)
    stats["invalid_json"] = len(load_errors)
    stats["unique_groups"] = len(groups)
    stats["cached_groups"] = len(cache)
    session = requests.Session()
    processed_new_groups = 0

    for key, items in groups.items():
        opera = items[0][3]
        roles = sorted({item[2] for item in items if item[2]})
        role = roles[0] if roles else ""
        result = cache.get(key)
        if result is None:
            existing_values = []
            for _, data, _, _ in items:
                if FIELD_NAME in data:
                    try:
                        value = normalize_dynasties(data[FIELD_NAME])
                        if value not in existing_values:
                            existing_values.append(value)
                    except ValueError:
                        pass
            if existing_values and not args.force:
                if len(existing_values) != 1:
                    append_jsonl(failure_log, {
                        "time": now(), "key": key, "roles": roles, "opera": opera,
                        "error": f"同一角色剧目存在冲突朝代: {existing_values}",
                    })
                    stats["conflicting_existing_groups"] += 1
                    continue
                result = {
                    "time": now(), "key": key, "roles": roles, "opera": opera,
                    "dynasties": existing_values[0], "reason": "沿用JSON已有规范字段",
                    "source": "existing",
                }
                if not args.dry_run:
                    append_jsonl(success_log, result)
                cache[key] = result
                stats["reused_existing_groups"] += 1
            elif args.dry_run:
                stats["pending_pairs"] += 1
                continue
            else:
                last_error = ""
                for attempt in range(1, args.max_attempts + 1):
                    try:
                        dynasties, reason = call_model(
                            session, api_key, args.url, args.model, roles, opera, args.timeout
                        )
                        result = {
                            "time": now(), "key": key, "roles": roles, "opera": opera,
                            "dynasties": dynasties, "reason": reason,
                            "source": args.model, "attempt": attempt,
                        }
                        append_jsonl(success_log, result)
                        cache[key] = result
                        stats["api_success_groups"] += 1
                        processed_new_groups += 1
                        break
                    except Exception as error:
                        last_error = f"{type(error).__name__}: {error}"
                        stats["api_attempt_failures"] += 1
                        if attempt < args.max_attempts:
                            delay = min(60.0, (2 ** (attempt - 1)) + random.random())
                            time.sleep(delay)
                if result is None:
                    append_jsonl(failure_log, {
                        "time": now(), "key": key, "roles": roles, "opera": opera,
                        "attempts": args.max_attempts, "error": last_error,
                    })
                    stats["failed_groups"] += 1
                    continue

        dynasties = normalize_dynasties(result["dynasties"])
        value: str | list[str] = dynasties[0] if len(dynasties) == 1 else dynasties
        for path, data, _, _ in items:
            if data.get(FIELD_NAME) == value and not args.force:
                stats["unchanged_files"] += 1
                continue
            data[FIELD_NAME] = value
            if not args.dry_run:
                write_json_atomic(path, data)
            stats["updated_files"] += 1

        if not args.dry_run and processed_new_groups % 10 == 0:
            progress_file.parent.mkdir(parents=True, exist_ok=True)
            progress_file.write_text(
                json.dumps({"time": now(), **stats}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if args.limit and processed_new_groups >= args.limit:
            break
        if processed_new_groups and args.sleep > 0:
            time.sleep(args.sleep)

    stats["completed_cached_groups"] = len(cache)
    stats["remaining_groups"] = max(len(groups) - len(cache), 0)
    state_dir.mkdir(parents=True, exist_ok=True)
    progress_file.write_text(
        json.dumps({"time": now(), **stats}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"time": now(), **stats}, ensure_ascii=False, indent=2))
    return 0 if not stats["failed_groups"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
