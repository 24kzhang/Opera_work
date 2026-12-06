from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from settings import PATHS


VALID_TYPES = {"retrieve", "generate"}
VALID_STATUSES = {"running", "queued", "completed", "failed", "cancelled", "submitted_unknown"}
VALID_MODES = {"strict", "grounded", "creative", "legacy"}
VALID_SOURCES = {"frontend", "external"}
TERMINAL = {"completed", "failed", "cancelled", "submitted_unknown"}
ID_PATTERN = re.compile(r"^task-[0-9]{14}-[0-9a-f]{10}$")


class TaskHistoryStore:
    def __init__(self, root: str | Path | None = None):
        default_root = Path(PATHS["generation_jobs"]).parent / "task_history"
        self.root = Path(root or default_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self._summaries = {}

    def _cache_summary(self, path: Path, record: dict) -> None:
        stat = path.stat()
        self._summaries[path.stem] = ((stat.st_mtime_ns, stat.st_size), self._summary(record))

    def _path(self, record_id: str) -> Path:
        if not ID_PATTERN.fullmatch(str(record_id)):
            raise KeyError(record_id)
        return self.root / f"{record_id}.json"

    def _read(self, record_id: str) -> dict:
        path = self._path(record_id)
        if not path.is_file():
            raise KeyError(record_id)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            self._cache_summary(path, record)
            return record
        except (OSError, ValueError) as error:
            raise KeyError(record_id) from error

    @staticmethod
    def _now() -> str:
        return datetime.now().astimezone().isoformat(timespec="milliseconds")

    @staticmethod
    def _timing(record):
        started = record.get("started_at") or record.get("created_at")
        finished = record.get("finished_at")
        if record.get("status") in TERMINAL and not finished:
            finished = record.get("updated_at")
        try:
            start = datetime.fromisoformat(started).astimezone()
            end = datetime.fromisoformat(finished or TaskHistoryStore._now()).astimezone()
            elapsed = max(0, (end - start).total_seconds())
        except (ValueError, TypeError):
            elapsed = None
        return {**record, "started_at": started, "finished_at": finished, "elapsed_seconds": elapsed}

    def _write(self, record: dict) -> None:
        path = self._path(record["id"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        self._cache_summary(path, record)

    @staticmethod
    def _summary(record: dict) -> dict:
        record = TaskHistoryStore._timing(record)
        search_result = record.get("search_result") or {}
        references = search_result.get("reference_bundle", {}).get("references", [])
        generation_result = record.get("generation_result") or {}
        preview_references = generation_result.get("references", references) or []
        generated_images = []
        seen_images = set()
        versions = generation_result.get("versions") or []
        for version in [*versions, {"image_path": generation_result.get("image_path")}]:
            path = version.get("image_path") if isinstance(version, dict) else None
            if isinstance(path, str) and path and path not in seen_images:
                generated_images.append({"path": path})
                seen_images.add(path)
        return {
            "id": record["id"],
            "source": record.get("source", "frontend"),
            "type": record["type"],
            "status": record["status"],
            "prompt": record["prompt"],
            "mode": record["mode"],
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            "started_at": record.get("started_at"), "finished_at": record.get("finished_at"),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "reference_count": len(references),
            "generation_job_id": record.get("generation_job_id"),
            "has_generation_result": bool(generation_result.get("image_path")),
            "reference_images": [{"path": ref["path"], "character": ref.get("character", "")}
                                 for ref in preview_references if ref.get("path")],
            "generated_image_path": generation_result.get("image_path"),
            "generated_images": generated_images,
            "error": record.get("error"),
        }

    def create(self, payload: dict) -> dict:
        task_type = str(payload.get("type", "retrieve"))
        status = str(payload.get("status", "running"))
        mode = str(payload.get("mode", "grounded"))
        source = str(payload.get("source", "frontend"))
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("prompt不能为空")
        if task_type not in VALID_TYPES:
            raise ValueError("type必须是retrieve或generate")
        if status not in VALID_STATUSES:
            raise ValueError("status无效")
        if mode not in VALID_MODES:
            raise ValueError("mode无效")
        if source not in VALID_SOURCES:
            raise ValueError("source无效")
        now = self._now()
        record = {
            "id": f"task-{datetime.now():%Y%m%d%H%M%S}-{uuid4().hex[:10]}",
            "source": source,
            "type": task_type,
            "status": status,
            "prompt": prompt,
            "mode": mode,
            "created_at": now,
            "started_at": now,
            "finished_at": now if status in TERMINAL else None,
            "updated_at": now,
            "search_result": payload.get("search_result"),
            "workflow": payload.get("workflow") or {"summary": "等待任务", "steps": []},
            "focus_entity": payload.get("focus_entity"),
            "generation_job_id": payload.get("generation_job_id"),
            "generation_result": payload.get("generation_result"),
            "error": payload.get("error"),
        }
        record = self._timing(record)
        with self.lock:
            self._write(record)
        return record

    def get(self, record_id: str) -> dict:
        with self.lock:
            return self._timing(self._read(record_id))

    def recover_interrupted_retrievals(self):
        recovered = []
        with self.lock:
            for path in self.root.glob('task-*.json'):
                try:
                    record = self._read(path.stem)
                except KeyError:
                    continue
                if record.get('status') not in {'running', 'queued'} or record.get('generation_job_id'):
                    continue
                if record.get('status') == 'queued' and record.get('search_result'):
                    continue
                workflow = record.get('workflow') or {'steps': []}
                for step in workflow.get('steps', []):
                    if step.get('state') == 'running':
                        step.update(state='error', note='应用已重载，原检索请求已中断')
                workflow['summary'] = '任务已中断'
                self.update(record['id'], {'status':'failed','workflow':workflow,
                    'error':{'code':'service_restarted','message':'应用已重载，原检索请求已中断，请重新开始任务。'}})
                recovered.append(record['id'])
        return recovered

    def update(self, record_id: str, payload: dict, *, finished_at: str | None = None, expected_status: str | None = None) -> dict:
        allowed = {
            "status", "search_result", "workflow", "focus_entity",
            "generation_job_id", "generation_result", "error",
        }
        with self.lock:
            record = self._timing(self._read(record_id))
            if expected_status and record.get('status') != expected_status:
                return record
            if "status" in payload and payload["status"] not in VALID_STATUSES:
                raise ValueError("status无效")
            for key in allowed:
                if key in payload:
                    record[key] = payload[key]
            record["updated_at"] = self._now()
            if record["status"] in TERMINAL:
                record["finished_at"] = finished_at or record.get("finished_at") or record["updated_at"]
            else:
                record["finished_at"] = None
            record = self._timing(record)
            self._write(record)
            return record

    def list(self, *, limit: int = 100, task_type: str = "", status: str = "", query: str = "", source: str = "") -> list[dict]:
        return self.list_page(limit=limit, task_type=task_type, status=status, query=query, source=source)["records"]

    def list_page(self, *, limit: int = 100, offset: int = 0, task_type: str = "", status: str = "", query: str = "", source: str = "") -> dict:
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        query = str(query).strip().casefold()
        records = []
        with self.lock:
            paths = sorted(self.root.glob("task-*.json"), reverse=True)
            present = {path.stem for path in paths}
            for record_id in self._summaries.keys() - present:
                del self._summaries[record_id]
            for path in paths:
                try:
                    stat = path.stat()
                    cached = self._summaries.get(path.stem)
                    if not cached or cached[0] != (stat.st_mtime_ns, stat.st_size):
                        self._read(path.stem)
                    record = self._summaries[path.stem][1]
                except (OSError, KeyError, ValueError):
                    continue
                if task_type and record.get("type") != task_type:
                    continue
                if status and record.get("status") != status:
                    continue
                if source and record.get("source", "frontend") != source:
                    continue
                if query and query not in str(record.get("prompt", "")).casefold():
                    continue
                records.append(record)
        page = [self._timing(record) for record in records[offset:offset + limit]]
        next_offset = offset + len(page) if offset + len(page) < len(records) else None
        return {"records": page, "count": len(page), "total": len(records), "next_offset": next_offset}

    def delete(self, record_id: str) -> dict:
        with self.lock:
            path = self._path(record_id)
            if not path.is_file():
                raise KeyError(record_id)
            path.unlink()
            self._summaries.pop(record_id, None)
        return {"id": record_id, "deleted": True}
