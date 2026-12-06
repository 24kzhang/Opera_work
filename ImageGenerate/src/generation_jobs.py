from __future__ import annotations

import json
import re
import shutil
import copy
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from gen_photo import gen_photo
from retrieval import RetrievalEngine
from search import search as legacy_search
from settings import GENERATION, PATHS, RETRIEVAL, flow_options
from flow import FlowService
from generation_review import evaluate, revise, revision_checks


class GenerationJobManager:
    def __init__(self, flow=None):
        self.root = Path(PATHS["generation_jobs"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=int(GENERATION["workers"]), thread_name_prefix="kg2-generation")
        self.lock = RLock()
        self.futures: dict[str, Future] = {}
        self.retrieval = RetrievalEngine()
        self.flow = flow or FlowService(self.retrieval)
        self.options = {}
        self._recover()

    def _path(self, job_id: str) -> Path:
        if not re.fullmatch(r"gen-[0-9]{14}-[0-9a-f]{10}", str(job_id)):
            raise KeyError(job_id)
        return self.root / job_id / "job.json"

    def _read(self, job_id: str) -> dict:
        path = self._path(job_id)
        if not path.is_file():
            raise KeyError(job_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, job: dict):
        path = self._path(job["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _recover(self):
        for path in self.root.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if job.get("status") in {"queued", "running"}:
                if (job.get('result') or {}).get('image_path') and job.get('phase') == 'evaluating':
                    job['result']['evaluation'] = {'status': 'failed', 'error': '应用重启中断了评价，图片已保留，可重新评价'}
                    job.update(status='completed', review_status='failed', phase='completed', finished_at=datetime.now().isoformat())
                    self._write(job)
                    continue
                job.update({"status": "submitted_unknown" if job.get("generation_submitted") else "failed", "finished_at": datetime.now().isoformat(), "error": {"code": "service_restarted", "message": "服务重启导致任务中断；若已提交生图，请确认远程结果后再操作"}})
                self._write(job)

    def create(self, prompt: str, mode: str = "grounded", search_result: dict | None = None) -> dict:
        if not str(prompt).strip():
            raise ValueError("prompt不能为空")
        if mode not in {"strict", "grounded", "creative", "legacy"}:
            raise ValueError("检索模式无效")
        if search_result is not None and not isinstance(search_result, dict):
            raise ValueError("检索结果格式无效")
        if search_result and search_result.get("flow_id") and mode != "legacy":
            search_result = self.flow.load(search_result["flow_id"], str(prompt).strip(), mode)
        if RETRIEVAL.get("precision_enabled") and mode != "legacy" and search_result:
            bundle = search_result.get("reference_bundle") or {}
            if bundle.get("version") != "reference-pack-v2":
                search_result = None
            else:
                from reference_pack import BundleStore
                search_result = {**search_result, "reference_bundle": BundleStore().load(bundle.get("bundle_id"), str(prompt).strip())}
        job_id = f"gen-{datetime.now():%Y%m%d%H%M%S}-{uuid4().hex[:10]}"
        job = {"id": job_id, "status": "queued", "prompt": str(prompt).strip(), "mode": mode, "created_at": datetime.now().isoformat(), "started_at": None, "finished_at": None, "result": None, "error": None, "search_result": search_result}
        options = flow_options()
        job["execution"] = {"executor": "current",
                            "vectors_enabled": options["vectors_enabled"]}
        with self.lock:
            self.options[job_id] = options
            self._write(job)
            self.futures[job_id] = self.executor.submit(self._run, job_id)
        return job

    def _run(self, job_id: str):
        with self.lock:
            job = self._read(job_id)
            if job["status"] != "queued":
                self.options.pop(job_id, None)
                return
            job.update({"status": "running", "started_at": datetime.now().isoformat()})
            self._write(job)
        try:
            options = self.options[job_id]
            def cancelled():
                with self.lock:
                    return not self._path(job_id).is_file() or self._read(job_id)["status"] == "cancelled"
            def submitted():
                with self.lock:
                    job["generation_submitted"] = True
                    if not cancelled():
                        self._write(job)
            def generate(search_result):
                if cancelled():
                    raise ValueError("任务已取消")
                return gen_photo(job["prompt"], search_result, output_subdir="jobs", on_submit=submitted)
            if job.get('kind') == 'revision':
                source = job['source_result']
                search_result = job.get('search_result') or source.get('search_result') or {}
                result = revise(job['prompt'], source, job['issue_ids'], submitted,
                    lambda note: self._review_progress(job, note, 'revising'))
            elif job["mode"] == "legacy":
                search_result = job.get("search_result") or legacy_search(job["prompt"])
                result = generate(search_result)
            else:
                output = self.flow.execute(job["prompt"], job["mode"], options=options,
                                           generate=generate, search_result=job.get("search_result"), cancelled=cancelled)
                search_result, result = output["search_result"], output["generation_result"]
                job["workflow"] = output["workflow"]
            if cancelled():
                self.options.pop(job_id, None)
                return
            job.update(result=result, search_result=search_result)
            self._evaluate_result(job)
            job.update({"status": "completed", "finished_at": datetime.now().isoformat(), "result": result, "search_result": search_result})
        except Exception as error:
            job.update({"status": "submitted_unknown" if getattr(error, "code", "") == "submitted_unknown" else "failed",
                        "finished_at": datetime.now().isoformat(), "error": {"code": getattr(error, "code", "generation_failed"), "message": str(error)},
                        "workflow": getattr(error, "workflow", None)})
        with self.lock:
            self.options.pop(job_id, None)
            if self._path(job_id).is_file() and self._read(job_id)["status"] != "cancelled":
                self._write(job)

    def get(self, job_id: str) -> dict:
        return self._read(job_id)

    def _review_progress(self, job, note, phase='evaluating'):
        with self.lock:
            if self._read(job['id'])['status'] == 'cancelled':
                raise ValueError('任务已取消')
            job.update(phase=phase, phase_note=note)
            self._write(job)

    def _evaluate_result(self, job):
        result = job['result']
        result['evaluation'] = {'status': 'running'}
        previous = []
        if job.get('parent_job_id'):
            source = job.get('source_result') or self._read(job['parent_job_id'])['result']
            previous = copy.deepcopy(source.get('versions') or [{'job_id': job['parent_job_id'],
                'image_path': source['image_path'], 'manifest_path': source.get('manifest_path'), 'evaluation': source.get('evaluation')}])
        result['versions'] = previous + [self._version(job)]
        self._review_progress(job, '生成图片已保存，开始评价')
        try:
            result['evaluation'] = evaluate(job['prompt'], result, job.get('search_result') or {},
                lambda note: self._review_progress(job, note))
        except Exception as error:
            result['evaluation'] = {'status': 'failed', 'error': str(error), 'automatic_revision': False}
        result['versions'] = previous + [self._version(job)]
        job.update(phase='completed', review_status=result['evaluation']['status'], phase_note='评价完成，等待用户选择是否修改')

    @staticmethod
    def _version(job):
        result = job['result']
        return {'job_id': job['id'], 'image_path': result['image_path'], 'manifest_path': result.get('manifest_path'),
                'evaluation': copy.deepcopy(result.get('evaluation')), 'created_at': job.get('created_at')}

    def start_review(self, job_id):
        with self.lock:
            job = self._read(job_id)
            if job['status'] in {'queued', 'running'}:
                return job
            if job['status'] != 'completed' or not (job.get('result') or {}).get('image_path'):
                raise ValueError('只能评价已经生成的图片')
            job.update(status='running', phase='evaluating', review_status='running')
            self._write(job)
            self.futures[job_id] = self.executor.submit(self._run_review, job_id)
            return job

    def _run_review(self, job_id):
        job = self._read(job_id)
        self._evaluate_result(job)
        with self.lock:
            if self._read(job_id)['status'] != 'cancelled':
                job['status'] = 'completed'
                self._write(job)

    def create_revision(self, parent_id, issue_ids, request_id):
        if not isinstance(request_id, str) or not re.fullmatch(r'[a-zA-Z0-9-]{16,80}', request_id):
            raise ValueError('修改请求标识无效')
        with self.lock:
            parent = self._read(parent_id)
            existing = parent.get('revision_requests', {}).get(request_id)
            if existing:
                return self._read(existing)
            if parent['status'] != 'completed':
                raise ValueError('请等待生成与评价完成后再修改')
            revision_checks(parent.get('result') or {}, issue_ids)
            active = parent.get('active_revision')
            if active and self._read(active)['status'] in {'queued', 'running'}:
                raise ValueError('已有针对性修改正在执行，请等待完成')
            job_id = f'gen-{datetime.now():%Y%m%d%H%M%S}-{uuid4().hex[:10]}'
            job = {'id': job_id, 'kind': 'revision', 'parent_job_id': parent_id, 'issue_ids': issue_ids,
                   'prompt': parent['prompt'], 'mode': parent['mode'], 'status': 'queued', 'phase': 'revising',
                   'created_at': datetime.now().isoformat(), 'started_at': None, 'finished_at': None,
                   'result': None, 'error': None, 'search_result': parent.get('search_result'), 'user_confirmed': True,
                   'source_result': copy.deepcopy(parent['result'])}
            parent.setdefault('revision_requests', {})[request_id] = job_id
            parent['result']['review_decision'] = {'decision': 'revise', 'issue_ids': issue_ids, 'at': datetime.now().astimezone().isoformat()}
            parent['active_revision'] = job_id
            self._write(parent)
            self.options[job_id] = flow_options()
            self._write(job)
            self.futures[job_id] = self.executor.submit(self._run, job_id)
            return job

    def cancel_or_delete(self, job_id: str, delete: bool = False) -> dict:
        with self.lock:
            job = self._read(job_id)
            future = self.futures.get(job_id)
            if job["status"] in {"queued", "running"}:
                if future:
                    future.cancel()
                job.update({"status": "cancelled", "finished_at": datetime.now().isoformat(), "error": {"code": "cancelled", "message": "任务已取消；已发出的远程生图请求可能仍会完成"}})
                self._write(job)
            if delete and job["status"] not in {"queued", "running"}:
                result = job.get("result") or {}
                for field in ("image_path", "manifest_path"):
                    path = Path(result.get(field, ""))
                    generated_root = Path(PATHS["generated_dir"]).resolve()
                    if path.is_file() and generated_root in path.resolve().parents:
                        path.unlink()
                shutil.rmtree(self._path(job_id).parent)
                return {"id": job_id, "deleted": True}
            return job
