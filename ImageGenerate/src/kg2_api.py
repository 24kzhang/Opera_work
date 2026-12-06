from __future__ import annotations

import gzip
import os
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from threading import Lock, Thread

from flask import jsonify, render_template, request, send_file, send_from_directory

from generation_jobs import GenerationJobManager
from dataset_paths import dataset_relative, resolve_dataset_file
from flow import FlowService
from graph_store import GraphStore
from retrieval import RetrievalEngine
from search import search as legacy_search
from settings import APP, EMBEDDING, PATHS, RETRIEVAL, flow_options
from task_history import TaskHistoryStore
from visual_review import VisualReviewer, VisualUnavailable
from vector_index import MultimodalVectorIndex
from public_api import register_public_api


COMPRESSED_ASSETS = frozenset({'three.min.js', '3d-force-graph.min.js', 'lucide.min.js'})


@lru_cache(maxsize=len(COMPRESSED_ASSETS))
def gzip_asset(path, version):
    return gzip.compress(path.read_bytes(), compresslevel=3, mtime=0)


def accepts_gzip():
    encodings = request.accept_encodings
    return encodings['gzip'] > 0 and encodings['gzip'] >= encodings['identity']


def register_kg2(app):
    graph = GraphStore()
    engine = RetrievalEngine(graph)
    flow = FlowService(engine)
    jobs = GenerationJobManager(flow)
    history = TaskHistoryStore()
    history.recover_interrupted_retrievals()
    retrieval_lock = Lock()
    active_retrievals = set()
    visual = VisualReviewer()
    from cfg_api import register_settings
    register_settings(app, jobs, background_busy=lambda: bool(active_retrievals))
    base = APP["base_path"].rstrip("/")
    dataset_root = Path(PATHS["dataset_root"])
    generated_root = Path(PATHS["generated_dir"])

    def route(rule, **options):
        return app.route(base + rule, **options)

    def sync_history_job(record):
        job_id = record.get("generation_job_id")
        if not job_id:
            return record
        try:
            job = jobs.get(job_id)
        except KeyError:
            return record
        updates = {
            "status": job.get("status", record.get("status")),
            "generation_result": job.get("result"),
            "error": job.get("error"),
        }
        finished = job.get("finished_at")
        if finished:
            finished = datetime.fromisoformat(finished).astimezone().isoformat(timespec="milliseconds")
        if any(record.get(key) != value for key, value in updates.items()) or (finished and record.get("finished_at") != finished):
            record = history.update(record["id"], updates, finished_at=finished)
        return record

    @app.get("/api/live")
    def kg2_live():
        return jsonify({"status": "healthy", "ready": True, "process_id": os.getpid()})

    @app.get("/api/health")
    @route("/api/health", methods=["GET"])
    def kg2_health():
        graph_status = graph.status()
        vector_required = bool(RETRIEVAL.get("vectors_enabled", True))
        vector_status = engine.vectors.status() if vector_required else {"enabled": False}
        visual_status = visual.status()
        visual_required = bool(RETRIEVAL.get("precision_enabled"))
        ready = bool(
            graph_status.get("ready")
            and (not vector_required or (vector_status["milvus"].get("ready")
                 and vector_status["embedding"].get("ready")))
            and (not visual_required or visual_status.get("ready"))
        )
        return jsonify({
            "status": "healthy" if ready else "degraded", "ready": ready,
            "service": APP["service_id"], "base_path": base, "process_id": os.getpid(),
            "graph": graph_status, "vectors": vector_status,
            "retrieval": {"engine": "current",
                          "precision_enabled": visual_required, "vectors_enabled": vector_required},
            "vision": visual_status,
        }), 200 if ready else 503

    @route("/", methods=["GET"])
    def kg2_index():
        return render_template("kg2.html", base_path=base, default_mode=RETRIEVAL.get("default_mode", "grounded"))

    @app.after_request
    def compress_kg2_json(response):
        if request.endpoint not in {'kg2_graph_query', 'evaluation_results'}:
            return response
        response.vary.add('Accept-Encoding')
        if (response.status_code == 200 and response.is_json and accepts_gzip()
                and (response.content_length or 0) >= 64 * 1024):
            response.set_data(gzip.compress(response.get_data(), compresslevel=3, mtime=0))
            response.headers['Content-Encoding'] = 'gzip'
        return response

    @route("/static/<path:filename>", methods=["GET"])
    def kg2_static(filename):
        folder = Path(app.root_path) / "static" / "kg2"
        if filename not in COMPRESSED_ASSETS:
            return send_from_directory(folder, filename)

        path = folder / filename
        if accepts_gzip() and not request.range and path.is_file():
            stat = path.stat()
            version = f'{stat.st_mtime_ns}-{stat.st_ctime_ns}-{stat.st_size}-gzip'
            response = send_file(BytesIO(gzip_asset(path, version)), download_name=filename,
                                 last_modified=stat.st_mtime, etag=version)
            response.headers['Content-Encoding'] = 'gzip'
        else:
            response = send_from_directory(folder, filename)
        response.vary.add('Accept-Encoding')
        return response

    @route("/image/<path:filename>", methods=["GET"])
    def kg2_image(filename):
        source = resolve_dataset_file(dataset_root, filename)
        if source is None:
            return jsonify({"error": "图片不存在"}), 404
        return send_file(source, conditional=True)

    @route("/preview/<path:filename>", methods=["GET"])
    def kg2_preview(filename):
        return image_preview(dataset_root, filename, (192, 256), "reference")

    @route("/generated-preview/<path:filename>", methods=["GET"])
    def kg2_generated_preview(filename):
        return image_preview(generated_root, filename, (320, 180), "generated")

    def image_preview(root, filename, size, kind):
        import hashlib
        from PIL import Image, ImageOps
        source = resolve_dataset_file(root, filename)
        if source is None:
            return jsonify({"error": "图片不存在"}), 404
        cache = Path(PATHS["graph_db"]).parent / "portraits"
        cache.mkdir(parents=True, exist_ok=True)
        relative = dataset_relative(root, source)
        digest = hashlib.sha256(f"{kind}:{size}:{relative}:{source.stat().st_mtime_ns}".encode()).hexdigest()
        target = cache / f"{digest}.jpg"
        if not target.exists():
            with Image.open(source) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail(size)
                temporary = cache / f"{digest}-{uuid4().hex}.tmp"
                try:
                    image.save(temporary, format="JPEG", quality=85)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        return send_from_directory(cache, target.name, max_age=86400)

    @route("/generated/<path:filename>", methods=["GET"])
    def kg2_generated(filename):
        return send_from_directory(generated_root, filename)

    @route("/api/ontology", methods=["GET"])
    def kg2_ontology():
        return jsonify(graph.ontology())

    @route("/api/index/status", methods=["GET"])
    def kg2_index_status():
        return jsonify(engine.vectors.status() if RETRIEVAL.get("vectors_enabled", True) else {"enabled": False, "message": "向量检索已关闭；图片检索不可用，入库查重仍有独立向量依赖"})

    @route("/api/vision/status", methods=["GET"])
    def kg2_vision_status():
        from visual_review import VisualReviewer
        return jsonify(VisualReviewer().status())

    @route("/api/graph/query", methods=["POST"])
    def kg2_graph_query():
        body = request.get_json(silent=True) or {}
        if body.get("node_id"):
            result = graph.entity(body["node_id"], int(body.get("depth", 1)), int(body.get("limit", 300)))
            return (jsonify(result), 200) if result else (jsonify({"error": "entity_not_found"}), 404)
        if body.get("query"):
            return jsonify({"entities": graph.resolve(body["query"], body.get("types"), int(body.get("limit", 30)))})
        return jsonify(graph.overview(int(body.get("limit", 1200))))

    @route("/api/entities/<path:node_id>", methods=["GET"])
    def kg2_entity(node_id):
        result = graph.entity(node_id, int(request.args.get("depth", 1)), int(request.args.get("limit", 300)))
        return (jsonify(result), 200) if result else (jsonify({"error": "entity_not_found"}), 404)

    @route("/api/retrieve", methods=["POST"])
    def kg2_retrieve():
        body = request.get_json(silent=True) or {}
        if not body.get('background'):
            return execute_retrieval(body)
        if body.get('mode') == 'legacy':
            return jsonify({'error': {'code': 'invalid_request', 'message': '旧版检索请使用同步接口'}}), 400
        identifier = body.get('history_id')
        try:
            record = history.get(identifier)
            if record['prompt'] != str(body.get('prompt', '')).strip() or record['mode'] != body.get('mode', RETRIEVAL.get('default_mode', 'grounded')):
                raise ValueError('任务记录与当前请求不一致')
            with retrieval_lock:
                if identifier in active_retrievals:
                    return jsonify({'background': True, 'history_id': identifier}), 202
                if record['status'] != 'running':
                    raise ValueError('任务已经结束，请恢复记录或重新开始')
                if active_retrievals:
                    return jsonify({'error': {'code': 'retrieval_busy', 'message': '已有检索任务正在执行，请等待完成后再提交'}}), 429
                active_retrievals.add(identifier)
            def work():
                try:
                    with app.app_context():
                        execute_retrieval(body)
                finally:
                    with retrieval_lock:
                        active_retrievals.discard(identifier)
            Thread(target=work, daemon=True, name='kg2-retrieval').start()
            return jsonify({'background': True, 'history_id': identifier}), 202
        except (KeyError, ValueError, TypeError) as error:
            return jsonify({'error': {'code': 'invalid_request', 'message': str(error)}}), 400

    def execute_retrieval(body):
        active_history_id = None

        def fail_history(code, message):
            if active_history_id:
                record = history.get(active_history_id)
                workflow = record.get('workflow') or {'steps': []}
                for step in workflow.get('steps', []):
                    if step.get('state') == 'running':
                        step.update(state='error', note=message)
                workflow['summary'] = '任务失败'
                history.update(active_history_id, {"status": "failed", "workflow": workflow, "error": {"code": code, "message": message}}, expected_status='running')
        prompt = str(body.get("prompt", "")).strip()
        mode = str(body.get("mode", RETRIEVAL.get("default_mode", "grounded")))
        if not prompt:
            return jsonify({"error": {"code": "invalid_request", "message": "prompt不能为空"}}), 400
        if mode == "legacy":
            return jsonify({"mode": "legacy", **legacy_search(prompt)})
        try:
            progress = None
            history_id = body.get("history_id")
            if history_id:
                record = history.get(history_id)
                if record["prompt"] != prompt or record["status"] != "running":
                    raise ValueError("任务记录与当前请求不一致，请重新开始检索")
                active_history_id = history_id
                labels = ["定位目标角色与剧目", "检查目标角色是否有直接扮相", "沿共享实体查找同类型角色",
                          "检索服装与头饰妆容证据", "融合排序并校验约束", "按用途编排参考包"]
                def progress(stage, note):
                    steps = [{"label": label, "state": "done" if index < stage else "running" if index == stage else "pending",
                              "note": note if index == stage else ""} for index, label in enumerate(labels)]
                    history.update(history_id, {"workflow": {"summary": "检索完成" if stage == 6 else "正在执行", "steps": steps}}, expected_status='running')
            result = flow.execute(prompt, mode, **({"progress": progress} if progress else {}))["search_result"]
            if history_id:
                history.update(history_id, {"status": "completed" if record["type"] == "retrieve" else "queued", "search_result": result}, expected_status='running')
            return jsonify(result)
        except VisualUnavailable as error:
            fail_history(error.code, str(error))
            return jsonify({"error": {"code": error.code, "message": str(error)}}), 503
        except ValueError as error:
            fail_history("invalid_request", str(error))
            return jsonify({"error": {"code": "invalid_request", "message": str(error)}}), 400
        except Exception as error:
            fail_history("retrieval_failed", str(error))
            return jsonify({"error": {"code": "retrieval_failed", "message": str(error)}}), 502

    @route("/api/retrieve/image", methods=["POST"])
    def kg2_retrieve_image():
        if not RETRIEVAL.get("vectors_enabled", True):
            return jsonify({"error": {"code": "vectors_disabled", "message": "图片检索需要启用向量检索"}}), 409
        upload = request.files.get("image")
        if not upload:
            return jsonify({"error": {"code": "invalid_request", "message": "必须上传 image"}}), 400
        try:
            return jsonify(flow._engine(flow_options()).rank_image(upload.read(), request.form.get("prompt", "").strip(), request.form.get("mode", RETRIEVAL.get("default_mode", "grounded"))))
        except VisualUnavailable as error:
            return jsonify({"error": {"code": error.code, "message": str(error)}}), 503
        except Exception as error:
            return jsonify({"error": {"code": "image_retrieval_failed", "message": str(error)}}), 502

    @route("/api/generation/jobs", methods=["POST"])
    def kg2_generation_create():
        body = request.get_json(silent=True) or {}
        try:
            if body.get('history_id'):
                with history.lock:
                    record = history.get(body['history_id'])
                    if record['type'] != 'generate' or record['prompt'] != body.get('prompt') or record['mode'] != body.get('mode', RETRIEVAL.get('default_mode', 'grounded')):
                        raise ValueError('任务记录与生图请求不一致')
                    if record.get('generation_job_id'):
                        return jsonify(jobs.get(record['generation_job_id'])), 202
                    if record['status'] != 'queued' or not record.get('search_result'):
                        raise ValueError('检索尚未完成或任务已经结束')
                    job = jobs.create(record['prompt'], record['mode'], record['search_result'])
                    history.update(record['id'], {'generation_job_id': job['id'], 'status': job['status']})
                    return jsonify(job), 202
            job = jobs.create(body.get("prompt", ""), body.get("mode", RETRIEVAL.get("default_mode", "grounded")), body.get("search_result"))
            return jsonify(job), 202
        except ValueError as error:
            return jsonify({"error": {"code": "invalid_request", "message": str(error)}}), 400
        except KeyError:
            return jsonify({'error': {'code': 'history_not_found', 'message': '任务记录不存在'}}), 404

    @route("/api/generation/jobs/<job_id>", methods=["GET"])
    def kg2_generation_get(job_id):
        try:
            return jsonify(jobs.get(job_id))
        except KeyError:
            return jsonify({"error": {"code": "job_not_found", "message": "任务不存在"}}), 404

    @route("/api/generation/jobs/<job_id>", methods=["DELETE"])
    def kg2_generation_delete(job_id):
        try:
            return jsonify(jobs.cancel_or_delete(job_id, request.args.get("delete") == "true"))
        except KeyError:
            return jsonify({"error": {"code": "job_not_found", "message": "任务不存在"}}), 404

    @route('/api/generation/jobs/<job_id>/review', methods=['POST'])
    def kg2_generation_review(job_id):
        try:
            return jsonify(jobs.start_review(job_id)), 202
        except KeyError:
            return jsonify({'error': {'code': 'job_not_found', 'message': '任务不存在'}}), 404
        except ValueError as error:
            return jsonify({'error': {'code': 'invalid_request', 'message': str(error)}}), 400

    @route('/api/generation/jobs/<job_id>/decision', methods=['POST'])
    def kg2_generation_decision(job_id):
        body = request.get_json(silent=True) or {}
        if body.get('decision') != 'keep':
            return jsonify({'error': {'code': 'invalid_request', 'message': '此接口只用于保留结果；修改必须另行明确确认'}}), 400
        try:
            with jobs.lock:
                job = jobs.get(job_id)
                if job['status'] != 'completed' or not (job.get('result') or {}).get('image_path'):
                    raise ValueError('请等待生成与评价完成')
                job['result']['review_decision'] = {'decision': 'keep', 'at': datetime.now().astimezone().isoformat()}
                jobs._write(job)
                return jsonify(job)
        except KeyError:
            return jsonify({'error': {'code': 'job_not_found', 'message': '任务不存在'}}), 404
        except ValueError as error:
            return jsonify({'error': {'code': 'invalid_request', 'message': str(error)}}), 400

    @route('/api/generation/jobs/<job_id>/revise', methods=['POST'])
    def kg2_generation_revise(job_id):
        body = request.get_json(silent=True) or {}
        if body.get('confirmed') is not True:
            return jsonify({'error': {'code': 'confirmation_required', 'message': '请先查看不足并明确确认修改'}}), 400
        try:
            with history.lock, jobs.lock:
                original = history.get(body.get('history_id'))
                if original.get('generation_job_id') != job_id:
                    raise ValueError('任务记录与待修改图片不一致')
                job = jobs.create_revision(job_id, body.get('issue_ids'), body.get('request_id'))
                if not job.get('history_id'):
                    record = history.create({'type': 'generate', 'prompt': job['prompt'], 'mode': job['mode'],
                        'status': job['status'], 'search_result': job.get('search_result'), 'generation_job_id': job['id'],
                        'workflow': {'summary': '用户已确认针对性修改', 'steps': []}})
                    job['history_id'] = record['id']
                    jobs._write(job)
                return jsonify(job), 202
        except KeyError:
            return jsonify({'error': {'code': 'not_found', 'message': '任务或记录不存在'}}), 404
        except ValueError as error:
            return jsonify({'error': {'code': 'invalid_request', 'message': str(error)}}), 400

    @route("/api/history", methods=["GET"])
    def kg2_history_list():
        try:
            page = history.list_page(
                limit=int(request.args.get("limit", 100)),
                offset=int(request.args.get("offset", 0)),
                task_type=request.args.get("type", ""),
                status=request.args.get("status", ""),
                query=request.args.get("query", ""),
                source=request.args.get("source", ""),
            )
            records = page["records"]
            for summary in records:
                if not summary.get("generation_job_id"):
                    continue
                if summary["status"] == "completed" and summary["has_generation_result"]:
                    continue
                record = sync_history_job(history.get(summary["id"]))
                summary.update(history._summary(record))
            return jsonify(page)
        except ValueError as error:
            return jsonify({"error": {"code": "invalid_request", "message": str(error)}}), 400

    @route("/api/history", methods=["POST"])
    def kg2_history_create():
        try:
            return jsonify(history.create(request.get_json(silent=True) or {})), 201
        except ValueError as error:
            return jsonify({"error": {"code": "invalid_request", "message": str(error)}}), 400

    @route("/api/history/<record_id>", methods=["GET"])
    def kg2_history_get(record_id):
        try:
            return jsonify(sync_history_job(history.get(record_id)))
        except KeyError:
            return jsonify({"error": {"code": "history_not_found", "message": "任务记录不存在"}}), 404

    @route("/api/history/<record_id>", methods=["PATCH"])
    def kg2_history_update(record_id):
        try:
            return jsonify(sync_history_job(history.update(record_id, request.get_json(silent=True) or {})))
        except KeyError:
            return jsonify({"error": {"code": "history_not_found", "message": "任务记录不存在"}}), 404
        except ValueError as error:
            return jsonify({"error": {"code": "invalid_request", "message": str(error)}}), 400

    @route("/api/history/<record_id>", methods=["DELETE"])
    def kg2_history_delete(record_id):
        try:
            return jsonify(history.delete(record_id))
        except KeyError:
            return jsonify({"error": {"code": "history_not_found", "message": "任务记录不存在"}}), 404

    register_public_api(app, base=base, graph=graph, flow=flow, jobs=jobs, history=history, visual=visual)
    from ablation_api import register_ablation
    register_ablation(app, base=base)

    @route("/api-test", methods=["GET"])
    def kg2_api_test():
        return render_template("api_test.html", base_path=base)

    app.extensions["kg2"] = {
        "graph": graph, "engine": engine,
        "jobs": jobs, "history": history, "flow": flow,
    }
