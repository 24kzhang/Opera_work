from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from threading import Lock, Thread
from uuid import uuid4
from pathlib import Path
from urllib.parse import quote

from flask import jsonify, request

from dataset_paths import dataset_relative, resolve_dataset_file
from generation_review import revision_checks
from settings import PATHS, RETRIEVAL, flow_options
from visual_review import VisualUnavailable


def register_public_api(app, *, base, graph, flow, jobs, history, visual):
    prefix = f"{base.rstrip('/')}/openapi/v1"
    retrieval_lock = Lock()
    active_retrievals: set[str] = set()
    generated_root = Path(PATHS["generated_dir"]).resolve()
    dataset_root = Path(PATHS["dataset_root"]).resolve()

    def route(rule, **options):
        return app.route(prefix + rule, **options)

    node_labels = {
        "Dynasty": "朝代", "Opera": "剧目", "DramaticRole": "剧中角色",
        "Character": "人物", "Appearance": "扮相", "Image": "图片证据",
        "RoleCategory": "行当", "RoleSubtype": "行当细分", "CostumeType": "服装类型",
        "CostumeStyle": "服装样式", "HeaddressType": "头饰类型", "HeaddressStyle": "头饰样式",
        "MakeupStyle": "妆容样式", "BeardType": "髯口", "FacePattern": "脸谱",
        "SceneContext": "场景", "Prop": "道具", "Action": "动作", "Color": "颜色",
    }
    edge_labels = {
        "APPEARANCE_USE_HEADDRESS": "扮相使用头饰", "APPEARANCE_USE_MAKEUP": "扮相使用妆容",
        "APPEARANCE_USE_PROP": "扮相使用道具", "APPEARANCE_WEAR_COSTUME": "扮相穿着服装",
        "CROP_DERIVED_FROM_IMAGE": "局部来源于图片", "IMAGE_DEPICTS_APPEARANCE": "图片描绘扮相",
        "IMAGE_HAS_ACTION": "图片包含动作", "IMAGE_HAS_AGE": "图片呈现年龄", "IMAGE_HAS_BODY_TYPE": "图片呈现体型",
        "IMAGE_HAS_COMPOSITION": "图片采用构图", "IMAGE_HAS_EMOTION": "图片呈现情绪", "IMAGE_HAS_GENDER": "图片呈现性别",
        "IMAGE_HAS_QUALITY": "图片质量等级", "IMAGE_HAS_VIEW": "图片拍摄视角", "IMAGE_OBSERVED_IN_SCENE": "图片所在场景",
        "OBSERVED_WITH": "证据中共同出现", "OPERA_HAS_ROLE": "剧目包含角色", "OPERA_SET_IN_DYNASTY": "剧目时代背景",
        "ROLE_BELONGS_TO_CATEGORY": "角色所属行当", "ROLE_BELONGS_TO_SUBTYPE": "角色所属行当细分",
        "ROLE_HAS_APPEARANCE": "角色具有扮相", "ROLE_HAS_CHARACTER_TYPE": "角色人物类型",
        "ROLE_REPRESENTS_CHARACTER": "剧中角色对应人物", "VISUALLY_SIMILAR_TO": "视觉相似",
    }
    node_colors = {
        "Dynasty": "#a33a31", "Opera": "#17675a", "DramaticRole": "#c17c16", "Character": "#72417b",
        "Appearance": "#087b91", "RoleCategory": "#364a59", "RoleSubtype": "#6c5841",
        "CostumeStyle": "#aa4d6f", "CostumeType": "#b65e3f", "HeaddressStyle": "#2870a1",
        "HeaddressType": "#4389af", "MakeupStyle": "#b23e45", "BeardType": "#75607f",
        "FacePattern": "#b85845", "SceneContext": "#48833d", "Image": "#545b60",
        "Crop": "#8a6a3e", "Color": "#9b5969", "Prop": "#736144", "Action": "#577b64",
        "Emotion": "#886683",
    }

    def graph_types(value):
        if isinstance(value, (list, tuple, set)):
            return {str(item).strip() for item in value if str(item).strip()}
        return {item.strip() for item in str(value or "").split(",") if item.strip()}

    def graph_payload(data, *, types=None, min_confidence=0.0, include_observed=True):
        value = deepcopy(data or {})
        nodes = list(value.get("nodes") or [])
        selected = {node.get("id") for node in nodes if node.get("id")}
        if types:
            nodes = [node for node in nodes if node.get("type") in types]
            selected = {node.get("id") for node in nodes if node.get("id")}
        edges = []
        for edge in value.get("edges") or value.get("links") or []:
            if not include_observed and edge.get("type") == "OBSERVED_WITH":
                continue
            confidence = edge.get("confidence")
            try:
                if confidence is not None and float(confidence) < min_confidence:
                    continue
            except (TypeError, ValueError):
                pass
            source = edge.get("source")
            target = edge.get("target")
            source = source.get("id") if isinstance(source, dict) else source
            target = target.get("id") if isinstance(target, dict) else target
            if source in selected and target in selected:
                item = dict(edge)
                item["source"], item["target"] = source, target
                edges.append(item)
        value["nodes"], value["edges"], value["links"] = nodes, edges, edges
        for node in value["nodes"]:
            properties = node.get("properties")
            if not isinstance(properties, dict):
                properties = {}
            path = node.get("thumbnail") or properties.get("image_path")
            url = asset_url(path, dataset_root, "image")
            if url:
                node["thumbnail_url"] = url
                node["preview_url"] = url.replace("/image/", "/preview/", 1)
        value["available_node_types"] = sorted({node.get("type") for node in nodes if node.get("type")})
        value["display"] = {"node_labels": node_labels, "edge_labels": edge_labels, "node_colors": node_colors,
                             "default_background": "#f7f3ef", "default_scope": "图谱总览"}
        return value

    def fail(code, message, status=400):
        return jsonify({"error": {"code": code, "message": str(message)}}), status

    def external_record(record_id):
        record = history.get(record_id)
        if record.get("source", "frontend") != "external":
            raise KeyError(record_id)
        return record

    def asset_url(path, root, route_prefix):
        if not isinstance(path, str) or not path:
            return None
        candidate = Path(path)
        if candidate.is_absolute():
            try:
                relative = candidate.resolve().relative_to(root).as_posix()
            except (OSError, ValueError):
                return None
            if not candidate.is_file():
                return None
            return f"{base.rstrip('/')}/{route_prefix}/{quote(relative, safe='/')}"
        if root == dataset_root:
            resolved = resolve_dataset_file(dataset_root, path)
            if resolved is None:
                return None
            relative = dataset_relative(dataset_root, resolved)
        else:
            resolved = (root / path).resolve()
            if not resolved.is_file():
                return None
            try:
                relative = resolved.relative_to(root).as_posix()
            except (OSError, ValueError):
                return None
        return f"{base.rstrip('/')}/{route_prefix}/{quote(relative, safe='/')}"

    def publicize_search_result(result):
        value = deepcopy(result) if isinstance(result, dict) else result
        if not isinstance(value, dict):
            return value
        for candidate in value.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            url = asset_url(candidate.get("image_path"), dataset_root, "image")
            if url:
                candidate["image_url"] = url
                candidate["preview_url"] = url.replace("/image/", "/preview/", 1)
        bundle = value.get("reference_bundle") or {}
        for reference in bundle.get("references") or []:
            if not isinstance(reference, dict):
                continue
            for field in ("path", "source_path"):
                url = asset_url(reference.get(field), dataset_root, "image")
                if url:
                    key = "image_url" if field == "path" else "source_image_url"
                    reference[key] = url
                    if field == "path":
                        reference["preview_url"] = url.replace("/image/", "/preview/", 1)
        return value

    def public_job(job):
        if not job:
            return job
        value = deepcopy(job)
        if value.get("search_result"):
            value["search_result"] = publicize_search_result(value["search_result"])
        result = value.get("result")
        if isinstance(result, dict):
            image_url = asset_url(result.get("image_path"), generated_root, "generated")
            if image_url:
                result["image_url"] = image_url
            for version in result.get("versions") or []:
                if isinstance(version, dict):
                    url = asset_url(version.get("image_path"), generated_root, "generated")
                    if url:
                        version["image_url"] = url
        return value

    def public_record(record):
        value = deepcopy(record)
        if value.get("search_result"):
            value["search_result"] = publicize_search_result(value["search_result"])
        result = value.get("generation_result")
        if isinstance(result, dict):
            image_url = asset_url(result.get("image_path"), generated_root, "generated")
            if image_url:
                result["image_url"] = image_url
            for version in result.get("versions") or []:
                if isinstance(version, dict):
                    url = asset_url(version.get("image_path"), generated_root, "generated")
                    if url:
                        version["image_url"] = url
        return value

    def task_payload(record, *, job=None):
        value = {"task_id": record["id"], "type": record["type"], "status": record["status"],
                 "created_at": record["created_at"], "updated_at": record["updated_at"],
                 "poll_url": f"{prefix}/tasks/{record['id']}", "task": public_record(record)}
        if job is not None:
            value["generation_job_id"] = job.get("id")
            value["generation_job"] = public_job(job)
        return value

    def focus_from_result(result):
        for candidate in (result or {}).get("candidates", []):
            if candidate.get("role_id"):
                return {"id": candidate["role_id"], "name": candidate.get("role", "")}
        return None

    def run_retrieval(record_id, prompt, mode, image_bytes=None):
        labels = ["定位目标角色与剧目", "检查目标角色是否有直接扮相", "沿共享实体查找同类型角色",
                  "检索服装与头饰妆容证据", "融合排序并校验约束", "按用途编排参考包"]

        def progress(stage, note):
            steps = [{"label": label, "state": "done" if index < stage else "running" if index == stage else "pending",
                      "note": note if index == stage else ""} for index, label in enumerate(labels)]
            history.update(record_id, {"workflow": {"summary": "检索完成" if stage == 6 else "正在执行", "steps": steps}},
                           expected_status="running")

        try:
            if image_bytes is not None:
                result = flow._engine(flow_options()).rank_image(image_bytes, prompt, mode)
            else:
                result = flow.execute(prompt, mode, progress=progress)["search_result"]
            history.update(record_id, {"status": "completed", "search_result": result,
                                       "focus_entity": focus_from_result(result),
                                       "workflow": {"summary": "检索完成", "steps": [
                                           {"label": label, "state": "done", "note": ""} for label in labels]}},
                           expected_status="running")
        except VisualUnavailable as error:
            history.update(record_id, {"status": "failed", "error": {"code": error.code, "message": str(error)},
                                       "workflow": {"summary": "任务失败", "steps": []}}, expected_status="running")
        except Exception as error:
            history.update(record_id, {"status": "failed", "error": {"code": "retrieval_failed", "message": str(error)},
                                       "workflow": {"summary": "任务失败", "steps": []}}, expected_status="running")
        finally:
            with retrieval_lock:
                active_retrievals.discard(record_id)

    def sync_generation(record):
        job_id = record.get("generation_job_id")
        if not job_id:
            return record, None
        try:
            job = jobs.get(job_id)
        except KeyError:
            return record, None
        updates = {"status": job.get("status", record.get("status")),
                   "generation_result": job.get("result"), "error": job.get("error")}
        if job.get("search_result") and not record.get("search_result"):
            updates["search_result"] = job["search_result"]
        if any(record.get(key) != value for key, value in updates.items()):
            record = history.update(record["id"], updates)
        return record, job

    @route("/health", methods=["GET"])
    def public_health():
        status = visual.status()
        return jsonify({"api_version": "v1", "service": "opera-kg2", "status": "ok",
                        "ready": bool(status.get("ready")), "graph": graph.status(),
                        "vision": status})

    @route("/graph", methods=["GET"])
    def public_graph():
        try:
            limit = max(1, min(int(request.args.get("limit", 1200)), 5000))
            min_confidence = max(0.0, min(float(request.args.get("min_confidence", 0)), 1.0))
        except ValueError:
            return fail("invalid_request", "limit必须是整数，min_confidence必须是数字")
        include_observed = str(request.args.get("include_observed", "true")).lower() not in {"0", "false", "no"}
        data = graph_payload(graph.overview(limit), types=graph_types(request.args.get("types") or request.args.get("type")),
                             min_confidence=min_confidence, include_observed=include_observed)
        data["scope"] = "图谱总览"
        return jsonify({"api_version": "v1", **data})

    @route("/graph/ontology", methods=["GET"])
    def public_graph_ontology():
        return jsonify({"api_version": "v1", **graph.ontology(),
                        "display": {"node_labels": node_labels, "edge_labels": edge_labels, "node_colors": node_colors}})

    @route("/graph/focus", methods=["POST"])
    @route("/graph/query", methods=["POST"])
    def public_graph_focus():
        body = request.get_json(silent=True) or {}
        try:
            depth = max(0, min(int(body.get("depth", 1)), 3))
            limit = max(1, min(int(body.get("limit", 180)), 1000))
            min_confidence = max(0.0, min(float(body.get("min_confidence", 0)), 1.0))
        except (TypeError, ValueError):
            return fail("invalid_request", "depth和limit必须是整数，min_confidence必须是数字")
        include_observed = body.get("include_observed", True) is not False
        types = graph_types(body.get("types") or body.get("type"))
        if body.get("node_id"):
            result = graph.entity(body["node_id"], depth, limit)
            if not result:
                return fail("entity_not_found", "实体不存在", 404)
            data = graph_payload(result, types=types, min_confidence=min_confidence, include_observed=include_observed)
            data["scope"] = "关联范围"
            data["focus_entity"] = result.get("entity")
            return jsonify({"api_version": "v1", **data})
        query = str(body.get("query", "")).strip()
        if query:
            return jsonify({"api_version": "v1", "entities": graph.resolve(query, sorted(types) if types else None, limit),
                            "display": {"node_labels": node_labels, "edge_labels": edge_labels, "node_colors": node_colors}})
        data = graph_payload(graph.overview(limit), types=types, min_confidence=min_confidence, include_observed=include_observed)
        data["scope"] = "图谱总览"
        return jsonify({"api_version": "v1", **data})

    @route("/graph/entities", methods=["GET"])
    def public_graph_entities():
        query = str(request.args.get("query", "")).strip()
        if not query:
            return fail("invalid_request", "query不能为空")
        try:
            limit = max(1, min(int(request.args.get("limit", 30)), 100))
        except ValueError:
            return fail("invalid_request", "limit必须是整数")
        types = graph_types(request.args.get("types") or request.args.get("type"))
        return jsonify({"api_version": "v1", "entities": graph.resolve(query, sorted(types) if types else None, limit),
                        "display": {"node_labels": node_labels, "edge_labels": edge_labels, "node_colors": node_colors}})

    @route("/graph/entities/<path:node_id>", methods=["GET"])
    def public_graph_entity(node_id):
        try:
            depth = max(0, min(int(request.args.get("depth", 1)), 3))
            limit = max(1, min(int(request.args.get("limit", 180)), 1000))
        except ValueError:
            return fail("invalid_request", "depth和limit必须是整数")
        result = graph.entity(node_id, depth, limit)
        if not result:
            return fail("entity_not_found", "实体不存在", 404)
        data = graph_payload(result, include_observed=str(request.args.get("include_observed", "true")).lower() not in {"0", "false", "no"})
        data["scope"] = "关联范围"
        data["focus_entity"] = result.get("entity")
        return jsonify({"api_version": "v1", **data})

    @route("/tasks", methods=["GET"])
    def public_tasks():
        try:
            page = history.list_page(limit=int(request.args.get("limit", 50)), offset=int(request.args.get("offset", 0)),
                                     task_type=request.args.get("type", ""), status=request.args.get("status", ""),
                                     query=request.args.get("query", ""), source="external")
            records = []
            for summary in page["records"]:
                if summary.get("type") == "generate" and summary.get("generation_job_id"):
                    record, _ = sync_generation(history.get(summary["id"]))
                    summary = history._summary(record)
                records.append(summary)
            page["records"] = records
            return jsonify({"api_version": "v1", **page})
        except ValueError as error:
            return fail("invalid_request", error)

    @route("/tasks/<record_id>", methods=["GET"])
    def public_task(record_id):
        try:
            record = external_record(record_id)
            record, job = sync_generation(record)
            return jsonify({"api_version": "v1", **task_payload(record, job=job)})
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)

    @route("/tasks/<record_id>/restore", methods=["POST"])
    def public_task_restore(record_id):
        try:
            record = external_record(record_id)
            record, job = sync_generation(record)
            return jsonify({"api_version": "v1", "restored": True, **task_payload(record, job=job),
                            "focus_entity": record.get("focus_entity") or focus_from_result(record.get("search_result"))})
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)

    @route("/retrieve", methods=["POST"])
    def public_retrieve():
        body = request.get_json(silent=True) or {}
        prompt = str(body.get("prompt", "")).strip()
        mode = str(body.get("mode", RETRIEVAL.get("default_mode", "grounded")))
        if not prompt:
            return fail("invalid_request", "prompt不能为空")
        if mode not in {"strict", "grounded", "creative"}:
            return fail("invalid_request", "mode必须是strict、grounded或creative")
        record = history.create({"source": "external", "type": "retrieve", "status": "running",
                                 "prompt": prompt, "mode": mode,
                                 "workflow": {"summary": "等待执行", "steps": []}})
        with retrieval_lock:
            if active_retrievals:
                history.update(record["id"], {"status": "failed", "error": {"code": "retrieval_busy", "message": "已有检索任务正在执行"}})
                return fail("retrieval_busy", "已有检索任务正在执行，请稍后重试", 429)
            active_retrievals.add(record["id"])
        Thread(target=run_retrieval, args=(record["id"], prompt, mode), daemon=True,
               name="kg2-public-retrieval").start()
        return jsonify(task_payload(record)), 202

    @route("/retrieve/image", methods=["POST"])
    def public_retrieve_image():
        upload = request.files.get("image")
        prompt = str(request.form.get("prompt", "")).strip()
        mode = str(request.form.get("mode", RETRIEVAL.get("default_mode", "grounded")))
        if not upload:
            return fail("invalid_request", "必须上传image")
        if mode not in {"strict", "grounded", "creative"}:
            return fail("invalid_request", "mode必须是strict、grounded或creative")
        record = history.create({"source": "external", "type": "retrieve", "status": "running",
                                 "prompt": prompt or "图片检索", "mode": mode,
                                 "workflow": {"summary": "等待执行", "steps": []}})
        with retrieval_lock:
            if active_retrievals:
                history.update(record["id"], {"status": "failed", "error": {"code": "retrieval_busy", "message": "已有检索任务正在执行"}})
                return fail("retrieval_busy", "已有检索任务正在执行，请稍后重试", 429)
            active_retrievals.add(record["id"])
        Thread(target=run_retrieval, args=(record["id"], record["prompt"], mode, upload.read()), daemon=True,
               name="kg2-public-image-retrieval").start()
        return jsonify(task_payload(record)), 202

    @route("/generation", methods=["POST"])
    def public_generation():
        body = request.get_json(silent=True) or {}
        prompt = str(body.get("prompt", "")).strip()
        mode = str(body.get("mode", RETRIEVAL.get("default_mode", "grounded")))
        source_result = body.get("search_result")
        source_task_id = body.get("retrieval_task_id") or body.get("task_id")
        if source_task_id:
            try:
                source = external_record(source_task_id)
            except KeyError:
                return fail("task_not_found", "检索任务不存在", 404)
            if source.get("type") != "retrieve" or source.get("status") != "completed" or not source.get("search_result"):
                return fail("invalid_request", "检索任务尚未完成")
            prompt = prompt or source["prompt"]
            mode = mode or source["mode"]
            source_result = source["search_result"]
        if not prompt:
            return fail("invalid_request", "prompt不能为空")
        if mode not in {"strict", "grounded", "creative", "legacy"}:
            return fail("invalid_request", "mode无效")
        try:
            job = jobs.create(prompt, mode, source_result)
            record = history.create({"source": "external", "type": "generate", "status": job["status"],
                                     "prompt": prompt, "mode": mode, "search_result": source_result,
                                     "generation_job_id": job["id"],
                                     "workflow": {"summary": "已提交生图任务", "steps": []}})
            return jsonify(task_payload(record, job=job)), 202
        except ValueError as error:
            return fail("invalid_request", error)

    @route("/generation/<record_id>", methods=["GET"])
    def public_generation_get(record_id):
        try:
            record = external_record(record_id)
            if record.get("type") != "generate":
                return fail("invalid_request", "任务不是生图任务")
            record, job = sync_generation(record)
            return jsonify({"api_version": "v1", **task_payload(record, job=job)})
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)

    @route("/generation/<record_id>/review", methods=["POST"])
    def public_generation_review(record_id):
        try:
            record = external_record(record_id)
            if record.get("type") != "generate" or not record.get("generation_job_id"):
                return fail("invalid_request", "任务不是可评价的生图任务")
            job = jobs.start_review(record["generation_job_id"])
            record, _ = sync_generation(record)
            return jsonify({"api_version": "v1", **task_payload(record, job=job)}), 202
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)
        except ValueError as error:
            return fail("invalid_request", error)

    @route("/generation/<record_id>/decision", methods=["POST"])
    def public_generation_decision(record_id):
        body = request.get_json(silent=True) or {}
        if body.get("decision") != "keep":
            return fail("invalid_request", "decision只能是keep；再次生图请调用regenerate")
        try:
            record = external_record(record_id)
            record, job = sync_generation(record)
            if not job or job.get("status") != "completed" or not (job.get("result") or {}).get("image_path"):
                return fail("invalid_request", "请等待生成与评价完成")
            job.setdefault("result", {})["review_decision"] = {"decision": "keep", "at": datetime.now().astimezone().isoformat()}
            jobs._write(job)
            record, job = sync_generation(record)
            return jsonify({"api_version": "v1", **task_payload(record, job=job)})
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)

    @route("/generation/<record_id>/regenerate", methods=["POST"])
    def public_generation_regenerate(record_id):
        body = request.get_json(silent=True) or {}
        if body.get("confirmed") is not True:
            return fail("confirmation_required", "请先查看评价问题并确认再次生图")
        try:
            record = external_record(record_id)
            record, parent = sync_generation(record)
            if not parent:
                return fail("invalid_request", "生图任务不存在")
            issue_ids = body.get("issue_ids")
            revision_checks(parent.get("result") or {}, issue_ids)
            request_id = body.get("request_id") or f"external-{uuid4().hex}"
            revision = jobs.create_revision(parent["id"], issue_ids, request_id)
            repeated = next(
                (item for item in history.list_page(limit=200, source="external")["records"]
                 if item.get("generation_job_id") == revision["id"]),
                None,
            )
            if repeated:
                return jsonify({"api_version": "v1", **task_payload(history.get(repeated["id"]), job=revision),
                                "parent_task_id": record["id"]}), 202
            new_record = history.create({"source": "external", "type": "generate", "status": revision["status"],
                                         "prompt": record["prompt"], "mode": record["mode"],
                                         "search_result": parent.get("search_result") or record.get("search_result"),
                                         "generation_job_id": revision["id"],
                                         "workflow": {"summary": "已确认再次生图", "steps": []}})
            return jsonify({"api_version": "v1", **task_payload(new_record, job=revision),
                            "parent_task_id": record["id"]}), 202
        except KeyError:
            return fail("task_not_found", "外部任务不存在", 404)
        except ValueError as error:
            return fail("invalid_request", error)
