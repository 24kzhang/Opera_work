from __future__ import annotations

import json
from pathlib import Path

from flask import jsonify, render_template, request, send_file

from ablation import EXPERIMENTS, MODES, get_service
from model_runtime import ModelRuntime, OperationInProgress, RuntimeConfigurationError, read_config, validate_target
from settings import APP


def register_ablation(app, base=None):
    prefix = (base or APP["base_path"]).rstrip("/")
    service = get_service()
    model_runtime = ModelRuntime()

    def route(rule, **options):
        return app.route(prefix + rule, **options)

    def failure(error, status=400, code="invalid_request"):
        return jsonify({"error": {"code": code, "message": str(error)}}), status

    def ensure_current_model():
        expected = request.headers.get("X-Ablation-Model")
        if expected and expected != service._active_model():
            raise ValueError("当前生图模型已切换，请刷新后再操作")

    @route("/ablation", methods=["GET"])
    def ablation_page():
        return render_template("ablation.html", base_path=prefix,
                               experiments=[{"mode": mode, **EXPERIMENTS[mode]} for mode in MODES])

    @route("/api/ablation/reference/<name>", methods=["GET"])
    def ablation_reference(name):
        import re
        if not re.fullmatch(r"[0-9a-f]{64}\.png", name):
            return failure("参考图不存在", 404)
        path = next((directory / name for directory in
                     (service.retrieval_store.assets, service.runtime / "references")
                     if (directory / name).is_file()), None)
        if path is None:
            return failure("参考图不存在", 404)
        return send_file(path, max_age=0)

    @route("/api/ablation/evaluation/<batch>/image/<mode>/<image>", methods=["GET"])
    def ablation_archived_image(batch, mode, image):
        try:
            if Path(image).name != image:
                raise ValueError("图片编号无效")
            folder = service.batches.target_folder(batch).resolve()
            if not folder.is_dir():
                raise ValueError("实验目录不存在")
            path = (service.batches.folder({"directory": batch}, mode) / image).resolve()
            if (not path.is_relative_to(folder) or not path.is_file()
                    or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp")):
                raise ValueError("实验图片不存在")
            return send_file(path, max_age=0)
        except (ValueError, OSError) as error:
            return jsonify({"error": str(error)}), 400

    @route("/api/ablation/state", methods=["GET"])
    def ablation_state():
        return jsonify(service.snapshot())

    @route("/api/ablation/model-runtime", methods=["GET"])
    def ablation_model_runtime():
        try:
            response = jsonify(model_runtime.snapshot())
        except RuntimeConfigurationError as error:
            return failure(error, 503, "model_runtime_unavailable")
        response.headers["Cache-Control"] = "no-store"
        return response

    @route("/api/ablation/model-runtime/<action>", methods=["POST"])
    def ablation_model_runtime_control(action):
        if action not in {"start", "stop"}:
            return failure("不支持的模型操作", 404, "not_found")
        try:
            config = read_config(model_runtime.directory)
        except RuntimeConfigurationError as error:
            return failure(error, 503, "model_runtime_unavailable")
        if (request.headers.get("Origin") not in config["origins"]
                or request.headers.get("Sec-Fetch-Site") not in {None, "same-origin"}
                or not request.is_json):
            return failure("请在消融实验页面提交模型启停请求", 403, "invalid_origin")
        try:
            target = validate_target(config, request.get_json(silent=True))
        except ValueError as error:
            return failure(error)
        try:
            if action == "stop":
                with service.lock:
                    if service._busy():
                        return failure("仍有检索或实验任务运行，请等待结束后关闭模型", 409, "ablation_busy")
                    operation = model_runtime.submit(action, target)
            else:
                operation = model_runtime.submit(action, target)
        except OperationInProgress as error:
            return failure(error, 409, "model_runtime_busy")
        except ValueError as error:
            return failure(error, 409, "ablation_busy")
        if operation["state"] == "error":
            return failure(operation["error"], 500, "model_runtime_failed")
        return jsonify({"operation": operation}), 202

    @route("/api/ablation/dataset", methods=["POST"])
    def ablation_dataset():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(service.load_dataset(body.get("source") or None, bool(body.get("force"))))
        except json.JSONDecodeError as error:
            return failure(f"提示词文件不是合法 JSON：{error}")
        except (ValueError, OSError) as error:
            return failure(error)
        except Exception as error:
            return failure(error, 500, "dataset_failed")

    @route("/api/ablation/retrieval/<action>", methods=["POST"])
    def ablation_retrieval(action):
        handlers = {"start": service.start_retrieval, "pause": service.pause_retrieval,
                    "restart": service.restart_retrieval}
        handler = handlers.get(action)
        if handler is None:
            return failure("不支持的检索操作", 404, "not_found")
        try:
            return jsonify(handler())
        except ValueError as error:
            return failure(error)
        except Exception as error:
            return failure(error, 500, "retrieval_control_failed")

    @route("/api/ablation/active-model", methods=["POST"])
    def ablation_active_model():
        body = request.get_json(silent=True) or {}
        try:
            if not isinstance(body, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return jsonify(service.select_model(body.get("model")))
        except (ValueError, OSError) as error:
            return failure(error)

    @route("/api/ablation/experiment/<mode>/<action>", methods=["POST"])
    def ablation_experiment(mode, action):
        handlers = {"start": service.start_experiment, "pause": service.pause_experiment,
                    "restart": service.restart_experiment, "retry": service.retry_failed}
        handler = handlers.get(action)
        if handler is None:
            return failure("不支持的实验操作", 404, "not_found")
        try:
            with service.lock:
                ensure_current_model()
                return jsonify(handler(mode))
        except KeyError:
            return failure(f"未知实验：{mode}", 404, "not_found")
        except ValueError as error:
            return failure(error)
        except Exception as error:
            return failure(error, 500, "experiment_control_failed")

    @route("/api/ablation/experiment/<mode>/review_rounds", methods=["POST"])
    def ablation_review_rounds(mode):
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(service.set_review_rounds(mode, body.get("rounds", 1)))
        except (KeyError, TypeError, ValueError) as error:
            return failure(error)

    @route("/api/ablation/experiment/E6/review_prompt", methods=["POST"])
    def ablation_e6_review_prompt():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "prompt" not in body:
            return failure("缺少评价提示词")
        try:
            return jsonify(service.set_e6_review_prompt(body["prompt"]))
        except ValueError as error:
            return failure(error)
        except OSError:
            return failure("评价提示词保存失败", 500, "review_prompt_save_failed")

    @route("/api/ablation/experiment/<mode>/settings", methods=["POST"])
    def ablation_settings(mode):
        body = request.get_json(silent=True) or {}
        kwargs = {}
        if "fields" in body:
            kwargs["fields"] = body.get("fields")
        if "reference_limit" in body:
            kwargs["reference_limit"] = body.get("reference_limit")
        if "image_channels" in body:
            kwargs["image_channels"] = body.get("image_channels")
        if "image_model" in body:
            kwargs["image_model"] = body["image_model"]
        try:
            with service.lock:
                ensure_current_model()
                return jsonify(service.set_settings(mode, **kwargs))
        except KeyError:
            return failure(f"未知实验：{mode}", 404, "not_found")
        except (TypeError, ValueError) as error:
            return failure(error)

    @route("/api/ablation/pause_all", methods=["POST"])
    def ablation_pause_all():
        return jsonify(service.pause_all())

    @route("/api/ablation/batch/new", methods=["POST"])
    def ablation_new_batch():
        try:
            return jsonify(service.new_batch())
        except ValueError as error:
            return failure(error)

    @route("/api/ablation/items", methods=["GET"])
    def ablation_items():
        mode = request.args.get("mode", "E1")
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = max(1, min(120, int(request.args.get("limit", 60))))
        except ValueError:
            return failure("分页参数无效")
        try:
            return jsonify(service.items_page(mode, offset, limit, request.args.get("status") or None,
                                              batch=request.args.get("batch")))
        except KeyError:
            return failure("未找到实验批次", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")

    @route("/api/ablation/item/<mode>/<item_id>", methods=["GET"])
    def ablation_item(mode, item_id):
        try:
            return jsonify(service.item_detail(mode, item_id, batch=request.args.get("batch")))
        except KeyError:
            return failure(f"未找到条目：{item_id}", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")

    @route("/api/ablation/item/<mode>/<item_id>/navigation", methods=["GET"])
    def ablation_item_navigation(mode, item_id):
        try:
            return jsonify(service.item_navigation(mode, item_id, batch=request.args.get("batch")))
        except KeyError:
            return failure(f"未找到条目：{item_id}", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")

    @route("/api/ablation/item/<mode>/<item_id>/versions/<int:version_index>", methods=["DELETE"])
    def ablation_delete_version(mode, item_id, version_index):
        try:
            with service.lock:
                ensure_current_model()
                result = service.delete_version(mode, item_id, version_index)
                return jsonify({**result, "detail": service.item_detail(mode, item_id)})
        except KeyError:
            return failure(f"未找到条目：{item_id}", 404, "not_found")
        except ValueError as error:
            return failure(error)
        except Exception as error:
            return failure(error, 500, "version_delete_failed")

    @route("/api/ablation/item/<mode>/<item_id>/manual-edit", methods=["POST"])
    def ablation_manual_edit(mode, item_id):
        try:
            raw_indices = request.form.get("reference_indices") or "[]"
            reference_indices = json.loads(raw_indices)
            if not isinstance(reference_indices, list):
                raise ValueError("快捷参考版本必须是数组")
            uploads = [file.read() for file in request.files.getlist("references") if file and file.filename]
            with service.lock:
                ensure_current_model()
                job = service.start_manual_edit(
                    mode, item_id, request.form.get("source_index"), request.form.get("prompt"),
                    reference_indices=reference_indices, uploads=uploads)
            return jsonify({"manual_edit": job}), 202
        except json.JSONDecodeError:
            return failure("快捷参考版本格式无效")
        except KeyError:
            return failure(f"未找到条目：{item_id}", 404, "not_found")
        except ValueError as error:
            return failure(error)
        except Exception as error:
            return failure(error, 500, "manual_edit_failed")


    @route("/ablation/compare", methods=["GET"])
    def ablation_comparison_page():
        return render_template("ablation_compare.html", base_path=prefix)

    @route("/api/ablation/comparison", methods=["GET"])
    def ablation_comparison_results():
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = max(1, min(30, int(request.args.get("limit", 12))))
        except ValueError:
            return failure("分页参数无效")
        try:
            return jsonify(service.comparison_results(offset, limit, batch=request.args.get("batch")))
        except (KeyError, ValueError):
            return failure("未找到所选批次的模型结果", 404, "not_found")


    @route("/ablation/retrieval", methods=["GET"])
    def ablation_retrieval_page():
        mode = request.args.get("mode", "E2")
        if mode not in MODES:
            mode = "E2"
        return render_template("retrieval.html", base_path=prefix, mode=mode,
                               experiments=[{"mode": key, **EXPERIMENTS[key]} for key in MODES])

    @route("/api/ablation/retrieval/overview", methods=["GET"])
    def ablation_retrieval_overview():
        mode = request.args.get("mode", "E2")
        try:
            return jsonify(service.retrieval_overview(mode))
        except KeyError:
            return failure(f"未知实验：{mode}", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")

    @route("/api/ablation/retrieval/results", methods=["GET"])
    def ablation_retrieval_results():
        mode = request.args.get("mode", "E2")
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = max(1, min(120, int(request.args.get("limit", 60))))
        except ValueError:
            return failure("分页参数无效")
        try:
            return jsonify(service.retrieval_results(
                mode, offset, limit, request.args.get("status") or None,
                request.args.get("q") or None, request.args.get("domain") or None))
        except KeyError:
            return failure(f"未知实验：{mode}", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")

    @route("/api/ablation/retrieval/detail/<mode>/<item_id>", methods=["GET"])
    def ablation_retrieval_detail(mode, item_id):
        try:
            return jsonify(service.retrieval_detail(mode, item_id))
        except KeyError:
            return failure(f"未找到条目：{item_id}", 404, "not_found")
        except ValueError as error:
            return failure(error, 404, "not_found")
