from __future__ import annotations

import importlib.util
import os
import copy
from threading import RLock
from pathlib import Path
from types import ModuleType


BASE_DIR = Path(__file__).resolve().parents[1]


def _load_config() -> ModuleType:
    target = Path(os.getenv("OPERA_KG2_CONFIG", BASE_DIR / "config" / "config.py"))
    if not target.exists():
        target = BASE_DIR / "config" / "config.example.py"
    spec = importlib.util.spec_from_file_location("opera_kg2_runtime_config", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载配置文件: {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNTIME = _load_config()
PATHS = dict(RUNTIME.PATHS)
APP = dict(RUNTIME.APP)
EMBEDDING = dict(RUNTIME.EMBEDDING)
MILVUS = dict(RUNTIME.MILVUS)
BAILIAN = dict(RUNTIME.BAILIAN)
RETRIEVAL = dict(RUNTIME.RETRIEVAL)
RETRIEVAL.setdefault("vectors_enabled", True)
GENERATION = dict(RUNTIME.GENERATION)
CROP_MODEL = dict(RUNTIME.CROP_MODEL)
VISION = dict(getattr(RUNTIME, "VISION", {"enabled": False}))

MODELS = {
    "analysis_provider": "bailian",
    "image_analysis_provider": "bailian",
    "description_provider": "bailian",
    "image_provider": "bailian",
    "local_chat_url": "http://172.18.20.44:30066/qwen-vl/v1/chat/completions",
    "local_chat_url_secondary": "http://172.18.20.44:30066/qwen-vl-boguwenjin/v1/chat/completions",
    "local_model": "Qwen3.8-27B-FP8",
    "local_timeout": 660,
    "local_image_url": "http://172.18.20.44:30066/qwen-image",
    "local_image_url_secondary": "http://172.18.20.44:30066/qwen-image-boguwenjin",
    "local_image_model": "Qwen-Image-2.1",
    "local_width": 1536,
    "local_height": 864,
    "local_steps": 30,
    "local_guidance": 4.0,
    "local_image_timeout": 1800,
}
MODELS.update(getattr(RUNTIME, "MODELS", {}))
FLOW_LOCK = RLock()

from prefs import GROUPS, load_overrides

BASE_SETTINGS = {name: dict(globals()[name]) for name in GROUPS}
for _name, _values in load_overrides(BASE_DIR, BASE_SETTINGS).items():
    globals()[_name] = _values


def flow_options():
    with FLOW_LOCK:
        return {"vectors_enabled": RETRIEVAL["vectors_enabled"],
                "retrieval": copy.deepcopy(RETRIEVAL)}


def require_api_key() -> str:
    key = str(BAILIAN.get("api_key", "")).strip()
    if not key:
        raise RuntimeError("config.py 中尚未配置百炼 api_key")
    return key


def legacy_config() -> dict:
    return {
        "paths": {
            "dataset_root": str(PATHS["dataset_root"]),
            "generated_dir": str(PATHS["generated_dir"]),
        },
        "frontend": {"host": APP["host"], "port": APP["port"]},
        "generation_api": {"host": APP["host"], "port": APP["port"]},
        "crop_model": CROP_MODEL,
        "image_embedding": {
            "enabled": False,
            "model_name": EMBEDDING["model"],
            "service_url": EMBEDDING["url"],
            "dimension": EMBEDDING["dimension"],
            "request_batch_size": EMBEDDING["batch_size"],
            "request_timeout": EMBEDDING["timeout"],
            "similarity_threshold": 0.995,
            "milvus": {
                "uri": MILVUS["uri"],
                "collection_name": MILVUS["collection"],
                "metric_type": MILVUS["metric_type"],
                "index_type": MILVUS["index_type"],
                "index_params": MILVUS["index_params"],
                "search_params": MILVUS["search_params"],
                "timeout": MILVUS["timeout"],
            },
        },
        "bailian": {
            "api_key": BAILIAN.get("api_key", ""),
            "analysis": {
                "url": BAILIAN["chat_url"],
                "model": BAILIAN["analysis_model"],
                "timeout": BAILIAN["analysis_timeout"],
            },
            "image_analysis": {
                "provider": MODELS["image_analysis_provider"],
                "url": MODELS["local_chat_url"] if MODELS["image_analysis_provider"] == "local" else BAILIAN["chat_url"],
                "model": MODELS["local_model"] if MODELS["image_analysis_provider"] == "local" else BAILIAN["image_analysis_model"],
                "timeout": MODELS["local_timeout"] if MODELS["image_analysis_provider"] == "local" else BAILIAN["image_analysis_timeout"],
                "max_image_side": 1280,
                "jpeg_quality": 85,
                "retries": 2,
                "complete_incomplete_json": True,
            },
            "image": {
                "url": BAILIAN["image_url"],
                "model": BAILIAN["image_model"],
                "size": BAILIAN["image_size"],
                "timeout": BAILIAN["image_timeout"],
                "reference_count": GENERATION["reference_limit"],
            },
        },
        "search": {
            "top_k": RETRIEVAL["result_limit"],
            "exact": {
                "reference_top": 1,
                "reference_types": ["main_image", "head_image", "clothing_image"],
            },
            "fuzzy": {
                "independent_parts": True,
                "head_top": 1,
                "clothing_top": 1,
                "reference_top": 1,
                "reference_types": ["head_image", "clothing_image"],
            },
            "image_search_top_k": 10,
        },
    }


CONFIG = legacy_config()
