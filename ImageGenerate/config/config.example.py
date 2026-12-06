E_DIR = Path(__file__).resolve().parents[1]

PATHS = {
    "dataset_root": BASE_DIR / "data" / "dataset",
    "generated_dir": BASE_DIR / "data" / "generated",
    "graph_json": BASE_DIR / "data" / "knowledge_graph.json",
    "graph_db": BASE_DIR / "data" / "knowledge_graph.db",
    "migration_dir": BASE_DIR / "data" / "migration",
    "vector_state": BASE_DIR / "data" / "vector_index.jsonl",
    "generation_jobs": BASE_DIR / "data" / "generation_jobs",
}

APP = {
    "host": "127.0.0.1",
    "port": 8057,
    "base_path": "/kg2",
    "service_id": "opera-kg2",
    "instance_id": "opera-kg2-main",
    "public_url": "http://172.18.20.44:30066/kg2/",
}

EMBEDDING = {
    "url": "http://127.0.0.1:30111/embedding",
    "public_url": "http://172.18.20.44:30066/embedding",
    "model": "qwen3-vl-embedding-2b-finetuned",
    "dimension": 2048,
    "normalize": True,
    "batch_size": 128,
    "timeout": 600,
    "vector_version": "kg2-v1",
}

MILVUS = {
    "uri": "http://127.0.0.1:19531",
    "grpc_port": 19531,
    "http_port": 9092,
    "etcd_client_port": 2381,
    "etcd_peer_port": 2382,
    "collection": "opera_kg2_multimodal_v1",
    "collection_prefix": "opera_kg2_",
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "index_params": {"M": 32, "efConstruction": 200},
    "search_params": {"ef": 128},
    "timeout": 60,
}

BAILIAN = {
    "api_key": "",
    "chat_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "chat_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "analysis_model": "qwen3.8-flash",
    "analysis_timeout": 90,
    "image_analysis_model": "qwen3.8-flash",
    "image_analysis_timeout": 90,
    "description_model": "qwen3.8-flash",
    "description_timeout": 120,
    "image_url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    "image_model": "wan2.7-image",
    "image_size": "2048*1152",
    "image_timeout": 600,
}

RETRIEVAL = {
    "vectors_enabled": True,
    "precision_enabled": False,
    "default_mode": "grounded",
    "candidate_limit": 20,
    "result_limit": 12,
    "reference_limit": 4,
    "rrf_k": 3,
    "mmr_lambda": 0.72,
    "weights": {
        "identity": 1.0,
        "appearance": 0.95,
        "structure": 0.72,
        "detail": 0.82,
        "fts": 0.55,
        "graph": 0.65,
        "quality": 0.25,
    },
    "minimum_scores": {"vector": 0.25, "final": 0.18},
}

GENERATION = {
    "workers": 1,
    "reference_limit": 4,
    "retain_days": 30,
}

VISION = {
    "enabled": False,
    "provider": "bailian",
    "thinking": False,
    "url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "model": "qwen3.8-flash",
    "revision": "dashscope-qwen3.8-flash",
    "timeout": 120,
    "online_limit": 8,
    "cache_db": BASE_DIR / "data" / "visual_evidence.db",
}

CROP_MODEL = {
    "model_path": "models/yolov8n-pose.onnx",
    "providers": ["CPUExecutionProvider"],
    "input_size": 640,
    "person_confidence": 0.25,
    "keypoint_confidence": 0.3,
    "min_area_ratio": 0.02,
    "nms_iou": 0.45,
    "min_crop_size": 50,
    "head_top_margin": 0.15,
    "head_side_margin": 0.25,
    "head_bottom_margin": 0.06,
    "clothing_side_margin": 0.12,
    "clothing_top_margin": 0.08,
    "clothing_bottom_margin": 0.08,
    "final_padding_ratio": 0.05,
}

MODELS = {
    "analysis_provider": "bailian",
    "image_analysis_provider": "bailian",
    "description_provider": "bailian",
    "image_provider": "bailian",
    "local_chat_url": "http://172.18.20.44:30066/qwen-vl/v1/chat/completions",
    "local_model": "Qwen3.8-27B-FP8",
    "local_timeout": 300,
    "local_image_url": "http://172.18.20.44:30066/qwen-image",
    "local_image_model": "Qwen-Image-2.1",
    "local_width": 1536,
    "local_height": 864,
    "local_steps": 30,
    "local_guidance": 4.0,
    "local_image_timeout": 1800,
}
