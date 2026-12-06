PATHS = {}
MODELS = {"timeout": 660, "image_timeout": 1800, "image_width": 1536, "image_height": 864}
VISION = {"provider": "local", "online_limit": 8}
RETRIEVAL = {
    "precision_enabled": True,
    "vectors_enabled": True,
    "candidate_limit": 80,
    "result_limit": 12,
    "reference_limit": 4,
    "rrf_k": 60,
    "mmr_lambda": 0.72,
}
MILVUS = {
    "uri": "http://127.0.0.1:19531",
    "collection": "opera_kg2_multimodal_v1",
    "metric_type": "COSINE",
    "search_params": {"ef": 128},
    "timeout": 60,
}
EMBEDDING = {
    "url": "http://127.0.0.1:30111/embedding",
    "model": "qwen3-vl-embedding-2b-finetuned",
    "dimension": 2048,
    "timeout": 600,
    "batch_size": 128,
}


def configure(args):
    graph = args.graph_db.resolve()
    if not graph.is_file():
        raise ValueError(f"图谱数据库不存在：{graph}")
    PATHS["graph_db"] = graph
    if args.dataset is not None:
        dataset = args.dataset.resolve()
        if not dataset.is_dir():
            raise ValueError(f"图片资料目录不存在：{dataset}")
        PATHS["dataset_root"] = dataset
    if args.output is not None:
        output = args.output.resolve()
        PATHS.update(output=output, references=output / "references")
    RETRIEVAL.update(precision_enabled=not args.metadata_only, vectors_enabled=not args.no_vectors)
    MODELS.update(chat_url=args.chat_url, name=args.chat_model, image_url=args.image_url)
    MILVUS.update(uri=args.milvus_url, collection=args.collection)
    EMBEDDING.update(url=args.embedding_url, model=args.embedding_model)


def reference_file(value):
    dataset = PATHS["dataset_root"]
    path = (dataset / value).resolve()
    permitted = (dataset, PATHS["references"])
    if not any(path.is_relative_to(root) for root in permitted) or not path.is_file():
        raise ValueError(f"参考图片不存在或超出输入与工作目录：{value}")
    return path
