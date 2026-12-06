from __future__ import annotations

import json
from threading import RLock

from embedding_client import EmbeddingClient
from settings import EMBEDDING, MILVUS


class VectorIndexError(RuntimeError):
    pass


class MultimodalVectorIndex:
    def __init__(self, milvus: dict | None = None, embedding: dict | None = None):
        self.milvus = dict(milvus or MILVUS)
        self.embedding = dict(embedding or EMBEDDING)
        self.collection = self.milvus["collection"]
        self.dimension = int(self.embedding["dimension"])
        self.client = None
        self.embedder = EmbeddingClient(self.embedding)
        self.lock = RLock()
        self._text_vector_cache: dict[str, list[float]] = {}

    def connect(self):
        if self.client is not None:
            return self.client
        try:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=self.milvus["uri"], timeout=self.milvus.get("timeout", 60))
            if not client.has_collection(self.collection):
                raise VectorIndexError(f"Milvus 集合不存在：{self.collection}")
            description = client.describe_collection(self.collection)
            fields = {field["name"]: field for field in description.get("fields", [])}
            required = {
                "id",
                "image_id",
                "kind",
                "image_path",
                "json_path",
                "role",
                "opera",
                "role_id",
                "appearance_id",
                "signature",
                "model",
                "version",
                "vector",
            }
            dimension = int((fields.get("vector", {}).get("params") or {}).get("dim", 0))
            if not required.issubset(fields) or dimension != self.dimension:
                raise VectorIndexError("Milvus 集合结构与 kg2 配置不一致")
            client.load_collection(self.collection)
            self.client = client
            return client
        except VectorIndexError:
            raise
        except Exception as error:
            raise VectorIndexError(f"Milvus 读取失败: {error}") from error

    @staticmethod
    def _safe_filter(filters: dict | None) -> str:
        filters = filters or {}
        allowed = {"kind", "role", "opera", "role_id", "appearance_id", "image_id"}
        clauses = []
        for key, value in filters.items():
            if key not in allowed or value in (None, "", []):
                continue
            values = value if isinstance(value, list) else [value]
            escaped = [str(item).replace("\\", "\\\\").replace('"', '\\"') for item in values]
            clauses.append(
                f'{key} in [{", ".join(json.dumps(item, ensure_ascii=False) for item in escaped)}]'
            )
        return " and ".join(clauses)

    def search_vector(self, vector: list[float], filters: dict | None = None, limit: int = 30) -> list[dict]:
        if len(vector) != self.dimension:
            raise ValueError("查询向量维度不正确")
        output_fields = [
            "image_id",
            "kind",
            "image_path",
            "json_path",
            "role",
            "opera",
            "role_id",
            "appearance_id",
            "signature",
            "model",
            "version",
        ]
        results = self.connect().search(
            collection_name=self.collection,
            data=[vector],
            anns_field="vector",
            filter=self._safe_filter(filters),
            limit=max(1, min(limit, 100)),
            output_fields=output_fields,
            search_params={"metric_type": self.milvus["metric_type"], "params": self.milvus["search_params"]},
            consistency_level="Strong",
            timeout=self.milvus.get("timeout", 60),
        )
        hits = []
        for hit in results[0] if results else []:
            raw = hit.to_dict() if hasattr(hit, "to_dict") else dict(hit)
            entity = raw.get("entity") or {}
            hits.append(
                {
                    **dict(entity),
                    "vector_id": str(raw.get("id", "")),
                    "vector_score": float(raw.get("distance", raw.get("score", 0.0))),
                }
            )
        return hits

    def warm_text_cache(self, texts: list[str]) -> int:
        unique = list(dict.fromkeys(str(text).strip() for text in texts if str(text).strip()))
        with self.lock:
            missing = [text for text in unique if text not in self._text_vector_cache]
        batch_size = max(1, min(int(self.embedding.get("batch_size", 128)), 128))
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            vectors = self.embedder.embed_text(batch)
            with self.lock:
                self._text_vector_cache.update(zip(batch, vectors))
                while len(self._text_vector_cache) > 256:
                    self._text_vector_cache.pop(next(iter(self._text_vector_cache)))
        return len(missing)

    def embed_text_cached(self, text: str) -> list[float]:
        value = str(text).strip()
        with self.lock:
            vector = self._text_vector_cache.get(value)
        if vector is None:
            self.warm_text_cache([value])
            with self.lock:
                vector = self._text_vector_cache[value]
        return vector
