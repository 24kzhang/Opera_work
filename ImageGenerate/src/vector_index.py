from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any

from embedding_client import EmbeddingClient, EmbeddingError
from settings import EMBEDDING, MILVUS, PATHS


class VectorIndexError(RuntimeError):
    pass


def file_signature(path: Path) -> str:
    stat = path.stat()
    payload = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(payload.encode()).hexdigest()


def vector_id(image_id: str, kind: str) -> str:
    return hashlib.sha1(f"{image_id}|{kind}".encode()).hexdigest()


def record_text(record: dict) -> str:
    metadata = record["metadata"]
    values = [
        f"\u5267\u79cd：{metadata.get('genre', '')}",
        f"剧目：{record['opera']}", f"角色：{record['role']}",
        f"行当：{metadata.get('role_category', '')}/{metadata.get('role_subtype', '')}",
        f"人物类型：{'、'.join(metadata.get('character_type_normalized', []))}",
        f"服装：{metadata.get('costume_color_primary', '')}{metadata.get('costume_type', '')}，{metadata.get('costume_formality', '')}，{metadata.get('costume_pattern', '')}",
        f"头饰：{metadata.get('headdress_type', '')}，{metadata.get('headwear', '')}",
        f"妆容：{metadata.get('makeup_type', '')}，{metadata.get('face_pattern', '')}，{metadata.get('face_color', '')}",
        f"场景：{metadata.get('scene_type', '')}，{metadata.get('scene_mood', '')}，{metadata.get('scene_description', '')}",
        f"动作情绪：{metadata.get('action_type', '')}，{metadata.get('emotion', '')}",
        str(metadata.get("description", "")),
    ]
    return "；".join(value for value in values if value and not value.endswith("："))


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
            from pymilvus import DataType, MilvusClient
            client = MilvusClient(uri=self.milvus["uri"], timeout=self.milvus.get("timeout", 60))
            if not client.has_collection(self.collection):
                schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
                fields = (
                    ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
                    ("image_id", DataType.VARCHAR, {"max_length": 64}),
                    ("kind", DataType.VARCHAR, {"max_length": 24}),
                    ("image_path", DataType.VARCHAR, {"max_length": 2048}),
                    ("json_path", DataType.VARCHAR, {"max_length": 2048}),
                    ("role", DataType.VARCHAR, {"max_length": 256}),
                    ("opera", DataType.VARCHAR, {"max_length": 256}),
                    ("role_id", DataType.VARCHAR, {"max_length": 64}),
                    ("appearance_id", DataType.VARCHAR, {"max_length": 64}),
                    ("signature", DataType.VARCHAR, {"max_length": 128}),
                    ("model", DataType.VARCHAR, {"max_length": 128}),
                    ("version", DataType.VARCHAR, {"max_length": 64}),
                )
                for name, datatype, options in fields:
                    schema.add_field(field_name=name, datatype=datatype, **options)
                schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dimension)
                indexes = client.prepare_index_params()
                indexes.add_index(
                    field_name="vector", index_name="vector_hnsw",
                    index_type=self.milvus["index_type"], metric_type=self.milvus["metric_type"],
                    params=self.milvus["index_params"],
                )
                client.create_collection(
                    collection_name=self.collection, schema=schema, index_params=indexes,
                    consistency_level="Strong",
                )
            description = client.describe_collection(self.collection)
            fields = {field["name"]: field for field in description.get("fields", [])}
            required = {"id", "image_id", "kind", "image_path", "json_path", "role", "opera", "role_id", "appearance_id", "signature", "model", "version", "vector"}
            dimension = int((fields.get("vector", {}).get("params") or {}).get("dim", 0))
            if not required.issubset(fields) or dimension != self.dimension:
                raise VectorIndexError("Milvus 集合结构与 kg2 配置不一致")
            client.load_collection(self.collection)
            self.client = client
            return client
        except VectorIndexError:
            raise
        except Exception as error:
            raise VectorIndexError(f"Milvus 连接或建表失败: {error}") from error

    def count(self) -> int:
        result = self.connect().query(
            collection_name=self.collection, filter="", output_fields=["count(*)"],
            consistency_level="Strong",
        )
        return int((result[0] if result else {}).get("count(*)", 0))

    def existing(self) -> dict[str, dict]:
        client = self.connect()
        iterator = client.query_iterator(
            collection_name=self.collection, batch_size=1000, filter="",
            output_fields=["id", "signature", "model", "version"],
            consistency_level="Strong",
        )
        result = {}
        try:
            while True:
                rows = iterator.next()
                if not rows:
                    break
                for row in rows:
                    result[str(row["id"])] = dict(row)
        finally:
            iterator.close()
        return result

    def upsert(self, rows: list[dict]):
        if rows:
            self.connect().upsert(
                collection_name=self.collection, data=rows,
                timeout=self.milvus.get("timeout", 60),
            )

    def delete(self, ids: list[str]):
        if ids:
            self.connect().delete(
                collection_name=self.collection, ids=ids,
                timeout=self.milvus.get("timeout", 60),
            )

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
            clauses.append(f'{key} in [{", ".join(json.dumps(item, ensure_ascii=False) for item in escaped)}]')
        return " and ".join(clauses)

    def search_vector(self, vector: list[float], filters: dict | None = None, limit: int = 30) -> list[dict]:
        if len(vector) != self.dimension:
            raise ValueError("查询向量维度不正确")
        output_fields = [
            "image_id", "kind", "image_path", "json_path", "role", "opera",
            "role_id", "appearance_id", "signature", "model", "version",
        ]
        results = self.connect().search(
            collection_name=self.collection, data=[vector], anns_field="vector",
            filter=self._safe_filter(filters), limit=max(1, min(limit, 100)),
            output_fields=output_fields,
            search_params={"metric_type": self.milvus["metric_type"], "params": self.milvus["search_params"]},
            consistency_level="Strong", timeout=self.milvus.get("timeout", 60),
        )
        hits = []
        for hit in results[0] if results else []:
            raw = hit.to_dict() if hasattr(hit, "to_dict") else dict(hit)
            entity = raw.get("entity") or {}
            hits.append({
                **dict(entity), "vector_id": str(raw.get("id", "")),
                "vector_score": float(raw.get("distance", raw.get("score", 0.0))),
            })
        return hits

    def search_text(self, text: str, filters: dict | None = None, limit: int = 30) -> list[dict]:
        return self.search_vector(self.embed_text_cached(text), filters, limit)

    def warm_text_cache(self, texts: list[str]) -> int:
        unique = list(dict.fromkeys(str(text).strip() for text in texts if str(text).strip()))
        with self.lock:
            missing = [text for text in unique if text not in self._text_vector_cache]
        batch_size = max(1, min(int(self.embedding.get("batch_size", 128)), 128))
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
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

    def search_image(self, image: str | Path | bytes, filters: dict | None = None, limit: int = 30) -> list[dict]:
        return self.search_vector(self.embedder.embed_image([image])[0], filters, limit)

    def search_text_image(self, text: str, image: str | Path | bytes, filters: dict | None = None, limit: int = 30) -> list[dict]:
        vector = self.embedder.embed_text_image([{"text": text, "image": image}])[0]
        return self.search_vector(vector, filters, limit)

    def status(self) -> dict:
        try:
            embedding = self.embedder.health()
        except Exception as error:
            embedding = {"ready": False, "error": str(error)}
        try:
            count = self.count()
            milvus = {"ready": True, "count": count, "collection": self.collection}
        except Exception as error:
            milvus = {"ready": False, "error": str(error), "collection": self.collection}
        expected = 0
        try:
            with sqlite3.connect(PATHS["graph_db"]) as db:
                expected = int(db.execute("SELECT COUNT(*) FROM records").fetchone()[0]) * 4
        except (OSError, sqlite3.Error):
            expected = 0
        return {"embedding": embedding, "milvus": milvus, "expected": expected}


class VectorIndexer:
    def __init__(self, graph_db: Path, dataset_root: Path, state_file: Path):
        self.graph_db = graph_db
        self.dataset_root = dataset_root.resolve()
        self.state_file = state_file
        self.index = MultimodalVectorIndex()

    def records(self) -> list[dict]:
        db = sqlite3.connect(self.graph_db)
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute("SELECT * FROM records ORDER BY json_path").fetchall()
        finally:
            db.close()
        return [{**dict(row), "metadata": json.loads(row["metadata_json"])} for row in rows]

    def items(self) -> list[dict]:
        result = []
        for record in self.records():
            paths = {
                "main": record["image_path"], "head": record["head_path"],
                "clothing": record["clothing_path"], "joint": record["image_path"],
            }
            for kind, rel_path in paths.items():
                path = self.dataset_root / rel_path
                if not rel_path or not path.is_file():
                    continue
                result.append({
                    "id": vector_id(record["image_id"], kind), "kind": kind,
                    "path": path, "image_path": record["image_path"],
                    "json_path": record["json_path"], "image_id": record["image_id"],
                    "role": record["role"], "opera": record["opera"],
                    "role_id": record["role_id"], "appearance_id": record["appearance_id"],
                    "signature": file_signature(path), "text": record_text(record),
                })
        return result

    def run(self, batch_size: int | None = None) -> dict:
        self.index.embedder.health()
        existing = self.index.existing()
        version = self.index.embedding["vector_version"]
        model = self.index.embedding["model"]
        pending = [
            item for item in self.items()
            if not (
                item["id"] in existing
                and existing[item["id"]].get("signature") == item["signature"]
                and existing[item["id"]].get("model") == model
                and existing[item["id"]].get("version") == version
            )
        ]
        expected_ids = {item["id"] for item in self.items()}
        stale_ids = sorted(set(existing) - expected_ids)
        self.index.delete(stale_ids)
        batch_size = max(1, min(int(batch_size or self.index.embedding["batch_size"]), 128))
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        completed = 0
        failed = 0
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            inputs = [
                {"type": "text_image", "text": item["text"], "image": item["path"]}
                if item["kind"] == "joint"
                else {"type": "image", "image": item["path"]}
                for item in batch
            ]
            try:
                vectors = self.index.embedder.embed(inputs)
                rows = []
                for item, vector in zip(batch, vectors):
                    rows.append({
                        "id": item["id"], "image_id": item["image_id"],
                        "kind": item["kind"], "image_path": item["image_path"],
                        "json_path": item["json_path"], "role": item["role"],
                        "opera": item["opera"], "role_id": item["role_id"],
                        "appearance_id": item["appearance_id"],
                        "signature": item["signature"], "model": model,
                        "version": version, "vector": vector,
                    })
                self.index.upsert(rows)
                with self.state_file.open("a", encoding="utf-8") as log:
                    for item in batch:
                        log.write(json.dumps({
                            "time": datetime.now().isoformat(), "status": "ok",
                            "id": item["id"], "kind": item["kind"],
                            "json_path": item["json_path"], "signature": item["signature"],
                            "model": model, "version": version,
                        }, ensure_ascii=False) + "\n")
                completed += len(batch)
            except (EmbeddingError, VectorIndexError, Exception) as error:
                failed += len(batch)
                with self.state_file.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({
                        "time": datetime.now().isoformat(), "status": "failed",
                        "ids": [item["id"] for item in batch], "error": str(error),
                    }, ensure_ascii=False) + "\n")
        return {
            "total_items": len(self.items()), "already_indexed": len(self.items()) - len(pending),
            "completed": completed, "failed": failed, "remaining": failed,
            "deleted_stale": len(stale_ids), "collection_count": self.index.count(),
            "model": model, "version": version,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    index = MultimodalVectorIndex()
    if args.status:
        print(json.dumps(index.status(), ensure_ascii=False, indent=2))
        return
    task = VectorIndexer(PATHS["graph_db"], PATHS["dataset_root"], PATHS["vector_state"])
    print(json.dumps(task.run(args.batch_size), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
