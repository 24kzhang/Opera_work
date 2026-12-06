from __future__ import annotations

from typing import Any

import requests

from settings import EMBEDDING


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient:
    def __init__(self, config: dict | None = None):
        self.config = dict(config or EMBEDDING)
        self.base_url = self.config["url"].rstrip("/")
        self.timeout = int(self.config.get("timeout", 600))
        self.dimension = int(self.config["dimension"])
        self.model = self.config["model"]

    def embed(self, inputs: list[dict[str, Any]]) -> list[list[float]]:
        if not inputs:
            return []
        if len(inputs) > 128:
            raise ValueError("Embedding 单批输入不能超过 128")
        payload = []
        for item in inputs:
            kind = item.get("type")
            if kind == "text":
                payload.append({"type": "text", "text": str(item.get("text", ""))})
            else:
                raise ValueError(f"未知 Embedding 输入类型: {kind}")
        try:
            response = requests.post(f"{self.base_url}/embed", json={"inputs": payload}, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            raise EmbeddingError(f"Embedding 请求失败: {error}") from error
        vectors = data.get("embeddings") or []
        if (
            data.get("model") != self.model
            or int(data.get("dimension", 0)) != self.dimension
            or len(vectors) != len(inputs)
            or any(len(vector) != self.dimension for vector in vectors)
        ):
            raise EmbeddingError("Embedding 返回模型、数量或维度不正确")
        return vectors

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return self.embed([{"type": "text", "text": text} for text in texts])
