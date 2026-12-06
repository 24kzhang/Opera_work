from __future__ import annotations

import base64
from pathlib import Path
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

    def health(self) -> dict:
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            raise EmbeddingError(f"Embedding 服务不可用: {error}") from error
        if data.get("model") != self.model or int(data.get("dimension", 0)) != self.dimension:
            raise EmbeddingError("Embedding 服务模型或维度与 kg2 配置不一致")
        return {**data, "ready": data.get("status") == "ok"}

    @staticmethod
    def image_value(value: str | Path | bytes) -> str:
        if isinstance(value, bytes):
            return base64.b64encode(value).decode("ascii")
        return str(Path(value).resolve()) if isinstance(value, Path) else str(value)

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
            elif kind == "image":
                payload.append({"type": "image", "image": self.image_value(item["image"])})
            elif kind == "text_image":
                payload.append({
                    "type": "text_image", "text": str(item.get("text", "")),
                    "image": self.image_value(item["image"]),
                })
            else:
                raise ValueError(f"未知 Embedding 输入类型: {kind}")
        try:
            response = requests.post(
                f"{self.base_url}/embed", json={"inputs": payload}, timeout=self.timeout
            )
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

    def embed_image(self, images: list[str | Path | bytes]) -> list[list[float]]:
        return self.embed([{"type": "image", "image": image} for image in images])

    def embed_text_image(self, items: list[dict]) -> list[list[float]]:
        return self.embed([
            {"type": "text_image", "text": item["text"], "image": item["image"]}
            for item in items
        ])
