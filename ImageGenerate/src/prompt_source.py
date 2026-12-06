from __future__ import annotations

import json
import threading
from pathlib import Path


class PromptSource:

    def __init__(self, path=None):
        self._lock = threading.RLock()
        self.path: Path | None = None
        self._stamp: tuple[int, int] | None = None
        self._prompts: dict[str, str] = {}
        self._error: str | None = None
        if path:
            self.rebind(path)

    def rebind(self, path):
        with self._lock:
            self.path = Path(path) if path else None
            self._stamp = None
            self._prompts = {}
            self._error = None

    def _refresh(self) -> None:
        path = self.path
        if path is None:
            self._error = "未指定提示词源文件"
            return
        try:
            info = path.stat()
        except OSError as exc:
            self._error = f"提示词源文件不可读：{path}（{exc.strerror or exc}）"
            return
        stamp = (info.st_mtime_ns, info.st_size)
        if stamp == self._stamp:
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._error = f"提示词源文件解析失败：{path}（{exc}）"
            return
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            self._error = f"提示词源文件缺少 items 数组：{path}"
            return
        prompts: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            identifier = str(item.get("id") or "").strip()
            prompt = str(item.get("prompt") or "").strip()
            if identifier and prompt:
                prompts[identifier] = prompt
        if not prompts:
            self._error = f"提示词源文件没有可用的条目：{path}"
            return
        self._prompts = prompts
        self._stamp = stamp
        self._error = None

    def prompt(self, item_id):
        identifier = str(item_id or "").strip()
        if not identifier:
            return None
        with self._lock:
            self._refresh()
            return self._prompts.get(identifier)

    def version(self):
        with self._lock:
            self._refresh()
            if self._stamp is None:
                return None
            return f"{self._stamp[0]}-{self._stamp[1]}-{len(self._prompts)}"

    def count(self) -> int:
        with self._lock:
            self._refresh()
            return len(self._prompts)

    @property
    def error(self):
        with self._lock:
            self._refresh()
            return self._error
