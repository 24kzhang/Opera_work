from __future__ import annotations

import copy
import json
import re
import tempfile
from pathlib import Path
from uuid import uuid4

import settings
from retrieval import RetrievalEngine
from tools import FlowError, ToolSession


class FlowService:
    persist_results = True

    def __init__(self, engine=None, root=None):
        self.engine = engine or RetrievalEngine()
        self.root = Path(root or settings.BASE_DIR)
        self.store = self.root / "data" / "flows"

    def _engine(self, options):
        engine = RetrievalEngine(self.engine.graph, self.engine._vectors)
        engine.config = copy.deepcopy(options["retrieval"])
        return engine

    def load(self, identifier, prompt, mode):
        if not isinstance(identifier, str) or not re.fullmatch(r"flow-[0-9a-f]{32}", identifier):
            raise ValueError("流程编号无效，请重新检索")
        path = self.store / (identifier + ".json")
        if not path.is_file():
            raise ValueError("流程结果不存在，请重新检索")
        value = json.loads(path.read_text())
        if value["prompt"] != prompt or value["mode"] != mode:
            raise ValueError("提示词或证据策略已改变，请重新检索")
        return value["result"]

    def _save(self, session, metadata):
        self.store.mkdir(parents=True, exist_ok=True)
        result = session.result
        result["flow_id"] = session.id
        result["workflow"] = metadata
        fd, name = tempfile.mkstemp(prefix="flow-", suffix=".tmp", dir=self.store)
        import os
        with os.fdopen(fd, "w") as file:
            json.dump({"prompt": session.prompt, "mode": session.mode, "result": result}, file, ensure_ascii=False)
        Path(name).replace(self.store / (session.id + ".json"))

    @staticmethod
    def _direct(session):
        if session.result is None:
            if session.cancelled():
                raise FlowError("任务已取消")
            session.result = session.engine.rank(session.prompt, mode=session.mode, use_vectors=session.options["vectors_enabled"])
            session.analysis = session.result["analysis"]
            session.bundle_id = session.result["reference_bundle"].get("bundle_id") or "bundle-" + uuid4().hex
        session.call("validate_bundle", {"bundle_id": session.bundle_id})
        if session.generate:
            session.call("generate_image", {"bundle_id": session.bundle_id})

    def execute(self, prompt, mode="grounded", *, options=None, generate=None, search_result=None, cancelled=None, progress=None):
        prompt = str(prompt).strip()
        if not prompt or mode not in {"strict", "grounded", "creative"}:
            raise ValueError("提示词不能为空，证据策略必须有效")
        options = copy.deepcopy(options or settings.flow_options())
        restored = None
        if search_result is not None:
            identifier = search_result.get("flow_id")
            restored = self.load(identifier, prompt, mode) if identifier else copy.deepcopy(search_result)
            if restored.get("reference_bundle", {}).get("version") == "reference-pack-v2":
                from reference_pack import BundleStore
                restored["reference_bundle"] = BundleStore().load(restored["reference_bundle"].get("bundle_id"), prompt)
            elif options["retrieval"].get("precision_enabled"):
                restored = None
        engine = self._engine(options)
        engine.progress = progress
        if restored and not search_result.get("flow_id"):
            restored["analysis"] = engine.analyze(prompt, use_model=bool(options["retrieval"].get("precision_enabled")))
        session = ToolSession(engine, prompt, mode, options, generate=generate, restored=restored, cancelled=cancelled)
        data_status = self.engine.graph.status()
        data_version = {key: value for key, value in data_status.items() if key != "path"} if isinstance(data_status, dict) else {}
        metadata = {"data_version": data_version, "capabilities_version": 1, "reused_retrieval": bool(restored), "executor": "current",
                    "requested_executor": "current",
                    "vectors_enabled": options["vectors_enabled"], "strategy": "compatible", "trace": session.trace}
        try:
            self._direct(session)
            if self.persist_results:
                self._save(session, metadata)
            return {"search_result": session.result, "generation_result": session.generated, "workflow": metadata}
        except Exception as error:
            error.workflow = metadata
            if self.persist_results:
                self.store.mkdir(parents=True, exist_ok=True)
                path = self.store / (session.id + ".failed.json")
                path.write_text(json.dumps({"workflow": metadata, "error_type": type(error).__name__}, ensure_ascii=False))
                path.chmod(0o600)
            raise
