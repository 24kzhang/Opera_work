from __future__ import annotations

import copy
import re
from contextlib import closing

from flow import FlowService
from graph_store import re_split
from retrieval import RetrievalEngine


_CHARACTER = re.compile(r"(?:角色|人物)(?:名称|姓名|名)?\s*[:：]\s*([^；;，,。\n]+)")
_EMPTY_CHARACTER = re.compile(r"(?:角色|人物)(?:名称|姓名|名)?\s*[:：]\s*[；;]?")


def character_mask(prompt, graph):
    names = [match.group(1).strip() for match in _CHARACTER.finditer(prompt)]
    if not names:
        from retrieval import QueryParser
        name = QueryParser(graph).local(prompt).get("character")
        names = [name] if name else []
    names = set(filter(None, names))
    with closing(graph.connect()) as db:
        aliases = db.execute(
            "SELECT a.alias, n.name FROM aliases a JOIN nodes n ON n.id=a.node_id "
            "WHERE a.kind='character'"
        ).fetchall()
    canonical = names | {row["name"] for row in aliases if row["alias"] in names}
    excluded = canonical | {row["alias"] for row in aliases if row["name"] in canonical}
    masked = re.sub(
        r"(?:剧目\s*(?:为|[:：])\s*)?《[^》]+》[，,]?",
        lambda match: "" if any(name in match.group(0) for name in names) else match.group(0),
        prompt,
    )
    for name in sorted(names, key=len, reverse=True):
        masked = masked.replace(name, "")
    masked = _EMPTY_CHARACTER.sub("", masked).strip()
    return masked, sorted(excluded)


def _without_character(analysis, prompt, masked, excluded):
    analysis = copy.deepcopy(analysis)
    analysis["character"] = None
    analysis["raw_prompt"] = prompt
    analysis["effective_prompt"] = masked
    analysis["keywords"] = re_split(masked)
    for key in ("requirements", "hard_constraints", "soft_constraints", "relaxable_constraints"):
        if key in analysis:
            analysis[key] = [row for row in analysis[key]
                             if row.get("attribute", row.get("field")) != "character"]
    spec = analysis.get("query_spec")
    if spec:
        spec.get("fields", {}).pop("character", None)
        spec["requirements"] = [row for row in spec.get("requirements", [])
                                if row.get("attribute") != "character"]
        spec["effective_prompt"] = masked
    analysis["ablation_retrieval"] = {
        "policy": "exclude_prompt_character", "excluded_characters": excluded,
        "retrieval_prompt": masked,
    }
    return analysis


class AblationRetrievalEngine(RetrievalEngine):
    def rank(self, prompt, analysis=None, mode="grounded", use_vectors=True):
        masked, excluded = character_mask(prompt, self.graph)
        if analysis is None:
            analysis = self.analyze(masked, use_model=bool(self.config.get("precision_enabled")))
        analysis = _without_character(analysis, prompt, masked, excluded)
        return super().rank(masked, analysis, mode, use_vectors)

    def bundle(self, analysis, candidates, mode, decision=None):
        if not (self.config.get("precision_enabled") and hasattr(self, "transient")):
            return super().bundle(analysis, candidates, mode, decision)
        from reference_pack import build_bundle
        from visual_review import VisualReviewer
        from settings import VISION
        directory = self.transient / "references"
        reviewer = VisualReviewer({**VISION, "cache_db": str(self.transient / "visual.sqlite"),
                                  "transient_references": str(directory)})
        return build_bundle(self.graph, analysis, candidates, mode, reviewer=reviewer,
                            progress=getattr(self, "progress", None), store=self.bundle_store,
                            crop_directory=directory)

    def rank_pools(self, prompt, pool_result, mode="grounded"):
        excluded = set(pool_result["analysis"]["ablation_retrieval"]["excluded_characters"])
        with closing(self.graph.connect()) as db:
            rows = db.execute("SELECT image_id, image_path, role FROM records").fetchall()
        blocked_paths = {row["image_path"] for row in rows if row["role"] in excluded}
        blocked_ids = {row["image_id"] for row in rows
                       if row["role"] in excluded or row["image_path"] in blocked_paths}
        filtered = {**pool_result, "pools": {
            channel: [row for row in candidates if row.get("image_id") not in blocked_ids]
            for channel, candidates in pool_result["pools"].items()
        }}
        return super().rank_pools(prompt, filtered, mode)


class AblationFlowService(FlowService):
    def execute(self, *args, **kwargs):
        from bailian_client import prefer_retrieval_flash

        token = prefer_retrieval_flash.set(True)
        try:
            return super().execute(*args, **kwargs)
        finally:
            prefer_retrieval_flash.reset(token)

    persist_results = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from reference_pack import BundleStore
        from ablation_storage import runtime_dir
        self.bundle_store = BundleStore(memory=True)
        self.transient = runtime_dir(self.root)

    def _engine(self, options):
        engine = AblationRetrievalEngine(self.engine.graph, self.engine._vectors)
        engine.config = copy.deepcopy(options["retrieval"])
        engine.parser.persist_requirements = False
        engine.bundle_store = self.bundle_store
        engine.transient = self.transient
        return engine
