from __future__ import annotations

import hashlib
import copy
import json
import os
import shutil
import threading
from tempfile import TemporaryDirectory
from uuid import uuid4
import time
from datetime import datetime
from pathlib import Path

import channels as model_channels
import image_channels as image_channel_module
import settings
from ablation_image_models import FLUX, QWEN, MODELS_BY_ID, catalog as image_model_catalog, generate as generate_image
from ablation_image_models import model_info, require_model
from dataset_paths import dataset_relative, resolve_dataset_file
from ablation_retrieval import AblationFlowService
from flow import FlowService
from gen_photo import gen_photo
from generation_review import DEFAULT_E6_REVIEW_PROMPT, evaluate, revise, compare_revision
from prompt_fields import ALL_GROUPS, GROUPS, describe, limit_label, normalize_groups, parse_limit
from prompt_source import PromptSource
from reference_pack import BundleStore
from batch import BatchStore, model_target, split_target
from ablation_storage import RetrievalResults, restore_results, runtime_dir

MODES = ("E1", "E2", "E3", "E4", "E5", "E6")
_UNSET = object()

IMAGE_CHANNELS = ("a", "b")
LANES = ("a", "b")


def _empty_current() -> dict:
    return {lane: None for lane in LANES}


def _channel_label(cid) -> str:
    return {"a": "实例 A", "b": "实例 B"}.get(str(cid or "").lower(), str(cid or "默认"))


def default_settings(mode: str | None = None) -> dict:
    channels = list(EXPERIMENTS[mode].get("image_channels") or ["a"]) if mode in EXPERIMENTS else ["a"]
    return {"fields": list(ALL_GROUPS), "reference_limit": None, "image_channels": channels,
            "image_model": QWEN}

EXPERIMENTS = {
    "E1": {
        "label": "实验一 · 无检索纯文生图",
        "short": "无检索 · 纯文生图",
        "retrieval": False, "crop": False, "annotations": False, "review": False,
        "image_channels": ["b"],
        "note": "不调用图谱与图片检索，只把提示词原文交给生图模型；不含身份硬约束与逐部位目标清单。",
    },
    "E2": {
        "label": "实验二 · 有检索，无画框，无逐图说明",
        "short": "有检索 · 无画框 · 无逐图说明",
        "retrieval": True, "crop": False, "annotations": False, "review": False,
        "image_channels": ["a"],
        "note": "检索选出的参考图整幅发送，不裁切视觉区域，也不提供“参考哪部分／不能参考哪部分”的逐图说明。",
    },
    "E3": {
        "label": "实验三 · 有检索，有画框，无逐图说明",
        "short": "有检索 · 画框 · 无逐图说明",
        "retrieval": True, "crop": True, "annotations": False, "review": False,
        "image_channels": ["a"],
        "note": "发送检索阶段裁切并核验过的局部图，但不提供逐图用途说明。",
    },
    "E4": {
        "label": "实验四 · 有检索，无画框，有逐图说明",
        "short": "有检索 · 无画框 · 有逐图说明",
        "retrieval": True, "crop": False, "annotations": True, "review": False,
        "image_channels": ["a"],
        "note": "参考图整幅发送，但保留逐图“允许参考／不得继承”的文字说明。",
    },
    "E5": {
        "label": "实验五 · 生成共享首图",
        "short": "有检索 · 画框 · 逐图说明（不做评价）",
        "retrieval": True, "crop": True, "annotations": True, "review": False,
        "image_channels": ["a"],
        "note": "完成检索、画框和逐图说明后生成首图，不做评价；实验六直接复用本实验的对应图片。",
    },
    "E6": {
        "label": "实验六 · 基于实验五评价再生成",
        "short": "复用实验五首图 · 评价与再生成",
        "retrieval": True, "crop": True, "annotations": True, "review": True,
        "image_channels": ["a"],
        "models": {"review": "qwen3.8-flash 优先 · 本地 Qwen3.8-27B 备选"},
        "note": "复用实验五首图和固定原文，只修复经独立复核的明确不足。每个候选均复评并与保留图双向比较，明确提升且正确细节不退步才采用；否则保留原图。最多执行设定轮数。",
    },
}

DEFAULT_DATASET = Path(settings.BASE_DIR) / "data" / "evaluation" / "prompt_dataset_200_v2.json"
CONSECUTIVE_FAILURE_LIMIT = 3
PARALLEL_IDLE_INTERVAL = 3.0
PARALLEL_IDLE_ROUNDS = 10


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _seconds_since(stamp) -> float:
    if not stamp:
        return 0.0
    try:
        started = datetime.fromisoformat(str(stamp))
    except ValueError:
        return 0.0
    reference = datetime.now(started.tzinfo) if started.tzinfo else datetime.now()
    return max(0.0, (reference - started).total_seconds())


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _rel(path, root: Path):
    if not path:
        return None
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return None


class AblationService:
    def __init__(self, flow: FlowService | None = None):
        self.generated = Path(settings.PATHS["generated_dir"]).resolve()
        self.dataset_root = Path(settings.PATHS["dataset_root"]).resolve()
        self.root = self.generated.parent / "ablation"
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_path = self.root / "dataset.json"
        self.state_path = self.root / "state.json"
        self.records = {}
        self.runtime = runtime_dir(Path(settings.BASE_DIR))
        self.batches = BatchStore(Path(settings.BASE_DIR) / "evaluation")
        self.flow = flow or AblationFlowService()
        self.retrieval_store = RetrievalResults(self.root, self.runtime, self.dataset_root)
        self.lock = threading.RLock()
        self.dataset = self._load_dataset()
        self.state = self._load_state()
        self.e6_review_prompt = DEFAULT_E6_REVIEW_PROMPT
        review_prompt_path = self.root / "e6-review-prompt.json"
        if review_prompt_path.is_file():
            try:
                prompt = json.loads(review_prompt_path.read_text(encoding="utf-8"))
                if isinstance(prompt, str) and prompt.strip():
                    self.e6_review_prompt = prompt
            except (OSError, ValueError):
                pass
        if self.dataset:
            self.state["dataset"].update(loaded=True, source=self.dataset["source_path"])
        restore_results(self)
        controls = self.runtime / "initial-controls.json"
        if controls.is_file() and self._active_model() == QWEN:
            for mode, values in json.loads(controls.read_text(encoding="utf-8")).items():
                if mode in MODES:
                    self.state["experiments"][mode].update(values)
            controls.unlink()
        self._saved_controls = None
        (self.runtime / "generation-active").unlink(missing_ok=True)
        self.prompts = PromptSource(self._prompt_path())
        self._restore_retrieval()
        self._thread: threading.Thread | None = None
        self._parallel_thread: threading.Thread | None = None
        self._retrieval_b_thread: threading.Thread | None = None
        self._parallel_mode: str | None = None
        self._claims: dict[str, str] = {}
        self._gen_claims: dict[tuple[str, str], str] = {}
        self._lane_cursor: dict[str, int] = {"a": 0, "b": 0}
        self._account_turn: dict[str, int] = {}
        self._stop = threading.Event()
        self._turn = 0
        self._epoch = 0
        self._inflight: dict = {"main": None, "parallel": None, "retrieval_b": None}

    def _default_state(self):
        return {
            "version": 1,
            "active_model": QWEN,
            "model_controls": {},
            "updated_at": _now(),
            "batch": {"directory": None, "started_at": None},
            "dataset": {"loaded": self.dataset is not None, "source": str(DEFAULT_DATASET),
                        "total": len((self.dataset or {}).get("items") or []), "retrieved": 0,
                        "loaded_at": None},
            "retrieval": {"status": "idle", "done": 0, "failed": 0, "current": None, "current_b": None,
                          "started_at": None, "updated_at": None, "last_error": None,
                          "attempted": {}},
            "experiments": {
                mode: {"status": "idle", "run_id": None, "items": {}, "current": _empty_current(),
                       "started_at": None, "updated_at": None, "review_rounds": 1, "archive": [], "batch_id": None,
                       "run_image_model": None,
                       "failure_streak": 0, "last_error": None, "settings": default_settings(mode)}
                for mode in MODES
            },
            "worker": {"task": None, "item_id": None, "since": None},
            "worker_parallel": {"task": None, "item_id": None, "since": None},
            "worker_retrieval_b": {"task": None, "item_id": None, "since": None},
        }

    def _load_state(self) -> dict:
        stored = {}
        if self.state_path.is_file():
            try:
                stored = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = {}
        return self._normalize_state(self._merge_state(stored))

    def _merge_state(self, stored: dict) -> dict:
        state = self._default_state()
        if not isinstance(stored, dict):
            return state
        for key, value in stored.items():
            if key == "active_model" and isinstance(value, str) and value in MODELS_BY_ID:
                state[key] = value
            elif key == "experiments" and isinstance(value, dict):
                for mode in MODES:
                    saved = value.get(mode) or {}
                    if isinstance(saved, dict):
                        state["experiments"][mode].update(
                            {k: v for k, v in saved.items() if k in state["experiments"][mode]})
            elif key in state and isinstance(value, dict):
                state[key].update(value)
        for mode in MODES:
            settings = state["experiments"][mode].get("settings")
            merged = default_settings(mode)
            if isinstance(settings, dict):
                merged.update({key: value for key, value in settings.items() if key in merged})
            merged["image_channels"] = self._normalize_channels(merged.get("image_channels"), mode)
            merged["image_model"] = state["active_model"]
            state["experiments"][mode]["settings"] = merged
        return state

    def _normalize_state(self, state: dict) -> dict:
        for mode in MODES:
            entries = state["experiments"][mode]["items"]
            for item_id in [key for key, entry in entries.items()
                            if (entry or {}).get("status") == "running"]:
                entries.pop(item_id, None)
            for entry in entries.values():
                manual = (entry or {}).get("manual_edit") or {}
                if manual.get("status") in {"queued", "running", "submitted"}:
                    manual.update(status="failed", error="服务重启中断了手动修改，请重新提交",
                                  updated_at=_now(), finished_at=_now())
        if state["retrieval"].get("status") == "running":
            state["retrieval"].update(status="paused", current=None)
        for mode in MODES:
            if state["experiments"][mode].get("status") == "running":
                state["experiments"][mode].update(status="paused", current=_empty_current())
        if state["retrieval"].get("status") != "running":
            state["retrieval"]["current"] = None
            state["retrieval"]["attempted"] = {}
        state["retrieval"].setdefault("attempted", {})
        for mode in MODES:
            state["experiments"][mode]["current"] = self._normalize_current(
                state["experiments"][mode].get("current"))
            if state["experiments"][mode].get("status") != "running":
                state["experiments"][mode]["current"] = _empty_current()
        state["worker"] = {"task": None, "item_id": None, "since": None}
        state["worker_parallel"] = {"task": None, "item_id": None, "since": None}
        state["worker_retrieval_b"] = {"task": None, "item_id": None, "since": None}
        state["retrieval"]["current_b"] = None
        state["dataset"]["total"] = len((self.dataset or {}).get("items") or [])
        state["dataset"]["retrieved"] = self._count_retrieved()
        state["retrieval"]["failed"] = self._count_failed()
        return state

    def _load_dataset(self):
        from ablation_storage import source_dataset
        pointer = self.root / 'source'
        if not pointer.is_file():
            pointer = self.runtime / 'source'
        if not pointer.is_file():
            try:
                batch = json.loads(self.state_path.read_text(encoding='utf-8'))['batch']['directory']
            except (OSError, ValueError, KeyError):
                return None
            if batch == '2026111320':
                return source_dataset(Path(settings.BASE_DIR) / 'evaluation/prompt_dataset_200_v3.json')
            return None
        return source_dataset(Path(pointer.read_text(encoding='utf-8').strip()))

    def _count_retrieved(self):
        items = (self.dataset or {}).get("items") or []
        return sum(1 for item in items if self._retrieval_state(item) == "done")

    def _count_failed(self):
        items = (self.dataset or {}).get("items") or []
        return sum(1 for item in items if self._retrieval_state(item) == "failed")

    @staticmethod
    def _retrieval_state(item):
        return ((item.get("ablation") or {}).get("retrieval") or {}).get("status", "pending")

    def _prompt_path(self):
        candidates = [(self.dataset or {}).get("source_path"),
                      ((self.state or {}).get("dataset") or {}).get("source")]
        for candidate in candidates:
            if candidate:
                return Path(str(candidate))
        return DEFAULT_DATASET

    def _prompt_of(self, item):
        item_id = item.get("id") if isinstance(item, dict) else item
        source = getattr(self, "prompts", None)
        latest = source.prompt(item_id) if source is not None else None
        if latest:
            return latest
        fallback = str((item.get("prompt") if isinstance(item, dict) else "") or "").strip()
        return fallback

    def _retrieval_prompt(self, item_id):
        try:
            record = self._record(item_id)
        except (ValueError, OSError):
            return None
        return str(record.get("prompt") or "").strip() or None

    def _save_state(self):
        self.state["updated_at"] = _now()
        self.state["dataset"].update({"total": len((self.dataset or {}).get("items") or []),
                                      "retrieved": self._count_retrieved()})
        controls = {"batch": dict(self.state["batch"]), "active_model": self._active_model(),
                    "model_controls": self.state.get("model_controls", {}),
                    "experiments": self._experiment_controls()}
        if not self.state_path.is_file() or self._saved_controls != controls:
            _write_json(self.state_path, controls)
            self._saved_controls = copy.deepcopy(controls)
        busy = any(self._inflight.values()) or self.state["retrieval"]["status"] == "running" or any(
            e["status"] == "running" or any((row.get("manual_edit") or {}).get("status")
                in {"queued", "running", "submitted"} for row in e["items"].values())
            for e in self.state["experiments"].values())
        marker = self.runtime / 'generation-active'
        if busy:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)

    def _experiment_controls(self):
        fields = ("settings", "review_rounds", "archive", "run_image_model", "run_id", "batch_id", "started_at", "status")
        return {
            mode: {**{key: exp.get(key) for key in fields},
                   "items": {item: row for item, row in exp["items"].items() if row.get("status") == "failed"}}
            for mode, exp in self.state["experiments"].items()
        }

    def load_dataset(self, source=None, force: bool = False):
        target = Path(source).expanduser() if source else DEFAULT_DATASET
        if not target.is_file():
            raise ValueError(f"提示词文件不存在：{target}")
        payload = json.loads(target.read_text(encoding="utf-8"))
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not items:
            raise ValueError("提示词文件缺少非空的 items 数组")
        with self.lock:
            if self.dataset is not None and not force:
                raise ValueError("数据集副本已存在；如要按新文件重建请勾选覆盖（会清空已有实验记录）")
            if self._busy() or any((entry.get("manual_edit") or {}).get("status") in {"queued", "running", "submitted"}
                for exp in self.state["experiments"].values() for entry in exp["items"].values()):
                raise ValueError("请先等待在途任务结束，再更换数据集")
            self.records.clear()
            if getattr(getattr(self.flow, "bundle_store", None), "memory", None) is not None:
                self.flow.bundle_store.memory.clear()
            normalized, seen = [], set()
            for item in items:
                identifier = str(item.get("id") or "").strip()
                prompt = str(item.get("prompt") or "").strip()
                if not identifier or not prompt or identifier in seen:
                    continue
                seen.add(identifier)
                entry = {key: value for key, value in item.items() if key != "ablation"}
                entry.update({"id": identifier, "prompt": prompt, "ablation": {}})
                normalized.append(entry)
            self.dataset = {
                "version": payload.get("version") or "opera-prompt-dataset-v2",
                "source_path": str(target), "loaded_at": _now(),
                "counts": {"total": len(normalized),
                           "named": sum(1 for i in normalized if i.get("kind") == "named"),
                           "unnamed": sum(1 for i in normalized if i.get("kind") == "unnamed")},
                "items": normalized,
            }
            self.prompts.rebind(target)
            temporary = self.root / ".source.tmp"
            temporary.write_text(str(target.resolve()), encoding="utf-8")
            temporary.replace(self.root / "source")
            self.state = self._default_state()
            self.state["dataset"].update({"loaded": True, "source": str(target),
                                          "total": len(normalized), "retrieved": 0, "loaded_at": _now()})
            self._restore_retrieval()
            self._save_state()
            return self.snapshot()

    def _busy(self):
        if self.state["retrieval"]["status"] == "running" or any(self._inflight.values()):
            return True
        if self._parallel_busy():
            return True
        return any(self.state["experiments"][mode]["status"] == "running" for mode in MODES)

    @staticmethod
    def _independent(mode) -> bool:
        return not EXPERIMENTS[mode]["retrieval"]

    @staticmethod
    def _parallel_allowed() -> bool:
        flag = str(os.environ.get("OPERA_KG2_PARALLEL", "1")).strip().lower()
        return flag not in {"0", "off", "false", "no"}

    def _parallel_busy(self) -> bool:
        return bool(self._parallel_thread and self._parallel_thread.is_alive())

    def _pending_count(self, mode):
        st = self.state["experiments"][mode]
        total = len((self.dataset or {}).get("items") or [])
        finished = sum(1 for value in st["items"].values() if value.get("status") in {"done", "failed"})
        return max(0, total - finished)

    def start_retrieval(self):
        with self.lock:
            if self.dataset is None:
                raise ValueError("请先载入提示词数据集")
            st = self.state["retrieval"]
            if st["status"] == "running":
                return self.snapshot()
            st["attempted"] = {}
            if self._next_retrieval_item() is None:
                raise ValueError("全部条目均已完成检索；如需重跑请使用“重跑检索”")
            st.update(status="running", started_at=st.get("started_at") or _now(),
                      updated_at=_now(), last_error=None)
            self._bump_epoch()
            self._save_state()
            self._ensure_worker()
            self._dispatch_retrieval_b()
            return self.snapshot()

    def pause_retrieval(self):
        with self.lock:
            st = self.state["retrieval"]
            if st["status"] == "running":
                in_flight = [(st.get("current") or {}).get("item_id"),
                             (st.get("current_b") or {}).get("item_id")]
                st.update(status="paused", current=None, current_b=None, updated_at=_now())
                for item_id in in_flight:
                    self._release_worker(item_id)
                    self._release_claim(item_id)
                self._bump_epoch()
                self._save_state()
            return self.snapshot()

    def restart_retrieval(self):
        with self.lock:
            if self.dataset is None:
                raise ValueError("请先载入提示词数据集")
            running = [mode for mode in MODES if self.state["experiments"][mode]["status"] == "running"]
            if running:
                raise ValueError("请先暂停正在运行的实验：" + "、".join(running))
            self.retrieval_store.clear(self.dataset["source_path"])
            self.records.clear()
            for item in self.dataset["items"]:
                item["ablation"] = {}
            self.state["retrieval"].update(status="running", done=0, failed=0, current=None, current_b=None,
                                           started_at=_now(), updated_at=_now(), last_error=None,
                                           attempted={})
            self._bump_epoch()
            self._save_state()
            self._ensure_worker()
            self._dispatch_retrieval_b()
            return self.snapshot()

    def _active_model(self):
        return self.state.get("active_model", QWEN)

    def _target_batch(self):
        batch = self.state.get("batch") or {}
        directory = batch.get("directory")
        return {**batch, "directory": model_target(directory, self._active_model()) if directory else None}

    def _ensure_batch(self):
        batch = self.state.get("batch") or {}
        if not batch.get("directory"):
            batch = self.batches.create(self._active_model())
            sources = self.root / "sources"
            sources.mkdir(exist_ok=True)
            (sources / batch["directory"]).write_text(str(self._prompt_path().resolve()), encoding="utf-8")
            self.state["batch"] = batch
        return self.batches.prepare_model(batch, self._active_model())

    def select_model(self, model):
        require_model(model)
        with self.lock:
            previous = self._active_model()
            if previous == model:
                return self.snapshot()
            if self._busy() or any((entry.get("manual_edit") or {}).get("status") in {"queued", "running", "submitted"}
                                   for exp in self.state["experiments"].values() for entry in exp["items"].values()):
                raise ValueError("请先暂停当前实验并等待在途任务收尾，再切换生图模型")
            controls = self.state.setdefault("model_controls", {})
            previous_controls = copy.deepcopy(self._experiment_controls())
            incoming = controls.get(model)
            if incoming is None:
                incoming = {
                    mode: {"settings": {
                               **saved["settings"],
                               **({"image_channels": image_channel_module.enabled_ids(FLUX)} if model == FLUX else {}),
                           }, "review_rounds": saved["review_rounds"]}
                    for mode, saved in previous_controls.items()
                }
            batch = self.state["batch"]
            if batch.get("directory"):
                self.batches.prepare_model(batch, model)
            controls[previous] = previous_controls
            self.state["experiments"] = self._merge_state(
                {"experiments": copy.deepcopy(incoming), "active_model": model})["experiments"]
            controls.pop(model, None)
            self.state["active_model"] = model
            restore_results(self)
            self._save_state()
            return self.snapshot()

    def new_batch(self):
        with self.lock:
            if self.dataset is None:
                raise ValueError("请先载入提示词数据集")
            if self._busy() or any(self._inflight.values()):
                raise ValueError("请先全部暂停，并等待在途任务收尾后再开始新一轮")
            if any((entry.get("manual_edit") or {}).get("status") in {"queued", "running", "submitted"}
                   for st in self.state["experiments"].values() for entry in st["items"].values()):
                raise ValueError("请等待手动修改完成后再开始新一轮")
            defaults = self._default_state()["experiments"]
            for mode, st in self.state["experiments"].items():
                defaults[mode].update(settings=copy.deepcopy(st["settings"]),
                                      review_rounds=st.get("review_rounds", 1),
                                      archive=copy.deepcopy(st.get("archive") or []))
                if st.get("items") and self.state["batch"].get("directory"):
                    defaults[mode]["archive"].append(self._archive_row(st, self._target_batch()))
            for controls in self.state.get("model_controls", {}).values():
                for mode, saved in controls.items():
                    controls[mode] = {key: saved[key] for key in ("settings", "review_rounds", "archive")
                                      if key in saved}
            self.state["experiments"] = defaults
            self.state["batch"] = {"directory": None, "started_at": None}
            self._bump_epoch()
            self._save_state()
            return self.snapshot()

    def _require_e5(self):
        st = self.state["experiments"]["E5"]
        batch = self._target_batch()
        if (not batch.get("directory") or st.get("batch_id") != batch["directory"]
                or st.get("status") == "running"):
            raise ValueError("请先完成本轮实验五，再开始实验六")
        for item in (self.dataset or {}).get("items") or []:
            entry = st["items"].get(item["id"]) or {}
            if entry.get("status") != "done" or not Path(entry.get("image_path") or "").is_file():
                raise ValueError(f"请先完成实验五：{item['id']} 尚无可用首图")

    def start_experiment(self, mode):
        self._config(mode)
        with self.lock:
            if self.dataset is None:
                raise ValueError("请先载入提示词数据集")
            st = self.state["experiments"][mode]
            if st["status"] == "running":
                return self.snapshot()
            if mode == "E6":
                self._require_e5()
            if self._pending_count(mode) == 0:
                raise ValueError("该模型的此链路已全部完成")
            selected = self._selected_model(mode)
            frozen = st.get("run_image_model")
            if frozen and selected != frozen:
                raise ValueError("所选模型与本轮模型不同，请使用“重新实验”开始新一轮")
            if not frozen and any(row.get("status") in {"done", "failed"} for row in st["items"].values()):
                if selected != QWEN:
                    raise ValueError("历史结果缺少模型记录，请使用“重新实验”切换模型")
            st["run_image_model"] = selected
            if not st.get("run_id"):
                st["run_id"] = self._new_run_id(mode)
            st["batch_id"] = self._ensure_batch()["directory"]
            st.update(status="running", started_at=st.get("started_at") or _now(), updated_at=_now(),
                      current=_empty_current(), failure_streak=0, last_error=None)
            self._bump_epoch()
            self._save_state()
            self._ensure_worker()
        self._dispatch_parallel()
        return self.snapshot()

    def pause_experiment(self, mode):
        self._config(mode)
        with self.lock:
            st = self.state["experiments"][mode]
            if st["status"] == "running":
                in_flight = []
                for lane, slot in (st.get("current") or {}).items():
                    if slot and slot.get("item_id"):
                        in_flight.append((lane, slot))
                st.update(status="paused", current=_empty_current(), updated_at=_now())
                for lane, slot in in_flight:
                    item_id = slot.get("item_id")
                    entry = st["items"].get(item_id) or {}
                    if entry.get("status") == "running" and entry.get("run_id") == slot.get("run_id"):
                        st["items"].pop(item_id, None)
                    self._release_worker(item_id)
                    self._release_gen_claim(mode, item_id)
                self._bump_epoch()
                self._save_state()
            return self.snapshot()

    def restart_experiment(self, mode):
        self._config(mode)
        with self.lock:
            if self.dataset is None:
                raise ValueError("请先载入提示词数据集")
            if mode == "E6":
                self._require_e5()
            if mode in {"E5", "E6"} and any((entry.get("manual_edit") or {}).get("status")
                    in {"queued", "running", "submitted"} for entry in self.state["experiments"]["E6"]["items"].values()):
                raise ValueError("请等待图片修改结束")
            if mode == "E5" and self.state["experiments"]["E6"]["status"] == "running":
                raise ValueError("请先暂停实验六，再重新生成实验五")
            if any(self._inflight.values()):
                raise ValueError("请先全部暂停并等待在途任务收尾，再重新实验")
            if self._parallel_busy() and self._parallel_mode == mode \
                    and self.state["experiments"][mode]["status"] == "running":
                raise ValueError(f"{mode} 正在并行生成；请先暂停（暂停会立即丢弃当前条目）再重新实验")
            st = self.state["experiments"][mode]
            selected = self._selected_model(mode)
            batch = self._ensure_batch()
            affected = [mode, "E6"] if mode == "E5" else [mode]
            self._archive_experiments(batch, affected)
            self.batches.clear(batch, mode)
            if mode == "E5":
                e6 = self.state["experiments"]["E6"]
                self.state["experiments"]["E6"] = {
                    **self._default_state()["experiments"]["E6"],
                    "settings": copy.deepcopy(e6["settings"]), "review_rounds": e6.get("review_rounds", 1),
                    "archive": copy.deepcopy(e6.get("archive") or [])}
                self.batches.clear(batch, "E6")
            st.update(status="running", run_id=self._new_run_id(mode), items={}, current=_empty_current(),
                      started_at=_now(), updated_at=_now(), failure_streak=0, last_error=None,
                      batch_id=batch["directory"], run_image_model=selected)
            self._bump_epoch()
            self._save_state()
            self._ensure_worker()
        self._dispatch_parallel()
        return self.snapshot()

    @staticmethod
    def _archive_row(experiment, archive):
        return {"batch": archive["directory"], "run_id": experiment.get("run_id"),
                "image_model": experiment.get("run_image_model"), "saved_at": _now(),
                "done": sum(row.get("status") == "done" for row in experiment["items"].values())}

    def _archive_experiments(self, batch, modes):
        modes = [mode for mode in modes if any(self.batches.folder(batch, mode).glob("*"))]
        if not modes:
            return
        archive = self.batches.archive(batch, modes)
        sources = getattr(self, "root", self.batches.root) / "sources"
        source = sources / split_target(batch["directory"])[0]
        if source.is_file():
            shutil.copyfile(source, sources / split_target(archive["directory"])[0])
        elif self.dataset and self._prompt_path():
            sources.mkdir(parents=True, exist_ok=True)
            (sources / split_target(archive["directory"])[0]).write_text(str(self._prompt_path().resolve()), encoding="utf-8")
        for mode in modes:
            experiment = self.state["experiments"][mode]
            experiment.setdefault("archive", []).append(self._archive_row(experiment, archive))

    def _selected_model(self, mode):
        return require_model(self._active_model())

    def _run_model(self, mode):
        experiment = self.state["experiments"][mode]
        return experiment.get("run_image_model") or self._selected_model(mode)

    def retry_failed(self, mode):
        self._config(mode)
        with self.lock:
            st = self.state["experiments"][mode]
            for entry in st["items"].values():
                if entry.get("status") == "failed":
                    entry["status"] = "pending"
            st["failure_streak"] = 0
            self._save_state()
            return self.snapshot()

    def set_review_rounds(self, mode, rounds):
        self._config(mode)
        rounds = max(0, min(3, int(rounds)))
        with self.lock:
            self.state["experiments"][mode]["review_rounds"] = rounds
            self._save_state()
            return self.snapshot()

    def set_e6_review_prompt(self, prompt):
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000):
            raise ValueError("评价提示词须为 1 至 16000 个字符")
        with self.lock:
            value = DEFAULT_E6_REVIEW_PROMPT if prompt is None else prompt.strip()
            _write_json(self.root / "e6-review-prompt.json", value)
            self.e6_review_prompt = value
            return self.snapshot()

    def set_settings(self, mode, fields=_UNSET, reference_limit=_UNSET, image_channels=_UNSET,
                     image_model=_UNSET):

        self._config(mode)
        if mode == "E6" and (fields is not _UNSET or reference_limit is not _UNSET):
            raise ValueError("实验六直接沿用实验五生成首图时的提示词和参考图，无需单独设置输入")
        with self.lock:
            st = self.state["experiments"][mode]
            current = dict(st.get("settings") or default_settings(mode))
            if image_model is not _UNSET:
                if image_model != self._active_model():
                    raise ValueError("请在六条实验链路上方切换生图模型")
                current["image_model"] = require_model(image_model)
            if fields is not _UNSET:
                if isinstance(fields, str):
                    picked = [item.strip() for item in fields.replace("，", ",").split(",") if item.strip()]
                elif isinstance(fields, (list, tuple, set)):
                    picked = [str(item).strip() for item in fields if str(item).strip()]
                else:
                    raise ValueError("fields 必须是字段组数组")
                if not picked:
                    raise ValueError("至少保留一个提示词字段")
                current["fields"] = list(normalize_groups(picked))
            if reference_limit is not _UNSET:
                current["reference_limit"] = parse_limit(reference_limit)
            if image_channels is not _UNSET:

                picked = self._normalize_channels(image_channels, mode, fallback=False)

                enabled = set(image_channel_module.enabled_ids(self._image_channel_model(mode)))
                if not any(cid in enabled for cid in picked):
                    raise ValueError("所选的生图账号当前没有可用的实例（副实例可能已被环境变量关掉）")
                current["image_channels"] = picked
            st["settings"] = current
            self._save_state()
            accounts = "、".join(_channel_label(cid) for cid in current.get("image_channels") or [])
            snapshot = self.snapshot()

        if any(cid != "a" for cid in (current.get("image_channels") or [])):
            self._dispatch_parallel()
        return snapshot

    def pause_all(self):
        with self.lock:
            st = self.state["retrieval"]
            touched = False
            if st["status"] == "running":
                in_flight = [(st.get("current") or {}).get("item_id"),
                             (st.get("current_b") or {}).get("item_id")]
                st.update(status="paused", current=None, current_b=None, updated_at=_now())
                for item_id in in_flight:
                    self._release_worker(item_id)
                    self._release_claim(item_id)
                touched = True
            for mode in MODES:
                est = self.state["experiments"][mode]
                if est["status"] == "running":
                    in_flight = []
                    for lane, slot in (est.get("current") or {}).items():
                        if slot and slot.get("item_id"):
                            in_flight.append((lane, slot))
                    est.update(status="paused", current=_empty_current(), updated_at=_now())
                    for lane, slot in in_flight:
                        item_id = slot.get("item_id")
                        entry = est["items"].get(item_id) or {}
                        if entry.get("status") == "running" and entry.get("run_id") == slot.get("run_id"):
                            est["items"].pop(item_id, None)
                        self._release_worker(item_id)
                        self._release_gen_claim(mode, item_id)
                    touched = True
            if touched:
                self._bump_epoch()
            self._save_state()
            return self.snapshot()

    @staticmethod
    def _new_run_id(mode):
        return f"{mode}-{datetime.now():%Y%m%d-%H%M%S}"

    @staticmethod
    def _config(mode):
        if mode not in EXPERIMENTS:
            raise ValueError(f"未知实验：{mode}")
        return EXPERIMENTS[mode]


    def _bump_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def _abandoned(self, epoch) -> bool:
        return epoch != self._epoch

    def _release_worker(self, item_id):
        for slot in ("worker", "worker_parallel", "worker_retrieval_b"):
            task = self.state.get(slot) or {}
            if task.get("item_id") == item_id:
                self.state[slot] = {"task": None, "item_id": None, "since": None}
        if (self.state["retrieval"].get("current_b") or {}).get("item_id") == item_id:
            self.state["retrieval"]["current_b"] = None

    def _release_claim(self, item_id):
        if item_id:
            self._claims.pop(item_id, None)

    @staticmethod
    def _normalize_channels(value, mode=None, fallback=True):

        if isinstance(value, str):
            picked = [item.strip().lower() for item in value.replace("，", ",").split(",") if item.strip()]
        elif isinstance(value, (list, tuple, set)):
            picked = [str(item).strip().lower() for item in value if str(item).strip()]
        elif value is None:
            picked = []
        else:
            raise ValueError("生图账号必须是 a / b 的数组")
        unknown = [item for item in picked if item not in IMAGE_CHANNELS]
        if unknown:
            raise ValueError("未知的生图账号：" + "、".join(unknown))
        picked = [item for item in IMAGE_CHANNELS if item in picked]
        if not picked:
            if not fallback:
                raise ValueError("至少保留一个生图账号")
            picked = list(EXPERIMENTS[mode].get("image_channels") or ["a"]) if mode in EXPERIMENTS else ["a"]
        return picked

    @staticmethod
    def _normalize_current(value):
        if isinstance(value, dict) and set(value) >= set(IMAGE_CHANNELS):
            return {cid: value.get(cid) for cid in IMAGE_CHANNELS}

        return {"a": value if isinstance(value, dict) and value else None,
                "b": None}

    def _mode_channels(self, mode):
        block = self.state["experiments"][mode].get("settings") or {}
        return self._normalize_channels(block.get("image_channels"), mode)

    def _image_channel_model(self, mode):
        return FLUX if self._run_model(mode) == FLUX else None

    def _lane_available(self, lane, mode=None) -> bool:

        if lane == "a":
            return True
        if not self._parallel_allowed():
            return False
        model = self._image_channel_model(mode) if mode else None
        return "b" in image_channel_module.enabled_ids(model)

    def _unavailable_accounts(self, mode):
        if not MODELS_BY_ID[self._run_model(mode)]["channels"] and mode != "E6":
            return []
        enabled = set(image_channel_module.enabled_ids(self._image_channel_model(mode)))
        return [cid for cid in self._mode_channels(mode) if cid not in enabled]

    def _lane_serves(self, lane, mode) -> bool:

        st = self.state["experiments"][mode]
        if st.get("status") != "running":
            return False
        if not self._lane_available(lane, mode):
            return False
        if not MODELS_BY_ID[self._run_model(mode)]["channels"] and mode != "E6":

            return lane == "a"
        selected = self._mode_channels(mode)
        if self._unavailable_accounts(mode):
            return False
        if lane in selected:
            return True
        other = "b" if lane == "a" else "a"
        return selected == [other] and not self._lane_available(other, mode)

    def _lane_binding(self, lane, mode):

        if not MODELS_BY_ID[self._run_model(mode)]["channels"] and mode != "E6":
            return None, ()
        selected = self._mode_channels(mode)
        enabled = set(image_channel_module.enabled_ids(self._image_channel_model(mode)))
        usable = [cid for cid in selected if cid in enabled]
        if not usable:

            return selected[0], tuple(selected)
        account = lane if lane in usable else usable[0]
        other = "b" if lane == "a" else "a"


        if len(usable) > 1 and not self._lane_serves(other, mode):
            key = f"{lane}:{mode}"
            turn = self._account_turn.get(key, 0)
            self._account_turn[key] = turn + 1
            account = usable[turn % len(usable)]
        return account, tuple(usable)

    def _pick_lane_item(self, lane, running):

        if not running:
            return None, None
        count = len(running)
        start = self._lane_cursor.get(lane, 0) % count
        for offset in range(count):
            index = (start + offset) % count
            mode = running[index]
            item = self._next_experiment_item(mode, lane)
            if item is not None:
                self._lane_cursor[lane] = (index + 1) % count
                return mode, item
        self._lane_cursor[lane] = start + 1
        return None, None

    def _lane_has_pending(self, running) -> bool:
        return any(self._pending_count(mode) > 0 for mode in running)

    def _release_gen_claim(self, mode, item_id):
        self._gen_claims.pop((mode, item_id), None)

    @staticmethod
    def _discard_artifact(entry):
        paths = set()
        for block in [entry, *(entry.get("versions") or [])]:
            if not isinstance(block, dict):
                continue
            for key in ("image_path", "manifest_path"):
                value = block.get(key)
                if value:
                    paths.add(value)
        for value in paths:
            try:
                Path(value).unlink(missing_ok=True)
            except OSError:
                pass

    def _ensure_worker(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="kg2-ablation", daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            worked = False
            try:
                worked = self._tick()
            except Exception:
                pass
            if not worked:
                self._stop.wait(2.0)

    def _tick(self):
        started_parallel = self._dispatch_parallel()
        self._dispatch_retrieval_b()
        task = None
        label_item = None
        with self.lock:
            retrieval_running = self.state["retrieval"]["status"] == "running"

            running = [mode for mode in MODES if self._lane_serves("a", mode)]
            if not retrieval_running and not running:
                return started_parallel
            self._turn += 1
            prefer_retrieval = retrieval_running and (not running or self._turn % 2 == 0)
            if prefer_retrieval:
                item = self._next_retrieval_item()
                if item is not None:
                    label_item = item["id"]
                    self._claims[item["id"]] = "a"
                    self.state["worker"] = {"task": f"检索 {item['id']}", "item_id": item["id"], "since": _now()}
                    self._inflight["main"] = {"epoch": self._epoch, "label": f"检索 {item['id']}", "item_id": item["id"]}
                    self.state["retrieval"]["current"] = {
                        "item_id": item["id"], "phase": "解析提示词并检索图谱与图片证据",
                        "since": _now(), "channel": "a"}
                    self._save_state()
                    task = ("retrieval", item, self._epoch)
                else:

                    return self._maybe_complete_retrieval()
            elif running:
                mode, item = self._pick_lane_item("a", running)
                if item is None:

                    finished = False
                    waiting = None
                    for entry in running:
                        if self._pending_count(entry) == 0:
                            self.state["experiments"][entry].update(
                                status="completed", current=_empty_current(), updated_at=_now())
                            finished = True
                        elif waiting is None:
                            waiting = entry
                    if waiting:
                        phase = "等待检索完成"
                        items = self.state["experiments"][waiting].get("items") or {}
                        if any((value or {}).get("status") == "running" for value in items.values()):
                            phase = "等待另一个实例完成当前条目"
                        self.state["experiments"][waiting]["current"]["a"] = {
                            "item_id": None, "phase": phase, "since": _now()}
                    self._save_state()
                    return finished
                label_item = item["id"]
                account, pool = self._lane_binding("a", mode)
                self._gen_claims[(mode, item["id"])] = "a"
                label = _channel_label(account) if account else MODELS_BY_ID[self._run_model(mode)]["label"]
                self.state["worker"] = {"task": f"{mode} {item['id']}（{label}）",
                                        "item_id": item["id"], "since": _now()}
                self._inflight["main"] = {"epoch": self._epoch, "label": f"{mode} {item['id']}",
                                          "item_id": item["id"]}
                task = ("experiment", mode, item, self._epoch, account, pool)
            else:
                if retrieval_running:
                    return self._maybe_complete_retrieval()
                return False
        try:
            if task[0] == "retrieval":
                self._do_retrieval(task[1], task[2], "a")
            else:

                image_channel_module.bind(task[4], task[5])


                model_channels.bind(task[4], task[5])
                try:
                    self._do_experiment_item(task[1], task[2], task[3], "a")
                finally:
                    image_channel_module.unbind()
                    model_channels.unbind()
        finally:
            with self.lock:

                if label_item is None or (self.state.get("worker") or {}).get("item_id") == label_item:
                    self.state["worker"] = {"task": None, "item_id": None, "since": None}
                if (self._inflight.get("main") or {}).get("item_id") == label_item:
                    self._inflight["main"] = None
                self._release_claim(label_item)
                if task[0] == "experiment":
                    self._release_gen_claim(task[1], label_item)
                self._save_state()
        return True


    @staticmethod
    def _dual_retrieval_allowed() -> bool:
        flag = str(os.environ.get("OPERA_KG2_RETRIEVAL_DUAL", "1")).strip().lower()
        if flag in {"0", "off", "false", "no"}:
            return False
        return "b" in model_channels.enabled_ids()

    def _retrieval_b_busy(self) -> bool:
        return bool(self._retrieval_b_thread and self._retrieval_b_thread.is_alive())

    def _retrieval_b_ready(self) -> bool:
        if not self._dual_retrieval_allowed():
            return False
        try:
            model_channels.ensure()
        except Exception:
            return False
        return model_channels.healthy("b") is True

    def _dispatch_retrieval_b(self) -> bool:
        if not self._retrieval_b_ready() or self._retrieval_b_busy():
            return False
        with self.lock:
            if self.state["retrieval"]["status"] != "running":
                return False
        self._retrieval_b_thread = threading.Thread(target=self._retrieval_loop_b,
                                                   name="kg2-ablation-retrieval-b", daemon=True)
        self._retrieval_b_thread.start()
        return True

    def _retrieval_loop_b(self):
        try:
            while not self._stop.is_set():
                if not self._retrieval_b_ready():
                    return
                with self.lock:
                    if self.state["retrieval"]["status"] != "running":
                        return
                    item = self._next_retrieval_item()
                    if item is None:
                        self._maybe_complete_retrieval()
                        return
                    epoch = self._epoch
                    self._claims[item["id"]] = "b"
                    self.state["retrieval"]["current_b"] = {
                        "item_id": item["id"], "phase": "解析提示词并检索图谱与图片证据",
                        "since": _now(), "channel": "b"}
                    self.state["worker_retrieval_b"] = {"task": f"检索 {item['id']}",
                                                        "item_id": item["id"], "since": _now()}
                    self._inflight["retrieval_b"] = {"epoch": epoch, "label": f"检索 {item['id']}",
                                                     "item_id": item["id"]}
                    self._save_state()
                try:
                    self._do_retrieval(item, epoch, "b")
                except Exception:
                    pass
                finally:
                    with self.lock:
                        self._release_claim(item["id"])
                        current = self.state["retrieval"].get("current_b") or {}
                        if current.get("item_id") == item["id"]:
                            self.state["retrieval"]["current_b"] = None
                        task = self.state.get("worker_retrieval_b") or {}
                        if task.get("item_id") == item["id"]:
                            self.state["worker_retrieval_b"] = {"task": None, "item_id": None, "since": None}
                        if (self._inflight.get("retrieval_b") or {}).get("item_id") == item["id"]:
                            self._inflight["retrieval_b"] = None
                        self._save_state()
        finally:
            with self.lock:
                self.state["retrieval"]["current_b"] = None
                self.state["worker_retrieval_b"] = {"task": None, "item_id": None, "since": None}
                self._inflight["retrieval_b"] = None
                self._save_state()

    def _dispatch_parallel(self) -> bool:
        if self._parallel_busy() or self._retrieval_b_busy():
            return False
        with self.lock:
            ready = any(self._lane_serves("b", mode) for mode in MODES)
        if not ready:
            return False
        self._parallel_thread = threading.Thread(target=self._parallel_loop,
                                                 name="kg2-ablation-parallel", daemon=True)
        self._parallel_thread.start()
        return True

    def _parallel_loop(self):

        idle_rounds = 0
        try:
            while not self._stop.is_set():
                wait_seconds = 0.0
                with self.lock:
                    serving = [mode for mode in MODES if self._lane_serves("b", mode)]
                    mode, task = self._pick_lane_item("b", serving)
                    if mode is None:

                        return
                    if task is None:

                        for entry in serving:
                            if self._pending_count(entry) == 0:
                                self.state["experiments"][entry].update(
                                    status="completed", current=_empty_current(), updated_at=_now())
                        self._save_state()
                        idle_rounds += 1
                        if idle_rounds > PARALLEL_IDLE_ROUNDS:
                            return

                        wait_seconds = PARALLEL_IDLE_INTERVAL
                    else:
                        idle_rounds = 0
                        epoch = self._epoch
                        account, pool = self._lane_binding("b", mode)
                        self._parallel_mode = mode
                        self._gen_claims[(mode, task["id"])] = "b"
                        self.state["worker_parallel"] = {"task": f"{mode} {task['id']}（{_channel_label(account)}）",
                                                         "item_id": task["id"], "since": _now()}
                        self._inflight["parallel"] = {"epoch": epoch, "label": f"{mode} {task['id']}",
                                                      "item_id": task["id"]}
                        self._save_state()
                if wait_seconds:

                    self._stop.wait(wait_seconds)
                    continue
                try:
                    image_channel_module.bind(account, pool)
                    model_channels.bind(account, pool)
                    try:
                        self._do_experiment_item(mode, task, epoch, "b")
                    finally:
                        image_channel_module.unbind()
                        model_channels.unbind()
                except Exception:
                    pass
                finally:
                    with self.lock:
                        if (self._inflight.get("parallel") or {}).get("item_id") == task["id"]:
                            self._inflight["parallel"] = None
                        self._release_gen_claim(mode, task["id"])
        finally:
            with self.lock:
                self._parallel_mode = None
                self._inflight["parallel"] = None
                self.state["worker_parallel"] = {"task": None, "item_id": None, "since": None}
                self._save_state()

    def _next_retrieval_item(self):

        attempted = self.state["retrieval"].get("attempted") or {}
        for item in (self.dataset or {}).get("items") or []:
            if self._retrieval_state(item) == "done":
                continue
            if item["id"] in self._claims:
                continue
            if item["id"] in attempted:
                continue
            return item
        return None

    def _maybe_complete_retrieval(self):
        if self._next_retrieval_item() is not None:
            return False
        self.state["retrieval"].update(status="completed", current=None, current_b=None, updated_at=_now())
        self._save_state()
        return True

    def _next_experiment_item(self, mode, lane="a"):

        if self.dataset is None:
            return None
        st = self.state["experiments"][mode]
        need_retrieval = mode != "E6" and EXPERIMENTS[mode]["retrieval"]
        for item in self.dataset["items"]:
            entry = st["items"].get(item["id"]) or {}
            if entry.get("status") in {"done", "failed"}:
                continue
            if need_retrieval and self._retrieval_state(item) != "done":
                continue
            holder = self._gen_claims.get((mode, item["id"]))
            if holder is not None and holder != lane:
                continue
            return item
        return None


    def _do_retrieval(self, item, epoch=None, cid="a"):
        with self.lock:

            if self._abandoned(epoch):
                return
        slot = "current" if cid == "a" else "current_b"
        mode = settings.RETRIEVAL.get("default_mode", "grounded")
        started = time.monotonic()
        prompt = self._prompt_of(item)
        payload, error = None, None

        model_channels.bind(cid)
        try:
            output = self.flow.execute(prompt, mode, options=settings.flow_options())
            payload = output.get("search_result") or {}
        except Exception as exc:
            error = exc
        finally:
            model_channels.unbind()
        elapsed = time.monotonic() - started
        with self.lock:
            if self._abandoned(epoch):

                return
            st = self.state["retrieval"]
            attempted = st.setdefault("attempted", {})
            previous = (item.get("ablation") or {}).get("retrieval") or {}
            if payload is not None:
                try:
                    self._store_retrieval(item, payload, mode, elapsed, prompt)
                except (OSError, ValueError) as exc:
                    error = exc
                else:
                    self.state["retrieval"]["done"] = self._count_retrieved()
            if error is not None:
                self._mark_retrieval_failed(item, error, elapsed, cid)
                st["failed"] = self._count_failed()
                st["last_error"] = f"{item['id']}: {error}"[:300]

            attempts = int(previous.get("attempts") or 0) + 1
            attempted[item["id"]] = attempts
            st[slot] = None
            st["updated_at"] = _now()
            self._save_state()

    def _mark_retrieval_failed(self, item, error, elapsed, cid="a"):
        item.setdefault("ablation", {})["retrieval"] = {
            "status": "failed", "error": str(error)[:500], "elapsed_seconds": round(elapsed, 1),
        }

    def _restore_retrieval(self):
        if not self.dataset:
            return
        for item in self.dataset["items"]:
            prompt = self._prompt_of(item)
            result = self.retrieval_store.load(self.dataset["source_path"], item["id"], prompt)
            if result:
                self._store_retrieval(item, result, None, None, prompt, persist=False)
        if self._count_retrieved() == len(self.dataset["items"]):
            self.state["retrieval"]["status"] = "completed"

    def _store_retrieval(self, item, search_result, mode, elapsed, prompt=None, *, persist=True):
        analysis = search_result.get("analysis") or {}
        bundle = search_result.get("reference_bundle") or {}
        prompt = prompt or self._prompt_of(item)
        if persist:
            saved = self.retrieval_store.save(self.dataset["source_path"], item["id"], prompt, analysis, bundle)
            bundle = {**bundle, "references": saved["reference_bundle"]["references"]}
        self.flow.bundle_store.save(prompt, bundle)
        references = bundle.get("references") or []
        elapsed = round(elapsed, 1) if elapsed is not None else None
        kept = ("order", "purpose", "path", "source_path", "source_image", "image_hash", "use_for", "feature_regions", "ignore",
                "matched_requirements", "missing_requirements", "evidence_level", "preparation",
                "identity_bbox", "reference_scope", "relaxation_path", "conflicts")
        record = {
            "item_id": item["id"], "prompt": prompt, "mode": mode,
            "analysis": analysis,
            "bundle": {key: value for key, value in bundle.items() if key != "references"},
            "references": [{key: ref.get(key) for key in kept if key in ref} for ref in references],
            "retrieved_at": _now() if persist else None, "elapsed_seconds": elapsed,
        }
        self.records[item["id"]] = record

        crop_bundle_id = bundle.get("bundle_id")
        full_bundle_id = self._derive_full_bundle(prompt, bundle) if references else None
        crop_refs, full_refs = self._compact_references(references)
        previous = (item.get("ablation") or {}).get("retrieval") or {}
        item["ablation"] = {
            "retrieval": {
                "status": "done", "at": _now() if persist else None, "mode": mode, "elapsed_seconds": elapsed,
                "bundle_id": crop_bundle_id, "grounding_status": bundle.get("grounding_status"),
                "reference_count": len(references),
                "coverage": {"requested": (bundle.get("coverage") or {}).get("requested"),
                             "covered": len((bundle.get("coverage") or {}).get("covered") or []),
                             "missing": len((bundle.get("coverage") or {}).get("missing") or [])},
                "rejected_candidates": len(bundle.get("rejected_candidates") or []),
                "generation_note": bundle.get("generation_note"),
                "identity": {key: analysis.get(key) for key in
                             ("character", "opera", "role_category", "role_subtype", "gender", "age_group",
                              "body_type", "effective_prompt")},
            },
            "E1": {"status": "not_applicable", "scope": "none", "bundle_id": None, "reference_count": 0,
                   "references": [], "note": "实验一不做检索，不使用任何参考图"},
        }
        for mode_id in ("E2", "E3", "E4", "E5", "E6"):
            use_crop = EXPERIMENTS[mode_id]["crop"]
            item["ablation"][mode_id] = {
                "scope": "crop" if use_crop else "full",
                "bundle_id": crop_bundle_id if use_crop else full_bundle_id,
                "reference_count": len(references),
                "annotations": EXPERIMENTS[mode_id]["annotations"],
                "references": crop_refs if use_crop else full_refs,
            }

    def _derive_full_bundle(self, prompt, bundle):

        references = []
        for ref in bundle.get("references") or []:
            source = ref.get("source_image") or ref.get("source_path") or ref.get("path")
            path = self.dataset_root / source
            if not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            references.append({**ref, "crop_path": ref.get("path"), "evidence_path": ref.get("source_path"),
                               "path": source, "image_hash": digest, "reference_scope": "full", "regions": [],
                               "preparation": {"method": "full_image", "source_image": source,
                                               "note": "消融：跳过视觉区域切割，直接发送整幅剧目原图"}})
        derived = {key: value for key, value in bundle.items() if key not in {"bundle_id", "references"}}
        derived.update({
            "version": "reference-pack-v2", "references": references, "reference_count": len(references),
            "derived_from": bundle.get("bundle_id"), "crop_enabled": False,
            "generation_note": ((bundle.get("generation_note") or "")
                                + "本次参考图为整幅剧目原图，未提供视觉区域切割。"),
        })
        (getattr(self.flow, "bundle_store", None) or BundleStore(memory=True)).save(prompt, derived)
        return derived.get("bundle_id")

    @staticmethod
    def _compact_references(references):
        crop = [{"order": ref.get("order"), "purpose": ref.get("purpose"), "scope": "crop",
                 "path": ref.get("path"),
                 "source_image": ref.get("source_image") or ref.get("source_path"),
                 "use_for": ref.get("use_for") or [], "feature_regions": ref.get("feature_regions") or ref.get("use_for") or [],
                 "ignore": ref.get("ignore") or []}
                for ref in references]
        full = [{"order": ref.get("order"), "purpose": ref.get("purpose"), "scope": "full",
                 "path": ref.get("source_image") or ref.get("source_path") or ref.get("path"),
                 "source_image": ref.get("source_image"),
                 "crop_path": ref.get("path"),
                 "evidence_path": ref.get("source_path"),
                 "use_for": ref.get("use_for") or [], "feature_regions": ref.get("feature_regions") or ref.get("use_for") or [],
                 "ignore": ref.get("ignore") or []}
                for ref in references]
        return crop, full

    def refresh_derived(self):
        updated = 0
        with self.lock:
            for item in (self.dataset or {}).get("items") or []:
                if self._retrieval_state(item) != "done":
                    continue
                try:
                    record = self._record(item["id"])
                except ValueError:
                    continue
                references = record.get("references") or []
                bundle = {**record.get("bundle", {}), "references": references}
                crop_id = (item.get("ablation") or {}).get("retrieval", {}).get("bundle_id") or bundle.get("bundle_id")
                full_id = self._derive_full_bundle(self._prompt_of(item), bundle) if references else None
                crop_refs, full_refs = self._compact_references(references)
                for mode in ("E2", "E3", "E4", "E5", "E6"):
                    use_crop = EXPERIMENTS[mode]["crop"]
                    item["ablation"][mode] = {
                        "scope": "crop" if use_crop else "full",
                        "bundle_id": crop_id if use_crop else full_id,
                        "reference_count": len(references),
                        "annotations": EXPERIMENTS[mode]["annotations"],
                        "references": crop_refs if use_crop else full_refs,
                    }
                updated += 1
            self._save_state()
        return updated


    def _record(self, item_id):
        try:
            return self.records[item_id]
        except KeyError as error:
            raise ValueError(f"{item_id} 尚未完成检索") from error

    def _search_result(self, mode, item):
        if not EXPERIMENTS[mode]["retrieval"]:
            return {}
        block = (item.get("ablation") or {}).get(mode) or {}
        record = self._record(item["id"])

        analysis = dict(record.get("analysis") or {})
        analysis.pop("effective_prompt", None)
        search_result = {"analysis": analysis}
        if block.get("bundle_id"):
            search_result["reference_bundle"] = {"version": "reference-pack-v2",
                                                 "bundle_id": block["bundle_id"]}
        return search_result

    def _do_experiment_item(self, mode, item, epoch=None, lane="a"):
        cfg = EXPERIMENTS[mode]
        st = self.state["experiments"][mode]
        phase = "纯文本生成三视图" if mode == "E1" else (
            "读取实验五首图，评价并按结论定向再生成" if cfg["review"] else "生成三视图")
        with self.lock:
            if self._abandoned(epoch):
                return
            run_id = st["run_id"]
            image_model = self._run_model(mode)
            st["current"][lane] = {"item_id": item["id"], "phase": phase, "run_id": run_id,
                                   "since": _now(), "lane": lane, "generation_model": model_info(image_model)}
            st["items"][item["id"]] = {"status": "running", "run_id": run_id, "started_at": _now()}
            self._save_state()
        started = time.monotonic()
        entry, error = None, None
        work = TemporaryDirectory(dir=self.runtime, prefix="images-")
        subdir = work.name

        prompt = self._prompt_of(item)
        try:
            search_result = {} if mode == "E6" else self._search_result(mode, item)
            entry = self._generate(mode, item, search_result, subdir, epoch, lane,
                                   prompt=prompt, image_model=image_model)
        except Exception as exc:
            error = exc
        elapsed = time.monotonic() - started
        with self.lock:
            if self._abandoned(epoch):


                work.cleanup()
                leftover = st["items"].get(item["id"]) or {}
                if leftover.get("status") == "running" and leftover.get("run_id") == run_id:
                    st["items"].pop(item["id"], None)
                if (st["current"].get(lane) or {}).get("item_id") == item["id"]:
                    st["current"][lane] = None
                st["updated_at"] = _now()
                self._save_state()
                return
            if entry is not None:
                try:
                    entry.update(run_id=run_id, prompt=prompt, finished_at=_now(), seconds=round(elapsed, 1))
                    self._export_images(mode, item["id"], entry)
                    if mode == "E6":
                        path = self._review_path(mode, item["id"])
                        _write_json(path, self._review_result(entry))
                    entry = self.batches.entry(self._target_batch(), mode, item["id"])
                except Exception as exc:
                    error, entry = exc, None
            work.cleanup()
            if entry is not None:
                entry["seconds"] = round(elapsed, 1)
                st["items"][item["id"]] = entry
                st["failure_streak"] = 0
            else:
                st["items"][item["id"]] = {"item_id": item["id"], "status": "failed", "run_id": run_id,
                                           "finished_at": _now(), "seconds": round(elapsed, 1),
                                           "generation_model": model_info(image_model),
                                           "error": f"{type(error).__name__}: {error}"[:600]}
                st["failure_streak"] = int(st.get("failure_streak") or 0) + 1
                st["last_error"] = f"{item['id']}: {error}"[:300]
                if st["failure_streak"] >= CONSECUTIVE_FAILURE_LIMIT:
                    st["status"] = "paused"
            if (st["current"].get(lane) or {}).get("item_id") == item["id"]:
                st["current"][lane] = None
            st["updated_at"] = _now()
            self._save_state()

    def _progress(self, mode, note, epoch=None, lane="a"):
        with self.lock:
            st = self.state["experiments"][mode]
            current = (st.get("current") or {}).get(lane) or {}

            if self._abandoned(epoch) or st.get("status") != "running" or not current.get("item_id"):
                return
            current = dict(current)

            current.update({"phase": str(note)[:180], "phase_since": _now()})
            st["current"][lane] = current
            self._save_state()

    def _export_images(self, mode, item_id, entry):
        batch = self._target_batch()
        if batch.get("directory"):
            self.batches.export(batch, mode, item_id, entry)

    def _e5_result(self, item, subdir):
        try:
            source = self.state["experiments"]["E5"]["items"][item["id"]]
        except KeyError as error:
            raise ValueError(f"{item['id']} 尚未完成实验五") from error
        return {"image_path": source["image_path"], "references": [],
                "generation_model": source.get("generation_model")}, source

    def _generate(self, mode, item, search_result, subdir, epoch=None, lane="a", prompt=None,
                  image_model=None):
        cfg = EXPERIMENTS[mode]
        prompt = prompt or self._prompt_of(item)
        image_model = image_model or self._run_model(mode)
        base = {}
        settings_block = dict(self.state["experiments"][mode].get("settings") or default_settings(mode))
        groups = list(normalize_groups(settings_block.get("fields")))
        limit = parse_limit(settings_block.get("reference_limit"))
        bundle_prompt = self._retrieval_prompt(item["id"]) if cfg["retrieval"] and mode != "E6" else None
        if bundle_prompt and bundle_prompt.strip() == prompt.strip():
            bundle_prompt = None
        if mode == "E6":
            result, source = self._e5_result(item, subdir)
            base = {"base_mode": "E5", "base_run_id": source.get("run_id")}
            record = getattr(self, "records", {}).get(item["id"], {})
            analysis = record.get("analysis") or {}
            from visual_contract import requirements_from_prompt
            if not analysis and not requirements_from_prompt(prompt, {}):
                from query_spec import parse_requirements
                analysis = parse_requirements(prompt, persist=False)
            search_result = {"analysis": analysis}
        else:
            result = gen_photo(prompt, search_result, output_subdir=subdir,
                               annotations_enabled=bool(cfg["annotations"]),
                               identity_constraints_enabled=mode not in {"E2", "E3", "E4", "E5"},
                               field_groups=groups, reference_limit=limit,
                               reference_seed=f"{item['id']}|{mode}",
                               bundle_prompt=bundle_prompt, persist_manifest=False,
                               bundle_store=getattr(self.flow, "bundle_store", None),
                               image_model=image_model)
        provenance = result.get("generation_model")
        entry = {
            "image_path": result["image_path"],
            "generation_model": provenance,
            "references": len(result.get("references") or []),
            "versions": [{"image_path": result["image_path"], "stage": "initial",
                          "generation_model": provenance, **base}],
        }
        if not cfg["review"]:
            return entry

        def progress(note):
            self._progress(mode, note, epoch, lane)

        return self._review_entry(mode, item, search_result, result, entry, progress, subdir, epoch, prompt,
                                  image_model=image_model)

    @staticmethod
    def _eval_brief(evaluation):
        def details(status):
            fields = ("id", "label", "status", "observed", "advice", "source", "reference_index", "actionable",
                      "attribute", "grounded", "verified", "review_rejected_reason")
            return [{key: check.get(key) for key in fields}
                    for check in (evaluation.get("checks") or [])
                    if check.get("status") == status]

        return {"status": evaluation.get("status"), "counts": evaluation.get("counts"),
                "policy": evaluation.get("policy"),
                "evaluated_image_hash": evaluation.get("evaluated_image_hash"),
                "summary": evaluation.get("summary"),
                "issues": details("conflict"), "uncertain": details("unknown"),
                "checks": [{key: check[key] for key in ("id", "label", "status", "observed", "advice") if key in check}
                           for check in evaluation.get("checks", [])]}

    @staticmethod
    def _actionable_issues(evaluation):
        return [check for check in (evaluation.get("checks") or [])
                if check.get("status") == "conflict" and check.get("actionable")]

    @staticmethod
    def _review_result(entry):
        def outcome(evaluation):
            return {
                "summary": evaluation.get("summary"),
                "counts": evaluation.get("counts"),
                "checks": [{key: check[key] for key in ("id", "label", "status", "observed", "advice")
                            if key in check} for check in evaluation.get("checks", [])],
            }

        versions = entry["versions"]
        selected = 0
        rounds = []
        for version in versions[1:]:
            judgment = version["quality_guard"]
            rounds.append({
                "round": version["round"], "accepted": version["accepted"],
                "generation_model": version.get("generation_model"),
                "image_sha256": version["evaluation"].get("evaluated_image_hash"),
                "evaluation": outcome(version["evaluation"]),
                "issue_ids": version["issue_ids"], "reasons": judgment.get("reasons", []),
                "improved_ids": judgment.get("improved_ids", []),
                "regressed_ids": judgment.get("regressed_ids", []),
            })
            if version["accepted"]:
                selected = version["round"]
        initial = versions[0]["evaluation"]
        return {
            "initial": {"image_sha256": initial["evaluated_image_hash"], "evaluation": outcome(initial),
                        "generation_model": versions[0].get("generation_model")},
            "rounds": rounds,
            "selected_round": selected,
            "final_image_sha256": hashlib.sha256(Path(entry["image_path"]).read_bytes()).hexdigest(),
            "conclusion": entry["revision"]["stopped_reason"],
        }

    def _review_entry(self, mode, item, search_result, result, entry, progress, subdir, epoch=None, prompt=None,
                      image_model=None):
        if not prompt:
            resolver = getattr(self, "_prompt_of", None)
            prompt = (resolver(item) if callable(resolver)
                      else (item.get("prompt") if isinstance(item, dict) else "")) or ""
        with self.lock:
            rounds = max(0, int(self.state["experiments"][mode].get("review_rounds") or 0))
            review_prompt = getattr(self, "e6_review_prompt", DEFAULT_E6_REVIEW_PROMPT)
        revision = {"policy": "strict-improvement-v1", "rounds_allowed": rounds,
                    "rounds_used": 0, "accepted_rounds": 0, "attempted": False,
                    "issue_count": None, "rounds": [], "stopped_reason": None,
                    "final_evaluation": None, "final_issue_count": None}
        entry["revision"] = revision
        entry["selection_policy"] = "strict-improvement-v1"
        evaluation = evaluate(prompt, result, search_result, progress, strict=True, review_prompt=review_prompt)
        initial_brief = self._eval_brief(evaluation)
        entry["versions"][0].update(evaluation=initial_brief, accepted=True)
        entry["evaluation"] = {**initial_brief, "elapsed_seconds": evaluation.get("elapsed_seconds")}
        entry.update(image_path=result["image_path"], manifest_path=result.get("manifest_path"))
        current, current_evaluation = result, evaluation
        issues = self._actionable_issues(evaluation)
        revision.update(issue_count=len(issues), final_issue_count=len(issues), final_evaluation=initial_brief)
        if rounds <= 0:
            revision["stopped_reason"] = "允许再生成次数为 0，已完成首图评价并保留首图"
            return entry
        if not issues:
            revision["stopped_reason"] = "无已复核的明确可修复不足，保留首图；无法判断项不作通过结论"
            return entry
        attempted = set()
        for index in range(1, rounds + 1):
            if self._abandoned(epoch):
                revision["stopped_reason"] = "被强制停止，保留此前验收通过的图片"
                break
            available = [check for check in issues if check["id"] not in attempted]
            if not available:
                revision["stopped_reason"] = "本轮明确问题已尝试，未确认进一步提升，保留已验收图片"
                break
            priority = {"view-anatomy": 0, "view-composition": 1, "view-consistency": 2}
            selected = sorted(available, key=lambda c: priority.get(c["id"],
                              {"beard_type": 3, "makeup_type": 4, "body_type": 6}.get(c.get("attribute"), 5)))[:1]
            issue_ids = [check["id"] for check in selected]
            attempted.update(issue_ids)
            progress(f"第 {index}/{rounds} 轮：局部修复 1 项已复核不足，完成后必须验收")
            revised = revise(prompt, {**current, "evaluation": current_evaluation,
                                      "search_result": search_result}, issue_ids, progress=progress,
                             output_directory=Path(subdir), persist_manifest=False, image_model=image_model)
            revised = self._archive_revision(revised, subdir, index)
            version = {"stage": "revision", "round": index, "accepted": False,
                       "image_path": revised["image_path"], "manifest_path": revised.get("manifest_path"),
                       "generation_model": revised.get("generation_model"),
                       "issue_ids": issue_ids, "created_at": _now()}
            entry["versions"].append(version)
            revision.update(attempted=True, rounds_used=index)
            round_record = {"round": index, "issue_count": len(selected), "issue_ids": issue_ids,
                            "image_path": revised["image_path"], "accepted": False}
            revision["rounds"].append(round_record)
            if self._abandoned(epoch):
                version["evaluation"] = {"status": "interrupted", "summary": "候选未完成验收，不采用"}
                revision["stopped_reason"] = "被强制停止，未验收候选不采用"
                break
            candidate_evaluation = None
            try:
                candidate_evaluation = evaluate(prompt, revised, search_result, progress, strict=True, review_prompt=review_prompt)
                version["evaluation"] = self._eval_brief(candidate_evaluation)
                judgment = compare_revision(prompt, current, revised, current_evaluation,
                                            candidate_evaluation, issue_ids, progress, review_prompt=review_prompt)
            except Exception as error:
                raise RuntimeError(f"第 {index} 轮候选图未完成验收：{error}") from error
            accepted = judgment.get("accepted") is True and not self._abandoned(epoch)
            if not accepted:
                judgment["accepted"] = False
            version.update(accepted=accepted, quality_guard=judgment)
            round_record.update(accepted=accepted, quality_guard=judgment,
                                counts=(version.get("evaluation") or {}).get("counts"),
                                summary=(version.get("evaluation") or {}).get("summary"))
            if accepted:
                current, current_evaluation = revised, candidate_evaluation
                entry.update(image_path=current["image_path"], manifest_path=current.get("manifest_path"),
                             generation_model=current.get("generation_model"))
                revision["accepted_rounds"] += 1
                issues = self._actionable_issues(current_evaluation)
                revision.update(final_evaluation=self._eval_brief(current_evaluation), final_issue_count=len(issues))
                progress("候选明确提升且无退步，已采用本轮图片")
            else:
                progress("候选未通过保优验收，保留上一张已验收图片")
            if not issues:
                revision["stopped_reason"] = "已采用通过保优验收的候选，无已复核不足"
                break
        if not revision["stopped_reason"]:
            revision["stopped_reason"] = "达到最大尝试次数，保留最后一张通过保优验收的图片"
        entry["selection_policy"] = "strict-improvement-v1"
        return entry

    def _archive_revision(self, revised, subdir, round_index=None):
        source = Path(revised["image_path"])
        target_dir = self.generated / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        tag = f"_r{round_index}" if round_index else "_revision"
        target = target_dir / f"{source.stem}{tag}{source.suffix}"
        if source.is_file() and source != target:
            shutil.move(source, target)
            revised = {**revised, "image_path": str(target)}
        manifest = revised.get("manifest_path")
        if manifest and Path(manifest).is_file():
            target_manifest = target_dir / f"{target.stem}.json"
            shutil.copy2(manifest, target_manifest)
            revised = {**revised, "manifest_path": str(target_manifest)}
        return revised

    @staticmethod
    def _version_time(version):
        stamp = str(version.get("created_at") or "").strip()
        manifest = version.get("manifest_path")
        if not stamp and manifest:
            try:
                payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
                stamp = str(payload.get("created_at") or "").strip()
            except (OSError, TypeError, ValueError):
                stamp = ""
        if stamp:
            try:
                parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
                return parsed.timestamp(), stamp
            except ValueError:
                pass
        image_path = version.get("image_path")
        try:
            modified = Path(image_path).stat().st_mtime if image_path else None
        except OSError:
            modified = None
        if modified is None:
            return None, None
        return modified, datetime.fromtimestamp(modified).astimezone().isoformat(timespec="seconds")

    @classmethod
    def _normalize_versions(cls, entry, recover_current=True):
        before = json.dumps({"versions": entry.get("versions") or [],
            "image_path": entry.get("image_path"),
            "manifest_path": entry.get("manifest_path"),
        }, ensure_ascii=False, sort_keys=True, default=str)
        versions = [dict(version) for version in (entry.get("versions") or []) if isinstance(version, dict)]

        def path_key(path):
            if not path:
                return ""
            try:
                return os.path.normcase(str(Path(path).resolve()))
            except OSError:
                return os.path.normcase(str(path))

        seen = set()
        unique = []
        for version in versions:
            key = path_key(version.get("image_path"))
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(version)
        versions = unique
        current_path = entry.get("image_path")
        current_key = path_key(current_path)
        if recover_current and current_key and current_key not in seen:
            versions.append({
                "stage": "manual_edit" if "/manual/" in str(current_path).replace("\\", "/") else "revision",
                "image_path": current_path,
                "manifest_path": entry.get("manifest_path"),
                "recovered": True,
            })

        timed = []
        for index, version in enumerate(versions):
            timestamp, created_at = cls._version_time(version)
            if created_at and not version.get("created_at"):
                version["created_at"] = created_at
            timed.append((timestamp, index, version))
        if timed and all(row[0] is not None for row in timed):


            timed.sort(key=lambda row: (int(row[0]), row[1]))
            versions = [row[2] for row in timed]

        for index, version in enumerate(versions):
            if index == 0:
                version["stage"] = "initial"
                version.pop("round", None)
            else:
                if version.get("stage") == "initial":
                    version["stage"] = "revision"
                version["round"] = index
        entry["versions"] = versions
        if not versions:
            entry.pop("image_path", None)
            entry.pop("manifest_path", None)
            entry.pop("evaluation", None)
            after = json.dumps({
                "versions": [], "image_path": entry.get("image_path"),
                "manifest_path": entry.get("manifest_path"),
            }, ensure_ascii=False, sort_keys=True, default=str)
            return before != after
        latest = next((version for version in reversed(versions) if version.get("accepted") is not False), versions[0])
        entry["image_path"] = latest.get("image_path")
        entry["manifest_path"] = latest.get("manifest_path")
        if versions[0].get("evaluation"):
            entry["evaluation"] = versions[0]["evaluation"]
        revision = entry.get("revision")
        if isinstance(revision, dict):
            automatic = [version for version in versions[1:] if version.get("stage") == "revision"]
            revision["rounds_used"] = len(automatic)
            revision["rounds"] = [{
                "round": version.get("round"),
                "issue_count": len(version.get("issue_ids") or []),
                "issue_ids": version.get("issue_ids") or [],
                "image_path": version.get("image_path"),
                "counts": (version.get("evaluation") or {}).get("counts"),
                "summary": (version.get("evaluation") or {}).get("summary"),
                "evaluation_skipped": (version.get("evaluation") or {}).get("status") == "skipped",
            } for version in automatic]
            if revision.get("policy") == "strict-improvement-v1":
                revision["accepted_rounds"] = sum(version.get("accepted") is True for version in automatic)
                for row, version in zip(revision["rounds"], automatic):
                    row.update(accepted=version.get("accepted"), quality_guard=version.get("quality_guard"))
            latest_evaluation = latest.get("evaluation")
            revision["final_evaluation"] = latest_evaluation
            counts = (latest_evaluation or {}).get("counts") or {}
            revision["final_issue_count"] = counts.get("conflict")
        after = json.dumps({
            "versions": entry.get("versions") or [],
            "image_path": entry.get("image_path"),
            "manifest_path": entry.get("manifest_path"),
        }, ensure_ascii=False, sort_keys=True, default=str)
        return before != after

    def delete_version(self, mode, item_id, version_index):
        if mode != "E6":
            raise ValueError("仅实验六支持手动管理生成版本")
        with self.lock:
            entry = (self.state["experiments"][mode].get("items") or {}).get(item_id)
            if not entry or entry.get("status") != "done":
                raise ValueError("该条目尚无可管理的生成结果")
            edit = entry.get("manual_edit") or {}
            if edit.get("status") in {"queued", "running", "submitted"}:
                raise ValueError("手动修改正在进行，完成后再删除版本")
            versions = list(entry.get("versions") or [])
            try:
                index = int(version_index)
            except (TypeError, ValueError) as error:
                raise ValueError("版本序号无效") from error
            if not 0 <= index < len(versions):
                raise ValueError("待删除版本不存在")
            if len(versions) <= 1:
                raise ValueError("至少保留一轮生成结果")
            if all(version.get("accepted") is False for offset, version in enumerate(versions) if offset != index):
                raise ValueError("至少保留一张已验收图片，不能只留下未采用候选")
            removed = versions.pop(index)
            latest = next(version for version in reversed(versions) if version.get("accepted") is not False)
            self._export_images(mode, item_id, {**entry, "image_path": latest["image_path"],
                                               "generation_model": latest.get("generation_model"),
                                               "versions": versions})
            self.state["experiments"][mode]["items"][item_id] = self.batches.entry(self._target_batch(), mode, item_id)
            self._save_state()
            return {"removed": {"index": index, "image_path": removed.get("image_path")},
                    "remaining": len(versions)}

    def _manual_uploads(self, work, uploads):
        if len(uploads or []) > 4:
            raise ValueError("上传参考图最多 4 张")
        if not uploads:
            return []
        from io import BytesIO
        from PIL import Image
        target_dir = Path(work) / "references"
        target_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, payload in enumerate(uploads, 1):
            if not payload or len(payload) > 20 * 1024 * 1024:
                raise ValueError("参考图为空或超过 20MB")
            try:
                with Image.open(BytesIO(payload)) as image:
                    image.load()
                    target = target_dir / f"upload-{index}.png"
                    image.convert("RGB").save(target, "PNG")
            except Exception as error:
                raise ValueError("上传的参考图无法解析") from error
            paths.append(str(target))
        return paths

    @staticmethod
    def _manual_instruction(prompt, reference_count):
        reference_rule = (f"图2至图{reference_count + 1}是辅助参考，只借鉴用户修改要求涉及的可见特征。"
                          if reference_count else "本次没有额外参考图，只依据图1和用户修改要求编辑。")
        return ("图1是待修改的目标图片。保留其主体、三视图排列、画布和未提及的区域。\n"
                + reference_rule + "\n只修改用户明确指定的图片内容，不重写提示词，不引入文字、标签或额外人物。\n"
                + "用户修改要求：" + prompt)

    def start_manual_edit(self, mode, item_id, source_index, prompt, reference_indices=None, uploads=None):
        if mode != "E6":
            raise ValueError("仅实验六支持手动修改")
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("请输入图片修改提示词")
        if len(prompt) > 2000:
            raise ValueError("图片修改提示词不能超过 2000 字")
        reference_indices = list(reference_indices or [])
        if len(reference_indices) > 4:
            raise ValueError("同条目快捷参考图最多选择 4 张")
        with self.lock:
            entry = (self.state["experiments"][mode].get("items") or {}).get(item_id)
            if not entry or entry.get("status") != "done":
                raise ValueError("该条目尚无可修改的生成结果")
            versions = entry.get("versions") or []
            try:
                source_index = int(source_index)
                reference_indices = [int(value) for value in reference_indices]
            except (TypeError, ValueError) as error:
                raise ValueError("版本序号无效") from error
            if not 0 <= source_index < len(versions):
                raise ValueError("待修改版本不存在")
            if len(reference_indices) != len(set(reference_indices)) or source_index in reference_indices:
                raise ValueError("参考版本不能重复或与待修改版本相同")
            if any(not 0 <= value < len(versions) for value in reference_indices):
                raise ValueError("快捷参考版本不存在")
            active = entry.get("manual_edit") or {}
            if active.get("status") in {"queued", "running", "submitted"}:
                raise ValueError("该条目已有手动修改任务正在进行")
            job_id = uuid4().hex
            image_model = self._selected_model(mode)
            if 1 + len(reference_indices) + len(uploads or []) > MODELS_BY_ID[image_model]["max_references"]:
                raise ValueError(f"{MODELS_BY_ID[image_model]['label']} 的图片输入数量超限（含底图）")
            work = TemporaryDirectory(dir=self.runtime, prefix="images-")
            try:
                upload_paths = self._manual_uploads(work.name, list(uploads or []))
            except BaseException:
                work.cleanup()
                raise
            job = {"id": job_id, "status": "queued", "source_index": source_index,
                   "reference_indices": reference_indices, "upload_paths": upload_paths,
                   "image_model": image_model,
                   "prompt": prompt, "created_at": _now(), "updated_at": _now(), "error": None}
            entry["manual_edit"] = job
            self._save_state()
        thread = threading.Thread(target=self._run_manual_edit, args=(mode, item_id, job_id, work),
                                  name=f"kg2-{job_id}", daemon=True)
        thread.start()
        return {"id": job_id, "status": "queued"}

    def _run_manual_edit(self, mode, item_id, job_id, work):
        try:
            with self.lock:
                entry = self.state["experiments"][mode]["items"][item_id]
                job = entry.get("manual_edit") or {}
                if job.get("id") != job_id:
                    return
                versions = entry.get("versions") or []
                source = versions[job["source_index"]]
                source_path = str(source.get("image_path") or "")
                if not self._url(source_path) or not Path(source_path).is_file():
                    raise ValueError("待修改版本图片不存在或不在生成目录")
                reference_paths = []
                for index in job.get("reference_indices") or []:
                    path = str(versions[index].get("image_path") or "")
                    if not self._url(path) or not Path(path).is_file():
                        raise ValueError("快捷参考版本图片不存在")
                    reference_paths.append(path)
                upload_root = Path(work.name).resolve() / "references"
                for path in job.get("upload_paths") or []:
                    resolved = Path(path).resolve()
                    if not resolved.is_relative_to(upload_root) or not resolved.is_file():
                        raise ValueError("上传参考图不存在")
                    reference_paths.append(str(resolved))
                prompt = job["prompt"]
                job.update(status="running", updated_at=_now())
                self._save_state()

            from io import BytesIO
            from PIL import Image
            inputs = [{"resolved_path": source_path}] + [{"resolved_path": path} for path in reference_paths]

            def submitted():
                with self.lock:
                    current = self.state["experiments"][mode]["items"][item_id].get("manual_edit") or {}
                    if current.get("id") == job_id:
                        current.update(status="submitted", updated_at=_now())
                        self._save_state()

            image_model = job["image_model"]
            image_bytes, metadata = generate_image(
                image_model, self._manual_instruction(prompt, len(reference_paths)), inputs, submitted)
            provenance = model_info(image_model, metadata)
            with Image.open(BytesIO(image_bytes)) as verified:
                verified.verify()
            image_path = Path(work.name) / 'result.png'
            image_path.write_bytes(image_bytes)
            with self.lock:
                entry = self.state["experiments"][mode]["items"][item_id]
                current = entry.get("manual_edit") or {}
                if current.get("id") != job_id:
                    return
                draft = {**entry, "image_path": str(image_path), "generation_model": provenance,
                         "versions": [*entry.get("versions", []), {"image_path": str(image_path),
                             "stage": "manual_edit", "accepted": True, "created_at": _now(),
                             "generation_model": provenance}]}
                self._export_images(mode, item_id, draft)
                self.state["experiments"][mode]["items"][item_id] = {
                    **self.batches.entry(self._target_batch(), mode, item_id),
                    "manual_edit": {"id": job_id, "status": "completed"},
                }
                self._save_state()
        except Exception as error:
            with self.lock:
                entry = (self.state["experiments"].get(mode, {}).get("items") or {}).get(item_id)
                if entry:
                    current = entry.get("manual_edit") or {}
                    if current.get("id") == job_id:
                        entry["manual_edit"] = {"id": job_id, "status": "failed", "error": str(error)[:300]}
                        self._save_state()

        finally:
            work.cleanup()


    def _url(self, path):
        if not path:
            return None
        relative = _rel(path, self.generated)
        if relative:
            return f"/generated/{relative}"
        result = _rel(path, self.batches.root)
        if result:
            batch, mode, filename = self.batches.image_target(result)
            from urllib.parse import quote
            image = self.batches.folder({"directory": batch}, mode) / filename
            try:
                modified = image.stat().st_mtime_ns
            except FileNotFoundError:
                return None
            return f"/api/ablation/evaluation/{batch}/image/{mode}/{quote(filename)}?v={modified}"
        return None

    def _dataset_url(self, path):

        if not path:
            return None
        if Path(path).is_absolute() and any(Path(path).is_relative_to(directory) for directory in
                                          (self.runtime / 'references', self.retrieval_store.assets)):
            return '/api/ablation/reference/' + Path(path).name
        resolved = resolve_dataset_file(self.dataset_root, path)
        if resolved is None:
            return None
        return f"/image/{dataset_relative(self.dataset_root, resolved)}"

    def snapshot(self):
        model_channels.start_monitor()
        image_channel_module.start_monitor()
        with self.lock:
            items = (self.dataset or {}).get("items") or []
            total = len(items)
            retrieved = self._count_retrieved()
            experiments = {}
            for mode in MODES:
                st = self.state["experiments"][mode]
                entries = st.get("items") or {}
                done = sum(1 for value in entries.values() if value.get("status") == "done")
                failed = sum(1 for value in entries.values() if value.get("status") == "failed")
                finished = sorted((value for value in entries.values() if value.get("status") == "done"),
                                  key=lambda value: value.get("finished_at") or "")

                seconds = sum(float(value.get("seconds") or 0) for value in entries.values()
                              if value.get("status") in {"done", "failed"})

                current = self._normalize_current(st.get("current"))
                if st.get("status") == "running":
                    for slot in current.values():
                        seconds += _seconds_since((slot or {}).get("since"))
                experiments[mode] = {
                    "mode": mode, "config": EXPERIMENTS[mode], "status": st.get("status", "idle"),
                    "run_id": st.get("run_id"), "done": done, "failed": failed, "total": total,
                    "pending": max(0, total - done - failed), "current": current,
                    "elapsed_seconds": int(round(seconds)),
                    "started_at": st.get("started_at"), "updated_at": st.get("updated_at"),
                    "review_rounds": st.get("review_rounds", 1), "last_error": st.get("last_error"),
                    "settings": st.get("settings") or default_settings(mode),
                    "run_image_model": st.get("run_image_model"),

                    "image_channels": self._mode_channels(mode),
                    "archive": st.get("archive") or [],
                    "recent": [{"item_id": value.get("item_id"), "image_url": self._url(value.get("image_path")),
                                "generation_model": value.get("generation_model")}
                               for value in finished[-10:]],
                }
            experiments["E6"]["review_prompt"] = getattr(self, "e6_review_prompt", DEFAULT_E6_REVIEW_PROMPT)
            retrieval = dict(self.state["retrieval"])
            failed_count = self._count_failed()
            attempted = self.state["retrieval"].get("attempted") or {}
            retrieval.update({"total": total, "done": retrieved, "failed": failed_count,
                              "pending": max(0, total - retrieved - failed_count),
                              "attempted": len(attempted),

                              "remaining": sum(
                                  1 for item in items
                                  if self._retrieval_state(item) != "done" and item["id"] not in attempted)})

            finished_seconds = [
                float(((item.get("ablation") or {}).get("retrieval") or {}).get("elapsed_seconds") or 0)
                for item in items
                if self._retrieval_state(item) in {"done", "failed"}]
            retrieval_seconds = sum(finished_seconds)


            active_status = retrieval.get("status") in {"running", "paused"}
            in_flight = []
            for slot, cid in (("current", "a"), ("current_b", "b")):
                current_item = retrieval.get(slot) or {}
                if not (current_item.get("item_id") and active_status):
                    continue
                seconds = _seconds_since(current_item.get("since"))
                in_flight.append({"channel": cid, "item_id": current_item.get("item_id"),
                                  "phase": current_item.get("phase"), "since": current_item.get("since"),
                                  "seconds": round(seconds, 1)})
                retrieval_seconds += seconds
            retrieval["in_flight"] = in_flight
            first = in_flight[0] if in_flight else {}
            retrieval["elapsed_seconds"] = int(round(retrieval_seconds))
            retrieval["item_id"] = first.get("item_id")
            retrieval["item_seconds"] = first.get("seconds") or 0.0
            retrieval["item_average"] = (round(sum(finished_seconds) / len(finished_seconds), 1)
                                         if in_flight and finished_seconds else 0.0)

            retrieval["channels"] = model_channels.status()
            retrieval["dual_enabled"] = self._dual_retrieval_allowed()
            retrieval["dual_active"] = bool(in_flight and len(in_flight) > 1) or self._retrieval_b_busy()
            target = self._target_batch().get("directory")
            return {
                "batch": {**(self.state.get("batch") or {}), "target": target,
                          "path": str(self.batches.target_folder(target)) if target else None,
                          "read_only": False},
                "active_model": self._active_model(),
                "result_models": self.batches.catalog(),
                "dataset": {**self.state["dataset"], "total": total, "retrieved": retrieved,
                            "unfinished": max(0, total - retrieved),
                            "counts": (self.dataset or {}).get("counts"),
                            "default_source": str(DEFAULT_DATASET),

                            "prompt_source": str(self.prompts.path) if self.prompts.path else None,
                            "prompt_source_count": self.prompts.count(),
                            "prompt_source_version": self.prompts.version(),
                            "prompt_source_error": self.prompts.error},
                "retrieval": retrieval,
                "experiments": experiments,
                "image_channels": image_channel_module.status(FLUX if self._active_model() == FLUX else None)
                if MODELS_BY_ID[self._active_model()]["channels"] else [],
                "image_models": image_model_catalog(),
                "worker": self.state.get("worker"),
                "worker_parallel": self.state.get("worker_parallel"),
                "worker_retrieval_b": self.state.get("worker_retrieval_b"),

                "releasing": [entry["label"] for entry in self._inflight.values()
                              if entry and entry.get("epoch") != self._epoch],
                "parallel_enabled": self._parallel_allowed(),
                "now": _now(),
            }


    IDENTITY_FIELDS = ("character", "opera", "dynasty", "gender", "age_group",
                       "character_type", "role_category", "role_subtype")

    def _record_summary(self, item_id):
        record = self.records.get(item_id)
        return self._summarize_record(item_id, record) if record else None

    @classmethod
    def _summarize_record(cls, item_id, record):
        analysis = record.get("analysis") or {}
        bundle = record.get("bundle") or {}
        coverage = bundle.get("coverage") or {}
        requirements = analysis.get("requirements") or []
        domains: dict[str, int] = {}
        for requirement in requirements:
            domain = str(requirement.get("domain") or "other")
            domains[domain] = domains.get(domain, 0) + 1
        covered = len(coverage.get("covered") or [])
        requested = int(coverage.get("requested") or 0)
        return {
            "item_id": item_id,
            "prompt": record.get("prompt"),
            "effective_prompt": analysis.get("effective_prompt"),
            "identity": {key: analysis.get(key) for key in cls.IDENTITY_FIELDS},
            "requirement_count": len(requirements),
            "domains": domains,
            "coverage": {"requested": requested, "covered": covered,
                         "missing": len(coverage.get("missing") or [])},
            "grounding_status": bundle.get("grounding_status"),
            "reference_count": len(record.get("references") or []),
            "rejected_candidates": len(bundle.get("rejected_candidates") or []),
            "ambiguity_count": len((analysis.get("query_spec") or {}).get("ambiguities") or []),
            "unmapped_count": len(analysis.get("unmapped_values") or []),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "retrieved_at": record.get("retrieved_at"),
        }

    def _reference_rows(self, mode, record):
        use_crop = EXPERIMENTS[mode]["crop"]
        rows = []
        for reference in record.get("references") or []:
            crop_path = reference.get("path")
            full_path = (reference.get("source_image") or reference.get("source_path") or crop_path)
            shown = crop_path if use_crop else full_path
            rows.append({
                "order": reference.get("order"),
                "purpose": reference.get("purpose"),
                "scope": "crop" if use_crop else "full",
                "image_url": self._dataset_url(shown),
                "crop_url": self._dataset_url(crop_path),
                "full_url": self._dataset_url(full_path),
                "source_path": reference.get("source_path") or reference.get("source_image"),
                "use_for": reference.get("use_for") or [],
                "feature_regions": reference.get("feature_regions") or [],
                "ignore": reference.get("ignore") or [],
                "matched_requirements": reference.get("matched_requirements") or [],
                "missing_requirements": reference.get("missing_requirements") or [],
                "evidence_level": reference.get("evidence_level"),
            })
        return rows

    def _retrieval_rows(self, mode):
        rows = []
        for item in (self.dataset or {}).get("items") or []:
            state = self._retrieval_state(item)
            record = ((item.get("ablation") or {}).get("retrieval") or {})
            summary = self._record_summary(item["id"]) if state == "done" else None
            if summary is None:
                summary = {
                    "item_id": item["id"], "prompt": self._prompt_of(item),
                    "effective_prompt": None,
                    "identity": {key: record.get("identity", {}).get(key)
                                 for key in self.IDENTITY_FIELDS},
                    "requirement_count": 0, "domains": {},
                    "coverage": {"requested": 0, "covered": 0, "missing": 0},
                    "grounding_status": None, "reference_count": 0,
                    "rejected_candidates": 0, "ambiguity_count": 0, "unmapped_count": 0,
                    "elapsed_seconds": record.get("elapsed_seconds"),
                    "retrieved_at": record.get("at"),
                }
            rows.append({
                "item_id": item["id"], "kind": item.get("kind"), "status": state,
                "error": record.get("error"), "attempts": record.get("attempts"),
                "history": record.get("history") or [],
                **summary,
            })
        return rows

    def retrieval_results(self, mode, offset=0, limit=60, status=None, query=None, domain=None):
        with self.lock:
            rows = self._retrieval_rows(mode)
            if status:
                rows = [row for row in rows if row["status"] == status]
            if domain:
                rows = [row for row in rows if int(row["domains"].get(domain) or 0) > 0]
            if query:
                needle = str(query).strip().lower()
                def matched(row):
                    identity = row.get("identity") or {}
                    haystack = " ".join([
                        row.get("item_id") or "", row.get("prompt") or "",
                        str(identity.get("character") or ""), str(identity.get("opera") or ""),
                        str(identity.get("role_category") or ""),
                    ]).lower()
                    return needle in haystack
                rows = [row for row in rows if matched(row)]
            total = len(rows)
            window = rows[offset:offset + limit]
            for row in window:
                if row["status"] != "done":
                    continue
                try:
                    record = self._record(row["item_id"])
                except (ValueError, OSError):
                    continue
                row["references"] = self._reference_rows(mode, record)
            return {"mode": mode, "config": EXPERIMENTS[mode], "total": total,
                    "offset": offset, "limit": limit, "rows": window}

    def retrieval_overview(self, mode):
        with self.lock:
            rows = self._retrieval_rows(mode)
            done = [row for row in rows if row["status"] == "done"]
            failed = [row for row in rows if row["status"] == "failed"]
            grounding: dict[str, int] = {}
            domains: dict[str, int] = {}
            reference_hist: dict[str, int] = {}
            role_hist: dict[str, int] = {}
            requirement_total = covered_total = requested_total = missing_total = 0
            ambiguities = unmapped = rejected = 0
            elapsed = []
            for row in done:
                key = str(row.get("grounding_status") or "unknown")
                grounding[key] = grounding.get(key, 0) + 1
                for domain, count in (row.get("domains") or {}).items():
                    domains[domain] = domains.get(domain, 0) + count
                bucket = str(row.get("reference_count") or 0)
                reference_hist[bucket] = reference_hist.get(bucket, 0) + 1
                role = str((row.get("identity") or {}).get("role_category") or "未标注")
                role_hist[role] = role_hist.get(role, 0) + 1
                coverage = row.get("coverage") or {}
                requested_total += int(coverage.get("requested") or 0)
                covered_total += int(coverage.get("covered") or 0)
                missing_total += int(coverage.get("missing") or 0)
                requirement_total += int(row.get("requirement_count") or 0)
                ambiguities += int(row.get("ambiguity_count") or 0)
                unmapped += int(row.get("unmapped_count") or 0)
                rejected += int(row.get("rejected_candidates") or 0)
                if row.get("elapsed_seconds") is not None:
                    elapsed.append(float(row["elapsed_seconds"]))
            return {
                "mode": mode, "config": EXPERIMENTS[mode],
                "total": len(rows), "done": len(done), "failed": len(failed),
                "pending": max(0, len(rows) - len(done) - len(failed)),
                "requirement_total": requirement_total,
                "requirement_average": round(requirement_total / len(done), 1) if done else 0,
                "coverage": {"requested": requested_total, "covered": covered_total,
                             "missing": missing_total,
                             "ratio": round(covered_total / requested_total, 3) if requested_total else 0},
                "grounding": grounding, "domains": domains,
                "reference_hist": reference_hist, "role_hist": role_hist,
                "ambiguities": ambiguities, "unmapped": unmapped, "rejected_candidates": rejected,
                "elapsed_average": round(sum(elapsed) / len(elapsed), 1) if elapsed else 0,
                "items_missing_coverage": sum(
                    1 for row in done if int((row.get("coverage") or {}).get("missing") or 0) > 0),
            }

    def retrieval_detail(self, mode, item_id):
        with self.lock:
            item = next((value for value in (self.dataset or {}).get("items") or []
                         if value["id"] == item_id), None)
            if item is None:
                raise KeyError(item_id)
            state = self._retrieval_state(item)
            record_meta = ((item.get("ablation") or {}).get("retrieval") or {})
            if state != "done":
                return {
                    "mode": mode, "item_id": item_id, "status": state,
                    "prompt": self._prompt_of(item), "error": record_meta.get("error"),
                    "attempts": record_meta.get("attempts"), "history": record_meta.get("history") or [],
                    "requirements": [], "references": [], "ambiguities": [], "unmapped": [],
                }
            record = self._record(item_id)
            analysis = record.get("analysis") or {}
            bundle = record.get("bundle") or {}
            coverage = bundle.get("coverage") or {}
            query_spec = analysis.get("query_spec") or {}
            return {
                "mode": mode, "item_id": item_id, "status": state,
                "prompt": record.get("prompt"),
                "effective_prompt": analysis.get("effective_prompt"),
                "identity": {key: analysis.get(key) for key in self.IDENTITY_FIELDS},
                "requirements": [{
                    "id": requirement.get("id"),
                    "domain": requirement.get("domain"),
                    "attribute": requirement.get("attribute"),
                    "attribute_label": requirement.get("attribute_label"),
                    "values": requirement.get("values") or [],
                    "source": requirement.get("source"),
                    "polarity": requirement.get("polarity"),
                    "priority": requirement.get("priority"),
                    "region": requirement.get("region"),
                    "origin": requirement.get("origin"),
                } for requirement in (analysis.get("requirements") or [])],
                "references": self._reference_rows(mode, record),
                "coverage": {"requested": coverage.get("requested") or 0,
                             "covered": coverage.get("covered") or [],
                             "missing": coverage.get("missing") or []},
                "ambiguities": query_spec.get("ambiguities") or [],
                "unmapped": analysis.get("unmapped_values") or [],
                "rejected_requirements": query_spec.get("rejected_requirements") or [],
                "bundle": {
                    "grounding_status": bundle.get("grounding_status"),
                    "generation_mode": bundle.get("generation_mode"),
                    "generation_note": bundle.get("generation_note"),
                    "visual_warnings": bundle.get("visual_warnings") or [],
                    "relaxed_constraints": bundle.get("relaxed_constraints") or [],
                    "conflicts": bundle.get("conflicts") or [],
                    "selection_basis": bundle.get("selection_basis"),
                    "bundle_id": bundle.get("bundle_id"),
                },
                "elapsed_seconds": record.get("elapsed_seconds"),
                "retrieved_at": record.get("retrieved_at"),
            }

    def _result_items(self, mode, batch):
        if batch is None:
            return self.state["experiments"][mode].get("items") or {}, (self.dataset or {}).get("items") or []
        date, _ = split_target(batch)
        selected = {"directory": batch}
        if not self.batches.target_folder(batch).is_dir():
            raise KeyError(batch)
        entries = self.batches.entries(selected, mode)
        source = self._historical_prompts(date)
        items = [{"id": item_id, "prompt": entry.get("prompt") or source.prompt(item_id)}
                 for item_id, entry in entries.items()]
        return entries, items

    def _historical_prompts(self, date):
        if date == self.state["batch"].get("directory"):
            return self.prompts
        try:
            return PromptSource(Path((self.root / "sources" / date).read_text(encoding="utf-8").strip()))
        except OSError:
            if date == "2026111320":
                return PromptSource(Path(settings.BASE_DIR) / "evaluation/prompt_dataset_200_v3.json")
            if date == "2026110614":
                return PromptSource(Path(settings.BASE_DIR) / "evaluation/prompt_dataset_20_v4.json")
            return PromptSource(None)

    def items_page(self, mode, offset=0, limit=60, status=None, *, batch=None):
        self._config(mode)
        with self.lock:
            entries, items = self._result_items(mode, batch)
            rows = []
            for item in items:
                entry = entries.get(item["id"]) or {}
                state = entry.get("status") or "pending"
                if status and state != status:
                    continue
                initial = ((entry.get("versions") or [{}])[0]).get("image_path")
                has_review = (mode == "E6" and state == "done"
                              and self._review_path(mode, item["id"], batch).is_file())
                rows.append({
                    "item_id": item["id"], "kind": item.get("kind"),
                    "prompt": entry.get("prompt") or (item.get("prompt") if batch else self._prompt_of(item)),
                    "status": state, "image_url": self._url(entry.get("image_path")),
                    "initial_url": self._url(initial), "references": entry.get("references"),
                    "generation_model": entry.get("generation_model"),
                    "seconds": entry.get("seconds"), "finished_at": entry.get("finished_at"),
                    "error": entry.get("error"), "evaluated": has_review,
                    "summary": (entry.get("evaluation") or {}).get("summary"),
                    "retrieved": self._retrieval_state(item),
                })
            return {"mode": mode, "total": len(rows), "offset": offset, "limit": limit,
                    "rows": rows[offset:offset + limit]}

    def item_navigation(self, mode, item_id, *, batch=None):
        with self.lock:
            _, items = self._result_items(mode, batch)
            item_ids = [item["id"] for item in items]
            try:
                index = item_ids.index(item_id)
            except ValueError as error:
                raise KeyError(item_id) from error
            return {
                "mode": mode,
                "item_id": item_id,
                "position": index + 1,
                "total": len(item_ids),
                "previous_item_id": item_ids[index - 1] if index > 0 else None,
                "next_item_id": item_ids[index + 1] if index + 1 < len(item_ids) else None,
            }

    def comparison_results(self, offset=0, limit=12, *, batch=None):
        with self.lock:
            items = (self.dataset or {}).get("items") or []
            if batch:
                date, _ = split_target(batch)
                if not self.batches.target_folder(batch).is_dir():
                    raise KeyError(batch)
                source = self._historical_prompts(date)
                if date != self.state["batch"].get("directory"):
                    item_ids = sorted({item_id for mode in MODES
                                       for item_id in self.batches.item_ids({"directory": batch}, mode)})
                    items = [{"id": item_id, "prompt": source.prompt(item_id)} for item_id in item_ids]
            rows = []
            for item in items[offset:offset + limit]:
                item_id = item["id"]
                cells = []
                for mode in MODES:
                    if batch:
                        entry = self.batches.entry({"directory": batch}, mode, item_id)
                    else:
                        entry = self.state["experiments"][mode]["items"].get(item_id) or {}
                    cells.append({
                        "key": mode,
                        "label": mode,
                        "mode": mode,
                        "variant": "final" if mode == "E6" else "result",
                        "status": entry.get("status") or "pending",
                        "image_url": self._url(entry.get("image_path")),
                        "generation_model": entry.get("generation_model"),
                    })

                rows.append({
                    "item_id": item_id,
                    "prompt": source.prompt(item_id) if batch else self._prompt_of(item),
                    "cells": cells,
                })
            return {"total": len(items), "offset": offset, "limit": limit, "rows": rows}

    def _review_path(self, mode, item_id, batch=None):
        return self.batches.folder({"directory": batch} if batch else self._target_batch(), mode) / f"{item_id}.review.json"

    def item_detail(self, mode, item_id, *, batch=None):
        self._config(mode)
        with self.lock:
            entries, items = self._result_items(mode, batch)
            item = next((value for value in items if value["id"] == item_id), None)
            if item is None:
                raise KeyError(item_id)
            entry = entries.get(item_id) or {}
            versions = [{**{key: row[key] for key in ("image_path", "generation_model", "stage", "accepted",
                                                      "base_mode", "base_run_id", "created_at") if key in row},
                         "image_url": self._url(row["image_path"])} for row in entry.get("versions", [])]
            review = None
            if mode == "E6" and entry and (batch or self.state["batch"].get("directory")):
                path = self._review_path(mode, item_id, batch)
                if path.is_file():
                    review = json.loads(path.read_text(encoding="utf-8"))
            return {"item_id": item_id, "mode": mode, "versions": versions, "review": review,
                    "entry": {"status": entry.get("status"), "image_path": entry.get("image_path"),
                              "image_url": self._url(entry.get("image_path")),
                              "generation_model": entry.get("generation_model"),
                              "prompt": entry.get("prompt") or item.get("prompt"),
                              **({"manual_edit": {k: v for k, v in entry["manual_edit"].items()
                                  if k in {"status", "error"}}} if "manual_edit" in entry else {})}}

    def stop(self):
        self._stop.set()


_service: AblationService | None = None
_service_lock = threading.Lock()


def get_service() -> AblationService:
    global _service
    with _service_lock:
        if _service is None:
            _service = AblationService()
        return _service
