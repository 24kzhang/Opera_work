from __future__ import annotations

import os
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import requests

from settings import MODELS

FLUX = "flux2-klein-4b"

_LOCK = threading.RLock()
_CHANNELS: list[dict] | None = None
_STATE: dict[tuple[str | None, str], dict] = {}
_BOUND = threading.local()
_MONITOR: threading.Thread | None = None

TTL = float(os.environ.get("OPERA_KG2_IMAGE_CHANNEL_TTL", "20"))
PROBE_TIMEOUT = float(os.environ.get("OPERA_KG2_IMAGE_CHANNEL_PROBE_TIMEOUT", "5"))


def _label(prefix: str) -> str:
    return "实例 B" if "boguwenjin" in prefix else "实例 A"


def _definitions(model=None) -> list[dict]:
    primary = str(MODELS.get("local_image_url") or "").strip()
    secondary = (str(MODELS.get("local_image_url_secondary") or "").strip()
                 or os.environ.get("OPERA_KG2_IMAGE_URL_SECONDARY", "").strip())
    disabled = os.environ.get("OPERA_KG2_IMAGE_CHANNEL_SECONDARY_DISABLED", "").lower() in {"1", "true", "yes", "on"}
    if model == FLUX:
        from ablation_image_models import endpoint
        primary, secondary = endpoint(FLUX, "a"), endpoint(FLUX)
    items = []
    for cid, url, enabled in (("a", primary, True), ("b", secondary, not disabled)):
        if not url:
            continue
        parts = urlsplit(url)
        prefix = parts.path.rstrip("/")
        if not prefix and model != FLUX:
            continue
        label = {"a": "实例 A", "b": "实例 B"}[cid] if model == FLUX else _label(prefix)
        items.append({"id": cid, "url": url, "prefix": prefix, "label": label,
                      "root": f"{parts.scheme}://{parts.netloc}", "enabled": enabled})
    return items


def channels(reload: bool = False, *, model=None) -> list[dict]:
    if model == FLUX:
        return _definitions(model)
    global _CHANNELS
    with _LOCK:
        if _CHANNELS is None or reload:
            _CHANNELS = _definitions()
        return _CHANNELS


def _by_id(cid: str | None, model=None) -> dict | None:
    if not cid:
        return None
    for item in channels(model=model):
        if item["id"] == cid:
            return item
    return None


def enabled_ids(model=None) -> list[str]:
    return [item["id"] for item in channels(model=model) if item["enabled"]]


def base_url(cid: str | None, model=None) -> str | None:
    item = _by_id(cid, model)
    if not item:
        return None
    return item["root"] + item["prefix"]


def bind(cid: str | None, pool=None):
    _BOUND.channel = cid
    _BOUND.pool = tuple(pool) if pool else None


def unbind():
    _BOUND.channel = None
    _BOUND.pool = None


def active() -> str | None:
    return getattr(_BOUND, "channel", None)


def pool():
    return getattr(_BOUND, "pool", None)


def inherit(func):
    cid = active()
    allowed = pool()

    def wrapper(*args, **kwargs):
        previous = active()
        previous_pool = pool()
        bind(cid, allowed)
        try:
            return func(*args, **kwargs)
        finally:
            bind(previous, previous_pool)

    return wrapper


def match(url: str) -> str | None:
    path = urlsplit(str(url or "")).path
    for item in channels():
        if path == item["prefix"] or path.startswith(item["prefix"] + "/"):
            return item["id"]
    return None


def rewrite(url: str, cid: str | None) -> str:
    target = _by_id(cid)
    if not target or not url:
        return url
    parts = urlsplit(str(url))
    for item in channels():
        if parts.path == item["prefix"] or parts.path.startswith(item["prefix"] + "/"):
            host = urlsplit(target["url"])
            return urlunsplit((host.scheme, host.netloc,
                               target["prefix"] + parts.path[len(item["prefix"]):],
                               parts.query, parts.fragment))
    return url


def _probe(item: dict) -> dict:
    started = time.monotonic()
    try:
        response = requests.get(item["root"] + item["prefix"] + "/health",
                                timeout=(PROBE_TIMEOUT, PROBE_TIMEOUT))
    except Exception as error:
        return {"healthy": False, "detail": f"{type(error).__name__}: {error}"[:160], "latency": None}
    latency = round(time.monotonic() - started, 2)
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.ok:
        return {"healthy": False, "detail": f"HTTP {response.status_code}", "latency": latency}
    status = str(payload.get("status") or "ok")
    loaded = bool(payload.get("loaded", True))
    loading = bool(payload.get("loading", False))
    if status != "ok" or not loaded or loading:
        detail = "正在加载权重" if loading else f"未就绪（{status}）"
        return {"healthy": False, "detail": detail, "latency": latency}
    return {"healthy": True, "detail": "ready", "latency": latency}


def ensure(force: bool = False, *, model=None) -> None:
    with _LOCK:
        now = time.time()
        for item in channels(model=model):
            if not item["enabled"]:
                continue
            record = _STATE.get((model, item["id"])) or {}
            if not force and record and now - float(record.get("checked_at") or 0) < TTL:
                continue
            probed = _probe(item)
            _STATE[model, item["id"]] = {**probed, "checked_at": time.time()}


def start_monitor() -> None:
    global _MONITOR
    with _LOCK:
        if _MONITOR and _MONITOR.is_alive():
            return

        def loop():
            while True:
                try:
                    ensure(force=True)
                    ensure(force=True, model=FLUX)
                except Exception:
                    pass
                time.sleep(max(5.0, TTL))

        _MONITOR = threading.Thread(target=loop, name="kg2-image-channel-health", daemon=True)
        _MONITOR.start()


def note_failure(cid: str | None, detail: str, model=None) -> None:
    if not cid:
        return
    with _LOCK:
        _STATE[model, cid] = {"healthy": False, "detail": str(detail)[:160],
                       "latency": None, "checked_at": time.time()}


def note_success(cid: str | None, model=None) -> None:
    if not cid:
        return
    with _LOCK:
        record = _STATE.get((model, cid)) or {}
        if record.get("healthy"):
            return
        _STATE[model, cid] = {"healthy": True, "detail": "ready",
                       "latency": record.get("latency"), "checked_at": time.time()}


def status(model=None) -> list[dict]:
    now = time.time()
    rows = []
    for item in channels(model=model):
        record = _STATE.get((model, item["id"])) or {}
        rows.append({"id": item["id"], "label": item["label"], "prefix": item["prefix"] or item["root"],
                     "enabled": item["enabled"],
                     "healthy": bool(record.get("healthy")) if record else None,
                     "detail": record.get("detail") or "尚未探测",
                     "latency": record.get("latency"),
                     "checked_at": (time.strftime("%H:%M:%S", time.localtime(record["checked_at"]))
                                    if record.get("checked_at") else None),
                     "age_seconds": round(now - record["checked_at"], 1) if record.get("checked_at") else None})
    return rows


def pick(exclude=(), *, model=None) -> str | None:
    ensure(model=model)
    candidates = [cid for cid in enabled_ids(model) if cid not in exclude]
    if not candidates:
        return None
    healthy = [cid for cid in candidates if (_STATE.get((model, cid)) or {}).get("healthy")]
    return (healthy or candidates)[0]


def healthy(cid: str | None, model=None) -> bool | None:
    if not cid:
        return None
    record = _STATE.get((model, cid)) or {}
    return bool(record["healthy"]) if record else None


def candidates(url: str, exclude=(), *, model=None) -> list[str | None]:
    bound = active() or (match(url) if model != FLUX else None)
    allowed = pool()
    order: list[str | None] = []
    enabled = enabled_ids(model)
    if bound and (allowed is None or bound in allowed) and (model != FLUX or bound in enabled):
        order.append(bound)
    ensure(model=model)
    rest = [cid for cid in enabled if cid != bound and cid not in exclude]
    if allowed is not None:
        rest = [cid for cid in rest if cid in allowed]
    rest.sort(key=lambda cid: 0 if (_STATE.get((model, cid)) or {}).get("healthy") else 1)
    order.extend(rest)
    if not order and model != FLUX:
        order.append(None)
    return order
