from __future__ import annotations

import os
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import requests

from settings import MODELS

_LOCK = threading.RLock()
_CHANNELS: list[dict] | None = None
_STATE: dict[str, dict] = {}
_BOUND = threading.local()
_MONITOR: threading.Thread | None = None

TTL = float(os.environ.get("OPERA_KG2_CHANNEL_TTL", "20"))
PROBE_TIMEOUT = float(os.environ.get("OPERA_KG2_CHANNEL_PROBE_TIMEOUT", "3"))


def _label(prefix: str) -> str:
    return "实例 B" if "boguwenjin" in prefix else "实例 A"


def _definitions() -> list[dict]:
    primary = str(MODELS.get("local_chat_url") or "").strip()
    secondary = (str(MODELS.get("local_chat_url_secondary") or "").strip()
                 or os.environ.get("OPERA_KG2_CHAT_URL_SECONDARY", "").strip())
    disabled = os.environ.get("OPERA_KG2_CHANNEL_SECONDARY_DISABLED", "").lower() in {"1", "true", "yes", "on"}
    items = []
    for cid, url, enabled in (("a", primary, True), ("b", secondary, not disabled)):
        if not url:
            continue
        parts = urlsplit(url)
        prefix = parts.path.removesuffix("/v1/chat/completions").rstrip("/")
        items.append({"id": cid, "url": url, "prefix": prefix, "label": _label(prefix),
                      "root": f"{parts.scheme}://{parts.netloc}", "enabled": enabled})
    return items


def channels(reload: bool = False) -> list[dict]:
    global _CHANNELS
    with _LOCK:
        if _CHANNELS is None or reload:
            _CHANNELS = _definitions()
        return _CHANNELS


def _by_id(cid: str | None) -> dict | None:
    if not cid:
        return None
    for item in channels():
        if item["id"] == cid:
            return item
    return None


def enabled_ids() -> list[str]:
    return [item["id"] for item in channels() if item["enabled"]]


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
    from contextvars import copy_context
    context = copy_context()
    cid = active()
    allowed = pool()

    def wrapper(*args, **kwargs):
        previous = active()
        previous_pool = pool()
        bind(cid, allowed)
        try:
            return context.copy().run(func, *args, **kwargs)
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
    ready = bool(payload.get("ready")) and bool(payload.get("loaded", True))
    if ready and str(payload.get("status") or "ok") != "ok":
        ready = False
    state = (payload.get("initialization") or {}).get("state") or payload.get("status") or "unknown"
    return {"healthy": ready, "detail": "ready" if ready else f"未就绪（{state}）", "latency": latency}


def ensure(force: bool = False) -> None:
    with _LOCK:
        now = time.time()
        for item in channels():
            if not item["enabled"]:
                continue
            record = _STATE.get(item["id"]) or {}
            if not force and record and now - float(record.get("checked_at") or 0) < TTL:
                continue
            probed = _probe(item)
            _STATE[item["id"]] = {**probed, "checked_at": time.time()}


def start_monitor() -> None:
    global _MONITOR
    with _LOCK:
        if _MONITOR and _MONITOR.is_alive():
            return
        def loop():
            while True:
                try:
                    ensure(force=True)
                except Exception:
                    pass
                time.sleep(max(5.0, TTL))
        _MONITOR = threading.Thread(target=loop, name="kg2-channel-health", daemon=True)
        _MONITOR.start()


def note_failure(cid: str | None, detail: str) -> None:
    if not cid:
        return
    with _LOCK:
        _STATE[cid] = {"healthy": False, "detail": str(detail)[:160],
                       "latency": None, "checked_at": time.time()}


def note_success(cid: str | None) -> None:
    if not cid:
        return
    with _LOCK:
        record = _STATE.get(cid) or {}
        if record.get("healthy"):
            return
        _STATE[cid] = {"healthy": True, "detail": "ready",
                       "latency": record.get("latency"), "checked_at": time.time()}


def status() -> list[dict]:
    now = time.time()
    rows = []
    for item in channels():
        record = _STATE.get(item["id"]) or {}
        rows.append({"id": item["id"], "label": item["label"], "prefix": item["prefix"],
                     "enabled": item["enabled"],
                     "healthy": bool(record.get("healthy")) if record else None,
                     "detail": record.get("detail") or "尚未探测",
                     "latency": record.get("latency"),
                     "checked_at": (time.strftime("%H:%M:%S", time.localtime(record["checked_at"]))
                                    if record.get("checked_at") else None),
                     "age_seconds": round(now - record["checked_at"], 1) if record.get("checked_at") else None})
    return rows


def pick(exclude=()) -> str | None:
    ensure()
    candidates = [cid for cid in enabled_ids() if cid not in exclude]
    if not candidates:
        return None
    healthy = [cid for cid in candidates if (_STATE.get(cid) or {}).get("healthy")]
    return (healthy or candidates)[0]


def healthy(cid: str | None) -> bool | None:
    if not cid:
        return None
    record = _STATE.get(cid) or {}
    return bool(record["healthy"]) if record else None


def candidates(url: str, exclude=()) -> list[str | None]:
    bound = active() or match(url)
    allowed = pool()
    order: list[str | None] = []
    if bound and (allowed is None or bound in allowed):
        order.append(bound)
    ensure()
    rest = [cid for cid in enabled_ids() if cid != bound and cid not in exclude]
    if allowed is not None:
        rest = [cid for cid in rest if cid in allowed]
    rest.sort(key=lambda cid: 0 if (_STATE.get(cid) or {}).get("healthy") else 1)
    order.extend(rest)
    if not order:
        order.append(None)
    return order
