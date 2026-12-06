from __future__ import annotations

from contextvars import ContextVar
import json
import time
from typing import Any
from threading import Event, Lock, Thread
from uuid import uuid4
from urllib.parse import urlsplit, urlunsplit

import requests

import channels
from settings import BAILIAN, MODELS, require_api_key


prefer_retrieval_flash = ContextVar("prefer_retrieval_flash", default=False)
_FLASH_URL = BAILIAN["chat_url"]
_FLASH_ATTEMPTS = 3
_FLASH_BALANCE_COOLDOWN = 300.0
RETRIEVAL_FALLBACK_ON_ANY_FAILURE = True
_flash_balance_until = 0.0
_flash_lock = Lock()
_BILLING_CODES = ("arrearage", "insufficientbalance", "insufficient_balance", "insufficientquota",
                  "paymentrequired", "overduebalance", "quotaexhausted")
_BILLING_HINTS = ("in good standing", "insufficient balance", "overdue payment", "account is in arrears",
                  "余额不足", "欠费", "请充值", "账户已欠费")


class FlashUnavailable(RuntimeError):

    def __init__(self, message, *, retryable=True):
        super().__init__(message)
        self.retryable = retryable


class FlashInsufficientBalance(FlashUnavailable):

    def __init__(self, message):
        super().__init__(message, retryable=False)


def _flash_error_detail(response):
    if response is None:
        return None, ""
    try:
        body = response.json()
    except ValueError:
        return None, str(getattr(response, "text", "") or "")[:200]
    if not isinstance(body, dict):
        return None, ""
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    code = error.get("code") or error.get("type")
    message = error.get("message") or body.get("message") or ""
    return code, str(message)[:200]


def _flash_billing_error(status, code, message):
    if status == 402:
        return True
    if any(key in str(code or "").lower() for key in _BILLING_CODES):
        return True
    text = str(message or "").lower()
    return any(hint.lower() in text for hint in _BILLING_HINTS)


def _flash_once(payload, timeout, validate=None):
    key = BAILIAN.get("api_key", "").strip()
    if not key:
        raise FlashUnavailable("未配置百炼 flash 密钥", retryable=False)
    body = dict(payload, model=BAILIAN["analysis_model"], enable_thinking=False)
    body.setdefault("response_format", {"type": "json_object"})
    try:
        response = requests.post(_FLASH_URL, headers={"Authorization": f"Bearer {key}"},
                                 json=body, timeout=(5, min(timeout or 45, 45)))
        response.raise_for_status()
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else None
        code, message = _flash_error_detail(error.response)
        detail = " ".join(part for part in
                          ("HTTP %s" % status if status else "连接失败", str(code or ""), message) if part)
        if _flash_billing_error(status, code, message):
            raise FlashInsufficientBalance(f"百炼余额不足：{detail}") from error
        raise FlashUnavailable(f"flash 请求失败：{detail}",
                               retryable=status is None or status in {408, 409, 425, 429} or status >= 500) from error
    try:
        result = response.json()
        choice = result["choices"][0]
        content = str(choice["message"]["content"]).strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(content)
    except (ValueError, KeyError, IndexError, AttributeError, TypeError) as error:
        raise FlashUnavailable(f"flash 未返回合法 JSON：{error}") from error
    if choice.get("finish_reason") == "length":
        raise FlashUnavailable("flash 输出被长度截断", retryable=False)
    if not isinstance(parsed, dict):
        raise FlashUnavailable("flash 未返回 JSON 对象")
    if validate is not None:
        verdict = validate(parsed)
        if verdict is not True:
            reason = verdict if isinstance(verdict, str) else "字段或状态不完整"
            raise FlashUnavailable(f"flash 返回未通过结构校验：{reason}")
    return result


def _try_ablation_flash(payload, timeout, validate=None):
    global _flash_balance_until
    with _flash_lock:
        cooling = time.monotonic() < _flash_balance_until
    if cooling:
        raise FlashInsufficientBalance("百炼余额不足（冷却期内直接使用本地模型）")
    for attempt in range(1, _FLASH_ATTEMPTS + 1):
        try:
            return _flash_once(payload, timeout, validate)
        except FlashInsufficientBalance as error:
            with _flash_lock:
                _flash_balance_until = time.monotonic() + _FLASH_BALANCE_COOLDOWN
            raise
        except FlashUnavailable as error:
            if not error.retryable or attempt == _FLASH_ATTEMPTS:
                raise
            time.sleep(min(2 ** attempt, 6))
    raise FlashUnavailable("flash 通道不可用")


class _Retryable(RuntimeError):
    pass


def _post_local(url: str, payload: dict[str, Any], progress) -> dict[str, Any]:
    request_id = "req-" + uuid4().hex
    body = dict(payload, request_id=request_id)
    parts = urlsplit(url)
    base_path = parts.path.removesuffix("/v1/chat/completions")
    state_url = urlunsplit((parts.scheme, parts.netloc, base_path + "/api/requests/" + request_id, "", ""))
    stop = Event()
    watcher = None
    if progress:
        def watch():
            while not stop.wait(1):
                try:
                    response = requests.get(state_url, timeout=(2, 2))
                    if response.ok and not stop.is_set():
                        progress(response.json())
                except Exception:
                    pass
        watcher = Thread(target=watch, daemon=True, name="model-request-progress")
        watcher.start()
    try:
        response = requests.post(url, headers={"Content-Type": "application/json"}, json=body,
                                 timeout=(5, MODELS["local_timeout"]))
    except requests.Timeout as error:
        try:
            requests.delete(state_url, timeout=(2, 2))
        except requests.RequestException:
            pass
        error.code = "local_model_timeout"
        raise
    except requests.ConnectionError as error:
        raise _Retryable(f"连接失败：{error}") from error
    finally:
        stop.set()
        if watcher:
            watcher.join(timeout=.1)
    if response.ok:
        return response.json()
    try:
        detail = response.json().get("detail") or {}
    except (ValueError, AttributeError):
        detail = {}
    message = detail.get("message") if isinstance(detail, dict) else detail if isinstance(detail, str) else None
    code = detail.get("code") if isinstance(detail, dict) else None
    if response.status_code == 502 and message == "模型没有返回合法 JSON 对象":
        raise ValueError(message)
    if response.status_code in {429, 500, 502, 503, 504} and code != "inference_timeout":
        raise _Retryable(f"HTTP {response.status_code} {code or ''} {message or ''}".strip())
    error = requests.HTTPError(message or f"HTTP {response.status_code}", response=response)
    error.code = code or "local_model_error"
    raise error


def _chat_local(url: str, payload: dict[str, Any], progress) -> dict[str, Any]:
    last = None
    for cid in channels.candidates(url):
        target = channels.rewrite(url, cid) if cid else url
        try:
            result = _post_local(target, payload, progress)
        except _Retryable as error:
            last = error
            channels.note_failure(cid, str(error))
            continue
        channels.note_success(cid)
        return result
    raise last or RuntimeError("没有可用的模型通道")


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    response_format: dict[str, str] | None = None,
    timeout: float | None = None,
    enable_thinking: bool | None = False,
    role: str = "analysis",
    provider: str | None = None,
    url: str | None = None,
    progress=None,
    prefer_flash: bool = False,
    validate_flash=None,
) -> dict[str, Any]:
    explicit_provider = provider is not None
    provider = provider or MODELS[role + "_provider"]
    local = provider == "local"
    payload: dict[str, Any] = {
        "model": (model if model and (explicit_provider or model.startswith("Qwen3-VL-")) else MODELS["local_model"]) if local else model or BAILIAN["analysis_model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if prefer_flash or prefer_retrieval_flash.get():
        try:
            return _try_ablation_flash(payload, timeout, validate_flash)
        except FlashInsufficientBalance:
            pass
        except FlashUnavailable:
            if prefer_flash or not RETRIEVAL_FALLBACK_ON_ANY_FAILURE:
                raise
        return _chat_local(url if local and url else MODELS["local_chat_url"],
                           dict(payload, model=MODELS["local_model"]), progress)
    if local:
        return _chat_local(url or MODELS["local_chat_url"], payload, progress)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {require_api_key()}"}
    response = requests.post(url or BAILIAN["chat_url"], headers=headers, json=payload,
                             timeout=(5, timeout or BAILIAN.get("analysis_timeout", 90)))
    response.raise_for_status()
    return response.json()


def message_text(response: dict[str, Any]) -> str:
    return str(response["choices"][0]["message"]["content"])
