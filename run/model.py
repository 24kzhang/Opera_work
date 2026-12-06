import requests

from settings import MODELS


def chat_completion(messages, *, model=None, temperature=0.0, max_tokens=4096, response_format=None):
    payload = {
        "model": model or MODELS["name"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": False,
    }
    if response_format:
        payload["response_format"] = response_format
    response = requests.post(MODELS["chat_url"], json=payload, timeout=(10, MODELS["timeout"]))
    response.raise_for_status()
    result = response.json()
    choice = result["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("模型响应已截断")
    return result


def message_text(result):
    content = result["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型未返回文本")
    return content
