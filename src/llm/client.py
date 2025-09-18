# -*- coding: utf-8 -*-
"""
src/llm/client.py
- ChatCompletions 轻薄封装（requests）
- 兼容策略：优先走 OpenAI-compatible /v1/chat/completions
  若返回 404（常见于默认 Ollama），自动回退到 /api/chat 并做参数映射
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from src.common.http import HttpClient, HttpError

_ALLOWED_PARAMS = {
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
}

@dataclass
class ChatResult:
    content: str
    finish_reason: Optional[str]
    usage: Optional[dict]
    raw: dict

class LLMClient:
    def __init__(self, http: HttpClient, model_name: str) -> None:
        self.http = http
        self.model_name = model_name

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> ChatResult:
        payload: Dict[str, Any] = {"model": self.model_name, "messages": messages}
        for k, v in kwargs.items():
            if k in _ALLOWED_PARAMS and v is not None:
                payload[k] = v

        # 1) 优先尝试 OpenAI-compatible
        try:
            data = self.http.post_json("/v1/chat/completions", payload)
            return self._parse_openai_response(data)
        except HttpError as e:
            # 仅在 404 时回退到 Ollama 原生 /api/chat；其他错误直接抛出以便定位
            if e.status_code != 404:
                raise

        # 2) 回退到 Ollama 原生 /api/chat（参数映射与解析）
        data = self._call_ollama_chat(messages, **kwargs)
        return self._parse_ollama_response(data)

    # ---------- OpenAI-compatible 解析 ----------
    def _parse_openai_response(self, data: dict) -> ChatResult:
        choices = data.get("choices") or []
        content = ""
        finish_reason = None
        if choices:
            c0 = choices[0]
            msg = (c0.get("message") or {})
            content = msg.get("content") or (c0.get("delta") or {}).get("content") or ""
            finish_reason = c0.get("finish_reason")
        usage = data.get("usage")
        return ChatResult(content=(content or "").strip(), finish_reason=finish_reason, usage=usage, raw=data)

    # ---------- Ollama /api/chat 调用与解析 ----------
    def _call_ollama_chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> dict:
        """
        将 OpenAI 风格参数映射到 Ollama：
          - temperature/top_p -> options.{temperature, top_p}
          - max_tokens       -> options.num_predict
          - stop             -> stop（数组）
        注意：使用相对路径 '../api/chat' 以从 base_url 的 /v1/ 退回到根 '/api/chat'
        """
        options: Dict[str, Any] = {}
        if "temperature" in kwargs and kwargs["temperature"] is not None:
            options["temperature"] = kwargs["temperature"]
        if "top_p" in kwargs and kwargs["top_p"] is not None:
            options["top_p"] = kwargs["top_p"]
        if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
            options["num_predict"] = kwargs["max_tokens"]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options
        if "stop" in kwargs and kwargs["stop"]:
            payload["stop"] = kwargs["stop"]

        # 这里用相对路径跳出 /v1/
        return self.http.post_json("../api/chat", payload)

    def _parse_ollama_response(self, data: dict) -> ChatResult:
        """
        典型响应：
        {
          "model": "qwen3:14b",
          "created_at": "...",
          "message": {"role":"assistant","content":"..."},
          "done": true,
          "total_duration": 123456,
          ...
        }
        """
        msg = data.get("message") or {}
        content = (msg.get("content") or "").strip()
        # Ollama 无 finish_reason/usage；保持字段一致性
        return ChatResult(content=content, finish_reason=None, usage=None, raw=data)
