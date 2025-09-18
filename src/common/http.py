# -*- coding: utf-8 -*-
"""
src/common/http.py
- 基于 requests.Session + urllib3.Retry 的生产级 HTTP 客户端
- 统一 Header、超时、重试、错误封装；便于后续接入观测（trace_id/日志）
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urljoin
import json
import requests
from requests import Response
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class HttpError(RuntimeError):
    """统一的 HTTP 异常，包含状态码与响应体，便于上层打印与观测。"""
    def __init__(self, status_code: int, body: str):
        super().__init__(f"HTTP {status_code}: {body[:512]}")
        self.status_code = status_code
        self.body = body


class HttpClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: Tuple[float, float] = (10.0, 60.0),
        max_retries: int = 2,
        backoff_factor: float = 0.3,
        user_agent: str = "llm-rag-agent/0.1",
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout  # (connect, read)
        self.session = requests.Session()

        # 生产级重试策略：对 429 与 5xx 做重试，幂等 POST 也允许重试（本地后端常见瞬态错误）
        retry = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"]),
            raise_on_status=False,
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=50)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        # 统一默认头：OpenAI-compatible 通常用 Bearer；Ollama 忽略也无妨
        self.default_headers = {
            "Authorization": f"Bearer {api_key}" if api_key else "",
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        }

    def post_json(self, path: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        url = urljoin(self.base_url, path.lstrip("/"))
        hdrs = self.default_headers.copy()
        if headers:
            hdrs.update(headers)
        resp: Response = self.session.post(url, headers=hdrs, data=json.dumps(payload), timeout=self.timeout)
        if resp.status_code >= 400:
            raise HttpError(resp.status_code, resp.text)
        try:
            return resp.json()
        except Exception:
            # 某些后端会返回半截 JSON（异常边界），这里统一兜底
            raise HttpError(resp.status_code, f"Non-JSON response: {resp.text[:512]}")
