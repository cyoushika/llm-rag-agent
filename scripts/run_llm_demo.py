# -*- coding: utf-8 -*-
"""
scripts/run_llm_demo.py
- 读取 AppConfig，初始化 HttpClient + LLMClient + ChatSession
- 演示两轮对话（同一会话态）
运行：
  macOS:   python scripts/run_llm_demo.py
  Windows: python scripts/run_llm_demo.py
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    
from src.common.config import AppConfig
from src.common.http import HttpClient
from src.llm.client import LLMClient
from src.llm.session import ChatSession, SessionBudget


def main():
    cfg = AppConfig.from_env()
    http = HttpClient(
        base_url=cfg.openai_base_url,
        api_key=cfg.openai_api_key,
        timeout=(cfg.timeout_connect, cfg.timeout_read),
        max_retries=cfg.max_retries,
        backoff_factor=cfg.backoff_factor,
    )
    llm = LLMClient(http=http, model_name=cfg.model_name)

    session = ChatSession(
        llm_client=llm,
        system_prompt="You are a concise assistant that answers in Chinese by default.",
        budget=SessionBudget(
            max_messages=cfg.memory_max_messages,
            max_chars=cfg.memory_max_chars
        )
    )

    # 多轮对话演示
    print("Q1 >", "用一句话介绍你自己（不要超过 30 个字）")
    a1 = session.ask("用一句话介绍你自己（不要超过 30 个字）", max_tokens=64)
    print("A1 <", a1, "\n")

    print("Q2 >", "继续，用一句话概括大语言模型的用途（不超过 40 个字）")
    a2 = session.ask("继续，用一句话概括大语言模型的用途（不超过 40 个字）", max_tokens=64)
    print("A2 <", a2, "\n")


if __name__ == "__main__":
    main()
