# -*- coding: utf-8 -*-
"""
src/llm/session.py
- ChatSession：维护多轮对话（system + memory + 当前 user），并做预算化裁剪
- 以“字符预算 + 消息数预算”作为粗略上限（不依赖 tokenizer）
"""
from __future__ import annotations
from typing import List, Dict
from dataclasses import dataclass, field


@dataclass
class SessionBudget:
    max_messages: int = 12
    max_chars: int = 6000


@dataclass
class ChatSession:
    llm_client: "LLMClient"
    system_prompt: str = "You are a helpful assistant."
    budget: SessionBudget = field(default_factory=lambda: SessionBudget())
    _history: List[Dict[str, str]] = field(default_factory=list)

    def reset(self) -> None:
        self._history.clear()

    def ask(self, user_text: str, **gen_kwargs) -> str:
        """
        发起一次多轮对话请求：会自动拼接 system + history + 本轮 user
        返回 assistant 的文本，并写回历史
        """
        msgs: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self._history)
        msgs.append({"role": "user", "content": user_text})

        # 预算裁剪（仅对 history 生效；保留本轮 user 与 system）
        self._prune_history()

        result = self.llm_client.chat_completions(
            messages=msgs,
            temperature=gen_kwargs.get("temperature", 0.2),
            max_tokens=gen_kwargs.get("max_tokens", 512),
            top_p=gen_kwargs.get("top_p", 0.95),
            stop=gen_kwargs.get("stop"),  # 默认为 None
        )

        assistant_text = (result.content or "").strip()
        # 回写历史
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": assistant_text})
        return assistant_text

    def _prune_history(self) -> None:
        """
        使用“消息数 + 字符数”双重限制裁剪历史（不含 system 与当前 user）
        策略：优先保留靠后的对话轮次；超过预算就从最早处逐条弹出
        """
        # 先按消息数限制
        while len(self._history) > self.budget.max_messages:
            self._history.pop(0)

        # 再按字符数限制
        def total_chars(msgs: List[Dict[str, str]]) -> int:
            return sum(len(m.get("content", "")) for m in msgs)

        while total_chars(self._history) > self.budget.max_chars and self._history:
            self._history.pop(0)
