# -*- coding: utf-8 -*-
"""
scripts/prompt_json_demo.py
- 演示：模板化提示 + 结构化输出 + 自动重试 + 校验
运行：
  python scripts/prompt_json_demo.py
"""
# --- sys.path 注入（直接运行脚本时需要） ---
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import AppConfig
from src.common.http import HttpClient
from src.llm.client import LLMClient
from src.llm.session import ChatSession, SessionBudget

from src.prompt.schemas import PersonCard
from src.prompt.structured import structured_generate

def main():
    # 1) 读取配置，构造底层客户端
    cfg = AppConfig.from_env()
    http = HttpClient(
        base_url=cfg.openai_base_url,
        api_key=cfg.openai_api_key,
        timeout=(cfg.timeout_connect, cfg.timeout_read),
        max_retries=cfg.max_retries,
        backoff_factor=cfg.backoff_factor,
    )
    llm = LLMClient(http=http, model_name=cfg.model_name)

    # 2) 创建会话（会话预算沿用当前配置）
    session = ChatSession(
        llm_client=llm,
        system_prompt="You are a helpful assistant that answers in Chinese.",
        budget=SessionBudget(
            max_messages=cfg.memory_max_messages,
            max_chars=cfg.memory_max_chars
        )
    )

    # 3) 组织模板变量：Schema 提示 + 任务 + 输入文本
    schema_hint = (
        'PersonCard = {"name": string, "age": int|null, "role": string|null, '
        '"skills": string[], "note": string|null}'
    )
    task = "阅读输入文本，抽取人物卡片（字段含义见目标 Schema）。"
    input_text = (
        "大家好，我叫李雷，是一名初级数据分析师，最近在学习Python与SQL，"
        "也在尝试用pandas做数据清洗。我今年二十七岁，业余爱好是羽毛球。"
    )

    # 4) 调用“结构化输出”总控：失败会自动重试纠错（最多 3 次）
    obj = structured_generate(
        session=session,
        template_name="json_extractor.md",
        output_model=PersonCard,
        template_vars={
            "schema_hint": schema_hint,
            "task": task,
            "input_text": input_text,
        },
        max_attempts=3,
        generation_kwargs={
            "temperature": 0.2,
            "max_tokens": 256,
            "top_p": 0.95,
        }
    )

    print("✅ 最终校验通过的 JSON：")
    obj_dict = obj.model_dump()
    print(json.dumps(obj_dict,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
