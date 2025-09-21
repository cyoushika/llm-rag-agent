from __future__ import annotations
import json, re
from typing import Optional, Type, Tuple, Any, Dict, List
from pydantic import BaseModel, ValidationError
from src.llm.session import ChatSession
from src.prompt.renderer import PromptRenderer

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

def extract_json(text:str)->Optional[str]:
    m = JSON_FENCE_RE.search(text)
    if(m):
        return m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if(start != -1 and end != -1 and end > start):
        return text[start:end+1].strip()
    return None

def validate_json(json_str:str, model:Type[BaseModel])->Tuple[Optional[BaseModel],Optional[str]]:
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        return None, f"JSONDecodeError:{e}"
    
    try:
        obj = model.model_validate(data)
        return obj,None
    except ValidationError as e:
        return None, e.json()

def structured_generate(
    session: ChatSession,
    template_name: str,
    output_model: Type[BaseModel],
    template_vars: Dict[str,Any],
    max_attempts:int = 3,
    generation_kwargs: Optional[Dict[str,Any]] = None,
)->BaseModel:
    generation_kwargs = generation_kwargs or {}
    renderer = PromptRenderer()
    sys_prompt = "You are a strict JSON generator. Output JSON only, no extra text."
    local = ChatSession(
        llm_client = session.llm_client,
        system_prompt = sys_prompt,
        budget = session.budget,
    )

    prompt = renderer.render(template_name,**template_vars)
    reply = local.ask(prompt,**generation_kwargs)

    for attempt in range(1,max_attempts+1):
        raw_json  = extract_json(reply) or reply.strip()
        obj,err = validate_json(raw_json,output_model)
        if(err is None and obj is not None):
            return obj

        feedback = (
            "上轮输出 JSON 无法通过校验，请严格按错误信息修正，并只输出 JSON，不要任何解释:\n"
            f"错误信息：{err}\n"
            "请重新给出合法 JSON。"
        )
        reply = local.ask(feedback,**generation_kwargs)
    
    raise ValueError(f"结构化输出多次失败，最后一次回复：\n{reply}")
    
