# -*- coding: utf-8 -*-
"""
src/prompt/schemas.py
- 定义示例的结构化输出 Schema（后续 RAG 也会用到更复杂的版本）
"""
from __future__ import annotations
from typing import List, Optional, Literal
from pydantic import BaseModel, Field

class PersonCard(BaseModel):
    name: str = Field(..., description="人名，字符串")
    age: Optional[int] = Field(None, ge=0, le=150, description="年龄，0-150 的整数，未知用 null")
    role: Optional[str] = Field(None, description="角色或身份")
    skills: List[str] = Field(default_factory=list, description="技能词列表")
    note: Optional[str] = Field(None, description="补充说明，可为空")
