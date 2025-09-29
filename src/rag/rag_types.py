from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict,List,Optional

#原始文档信息
@dataclass
class Document:
    doc_id:str  # 稳定唯一 ID（文件路径 hash 或业务 ID）
    path:str    # 本地路径 或 源URI
    text:str    # 纯文本
    ext:Optional[str] = None #扩展名（txt，md，docx，pdf）
    mime_type:Optional[str] = None
    modified_at:Optional[str] = None #ISO8601
    size_bytes:Optional[int] = None
    checksum_sha1:Optional[str] = None
    meta:Dict = field(default_factory=dict) # 额外结构化元数据（标题、层级等）

#分块信息
@dataclass
class Chunk:
    chunk_id:str
    doc_id:str   #稳定唯一 ID
    text:str     #分块内容
    start:int    #分块在原文的开始位置
    end:int      #分块在原文的结束位置
    meta:Dict = field(default_factory=dict) # page num, section title

#检索结果的单条命中记录
@dataclass
class Hit:
    chunk_id:str
    doc_id:str
    score:float
    text:str
    meta:Dict = field(default_factory=dict)

#向量索引的元数据与版本信息
@dataclass
class IndexMeta:
    index_name:str
    embed_model:str
    dim:int
    built_at:str   #ISO8601
    doc_count:int
    version:str    #手动或自动维护（变更 embedding/流程时 bump）
    hash_fingerprint:str
    doc_fingerprints: Dict[str,str] = field(default_factory=dict) #doc_id -> sha1
    build_tool_version:str = "rag-indexer/0.1"

@dataclass
class RetrievalResult:
    query:str
    hits: List[Hit]
    elapsed_ms:int
    index_meta:IndexMeta