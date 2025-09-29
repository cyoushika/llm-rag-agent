from __future__ import annotations
import re
from typing import List,Tuple
from src.rag.rag_types import Document,Chunk

_STRONG_SEPS_RE = re.compile(r"[。！？；;.!?]")
_WS = "\n\r\t \u3000"  # 常见空白：换行/回车/Tab/半角空格/全角空格
_RIGHT_TAIL = "”’）)]}》>\"'"  # ← 加上英文双/单引号

def _paragraph_spans(text:str)->List[Tuple[int,int]]:
    spans:List[Tuple[int,int]] = []
    last = 0
    for m in re.finditer(r"(?:\r?\n){2,}",text):
        s,e = last, m.start()
        if(e > s):
            while s < e and text[s] in _WS:
                s += 1
            while s < e and text[e-1] in _WS:
                e -= 1
            if(s < e):
                spans.append((s,e))
        last = m.end()
    if(last < len(text)):
        s,e = last,len(text)
        while s < e and text[s] in _WS:
                s += 1
        while s < e and text[e-1] in _WS:
            e -= 1
        if(s < e):
            spans.append((s,e))
    return spans

def _sentence_spans(text:str, p_s:int,p_e:int)->List[Tuple[int,int]]:
    spans:List[Tuple[int,int]] = []
    cur = p_s
    for m in _STRONG_SEPS_RE.finditer(text,p_s,p_e):
        end = m.end()
        while(end < p_e and text[end] in _RIGHT_TAIL):
            end += 1
        if(end > cur):
            spans.append((cur,end))
            cur = end
    if(cur < p_e):
        spans.append((cur,p_e))
    return spans

def _merge_spans(text:str,spans:List[Tuple[int,int]],max_chars:int,min_chars:int,overlap:int)->List[Tuple[int,int]]:
    if overlap >= max_chars:
        overlap = max_chars - 1
    
    merged: List[Tuple[int,int]] = []
    buf_s,buf_e = None,None

    for s,e in spans:
        if(buf_s is None):
            buf_s, buf_e = s,e
            continue
        if((buf_e - buf_s) < min_chars):
            buf_e = e
        else:
            merged.append((buf_s,buf_e))
            buf_s, buf_e = s,e

    if(buf_s is not None):
        merged.append((buf_s,buf_e))

    out: List[Tuple[int,int]] = []
    for s,e in merged:
        ln = e - s
        if(ln <= max_chars):
            out.append((s,e))
        else:
            i = s
            while(i < e):
                j = min(e,i+max_chars)
                out.append((i,j))
                if(j == e):
                    break
                i = j - overlap
    return out

def chunk_document(
    doc: Document,
    max_chars: int = 500,
    min_chars: int = 240,
    overlap: int = 60,
) -> List[Chunk]:
    text = doc.text or ""
    para_spans = _paragraph_spans(text)

    sent_spans: List[Tuple[int,int]] = []

    for ps,pe in para_spans:
        sent_spans.extend(_sentence_spans(text, ps, pe))

    final_spans = _merge_spans(text, sent_spans, max_chars, min_chars, overlap)

    chunks: List[Chunk] = []
    for idx, (s,e) in enumerate(final_spans):
        # 严格来源于原文切片，无任何拼接/清理
        chunk_text = text[s:e]
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}-{idx:06d}",
            doc_id=doc.doc_id,
            text=chunk_text,
            start=s,
            end=e,
            meta={}
        ))
    return chunks
