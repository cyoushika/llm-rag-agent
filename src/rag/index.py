# -*- coding: utf-8 -*-
"""
索引协同层：
- 抽取 -> 分块(区间法) -> 一致性校验 -> 嵌入 -> FAISS 落盘
- 生成 IndexMeta（含指纹），维度/模型强约束
"""
from __future__ import annotations
import os, hashlib
from time import time
from datetime import datetime
from typing import List, Tuple
from pathlib import Path

from src.rag.rag_types import Document, Chunk, IndexMeta
from src.rag.extractors.basic import load_documents_from_dir
from src.rag.chunk import chunk_document
from src.rag.embed import EmbeddingModel
from src.rag.index_store import FaissStore

def _fingerprint_docs(docs: List[Document]) -> str:
    sha = hashlib.sha1()
    for d in sorted(docs, key=lambda x: x.doc_id):
        sha.update((d.doc_id + (d.checksum_sha1 or "")).encode("utf-8", errors="ignore"))
    return sha.hexdigest()

def _assert_chunk_invariant(doc: Document, chunks: List[Chunk]) -> None:
    for c in chunks:
        ref = doc.text[c.start:c.end]
        if ref != c.text:
            raise AssertionError(
                f"Chunk 内容不一致：{c.chunk_id} [{c.start},{c.end}) 与原文切片不相等。"
            )

def build_index(
    docs_dir: str,
    index_dir: str,
    index_name: str = "default",
    embed_model_name: str = "intfloat/multilingual-e5-small",
    rebuild: bool = True,
    max_chars: int = 1000,
    min_chars: int = 200,
    overlap: int = 120,
) -> Tuple[IndexMeta, int]:
    t0 = time()
    docs = load_documents_from_dir(docs_dir)
    if not docs:
        raise RuntimeError(f"在 {docs_dir} 未找到可用文档")

    all_chunks: List[Chunk] = []
    for d in docs:
        chs = chunk_document(d, max_chars=max_chars, min_chars=min_chars, overlap=overlap)
        _assert_chunk_invariant(d, chs)
        all_chunks.extend(chs)

    embed = EmbeddingModel(embed_model_name)
    texts = [c.text for c in all_chunks]
    embs = embed.encode_texts(texts)  # (N, D)

    store = FaissStore(embed.dim)
    store.add(all_chunks, embs)

    fp = _fingerprint_docs(docs)
    meta = IndexMeta(
        index_name=index_name,
        embed_model=embed_model_name,
        dim=embed.dim,
        built_at=datetime.utcnow().isoformat() + "Z",
        doc_count=len(docs),
        version="v1",
        hash_fingerprint=fp,
        doc_fingerprints={d.doc_id: (d.checksum_sha1 or "") for d in docs},
    )

    out_dir = os.path.join(index_dir, index_name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    store.save(out_dir, meta, all_chunks)

    from time import time as now
    elapsed = int((now() - t0) * 1000)
    return meta, elapsed
