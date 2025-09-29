from __future__ import annotations
import json
from pathlib import Path
from typing import List,Dict,Tuple
from dataclasses import asdict
import numpy as np
import pandas as pd

from src.rag.rag_types import Chunk, Hit, IndexMeta

try:
    import faiss
except Exception:
    faiss = None

class VectorStore:
    def add(self,chunks:List[Chunk],embedding: np.ndarray)->None:...
    def search(self,query_emb:np.ndarray,top_k:int=4)->List[Tuple[int,float]]:...
    def save(self,dirpath:str,meta:IndexMeta,chunks:List[Chunk])->None:...
    def load(self,dirpath:str)->Tuple[IndexMeta,List[Chunk]]:...

class FaissStore(VectorStore):
    def __init__(self,dim:int):
        if(faiss is None):
            raise RuntimeError("Faiss has not been intalled yet.")
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self._chunks: List[Chunk] = []
    
    def add(self,chunks:List[Chunk],embeddings:np.ndarray)->None:
        assert embeddings.shape[1] == self.dim, f"向量维度不匹配：{embeddings.shape[1]} != != {self.dim}"
        self.index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self,query_emb:np.ndarry,top_k:int=4)->List[Tuple[int,float]]:
        D,I = self.index.search(query_emb,top_k)
        out: List[Tuple[int,float]] = []
        for idx,score in zip(I[0].tolist(),D[0].tolist()):
            if(idx == -1):
                continue
            out.append((idx,float(score)))
        return out
    
    def save(self,dirpath:str,meta:IndexMeta,chunks:List[Chunk])->None:
        d = Path(dirpath)
        d.mkdir(parents=True,exist_ok=True)
        faiss.write_index(self.index,str(d/"index.faiss"))
        (d/"meta.json").write_text(json.dumps(asdict(meta),ensure_ascii=False,indent=2),"utf-8")
        df = pd.DataFrame([{
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "text": c.text,
            "start": c.start,
            "end": c.end,
            "meta": json.dumps(c.meta, ensure_ascii=False),
        } for c in chunks])
        df.to_parquet(d / "chunks.parquet", index=False)

    def load(self, dirpath: str) -> Tuple[IndexMeta, List[Chunk]]:
        d = Path(dirpath)
        index = faiss.read_index(str(d / "index.faiss"))
        self.index = index
        meta = IndexMeta(**json.loads((d / "meta.json").read_text("utf-8")))
        df = pd.read_parquet(d / "chunks.parquet")
        chunks: List[Chunk] = []
        for _, row in df.iterrows():
            chunks.append(Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                text=row["text"],
                start=int(row["start"]),
                end=int(row["end"]),
                meta=json.loads(row["meta"]) if isinstance(row["meta"], str) else {},
            ))
        self._chunks = chunks
        self.dim = meta.dim
        return meta, chunks
