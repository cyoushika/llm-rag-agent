from __future__ import annotations
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
import torch

class EmbeddingModel:
    def __init__(self,model_name:str = "intfloat/multilingual-e5-small",
                 device:str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name_or_path=model_name,
                                         device=device,
                                         cache_folder="./model/embedding")
        self.device = device
        
    @property
    def dim(self)->int:
        return self.model.get_sentence_embedding_dimension()
    
    def encode_texts(self,texts:List[str],batch_size:int = 32)->np.ndarray:
        if any(t is None for t in texts):
            raise ValueError("Embedding texts contain None")

        # 不要静默丢弃空串，直接报错，避免向量与 chunk 顺序错配
        empty_idx = [i for i, t in enumerate(texts) if not isinstance(t, str) or len(t) == 0]
        if empty_idx:
            raise ValueError(f"Embedding texts contain empty strings at indices: {empty_idx[:10]}")
        
        eff_batch = 16 if self.device == "mps" and batch_size > 16 else batch_size

        try:
            emb = self.model.encode(
            texts,
            batch_size = eff_batch,
            normalize_embeddings = True,
            convert_to_numpy = True,
            show_progress_bar = False,
        )
            return emb.astype("float32")
        except Exception as e:
            raise RuntimeError(
                f"Embedding failed (model={self.model_name}, device={self.device}, "
                f"n_texts={len(texts)}, batch={eff_batch}): {e}"
            ) from e
            