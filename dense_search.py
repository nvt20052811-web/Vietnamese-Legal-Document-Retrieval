"""Tìm kiếm Dense với BGE-M3 + FAISS"""
import json
import numpy as np
import faiss
from FlagEmbedding import BGEM3FlagModel

from config import (
    DENSE_INDEX_PATH, CHUNK_META_PATH, BGE_M3_MODEL, DENSE_TOP_K
)


class DenseSearcher:
    def __init__(self):
        self.index = faiss.read_index(DENSE_INDEX_PATH)
        
        with open(CHUNK_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.chunk_ids = meta["chunk_ids"]
        
        self.model = BGEM3FlagModel(BGE_M3_MODEL, use_fp16=True)
    
    def search(self, query, top_k=DENSE_TOP_K):
        q_out = self.model.encode(
            [query], max_length=512,
            return_dense=True, return_sparse=False, return_colbert_vecs=False
        )
        q_vec = q_out['dense_vecs'].astype('float32')
        faiss.normalize_L2(q_vec)
        
        scores, indices = self.index.search(q_vec, top_k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx >= 0:
                results.append({
                    "chunk_id": self.chunk_ids[idx],
                    "score": float(score),
                    "rank": i + 1
                })
        return results


_searcher = None

def get_dense_searcher():
    global _searcher
    if _searcher is None:
        _searcher = DenseSearcher()
    return _searcher