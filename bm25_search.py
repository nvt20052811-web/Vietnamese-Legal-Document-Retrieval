"""Tìm kiếm BM25"""
import pickle
from config import BM25_INDEX_PATH, BM25_TOP_K
from indexing.build_bm25 import tokenize_vietnamese


class BM25Searcher:
    def __init__(self):
        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.chunk_ids = data["chunk_ids"]
    
    def search(self, query, top_k=BM25_TOP_K):
        tokenized_query = tokenize_vietnamese(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = scores.argsort()[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "chunk_id": self.chunk_ids[idx],
                    "score": float(scores[idx]),
                    "rank": len(results) + 1
                })
        return results


_searcher = None

def get_bm25_searcher():
    global _searcher
    if _searcher is None:
        _searcher = BM25Searcher()
    return _searcher