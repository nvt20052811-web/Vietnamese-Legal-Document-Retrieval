"""Rerank với BGE Reranker v2 m3"""
from sentence_transformers import CrossEncoder
from config import RERANKER_MODEL, RERANK_TOP_K


class BGEReranker:
    def __init__(self):
        print(f"🧠 Loading reranker: {RERANKER_MODEL}")
        self.model = CrossEncoder(RERANKER_MODEL, max_length=512)
    
    def rerank(self, query, candidates, top_k=RERANK_TOP_K):
        """
        candidates: List[{"chunk_id": str, "text": str}]
        """
        if not candidates:
            return []
        
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        
        sorted_cands = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        
        return [
            {"chunk_id": c["chunk_id"], "score": c["rerank_score"], "rank": i + 1}
            for i, c in enumerate(sorted_cands[:top_k])
        ]


_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = BGEReranker()
    return _reranker