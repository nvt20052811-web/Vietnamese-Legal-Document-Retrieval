"""Reciprocal Rank Fusion"""
from config import RRF_K


def reciprocal_rank_fusion(bm25_results, dense_results, k=RRF_K):
    """
    RRF: s(q,d) = Σ 1/(k + rank(q,d))
    """
    scores = {}
    
    for item in bm25_results:
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + item["rank"])
    
    for item in dense_results:
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + item["rank"])
    
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    return [
        {"chunk_id": cid, "score": s, "rank": i + 1}
        for i, (cid, s) in enumerate(sorted_items)
    ]