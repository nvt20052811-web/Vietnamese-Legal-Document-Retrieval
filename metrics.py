"""Đánh giá retrieval theo aid (vì relevant_laws là aid)"""
import math
from typing import List, Set, Dict


def recall_at_k_by_aid(
    retrieved_chunk_ids: List[str],
    chunk_to_aid: Dict[str, int],
    relevant_aids: Set[int],
    k: int
) -> float:
    """
    Recall@K: Tỷ lệ aid relevant được tìm thấy trong top-K
    """
    retrieved_aids = set()
    for cid in retrieved_chunk_ids[:k]:
        aid = chunk_to_aid.get(cid)
        if aid is not None:
            retrieved_aids.add(aid)
    
    if not relevant_aids:
        return 1.0
    
    hits = retrieved_aids & relevant_aids
    return len(hits) / len(relevant_aids)


def mrr_by_aid(
    retrieved_chunk_ids: List[str],
    chunk_to_aid: Dict[str, int],
    relevant_aids: Set[int]
) -> float:
    """MRR: 1/rank của aid relevant đầu tiên"""
    for i, cid in enumerate(retrieved_chunk_ids):
        aid = chunk_to_aid.get(cid)
        if aid in relevant_aids:
            return 1.0 / (i + 1)
    return 0.0


class RetrievalEvaluator:
    def __init__(self, pipeline, chunk_to_aid):
        self.pipeline = pipeline
        self.chunk_to_aid = chunk_to_aid
    
    def evaluate(self, test_cases, k_values=[5, 10, 100]):
        """
        test_cases: List[{"question": str, "relevant_aids": Set[int]}]
        """
        metrics = {k: {"recall": []} for k in k_values}
        mrr_scores = []
        
        for case in test_cases:
            query = case["question"]
            relevant_aids = set(case["relevant_laws"])
            
            results = self.pipeline.retrieve(query, top_k=max(k_values))
            retrieved_ids = [r["chunk_id"] for r in results]
            
            for k in k_values:
                r_at_k = recall_at_k_by_aid(
                    retrieved_ids, self.chunk_to_aid, relevant_aids, k
                )
                metrics[k]["recall"].append(r_at_k)
            
            mrr_scores.append(
                mrr_by_aid(retrieved_ids, self.chunk_to_aid, relevant_aids)
            )
        
        summary = {
            f"Recall@{k}": sum(metrics[k]["recall"]) / len(test_cases)
            for k in k_values
        }
        summary["MRR"] = sum(mrr_scores) / len(test_cases)
        return summary