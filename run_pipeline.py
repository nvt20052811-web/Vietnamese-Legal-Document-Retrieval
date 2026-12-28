"""Pipeline retrieval hoàn chỉnh"""
import json
from tqdm import tqdm

from config import CORPUS_PATH, TEST_PATH, RERANK_TOP_K
from utils.load_corpus import (
    load_corpus, build_chunk_to_aid, build_chunk_to_text
)
from retrieval.bm25_search import get_bm25_searcher
from retrieval.dense_search import get_dense_searcher
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.rerank import get_reranker
from evaluation.metrics import RetrievalEvaluator


class LegalRetrievalPipeline:
    def __init__(self):
        self.corpus = load_corpus()
        self.chunk_to_aid = build_chunk_to_aid(self.corpus)
        self.chunk_to_text = build_chunk_to_text(self.corpus)
        
        self.bm25 = None
        self.dense = None
        self.reranker = None
    
    def _ensure(self):
        if self.bm25 is None:
            self.bm25 = get_bm25_searcher()
        if self.dense is None:
            self.dense = get_dense_searcher()
        if self.reranker is None:
            self.reranker = get_reranker()
    
    def retrieve(self, query, top_k=RERANK_TOP_K, verbose=False):
        self._ensure()
        
        # Bước 1 & 2: BM25 + Dense
        if verbose:
            print("🔍 BM25 search...")
        bm25_res = self.bm25.search(query, top_k=100)
        
        if verbose:
            print("🔍 Dense search...")
        dense_res = self.dense.search(query, top_k=100)
        
        # Bước 3: RRF
        if verbose:
            print("🔗 Fusion...")
        fused = reciprocal_rank_fusion(bm25_res, dense_res)
        
        # Bước 4: Rerank
        if verbose:
            print("🎯 Rerank...")
        top_for_rerank = fused[:50]
        candidates = [
            {"chunk_id": r["chunk_id"], "text": self.chunk_to_text.get(r["chunk_id"], "")}
            for r in top_for_rerank
        ]
        
        final = self.reranker.rerank(query, candidates, top_k=top_k)
        
        for r in final:
            r["text"] = self.chunk_to_text.get(r["chunk_id"], "")
            r["aid"] = self.chunk_to_aid.get(r["chunk_id"])
        
        return final


if __name__ == "__main__":
    # Load test set
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_set = json.load(f)
    
    print(f"📝 Đã load {len(test_set)} test cases")
    
    # Khởi tạo pipeline
    pipeline = LegalRetrievalPipeline()
    
    # Test 1 câu
    sample = test_set[0]
    print(f"\n❓ Question: {sample['question']}")
    print(f"🎯 Relevant aids: {sample['relevant_laws']}")
    
    results = pipeline.retrieve(sample["question"], top_k=5, verbose=True)
    
    print("\n" + "="*60)
    print("KẾT QUẢ TOP-5:")
    print("="*60)
    for r in results:
        is_hit = "✅" if r["aid"] in set(sample["relevant_laws"]) else "❌"
        print(f"\n{is_hit} #{r['rank']} [Score: {r['score']:.4f}]")
        print(f"   Chunk ID: {r['chunk_id']} | Aid: {r['aid']}")
        print(f"   Text: {r['text'][:150]}...")
    
    # Đánh giá toàn bộ (tùy chọn, có thể mất thời gian)
    # evaluator = RetrievalEvaluator(pipeline, pipeline.chunk_to_aid)
    # test_cases = [
    #     {"question": t["question"], "relevant_laws": t["relevant_laws"]}
    #     for t in test_set[:100]
    # ]
    # print("\n📊 Evaluation:")
    # print(evaluator.evaluate(test_cases))