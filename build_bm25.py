"""Xây dựng BM25 index cho repo"""
import json
import pickle
import os
from pathlib import Path
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from config import CORPUS_PATH, BM25_INDEX_PATH, USE_UNDERTHESEA
from utils.load_corpus import load_corpus

if USE_UNDERTHESEA:
    from underthesea import word_tokenize


def tokenize_vietnamese(text):
    """Tách từ tiếng Việt"""
    if USE_UNDERTHESEA:
        return word_tokenize(text, format="text").split()
    return text.lower().split()


def build_bm25_index(corpus):
    print("📚 Đang tokenize corpus...")
    
    tokenized_corpus = []
    chunk_ids = []
    
    for item in tqdm(corpus, desc="Tokenizing"):
        text = item.get("content_Article", "")
        chunk_id = item["chunk_id"]
        
        tokens = tokenize_vietnamese(text)
        tokenized_corpus.append(tokens)
        chunk_ids.append(chunk_id)
    
    print(f"✅ Đã tokenize {len(tokenized_corpus)} chunks")
    print("🔨 Đang build BM25 index...")
    
    bm25 = BM25Okapi(tokenized_corpus)
    
    # Lưu
    Path(BM25_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "chunk_ids": chunk_ids,
        }, f)
    
    print(f"✅ Đã lưu BM25 index tại {BM25_INDEX_PATH}")
    return bm25, chunk_ids


if __name__ == "__main__":
    corpus = load_corpus()
    build_bm25_index(corpus)