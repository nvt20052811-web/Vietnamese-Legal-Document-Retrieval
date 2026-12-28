"""Cấu hình cho pipeline retrieval"""
import os

# Đường dẫn — điều chỉnh cho khớp với repo
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CORPUS_PATH = os.path.join(BASE_DIR, "data/processed/chunked/chunk_corpus.json")
TEST_PATH = os.path.join(BASE_DIR, "data/processed/test.json")

# Output cho indexes
INDEX_DIR = os.path.join(BASE_DIR, "indexes")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "bm25_index.pkl")
DENSE_INDEX_PATH = os.path.join(INDEX_DIR, "dense_index.faiss")
EMBEDDINGS_PATH = os.path.join(INDEX_DIR, "embeddings.npy")
CHUNK_META_PATH = os.path.join(INDEX_DIR, "chunk_meta.json")

# Model
BGE_M3_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

# Retrieval params
BM25_TOP_K = 100
DENSE_TOP_K = 100
RERANK_TOP_K = 10
RRF_K = 60

# Tách từ
USE_UNDERTHESEA = True