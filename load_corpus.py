"""Load corpus và xây dựng mapping aid → chunk_ids"""
import json
from collections import defaultdict
from config import CORPUS_PATH


def load_corpus(path=CORPUS_PATH):
    """Load corpus từ JSON"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_aid_to_chunks(corpus):
    """
    Xây dựng mapping: aid → [chunk_id, ...]
    Vì một article có thể có nhiều chunk.
    """
    aid_to_chunks = defaultdict(list)
    for item in corpus:
        aid = item["aid"]
        chunk_id = item["chunk_id"]
        aid_to_chunks[aid].append(chunk_id)
    return dict(aid_to_chunks)


def build_chunk_to_aid(corpus):
    """Mapping: chunk_id → aid"""
    return {item["chunk_id"]: item["aid"] for item in corpus}


def build_chunk_to_text(corpus):
    """Mapping: chunk_id → content"""
    return {item["chunk_id"]: item["content_Article"] for item in corpus}


if __name__ == "__main__":
    corpus = load_corpus()
    print(f"📖 Tổng số chunks: {len(corpus)}")
    
    aid_to_chunks = build_aid_to_chunks(corpus)
    print(f"📊 Tổng số articles: {len(aid_to_chunks)}")
    
    # Ví dụ
    print(f"\nVí dụ aid=3 có {len(aid_to_chunks[3])} chunks: {aid_to_chunks[3]}")