import json
import pickle
import faiss
import argparse


def create_corpus_meta(path_index: str, path_chunk: str, out_meta: str):
    """
    Create corpus_meta.pkl file from FAISS index and chunk corpus
    
    Args:
        path_index: Path to FAISS index file
        path_chunk: Path to chunk corpus JSON file
        out_meta: Output path to save corpus_meta.pkl
    """
    # 1) Load FAISS index to get total vectors
    print("Loading FAISS index...")
    index = faiss.read_index(path_index)
    N = index.ntotal
    print(f"Index vectors: {N}")

    # 2) Load corpus (ensure correct order when building index)
    print("Loading chunk corpus...")
    with open(path_chunk, "r", encoding="utf-8") as f:
        chunk_data = json.load(f)

    # 3) Build metadata
    print("Building metadata...")
    meta = []
    for i, item in enumerate(chunk_data):
        # Must have these two fields
        if "aid" not in item or "chunk_id" not in item:
            raise ValueError(f"Item {i} missing 'aid' or 'chunk_id'")
        aid = item["aid"]
        cid = item["chunk_id"]
        meta.append((aid, cid))

    print(f"Meta entries: {len(meta)}")

    # 4) Check count matches
    if len(meta) != N:
        raise ValueError(
            f"Meta length ({len(meta)}) differs from index.ntotal ({N}). "
            "Please check the order or number of chunks in corpus."
        )

    # 5) Save corpus_meta.pkl
    print(f"Saving metadata to {out_meta}...")
    with open(out_meta, "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"✅ Saved metadata to {out_meta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create corpus_meta.pkl from FAISS index and chunk corpus"
    )
    parser.add_argument(
        "--path_index",
        type=str,
        required=True,
        help="Path to FAISS index file"
    )
    parser.add_argument(
        "--path_chunk",
        type=str,
        required=True,
        help="Path to chunk corpus JSON file"
    )
    parser.add_argument(
        "--out_meta",
        type=str,
        required=True,
        help="Output path for corpus_meta.pkl"
    )
    
    args = parser.parse_args()
    
    create_corpus_meta(
        path_index=args.path_index,
        path_chunk=args.path_chunk,
        out_meta=args.out_meta
    )

