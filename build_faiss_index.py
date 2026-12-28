
import json
import torch
import faiss
import numpy as np
import argparse
import os
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm


def load_corpus(path_chunk: str):
    print("Loading chunk corpus...", flush=True)

    with open(path_chunk, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [item["content_Article"] for item in data]
    meta = [(item["aid"], item["chunk_id"]) for item in data]

    print(f"Loaded {len(texts)} chunks", flush=True)
    return texts, meta


def load_model(model_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"

    print(f"Loading model: {model_path}", flush=True)
    print(f"Device: {device}; FP16: {use_fp16}", flush=True)

    model = BGEM3FlagModel(
        model_path,
        use_fp16=use_fp16
    )

    print("Model loaded successfully!", flush=True)
    return model, device


def create_embeddings(texts, model, batch_size: int = 16):
    print(
        f"Creating dense embeddings with batch size {batch_size}...",
        flush=True
    )

    all_embeddings = []

    for i in tqdm(
        range(0, len(texts), batch_size),
        desc="Encoding batches"
    ):
        batch_texts = texts[i:i + batch_size]

        outputs = model.encode(
            batch_texts,
            batch_size=batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        batch_emb = np.asarray(
            outputs["dense_vecs"],
            dtype=np.float32
        )

        # Normalize vectors so inner product corresponds to cosine similarity.
        faiss.normalize_L2(batch_emb)

        all_embeddings.append(batch_emb)

    embeddings = np.vstack(all_embeddings)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    print(
        f"Created embeddings with shape: {embeddings.shape}",
        flush=True
    )

    return embeddings


def build_faiss_index(embeddings, output_path: str):
    print("Building FAISS index...", flush=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Saving FAISS index to {output_path}...", flush=True)
    faiss.write_index(index, output_path)

    print(f"Saved {index.ntotal} vectors to {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Build FAISS index using BGE-M3 dense embeddings"
    )

    parser.add_argument(
        "--path_chunk",
        type=str,
        required=True,
        help="Path to chunk corpus JSON file"
    )

    parser.add_argument(
        "--path_model",
        type=str,
        default="BAAI/bge-m3",
        help="Model path or Hugging Face model name"
    )

    parser.add_argument(
        "--output_index",
        type=str,
        required=True,
        help="Output FAISS index path"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for encoding"
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")

    texts, meta = load_corpus(args.path_chunk)

    if not texts:
        raise ValueError("Chunk corpus is empty!")

    model, device = load_model(args.path_model)

    embeddings = create_embeddings(
        texts,
        model,
        batch_size=args.batch_size
    )

    build_faiss_index(
        embeddings,
        args.output_index
    )

    print("\nDone! FAISS index created successfully.", flush=True)
    print(f"Vectors: {len(embeddings)}", flush=True)
    print(f"Embedding dimension: {embeddings.shape[1]}", flush=True)
    print(f"Device used: {device}", flush=True)

    print("\nNext step: create corpus metadata using:", flush=True)
    print(
        f"python retrieve\\dense\\create_corpus_meta.py "
        f"--path_index {args.output_index} "
        f"--path_chunk {args.path_chunk} "
        f"--out_meta retrieve\\dense\\corpus_meta.pkl",
        flush=True
    )


if __name__ == "__main__":
    main()