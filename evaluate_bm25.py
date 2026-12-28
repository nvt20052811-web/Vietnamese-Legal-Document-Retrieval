import json
import pickle
import os
import random
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)

TRAIN_PATH = os.path.join(ROOT_DIR, "data", "train.json")
CHUNK_CORPUS_PATH = os.path.join(
    ROOT_DIR, "data", "processed", "chunked", "chunk_corpus.json"
)
MODEL_PATH = os.path.join(
    ROOT_DIR, "retrieve", "sparse", "bm25_model.pkl"
)


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_SIZE = 1000
TOP_K_VALUES = [1, 5, 10, 50, 100]

RANDOM_SEED = 42


# ============================================================
# LOAD TRAIN DATA
# ============================================================

print("Loading train data...")

with open(TRAIN_PATH, "r", encoding="utf-8") as f:
    train_data = json.load(f)

print(f"Total queries: {len(train_data)}")


# Sample 1000 queries
random.seed(RANDOM_SEED)

if len(train_data) > SAMPLE_SIZE:
    eval_data = random.sample(train_data, SAMPLE_SIZE)
else:
    eval_data = train_data

print(f"Queries used for evaluation: {len(eval_data)}")


# ============================================================
# LOAD CHUNK CORPUS
# ============================================================

print("\nLoading chunk corpus...")

with open(CHUNK_CORPUS_PATH, "r", encoding="utf-8") as f:
    chunk_data = json.load(f)

print(f"Total chunks: {len(chunk_data)}")


# ============================================================
# BUILD AID -> CHUNK IDS MAPPING
# ============================================================

print("\nBuilding aid -> chunk_id mapping...")

aid_to_chunks = {}

for item in chunk_data:
    aid = item["aid"]
    chunk_id = item["chunk_id"]

    if aid not in aid_to_chunks:
        aid_to_chunks[aid] = []

    aid_to_chunks[aid].append(chunk_id)

print(f"Unique article IDs: {len(aid_to_chunks)}")


# ============================================================
# LOAD BM25 MODEL
# ============================================================

print("\nLoading BM25 model...")

with open(MODEL_PATH, "rb") as f:
    bm25_model = pickle.load(f)

print("BM25 model loaded.")


# ============================================================
# TOKENIZER
# ============================================================

import string
from underthesea import word_tokenize


number = [str(i) for i in range(1, 11)]

chars = list("abcdefghijklmnoprstuvxy─æ")

stop_word = number + chars + [
    "cß╗ºa", "v├á", "c├íc", "c├│", "─æ╞░ß╗úc",
    "theo", "tß║íi", "trong", "vß╗ü", "hoß║╖c",
    "ng╞░ß╗¥i", "n├áy", "khoßún", "cho", "kh├┤ng",
    "tß╗½", "phß║úi", "ng├áy", "viß╗çc", "sau",
    "─æß╗â", "─æß║┐n", "bß╗Ö", "vß╗¢i", "l├á",
    "n─âm", "khi", "sß╗æ", "tr├¬n", "kh├íc",
    "─æ├ú", "th├¼", "thuß╗Öc", "─æiß╗âm", "─æß╗ông",
    "do", "mß╗Öt", "bß╗ï", "v├áo", "lß║íi", "ß╗ƒ",
    "nß║┐u", "l├ám", "─æ├óy", "nh╞░", "─æ├│",
    "m├á", "n╞íi", "ΓÇ¥", "ΓÇ£"
]


def bm25_tokenizer(text):
    tokens = word_tokenize(text)

    tokens = [token.lower() for token in tokens]

    tokens = [
        token
        for token in tokens
        if token not in string.punctuation
    ]

    tokens = [
        token
        for token in tokens
        if token not in stop_word
    ]

    return tokens


# ============================================================
# METRIC STORAGE
# ============================================================

recall_hits = {
    k: 0 for k in TOP_K_VALUES
}

reciprocal_ranks = []

valid_queries = 0


# ============================================================
# EVALUATION
# ============================================================

print("\nStarting BM25 evaluation...\n")

for entry in tqdm(eval_data, desc="Evaluating BM25"):

    qid = entry["qid"]
    question = entry["question"]

    relevant_aids = set(entry["relevant_laws"])

    # Skip queries without ground truth
    if not relevant_aids:
        continue

    # Convert relevant aid -> relevant chunk IDs
    relevant_chunks = set()

    for aid in relevant_aids:
        if aid in aid_to_chunks:
            relevant_chunks.update(aid_to_chunks[aid])

    if not relevant_chunks:
        continue

    # Tokenize query
    tokenized_query = bm25_tokenizer(question)

    # BM25 scores
    scores = bm25_model.get_scores(tokenized_query)

    # Get ranking
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    # Convert indices -> chunk IDs
    ranked_chunks = [
        chunk_data[i]["chunk_id"]
        for i in ranked_indices
    ]

    # --------------------------------------------------------
    # Recall@K
    # --------------------------------------------------------

    for k in TOP_K_VALUES:

        top_k = set(ranked_chunks[:k])

        if relevant_chunks.intersection(top_k):
            recall_hits[k] += 1

    # --------------------------------------------------------
    # MRR
    # --------------------------------------------------------

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(ranked_chunks, start=1):

        if chunk_id in relevant_chunks:
            reciprocal_rank = 1.0 / rank
            break

    reciprocal_ranks.append(reciprocal_rank)

    valid_queries += 1


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("BM25 EVALUATION RESULTS")
print("=" * 60)

print(f"Queries evaluated: {valid_queries}")

print("\nRecall:")

for k in TOP_K_VALUES:

    recall = recall_hits[k] / valid_queries

    print(
        f"Recall@{k:<3}: "
        f"{recall:.4f} "
        f"({recall * 100:.2f}%)"
    )


# MRR

mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

print(f"\nMRR: {mrr:.4f}")

print("=" * 60)