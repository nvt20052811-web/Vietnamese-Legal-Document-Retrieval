# Vietnamese Legal Document Retrieval

This repository contains our team’s solution for the **VLSP 2025 – DRILL Challenge**  
> *The Challenge of Deep Retrieval in the Expansive Legal Landscape*

Our system ranked **Top 11 on the private test leaderboard**.

![Leaderboard](scoreboard.png)

---

## Abstract

We propose a **hybrid retrieval pipeline** for Vietnamese legal documents, combining both **dense** and **sparse** models to search a large legal corpus.

At a high level:

1. **Hybrid Retrieval (Dense + Sparse)**  
   - Encode the user query with a dense model **BAAI/bge-m3** and search over a **FAISS** index.  
   - In parallel, perform **BM25** search over a sparse inverted index.  
   - Normalize and **ensemble** the two score streams to obtain a robust ranking.  
   - Keep the **Top 100** candidate passages for each query.

2. **Neural Reranking**  
   - Feed the Top 100 candidates into a cross-encoder reranker **BAAI/bge-reranker-v2-m3**
   - Produce a refined **Top 10** list of the most relevant passages.

3. **LLM-based Filtering (KEEP/DROP)**  
   - For each of the Top 10 passages, pass **(query, full passage context)** to a large language model  
     **Qwen/Qwen2.5-VL-32B-Instruct-AWQ**.  
   - The LLM acts as a **judge**, deciding whether to **KEEP** or **DROP** each passage based on its usefulness
     for answering the query.

The overall architecture is illustrated below:

![Architecture](architecture.png)


## Project Structure

```
Vietnamese-Legal-Document-Retrieval/
├── data/
│   ├── legal_corpus.json
│   ├── train.json
│   ├── public_test.json
│   ├── private_test.json
│   └── processed/
│       ├── corpus.json
│       ├── train.json
│       ├── test.json
│       └── chunked/
│           └── chunk_corpus.json
├── retrieve/
│   ├── dense/
│   │   ├── build_faiss_index.py      # Build FAISS index
│   │   ├── create_corpus_meta.py     # Create metadata
│   │   └── predict_bge.py            # Dense retrieval
│   └── sparse/
│       ├── create_model_bm25.py      # Build BM25 model
│       └── search.py                 # Sparse retrieval
├── utils/
│   ├── create_corpus.py              # Extract corpus
│   ├── chunk.py                      # Chunk documents
│   ├── split_data.py                 # Train/test split
│   ├── ensemble_with_bm25.py         # Ensemble methods
│   ├── evaluate.py                   # Evaluation
│   └── sort_qid.py                   # Sort results
└── results/                          # Retrieval outputs
```

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

**Key Libraries:**
- `faiss-cpu` or `faiss-gpu`: Vector similarity search
- `sentence-transformers`: BGE-M3 embedding model
- `rank_bm25`: BM25 algorithm
- `torch`: Deep learning framework
- `transformers`: Transformer models
- `langchain`: Text splitting utilities

##  Pipeline Workflow

### Step 1: Create Corpus

Extract articles from the raw legal corpus:

```bash
python utils/create_corpus.py \
  --input_path ./data/legal_corpus.json \
  --output_path ./data/processed/corpus.json
```

**Parameters:**
- `--input_path`: Path to raw legal corpus JSON (default: `./data/legal_corpus.json`)
- `--output_path`: Path to output corpus JSON (default: `./data/processed/corpus.json`)

**Output Format:**
```json
[
    {
        "aid": "article_id",
        "content_Article": "article content"
    }
]
```

### Step 2: Split Dataset

Split training data into train and test sets for evaluation:

```bash
python utils/split_data.py
```

**Input:** `data/train.json`

**Output:**
- `data/processed/train.json` (80% of data)
- `data/processed/test.json` (20% of data)

Split ratio: 80/20 with `random_seed=42` for reproducibility.

### Step 3: Chunk Corpus

Split corpus into smaller chunks to improve retrieval accuracy:

```bash
python utils/chunk.py \
  --input_path ./data/processed/corpus.json \
  --output_path ./data/processed/chunked/chunk_corpus.json
```

**Parameters:**
- `--input_path`: Path to corpus JSON (default: `./data/processed/corpus.json`)
- `--output_path`: Path to output chunked corpus (default: `./data/processed/chunked/chunk_corpus.json`)

**Chunking Configuration:**
- `chunk_size`: 400 words per chunk
- `chunk_overlap`: 50 words overlap between chunks
- Chunk ID format: `{article_id}_{chunk_index}`

**Output Format:**
```json
[
    {
        "aid": "article_id",
        "chunk_id": "article_id_0",
        "content_Article": "chunk content"
    }
]
```

### Step 4: Sparse Retrieval (BM25)

#### 4.1. Build BM25 Model

Create and save BM25 model from chunk corpus:

```bash
cd retrieve/sparse
python create_model_bm25.py
```

This script builds a BM25 index from the chunked corpus and saves it for later use.

#### 4.2. BM25 Search

Perform sparse retrieval using BM25:

```bash
python search.py
```

**Output:** 
- `results/test/bm25_512_test.json`
- `results/private_test/bm25_512_private_test.json`

**Output Format:**
```json
[
    {
        "qid": "query_id",
        "top_chunks": [
            {"chunk_id": "article_id_0", "score": 15.23},
            {"chunk_id": "article_id_1", "score": 12.45}
        ]
    }
]
```

### Step 5: Dense Retrieval (BGE-M3)

#### 5.1. Build FAISS Index

Create embeddings and build FAISS index:

```bash
python retrieve/dense/build_faiss_index.py \
  --path_chunk ./data/processed/chunked/chunk_corpus.json \
  --path_model BAAI/bge-m3 \
  --output_index ./corpus_index.bin \
  --batch_size 16
```

**Parameters:**
- `--path_chunk`: Path to chunk corpus JSON (required)
- `--path_model`: Model name or path (default: `BAAI/bge-m3`)
- `--output_index`: Output path for FAISS index (required)
- `--batch_size`: Batch size for encoding (default: 16)

**Supported Models:**
- `BAAI/bge-m3`: Multilingual BGE model (recommended)
- `intfloat/multilingual-e5-large`: E5 large model
- Any other SentenceTransformer-compatible model

#### 5.2. Create Metadata

Create metadata mapping from FAISS index to corpus:

```bash
python retrieve/dense/create_corpus_meta.py \
  --path_index ./corpus_index.bin \
  --path_chunk ./data/processed/chunked/chunk_corpus.json \
  --out_meta ./corpus_meta.pkl
```

**Parameters:**
- `--path_index`: Path to FAISS index file (required)
- `--path_chunk`: Path to chunk corpus JSON (required)
- `--out_meta`: Output path for metadata pickle file (required)

#### 5.3. Dense Retrieval Prediction

Perform dense retrieval using BGE model:

```bash
python retrieve/dense/predict_bge.py \
  --path_test ./data/processed/test.json \
  --path_index ./corpus_index.bin \
  --path_meta ./corpus_meta.pkl \
  --path_model BAAI/bge-m3 \
  --output_file ./results/test/bge_test.json \
  --topk 100
```

**Parameters:**
- `--path_test`: Path to test queries JSON (required)
- `--path_index`: Path to FAISS index (required)
- `--path_meta`: Path to corpus metadata (required)
- `--path_model`: Model name or path (default: `BAAI/bge-m3`)
- `--output_file`: Output file for results (required)
- `--topk`: Number of top results to retrieve (default: 100)

**Output:**
- `results/test/bge_test.json`
- `results/private_test/bge_private_test.json`



### Step 6: Hybrid Ensemble (BGE-M3 + BM25)

Combine results from dense retrieval (BGE-M3 + FAISS) and sparse retrieval (BM25) for more stable ranking:

```bash
python utils/ensemble_with_bm25.py
```

**Ensemble Configuration:**

In the script, configure input file pairs and ensemble methods:

```python
ENSEMBLE_METHOD = "product_rank"  # 'sum' | 'product' | 'product_rank'

custom_pairs = [
    {
        "model": "bge_512_private_test.json",           # dense results
        "model_weight": 1.0,
        "bm25": "bm25_512_private_test.json",           # sparse results
        "bm25_weight": 1.0,
        "output": "ensemble_bge_512_bm25_private_test.json",
    }
]
```

**Ensemble Methods:**
- `sum`: Min-max normalize then weighted sum
- `product`: Direct score multiplication  
- `product_rank` (recommended): Combines product with ranking information

**Output:**
- `results/test/ensemble_bge_512_bm25_test.json`
- `results/private_test/ensemble_bge_512_bm25_private_test.json`

### Step 7: Evaluation on Dev/Test Set

Evaluate retrieval quality on dev/test set (not VLSP private test):

```bash
python utils/evaluate.py
```

**Evaluation Configuration:**

```python
TOPK = 3  # Number of top-k documents for F2 calculation

PRED_PATHS = {
    "bge_model": "results/test/bge_512_test.json",
    "bm25_model": "results/test/bm25_512_test.json", 
    "ensemble": "results/test/ensemble_bge_512_bm25_test.json",
}
```

Uses Macro F2-score on top-K documents for each query.

**Example Output:**
```
Loaded ground-truth for 500 queries from data/processed/test.json
Using TOPK = 3

bge_model: 0.7523
bm25_model: 0.7234
ensemble: 0.7891
```

### Step 8: Neural Reranking with Cross-Encoder

Rerank the ensemble results (Top 100 chunks/query) using **BAAI/bge-reranker-v2-m3** cross-encoder to obtain the Top 10 most relevant passages:

```bash
python retrieve/rerank/bge_reranker_v2_m3.py \
  --input-ensemble ensemble_bge_512_bm25_private_test.json \
  --input-test data/private_test.json \
  --corpus-json data/processed/chunked/chunk_corpus.json \
  --part 0 \
  --out-prefix rerank_bgem3_private_test_part \
  --batch-size 1024
```

**Parameters:**
- `--input-ensemble`: Ensemble results file (default: `ensemble_bge_512_bm25_private_test.json`)
- `--input-test`: Test queries file (default: `data/private_test.json`)
- `--corpus-json`: Chunked corpus file (default: `data/processed/chunked/chunk_corpus.json`)
- `--part`: Part index to process (required)
- `--out-prefix`: Output file prefix (default: `private_search_rerank_bgem3_bge2m3_part`)
- `--batch-size`: Batch size for CrossEncoder prediction (default: 16384)

**Process:**
1. For each query, take Top 100 chunks from ensemble file
2. Create (query, chunk_text) pairs and feed to CrossEncoder
3. Get new scores, sort descending, keep Top 10 chunks/query

**Output Format:**
```json
[
  {
    "qid": "query_id",
    "top_chunks": [
      {"chunk_id": "article_id_0", "score": 8.73},
      {"chunk_id": "article_id_1", "score": 7.91}
    ]
  }
]
```

### Step 9: LLM-based Filtering (Qwen KEEP/DROP)

Use **Qwen/Qwen2.5-32B-Instruct-AWQ** as a "judge" to decide KEEP/DROP for each passage in the Top 10:

```bash
python retrieve/rerank/QWEN_for_scoring_query.py \
  --input-json rerank_bgem3_private_test_top10.json \
  --corpus-json data/processed/chunked/chunk_corpus.json \
  --output-json final_llm_filtered.json \
  --output-csv final_llm_filtered_keep.csv \
  --keep-threshold 75 \
  --alpha 0.6
```

**Parameters:**
- `--input-json`: Reranked results file (required when --skip-split is used)
- `--corpus-json`: Chunked corpus file (default: `data/processed/chunked/chunk_corpus.json`)
- `--output-json`: Output JSON file (default: `results.json`)
- `--output-csv`: Output CSV file for KEEP only (default: `results_keep.csv`)
- `--keep-threshold`: Threshold for KEEP decision (default: 75)
- `--alpha`: Weight for LLM score in final score (default: 0.6)

**Input Format per Sample:**
- `query`: User question
- `content`: Full context of a chunk in corpus

**LLM Response Format:**
```json
{"decision": "KEEP", "score": 87, "reason": "provides direct legal regulation answering the question"}
```

**Decision Logic:**
- KEEP only when passage truly supports answering the question (regulations, definitions, legal clauses, guidance)
- Optional: Combine with normalized retrieval scores:
  ```
  final_score = α × LLM_score + (1-α) × retrieval_score_norm
  ```
- Apply threshold to final_score for KEEP/DROP decision (e.g., ≥ 0.6 → KEEP)

**Output Files:**
- **JSON**: Contains full information (qid, query, all chunks + decisions)
- **CSV**: Contains only KEEP rows - convenient for analysis or as input for answer generation













