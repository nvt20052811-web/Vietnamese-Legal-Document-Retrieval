#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script:
  - (Tuỳ chọn) split 1 file JSON lớn thành N phần (giữ nguyên thứ tự).
  - Chạy Qwen2.5-Instruct-AWQ để quyết định KEEP/DROP cho từng passage.
  - Hỗn hợp điểm LLM + Retrieval (optional) và xuất JSON + CSV (chỉ KEEP).

Usage cơ bản (giống notebook gốc):

python qwen_filter_keep_drop.py \
  --source-json /kaggle/input/vlsp-final/top10_with_content_gwen.json \
  --num-parts 8 \
  --splits-dir /kaggle/working/splits8 \
  --part-idx 8 \
  --output-json /kaggle/working/results_part08.json \
  --output-csv /kaggle/working/results_keep_part08.csv

Nếu bạn đã có file split sẵn, chỉ cần:

python qwen_filter_keep_drop.py \
  --input-json /kaggle/working/splits8/top10_with_content_gwen_part08.json \
  --skip-split \
  --output-json /kaggle/working/results_part08.json \
  --output-csv /kaggle/working/results_keep_part08.csv
"""

import argparse
import os
import json
import re
import time
import gc
import csv
from typing import List, Dict, Any, Tuple
from pathlib import Path

import torch
from transformers import AutoTokenizer
from awq import AutoAWQForCausalLM

# =========================
#  Global config placeholders (sẽ set trong main từ argparse)
# =========================
MODEL_ID = "Qwen/Qwen2.5-32B-Instruct-AWQ"
LOCAL_MODEL_DIR = ""
USE_LOCAL = False

MAX_WORDS_PER_PASSAGE = 2000
MAX_CHARS_PER_PASSAGE = 12000
MAX_NEW_TOKENS = 96

KEEP_THRESHOLD = 75
MIX_RETRIEVAL = True
ALPHA = 0.6
FINAL_KEEP_THRESHOLD = 0.6

CKPT_PATH = "_result_ckpt.json"
FLUSH_EVERY_Q = 5
CLEAR_CACHE_EVERY_Q = 20

TEST_N = 0

offload_dir = "offload"


# =========================
#  (1) Split JSON utility
# =========================
def split_json_into_parts(source_json: str, num_parts: int, output_dir: str) -> str:
    """
    Split source_json (list) thành num_parts phần, lưu vào output_dir.
    Trả về đường dẫn manifest.json.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    src_path = Path(source_json)
    assert src_path.exists(), f"Không tìm thấy {source_json}"

    with src_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("File đầu vào phải là danh sách (list) các đối tượng.")

    n = len(data)
    print(f"[SPLIT] Tổng phần tử: {n}, num_parts={num_parts}")

    base = n // num_parts
    rem = n % num_parts

    def part_bounds(i: int) -> Tuple[int, int]:
        # i: 0..num_parts-1
        start = i * base + min(i, rem)
        end = start + base + (1 if i < rem else 0)
        return start, end

    parts_meta = []
    stem = src_path.stem

    for i in range(num_parts):
        s, e = part_bounds(i)
        part = data[s:e]
        out_path = output_dir_path / f"{stem}_part{i+1:02d}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False, indent=2)
        print(f"[SPLIT] Part {i+1}/{num_parts}: [{s}:{e}] → {len(part)} items → {out_path}")
        parts_meta.append({
            "index": i + 1,
            "start": s,
            "end": e,
            "count": len(part),
            "path": str(out_path)
        })

    manifest = {
        "source": str(src_path),
        "total": n,
        "num_parts": num_parts,
        "parts": parts_meta
    }
    manifest_path = output_dir_path / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[SPLIT] Đã lưu manifest: {manifest_path}")
    return str(manifest_path)


# =========================
#  (2) Utils
# =========================
def truncate_to_words(text: str, max_words: int = None) -> str:
    if max_words is None:
        max_words = MAX_WORDS_PER_PASSAGE
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    if len(text) > MAX_CHARS_PER_PASSAGE:
        text = text[:MAX_CHARS_PER_PASSAGE]
    return text


def build_messages_vi(query: str, passage: str) -> List[Dict[str, str]]:
    system = (
        "Bạn là trợ lý chấm lọc thông tin rất nghiêm ngặt.\n"
        "Nhiệm vụ: Dựa trên CÂU HỎI và MỘT ĐOẠN VĂN (tiếng Việt, căn cứ theo luật Việt Nam), "
        "hãy quyết định đoạn văn có HỮU ÍCH cho việc trả lời câu hỏi hay không.\n"
        "YÊU CẦU BẮT BUỘC:\n"
        "1) Chỉ trả về JSON THUẦN, MỘT DÒNG, không có chữ nào khác, không markdown.\n"
        "2) Dùng đúng khóa: decision (KEEP|DROP), score (0-100, số nguyên), reason (≤40 từ, KHÔNG chứa dấu \").\n"
        "Ví dụ: {\"decision\":\"KEEP\",\"score\":87,\"reason\":\"dẫn điều luật trực tiếp trả lời câu hỏi\"}\n"
        "Bảo thủ: chỉ KEEP khi đoạn văn trực tiếp hỗ trợ trả lời (quy định, định nghĩa, điều khoản, hướng dẫn pháp lý...)."
    )
    user = (
        f"CÂU HỎI:\n{query}\n\n"
        f"ĐOẠN VĂN:\n{passage}\n\n"
        "TRẢ LỜI NGAY JSON MỘT DÒNG:\n"
        "{\"decision\":\"KEEP|DROP\",\"score\":0-100,\"reason\":\"...\"}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _sanitize_quotes(s: str) -> str:
    s = s.replace("“", "\"").replace("”", "\"").replace("‟", "\"")
    s = s.replace("’", "'").replace("´", "'").replace("`", "'")
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
    return s


def cut_to_first_json_block(s: str) -> str:
    s = _sanitize_quotes(s)
    i = s.find("{")
    if i == -1:
        return s
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i:j+1]
    return s


def parse_first_json(text: str) -> Dict[str, Any]:
    text = _sanitize_quotes(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1].strip()
        try:
            obj = json.loads(candidate)
            dec = str(obj.get("decision", "")).upper() or "DROP"
            if dec not in ("KEEP", "DROP"):
                dec = "DROP"
            score = int(obj.get("score", 0))
            reason = str(obj.get("reason", ""))[:300]
            return {
                "decision": dec,
                "score": max(0, min(100, score)),
                "reason": reason,
            }
        except Exception:
            pass

    # Fallback regex
    m_dec = re.search(r'decision\s*:\s*"?\b(KEEP|DROP)\b"?', text, flags=re.I)
    decision = m_dec.group(1).upper() if m_dec else "DROP"

    m_score = re.search(r'score\s*:\s*(\d{1,3})', text)
    score = int(m_score.group(1)) if m_score else 0
    score = max(0, min(100, score))

    m_reason_q = re.search(r'reason\s*:\s*"([^"]{0,400})"', text, flags=re.S)
    if m_reason_q:
        reason = m_reason_q.group(1)
    else:
        m_reason_loose = re.search(r'reason\s*:\s*([^\n\r}]{0,400})', text, flags=re.S)
        reason = (m_reason_loose.group(1).strip() if m_reason_loose else "")
    reason = reason.replace('"', '').strip()
    if len(reason) > 300:
        reason = reason[:300]

    return {
        "decision": decision,
        "score": score,
        "reason": reason or "Parsed by fallback",
    }


def minmax_norm(xs: List[float]) -> List[float]:
    if not xs:
        return []
    lo, hi = min(xs), max(xs)
    if hi <= lo:
        return [0.0] * len(xs)
    return [(x - lo) / (hi - lo) for x in xs]


def decide_keep(llm_score: int, retr_norm: float) -> Tuple[bool, float]:
    llm_s = llm_score / 100.0
    if MIX_RETRIEVAL:
        final_s = ALPHA * llm_s + (1 - ALPHA) * retr_norm
        return final_s >= FINAL_KEEP_THRESHOLD, final_s
    else:
        return llm_score >= KEEP_THRESHOLD, llm_s


# =========================
#  (3) Model loading
# =========================
def try_load_multi_gpu(path_or_id: str, per_gpu_gib: int, max_seq_len: int):
    max_memory = {i: f"{per_gpu_gib}GiB" for i in range(torch.cuda.device_count())}
    max_memory["cpu"] = "64GiB"
    print(f"→ Attempt: multi-GPU device_map=auto | per_gpu={per_gpu_gib}GiB | max_seq_len={max_seq_len}")
    m = AutoAWQForCausalLM.from_quantized(
        path_or_id,
        device_map="auto",
        max_memory=max_memory,
        offload_folder=offload_dir,
        fuse_layers=True,
        trust_remote_code=True,
        safetensors=True,
        max_seq_len=max_seq_len,
    )
    return m


def load_awq_quantized_robust(path_or_id: str):
    num_gpu = torch.cuda.device_count()
    print("GPUs:", num_gpu)
    for i in range(num_gpu):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name} ({props.total_memory//(1024**3)} GiB)")

    if num_gpu >= 2:
        attempts = [
            (13, 3072), (12, 3072), (12, 2560),
            (11, 2560), (11, 2048), (10, 2048),
            (13, 1024),
        ]
        for per_gpu_gib, msl in attempts:
            try:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                m = try_load_multi_gpu(path_or_id, per_gpu_gib, msl)
                print(f"✓ Loaded (multi-GPU) per_gpu={per_gpu_gib}GiB, max_seq_len={msl}.")
                return m, torch.device("cuda:0")
            except Exception as e:
                print(f"  ↳ Fail: per_gpu={per_gpu_gib}GiB, max_seq_len={msl} → {type(e).__name__}: {e}")

        raise RuntimeError("❌ Hết phương án multi-GPU cho 32B. Hãy đổi sang 14B/7B.")

    if num_gpu == 1:
        try:
            m = AutoAWQForCausalLM.from_quantized(
                path_or_id,
                device_map="auto",
                max_memory={0: "13GiB", "cpu": "64GiB"},
                offload_folder=offload_dir,
                fuse_layers=True,
                trust_remote_code=True,
                safetensors=True,
                max_seq_len=3072,
            )
            print("✓ Loaded (single-GPU + CPU offload).")
            return m, torch.device("cuda:0")
        except Exception as e:
            print("Single-GPU load failed → CPU only. Reason:", repr(e))

    print("→ Try CPU-only (chậm)…")
    m = AutoAWQForCausalLM.from_quantized(
        path_or_id,
        device="cpu",
        fuse_layers=True,
        trust_remote_code=True,
        safetensors=True,
        max_seq_len=2048,
    )
    print("✓ Loaded (CPU).")
    return m, torch.device("cpu")


def get_model_and_tokenizer():
    # reuse global nếu đã load
    try:
        _ = model; _ = tok; _ = primary_device
        print("✓ Reuse model/tokenizer từ RAM.")
        return model, tok, primary_device
    except NameError:
        pass

    model_path = LOCAL_MODEL_DIR if USE_LOCAL else MODEL_ID
    print("→ Loading:", model_path)
    model_, primary_device_ = load_awq_quantized_robust(model_path)
    tok_ = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    if tok_.pad_token_id is None and tok_.eos_token_id is not None:
        tok_.pad_token_id = tok_.eos_token_id

    globals()["model"] = model_
    globals()["tok"] = tok_
    globals()["primary_device"] = primary_device_
    return model_, tok_, primary_device_


# =========================
#  (4) Inference
# =========================
@torch.inference_mode()
def judge_keep_drop(model, tok, device, query: str, passage: str) -> Dict[str, Any]:
    passage = truncate_to_words(passage)
    messages = build_messages_vi(query, passage)

    input_ids = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)

    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
        return_dict_in_generate=True,
    )
    gen_ids = out.sequences[0, input_ids.shape[-1]:]
    out_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    out_text = cut_to_first_json_block(out_text)
    return parse_first_json(out_text)


def process_items(items: List[Dict[str, Any]], *, label: str) -> List[Dict[str, Any]]:
    model, tok, device = get_model_and_tokenizer()
    print(f"Primary device for inputs: {device}")

    results_all: List[Dict[str, Any]] = []
    start_time = time.time()

    for qi, item in enumerate(items, 1):
        qid = item.get("qid")
        query = item.get("query", "")
        res = item.get("results", []) or []

        retr = [float(r.get("score", 0.0)) for r in res]
        retr_norm = minmax_norm(retr) if MIX_RETRIEVAL else [0.0] * len(res)

        new_results = []
        for i, r in enumerate(res):
            cid = r.get("chunk_id")
            sc = float(r.get("score", 0.0))
            content = r.get("content", "") or ""

            try:
                verdict = judge_keep_drop(model, tok, device, query, content)
                keep_flag, final_s = decide_keep(
                    verdict.get("score", 0),
                    retr_norm[i] if i < len(retr_norm) else 0.0,
                )
            except Exception as e:
                verdict = {"decision": "DROP", "score": 0, "reason": f"error: {type(e).__name__}"}
                keep_flag, final_s = False, 0.0

            new_results.append({
                "chunk_id": cid,
                "retrieval_score": sc,
                "llm_decision": verdict.get("decision"),
                "llm_score": verdict.get("score"),
                "reason": verdict.get("reason"),
                "final_score": round(float(final_s), 4),
                "keep": bool(keep_flag),
                "content": truncate_to_words(content),
            })

        kept = sum(1 for r in new_results if r["keep"])
        dropped = len(new_results) - kept
        print(f"[{label}] {qi}/{len(items)} qid={qid} → KEEP={kept}, DROP={dropped}")

        results_all.append({
            "qid": qid,
            "query": query,
            "kept_count": kept,
            "drop_count": dropped,
            "results": new_results,
        })

        if qi % FLUSH_EVERY_Q == 0:
            try:
                with open(CKPT_PATH, "w", encoding="utf-8") as f:
                    json.dump({"items": results_all}, f, ensure_ascii=False, indent=2)
                print(f"[CKPT] {qi}/{len(items)} đã ghi tạm → {CKPT_PATH}")
            except Exception as e:
                print(f"[CKPT] ghi tạm lỗi: {e}")

        if (qi % CLEAR_CACHE_EVERY_Q == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    elapsed = (time.time() - start_time) / 60
    print(f"Hoàn tất {label}: {len(results_all)} qid trong ~{elapsed:.1f} phút.")
    return results_all


def save_outputs(
    results_all: List[Dict[str, Any]],
    json_path: str,
    csv_path: str,
    *,
    is_test: bool,
):
    meta = {
        "model": (LOCAL_MODEL_DIR if USE_LOCAL else MODEL_ID).split("/")[-1],
        "quantization": "AWQ 4-bit",
        "gpus": torch.cuda.device_count(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "keep_threshold_llm": KEEP_THRESHOLD,
        "mix_retrieval": MIX_RETRIEVAL,
        "alpha_llm": ALPHA if MIX_RETRIEVAL else None,
        "test_run": bool(is_test),
        "test_n": (TEST_N if is_test else None),
    }
    out_obj = {"meta": meta, "items": results_all}

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print("Saved JSON:", json_path)

    # CSV chỉ các dòng KEEP
    rows = []
    for it in results_all:
        qid = it["qid"]
        query = it["query"]
        for r in it["results"]:
            if r["keep"]:
                rows.append({
                    "qid": qid,
                    "chunk_id": r["chunk_id"],
                    "retrieval_score": r["retrieval_score"],
                    "llm_score": r["llm_score"],
                    "final_score": r["final_score"],
                    "reason": r["reason"],
                    "content": (r.get("content", "")[:300].replace("\n", " ") if r.get("content") else ""),
                })

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved CSV:", csv_path, "—", len(rows), "KEEP rows")
    else:
        print("Không có dòng KEEP nào — bỏ qua xuất CSV cho file:", csv_path)


# =========================
#  (5) Argparse
# =========================
def build_arg_parser():
    p = argparse.ArgumentParser(
        description="Filter KEEP/DROP cho passages bằng Qwen2.5-Instruct-AWQ + (optional) split JSON thành nhiều phần."
    )

    # ---- Split config ----
    p.add_argument(
        "--source-json",
        type=str,
        default="top10_with_content_gwen.json",
        help="File JSON gốc (list) để split thành nhiều phần.",
    )
    p.add_argument(
        "--num-parts",
        type=int,
        default=8,
        help="Số phần muốn split.",
    )
    p.add_argument(
        "--splits-dir",
        type=str,
        default="splits8",
        help="Thư mục lưu các file split.",
    )
    p.add_argument(
        "--skip-split",
        action="store_true",
        help="Nếu đặt cờ này, sẽ bỏ qua bước split source-json.",
    )
    p.add_argument(
        "--part-idx",
        type=int,
        default=8,
        help="Chọn phần (1-based) sau khi split để chạy lọc.",
    )
    p.add_argument(
        "--input-json",
        type=str,
        default=None,
        help="File JSON đã chuẩn bị sẵn để chạy lọc. Nếu set, sẽ dùng trực tiếp và bỏ qua part-idx.",
    )

    # ---- Model config ----
    p.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-32B-Instruct-AWQ",
        help="Model AWQ trên HuggingFace, ví dụ Qwen/Qwen2.5-32B-Instruct-AWQ.",
    )
    p.add_argument(
        "--local-model-dir",
        type=str,
        default="models/qwen25-32b-instruct-awq",
        help="Thư mục local chứa model AWQ (nếu có).",
    )
    p.add_argument(
        "--force-remote",
        action="store_true",
        help="Luôn dùng model-id trên HF, bỏ qua local-model-dir.",
    )
    p.add_argument(
        "--offload-dir",
        type=str,
        default="offload",
        help="Thư mục offload khi dùng device_map=auto.",
    )

    # ---- Filtering config ----
    p.add_argument(
        "--max-words-per-passage",
        type=int,
        default=2000,
        help="Giới hạn số từ mỗi passage.",
    )
    p.add_argument(
        "--max-chars-per-passage",
        type=int,
        default=12000,
        help="Giới hạn số ký tự mỗi passage.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
        help="max_new_tokens khi generate JSON quyết định.",
    )
    p.add_argument(
        "--keep-threshold",
        type=int,
        default=75,
        help="Ngưỡng KEEP nếu KHÔNG trộn retrieval.",
    )
    p.add_argument(
        "--no-mix-retrieval",
        action="store_true",
        help="Tắt trộn điểm retrieval, chỉ dùng score LLM.",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="ALPHA trong final = ALPHA*LLM + (1-ALPHA)*RetrievalNorm.",
    )
    p.add_argument(
        "--final-keep-threshold",
        type=float,
        default=0.6,
        help="Ngưỡng KEEP khi MIX_RETRIEVAL=True.",
    )

    # ---- Checkpoint / GPU cache ----
    p.add_argument(
        "--ckpt-path",
        type=str,
        default="_result_ckpt.json",
        help="Đường dẫn file checkpoint tạm.",
    )
    p.add_argument(
        "--flush-every-q",
        type=int,
        default=5,
        help="Ghi checkpoint tạm mỗi N câu hỏi.",
    )
    p.add_argument(
        "--clear-cache-every-q",
        type=int,
        default=20,
        help="Xả cache GPU mỗi N câu hỏi.",
    )

    # ---- Run mode (test/full) ----
    p.add_argument(
        "--test-n",
        type=int,
        default=0,
        help="Số lượng mẫu chạy test trước khi full (0 = bỏ qua test).",
    )
    p.add_argument(
        "--run-full-after-test",
        action="store_true",
        help="Nếu set, sẽ chạy full sau khi test xong.",
    )

    # ---- Output paths ----
    p.add_argument(
        "--output-json",
        type=str,
        default="results.json",
        help="File JSON output full.",
    )
    p.add_argument(
        "--output-csv",
        type=str,
        default="results_keep.csv",
        help="File CSV chỉ chứa KEEP cho full.",
    )
    p.add_argument(
        "--test-output-json",
        type=str,
        default="results_test.json",
        help="File JSON output cho test.",
    )
    p.add_argument(
        "--test-output-csv",
        type=str,
        default="results_test_keep.csv",
        help="File CSV chỉ KEEP cho test.",
    )

    return p


# =========================
#  (6) Main
# =========================
def main():
    global MODEL_ID, LOCAL_MODEL_DIR, USE_LOCAL
    global MAX_WORDS_PER_PASSAGE, MAX_CHARS_PER_PASSAGE, MAX_NEW_TOKENS
    global KEEP_THRESHOLD, MIX_RETRIEVAL, ALPHA, FINAL_KEEP_THRESHOLD
    global CKPT_PATH, FLUSH_EVERY_Q, CLEAR_CACHE_EVERY_Q, TEST_N, offload_dir

    parser = build_arg_parser()
    args = parser.parse_args()

    # ---- Apply config từ args ----
    MODEL_ID = args.model_id
    LOCAL_MODEL_DIR = args.local_model_dir
    USE_LOCAL = (not args.force_remote) and bool(args.local_model_dir) and os.path.isdir(args.local_model_dir)

    MAX_WORDS_PER_PASSAGE = args.max_words_per_passage
    MAX_CHARS_PER_PASSAGE = args.max_chars_per_passage
    MAX_NEW_TOKENS = args.max_new_tokens

    KEEP_THRESHOLD = args.keep_threshold
    MIX_RETRIEVAL = not args.no_mix_retrieval
    ALPHA = args.alpha
    FINAL_KEEP_THRESHOLD = args.final_keep_threshold

    CKPT_PATH = args.ckpt_path
    FLUSH_EVERY_Q = args.flush_every_q
    CLEAR_CACHE_EVERY_Q = args.clear_cache_every_q
    TEST_N = args.test_n

    offload_dir = args.offload_dir
    os.makedirs(offload_dir, exist_ok=True)

    # ---- Torch / CUDA tweaks ----
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Using local model dir?", USE_LOCAL, "→", (LOCAL_MODEL_DIR if USE_LOCAL else "Remote / HF Hub"))
    print("Offload dir:", offload_dir)

    # ---- Chuẩn bị file input để lọc ----
    if args.input_json:
        dataset_path = Path(args.input_json)
        print("[DATA] Dùng trực tiếp input-json:", dataset_path)
    else:
        if not args.skip_split:
            split_json_into_parts(args.source_json, args.num_parts, args.splits_dir)
        stem = Path(args.source_json).stem
        dataset_path = Path(args.splits_dir) / f"{stem}_part{args.part_idx:02d}.json"
        print(f"[DATA] Dùng file split: {dataset_path}")

    assert dataset_path.exists(), f"Không tìm thấy file input: {dataset_path}"

    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("File đầu vào phải là danh sách các đối tượng Q&A (list).")

    # ---- Test run ----
    if TEST_N and TEST_N > 0:
        subset = data[:TEST_N]
        print(f"\n===== RUN TEST ({TEST_N} mẫu) =====")
        test_results = process_items(subset, label="TEST")
        save_outputs(
            test_results,
            json_path=args.test_output_json,
            csv_path=args.test_output_csv,
            is_test=True,
        )

    # ---- Full run ----
    if (not TEST_N) or args.run_full_after_test:
        print("\n===== RUN FULL =====")
        full_results = process_items(data, label="FULL")
        save_outputs(
            full_results,
            json_path=args.output_json,
            csv_path=args.output_csv,
            is_test=False,
        )
    else:
        print("\nBỏ qua chạy FULL (run-full-after-test không được bật và đã test).")


if __name__ == "__main__":
    main()
