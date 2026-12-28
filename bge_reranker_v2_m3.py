#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
from pathlib import Path

import math
import torch
from tqdm.auto import tqdm
from sentence_transformers import CrossEncoder


def download_with_gdown(url: str, output: str):
    """
    Tải file bằng gdown nếu có url và gdown được cài.
    """
    if not url:
        return
    try:
        import gdown
    except ImportError:
        print("⚠️ gdown chưa được cài, bỏ qua bước download.")
        return

    print(f"🔽 Đang tải file từ {url} → {output}")
    gdown.download(url, output, fuzzy=True)
    print("✅ Tải xong.")


def split_and_check_parts(
    input_test: str,
    input_ensemble: str,
    out_dir: str,
    num_parts: int,
    prefix_test: str,
    prefix_ensemble: str,
):
    """
    1) Đọc private_test.json + ensemble json
    2) Chia thành num_parts phần
    3) Ghi ra các file part
    4) Kiểm tra QID khớp giữa test và ensemble cho từng part
    """
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    # 1) Đọc test để lấy n và chỉ số chia
    test_data = json.loads(Path(input_test).read_text(encoding="utf-8"))
    n = len(test_data)

    NUM_PARTS = num_parts
    base = n // NUM_PARTS
    extras = n % NUM_PARTS
    sizes = [base + (1 if i < extras else 0) for i in range(NUM_PARTS)]
    bounds = [0]
    for sz in sizes:
        bounds.append(bounds[-1] + sz)

    # 2) Đọc ensemble và đảm bảo cùng độ dài
    ens_data = json.loads(Path(input_ensemble).read_text(encoding="utf-8"))
    assert len(ens_data) == n, f"Length mismatch: test={n} vs ensemble={len(ens_data)}"

    # 3) Chia & ghi
    for part in range(NUM_PARTS):
        a, b = bounds[part], bounds[part + 1]
        part_test = test_data[a:b]
        part_ens = ens_data[a:b]

        path_t = out_dir_path / f"{prefix_test}{part}.json"
        path_e = out_dir_path / f"{prefix_ensemble}{part}.json"

        path_t.write_text(
            json.dumps(part_test, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        path_e.write_text(
            json.dumps(part_ens, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"✓ Phần {part}: test[{a}:{b}] → {len(part_test)} mục → {path_t}")
        print(f"          ensemble[{a}:{b}] → {len(part_ens)} mục → {path_e}")

    # 4) Kiểm tra QID khớp cho từng part
    def load_qids(path):
        arr = json.loads(Path(path).read_text(encoding="utf-8"))
        return [int(x["qid"]) for x in arr]

    all_ok = True
    for part in range(NUM_PARTS):
        qt = load_qids(out_dir_path / f"{prefix_test}{part}.json")
        qe = load_qids(out_dir_path / f"{prefix_ensemble}{part}.json")
        if qt != qe:
            print(f"❌ Part {part} QID mismatch!")
            all_ok = False
        else:
            print(f"✅ Part {part} QIDs match ({len(qt)} items).")

    if all_ok:
        print(f"\n🎉 Tất cả {NUM_PARTS} phần đều khớp QID!")
    else:
        print("\n⚠️ Có phần QID không khớp, kiểm tra lại!")

    # 5) Kiểm tra exact match set QID từng part
    def check_exact_match(file_a: str, file_b: str):
        data_a = json.loads(Path(file_a).read_text(encoding="utf-8"))
        data_b = json.loads(Path(file_b).read_text(encoding="utf-8"))

        qids_a = {int(item["qid"]) for item in data_a}
        qids_b = {int(item["qid"]) for item in data_b}

        missing_in_b = qids_a - qids_b
        missing_in_a = qids_b - qids_a

        print(f"\n🔍 Comparing\n  • {file_a}\n  • {file_b}")
        if not missing_in_b and not missing_in_a:
            print("✅ PERFECT MATCH: both files contain exactly the same set of QIDs.")
        else:
            if missing_in_b:
                print(f"⚠️ QIDs present in {file_a} but missing in {file_b}:")
                print(sorted(missing_in_b))
            if missing_in_a:
                print(f"⚠️ QIDs present in {file_b} but missing in {file_a}:")
                print(sorted(missing_in_a))
        return missing_in_b, missing_in_a

    all_ok2 = True
    for part in range(NUM_PARTS):
        test_file = out_dir_path / f"{prefix_test}{part}.json"
        ens_file = out_dir_path / f"{prefix_ensemble}{part}.json"
        m_b, m_a = check_exact_match(str(test_file), str(ens_file))
        if m_b or m_a:
            all_ok2 = False

    print(
        f"\n🔔 Final result: "
        f"{'All parts match!' if all_ok2 else 'Mismatch detected in one or more parts.'}"
    )


def rerank_part(
    part: int,
    workdir: str,
    test_prefix: str,
    ensemble_prefix: str,
    corpus_json: str,
    out_prefix: str,
    batch_size: int,
    model_name: str,
):
    """
    Rerank 1 part bằng BAAI/bge-reranker-v2-m3.
    """
    workdir_path = Path(workdir)
    topk_json = workdir_path / f"{ensemble_prefix}{part}.json"
    question_json = workdir_path / f"{test_prefix}{part}.json"
    corpus_json_path = Path(corpus_json)
    out_json = workdir_path / f"{out_prefix}{part}.json"

    # 1) Đọc dữ liệu
    with open(topk_json, "r", encoding="utf-8") as f:
        topk_data = json.load(f)

    with open(question_json, "r", encoding="utf-8") as f:
        q_data = json.load(f)
    qid2q = {int(x["qid"]): x["question"] for x in q_data}

    chunk2txt = {}
    with open(corpus_json_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    for entry in corpus:
        chunk2txt[entry["chunk_id"]] = entry.get("content_Article", "")

    # 2) Tải model reranker
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🧠 Loading CrossEncoder model: {model_name} on device: {device}")
    reranker = CrossEncoder(model_name, device=device)

    # 3) Rerank
    reranked = []
    print(f"🚀 Bắt đầu rerank cho part {part}...")

    for item in tqdm(topk_data, desc=f"Reranking part {part}"):
        qid = int(item["qid"])
        question = qid2q.get(qid, "")
        pairs, cids = [], []

        for ch in item.get("top_chunks", []):
            cid = ch["chunk_id"]
            text = chunk2txt.get(cid, "")
            if text:
                pairs.append([question, text])
                cids.append(cid)

        # Nếu không có pairs thì bỏ qua
        if not pairs:
            reranked.append({"qid": qid, "top_chunks": []})
            continue

        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            with torch.no_grad():
                scores.extend(reranker.predict(batch))

        chunks = [
            {"chunk_id": cid, "score": float(s)} for cid, s in zip(cids, scores)
        ]
        chunks.sort(key=lambda x: -x["score"])
        reranked.append({"qid": qid, "top_chunks": chunks})

    # 4) Ghi file
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(reranked, f, ensure_ascii=False, indent=2)

    print(f"✅ Đã tạo {out_json} với điểm rerank bằng {model_name}.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chia private_test + ensemble thành nhiều part và rerank bằng BAAI/bge-reranker-v2-m3."
    )

    # Gdown (tuỳ chọn)
    parser.add_argument(
        "--gdown-url",
        type=str,
        default=None,
        help="URL Google Drive để tải bằng gdown (tuỳ chọn).",
    )
    parser.add_argument(
        "--gdown-output",
        type=str,
        default="downloaded_file",
        help="Đường dẫn lưu file tải về bằng gdown (mặc định: downloaded_file).",
    )

    # Input / Output cơ bản
    parser.add_argument(
        "--input-test",
        type=str,
        default="data/private_test.json",
        help="Đường dẫn private_test.json.",
    )
    parser.add_argument(
        "--input-ensemble",
        type=str,
        default="ensemble_bge_512_bm25_private_test.json",
        help="Đường dẫn file ensemble json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Thư mục output để lưu các part.",
    )
    parser.add_argument(
        "--num-parts",
        type=int,
        default=16,
        help="Số lượng phần chia data.",
    )
    parser.add_argument(
        "--test-prefix",
        type=str,
        default="private_test_part",
        help="Prefix file test sau khi chia (ví dụ private_test_part0.json...).",
    )
    parser.add_argument(
        "--ensemble-prefix",
        type=str,
        default="private_test_ensemble_part",
        help="Prefix file ensemble sau khi chia.",
    )

    # Thông số cho rerank
    parser.add_argument(
        "--part",
        type=int,
        required=True,
        help="Chỉ số part cần rerank (0-based).",
    )
    parser.add_argument(
        "--corpus-json",
        type=str,
        default="data/processed/chunked/chunk_corpus.json",
        help="Đường dẫn corpus chunk_corpus.json.",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="private_search_rerank_bgem3_bge2m3_part",
        help="Prefix output rerank (sẽ thêm chỉ số part và .json).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Batch size khi predict của CrossEncoder.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="BAAI/bge-reranker-v2-m3",
        help="Tên mô hình CrossEncoder để rerank.",
    )

    # Option: có muốn skip bước chia file không
    parser.add_argument(
        "--skip-split",
        action="store_true",
        help="Nếu đặt cờ này, sẽ bỏ qua bước chia private_test + ensemble thành nhiều part.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # 0) Optional: tải bằng gdown
    if args.gdown_url:
        download_with_gdown(args.gdown_url, args.gdown_output)

    # 1) Chia file & kiểm tra QID (trừ khi bỏ qua)
    if not args.skip_split:
        split_and_check_parts(
            input_test=args.input_test,
            input_ensemble=args.input_ensemble,
            out_dir=args.out_dir,
            num_parts=args.num_parts,
            prefix_test=args.test_prefix,
            prefix_ensemble=args.ensemble_prefix,
        )
    else:
        print("⏭  Bỏ qua bước chia file (skip-split).")

    # 2) Rerank cho 1 part
    rerank_part(
        part=args.part,
        workdir=args.out_dir,
        test_prefix=args.test_prefix,
        ensemble_prefix=args.ensemble_prefix,
        corpus_json=args.corpus_json,
        out_prefix=args.out_prefix,
        batch_size=args.batch_size,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
