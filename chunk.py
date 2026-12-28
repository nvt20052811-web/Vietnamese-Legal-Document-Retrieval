import json
import argparse
from langchain.text_splitter import RecursiveCharacterTextSplitter

parser = argparse.ArgumentParser(description="Chunk corpus into smaller pieces")
parser.add_argument("--input_path", type=str, default="./data/processed/corpus.json",
                    help="Path to input corpus JSON file")
parser.add_argument("--output_path", type=str, default="./data/processed/chunked/chunk_corpus.json",
                    help="Path to output chunked corpus JSON file")
args = parser.parse_args()

with open(args.input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,              # 400 từ
    chunk_overlap=50,            # overlap 50 từ
    length_function=lambda s: len(s.split()),
    separators=["\n\n", "\n", " ", ""],  # giữ logic cắt gọn gàng
)

chunked_data = []

for item in data:
    aid = item["aid"]
    content = item["content_Article"]
    chunks = text_splitter.split_text(content)
    for idx, chunk in enumerate(chunks):
        chunked_data.append({
            "aid": aid,
            "chunk_id": f"{aid}_{idx}",
            "content_Article": chunk
        })

with open(args.output_path, "w", encoding="utf-8") as f:
    json.dump(chunked_data, f, ensure_ascii=False, indent=4)