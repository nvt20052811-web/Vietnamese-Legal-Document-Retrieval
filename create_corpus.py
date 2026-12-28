import json
import argparse

parser = argparse.ArgumentParser(description="Create corpus from legal documents")
parser.add_argument("--input_path", type=str, default="./data/legal_corpus.json",
                    help="Path to input legal corpus JSON file")
parser.add_argument("--output_path", type=str, default="./data/processed/corpus.json",
                    help="Path to output processed corpus JSON file")
args = parser.parse_args()

with open(args.input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

filtered_articles = []
for law in data:
    for article in law["content"]:
        filtered_articles.append({
            "aid": article["aid"],
            "content_Article": article["content_Article"]
        })

with open(args.output_path, "w", encoding="utf-8") as f:
    json.dump(filtered_articles, f, ensure_ascii=False, indent=4)
