"""Compare document aggregation on a fixed index and audit precision on COCO128."""
import argparse
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from encoders import Encoders, REVISIONS, TEXT


def compare_papers(connection, queries):
    groups = defaultdict(list)
    for name, blob in connection.execute("""
        SELECT path, vector FROM parts JOIN files ON files.id=parts.file_id
        WHERE kind='paper' AND encoder=? ORDER BY path,page,parts.rowid
    """, (TEXT + "@" + REVISIONS[TEXT],)):
        groups[Path(name).stem].append(np.frombuffer(blob, dtype="<f4"))
    if len(groups) != 50:
        raise ValueError("Expected the 50-paper reference corpus")
    vectors = {name: np.stack(rows) for name, rows in groups.items()}
    models = Encoders()
    output = []
    for text, target in queries:
        query = models.text([text], "query")[0]
        variants = {method: {} for method in ("peak", "opening", "combined")}
        for name, matrix in vectors.items():
            scores = matrix @ query
            peak, opening = float(scores.max()), float(scores[:6].mean())
            variants["peak"][name] = peak
            variants["opening"][name] = opening
            variants["combined"][name] = 0.7 * peak + 0.3 * opening
        row = {"query": text, "target": target, "methods": {}}
        for key, scores in variants.items():
            ordered = sorted(scores, key=lambda i: (-scores[i], i))
            row["methods"][key] = {"rank": ordered.index(target) + 1,
                                   "first": ordered[0], "first_score": scores[ordered[0]],
                                   "target_score": scores[target]}
        output.append(row)
    return output


def compare_images(folder, retrieval):
    labels = {f.stem: {int(line.split()[0]) for line in f.read_text().splitlines() if line.strip()}
              for f in folder.glob("*.txt")}
    outputs = []
    for record in retrieval["image"]["queries"]:
        category = record["expected"]
        positives = sum(category in ids for ids in labels.values())
        hit_count = sum(category in labels.get(Path(r["file"]).stem, set()) for r in record["top5"])
        outputs.append({"query": record["query"], "class_id": category, "positives": positives,
                        "relevant_in_top5": hit_count, "precision_at_5": hit_count / 5,
                        "random_hit_at_1": positives / 128,
                        "random_hit_at_5": 1 - math.comb(128 - positives, 5) / math.comb(128, 5)})
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--retrieval", type=Path, default=Path("results/retrieval.json"))
    p.add_argument("--out", type=Path, default=Path("results/comparison.json"))
    args = p.parse_args()
    queries = json.loads(Path(__file__).with_name("queries.json").read_text())
    retrieval = json.loads(args.retrieval.read_text())
    connection = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        papers = compare_papers(connection, queries["paper"])
    finally:
        connection.close()
    for row, main_run in zip(papers, retrieval["paper"]["queries"], strict=True):
        rank = row["methods"]["combined"]["rank"]
        if row["query"] != main_run["query"] or (rank if rank <= 5 else None) != main_run["first_relevant_rank"]:
            raise ValueError("Combined ranking differs from the recorded main run")
    args.out.write_text(json.dumps({"paper": papers, "image": compare_images(args.labels, retrieval)},
                                   indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
