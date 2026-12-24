"""Run fixed bilingual queries over an already indexed copy of the reference corpus."""
import argparse
import json
import sys
from pathlib import Path

from contextlib import closing
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from library import Library


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True, help="COCO128 labels/train2017")
    p.add_argument("--out", type=Path, default=Path("results/retrieval.json"))
    args = p.parse_args()
    if not args.labels.is_dir():
        p.error("Missing COCO128 labels directory")
    queries = json.loads(Path(__file__).with_name("queries.json").read_text())
    results = {}
    with closing(Library(args.db)) as lib:
        for kind, tasks in queries.items():
            runs = []
            for query, expected in tasks:
                hits = lib.search(query, kind, 5, False)
                for h in hits:
                    # Keep results portable. The CLI itself returns absolute paths.
                    file = Path(h["file"])
                    if kind == "paper":
                        match = file.stem == expected
                        h["snippet"] = h["snippet"][:230]
                    else:
                        label = args.labels / file.with_suffix(".txt").name
                        categories = {int(x.split()[0]) for x in label.read_text().splitlines() if x.strip()} if label.exists() else set()
                        match = expected in categories
                    h.update(file=file.name, relevant=match)
                rank = next((i for i,h in enumerate(hits, 1) if h["relevant"]), None)
                runs.append({"query": query, "expected": expected, "first_relevant_rank": rank, "top5": hits})
            results[kind] = {"queries": runs,
                             "hit_at_1": sum(r["first_relevant_rank"] == 1 for r in runs) / len(runs),
                             "hit_at_5": sum(r["first_relevant_rank"] is not None for r in runs) / len(runs)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    for kind, r in results.items():
        print(kind, "Hit@1", round(r["hit_at_1"], 3), "Hit@5", round(r["hit_at_5"], 3))


if __name__ == "__main__":
    main()
