"""Local multimodal paper and image library."""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from library import Library, scan, topic_names


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(os.getenv("MM_DB", ".mm-library/index.sqlite3")))
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("index_papers", "index_images", "organize_papers", "add_paper"):
        cmd = commands.add_parser(action)
        cmd.add_argument("path", type=Path)
        if action in ("add_paper", "organize_papers"):
            cmd.add_argument("--topics", required=True, help="Comma-separated folder names")
            cmd.add_argument("--dest", type=Path, help="Archive root (default: input directory)")
    for action in ("search_paper", "search_image"):
        cmd = commands.add_parser(action)
        cmd.add_argument("query")
        cmd.add_argument("--top-k", type=int, default=5)
        cmd.add_argument("--files-only", action="store_true")
    return parser.parse_args()


def run(args, lib):
    if args.action in ("index_papers", "index_images"):
        return lib.index_dir(args.path, "paper" if args.action == "index_papers" else "image")
    if args.action in ("search_paper", "search_image"):
        kind = "paper" if args.action == "search_paper" else "image"
        return lib.search(args.query, kind, args.top_k, args.files_only)
    topics = topic_names(args.topics)
    paths = [args.path] if args.action == "add_paper" else scan(args.path, {".pdf"})
    dest = args.dest or (args.path.parent if args.action == "add_paper" else args.path)
    result = {"items": [], "errors": []}
    if paths:
        vectors = lib.topic_vectors(topics)
        for path in paths:
            try:
                result["items"].append(lib.organize(path, dest, topics, vectors))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                result["errors"].append({"file": str(path), "error": str(exc)})
    return result


def main():
    args = parse_args()
    lib = Library(args.db)
    try:
        result = run(args, lib)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(isinstance(result, dict) and bool(result.get("errors")))
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        lib.close()


if __name__ == "__main__":
    sys.exit(main())
