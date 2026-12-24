import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import numpy as np

from encoders import Encoders, IMAGE, TEXT, REVISIONS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DESCRIPTIONS = {
    "CV": "computer vision, image recognition, object detection, visual segmentation",
    "NLP": "natural language processing, machine translation, language models, text understanding",
    "RL": "reinforcement learning, reward, policy gradients, decision making, exploration",
    "Multimodal": "joint vision and language models, image text representation, vision-language reasoning",
    "Generative": "generative models, diffusion, image synthesis, flow matching",
    "Robotics": "robot manipulation, embodied agents, vision language action policies",
}


def chunks(path):
    proc = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    parts = []
    for page, raw in enumerate(proc.stdout.decode("utf-8", errors="replace").split("\f"), 1):
        text = " ".join(raw.split())
        start = 0
        while start < len(text):
            end = min(start + 950, len(text))
            if end < len(text):
                boundary = max(text.rfind(d, start + 650, end) for d in (" ", "。", "；", "！"))
                if boundary >= 0:
                    end = boundary + 1
            excerpt = text[start:end].strip()
            if len(excerpt) >= 16:
                parts.append((page, excerpt))
            if end == len(text):
                break
            start = end - 120
    if not parts:
        raise ValueError("PDF has no extractable text. OCR the file before indexing.")
    return parts


def topic_names(value):
    names = list(dict.fromkeys(x.strip() for x in value.split(",") if x.strip()))
    for name in names:
        if name in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
            raise ValueError(f"Invalid topic folder name: {name!r}")
    if not names:
        raise ValueError("Supply at least one topic")
    return names


def from_blob(blob):
    return np.frombuffer(blob, dtype="<f4")


class Library:
    def __init__(self, database):
        database.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(database, timeout=180, isolation_level="IMMEDIATE")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS files(
            id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
            mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL, encoder TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS parts(
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, content TEXT NOT NULL, vector BLOB NOT NULL);
        CREATE INDEX IF NOT EXISTS by_file ON parts(file_id);
        """)
        self.models = Encoders()

    def close(self):
        self.db.close()

    def index_file(self, path, kind):
        path = path.resolve(strict=True)
        model = TEXT if kind == "paper" else IMAGE
        signature = model + "@" + REVISIONS[model]
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size, signature)
        found = self.db.execute("SELECT mtime_ns,size,encoder FROM files WHERE path=?", (str(path),)).fetchone()
        if found == stamp:
            return "cached"
        if kind == "paper":
            parts = chunks(path)
            vectors = self.models.text([text for _, text in parts], "passage")
        else:
            parts = [(0, "")]
            vectors = self.models.visual([path], images=True)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            changed = path.stat()
            if (changed.st_mtime_ns, changed.st_size) != stamp[:2]:
                raise ValueError("File changed during indexing. Retry the command.")
            self.db.execute("DELETE FROM files WHERE path=?", (str(path),))
            cursor = self.db.execute("INSERT INTO files(path,kind,mtime_ns,size,encoder) VALUES(?,?,?,?,?)",
                                     (str(path), kind, *stamp))
            self.db.executemany("INSERT INTO parts VALUES(?,?,?,?)",
                                [(cursor.lastrowid, page, text, vector.tobytes())
                                 for (page, text), vector in zip(parts, vectors)])
        return "indexed"

    def index_dir(self, root, kind):
        extensions = {".pdf"} if kind == "paper" else IMAGE_EXTS
        report = {"indexed": 0, "cached": 0, "errors": []}
        for path in scan(root, extensions):
            try:
                report[self.index_file(path, kind)] += 1
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                report["errors"].append({"file": str(path), "error": str(exc)})
        return report

    def search(self, query, kind, limit, files_only):
        if limit < 1 or not query.strip():
            raise ValueError("Supply a nonempty query and a positive limit")
        model = TEXT if kind == "paper" else IMAGE
        rows = self.db.execute("""
            SELECT path,page,content,vector FROM parts JOIN files ON files.id=parts.file_id
            WHERE kind=? AND encoder=? ORDER BY path,page,parts.rowid""", (kind, model + "@" + REVISIONS[model]))
        best = {}
        opening = {}
        query_vector = None
        with closing(rows):
            while batch := rows.fetchmany(1024):
                if query_vector is None:
                    query_vector = (self.models.text([query], "query") if kind == "paper"
                                    else self.models.visual([query], images=False))[0]
                sims = np.stack([from_blob(r[3]) for r in batch]) @ query_vector
                for (path, page, content, _), score in zip(batch, sims):
                    if kind == "paper":
                        lead_scores = opening.setdefault(path, [])
                        if len(lead_scores) < 6:
                            lead_scores.append(float(score))
                    if path not in best or score > best[path][0]:
                        best[path] = (float(score), page, content)
        # A paper citing the topic in one paragraph may be about another subject.
        for path, lead_scores in opening.items():
            peak, page, text = best[path]
            best[path] = (0.7 * peak + 0.3 * float(np.mean(lead_scores)), page, text)
        hits = []
        for path, (score, page, content) in sorted(best.items(), key=lambda row: (-row[1][0], row[0])):
            if not Path(path).is_file():
                continue
            hit = {"file": path, "score": round(score, 5)}
            if kind == "paper":
                hit.update(page=page, snippet=content)
            hits.append(path if files_only else hit)
            if len(hits) == limit:
                break
        return hits

    def topic_vectors(self, topics):
        return self.models.text([DESCRIPTIONS.get(name, name) for name in topics], "query")

    def organize(self, path, root, topics, vectors):
        path = path.resolve(strict=True)
        if path.suffix.lower() != ".pdf":
            raise ValueError("Expected a PDF")
        self.index_file(path, "paper")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows = self.db.execute("""
                SELECT vector FROM parts JOIN files ON files.id=parts.file_id
                WHERE path=? ORDER BY page,parts.rowid LIMIT 6""", (str(path),)).fetchall()
            if not rows:
                raise FileNotFoundError(path)
            # The abstract and opening paragraphs usually describe the paper's main contribution.
            abstract = np.stack([from_blob(r[0]) for r in rows]).mean(axis=0)
            scores = vectors @ (abstract / max(np.linalg.norm(abstract), 1e-12))
            winner = int(scores.argmax())
            folder = root.resolve() / topics[winner]
            if folder.is_symlink():
                raise ValueError(f"Topic folder is a symlink: {folder}")
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / path.name
            if path != dest:
                # Exclusive creation preserves both papers when file names collide.
                for suffix in range(100000):
                    dest = folder / (path.name if suffix == 0 else f"{path.stem} ({suffix}){path.suffix}")
                    try:
                        target = dest.open("xb")
                    except FileExistsError:
                        continue
                    break
                else:
                    raise ValueError("No available destination filename")
                try:
                    with target, path.open("rb") as source:
                        shutil.copyfileobj(source, target)
                        target.flush()
                        os.fsync(target.fileno())
                    shutil.copystat(path, dest)
                    # A file previously deleted outside the app can leave a stale index entry.
                    self.db.execute("DELETE FROM files WHERE path=?", (str(dest),))
                    self.db.execute("UPDATE files SET path=?,mtime_ns=?,size=? WHERE path=?",
                                    (str(dest), dest.stat().st_mtime_ns, dest.stat().st_size, str(path)))
                    self.db.commit()
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
                path.unlink()
        return {"from": str(path), "to": str(dest), "topic": topics[winner], "score": round(float(scores[winner]), 5)}


def scan(root, extensions):
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")
    return sorted(p for p in root.resolve().rglob("*")
                  if p.is_file() and not p.is_symlink() and p.suffix.lower() in extensions)
