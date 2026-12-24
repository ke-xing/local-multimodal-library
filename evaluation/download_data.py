"""Download the assignment's 50 arXiv PDFs and COCO128 to a local demo directory."""
import argparse
import json
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile


def download(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        draft = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                draft = Path(f.name)
                req = urllib.request.Request(url, headers={"User-Agent": "local-multimodal-library/1.0"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    shutil.copyfileobj(response, f)
            if target.suffix == ".pdf":
                with draft.open("rb") as f:
                    if f.read(5) != b"%PDF-":
                        raise ValueError(f"Invalid PDF: {url}")
            draft.replace(target)
            return
        except (OSError, ValueError):
            if draft is not None:
                draft.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path("demo-data"))
    args = p.parse_args()
    root = args.directory.resolve()
    for row in json.loads(Path(__file__).with_name("papers.json").read_text()):
        key = row["arxiv"]
        download("https://arxiv.org/pdf/" + key, root / "papers" / (key + ".pdf"))
    target = root / "coco128.zip"
    download("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip", target)
    with ZipFile(target) as archive:
        for item in archive.infolist():
            if not (root / item.filename).resolve().is_relative_to(root):
                raise ValueError("Invalid archive path")
        archive.extractall(root)


if __name__ == "__main__":
    main()
