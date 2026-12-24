"""Closed-set image/label agreement with multilingual SigLIP 2."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
TEMPLATES = ("a photo of a {}.", "an image of the {}.", "a close-up photo of a {}.")


def unit(array):
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def pooled(output):
    tensor = output if torch.is_tensor(output) else output.pooler_output
    return tensor.float().cpu().numpy()


@torch.inference_mode()
def predict(archive, model_id, batch_size, device):
    revision = {"revision": REVISION} if model_id == MODEL else {}
    proc = AutoProcessor.from_pretrained(model_id, **revision)
    model = AutoModel.from_pretrained(model_id, **revision).eval().to(device)
    with ZipFile(archive) as outer:
        rows = json.loads(outer.read("Experiment1/experiment_1_infos.json"))
        images_zip = io.BytesIO(outer.read("Experiment1/Experiment1_Image.zip"))
    names = [r["filename"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image filenames in input")
    labels = sorted({r["annotation_cls"] for r in rows})
    prompts = [t.format(label.split(",")[0].lower()) for label in labels for t in TEMPLATES]
    texts = []
    for start in range(0, len(prompts), batch_size):
        tokens = proc(text=prompts[start:start + batch_size], padding="max_length",
                      truncation=True, max_length=64, return_tensors="pt").to(device)
        texts.append(unit(pooled(model.get_text_features(**tokens))))
    text = unit(np.concatenate(texts).reshape(len(labels), len(TEMPLATES), -1).mean(axis=1))
    vectors = []
    with ZipFile(images_zip) as inner:
        for start in range(0, len(rows), batch_size):
            batch = []
            for name in names[start:start + batch_size]:
                with Image.open(io.BytesIO(inner.read("Experiment1_Image/" + name))) as image:
                    batch.append(ImageOps.exif_transpose(image).convert("RGB"))
            inputs = proc(images=batch, return_tensors="pt").to(device)
            vectors.append(unit(pooled(model.get_image_features(**inputs))))
    scores = np.concatenate(vectors) @ text.T
    records = []
    for row, similarities in zip(rows, scores):
        given = labels.index(row["annotation_cls"])
        order = np.argsort(-similarities, kind="stable")
        alternative = next(i for i in order if i != given)
        records.append(dict(filename=row["filename"], given_label=labels[given],
                            alternative=labels[alternative],
                            margin=float(similarities[alternative] - similarities[given]),
                            given_cosine=float(similarities[given]),
                            alternative_cosine=float(similarities[alternative])))
    return sorted(records, key=lambda row: (-row["margin"], row["filename"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--model", default=MODEL, help="Hugging Face model ID or local snapshot")
    p.add_argument("--batch-size", default=16, type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--review", type=Path, help="JSON mapping of visually reviewed filenames to accepted labels")
    args = p.parse_args()
    ranks = predict(args.archive, args.model, args.batch_size, args.device)
    if not 0 < args.count <= len(ranks):
        p.error("--count must be between 1 and the number of images")
    reviewed = json.loads(args.review.read_text()) if args.review else {}
    indexed = {r["filename"]: r for r in ranks}
    vocab = {r["given_label"] for r in ranks}
    if reviewed.keys() - indexed.keys() or set(reviewed.values()) - vocab:
        p.error("Unknown filename or class in --review")
    top = {r["filename"]: r["alternative"] for r in ranks[:args.count]}
    top.update(reviewed)
    result = [dict(filename=k, true_label=v) for k, v in sorted(top.items()) if indexed[k]["given_label"] != v]
    if len(result) != args.count:
        p.error(f"Review yields {len(result)} corrections, expected {args.count}.")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in [("model_ranking.json", ranks), ("noisy_labels.json", result)]:
        (args.output / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(ranks)} images in {len(vocab)} classes. Saved {len(result)} corrections.")


if __name__ == "__main__":
    main()
