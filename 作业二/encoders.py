"""Neural encoders shared between indexed items and natural-language queries."""
import os
from functools import cached_property

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor, AutoTokenizer

TEXT = "intfloat/multilingual-e5-small"
IMAGE = "google/siglip2-base-patch16-224"
REVISIONS = {TEXT: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
             IMAGE: "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"}


def normalize(vectors):
    return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy().astype("<f4")


class Encoders:
    def __init__(self):
        self.device = os.getenv("MM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

    def _load(self, model_id, factory, variable):
        # The override points to a local copy of the same pinned checkpoint.
        source = os.getenv(variable) or model_id
        opts = {"revision": REVISIONS[model_id]} if source == model_id else {}
        processor = factory.from_pretrained(source, **opts)
        model = AutoModel.from_pretrained(source, **opts).eval().to(self.device)
        return processor, model

    @cached_property
    def e5(self):
        return self._load(TEXT, AutoTokenizer, "MM_E5_DIR")

    @cached_property
    def siglip(self):
        return self._load(IMAGE, AutoProcessor, "MM_SIGLIP_DIR")

    @torch.inference_mode()
    def text(self, strings, prefix):
        tokenizer, model = self.e5
        batches = []
        for start in range(0, len(strings), 16):
            tokens = tokenizer([prefix + ": " + s for s in strings[start:start + 16]],
                               truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            batches.append(normalize((hidden * mask).sum(dim=1) / mask.sum(dim=1)))
        return np.concatenate(batches)

    @torch.inference_mode()
    def visual(self, items, *, images):
        processor, model = self.siglip
        batches = []
        for start in range(0, len(items), 16):
            batch = items[start:start + 16]
            if images:
                frames = []
                for item in batch:
                    with Image.open(item) as im:
                        frames.append(ImageOps.exif_transpose(im).convert("RGB"))
                tokens = processor(images=frames, return_tensors="pt").to(self.device)
                output = model.get_image_features(**tokens)
            else:
                tokens = processor(text=batch, padding="max_length", max_length=64,
                                   truncation=True, return_tensors="pt").to(self.device)
                output = model.get_text_features(**tokens)
            tensor = output if torch.is_tensor(output) else output.pooler_output
            batches.append(normalize(tensor))
        return np.concatenate(batches)
