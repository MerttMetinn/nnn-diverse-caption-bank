"""Encodes the sampled BLIP captions with the CLIP text encoder.

Output: features/sampled_txt.npy (images * n, 512) and features/sampled_txt_meta.npz
        (image_id, slot = position of the caption in its image's list, text)
Run: python src/encode_sampled.py
"""
import json

import numpy as np
from transformers import CLIPModel, CLIPProcessor

from extract_clip import MODEL_ID, encode_texts
from karpathy import ROOT

CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

if __name__ == "__main__":
    with open(ROOT / "results" / "blip" / "coco_sampled.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    n = len(rows[0]["captions"])
    assert all(len(r["captions"]) == n for r in rows)
    assert len({r["image_id"] for r in rows}) == len(rows)
    texts = [c for r in rows for c in r["captions"]]
    print(len(rows), "images,", len(texts), "captions,", len(set(texts)), "distinct,",
          sum(not t for t in texts), "empty")
    model = CLIPModel.from_pretrained(MODEL_ID, revision=CLIP_REVISION).to("cuda").eval()
    feats = encode_texts(model, CLIPProcessor.from_pretrained(MODEL_ID, revision=CLIP_REVISION),
                         texts, "cuda", 512)
    np.save(ROOT / "features" / "sampled_txt.npy", feats)
    np.savez(ROOT / "features" / "sampled_txt_meta.npz",
             image_id=np.repeat([r["image_id"] for r in rows], n),
             slot=np.tile(np.arange(n), len(rows)), text=np.array(texts))
    print(feats.shape)
