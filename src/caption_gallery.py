"""One BLIP beam-search caption per tuning and test GALLERY image (same decoding as the midterm).

These captions never enter a reference bank. They are used for (1) the text-only baseline
and (2) pseudo-queries for choosing alpha/k without real queries (tuning images only).

Output: results/blip/gallery_captions.jsonl, results/blip/gallery_meta.json
Run: python src/caption_gallery.py
"""
import json
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

from arms import load_splits
from extract_clip import ImageDataset
from karpathy import COCO_IMAGE_DIR, ROOT, load_karpathy
from sample_captions import MODEL_ID, REVISION

if __name__ == "__main__":
    splits = load_splits()
    ids = splits["coco_tune"] + splits["coco_test"]
    record = {r["cocoid"]: r for r in load_karpathy("coco")}
    paths = [COCO_IMAGE_DIR / record[i]["filepath"] / record[i]["filename"] for i in ids]
    processor = BlipProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float16).to("cuda").eval()
    start, captions = time.time(), []
    with torch.no_grad():
        for px in tqdm(DataLoader(ImageDataset(paths, processor), batch_size=32, num_workers=4),
                       mininterval=20):
            out = model.generate(pixel_values=px.to("cuda", torch.float16), num_beams=3,
                                 max_new_tokens=30)
            captions += [c.strip() for c in processor.batch_decode(out, skip_special_tokens=True)]
    assert len(captions) == len(ids)
    out_dir = ROOT / "results" / "blip"
    with open(out_dir / "gallery_captions.jsonl", "w", encoding="utf-8") as f:
        for i, c in zip(ids, captions):
            f.write(json.dumps({"image_id": i, "caption": c}) + "\n")
    with open(out_dir / "gallery_meta.json", "w") as f:
        json.dump({"images": len(ids), "seconds": round(time.time() - start, 1), "num_beams": 3,
                   "dtype": "float16",
                   "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20)}, f)
