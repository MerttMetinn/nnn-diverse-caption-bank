"""Samples several BLIP captions per COCO bank image with nucleus sampling.

Only reference-bank images (Karpathy restval) are processed, never test or tuning images.
Every batch has its own seed, derived from its position in the fixed image list, so an
interrupted run resumes and still gives the same captions (same batch size required).

Output: <out>/coco_sampled.jsonl   {"image_id": ..., "captions": [...]}
        <out>/coco_sampled_meta.jsonl   one line per run: settings, time, peak memory
Run: python src/sample_captions.py            (add --limit 640 --out results/pilot for a trial)
"""
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

from arms import load_splits
from extract_clip import ImageDataset
from karpathy import COCO_IMAGE_DIR, ROOT, load_karpathy

MODEL_ID = "Salesforce/blip-image-captioning-base"
REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/blip")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n", type=int, default=5, help="captions per image")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    splits = load_splits()
    wanted = sorted(set().union(*splits["coco_pool"].values()))
    assert not set(wanted) & (set(splits["coco_test"]) | set(splits["coco_tune"]))
    wanted = wanted[:args.limit]

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "coco_sampled.jsonl"
    done = 0
    if path.exists():
        with open(path, encoding="utf-8") as f:
            ids = [json.loads(line)["image_id"] for line in f]
        assert ids == wanted[:len(ids)], "existing file does not match the image list"
        done = len(ids)
    assert done == len(wanted) or done % args.batch_size == 0, "partial batch in output file"
    todo = wanted[done:]
    print(f"{len(wanted)} images, {done} done")
    if not todo:
        return

    record = {r["cocoid"]: r for r in load_karpathy("coco")}
    paths = [COCO_IMAGE_DIR / record[i]["filepath"] / record[i]["filename"] for i in todo]
    processor = BlipProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float16).to("cuda").eval()
    loader = DataLoader(ImageDataset(paths, processor), batch_size=args.batch_size,
                        num_workers=args.workers)

    torch.cuda.reset_peak_memory_stats()
    start, pos = time.time(), 0
    with open(path, "a", encoding="utf-8") as f, torch.no_grad():
        for pixels in tqdm(loader, desc="sampling", mininterval=20):
            torch.manual_seed((done + pos) // args.batch_size)
            tokens = model.generate(pixel_values=pixels.to("cuda", torch.float16), do_sample=True,
                                    top_p=args.top_p, top_k=0, num_beams=1, max_new_tokens=30,
                                    num_return_sequences=args.n)
            text = [c.strip() for c in processor.batch_decode(tokens, skip_special_tokens=True)]
            lines = [json.dumps({"image_id": todo[pos + j],
                                 "captions": text[j * args.n:(j + 1) * args.n]})
                     for j in range(len(pixels))]
            f.write("\n".join(lines) + "\n")     # whole batch at once
            f.flush()
            pos += len(pixels)
    sec = time.time() - start
    meta = {**vars(args), "model": MODEL_ID, "revision": REVISION, "dtype": "float16",
            "resumed_from": done, "images": pos, "seconds": round(sec, 1),
            "seconds_per_image": round(sec / pos, 4),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
    with open(out_dir / "coco_sampled_meta.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
