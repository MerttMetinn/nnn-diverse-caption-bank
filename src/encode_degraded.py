"""Encodes degraded TEST inputs with CLIP: blurred gallery photos and shortened queries.

blur<r>    Gaussian blur with radius r pixels on the original image (r = 4, 8)
short3     only the first three words of every query

Output: features/degraded_test.npz (blur4, blur8 in coco_test order; short3 in eval_set order)
Run: python src/encode_degraded.py
"""
import numpy as np
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

import extract_clip
from arms import load_splits
from encode_sampled import CLIP_REVISION
from extract_clip import MODEL_ID, encode_images, encode_texts
from karpathy import COCO_IMAGE_DIR, ROOT, load_karpathy


class BlurProcessor:
    """Blurs the image, then applies the normal CLIP preprocessing."""

    def __init__(self, processor, radius):
        self.processor, self.radius = processor, radius

    def __call__(self, images, **kw):
        return self.processor(images=images.filter(ImageFilter.GaussianBlur(self.radius)), **kw)


if __name__ == "__main__":
    ids = load_splits()["coco_test"]
    record = {r["cocoid"]: r for r in load_karpathy("coco")}
    paths = [COCO_IMAGE_DIR / record[i]["filepath"] / record[i]["filename"] for i in ids]
    model = CLIPModel.from_pretrained(MODEL_ID, revision=CLIP_REVISION).to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(MODEL_ID, revision=CLIP_REVISION)
    out = {f"blur{r}": encode_images(model, BlurProcessor(proc, r), paths, "cuda", 128, 4)
           for r in (4, 8)}
    # eval_set keeps the row order of features/coco_txt.npy; look the texts up by sentid.
    meta = np.load(ROOT / "features" / "coco_txt_meta.npz")
    text = {s["sentid"]: s["raw"].strip() for i in ids for s in record[i]["sentences"]}
    rows = np.isin(meta["image_id"], ids)
    texts = [text[int(s)] for s in meta["sentid"][rows]]
    out["short3"] = encode_texts(model, proc, [" ".join(x.split()[:3]) for x in texts], "cuda", 512)
    check = encode_texts(model, proc, texts[:512], "cuda", 512)
    ref = np.load(ROOT / "features" / "coco_txt.npy", mmap_mode="r")[np.where(rows)[0][:512]]
    assert (check * ref).sum(1).min() > 0.999, "query order does not match the cached features"
    np.savez(ROOT / "features" / "degraded_test.npz", **out)
    print({k: v.shape for k, v in out.items()})
