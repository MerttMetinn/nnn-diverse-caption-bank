"""Text-only baseline, alpha/k without real queries, and online cost (test set).

text_only      query text vs the BLIP caption of each photo (no image vector in the search)
text_only_nnn  the same with a U-bank bias, alpha/k selected on Karpathy val
pseudo         U and E with alpha/k selected on val photos using their BLIP captions as queries
Run after caption_gallery.py: python src/run_extra.py     Output: results/extra.json
"""
import json
import time

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from arms import eval_set
from banks import BankStore
from encode_sampled import CLIP_REVISION
from extract_clip import MODEL_ID, encode_texts
from karpathy import ROOT
from nnn_core import nnn_bias, recall_at, retrieve, top_reference_sims
from run_main import select

store = BankStore()
with open(ROOT / "results" / "blip" / "gallery_captions.jsonl", encoding="utf-8") as f:
    cap = {r["image_id"]: r["caption"] for r in map(json.loads, f)}
model = CLIPModel.from_pretrained(MODEL_ID, revision=CLIP_REVISION).to("cuda").eval()
proc = CLIPProcessor.from_pretrained(MODEL_ID, revision=CLIP_REVISION)
data, capvec = {}, {}
for part in ("tune", "test"):
    ids = store.splits[f"coco_{part}"]
    data[part] = eval_set(store.feats, ids)
    capvec[part] = torch.from_numpy(
        encode_texts(model, proc, [cap[i] for i in ids], "cuda", 512)).cuda()
q, g, t = data["test"]
vq, vg, vt = data["tune"]
out = {"text_only": recall_at(retrieve(q, capvec["test"], t)[0]), "text_only_nnn": [], "pseudo": []}
own = torch.arange(len(vg), device="cuda")
for seed in (0, 1, 2):
    for bank in ("E", "U"):
        refs = torch.from_numpy(store.bank(bank, seed)).cuda()
        best, _ = select(capvec["tune"] @ vg.T, own, vg, refs)
        bias = nnn_bias(top_reference_sims(g, refs, best["k"]), best["k"], best["alpha"])
        out["pseudo"].append({"bank": bank, "seed": seed, "alpha": best["alpha"], "k": best["k"],
                              "r1": recall_at(retrieve(q, g, t, bias=bias)[0])[1]})
    best, _ = select(vq @ capvec["tune"].T, vt, capvec["tune"], refs)
    bias = nnn_bias(top_reference_sims(capvec["test"], refs, best["k"]), best["k"], best["alpha"])
    out["text_only_nnn"].append({"seed": seed, "alpha": best["alpha"], "k": best["k"],
                                 **recall_at(retrieve(q, capvec["test"], t, bias=bias)[0])})

# Cost: offline bias for 5,000 photos, and one query at a time (search only, then with CLIP text).
refs = torch.from_numpy(store.bank("U", 0)).cuda()
cost = {"bank_vectors": len(refs), "bank_mb_float32": refs.numel() * 4 / 2**20}


def timed(fn, n, warm=20):
    x = []
    for i in range(n + warm):
        torch.cuda.synchronize(); s = time.perf_counter()
        fn(i); torch.cuda.synchronize()
        x.append(1000 * (time.perf_counter() - s))
    return {"median_ms": float(np.median(x[warm:])), "p95_ms": float(np.percentile(x[warm:], 95))}


cost["bias_5000_photos"] = timed(lambda i: nnn_bias(top_reference_sims(g, refs, 64), 64, 0.875), 10, 2)
bias = nnn_bias(top_reference_sims(g, refs, 64), 64, 0.875)
cost["search_plain"] = timed(lambda i: (g @ q[i]).topk(10), 1000)
cost["search_nnn"] = timed(lambda i: (g @ q[i] - bias).topk(10), 1000)


@torch.no_grad()
def full(i):
    tok = proc.tokenizer("a dog resting on the ground near the street", return_tensors="pt").to("cuda")
    v = model.text_projection(model.text_model(**tok).pooler_output)[0]
    (g @ (v / v.norm()) - bias).topk(10)


torch.cuda.reset_peak_memory_stats()
cost["text_encoding_plus_search_nnn"] = timed(full, 200)
cost["peak_gpu_mb_online"] = round(torch.cuda.max_memory_allocated() / 2**20)
out["cost"] = cost
json.dump(out, open(ROOT / "results" / "extra.json", "w"), indent=1)
print(json.dumps(out, indent=1))
