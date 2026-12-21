"""Closest alternative: use generated captions as evidence in the score instead of as a bank.

score = (1 - w) * sim(query, photo) + w * sim(query, BLIP caption of the photo)
fusion      w selected on Karpathy val
fusion+U    the same score with the U-bank bias (w, alpha, k selected jointly on val)
Run: python src/run_fusion.py      Output: results/fusion.json, results/fusion_rank_seed<s>.npz
"""
import json

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from arms import eval_set
from banks import BankStore
from encode_sampled import CLIP_REVISION
from extract_clip import MODEL_ID, encode_texts
from karpathy import ROOT
from nnn_core import nnn_bias, recall_at, top_reference_sims
from run_main import ALPHAS, KS

WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
store = BankStore()
with open(ROOT / "results" / "blip" / "gallery_captions.jsonl", encoding="utf-8") as f:
    cap = {r["image_id"]: r["caption"] for r in map(json.loads, f)}
model = CLIPModel.from_pretrained(MODEL_ID, revision=CLIP_REVISION).to("cuda").eval()
proc = CLIPProcessor.from_pretrained(MODEL_ID, revision=CLIP_REVISION)
D = {}
for part in ("tune", "test"):
    ids = store.splits[f"coco_{part}"]
    q, g, t = eval_set(store.feats, ids)
    D[part] = (q, g, torch.from_numpy(encode_texts(model, proc, [cap[i] for i in ids], "cuda", 512)).cuda(), t)


def fused(part, w):
    q, g, c, _ = D[part]
    return q @ ((1 - w) * g + w * c).T          # linear, so photo and caption vectors can be mixed


def rank(S, t):
    return (S > S.gather(1, t[:, None])).sum(1)


vt, tt = D["tune"][3], D["test"][3]
w = max(WS, key=lambda w: recall_at(rank(fused("tune", w), vt))[1])
r = rank(fused("test", w), tt)
out = {"fusion": {"w": w, **recall_at(r)}, "fusion_U": []}
np.savez_compressed(ROOT / "results" / "fusion_rank.npz", rank=r.cpu().numpy().astype(np.int32))
for seed in (0, 1, 2):
    refs = torch.from_numpy(store.bank("U", seed)).cuda()
    best = (0,)
    for w in WS:
        S = fused("tune", w)
        true = S.gather(1, vt[:, None])[:, 0]
        mix = (1 - w) * D["tune"][1] + w * D["tune"][2]
        top = top_reference_sims(mix, refs, max(KS))
        for k in KS:
            for a in ALPHAS:
                b = nnn_bias(top, k, a)
                best = max(best, (((S - b).max(1).values <= true - b[vt]).float().mean().item(), w, k, a))
    _, w, k, a = best
    mix = (1 - w) * D["test"][1] + w * D["test"][2]
    r = rank(fused("test", w) - nnn_bias(top_reference_sims(mix, refs, k), k, a), tt)
    out["fusion_U"].append({"seed": seed, "w": w, "k": k, "alpha": a, **recall_at(r)})
    np.savez_compressed(ROOT / "results" / f"fusion_U_rank_seed{seed}.npz", rank=r.cpu().numpy().astype(np.int32))
with open(ROOT / "results" / "fusion.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
