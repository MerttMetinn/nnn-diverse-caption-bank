"""Compares bank variants on the TUNING set only (Karpathy val). The test set is not read.

Alpha and k are selected per bank on this same set (optimistic; used to choose a method).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arms import eval_set, load_features, load_splits, reference_pool
from karpathy import ROOT
from nnn_core import nnn_bias, top_reference_sims

ALPHAS = [round(float(a), 3) for a in np.arange(0.25, 1.5 + 1e-9, 0.125)]
KS = [2 ** i for i in range(10)]

feats, splits = load_features(), load_splits()
q, g, t = eval_set(feats, splits["coco_tune"])
S = q @ g.T
true = S.gather(1, t[:, None])[:, 0]

with open(ROOT / "results" / "blip" / "coco_captions.jsonl", encoding="utf-8") as f:
    beam_text = {r["image_id"]: r["caption"] for r in map(json.loads, f)}
beam_row = {int(i): n for n, i in enumerate(feats["blip_coco_txt_image"])}
sm = np.load(ROOT / "features" / "sampled_txt_meta.npz")
sv = np.load(ROOT / "features" / "sampled_txt.npy")
img_row = {int(i): n for n, i in enumerate(feats["coco_img_ids"])}
own = feats["coco_img"][[img_row[int(i)] for i in sm["image_id"]]]
score = (sv * own).sum(1).reshape(-1, 5)                # CLIP similarity to the captioned image
order = np.empty_like(score, dtype=int)                 # 0 = best caption of its image
np.put_along_axis(order, np.argsort(-score, 1), np.arange(5)[None], 1)
order = order.reshape(-1)


def evaluate(X):
    top = top_reference_sims(g, torch.from_numpy(X).cuda(), max(KS))
    out = (0, None, None)
    for k in KS:
        for a in ALPHAS:
            b = nnn_bias(top, k, a)
            out = max(out, (((S - b).max(1).values <= true - b[t]).float().mean().item() * 100, a, k))
    return out


def dedup(X, texts):
    return X[np.unique(texts, return_index=True)[1]]


rows = []
for seed in (0, 1, 2):
    pool = np.array(splits["coco_pool"][str(seed)])
    E = feats["blip_coco_txt"][[beam_row[i] for i in pool]]
    Et = np.array([beam_text[i] for i in pool])
    m = np.isin(sm["image_id"], pool)
    s1, top1, top3 = m & (sm["slot"] == 0), m & (order == 0), m & (order < 3)
    T = sm["text"]
    rng = np.random.default_rng(seed)
    ED = dedup(E, Et)
    banks = {
        "D human 1": reference_pool("D", seed, feats, splits).cpu().numpy(),
        "C human 5": reference_pool("C", seed, feats, splits).cpu().numpy(),
        "E beam 1": E, "E dedup": ED,
        "S1 sampled 1": sv[s1], "S1 dedup": dedup(sv[s1], T[s1]),
        "S5 sampled 5": sv[m], "S5 dedup": dedup(sv[m], T[m]),
        "S5 random, size of S1": sv[m][rng.choice(m.sum(), s1.sum(), replace=False)],
        "Top1 by CLIP": sv[top1], "Top1 dedup": dedup(sv[top1], T[top1]),
        "Top3 dedup": dedup(sv[top3], T[top3]),
        "E+S5 dedup": dedup(np.concatenate([E, sv[m]]), np.concatenate([Et, T[m]])),
    }
    for name, X in banks.items():
        r, a, k = evaluate(X)
        rows.append({"bank": name, "seed": seed, "size": len(X), "r1": r, "alpha": a, "k": k})
with open(ROOT / "results" / "pilot" / "banks.json", "w") as f:
    json.dump(rows, f, indent=1)
for name in dict.fromkeys(r["bank"] for r in rows):
    x = [r for r in rows if r["bank"] == name]
    print(f"{name:24s} size {x[0]['size']:6d}  R@1 {np.mean([r['r1'] for r in x]):.2f}  "
          f"[{min(r['r1'] for r in x):.2f}-{max(r['r1'] for r in x):.2f}]  "
          f"{[(r['alpha'], r['k']) for r in x]}")
