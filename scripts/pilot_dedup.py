"""Pilot on the TUNING set only (Karpathy val): do repeated captions explain the E-D gap?

Banks built from the same images, all seeds:
  D        one human caption per image
  E        one BLIP caption per image
  E_dedup  distinct BLIP captions only
  E_rand   random subset of E with the size of E_dedup (size control)
  D_rand   random subset of D with the size of E_dedup (size control)
Alpha and k are selected per bank on this same set, so the numbers are optimistic and
are used only to choose a direction. The test set is not read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arms import eval_set, load_features, load_splits, reference_pool
from karpathy import ROOT
from nnn_core import nnn_bias, recall_at, retrieve, top_reference_sims

ALPHAS = [round(a, 3) for a in np.arange(0.25, 1.5 + 1e-9, 0.125)]
KS = [2 ** i for i in range(10)]

feats, splits = load_features(), load_splits()
q, g, t = eval_set(feats, splits["coco_tune"])
S = q @ g.T
true = S.gather(1, t[:, None])


def best(refs):
    top = top_reference_sims(g, refs, max(KS))
    out = (0, None, None)
    for k in KS:
        for a in ALPHAS:
            b = nnn_bias(top, k, a)
            hit = ((S - b).max(1).values <= (true[:, 0] - b[t])).float().mean().item() * 100
            out = max(out, (hit, a, k))
    return out


rows = []
for seed in (0, 1, 2):
    D, E = (reference_pool(a, seed, feats, splits) for a in "DE")
    _, first = np.unique(E.cpu().numpy().round(4), axis=0, return_index=True)
    rng = np.random.default_rng(seed)
    pick = lambda X: X[torch.from_numpy(rng.choice(len(X), len(first), replace=False)).cuda()]
    for name, bank in {"D": D, "E": E, "E_dedup": E[torch.from_numpy(first).cuda()],
                       "E_rand": pick(E), "D_rand": pick(D)}.items():
        r, a, k = best(bank)
        rows.append({"bank": name, "seed": seed, "size": len(bank), "r1": r, "alpha": a, "k": k})
        print(rows[-1], flush=True)
print("plain CLIP", recall_at(retrieve(q, g, t)[0])[1])
for n in ("D", "E", "E_dedup", "E_rand", "D_rand"):
    print(n, round(float(np.mean([r["r1"] for r in rows if r["bank"] == n])), 3))
(ROOT / "results" / "pilot").mkdir(exist_ok=True)
json.dump(rows, open(ROOT / "results" / "pilot" / "dedup.json", "w"), indent=1)
