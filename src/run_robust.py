"""Missing, corrupted and conflicting evidence on the test set. Alpha/k stay locked.

  gallery/query: clean, blur4, blur8 (all photos), blur8_half (every second photo), short3
  missing : only a fraction of the bank images is available
  wrong   : a fraction of the bank is replaced by Flickr30k human captions, fixed bank size

Run: python src/run_robust.py      Output: results/robust.json
"""
import json

import numpy as np
import torch

from arms import eval_set
from banks import BankStore
from karpathy import ROOT
from nnn_core import nnn_bias, recall_at, retrieve, top_reference_sims

store = BankStore()
q, g, t = eval_set(store.feats, store.splits["coco_test"])
deg = {k: torch.from_numpy(v).cuda() for k, v in np.load(ROOT / "features" / "degraded_test.npz").items()}
half = g.clone()
half[::2] = deg["blur8"][::2]
INPUTS = {"clean": (q, g), "blur4": (q, deg["blur4"]), "blur8": (q, deg["blur8"]),
          "blur8_half": (q, half), "short3": (deg["short3"], g)}
rows = []


def run(test, level, bank, seed, refs=None, inputs="clean"):
    qq, gg = INPUTS[inputs]
    bias = None
    if refs is not None:
        with open(ROOT / "results" / "tune" / f"{bank}_seed{seed}.json") as f:
            best = json.load(f)["best"]
        k = min(best["k"], len(refs))
        bias = nnn_bias(top_reference_sims(gg, torch.from_numpy(refs).cuda(), k), k, best["alpha"])
    rank, top = retrieve(qq, gg, t, bias=bias)
    row = {"test": test, "level": level, "bank": bank, "seed": seed, "r1": recall_at(rank)[1],
           "max_hub": int(torch.bincount(top[:, 0]).max())}
    if inputs == "blur8_half":      # correct photo blurred or sharp
        blurred = t % 2 == 0
        row["r1_blurred"], row["r1_sharp"] = (recall_at(rank[m])[1] for m in (blurred, ~blurred))
    rows.append(row)


for name in INPUTS:
    run("input", name, "A", 0, inputs=name)
for seed in (0, 1, 2):
    pool = np.array(store.splits["coco_pool"][str(seed)])
    for bank in ("B", "D", "E", "U"):
        refs = store.bank(bank, seed)
        for name in INPUTS:
            run("input", name, bank, seed, refs, name)
    order = np.random.default_rng(100 + seed).permutation(pool)
    B = store.bank("B", seed)
    for bank, spec in {"E": (True, 0, False), "U": (True, 5, True)}.items():
        for frac in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
            run("missing", frac, bank, seed, store.generated(order[:round(frac * len(pool))], *spec))
        full = store.bank(bank, seed)
        size = min(len(full), len(B))
        rng = np.random.default_rng(200 + seed)
        own, other = rng.permutation(len(full)), rng.permutation(len(B))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            n = round(frac * size)
            run("wrong", frac, bank, seed, np.concatenate([full[own[:size - n]], B[other[:n]]]))

with open(ROOT / "results" / "robust.json", "w") as f:
    json.dump(rows, f, indent=1)
for key in dict.fromkeys((r["test"], r["level"], r["bank"]) for r in rows):
    x = [r for r in rows if (r["test"], r["level"], r["bank"]) == key]
    extra = "".join(f" {c[3:]} {np.mean([r[c] for r in x]):.2f}" for c in ("r1_blurred", "r1_sharp") if c in x[0])
    print(*key, f"R@1 {np.mean([r['r1'] for r in x]):.2f} "
          f"[{min(r['r1'] for r in x):.2f}-{max(r['r1'] for r in x):.2f}]{extra}")
