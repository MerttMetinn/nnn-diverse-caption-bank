"""Main comparison: `tune` selects alpha/k on Karpathy val, `test` measures with locked values.

Run: python src/run_main.py tune   then   python src/run_main.py test
Output: results/tune/<bank>_seed<s>.json, results/test/<bank>_seed<s>.json and .npz
"""
import json
import sys

import numpy as np
import torch

from arms import eval_set
from banks import BANKS, BankStore
from karpathy import ROOT
from nnn_core import nnn_bias, recall_at, retrieve, top_reference_sims

ALPHAS = [round(float(a), 3) for a in np.arange(0.25, 1.5 + 1e-9, 0.125)]
KS = [2 ** i for i in range(10)]
SEEDS = (0, 1, 2)


def select(S, target, gallery, refs):
    """Best (R@1, alpha, k) on the score matrix S (queries x gallery) plus the full grid."""
    true = S.gather(1, target[:, None])[:, 0]
    top = top_reference_sims(gallery, refs, max(KS))
    grid = []
    for k in KS:
        for a in ALPHAS:
            b = nnn_bias(top, k, a)
            hit = (S - b).max(1).values <= true - b[target]
            grid.append({"alpha": a, "k": k, "r1": 100 * hit.float().mean().item()})
    return max(grid, key=lambda x: x["r1"]), grid


def main(stage):
    store = BankStore()
    q, g, t = eval_set(store.feats, store.splits["coco_tune" if stage == "tune" else "coco_test"])
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    if stage == "tune":
        S = q @ g.T
    else:
        missing = [f"{b}_seed{s}" for b in BANKS for s in SEEDS
                   if not (ROOT / "results" / "tune" / f"{b}_seed{s}.json").exists()]
        assert not missing, f"run tune first: {missing}"
        save(out / "A_seed0", {"bank": "A", "seed": 0}, *retrieve(q, g, t))
    for name in BANKS:
        for seed in SEEDS:
            refs = torch.from_numpy(store.bank(name, seed)).cuda()
            path = out / f"{name}_seed{seed}"
            if stage == "tune":
                best, grid = select(S, t, g, refs)
                with open(f"{path}.json", "w") as f:
                    json.dump({"bank": name, "seed": seed, "size": len(refs),
                               "best": best, "grid": grid}, f, indent=1)
                print(name, seed, len(refs), best, flush=True)
            else:
                with open(ROOT / "results" / "tune" / f"{path.name}.json") as f:
                    best = json.load(f)["best"]
                bias = nnn_bias(top_reference_sims(g, refs, best["k"]), best["k"], best["alpha"])
                save(path, {"bank": name, "seed": seed, "size": len(refs), "alpha": best["alpha"],
                            "k": best["k"]}, *retrieve(q, g, t, bias=bias))


def save(path, info, rank, top):
    info.update({f"r{k}": v for k, v in recall_at(rank).items()})
    with open(f"{path}.json", "w") as f:
        json.dump(info, f, indent=1)
    np.savez_compressed(f"{path}.npz", rank=rank.cpu().numpy().astype(np.int32),
                        top1=top[:, 0].cpu().numpy().astype(np.int32))
    print(info, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
