"""Paired bootstrap of Recall@1 differences on the test set (all seeds, 2,000 resamples)
and hubness of the top-1 assignment. CPU only, reads results/test.

The per-query hit is averaged over the three bank seeds; captions of one photo are
correlated, so whole photos (not single queries) are resampled.
Run: python scripts/stats.py      Output: results/stats.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arms import load_splits

ids = np.array(load_splits()["coco_test"])
img = np.load(ROOT / "features" / "coco_txt_meta.npz")["image_id"]
target = np.searchsorted(ids, img[np.isin(img, ids)])
count = np.bincount(target, minlength=len(ids))


def load(b):
    return [np.load(p) for p in sorted((ROOT / "results" / "test").glob(f"{b}_seed*.npz"))]


def hits(b):
    return np.mean([z["rank"] == 0 for z in load(b)], axis=0)


rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(2000)])
diffs = []
for a, b in [("U", "E"), ("U", "B"), ("U", "D"), ("U", "C"), ("E_dedup", "E"), ("E_dedup", "E_rand"),
             ("S1", "E"), ("S5", "S1"), ("U", "S5"), ("U", "ES"), ("U_rand", "E"), ("U", "U_rand"), ("D", "E")]:
    d = np.bincount(target, weights=hits(a) - hits(b), minlength=len(ids))
    boot = 100 * (W @ d) / (W @ count)
    diffs.append({"a": a, "b": b, "diff": 100 * d.sum() / count.sum(),
                  "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    print(f"{a} - {b}: {diffs[-1]['diff']:+.2f} [{diffs[-1]['lo']:+.2f}, {diffs[-1]['hi']:+.2f}]")
hub = {}
for b in ["A", "B", "C", "D", "E", "E_dedup", "S5", "U"]:
    n1 = [np.bincount(z["top1"], minlength=len(ids)) for z in load(b)]
    hub[b] = {"max": float(np.mean([n.max() for n in n1])), "over20": float(np.mean([(n > 20).sum() for n in n1])),
              "never": float(np.mean([(n == 0).sum() for n in n1]))}
    print(b, hub[b])
json.dump({"diffs": diffs, "hubness": hub}, open(ROOT / "results" / "stats.json", "w"), indent=1)
