"""Failure analysis of the proposed bank U on the test set (seed 0) and the demo assets.

Output: results/failure.json, results/failure.md, demo/assets.npz, demo/examples.json
Run: python scripts/failure_analysis.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arms import eval_set
from banks import BankStore
from karpathy import ROOT, load_karpathy
from nnn_core import nnn_bias, top_reference_sims

store = BankStore()
ids = np.array(store.splits["coco_test"])
q, g, t = eval_set(store.feats, ids)
target = t.cpu().numpy()
rows = np.isin(store.feats["coco_txt_image"], ids)
rec = {r["cocoid"]: r for r in load_karpathy("coco") if r["split"] == "test"}
text = {s["sentid"]: s["raw"].strip() for r in rec.values() for s in r["sentences"]}
texts = [text[int(s)] for s in store.feats["coco_txt_sentid"][rows]]
Z = {b: np.load(ROOT / "results" / "test" / f"{b}_seed0.npz") for b in "ADEU"}
R = {b: z["rank"] for b, z in Z.items()}
G = g.cpu().numpy()

out = {}
for b in "ADE":
    u, o = R["U"] == 0, R[b] == 0
    out[f"U_vs_{b}"] = {"both_right": int((u & o).sum()), "only_U": int((u & ~o).sum()),
                        f"only_{b}": int((~u & o).sum()), "both_wrong": int((~u & ~o).sum())}
miss = R["U"] > 0
out["U_misses"] = {"count": int(miss.sum()), "correct_in_rank_2_5": float((R["U"][miss] < 5).mean()),
                   "correct_in_rank_6_10": float(((R["U"][miss] >= 5) & (R["U"][miss] < 10)).mean()),
                   "correct_beyond_100": float((R["U"][miss] >= 100).mean())}
# Are misses near-duplicates? Image-image similarity of the wrong top photo and the correct one.
sim = (G[Z["U"]["top1"][miss]] * G[target[miss]]).sum(1)
rand = (G[np.random.default_rng(0).integers(0, len(G), miss.sum())] * G[target[miss]]).sum(1)
out["top1_vs_correct_photo_similarity"] = {"U_misses_mean": float(sim.mean()), "random_photo_mean": float(rand.mean())}
words = np.array([len(x.split()) for x in texts])
out["r1_by_query_words"] = {n: {"queries": int(m.sum()), "A": 100 * float((R["A"][m] == 0).mean()),
                                "U": 100 * float((R["U"][m] == 0).mean())}
                            for n, m in {"<=8": words <= 8, "9-10": (words > 8) & (words <= 10),
                                         "11-13": (words > 10) & (words <= 13), ">=14": words > 13}.items()}
broken = re.compile(r"\b(gi|gis)\b")
out["captions_with_truncated_giraffe"] = {"beam": sum(bool(broken.search(x)) for x in store.beam_text),
                                          "beam_total": len(store.beam_text),
                                          "sampled": sum(bool(broken.search(x)) for x in store.s_text),
                                          "sampled_total": len(store.s_text)}
json.dump(out, open(ROOT / "results" / "failure.json", "w"), indent=1)
print(json.dumps(out, indent=1))

rng = np.random.default_rng(0)
first = lambda n: rec[int(ids[n])]["sentences"][0]["raw"].strip()
md = ["# Failure cases of the proposed bank U (test, seed 0)", "", "Queries drawn at random (seed 0).", ""]
for title, m in {"Fixed by U (plain CLIP wrong)": ~miss & (R["A"] > 0),
                 "Broken by U (plain CLIP right)": miss & (R["A"] == 0),
                 "Both wrong": miss & (R["A"] > 0)}.items():
    md += [f"## {title}: {m.sum()} queries", "", "| Query | Rank plain | Rank U | U's top photo (first caption) |", "|---|---|---|---|"]
    md += [f"| {texts[i]} | {R['A'][i] + 1} | {R['U'][i] + 1} | {first(Z['U']['top1'][i])} |"
           for i in rng.choice(np.where(m)[0], 10, replace=False)] + [""]
(ROOT / "results" / "failure.md").write_text("\n".join(md), encoding="utf-8")

# Demo: example queries are random draws from each case, not hand-picked.
examples = []
for label, m, n in [("Hub corrected", (R["U"] == 0) & (R["A"] > 0) & (R["A"] < 5), 3),
                    ("Still wrong", (R["U"] >= 5) & (R["U"] < 50), 2),
                    ("Made worse", miss & (R["A"] == 0), 1)]:
    for i in rng.choice(np.where(m)[0], n, replace=False):
        examples.append({"case": label, "query": texts[i], "target": int(ids[target[i]])})
examples.append({"case": "Incomplete query", "query": " ".join(examples[0]["query"].split()[:3]),
                 "target": examples[0]["target"]})
i = rng.choice(np.where((R["U"] == 0) & (R["E"] > 0) & (R["A"] > 0))[0])
examples.insert(3, {"case": "Only proposed right", "query": texts[i], "target": int(ids[target[i]])})
json.dump(examples, open(ROOT / "demo" / "examples.json", "w", encoding="utf-8"), indent=1)
blur = np.load(ROOT / "features" / "degraded_test.npz")["blur8"]
assets = {"ids": ids, "clean": G.astype(np.float16), "blur": blur.astype(np.float16),
          "top1_count": np.bincount(Z["A"]["top1"], minlength=len(ids))}
for b in "EU":
    best = json.load(open(ROOT / "results" / "tune" / f"{b}_seed0.json"))["best"]
    refs = torch.from_numpy(store.bank(b, 0)).cuda()
    for name, X in {"clean": g, "blur": torch.from_numpy(blur).cuda()}.items():
        assets[f"bias_{b}_{name}"] = nnn_bias(top_reference_sims(X, refs, best["k"]), best["k"],
                                             best["alpha"]).cpu().numpy()
np.savez_compressed(ROOT / "demo" / "assets.npz", **assets)
print(json.dumps(examples, indent=1), (ROOT / "demo" / "assets.npz").stat().st_size / 2**20, "MB")
