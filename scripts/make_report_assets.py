"""Builds every result table (LaTeX) and figure of the report from the saved results.

No GPU and no new measurement. Run: python scripts/make_report_assets.py
Output: report/latex/tables/*.tex, report/latex/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "report/latex/tables", ROOT / "report/latex/figures"
GREY, BLUE, ORANGE, INK, MUTED = "#898781", "#2a78d6", "#d9571f", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c3c2b7", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


def load(p):
    with open(RES / p, encoding="utf-8") as f:
        return json.load(f)


def test(bank):
    return [json.load(open(p)) for p in sorted((RES / "test").glob(f"{bank}_seed*.json"))]


def mean(rows, key="r1"):
    return float(np.mean([r[key] for r in rows]))


def span(rows, key="r1"):
    v = [r[key] for r in rows]
    return f"{np.mean(v):.2f}" + (f" ({min(v):.2f}--{max(v):.2f})" if len(v) > 1 else "")


def table(name, cols, rows):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" if r else r"\midrule" for r in rows)
    (TAB / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


NAMES = {"A": "none (plain CLIP)", "I": "the bank photos themselves, no text", "B": "Flickr30k human, 5 per photo",
         "E": "beam caption, 1 per photo (midterm)", "E_rand": "random subset of E, size of E-dedup",
         "E_dedup": "E, repeats removed", "S1": "sampled captions, 1 per photo",
         "S5": "sampled captions, 5 per photo", "ES": "E + S5, repeats kept",
         "U_rand": "random subset of U, size of E", "U": r"\textbf{E + S5, repeats removed (proposed)}",
         "D": "COCO human, 1 per photo", "C": "COCO human, 5 per photo"}
SHORT = {"E_rand": "E-rand", "E_dedup": "E-dedup", "U_rand": "U-rand"}
s = lambda b: SHORT.get(b, b)
rows = [("Bank", "Reference bank", "Size", "R@1 (min--max)", "R@5", "R@10"), None]
for group in (["A", "I", "B"], ["E", "E_rand", "E_dedup", "S1", "S5", "ES", "U_rand", "U"], ["D", "C"]):
    for b in group:
        x = test(b)
        rows.append((s(b), NAMES[b], f"{x[0]['size']:,}" if "size" in x[0] else "--", span(x),
                     f"{mean(x, 'r5'):.2f}", f"{mean(x, 'r10'):.2f}"))
    rows.append(None)
table("main", "llrlrr", rows[:-1])

stats = load("stats.json")
why = {("U", "E"): "main claim: proposed vs midterm", ("U", "D"): "proposed vs one human caption",
       ("U", "C"): "proposed vs five human captions", ("U", "B"): "proposed vs wrong-domain human bank",
       ("E_dedup", "E"): "removing repeats", ("E_dedup", "E_rand"): "same, size matched",
       ("S1", "E"): "sampling instead of beam search, size matched", ("U_rand", "E"): "diversity only, size matched",
       ("U", "U_rand"): "more captions per photo", ("S5", "S1"): "five samples instead of one",
       ("U", "ES"): "removing repeats inside U", ("U", "S5"): "adding E and removing repeats",
       ("D", "E"): "gap left by the midterm method"}
D = {(d["a"], d["b"]): d for d in stats["diffs"]}
table("diffs", "llll", [("Comparison", "Difference", r"95\% CI", "Question"), None] +
      [(f"{s(a)} $-$ {s(b)}", f"${D[a, b]['diff']:+.2f}$", f"${D[a, b]['lo']:+.2f}$ to ${D[a, b]['hi']:+.2f}$", w)
       for (a, b), w in why.items()])

ex, fu, rob = load("extra.json"), load("fusion.json"), load("robust.json")
f3 = lambda r: (f"{r['1']:.2f}", f"{r['5']:.2f}", f"{r['10']:.2f}")
avg = lambda rs: {k: np.mean([r[k] for r in rs]) for k in ("1", "5", "10")}
m3 = lambda b: tuple(f"{mean(test(b), k):.2f}" for k in ("r1", "r5", "r10"))
table("unimodal", "llrrr", [
    ("System", "Evidence for a photo", "R@1", "R@5", "R@10"), None,
    ("Text only", "its generated caption", *f3(ex["text_only"])),
    ("Text only + U", "its generated caption, U-bank bias", *f3(avg(ex["text_only_nnn"]))),
    ("Image-only bank (I)", "photo vector, bias from photos", *m3("I")),
    ("Plain CLIP (A)", "photo vector", *m3("A")),
    ("Proposed (U)", "photo vector, bias from generated text", *m3("U")), None,
    ("Caption fusion", "photo and caption vectors", *f3(fu["fusion"])),
    ("Caption fusion + U", "photo and caption vectors, U-bank bias", *f3(avg(fu["fusion_U"])))])


def r(test_, level, bank, key="r1"):
    return mean([x for x in rob if (x["test"], x["level"], x["bank"]) == (test_, level, bank)], key)


LEVEL = {"clean": "clean", "blur4": "all photos blurred, radius 4 px", "blur8": "all photos blurred, radius 8 px",
         "blur8_half": "half of the photos blurred, 8 px", "short3": "first three words of the query"}
rr = [("Test input", *(s(b) for b in "ABEUD")), None]
for k, v in LEVEL.items():
    rr.append((v, *(f"{r('input', k, b):.2f}" for b in "ABEUD")))
    if k == "blur8_half":
        for key, lab in (("r1_blurred", "correct photo blurred"), ("r1_sharp", "correct photo sharp")):
            rr.append((r"\quad " + lab, *(f"{r('input', k, b, key):.2f}" for b in "ABEUD")))
table("robust", "lrrrrr", rr)

ps = {b: np.mean([x["r1"] for x in ex["pseudo"] if x["bank"] == b]) for b in "EU"}
table("pseudo", "lrr", [(r"$\alpha, k$ selected with", "E", "U"), None,
      ("real captions of the tuning photos", f"{mean(test('E')):.2f}", f"{mean(test('U')):.2f}"),
      ("generated captions of the tuning photos", f"{ps['E']:.2f}", f"{ps['U']:.2f}")])

hub = stats["hubness"]
table("hubness", "lrrr", [("Bank", "Largest hub", "Photos first for $>$20 queries", "Photos never first"), None] +
      [(s(b), *(f"{hub[b][k]:,.0f}" for k in ("max", "over20", "never"))) for b in ("A", "B", "E", "E_dedup", "S5", "U", "D", "C")])

meta = lambda p: [json.loads(x) for x in open(RES / "blip" / p, encoding="utf-8")][-1]
sm, c = meta("coco_sampled_meta.jsonl"), ex["cost"]
ms = lambda k: f"{c[k]['median_ms']:.2f} ms"
table("cost", "llr", [("Step", "When", "Cost"), None,
      ("5 sampled captions per photo", "offline, once", f"{sm['seconds_per_image']*1000:.0f} ms per photo, {sm['peak_gpu_mb']/1024:.1f} GB"),
      (f"30,009 photos (banks of 3 seeds)", "offline, once", f"{sm['seconds']/60:.1f} min"),
      ("Bias of 5,000 photos", "offline, when the archive changes", f"{c['bias_5000_photos']['median_ms']:.0f} ms"),
      (f"Bank in memory ({c['bank_vectors']:,} vectors)", "offline only", f"{c['bank_mb_float32']:.0f} MB"), None,
      ("Search, plain CLIP", "per query", ms("search_plain")), ("Search with the bias", "per query", ms("search_nnn")),
      ("Query encoding and search with the bias", "per query", ms("text_encoding_plus_search_nnn")),
      ("Peak GPU memory online", "", f"{c['peak_gpu_mb_online']} MB")])

# Figure 1: pipeline
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.set(xlim=(-1.5, 101), ylim=(1, 41)); ax.axis("off")


def box(x, y, w, h, text, color=MUTED, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fill, ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))


ax.text(0, 38.5, "Offline, once per archive", fontsize=9, color=MUTED, weight="bold")
box(0, 25, 13, 9, "Archive photos\n(no captions)")
box(20, 31, 20, 6, "BLIP beam search\n1 caption", GREY)
box(20, 22, 20, 6, "BLIP nucleus sampling\n5 captions", BLUE, "#eaf2fc")
box(47, 25, 15, 9, "Merge, remove\nrepeated texts", BLUE, "#eaf2fc")
box(69, 25, 12, 9, "CLIP text\nencoder\n(frozen)")
box(87, 25, 12, 9, "Bias b(r)\nper photo")
for a, b in (((13.6, 31), (19.4, 34)), ((13.6, 28), (19.4, 25)), ((40.6, 34), (46.4, 31)), ((40.6, 25), (46.4, 28)),
             ((62.6, 29.5), (68.4, 29.5)), ((81.6, 29.5), (86.4, 29.5))):
    arrow(a, b)
ax.plot([0, 99], [17.5, 17.5], color="#d8d7d0", lw=1, ls="--")
ax.text(0, 14.8, "Online, per query", fontsize=9, color=MUTED, weight="bold")
box(0, 3, 13, 8, "User's text\nquery")
box(20, 3, 20, 8, "CLIP text encoder\n(frozen)")
box(47, 3, 30, 8, "score = similarity(query, photo)\n− b(r)")
box(87, 3, 12, 8, "Ranked\nphotos")
for a, b in (((13.6, 7), (19.4, 7)), ((40.6, 7), (46.4, 7)), ((77.6, 7), (86.4, 7)), ((93, 24.4), (72, 11.6))):
    arrow(a, b)
fig.savefig(FIG / "pipeline.png"); plt.close(fig)

# Figure 2: Recall@1 per bank
order = ["A", "B", "E", "E_dedup", "S1", "S5", "U", "D", "C"]
lab = {"A": "A  no bank", "B": "B  Flickr30k human", "E": "E  beam caption (midterm)", "E_dedup": "E-dedup  repeats removed",
       "S1": "S1  1 sampled caption", "S5": "S5  5 sampled captions", "U": "U  proposed", "D": "D  1 human caption", "C": "C  5 human captions"}
fig, ax = plt.subplots(figsize=(7, 3.5))
for y, b in enumerate(order):
    v = [x["r1"] for x in test(b)]
    col = BLUE if b == "U" else ORANGE if b in "CD" else GREY
    ax.plot([min(v), max(v)], [y, y], color=col, lw=2)
    ax.plot(np.mean(v), y, "o", color=col, ms=8, mec="white", mew=1.2)
    ax.text(max(v) + 0.2, y, f"{np.mean(v):.2f}", va="center")
ax.set_yticks(range(len(order)), [lab[b] for b in order], color=INK)
ax.set(xlim=(30, 39.5), xlabel="Recall@1 on the test set (%), mean and range of three bank seeds")
ax.grid(axis="x", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.savefig(FIG / "recall.png"); plt.close(fig)

# Figure 3: missing and wrong-domain bank
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), sharey=True)
for ax, key, xs, title in ((axes[0], "missing", [.01, .05, .1, .25, .5, 1.], "Share of bank photos available"),
                           (axes[1], "wrong", [0., .25, .5, .75, 1.], "Share of bank replaced by Flickr30k captions")):
    for b, col, mark in (("E", GREY, "s"), ("U", BLUE, "o")):
        ys = [r(key, x, b) for x in xs]
        pos = range(len(xs))
        ax.plot(pos, ys, color=col, marker=mark, lw=2, ms=6)
        ax.annotate(b, (len(xs) - 1, ys[-1]), xytext=(8, 0), textcoords="offset points", color=col, weight="bold", va="center")
    ax.axhline(mean(test("A")), color=MUTED, ls=":", lw=1.2)
    ax.text(0, mean(test("A")) + 0.15, "plain CLIP", color=MUTED, fontsize=9)
    ax.set_xticks(range(len(xs)), [f"{x:.0%}" for x in xs]); ax.set_xlabel(title)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Recall@1 (%)")
fig.savefig(FIG / "bank_robustness.png"); plt.close(fig)
print(sorted(p.name for p in [*TAB.iterdir(), *FIG.iterdir()]))
