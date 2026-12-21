# Searching an Unlabelled Photo Archive

Diverse generated captions as a reference bank for hubness correction.
Practical project for YZM5110 Multimodal Learning (Fall 2026). Continues the
[midterm project](https://github.com/MerttMetinn/nnn-blip-reference-bank).

**Problem.** CLIP can search a photo archive that has no captions, but a few "hub" photos
appear first for many unrelated queries. Nearest Neighbor Normalization (NNN,
https://arxiv.org/abs/2410.24114) corrects this, but needs example queries that a new archive
does not have.

**Contribution.** The bank of example queries is generated from the photos and made varied:
one beam-search caption plus five sampled captions per photo, repeated texts removed.

| System (COCO test, 3 seeds) | Recall@1 |
|---|---|
| Plain CLIP | 30.49 |
| Midterm: one generated caption per photo | 37.26 |
| **Proposed bank (U)** | **37.99** |
| One human caption per photo | 37.98 |
| Five human captions per photo | 38.08 |

Proposed minus midterm: +0.73 points, 95% interval 0.46 to 1.01. Main limitation: the captioner
(BLIP) was trained on COCO, so a truly new archive may gain less.

## Setup (Windows, Python 3.12)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Small runnable example (no dataset, no GPU)

```bat
python tests\test_nnn_core.py
python demo\app.py --check
python demo\app.py
```

The last command serves http://127.0.0.1:8010. The first run downloads CLIP (about 600 MB);
photos are loaded from the COCO website unless the dataset is present. Try "A pile of luggage..."
(typical case), "The black and white..." (only the proposed bank is right), "a white cow..."
(made worse), and the "Blurred archive" box (degraded input).

## Full evaluation

Needs a CUDA GPU (tested with 8 GB). Download into `data/`, or set `YZM_DATA_DIR` to an existing folder:

- `coco/val2014/`: http://images.cocodataset.org/zips/val2014.zip (6.6 GB)
- `karpathy/extracted/`: https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip

```bat
python src\extract_clip.py          & rem CLIP features, 5 min
python src\encode_blip.py           & rem beam captions of the midterm (saved in results\blip)
python src\sample_captions.py       & rem five sampled captions per photo, 13 min; skipped if saved
python src\encode_sampled.py
python src\run_main.py tune         & rem alpha and k on the tuning set
python src\run_main.py test         & rem locked values on the test set
python src\caption_gallery.py       & rem 5 min
python src\encode_degraded.py
python src\run_robust.py
python src\run_extra.py
python src\run_fusion.py
python scripts\stats.py
python scripts\failure_analysis.py
python scripts\make_report_assets.py
```

`scripts\make_report_assets.py` rebuilds every table and figure from `results\` without a GPU.
Tuning-set pilots: `scripts\pilot_dedup.py`, `scripts\pilot_banks.py`.
Seeds: 0, 1, 2 (bank photos); caption sampling is seeded per batch of 32.

**Limits of reproducibility.** Models come from Hugging Face at pinned revisions. Sampled captions
can differ on other hardware, so the generated captions and per-query ranks are saved in `results/`.

## Layout

`src/` system and experiments, `scripts/` statistics, tables and figures, `demo/` web demo,
`results/` saved results, `report/latex/` report source, `REUSED_COMPONENTS.md`, `AI_USAGE.md`.
