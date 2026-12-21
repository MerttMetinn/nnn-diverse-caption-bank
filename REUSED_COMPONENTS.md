# Reused components

## Own earlier work

| Component | Source | Use here |
|---|---|---|
| Midterm project (same course) | https://github.com/MerttMetinn/nnn-blip-reference-bank | `src/nnn_core.py`, `src/arms.py`, `src/extract_clip.py`, `src/karpathy.py` (data folder made configurable), `tests/`, split ids, CLIP features, beam-search captions, banks A-E |

New in this project: `src/sample_captions.py`, `src/encode_sampled.py`, `src/banks.py`,
`src/run_*.py`, `src/caption_gallery.py`, `src/encode_degraded.py`, `scripts/`, `demo/`.

## Code, models and data by others

| Component | Source | Version | Use |
|---|---|---|---|
| `nnn-retrieval` (MIT) | PyPI | 1.0.1 | Reference implementation in the test |
| PyTorch, Transformers | pytorch.org, huggingface.co | `requirements.txt` | Running the models |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | Photo and text vectors |
| BLIP base captioning (BSD-3) | `Salesforce/blip-image-captioning-base` | `82a37760796d32b1411fe092ab5d4e227313294b` | Bank captions; trained on COCO |
| COCO val2014 photos | http://images.cocodataset.org/zips/val2014.zip | terms: https://cocodataset.org/#termsofuse | Archive, not in the repo |
| Karpathy splits and captions | https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip | - | Splits, queries, human banks; not in the repo |
| Flickr30k captions | in the Karpathy file | - | Wrong-domain bank B |
