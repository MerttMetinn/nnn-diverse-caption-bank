"""Reference banks. Every COCO bank of a seed is built from the same 22,657 archive images.

  B       Flickr30k human captions, 5 per image (wrong domain)
  C / D   COCO human captions, 5 / 1 per image (upper bounds, not available in a new archive)
  E       BLIP beam-search captions, 1 per image (midterm method, baseline here)
  I       the bank images themselves, no text (image-only alternative)
  E_dedup E with repeated texts removed
  E_rand  random subset of E with the size of E_dedup (size control)
  S1, S5  1 / 5 nucleus-sampled BLIP captions per image
  ES      E + S5, repeats kept
  U       E + S5, repeats removed (proposed, frozen before the test run)
  U_rand  random subset of U with the size of E (size control)
"""
import json

import numpy as np

from arms import load_features, load_splits, reference_pool
from karpathy import ROOT

BANKS = ["B", "C", "D", "E", "I", "E_dedup", "E_rand", "S1", "S5", "ES", "U", "U_rand"]


class BankStore:
    def __init__(self):
        self.feats, self.splits = load_features(), load_splits()
        f = self.feats
        with open(ROOT / "results" / "blip" / "coco_captions.jsonl", encoding="utf-8") as fh:
            text = {r["image_id"]: r["caption"] for r in map(json.loads, fh)}
        self.beam_text = np.array([text[int(i)] for i in f["blip_coco_txt_image"]])
        meta = np.load(ROOT / "features" / "sampled_txt_meta.npz")
        self.s_image, self.s_slot, self.s_text = meta["image_id"], meta["slot"], meta["text"]
        self.s_vec = np.load(ROOT / "features" / "sampled_txt.npy")

    def generated(self, images, beam=True, sampled=5, dedup=True):
        """Generated captions (vectors) of the given bank images."""
        vec, txt = [], []
        if beam:
            m = np.isin(self.feats["blip_coco_txt_image"], images)
            vec.append(self.feats["blip_coco_txt"][m]); txt.append(self.beam_text[m])
        if sampled:
            m = np.isin(self.s_image, images) & (self.s_slot < sampled)
            vec.append(self.s_vec[m]); txt.append(self.s_text[m])
        vec, txt = np.concatenate(vec), np.concatenate(txt)
        return vec[np.unique(txt, return_index=True)[1]] if dedup else vec

    def bank(self, name, seed):
        pool = self.splits["coco_pool"][str(seed)]
        rng = np.random.default_rng(seed)
        if name in "BCD":
            return reference_pool(name, seed, self.feats, self.splits, "cpu").numpy()
        if name == "I":
            return self.feats["coco_img"][np.isin(self.feats["coco_img_ids"], pool)]
        if name == "E_rand":
            E = self.bank("E", seed)
            return E[rng.choice(len(E), len(self.bank("E_dedup", seed)), replace=False)]
        if name == "U_rand":
            U = self.bank("U", seed)
            return U[rng.choice(len(U), len(pool), replace=False)]
        spec = {"E": (True, 0, False), "E_dedup": (True, 0, True), "S1": (False, 1, False),
                "S5": (False, 5, False), "ES": (True, 5, False), "U": (True, 5, True)}[name]
        return self.generated(pool, *spec)
