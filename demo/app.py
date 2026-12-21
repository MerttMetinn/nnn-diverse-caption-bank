"""Archive search demo: plain CLIP, midterm bank (E) and proposed bank (U) side by side.

Needs only this folder and the CLIP text encoder (downloaded once, about 600 MB); no dataset
and no GPU. Photos are read from YZM_DATA_DIR if present, otherwise the browser loads them
from the COCO website.

Run: python demo/app.py            then open http://127.0.0.1:8010
     python demo/app.py --check    runs the examples without the browser
"""
import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizerFast

HERE = Path(__file__).resolve().parent
MODEL_ID, REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
PHOTOS = Path(os.environ.get("YZM_DATA_DIR", HERE.parent / "data")) / "coco" / "val2014"

A = dict(np.load(HERE / "assets.npz"))
A["clean"], A["blur"] = A["clean"].astype(np.float32), A["blur"].astype(np.float32)
IDS = [int(i) for i in A["ids"]]
EXAMPLES = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
MODEL = CLIPModel.from_pretrained(MODEL_ID, revision=REVISION).eval()
TOKENIZER = CLIPTokenizerFast.from_pretrained(MODEL_ID, revision=REVISION)


@torch.no_grad()
def encode(text):
    tok = TOKENIZER(text, truncation=True, max_length=77, return_tensors="pt")
    v = MODEL.text_projection(MODEL.text_model(**tok).pooler_output)[0].numpy()
    return v / np.linalg.norm(v)


def search(text, archive, target=None, k=6):
    start = time.perf_counter()
    scores = A[archive] @ encode(text)
    out = {}
    for name, bias in (("plain", 0), ("E", A[f"bias_E_{archive}"]), ("U", A[f"bias_U_{archive}"])):
        s = scores - bias
        out[name] = {"photos": [{"id": IDS[i], "hub": int(A["top1_count"][i])}
                                for i in np.argsort(-s)[:k]]}
        if target in IDS:
            out[name]["rank"] = int((s > s[IDS.index(target)]).sum()) + 1
    out["ms"] = round(1000 * (time.perf_counter() - start), 1)
    return out


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", code=200, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for h in headers:
            self.send_header(*h)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        args = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            return self.reply((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/examples":
            return self.reply(json.dumps(EXAMPLES).encode())
        if url.path == "/search":
            text = args.get("q", "").strip()[:500]
            target = args.get("target", "")
            if not text or args.get("archive", "clean") not in ("clean", "blur"):
                return self.reply(b'{"error": "empty query or unknown archive"}', code=400)
            return self.reply(json.dumps(search(text, args.get("archive", "clean"),
                                                int(target) if target.isdigit() else None)).encode())
        if url.path.startswith("/photo/") and url.path[7:].isdigit() and int(url.path[7:]) in IDS:
            name = f"COCO_val2014_{int(url.path[7:]):012d}.jpg"
            if (PHOTOS / name).exists():
                return self.reply((PHOTOS / name).read_bytes(), "image/jpeg")
            return self.reply(b"", code=302, headers=[
                ("Location", f"http://images.cocodataset.org/val2014/{name}")])
        self.reply(b"not found", "text/plain", 404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    search("warm-up", "clean")          # the first call is slow
    if a.check:
        for e in EXAMPLES:
            for archive in ("clean", "blur"):
                r = search(e["query"], archive, e["target"])
                print(f"{e['case']:17s} {archive:5s} rank of the correct photo: "
                      f"plain {r['plain']['rank']}, midterm {r['E']['rank']}, proposed {r['U']['rank']}"
                      f"  | {e['query']}")
    else:
        print(f"http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
        ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
