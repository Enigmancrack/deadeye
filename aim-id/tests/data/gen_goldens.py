#!/usr/bin/env python3
"""Generate numeric oracle goldens for aim-id from the v8 preprocessing (OpenCV 5.0.0).

Run with: /home/enigma/.aim_venv/bin/python aim-id/tests/data/gen_goldens.py
Writes aim-id/tests/data/id_goldens.json (committed).
"""
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "fixtures"
OUT = Path(__file__).resolve().parent / "id_goldens.json"

SRC_IDX = [33, 263, 1, 61, 291]
DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
SAMPLE_PIXELS = [[56, 56], [40, 60], [70, 40], [20, 90], [90, 20]]


def align_matrix(lm, w, h):
    src = np.array(
        [[lm[i]["x"] * w, lm[i]["y"] * h] for i in SRC_IDX],
        dtype=np.float32,
    )
    m, _ = cv2.estimateAffinePartial2D(src, DST, method=cv2.LMEDS)
    return m


def pad_bbox(lm, w, h):
    xs = np.array([p["x"] for p in lm], dtype=np.float64) * w
    ys = np.array([p["y"] for p in lm], dtype=np.float64) * h
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * 2.7, (y1 - y0) * 2.7
    xi0 = int(max(0, cx - bw / 2))
    xi1 = int(min(w, cx + bw / 2))
    yi0 = int(max(0, cy - bh / 2))
    yi1 = int(min(h, cy + bh / 2))
    return [xi0, yi0, xi1, yi1]


def main():
    fixtures = {}
    for fid in ["f00", "f01", "f02", "f03", "f04", "f05"]:
        meta = json.loads((FIX / f"{fid}.json").read_text())
        with gzip.open(FIX / f"{fid}.bgr.gz", "rb") as f:
            raw = f.read()
        w, h = meta["w"], meta["h"]
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        face = meta["faces"][0]
        lm = face["landmarks"]
        m = align_matrix(lm, w, h)
        aligned = cv2.warpAffine(frame, m, (112, 112), borderValue=0.0)
        x0, y0, x1, y1 = pad_bbox(lm, w, h)
        crop = cv2.resize(frame[y0:y1, x0:x1], (80, 80), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (rgb - 127.5) / 128.0
        entry = {
            "kind": meta["kind"],
            "w": w,
            "h": h,
            "align_matrix": m.astype(np.float64).tolist(),
            "aligned_pixels_bgr": [
                [int(aligned[y, x, c]) for c in range(3)] for x, y in SAMPLE_PIXELS
            ],
            "aligned_preprocess_nhwc": [
                [float(blob[y, x, c]) for c in range(3)] for x, y in SAMPLE_PIXELS
            ],
            "pad_bbox": [x0, y0, x1, y1],
            "pad_crop_pixels_bgr": [
                [int(crop[y, x, c]) for c in range(3)]
                for y, x in [[0, 0], [40, 40], [79, 79]]
            ],
            "pad_softmax": [float(v) for v in face["pad_softmax"]],
        }
        fixtures[fid] = entry
    out = {
        "oracle": "cv2 %s numpy %s" % (cv2.__version__, np.__version__),
        "sample_pixels_xy": SAMPLE_PIXELS,
        "fixtures": fixtures,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
