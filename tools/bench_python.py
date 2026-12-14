#!/usr/bin/env python3
"""Per-stage latency baseline of the Python pipeline (v8) on the recorded fixtures.

Prints p50/p95 ms per stage, which is what the Rust port must beat.
Usage: ~/.aim_venv/bin/python tools/bench_python.py [--iters 25]
"""
import argparse, glob, gzip, json, os, statistics, sys, time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK = os.path.join(ROOT, "models", "face_landmarker.task")
ARCFACE = os.path.expanduser("~/.aim_models/arcface.onnx")
PAD = os.path.expanduser("~/.aim_models/minifasnet_v2.onnx")
PROC_W, PROC_H = 320, 240


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1))))]


def load_frames():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "fixtures", "f*.bgr.gz"))):
        with gzip.open(f, "rb") as fh:
            buf = fh.read()
        out.append(np.frombuffer(buf, np.uint8).reshape(480, 640, 3).copy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=25)
    args = ap.parse_args()
    frames = load_frames()
    if not frames:
        print("no fixtures; run tools/record_fixtures.py first", file=sys.stderr)
        return 1

    base = mp_python.BaseOptions(model_asset_path=TASK)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base, running_mode=mp_vision.RunningMode.VIDEO, num_faces=5,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.35, min_face_presence_confidence=0.4,
        min_tracking_confidence=0.5)
    lm = mp_vision.FaceLandmarker.create_from_options(opts)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    arc = ort.InferenceSession(ARCFACE, so, providers=["CPUExecutionProvider"])
    pad = ort.InferenceSession(PAD, so, providers=["CPUExecutionProvider"])
    arc_in, arc_out = arc.get_inputs()[0].name, arc.get_outputs()[0].name
    pad_in, pad_out = pad.get_inputs()[0].name, pad.get_outputs()[0].name

    t = {"resize320": [], "bgr2rgb": [], "landmarker": [], "arcface112": [], "pad80": [], "hud_text": []}
    ts_ms = 70
    for i in range(args.iters):
        f = frames[i % len(frames)]
        a = time.perf_counter()
        small = cv2.resize(f, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        t["resize320"].append((time.perf_counter() - a) * 1e3)

        a = time.perf_counter()
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        t["bgr2rgb"].append((time.perf_counter() - a) * 1e3)

        a = time.perf_counter()
        ts_ms += 33
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        t["landmarker"].append((time.perf_counter() - a) * 1e3)

        if res.face_landmarks:
            l = res.face_landmarks[0]
            h, w = f.shape[:2]
            src = np.array([[l[33].x * w, l[33].y * h], [l[263].x * w, l[263].y * h],
                            [l[1].x * w, l[1].y * h], [l[61].x * w, l[61].y * h],
                            [l[291].x * w, l[291].y * h]], dtype=np.float32)
            dst = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                            [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
            a = time.perf_counter()
            M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
            aligned = cv2.warpAffine(f, M, (112, 112), borderValue=0.0)
            img = ((cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0)[np.newaxis, ...]
            arc.run([arc_out], {arc_in: img})
            t["arcface112"].append((time.perf_counter() - a) * 1e3)

            xs = np.array([p.x for p in l]) * w
            ys = np.array([p.y for p in l]) * h
            a = time.perf_counter()
            c = cv2.resize(f[int(ys.min()):int(ys.max()), int(xs.min()):int(xs.max())], (80, 80),
                           interpolation=cv2.INTER_AREA)
            pad.run([pad_out], {pad_in: (c.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]})
            t["pad80"].append((time.perf_counter() - a) * 1e3)

        a = time.perf_counter()
        f2 = f.copy()
        for j in range(12):
            cv2.putText(f2, f"P -12.3 Y +4.5 R -1.0  FPS 42  id:unknown  tr 30", (20, 30 + j * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        t["hud_text"].append((time.perf_counter() - a) * 1e3)

    lm.close()
    print(f"{'stage':<14}{'p50':>8}{'p95':>8}{'n':>6}")
    for k, v in t.items():
        print(f"{k:<14}{statistics.median(v):>8.2f}{pct(v, 95):>8.2f}{len(v):>6}")
    tot = sum(statistics.median(v) for v in t.values())
    print(f"{'sum(p50)':<14}{tot:>8.2f}   -> theoretical {1000.0 / tot:.1f} FPS single-threaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
