#!/usr/bin/env python3
"""Dump reference fixtures from the Python (v8) pipeline for the Rust parity gate.

Sources: camera frames (--camera) or still images (--image, repeatable; deterministic
augmentations are generated so the fixture set is reproducible offline).

Writes, per frame:
  fixtures/fNN.bgr.gz    raw 640x480 BGR frame (as the app sees it, already mirrored)
  fixtures/fNN.json      FaceLandmarker outputs + arcface embedding + neural PAD score
  fixtures/manifest.json model paths, versions, proc size

Usage:
  ~/.aim_venv/bin/python tools/record_fixtures.py --image /tmp/lena.png --frames 6
  ~/.aim_venv/bin/python tools/record_fixtures.py --camera 0 --frames 6
"""
import argparse, gzip, json, os, sys, time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODELS = os.path.expanduser("~/.aim_models")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK = os.path.join(ROOT, "models", "face_landmarker.task")
ARCFACE = os.path.join(MODELS, "arcface.onnx")
PAD = os.path.join(MODELS, "minifasnet_v2.onnx")
PROC_W, PROC_H = 320, 240


def build_landmarker(num_faces=5, blendshapes=True):
    base = mp_python.BaseOptions(model_asset_path=TASK)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=num_faces,
        output_face_blendshapes=blendshapes,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.5,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts)


def align_face(frame, lm, w, h, size=112):
    """Exact mirror of FaceEmbedder.align_face (5-point, LMEDS) in head_predict_fortress_v8.py."""
    src = np.array([[lm[33].x * w, lm[33].y * h], [lm[263].x * w, lm[263].y * h],
                    [lm[1].x * w, lm[1].y * h], [lm[61].x * w, lm[61].y * h],
                    [lm[291].x * w, lm[291].y * h]], dtype=np.float32)
    dst = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(frame, M, (size, size), borderValue=0.0)


def embed(ort_sess, aligned_bgr):
    """Exact mirror of FaceEmbedder.embed: RGB, (x-127.5)/128, NHWC."""
    name_in = ort_sess.get_inputs()[0].name
    name_out = ort_sess.get_outputs()[0].name
    img = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = ((img - 127.5) / 128.0)[np.newaxis, ...]
    out = ort_sess.run([name_out], {name_in: blob})[0][0]
    n = float(np.linalg.norm(out))
    return (out / n) if n > 1e-9 else None


def pad_score(ort_sess, frame, lm, w, h):
    """Exact mirror of PADNeural.score: bbox*2.7, 80x80 INTER_AREA, BGR/255, CHW."""
    name_in = ort_sess.get_inputs()[0].name
    name_out = ort_sess.get_outputs()[0].name
    xs = np.array([p.x for p in lm]) * w
    ys = np.array([p.y for p in lm]) * h
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * 2.7, (y1 - y0) * 2.7
    xi0 = int(max(0, cx - bw / 2)); xi1 = int(min(w, cx + bw / 2))
    yi0 = int(max(0, cy - bh / 2)); yi1 = int(min(h, cy + bh / 2))
    if xi1 - xi0 < 20 or yi1 - yi0 < 20:
        return None
    crop = cv2.resize(frame[yi0:yi1, xi0:xi1], (80, 80), interpolation=cv2.INTER_AREA)
    blob = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]
    outv = ort_sess.run([name_out], {name_in: blob})[0][0]
    e = np.exp(outv - outv.max())
    return (e / (e.sum() + 1e-9)).tolist()


def augment(img, kind):
    if kind == "id":
        return img
    if kind == "rot+12":
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 12, 1.0)
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    if kind == "rot-12":
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), -12, 1.0)
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    if kind == "shift":
        M = np.array([[1.0, 0.0, 60.0], [0.0, 1.0, -25.0]], dtype=np.float64)
        return cv2.warpAffine(img, M, (int(img.shape[1]), int(img.shape[0])))
    if kind == "small":
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 0, 0.65)
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    if kind == "dark":
        return np.clip(img.astype(np.float32) * 0.6, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def load_source(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    h, w = img.shape[:2]
    s = max(640 / w, 480 / h)
    img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    y0, x0 = (h - 480) // 2, (w - 640) // 2
    return img[y0:y0 + 480, x0:x0 + 640].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default=os.path.join(ROOT, "fixtures"))
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    embedder = ort.InferenceSession(ARCFACE, so, providers=["CPUExecutionProvider"]) if os.path.exists(ARCFACE) else None
    pad_net = ort.InferenceSession(PAD, so, providers=["CPUExecutionProvider"]) if os.path.exists(PAD) else None

    frames = []
    if args.image:
        kinds = ["id", "rot+12", "rot-12", "shift", "small", "dark"]
        for p in args.image:
            base = load_source(p)
            for k in kinds[: max(1, args.frames)]:
                frames.append((augment(base, k), k))
    else:
        cap = cv2.VideoCapture(args.camera if args.camera is not None else 0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            print("[fix] camera open failed", file=sys.stderr)
            return 1
        while len(frames) < args.frames:
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append((cv2.flip(f, 1), "cam"))
        cap.release()

    lm = build_landmarker()
    dummy = np.zeros((PROC_H, PROC_W, 3), np.uint8)
    for i in range(3):
        lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=np.ascontiguousarray(dummy[..., ::-1])), i * 33)

    saved, t0, last_ts = 0, time.monotonic(), 70
    for frame, kind in frames:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        now = time.monotonic()
        ts = max(int((now - t0) * 1000), last_ts + 1)
        last_ts = ts
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        faces = []
        for i, l in enumerate(res.face_landmarks):
            entry = {
                "landmarks": [{"x": p.x, "y": p.y, "z": p.z} for p in l],
                "blendshapes": ([{"name": c.category_name, "score": float(c.score)} for c in res.face_blendshapes[i]]
                                if res.face_blendshapes else []),
                "matrix": (np.asarray(res.facial_transformation_matrixes[i], np.float32).tolist()
                           if res.facial_transformation_matrixes else None),
            }
            aligned = align_face(frame, l, w, h, 112)
            if aligned is not None and embedder is not None:
                emb = embed(embedder, aligned)
                if emb is not None:
                    entry["embedding"] = np.asarray(emb, np.float32).flatten().tolist()
            if pad_net is not None:
                ps = pad_score(pad_net, frame, l, w, h)
                if ps is not None:
                    entry["pad_softmax"] = [float(v) for v in ps]
            faces.append(entry)
        base = os.path.join(out, f"f{saved:02d}")
        with gzip.open(base + ".bgr.gz", "wb", compresslevel=6) as fh:
            fh.write(frame.tobytes())
        with open(base + ".json", "w") as fh:
            json.dump({"kind": kind, "ts_ms": ts, "w": w, "h": h, "faces": faces}, fh)
        print(f"[fix] f{saved:02d} ({kind}): {len(faces)} face(s)")
        saved += 1
    lm.close()

    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump({
            "proc_w": PROC_W, "proc_h": PROC_H, "frames": saved,
            "task": os.path.abspath(TASK), "mediapipe": getattr(mp, "__version__", "?"),
            "opencv": cv2.__version__, "numpy": np.__version__,
            "note": "landmarks normalized to the input image; multiply by w/h for pixels",
        }, fh, indent=2)
    print(f"[fix] wrote {saved} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
