#!/usr/bin/env python3
"""Generate deterministic numeric reference goldens for aim-live from v8.

Calls the read-only Python reference
/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py directly
(importlib), never reimplementing its cv2/numpy logic. Inputs are fixture
frames/landmarks or small deterministic synthetic arrays; every input is
stored under aim-live/tests/data/inputs or described in tests/data/README.md.

Usage:
  /home/enigma/.aim_venv/bin/python scripts/wave2/gen_live_goldens.py
  /home/enigma/.aim_venv/bin/python scripts/wave2/gen_live_goldens.py --check
  /home/enigma/.aim_venv/bin/python scripts/wave2/gen_live_goldens.py --check --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V8_PATH = Path("/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py")
FIXTURES = ROOT / "fixtures"
DEFAULT_OUT = ROOT / "aim-live" / "tests" / "data"
W, H = 320, 240


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def load_v8():
    # never drop __pycache__ into the read-only reference dir
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("aim_fortress_v8_ref", str(V8_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {V8_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_fixture(name: str):
    """Return (bgr 640x480 uint8, landmarks list of dicts, json dict)."""
    raw = gzip.open(FIXTURES / f"{name}.bgr.gz", "rb").read()
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(480, 640, 3).copy()
    meta = json.loads((FIXTURES / f"{name}.json").read_text())
    lm = meta["faces"][0]["landmarks"]
    return frame, lm, meta


def resize_proc(frame):
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


def lm_rows(lm):
    return np.array([[p["x"], p["y"], p["z"]] for p in lm], dtype=np.float64)


class LandmarkView:
    """Minimal .x/.y/.z object matching mediapipe landmark attribute access."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


def lm_objects(rows):
    return [LandmarkView(r[0], r[1], r[2]) for r in rows]


def face_bbox(rows, w, h):
    xs = rows[:, 0] * w
    ys = rows[:, 1] * h
    x0 = int(max(0, xs.min()))
    x1 = int(min(w - 1, xs.max()))
    y0 = int(max(0, ys.min()))
    y1 = int(min(h - 1, ys.max()))
    return x0, y0, x1, y1


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def json_bytes(obj):
    text = json.dumps(clean(obj), indent=2, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def bin_bytes(arr, dtype):
    a = np.ascontiguousarray(arr).astype(dtype)
    return a.tobytes()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------
# artifact builder
# ----------------------------------------------------------------------------
class Builder:
    def __init__(self):
        self.artifacts: dict[str, bytes] = {}
        self.docs: list[dict] = []

    def add_json(self, rel, obj):
        self.artifacts[rel] = json_bytes(obj)

    def add_bin(self, rel, arr, dtype):
        self.artifacts[rel] = bin_bytes(arr, dtype)

    def doc(self, *, file, v8_ref, inputs, expected, tolerance, notes=""):
        self.docs.append(
            dict(file=file, v8_ref=v8_ref, inputs=inputs, expected=expected,
                 tolerance=tolerance, notes=notes)
        )


def fmt_expected(v: object, max_items: int = 12) -> str:
    if isinstance(v, bool) or isinstance(v, (int, float)) or v is None:
        return repr(v)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        parts: list[str] = []
        for k in list(v.keys())[:max_items]:
            parts.append(f"{k}={fmt_expected(v[k], max_items=4)}")
        if len(v) > max_items:
            parts.append(f"...({len(v)} keys)")
        return "{" + ", ".join(parts) + "}"
    if isinstance(v, (list, tuple)):
        if len(v) <= max_items:
            elems: list[str] = [fmt_expected(x, max_items=4) for x in v]
            return "[" + ", ".join(elems) + "]"
        return f"[{len(v)} items; first={fmt_expected(v[0], 4)}, last={fmt_expected(v[-1], 4)}]"
    return str(v)


def render_readme(builder: Builder) -> str:
    lines: list[str] = [
        "# aim-live reference goldens",
        "",
        "Generated by `scripts/wave2/gen_live_goldens.py` using",
        "`/home/enigma/.aim_venv/bin/python`. The script imports and calls the",
        "read-only reference",
        "`/home/enigma/projekty/aim-fortress/head_predict_fortress_v8.py` directly",
        "(OpenCV 5.0.0 / numpy 2.5.3 in the venv). Do not hand-edit these files;",
        "re-run the generator and verify with `--check`.",
        "",
        "Binary inputs/outputs are raw little-endian arrays; dtype/shape is stated",
        "per file below. `fixtures/fNN` refers to `fixtures/fNN.bgr.gz` (640x480",
        "BGR uint8) and `fixtures/fNN.json` (landmarks normalized fractions).",
        "Landmark bins are float64 LE `[478,3]` rows `(x,y,z)` normalized; multiply",
        "x by w and y by h for pixels. BGR frame bins are `[240,320,3]` uint8 at",
        "proc 320x240 (resized from the 640x480 fixture with cv2 INTER_AREA).",
        "",
        "Tolerances: exact for ints/bools/strings; float tolerances are listed per",
        "golden. Pure numpy/math units use tight 1e-9..1e-6 bounds; cv2-dependent",
        "units allow small pixel/rounding deltas as stated; RPPG heart rate is",
        "within +/-3 bpm.",
        "",
        "## Goldens",
        "",
    ]
    for d in builder.docs:
        lines.append(f"### `{d['file']}`")
        lines.append("")
        lines.append(f"- **v8 symbol/line:** {d['v8_ref']}")
        lines.append(f"- **Inputs/units:** {d['inputs']}")
        lines.append(f"- **Expected:** {d['expected']}")
        lines.append(f"- **Tolerance:** {d['tolerance']}")
        if d.get("notes"):
            lines.append(f"- **Notes:** {d['notes']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------------
# golden sections
# ----------------------------------------------------------------------------
def build_all(v8, b: Builder):
    # ---- load fixtures ----
    fixtures = {}
    for name in ("f00", "f03", "f05"):
        frame, lm, meta = load_fixture(name)
        f320 = resize_proc(frame)
        rows = lm_rows(lm)
        fixtures[name] = dict(frame=frame, frame320=f320, rows=rows, lm=lm, meta=meta,
                              objs=lm_objects(rows))
        b.add_bin(f"inputs/{name}_lm.bin", rows, "<f8")
        b.add_bin(f"inputs/{name}_320x240_bgr.bin", f320, np.uint8)
        if name in ("f00", "f03"):
            gray = cv2.cvtColor(f320, cv2.COLOR_BGR2GRAY)
            fixtures[name]["gray320"] = gray
            b.add_bin(f"inputs/{name}_320x240_gray.bin", gray, np.uint8)

    f03 = fixtures["f03"]
    f00 = fixtures["f00"]

    # ================= 1. RPPG + _skin_mask =================
    x0, y0, x1, y1 = face_bbox(f03["rows"], W, H)
    roi = np.ascontiguousarray(f03["frame320"][y0:y1, x0:x1].copy())
    rh, rw = roi.shape[:2]
    b.add_bin("inputs/f03_face_roi_bgr.bin", roi, np.uint8)

    mask = v8.RPPG._skin_mask(roi)
    assert mask is not None
    mbool = mask > 0
    mask_count = int(np.count_nonzero(mask))
    packed_mask = np.packbits(mbool.reshape(-1)).tobytes().hex()
    mean_bgr = [float(np.mean(roi[:, :, c][mbool])) for c in range(3)]
    inner_box = [rw // 5, rh // 5, 4 * rw // 5, 4 * rh // 5]

    # _skin_mask edge cases: all return None
    edge_cases = {}
    for label, arr in (
        ("empty_roi", np.zeros((0, 0, 3), np.uint8)),
        ("black_48x48", np.zeros((48, 48, 3), np.uint8)),
        ("tiny_skin_10x10", np.full((10, 10, 3), (156, 167, 229), np.uint8)),
    ):
        res = v8.RPPG._skin_mask(arr)
        edge_cases[label] = None if res is None else int(np.count_nonzero(res))

    def make_deltas(wave, amps=(1.5, 4.0, 0.8)):
        vals = []
        for amp in amps:
            vals.append([int(v) for v in np.round(amp * wave).astype(np.int64)])
        return vals

    n_frames = 300
    t_pulse = np.arange(n_frames) / 30.0
    f_pulse = 1.25  # 75 bpm
    w_fund = np.sin(2 * np.pi * f_pulse * t_pulse)
    w_harm = np.sin(2 * np.pi * f_pulse * t_pulse) + np.sin(4 * np.pi * f_pulse * t_pulse)
    deltas_fund = make_deltas(w_fund)
    deltas_harm = make_deltas(w_harm)

    def run_rppg(deltas, checkpoints):
        eng = v8.RPPG()
        rows_out = []
        cset = set(checkpoints)
        for k in range(n_frames):
            img = roi.astype(np.int16)
            for c in range(3):
                img[:, :, c] = np.clip(img[:, :, c] + deltas[c][k], 0, 255)
            eng.update(k / 30.0, img.astype(np.uint8))
            if k in cset:
                last = eng.samples[-1] if eng.samples else None
                rows_out.append({
                    "frame": k,
                    "now": k / 30.0,
                    "bpm": eng.bpm,
                    "quality": eng.quality,
                    "samples": len(eng.samples),
                    "samples_last": None if last is None else [float(v) for v in last],
                })
        return eng, rows_out

    checkpoints = [0, 59, 60, 104, 105, 120, 150, 195, 240, 299]
    rppg_pulse, rppg_pulse_rows = run_rppg(deltas_fund, checkpoints)
    rppg_harm, rppg_harm_rows = run_rppg(deltas_harm, checkpoints)

    # static ROI: mask valid, means constant -> sy<1e-6 early return, bpm stays None
    rppg_static = v8.RPPG()
    static_rows = []
    for k in range(n_frames):
        rppg_static.update(k / 30.0, roi)
        if k in (0, 60, 105, 299):
            static_rows.append({
                "frame": k, "now": k / 30.0, "bpm": rppg_static.bpm,
                "quality": rppg_static.quality, "samples": len(rppg_static.samples),
            })
    rppg_pulse_final = {"bpm": rppg_pulse.bpm, "quality": rppg_pulse.quality,
                        "samples": len(rppg_pulse.samples)}
    rppg_harm_final = {"bpm": rppg_harm.bpm, "quality": rppg_harm.quality,
                       "samples": len(rppg_harm.samples)}
    rppg_pulse.reset()
    reset_state = {"bpm": rppg_pulse.bpm, "quality": rppg_pulse.quality,
                   "samples": len(rppg_pulse.samples), "last_update": rppg_pulse.last_update}

    rppg_obj = {
        "fixture": "f03",
        "roi": {"file": "inputs/f03_face_roi_bgr.bin", "shape": [rh, rw, 3],
                "dtype": "uint8 BGR", "bbox_xyxy_at_320x240": [x0, y0, x1, y1]},
        "skin_mask": {
            "roi_shape_hw": [rh, rw],
            "inner_box_xyxy_exclusive": inner_box,
            "count": mask_count,
            "coverage": mask_count / float(rh * rw),
            "packed_bits_rowmajor_hex": packed_mask,
            "packed_bits_sha256": hashlib.sha256(bytes.fromhex(packed_mask)).hexdigest(),
            "mean_bgr": mean_bgr,
        },
        "skin_mask_edge_cases": edge_cases,
        "pulse": {
            "bpm_hz": f_pulse,
            "bpm": 60.0 * f_pulse,
            "frame_rate": 30.0,
            "frames": n_frames,
            "formula": "delta_c[k]=round(amp_c*sin(2*pi*1.25*k/30)); roi_k=clip(roi_base+delta_bgr[k],0,255) uint8",
            "amps_bgr_before_rounding": [1.5, 4.0, 0.8],
            "deltas_bgr": deltas_fund,
            "checkpoints": rppg_pulse_rows,
            "final": rppg_pulse_final,
        },
        "harmonic": {
            "formula": "same amps, wave=sin(2*pi*1.25*t)+sin(4*pi*1.25*t); tests 2*pi quality penalty branch",
            "deltas_bgr": deltas_harm,
            "checkpoints": rppg_harm_rows,
            "final": rppg_harm_final,
        },
        "static_roi": {
            "formula": "300 updates with unchanged roi base",
            "checkpoints": static_rows,
            "final": {"bpm": rppg_static.bpm, "quality": rppg_static.quality,
                      "samples": len(rppg_static.samples)},
        },
        "reset": reset_state,
    }
    b.add_json("rppg.json", rppg_obj)
    b.doc(
        file="rppg.json",
        v8_ref="RPPG (lines 441-499), RPPG._skin_mask (446-459); CFG.rppg_* (142-148)",
        inputs="inputs/f03_face_roi_bgr.bin (HxWx3 BGR uint8, bbox in JSON); delta_bgr integer lists per frame (JSON) added+clipped; ROI shape [113,99,3]",
        expected=f"mask count={mask_count}, inner_box={inner_box}, mean_bgr={fmt_expected(mean_bgr)}; pulse final bpm={rppg_pulse_final['bpm']}, q={fmt_expected(rppg_pulse_final['quality'])}; harmonic bpm={rppg_harm_final['bpm']}, q={fmt_expected(rppg_harm_final['quality'])}; static bpm={rppg_static.bpm}, q={rppg_static.quality}",
        tolerance="mask count +/-2 px / packed bits exact if morphology+color match; means 1e-6; bpm +/-3 bpm; quality +/-0.05; frame/sample counts exact; empty/edge None exact",
        notes="_skin_mask: YCrCb inRange [0,133,77]..[255,173,127], 5x5 ellipse OPEN then CLOSE, inner h/5..4h/5,w/5..4w/5. Harmonic waveform exercises sm[2*pi]>0.6*pm 0.5x quality penalty. Static ROI early-returns at sy<1e-6, bpm stays None.",
    )

    # ================= 2. moire_score =================
    gray64, gray64_bbox = v8.face_gray_roi(
        f03["frame320"], f03["objs"], W, H, size=64)
    b.add_bin("expected/face_gray_roi_f03_64.bin", gray64, np.uint8)
    yy, xx = np.indices((64, 64))
    syn_checker = (((xx + yy) % 2) * 255).astype(np.uint8)
    stripes_1d = np.where((np.arange(64) // 2) % 2 == 0, 0, 255).astype(np.uint8)
    syn_stripes = np.tile(stripes_1d[None, :], (64, 1))
    syn_flat = np.full((64, 64), 128, np.uint8)
    syn_small = np.full((16, 16), 128, np.uint8)
    b.add_bin("inputs/syn_checker_64_gray.bin", syn_checker, np.uint8)
    b.add_bin("inputs/syn_stripes_64_gray.bin", syn_stripes, np.uint8)

    def synth_moire_multi(amp, n_sin=20):
        yy, xx = np.indices((64, 64))
        sig = np.zeros((64, 64), np.float64)
        for i in range(n_sin):
            kx = 10 + ((i * 5) % 12)
            ky = 10 + ((i * 9) % 11)
            ph = (i * 29) % 11
            sig += np.sin(2 * np.pi * (kx * xx + ky * yy) / 64.0 + ph)
        sig /= np.max(np.abs(sig))
        return np.clip(np.round(128.0 + amp * sig), 0, 255).astype(np.uint8)

    syn_moire_60 = synth_moire_multi(60.0)
    syn_moire_127 = synth_moire_multi(127.0)
    b.add_bin("inputs/syn_moire_multi20_60_gray.bin", syn_moire_60, np.uint8)
    b.add_bin("inputs/syn_moire_multi20_127_gray.bin", syn_moire_127, np.uint8)

    moire_cases = {
        "fixture_f03_gray64": float(v8.moire_score(gray64)),
        "syn_checker_64": float(v8.moire_score(syn_checker)),
        "syn_stripes_64": float(v8.moire_score(syn_stripes)),
        "syn_moire_multi20_60": float(v8.moire_score(syn_moire_60)),
        "syn_moire_multi20_127": float(v8.moire_score(syn_moire_127)),
        "syn_flat_128_64": float(v8.moire_score(syn_flat)),
        "too_small_16x16": float(v8.moire_score(syn_small)),
        "empty": float(v8.moire_score(np.zeros((0, 0), np.uint8))),
    }
    b.add_json("moire.json", {
        "inputs": {
            "fixture_gray64_file": "expected/face_gray_roi_f03_64.bin",
            "syn_checker_64_file": "inputs/syn_checker_64_gray.bin",
            "syn_stripes_64_file": "inputs/syn_stripes_64_gray.bin",
            "syn_moire_multi20_60_file": "inputs/syn_moire_multi20_60_gray.bin",
            "syn_moire_multi20_127_file": "inputs/syn_moire_multi20_127_gray.bin",
            "syn_moire_multi20_formula": "64x64 uint8; sig=sum_{i=0..19} sin(2*pi*(kx*x+ky*y)/64+ph), kx=10+((5i)%12), ky=10+((9i)%11), ph=(29i)%11; sig/=max|sig|; round(128+amp*sig) clip 0..255; amp 60 and 127",
            "flat_128": "64x64 uint8 all 128 (constructed)",
            "too_small_16x16": "16x16 uint8 all 128 (constructed)",
            "empty": "0x0 uint8",
        },
        "outputs": moire_cases,
    })
    b.doc(
        file="moire.json",
        v8_ref="moire_score (lines 501-513)",
        inputs="64x64 or 16x16 grayscale uint8 bins; fixture gray64 is face_gray_roi(f03,size=64); syn_moire_multi20_* built by formula in JSON",
        expected=fmt_expected(moire_cases, max_items=12),
        tolerance="float 1e-6 absolute (pure numpy FFT/median/percentile; log1p/fft differences small)",
        notes="Returns 0.0 for None/empty or h<32 or w<32 or med<1e-6. Output clamped [0,1]. Single-frequency gratings/checkerboards return 0.0 because the 99.5th percentile lands on the numerical-zero floor; the 20-sinusoid patterns exercise the nonzero ratio branch (~0.0157 and ~0.0425, below the 0.18 threshold).",
    )

    # ================= 3. MicroTremor =================
    mt_x = [float(100.0 + 1.5 * math.sin(k * 0.7) + 0.4 * math.sin(k * 1.9)) for k in range(60)]
    mt_y = [float(50.0 + 1.0 * math.cos(k * 0.5) + 0.3 * math.sin(k * 2.3)) for k in range(60)]
    tremor = v8.MicroTremor()
    tremor_out = []
    for x, y in zip(mt_x, mt_y):
        energy = tremor.update(x, y)
        tremor_out.append({"energy": float(energy), "xs_len": len(tremor.xs), "ys_len": len(tremor.ys)})
    ramp = v8.MicroTremor()
    ramp_energies = [float(ramp.update(float(k), float(k * 0.5))) for k in range(35)]
    tremor.reset()
    tremor_reset = {"energy": tremor.energy, "xs_len": len(tremor.xs), "ys_len": len(tremor.ys)}

    b.add_json("micro_tremor.json", {
        "sequence": {
            "x": mt_x, "y": mt_y,
            "formula": "x[k]=100+1.5*sin(0.7k)+0.4*sin(1.9k); y[k]=50+1.0*cos(0.5k)+0.3*sin(2.3k)",
            "outputs": tremor_out,
        },
        "linear_ramp": {
            "x": [float(k) for k in range(35)], "y": [float(k * 0.5) for k in range(35)],
            "outputs": ramp_energies,
            "final_energy": ramp.energy,
        },
        "reset": tremor_reset,
    })
    b.doc(
        file="micro_tremor.json",
        v8_ref="MicroTremor (lines 515-522)",
        inputs="x/y float lists (60-step sequence; 35-step linear ramp), dt irrelevant",
        expected=f"energy[29]={fmt_expected(tremor_out[29]['energy'])} (first nonzero at len=30), final={fmt_expected(tremor_out[-1]['energy'])}; linear ramp final={fmt_expected(ramp.energy)}; reset energy={tremor_reset['energy']}",
        tolerance="float 1e-7 absolute (float32 diff/std vs Rust)",
        notes="deque maxlen=60; returns 0.0 while len(xs)<30; energy=std(diff(x))+std(diff(y)) in float32.",
    )

    # ================= 4. depth_consistency =================
    depth_out = {}
    for name, fx in fixtures.items():
        depth_out[name] = float(v8.depth_consistency(fx["rows"], W, H))
    depth_cases = {
        "f00_320x240": depth_out["f00"],
        "f03_320x240": depth_out["f03"],
        "f05_320x240": depth_out["f05"],
    }
    depth_deg = np.array([[0.5, 0.5, 0.1], [0.5, 0.5, 0.2]], np.float64)
    depth_edges = {
        "empty": float(v8.depth_consistency(np.zeros((0, 3), np.float64), W, H)),
        "degenerate_xy": float(v8.depth_consistency(depth_deg, W, H)),
    }
    b.add_json("depth_consistency.json", {
        "inputs": {"landmark_bins": ["inputs/f00_lm.bin", "inputs/f03_lm.bin", "inputs/f05_lm.bin"],
                   "w": W, "h": H,
                   "degenerate_xy_points": depth_deg.tolist()},
        "outputs": depth_cases,
        "edge_cases": depth_edges,
    })
    b.doc(
        file="depth_consistency.json",
        v8_ref="depth_consistency (lines 524-530)",
        inputs="landmark bins [478,3] normalized float64, w=320 h=240; degenerate 2x3 points in JSON",
        expected=f"f00={fmt_expected(depth_cases['f00_320x240'])}, f03={fmt_expected(depth_cases['f03_320x240'])}, f05={fmt_expected(depth_cases['f05_320x240'])}; empty/degenerate=0.0",
        tolerance="float 1e-6 absolute (pure numpy; z range / (fs/w))",
        notes="fs=max(x-span, y-span) in pixels; returns 0.0 for empty or fs<1e-3.",
    )

    # ================= 5. boundary_sharpness =================
    bs_cases = {}
    for name in ("f00", "f03"):
        fx = fixtures[name]
        bs_cases[f"{name}_320x240"] = float(
            v8.boundary_sharpness(fx["gray320"], fx["rows"][:, :2], W, H))
    tiny_lm = np.array([[0.5, 0.5], [0.51, 0.5], [0.5, 0.51]], np.float64)
    bs_edges = {
        "empty": float(v8.boundary_sharpness(f03["gray320"], np.zeros((0, 2)), W, H)),
        "tiny_bbox": float(v8.boundary_sharpness(f03["gray320"], tiny_lm, W, H)),
    }
    b.add_json("boundary_sharpness.json", {
        "inputs": {
            "gray_bins": ["inputs/f00_320x240_gray.bin", "inputs/f03_320x240_gray.bin"],
            "shape_hw": [H, W], "lm_bins": ["inputs/f00_lm.bin", "inputs/f03_lm.bin"],
            "w": W, "h": H, "tiny_bbox_lmxy": tiny_lm.tolist(),
        },
        "outputs": bs_cases,
        "edge_cases": bs_edges,
    })
    b.doc(
        file="boundary_sharpness.json",
        v8_ref="boundary_sharpness (lines 532-544)",
        inputs="320x240 grayscale uint8 bin + landmark [478,3] (x,y columns) normalized, w=320 h=240; tiny/empty in JSON",
        expected=f"f00={fmt_expected(bs_cases['f00_320x240'])}, f03={fmt_expected(bs_cases['f03_320x240'])}; edge cases=0.0",
        tolerance="float 0.5 absolute (Sobel ksize=3 manual vs cv2 rounding; magnitude mean on 3px border ring)",
        notes="ROI = fg[y0:y1, x0:x1] with exclusive x1,y1; gx/gy cv2.Sobel CV_32F ksize=3; edge mask is 3px border ring of ROI.",
    )

    # ================= 18/face_gray_roi =================
    fgr = {}
    for name, fx in (("f03", f03), ("f00", f00)):
        for size in ((64, 32) if name == "f03" else (64,)):
            gray, bbox = v8.face_gray_roi(fx["frame320"], fx["objs"], W, H, size=size)
            assert gray is not None
            fname = f"expected/face_gray_roi_{name}_{size}.bin"
            b.add_bin(fname, gray, np.uint8)
            fgr[f"{name}_{size}"] = {
                "fixture": name, "size": size, "bbox_xyxy_exclusive": list(bbox),
                "expected_file": fname, "shape": [size, size],
                "mean": float(gray.mean()), "sha256": sha256_hex(gray.tobytes()),
            }
    small_gray, small_box = v8.face_gray_roi(f03["frame320"], f03["objs"], 8, 8, size=64)
    b.add_json("face_gray_roi.json", {
        "inputs": {
            "frame_bins": ["inputs/f03_320x240_bgr.bin", "inputs/f00_320x240_bgr.bin"],
            "lm_bins": ["inputs/f03_lm.bin", "inputs/f00_lm.bin"],
            "w": W, "h": H,
        },
        "outputs": fgr,
        "degenerate": {
            "w": 8, "h": 8, "size": 64,
            "result": [small_gray is not None, None if small_box is None else list(small_box)],
        },
    })
    b.doc(
        file="face_gray_roi.json (+ expected/face_gray_roi_*.bin)",
        v8_ref="face_gray_roi (lines 1127-1134)",
        inputs="320x240 BGR uint8 frame bin + lm [478,3] normalized, w=320 h=240, size 64 or 32",
        expected=f"f03/64 bbox={fgr['f03_64']['bbox_xyxy_exclusive']}, mean={fmt_expected(fgr['f03_64']['mean'])}; f03/32 mean={fmt_expected(fgr['f03_32']['mean'])}; f00/64 mean={fmt_expected(fgr['f00_64']['mean'])}; w=h=8 -> (None,None)",
        tolerance="bbox ints exact; gray uint8 each pixel +/-1 (INTER_AREA + BGR2GRAY rounding), mean 0.1; sha256 informational",
        notes="ROI slice frame[y0:y1, x0:x1] with x1=min(w-1,xs.max()), y1=min(h-1,ys.max()); returns None when x1-x0<8 or y1-y0<8.",
    )

    # ================= 13. face_sig =================
    sig_out = {}
    for name, fx in fixtures.items():
        vals = v8.face_sig(fx["rows"])
        sig_out[name] = [float(v) for v in vals]
    b.add_json("face_sig.json", {
        "inputs": {"lm_bins": ["inputs/f00_lm.bin", "inputs/f03_lm.bin", "inputs/f05_lm.bin"],
                   "sig_idx": [33, 263, 1, 61, 291, 152, 10, 234, 454, 168]},
        "outputs": sig_out,
    })
    b.doc(
        file="face_sig.json",
        v8_ref="face_sig (lines 840-844), _SIG_IDX (line 838)",
        inputs="lm [478,3] normalized float64 bin; uses x,y of 10 _SIG_IDX points",
        expected=f"3x 45-vector (pairwise normalized distances); f03[0..2]={fmt_expected(sig_out['f03'][:3])}, mean={fmt_expected(float(np.mean(sig_out['f03'])))}",
        tolerance="float 1e-6 absolute",
        notes="v = pairwise distances of 10 points upper triangle; v/(mean(v)+1e-9).",
    )

    # ================= 17. euler_from_matrix =================
    eul_inputs = {}
    for name in ("f00", "f01", "f02", "f03", "f04", "f05"):
        _, _, meta = load_fixture(name)
        eul_inputs[f"fixture_{name}"] = meta["faces"][0]["matrix"]
    synth = {
        "identity": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "rot_y_90_gimbal": [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]],
        "scaled_sheared": [[2.0, 0.1, 0.2, 5.0], [0.3, 1.5, -0.2, 6.0],
                           [0.1, 0.2, 0.9, 7.0], [0.0, 0.0, 0.0, 1.0]],
    }
    for k, v in synth.items():
        eul_inputs[f"synth_{k}"] = v
    eul_out = {}
    for k, M in eul_inputs.items():
        p, y, r = v8.euler_from_matrix(M)
        eul_out[k] = [float(p), float(y), float(r)]
    b.add_json("euler_from_matrix.json", {"inputs": eul_inputs, "outputs": eul_out})
    b.doc(
        file="euler_from_matrix.json",
        v8_ref="euler_from_matrix (lines 1115-1125)",
        inputs="4x4 row-major matrices (fixtures f00..f05 matrix + identity/gimbal/scaled synthetic) in JSON",
        expected=f"identity={eul_out['synth_identity']}, gimbal={eul_out['synth_rot_y_90_gimbal']}, f03={fmt_expected(eul_out['fixture_f03'])}",
        tolerance="float 1e-6 degrees",
        notes="Columns of R[:3,:3] normalized before atan2; sy<=1e-6 gimbal branch sets roll=0.",
    )

    # ================= 6. GazeTracker =================
    gaze_seq = v8.GazeTracker()
    initial = [gaze_seq.gx, gaze_seq.gy]
    seq_out = []
    for name in ("f00", "f03", "f05"):
        gx, gy = gaze_seq.update(fixtures[name]["objs"], W, H)
        seq_out.append({"fixture": name, "gx": float(gx), "gy": float(gy)})
    truncated_out = list(gaze_seq.update(fixtures["f03"]["objs"][:400], W, H))
    gaze_seq.reset()
    reset_out = [gaze_seq.gx, gaze_seq.gy]
    per_fixture = {}
    for name in ("f00", "f03", "f05"):
        g = v8.GazeTracker()
        gx, gy = g.update(fixtures[name]["objs"], W, H)
        per_fixture[name] = [float(gx), float(gy)]
    b.add_json("gaze.json", {
        "inputs": {
            "lm_bins": ["inputs/f00_lm.bin", "inputs/f03_lm.bin", "inputs/f05_lm.bin"],
            "w": W, "h": H,
            "truncated_len": 400,
        },
        "initial": initial,
        "sequential": seq_out,
        "truncated_keeps_previous": [float(truncated_out[0]), float(truncated_out[1])],
        "reset": [float(v) for v in reset_out],
        "per_fixture": per_fixture,
    })
    b.doc(
        file="gaze.json",
        v8_ref="GazeTracker (lines 546-564), indices 468/473/33/133/362/263/159/145/386/374",
        inputs="lm [478,3] float64 bins normalized, w=320 h=240; slice len 400 for guard",
        expected=f"f00={fmt_expected(per_fixture['f00'])}, f03={fmt_expected(per_fixture['f03'])}, f05={fmt_expected(per_fixture['f05'])}; len<=474 keeps previous; reset=(0,0)",
        tolerance="float 1e-5 absolute (pure numpy, clipped [-1,1])",
        notes="rel(iris,inner,outer,top,bot): (iris.x-cx)/(ew*0.5), (iris.y-cy)/(eh*0.5); gx/gy average of both eyes clipped [-1,1].",
    )

    # ================= 7. SpoofSensor =================
    fg_defs = {
        "flat128": {"kind": "const", "shape": [64, 64], "value": 128},
        "flat250": {"kind": "const", "shape": [64, 64], "value": 250},
        "checker_20_120": {"kind": "checker", "shape": [64, 64], "low": 20, "high": 120},
        "checker_0_255": {"kind": "checker", "shape": [64, 64], "low": 0, "high": 255},
    }
    fg_cache = {}

    def get_fg(key):
        if key in fg_cache:
            return fg_cache[key]
        d = fg_defs[key]
        hh, ww = d["shape"]
        if d["kind"] == "const":
            arr = np.full((hh, ww), d["value"], np.uint8)
        else:
            iy, ix = np.indices((hh, ww))
            arr = ((((ix + iy) % 2) * (d["high"] - d["low"])) + d["low"]).astype(np.uint8)
        fg_cache[key] = arr
        return arr

    class XLStub:
        def __init__(self, flags):
            self._flags = list(flags)

        def flags(self, now):
            return list(self._flags)

    def run_spoof_scenario(setup, steps):
        sp = v8.SpoofSensor()
        if setup.get("screen_quad") is not None:
            sp.screen_quad = np.array(setup["screen_quad"], np.int32)
        if setup.get("parallax_3d") is not None:
            sp.parallax_3d = bool(setup["parallax_3d"])
        if setup.get("neural") is not None:
            sp.set_neural(*setup["neural"])
        if setup.get("xl_flags") is not None:
            sp.xl = XLStub(setup["xl_flags"])
        if setup.get("live_verified_until") is not None:
            sp.live_verified_until = float(setup["live_verified_until"])
        outputs = []
        for st in steps:
            fg = get_fg(st["fg_key"])
            bv = np.array(st["bv"], np.float32)
            score = sp.update(
                st["now"], tuple(st["xy"]), bv, fg,
                st["blt"], st["bpm"], st["bq"], st["moi"], st["trm"],
                st["dep"], st["shp"], tuple(st["gaze"]),
                bool(st["rtxt"]), bool(st["rmoi"]), bool(st["rrppg"]),
                bool(st["use_neural"]),
            )
            outputs.append([float(score), float(sp.hard_score), list(sp.reasons)])
        return sp, outputs

    # S1 live: moving, varying blendshapes, no reasons
    s1_steps = []
    for k in range(60):
        now = k / 30.0
        bv = [float(np.float32(math.sin(0.1 * j + 0.05 * k))) for j in range(6)]
        s1_steps.append({
            "now": now,
            "xy": [100.0 + 30.0 * math.sin(k * 0.3), 100.0 + 20.0 * math.cos(k * 0.2)],
            "bv": bv, "fg_key": "checker_20_120",
            "blt": now - 0.5, "bpm": 72.0, "bq": 0.8, "moi": 0.05,
            "trm": 0.3, "dep": 0.0, "shp": 50.0, "gaze": [0.01 * k, 0.0],
            "rtxt": True, "rmoi": True, "rrppg": True, "use_neural": True,
        })
    s1_setup = {"screen_quad": None, "parallax_3d": None,
                "neural": [0.9, 0.05, 0.05], "xl_flags": None}
    _, s1_out = run_spoof_scenario(s1_setup, s1_steps)

    # S2 static/degraded: 301 frames at 30fps; captures v8 blend-prune quirk
    s2_steps = []
    for k in range(301):
        now = k / 30.0
        s2_steps.append({
            "now": now, "xy": [100.0, 100.0], "bv": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            "fg_key": "flat128", "blt": None, "bpm": None, "bq": 0.0,
            "moi": 0.0, "trm": 0.0, "dep": 0.0, "shp": 0.0, "gaze": [0.0, 0.0],
            "rtxt": True, "rmoi": False, "rrppg": True, "use_neural": False,
        })
    s2_setup = {"screen_quad": None, "parallax_3d": None,
                "neural": None, "xl_flags": None}
    _, s2_out = run_spoof_scenario(s2_setup, s2_steps)

    # S3 hard flags + SHARP_EDGE + live_verified_until scaling
    s3_quad = [[10, 10], [100, 10], [100, 100], [10, 100]]
    s3_steps = []
    for k in range(3):
        now = k * 0.1
        s3_steps.append({
            "now": now, "xy": [100.0 + 5.0 * k, 100.0], "bv": [0.0] * 6,
            "fg_key": "checker_20_120", "blt": now, "bpm": 72.0, "bq": 0.9,
            "moi": 0.3, "trm": 0.3, "dep": 0.0, "shp": 200.0, "gaze": [0.0, 0.0],
            "rtxt": True, "rmoi": True, "rrppg": True, "use_neural": True,
        })
    s3_setup = {"screen_quad": s3_quad, "parallax_3d": False,
                "neural": [0.2, 0.9, 0.05], "xl_flags": None}
    s3_sp, s3_out = run_spoof_scenario(s3_setup, s3_steps)
    s3_sp.live_verified_until = 10.0
    fg = get_fg("checker_20_120")
    st = {
        "now": 0.35, "xy": [120.0, 100.0], "bv": [0.0] * 6,
        "fg_key": "checker_20_120", "blt": 0.3, "bpm": 72.0, "bq": 0.9,
        "moi": 0.3, "trm": 0.3, "dep": 0.0, "shp": 200.0, "gaze": [0.0, 0.0],
        "rtxt": True, "rmoi": True, "rrppg": True, "use_neural": True,
    }
    sc = s3_sp.update(st["now"], tuple(st["xy"]), np.array(st["bv"], np.float32), fg,
                      st["blt"], st["bpm"], st["bq"], st["moi"], st["trm"],
                      st["dep"], st["shp"], tuple(st["gaze"]), True, True, True, True)
    s3_verified_out = [float(sc), float(s3_sp.hard_score), list(s3_sp.reasons)]

    # S4 xl stub flags weighting
    s4_steps = [{
        "now": 0.1, "xy": [100.0, 100.0], "bv": [0.0] * 6,
        "fg_key": "checker_20_120", "blt": 0.0, "bpm": 72.0, "bq": 0.9,
        "moi": 0.0, "trm": 0.3, "dep": 0.0, "shp": 0.0, "gaze": [0.0, 0.0],
        "rtxt": False, "rmoi": False, "rrppg": False, "use_neural": True,
    }]
    s4_setup = {"screen_quad": None, "parallax_3d": None,
                "neural": [0.8, 0.2, 0.1],
                "xl_flags": ["STATIC_FACE", "RIGID_SHEET", "BORDER_RECT"]}
    s4_sp, s4_out = run_spoof_scenario(s4_setup, s4_steps)
    s4_sp.reset()
    s4_reset = {
        "score": float(s4_sp.score), "hard_score": float(s4_sp.hard_score),
        "reasons": list(s4_sp.reasons), "neural_live": float(s4_sp.neural_live),
        "neural_print": float(s4_sp.neural_print), "neural_replay": float(s4_sp.neural_replay),
        "xl_is_none": s4_sp.xl is None, "parallax_3d": s4_sp.parallax_3d,
        "pos_len": len(s4_sp.pos), "blend_len": len(s4_sp.blend),
        "gaze_len": len(s4_sp.gaze_hist), "first_seen": s4_sp.first_seen,
    }

    # S5 flat/blown flags
    s5_steps = [{
        "now": 0.1, "xy": [100.0, 100.0], "bv": [0.0] * 6,
        "fg_key": "flat250", "blt": 0.0, "bpm": 72.0, "bq": 0.9,
        "moi": 0.0, "trm": 0.3, "dep": 0.0, "shp": 0.0, "gaze": [0.0, 0.0],
        "rtxt": True, "rmoi": False, "rrppg": False, "use_neural": False,
    }]
    s5_setup = {"screen_quad": None, "parallax_3d": None,
                "neural": None, "xl_flags": None}
    _, s5_out = run_spoof_scenario(s5_setup, s5_steps)

    spoof_obj = {
        "constants": {
            "W": v8.SpoofSensor.W, "HARD": sorted(v8.SpoofSensor.HARD),
            "PAD_LIVE_THR": v8.PAD_LIVE_THR,
            "spoof_window": v8.CFG.spoof_window,
            "static_std": v8.CFG.static_std, "static_range": v8.CFG.static_range,
            "blink_timeout": v8.CFG.blink_timeout,
            "micro_var_thr": v8.CFG.micro_var_thr,
            "tex_var_thr": v8.CFG.tex_var_thr, "highlight_thr": v8.CFG.highlight_thr,
            "rppg_min_quality": v8.CFG.rppg_min_quality,
            "moire_peak_thr": v8.CFG.moire_peak_thr,
            "tremor_amp_thr": v8.CFG.tremor_amp_thr,
            "boundary_sharp_thr": v8.CFG.boundary_sharp_thr,
        },
        "fg_defs": fg_defs,
        "scenarios": {
            "live": {"setup": s1_setup, "steps": s1_steps, "outputs": s1_out},
            "static_degraded": {"setup": s2_setup, "steps": s2_steps, "outputs": s2_out},
            "hard_flags": {"setup": s3_setup, "steps": s3_steps, "outputs": s3_out,
                           "verified_step": st, "verified_output": s3_verified_out,
                           "verified_live_verified_until": 10.0},
            "xl_flags": {"setup": s4_setup, "steps": s4_steps, "outputs": s4_out},
            "flat_blown": {"setup": s5_setup, "steps": s5_steps, "outputs": s5_out},
        },
        "reset_after_xl_flags": s4_reset,
    }
    b.add_json("spoof_sensor.json", spoof_obj)
    b.doc(
        file="spoof_sensor.json",
        v8_ref="SpoofSensor (lines 566-628); CFG thresholds (122-149); PAD_LIVE_THR=0.60 (line 49)",
        inputs="5 scenarios. Each step: now, xy, bv (6 floats), fg_key (64x64 const flat128|flat250 or checker low/high), blt, bpm, bq, moi, trm, dep, shp, gaze, booleans rtxt/rmoi/rrppg/use_neural. Setup: screen_quad verts, parallax_3d, neural [live,print,replay], xl_flags stub, live_verified_until.",
        expected=f"live final={fmt_expected(s1_out[-1])}; static_degraded @frame60={fmt_expected(s2_out[60])}, @frame120={fmt_expected(s2_out[120])}, final={fmt_expected(s2_out[-1])}; hard_flags final={fmt_expected(s3_out[-1])}; verified={fmt_expected(s3_verified_out)}; xl_flags={fmt_expected(s4_out[0])}; flat_blown={fmt_expected(s5_out[0])}",
        tolerance="score/hard_score 1e-6; reasons list exact order; booleans exact",
        notes="IMPORTANT v8 quirk preserved: self.blend stores raw bv arrays (not (now,bv)); prune loop compares now-self.blend[0][0] > spoof_window, i.e. bv[0] acts as timestamp. With bv[0]=0.5 the deque collapses to 1 entry once now>3.0, so NO_MICRO only appears earlier (frame 60 yes, frame 120 no). W/hard weights as v8; live_verified_until multiplies base*0.4, hard*0.3. reset() clears xl/pos/blend/gaze/neural but not screen_quad/live_verified_until.",
    )

    # ================= 8. detect_screen_quad =================
    def syn_quad_frame(pts, thick=4, bg=25, fg=235, inside=90):
        img = np.full((H, W, 3), bg, np.uint8)
        p = np.array(pts, np.int32)
        cv2.fillConvexPoly(img, p, (inside, inside, inside))
        for k in range(1, 10):
            p0 = p[0] + (p[1] - p[0]) * k // 10
            p1 = p[3] + (p[2] - p[3]) * k // 10
            cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (140, 140, 140), 1)
        cv2.polylines(img, [p], True, (fg, fg, fg), thick)
        return img

    sq_a = syn_quad_frame([[40, 30], [280, 45], [265, 210], [55, 200]], thick=4)
    sq_b = syn_quad_frame([[50, 20], [300, 60], [270, 225], [30, 190]], thick=6)
    b.add_bin("inputs/screen_synth_a_320x240_bgr.bin", sq_a, np.uint8)
    b.add_bin("inputs/screen_synth_b_320x240_bgr.bin", sq_b, np.uint8)
    plain = np.full((H, W, 3), 128, np.uint8)

    def quad_desc(frame):
        q = v8.detect_screen_quad(frame)
        if q is None:
            return None
        arr = q.reshape(-1, 2)
        canon = sorted([[int(x), int(y)] for x, y in arr], key=lambda t: (t[0], t[1]))
        return {
            "raw_xy": [[int(x), int(y)] for x, y in arr],
            "canonical_sorted_xy": canon,
            "area": float(cv2.contourArea(q.astype(np.float32))),
            "bbox_xywh": [int(v) for v in cv2.boundingRect(q)],
        }

    sq_cases = {
        "fixture_f00_320x240": quad_desc(f00["frame320"]),
        "fixture_f03_320x240": quad_desc(f03["frame320"]),
        "synth_a": quad_desc(sq_a),
        "synth_b": quad_desc(sq_b),
        "synth_plain_128": quad_desc(plain),
    }
    b.add_json("screen_quad.json", {
        "inputs": {
            "frames": {
                "fixture_f00_320x240": "inputs/f00_320x240_bgr.bin",
                "fixture_f03_320x240": "inputs/f03_320x240_bgr.bin",
                "synth_a": "inputs/screen_synth_a_320x240_bgr.bin",
                "synth_b": "inputs/screen_synth_b_320x240_bgr.bin",
                "synth_plain_128": "320x240 BGR all 128 constructed in test",
            },
            "note": "function resizes input to 320x240; these are already 320x240 so scale sx=sy=1",
        },
        "outputs": sq_cases,
    })
    b.doc(
        file="screen_quad.json",
        v8_ref="detect_screen_quad (lines 630-653)",
        inputs="320x240 BGR uint8 bins: fixture f00/f03, synthetic textured quads a/b, plain all-128 (constructed)",
        expected=f"fixtures/plain -> None; synth_a canonical={fmt_expected((sq_cases['synth_a'] or {}).get('canonical_sorted_xy'))}; synth_b canonical={fmt_expected((sq_cases['synth_b'] or {}).get('canonical_sorted_xy'))}",
        tolerance="None/present exact; 4 vertices after canonical lexicographic sort within +/-2 px; area +/-2%; compare set/cyclic order not raw contour order",
        notes="resize 320x240 INTER_AREA, gray BGR2GRAY, Canny 40/140, dilate 1 iter, RETR_LIST/CHAIN_APPROX_SIMPLE, contourArea>=0.03*w*h, eps 0.02..0.05*peri, convex 4-gon, ar 0.3..3.0, bw>0.10*w; returns best canonical approx scaled int32.",
    )

    # ================= 9. LivenessChallenge =================
    class SpoofStateStub:
        def __init__(self):
            self.live_verified_until = 0.0

    class TrackStub:
        def __init__(self, blink_count=0, yaw=0.0, pitch=0.0, jaw=0.0):
            self.blink = type("B", (), {"count": int(blink_count)})()
            self.yaw = float(yaw)
            self.pitch = float(pitch)
            self.bd_cache = {"jawOpen": float(jaw)}
            self.spoof = SpoofStateStub()

    class RngStub:
        def choice(self, actions):
            return list(actions)[0]

    lc_intervals = {
        "ACTIONS": list(v8.LivenessChallenge.ACTIONS),
        "challenge_timeout": v8.CFG.challenge_timeout,
        "challenge_interval": v8.CFG.challenge_interval,
    }
    lc_auto = v8.LivenessChallenge()
    lc_auto._rng = RngStub()
    auto_events = []
    for now, has_tracks, bc in ((0.0, False, 0), (10.0, True, 3), (44.9, True, 4), (45.0, True, 5)):
        trs = [] if not has_tracks else [TrackStub(blink_count=bc)]
        lc_auto.maybe_auto_start(now, trs)
        auto_events.append({
            "now": now, "has_tracks": has_tracks, "track_blink_count": bc,
            "active": lc_auto.active, "action": lc_auto.action,
            "start_t": lc_auto.start_t, "blink_start": lc_auto.blink_start,
            "last_scheduled": lc_auto.last_scheduled,
        })
    lc_start = v8.LivenessChallenge()
    lc_start._rng = RngStub()
    lc_start.start(12.5, 7)
    start_direct = {
        "active": lc_start.active, "action": lc_start.action,
        "start_t": lc_start.start_t, "blink_start": lc_start.blink_start,
    }
    lc_start.cancel()
    cancel_direct = {"active": lc_start.active, "action": lc_start.action}

    lc_cases = []

    def run_case(name, action, start_t, blink_start, now, tr_kwargs, label_nows):
        lc = v8.LivenessChallenge()
        lc.active = True
        lc.action = action
        lc.start_t = float(start_t)
        lc.blink_start = int(blink_start)
        tr = TrackStub(**tr_kwargs)
        lc.update(now, tr)
        labels = [{"now": float(t), "label": lc.label(t)} for t in label_nows]
        lc_cases.append({
            "name": name,
            "input": {
                "action": action, "start_t": float(start_t),
                "blink_start": int(blink_start), "now": float(now),
                "track": {"blink_count": tr_kwargs.get("blink_count", 0),
                          "yaw": tr_kwargs.get("yaw", 0.0),
                          "pitch": tr_kwargs.get("pitch", 0.0),
                          "jawOpen": tr_kwargs.get("jaw", 0.0)},
            },
            "expected": {
                "active": lc.active, "action": lc.action,
                "pass_count": lc.pass_count, "fail_count": lc.fail_count,
                "last_ok_t": lc.last_ok_t, "last_fail_t": lc.last_fail_t,
                "live_verified_until": tr.spoof.live_verified_until,
                "labels": labels,
            },
        })

    run_case("blink_twice_pass", "BLINK_TWICE", 0.0, 3, 0.5,
             {"blink_count": 5}, [0.5, 1.0, 3.0])
    run_case("blink_twice_insufficient", "BLINK_TWICE", 0.0, 3, 0.5,
             {"blink_count": 4}, [0.5])
    run_case("turn_left_pass", "TURN_LEFT", 0.0, 0, 0.5, {"yaw": 22.5}, [0.5])
    run_case("turn_left_boundary_no", "TURN_LEFT", 0.0, 0, 0.5, {"yaw": 22.0}, [0.5])
    run_case("turn_right_pass", "TURN_RIGHT", 0.0, 0, 0.5, {"yaw": -22.5}, [0.5])
    run_case("nod_pass", "NOD", 0.0, 0, 0.5, {"pitch": -15.5}, [0.5])
    run_case("nod_boundary_no", "NOD", 0.0, 0, 0.5, {"pitch": 15.0}, [0.5])
    run_case("open_mouth_pass", "OPEN_MOUTH", 0.0, 0, 0.5, {"jaw": 0.6}, [0.5])
    run_case("open_mouth_boundary_no", "OPEN_MOUTH", 0.0, 0, 0.5, {"jaw": 0.5}, [0.5])
    run_case("timeout_fail", "TURN_LEFT", 0.0, 0, 6.5, {"yaw": 0.0}, [6.5, 7.0, 9.5])
    run_case("timeout_not_yet", "TURN_LEFT", 0.0, 0, 5.9, {"yaw": 0.0}, [5.9])
    lc_idle = v8.LivenessChallenge()
    tr_idle = TrackStub()
    lc_idle.update(1.0, tr_idle)
    idle_expected = {
        "active": lc_idle.active, "pass_count": lc_idle.pass_count,
        "fail_count": lc_idle.fail_count, "label": lc_idle.label(1.0),
    }

    b.add_json("liveness_challenge.json", {
        "constants": lc_intervals,
        "rng_note": "v8 start() picks action via np.random.default_rng().choice(ACTIONS); goldens stub _rng to return ACTIONS[0] for deterministic action selection. Rust must not reproduce Python RNG.",
        "maybe_auto_start": {"events": auto_events},
        "start_direct_stub_rng": start_direct,
        "cancel": cancel_direct,
        "update_cases": lc_cases,
        "inactive_update": {
            "input": {"now": 1.0},
            "expected": idle_expected,
        },
    })
    b.doc(
        file="liveness_challenge.json",
        v8_ref="LivenessChallenge (lines 655-687); CFG.challenge_interval/timeout (155-156)",
        inputs="deterministic cases: action, start_t, blink_start, now, stub track (blink.count/yaw/pitch/bd_cache jawOpen/spoof.live_verified_until), label check times; maybe_auto_start events with stub rng",
        expected=f"blink_twice_pass={fmt_expected(lc_cases[0]['expected'])}; timeout_fail={fmt_expected(lc_cases[9]['expected'])}; auto_start events={fmt_expected(auto_events)}",
        tolerance="ints/floats exact; labels strings exact (format VYZVA: {action} ({remaining:.1f}s))",
        notes="Thresholds: BLINK_TWICE diff>=2; TURN_LEFT yaw>22; TURN_RIGHT yaw<-22; NOD |pitch|>15; OPEN_MOUTH jawOpen>0.5; success sets tr.spoof.live_verified_until=now+20; timeout when elapsed>timeout. label windows 2.0s.",
    )

    # ================= 10. AdaptiveKalman =================
    kal = v8.AdaptiveKalman()
    kal_steps = []
    kal_out = []
    kal_high_pred = []
    p = [160.0, 120.0, 2.0]
    for k in range(12):
        now = k / 30.0
        if k > 0:
            if k <= 8:
                p = [p[0] + 30.0, p[1] + 15.0, p[2] + 0.4]
            else:
                p = [p[0] + 0.5, p[1] + 0.2, p[2] + 0.01]
        kal_steps.append({"p": list(p), "now": now})
        speed, vx, vy = kal.update(p, now)
        kal_out.append({
            "speed": float(speed), "vx": float(vx), "vy": float(vy),
            "q": float(kal.q), "x": kal.x.tolist(),
        })
        if k == 1:
            kal_high_pred = [{"dt": dt, "out": kal.predict_dt(dt).ravel().tolist()}
                             for dt in (0.1, 0.3, 1.0)]
    predict_out = [{"dt": dt, "out": kal.predict_dt(dt).ravel().tolist()}
                   for dt in (0.0, 0.033, 0.1, 0.3, 1.0)]
    predict_at_out = [{"n": n, "out": kal.predict_at(n).ravel().tolist()}
                      for n in (1, 3, 6)]
    kal_state = {"x": kal.x.tolist(), "P": kal.P.tolist(), "q": float(kal.q),
                 "t": float(kal.t), "ready": bool(kal._ready)}
    kal.reset()
    kal_reset = {"x": kal.x.tolist(), "P": kal.P.tolist(), "q": float(kal.q),
                 "t": float(kal.t), "ready": bool(kal._ready)}
    b.add_json("adaptive_kalman.json", {
        "constants": {"R": v8.AdaptiveKalman.R, "Q0": v8.AdaptiveKalman.Q0,
                      "kf_scale": v8.CFG.kf_scale, "kf_pmin": v8.CFG.kf_pmin,
                      "kf_pmax": v8.CFG.kf_pmax, "kf_mn": v8.CFG.kf_mn},
        "steps": kal_steps,
        "outputs": kal_out,
        "predict_dt": predict_out,
        "predict_dt_high_speed_after_step1": kal_high_pred,
        "predict_at": predict_at_out,
        "final_state": kal_state,
        "reset_state": kal_reset,
    })
    b.doc(
        file="adaptive_kalman.json",
        v8_ref="AdaptiveKalman (lines 708-747); CFG.kf_scale (115)",
        inputs="12 updates p=[x,y,z] float and now=k/30; predict dt list and n list; high-speed prediction captured after step1 (speed=34>25 -> g>0)",
        expected=f"step0 speed=0; step1 {fmt_expected(kal_out[1]['speed'])}; final speed={fmt_expected(kal_out[-1]['speed'])} q={fmt_expected(kal_out[-1]['q'])}; predict_dt(0.3)={fmt_expected(predict_out[3]['out'])}; high-speed predict_dt(0.3)={fmt_expected(kal_high_pred[1]['out'])}",
        tolerance="float 1e-8 absolute (pure numpy/math; matrices 3x3)",
        notes="Exact v8 3x3 state layout preserved (x[0] row=z initial, x[1] row=velocities; update uses np.outer(K, z-x[0])). predict_dt clamps sec 0..0.4 and g=smoothstep((speed-25)/60); final-state predictions have g=0, post-step1 predictions exercise g>0.",
    )

    # ================= 11/12. _norm_T, homography_dlt, PinnedMarker, ParallaxLiveness =================
    plane_f03 = np.array([[f03["rows"][i, 0] * W, f03["rows"][i, 1] * H]
                          for i in (33, 263, 61, 291)], np.float64)
    nose_f03 = np.array([f03["rows"][1, 0] * W, f03["rows"][1, 1] * H], np.float64)

    norm_inputs = {
        "poly5": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0], [50.0, 25.0]],
        "fixture_f03_plane_320": plane_f03.tolist(),
    }
    norm_cases = []
    for k, pts in norm_inputs.items():
        arr = np.array(pts, np.float64)
        norm_cases.append({"name": k, "input": arr.tolist(),
                           "output": v8._norm_T(arr).tolist()})

    homog_cases = []

    def add_homog(name, src, dst):
        src_arr = np.asarray(src, np.float64)
        dst_arr = np.asarray(dst, np.float64)
        Hm = v8.homography_dlt(src_arr, dst_arr)
        homog_cases.append({
            "name": name,
            "src": src_arr.tolist(),
            "dst": dst_arr.tolist(),
            "output": None if Hm is None else Hm.tolist(),
        })

    sq_src = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], np.float64)
    sq_dst = np.array([[10, 10], [130, 20], [120, 90], [5, 80]], np.float64)
    add_homog("square_to_quad", sq_src, sq_dst)
    add_homog("identity_five_pts", sq_src.tolist() + [[50, 25]],
              sq_src.tolist() + [[50, 25]])
    add_homog("fixture_plane_affine_scale", plane_f03, plane_f03 * 1.2 + np.array([5.0, -3.0]))
    add_homog("degenerate_zero_src", np.zeros((4, 2), np.float64), sq_dst)

    # PinnedMarker main trajectory
    pm_steps = []
    pm_out = []
    pm = v8.PinnedMarker()
    m_pos = np.array([100.0, 100.0], np.float64)
    for k in range(74):
        now = k / 30.0
        if k == 0:
            v = [300.0, 150.0]
            m = [100.0, 100.0]
        else:
            if k <= 35:
                v = [300.0, 150.0]
                m_pos = m_pos + np.array([8.0, 4.0])
            elif k == 36:
                v = [100.0, 50.0]
                m_pos = m_pos + np.array([5.0, 2.0])
            elif k == 37:
                v = [20.0, 10.0]
                m_pos = m_pos + np.array([1.0, 0.5])
            elif k == 38:
                v = [1.0, 0.5]
                m_pos = m_pos + np.array([0.1, 0.05])
            else:
                v = [0.0, 0.0]
            m = [float(m_pos[0]), float(m_pos[1])]
        acc = [10.0, -10.0] if k == 5 else None
        fw = 150.0
        shown = pm(m, v, now, acc=acc, fw=fw)
        pm_steps.append({"m": m, "v": v, "now": now, "acc": acc, "fw": fw})
        pm_out.append({
            "shown": [float(shown[0]), float(shown[1])],
            "x": [float(pm.x[0]), float(pm.x[1])],
            "lead": [float(pm.lead[0]), float(pm.lead[1])],
            "moving_t": float(pm.moving_t), "still_t": float(pm.still_t),
            "locked": bool(pm.locked),
            "prev_vel": [float(pm._prev_vel[0]), float(pm._prev_vel[1])],
        })
    pm_c = v8.PinnedMarker()
    pm_clamp_steps = []
    pm_clamp_out = []
    for k in range(4):
        now = k / 30.0
        m = [10.0 + 5.0 * k, 20.0 + 2.0 * k]
        v = [50.0, 25.0]
        shown = pm_c(m, v, now, acc=None, fw=10.0)
        pm_clamp_steps.append({"m": m, "v": v, "now": now, "acc": None, "fw": 10.0})
        pm_clamp_out.append({"shown": [float(shown[0]), float(shown[1])],
                             "x": [float(pm_c.x[0]), float(pm_c.x[1])],
                             "lead": [float(pm_c.lead[0]), float(pm_c.lead[1])]})

    pinned_obj = {
        "constants": {"lead_on": v8.PinnedMarker.lead_on,
                      "LEAD_S": v8.PinnedMarker.LEAD_S,
                      "LEAD_CAP": v8.PinnedMarker.LEAD_CAP},
        "norm_T_cases": norm_cases,
        "homography_dlt_cases": homog_cases,
        "pinned_marker": {
            "steps": pm_steps, "outputs": pm_out,
            "fw_clamp_steps": pm_clamp_steps, "fw_clamp_outputs": pm_clamp_out,
        },
    }
    b.add_json("pinned_marker.json", pinned_obj)
    b.doc(
        file="pinned_marker.json",
        v8_ref="_norm_T (lines 792-795), homography_dlt (797-810), PinnedMarker (749-790)",
        inputs="norm_T point lists; homography src/dst 4-5 point arrays; PinnedMarker 74-step trajectory (m,v,now,acc,fw=150: fast motion through step35 to hit lead cap, reversal at step36, decel step37, still step38, stationary to step73 -> lock) + 4-step fw=10 clamp trajectory (inputs in JSON)",
        expected=f"normT poly5 scale={fmt_expected(norm_cases[0]['output'][0][0])}; homography square_to_quad H00={fmt_expected((homog_cases[0]['output'] or [[None]])[0][0])}; marker step0={fmt_expected(pm_out[0]['shown'])}, step35 lead(capped)={fmt_expected(pm_out[35]['lead'])}, step36 lead(reversed)={fmt_expected(pm_out[36]['lead'])}, final locked={pm_out[-1]['locked']}, final shown={fmt_expected(pm_out[-1]['shown'])}",
        tolerance="float 1e-8 absolute for norm_T/homography/marker (pure numpy); degenerate None exact; state bool exact",
        notes="_norm_T: c=mean points, s=sqrt(2)/(mean dist +1e-9), T=[[s,0,-s*cx],[0,s,-s*cy],[0,0,1]]. homography_dlt uses SVD normalized DLT, returns None if |H22|<1e-12 or LinAlgError. PinnedMarker: fw=max(fw,40), k=fw/200; acc argument parsed but unused in v8 (golden reproduces). lead capped at LEAD_CAP*fw px; reversal (v dot (v-prev_vel)<0) scales lead*0.25; locked after still_t>1.0 and spn<8.",
    )

    # ParallaxLiveness scenarios
    def tf_pts(pts, centroid, theta, tx, ty, scale=1.0):
        pts = np.asarray(pts, np.float64)
        R = np.array([[math.cos(theta), -math.sin(theta)],
                      [math.sin(theta), math.cos(theta)]], np.float64)
        return (pts - centroid) @ R.T * scale + centroid + np.array([tx, ty], np.float64)

    ioc = float(np.linalg.norm(plane_f03[0] - plane_f03[1])) + 1e-6
    cent = plane_f03.mean(0)

    def run_parallax(nose_offset, name):
        par = v8.ParallaxLiveness()
        steps = []
        outputs = []
        for k in range(8):
            steps.append({"plane": plane_f03.tolist(), "nose": nose_f03.tolist(),
                          "rot_mag": 5.0, "ioc": ioc})
            par.update(plane_f03, nose_f03, 5.0, ioc)
            outputs.append({
                "ref_plane_set": par.ref_plane is not None,
                "ref_nose": None if par.ref_nose is None else par.ref_nose.tolist(),
                "res_pct": float(par.res_pct),
                "is_3d": None if par.is_3d is None else bool(par.is_3d),
                "samples_len": len(par.samples),
            })
        for k in range(20):
            th = 0.015 * k
            tx = 0.4 * k
            ty = 0.25 * k
            pl = tf_pts(plane_f03, cent, th, tx, ty)
            ns = tf_pts(nose_f03[None, :], cent, th, tx, ty)[0]
            if nose_offset is not None:
                ns = ns + np.asarray(nose_offset, np.float64)
            steps.append({"plane": pl.tolist(), "nose": ns.tolist(),
                          "rot_mag": 20.0, "ioc": ioc})
            par.update(pl, ns, 20.0, ioc)
            outputs.append({
                "ref_plane_set": par.ref_plane is not None,
                "ref_nose": None if par.ref_nose is None else par.ref_nose.tolist(),
                "res_pct": float(par.res_pct),
                "is_3d": None if par.is_3d is None else bool(par.is_3d),
                "samples_len": len(par.samples),
            })
        return {
            "name": name,
            "nose_offset": None if nose_offset is None else list(nose_offset),
            "ref_plane_initial": plane_f03.tolist(),
            "ref_nose_initial": nose_f03.tolist(),
            "ioc": ioc,
            "transform": "plane_k/nose_k = rotation(theta=0.015k)*scale1 + translation(0.4k,0.25k) about plane centroid; 3d adds nose_offset [0,4]; stored exact plane/nose per step",
            "steps": steps, "outputs": outputs,
            "final": {
                "ref_plane": None if par.ref_plane is None else par.ref_plane.tolist(),
                "ref_nose": None if par.ref_nose is None else par.ref_nose.tolist(),
                "res_pct": float(par.res_pct),
                "is_3d": None if par.is_3d is None else bool(par.is_3d),
                "samples": [float(s) for s in par.samples],
            },
        }

    par_flat = run_parallax(None, "flat_plane_3d_coplanar")
    par_3d = run_parallax([0.0, 4.0], "independent_nose_motion")
    b.add_json("parallax.json", {
        "constants": {"ROT_THR": v8.ParallaxLiveness.ROT_THR,
                      "MIN_PCT": v8.ParallaxLiveness.MIN_PCT,
                      "REF_FRAMES": v8.ParallaxLiveness.REF_FRAMES},
        "scenarios": {"flat": par_flat, "independent_nose": par_3d},
    })
    b.doc(
        file="parallax.json",
        v8_ref="ParallaxLiveness (lines 812-836); homography_dlt (797-810)",
        inputs="2 scenarios x 28 steps: 8 calibration (same fixture f03 plane/nose at 320x240, rot=5<10) then 20 queries (affine-transformed plane/nose, rot=20>18); exact plane(4x2)/nose(2) arrays stored per step; flat transforms nose with plane, 3d adds [0,4] px to nose only; ioc=57.2113 px",
        expected=f"calib ref set at step7; flat final res_pct={fmt_expected(par_flat['final']['res_pct'])}, is_3d={par_flat['final']['is_3d']}, median={fmt_expected(float(np.median(par_flat['final']['samples'])))}; 3d final res_pct={fmt_expected(par_3d['final']['res_pct'])}, is_3d={par_3d['final']['is_3d']}, median={fmt_expected(float(np.median(par_3d['final']['samples'])))}",
        tolerance="res_pct 1e-5 absolute (pure numpy DLT/SVD); is_3d bool exact; ref plane/nose 1e-8",
        notes="Calib collects 8 frames with rot_mag<10 then ref=median; after ref, each update computes H=homography_dlt(ref_plane, plane), projects ref_nose, res_pct=100*|pred-nose|/ioc; samples appended if rot_mag>18; is_3d when >=15 samples and median>=3.0. 3d scenario sets is_3d True (~6-7%), flat False (tiny residual).",
    )

    # ================= 14. ExtraLiveness =================
    fx0, fy0, fx1, fy1 = face_bbox(f00["rows"], W, H)
    fwid = fx1 - fx0
    border_frame = f00["frame320"].copy()
    cv2.rectangle(border_frame, (int(fx0 - 0.5 * fwid), int(fy0 - 0.45 * fwid)),
                  (int(fx1 + 0.5 * fwid), int(fy1 + 0.45 * fwid)), (240, 240, 240), 4)
    b.add_bin("inputs/extra_border_frame_320x240_bgr.bin", border_frame, np.uint8)

    xl1 = v8.ExtraLiveness()
    xl1_cp = []
    cp_set = {0, 89, 90, 91, 179, 180, 181, 299, 300, 301, 330}
    for k in range(331):
        now = k / 30.0
        xl1.update(f00["objs"], W, H, now, border_frame, 150.0, 0.0)
        if k in cp_set:
            xl1_cp.append({
                "frame": k, "now": now, "n": xl1.n,
                "border": float(xl1.border),
                "closed": int(xl1.closed), "closed_t": float(xl1.closed_t),
                "blinks": [float(b) for b in xl1.blinks],
                "last_blink": None if xl1.last_blink is None else float(xl1.last_blink),
                "flags": list(xl1.flags(now)),
                "hist_len": len(xl1.hist), "rig_len": len(xl1.rig),
                "ear_base_len": len(xl1.ear_base),
                "last_hist": None if not xl1.hist else [float(v) for v in xl1.hist[-1]],
                "debug": xl1.debug(),
            })
    xl1_by = {c["frame"]: c for c in xl1_cp}

    close_points = [(160, 153, 144), (158, 153, 144), (385, 373, 380), (387, 373, 380)]
    close_frames = [30, 31, 32, 33, 34, 35]
    close_factor = 0.85

    def make_closed_objs(rows, factor):
        objs = lm_objects(rows)
        for up, l1, l2 in close_points:
            yt = 0.5 * (objs[l1].y + objs[l2].y)
            objs[up].y = objs[up].y + factor * (yt - objs[up].y)
        return objs

    xl2 = v8.ExtraLiveness()
    xl2_cp = []
    xl2_cp_set = {0, 29, 30, 35, 36, 37, 45}
    for k in range(46):
        now = k / 30.0
        objs = make_closed_objs(f00["rows"], close_factor) if k in close_frames else f00["objs"]
        xl2.update(objs, W, H, now, f00["frame320"], 150.0, 0.0)
        if k in xl2_cp_set:
            xl2_cp.append({
                "frame": k, "now": now,
                "border": float(xl2.border),
                "closed": int(xl2.closed), "closed_t": float(xl2.closed_t),
                "blinks": [float(b) for b in xl2.blinks],
                "last_blink": None if xl2.last_blink is None else float(xl2.last_blink),
                "flags": list(xl2.flags(now)),
                "hist_len": len(xl2.hist), "ear_base_len": len(xl2.ear_base),
                "last_hist": None if not xl2.hist else [float(v) for v in xl2.hist[-1]],
                "debug": xl2.debug(),
            })
    xl2_by = {c["frame"]: c for c in xl2_cp}

    xl3 = v8.ExtraLiveness()
    xl3_cp = []
    xl3_cp_set = {0, 1, 2, 44, 45, 46, 49}
    for k in range(50):
        now = k / 30.0
        dx = 0.01 * k
        objs = lm_objects(f00["rows"] + np.array([dx, 0.0, 0.0]))
        xl3.update(objs, W, H, now, f00["frame320"], 150.0, 0.0)
        if k in xl3_cp_set:
            xl3_cp.append({
                "frame": k, "now": now,
                "border": float(xl3.border),
                "closed": int(xl3.closed),
                "blinks": [float(b) for b in xl3.blinks],
                "last_blink": None if xl3.last_blink is None else float(xl3.last_blink),
                "flags": list(xl3.flags(now)),
                "rig_len": len(xl3.rig),
                "median_rig": None if not xl3.rig else float(np.median(xl3.rig)),
                "last_hist": None if not xl3.hist else [float(v) for v in xl3.hist[-1]],
                "debug": xl3.debug(),
            })
    xl3_by = {c["frame"]: c for c in xl3_cp}

    b.add_json("extra_liveness.json", {
        "constants": {
            "EAR_R": list(v8.ExtraLiveness.EAR_R),
            "EAR_L": list(v8.ExtraLiveness.EAR_L),
            "RIGID_IDX": list(v8.ExtraLiveness.RIGID_IDX),
            "NO_BLINK_S": v8.ExtraLiveness.NO_BLINK_S,
            "STATIC_S": v8.ExtraLiveness.STATIC_S,
            "STATIC_EAR": v8.ExtraLiveness.STATIC_EAR,
            "STATIC_MAR": v8.ExtraLiveness.STATIC_MAR,
            "STATIC_BROW": v8.ExtraLiveness.STATIC_BROW,
            "RIGID_THR": v8.ExtraLiveness.RIGID_THR,
            "RIGID_MOVE": v8.ExtraLiveness.RIGID_MOVE,
        },
        "static_border": {
            "inputs": {
                "lm_bin": "inputs/f00_lm.bin",
                "frame_bin": "inputs/extra_border_frame_320x240_bgr.bin",
                "frame_derivation": "f00 320x240 BGR with white (240,240,240) thickness=4 rectangle at (int(x0-0.5*fw), int(y0-0.45*fw))-(int(x1+0.5*fw), int(y1+0.45*fw)) using face bbox x0,y0,x1,y1 from normalized landmarks at 320x240; saved as bin",
                "w": W, "h": H, "frames": 331, "now": "k/30", "fw": 150.0, "rot": 0.0,
            },
            "checkpoints": xl1_cp,
        },
        "blink_sequence": {
            "inputs": {
                "lm_bin": "inputs/f00_lm.bin",
                "frame_bin": "inputs/f00_320x240_bgr.bin",
                "frames": 46, "now": "k/30", "fw": 150.0, "rot": 0.0,
                "close_frames": close_frames, "close_factor": close_factor,
                "close_recipe": "for idx (up,l1,l2) in [(160,153,144),(158,153,144),(385,373,380),(387,373,380)]: y_up += factor*(0.5*(y_l1+y_l2)-y_up) in normalized coords (multiply by h later); other coords unchanged",
                "close_points": [list(t) for t in close_points],
            },
            "checkpoints": xl2_cp,
        },
        "rigid_translation": {
            "inputs": {
                "lm_bin": "inputs/f00_lm.bin",
                "frame_bin": "inputs/f00_320x240_bgr.bin",
                "frames": 50, "now": "k/30", "fw": 150.0, "rot": 0.0,
                "recipe": "landmark row i at frame k: x = x0 + 0.01*k (normalized), y,z unchanged",
            },
            "checkpoints": xl3_cp,
        },
    })
    b.doc(
        file="extra_liveness.json",
        v8_ref="ExtraLiveness (lines 846-944); EAR_R/EAR_L/RIGID_IDX (847-854); homography_dlt (797-810)",
        inputs="f00 lm bins + f00 320x240 frame / extra border frame bins; 3 trajectories: (1) 331 static frames with drawn border, (2) 46 frames closing eyes at frames 30..35 with factor 0.85 on upper lid points, (3) 50 frames translating all landmarks +0.01 normalized x per frame; w=320 h=240 fw=150 rot=0",
        expected=f"static_border @90={fmt_expected(xl1_by[90]['flags'])} border={fmt_expected(xl1_by[90]['border'])}, @180={fmt_expected(xl1_by[180]['flags'])}, @301={fmt_expected(xl1_by[301]['flags'])}; blink frame36 blinks={xl2_by[36]['blinks']} last_blink={fmt_expected(xl2_by[36]['last_blink'])}; rigid @45={fmt_expected(xl3_by[45]['flags'])} med_rig={fmt_expected(xl3_by[45]['median_rig'])}",
        tolerance="flags exact list/order; ints/bools exact; border/ear/hist floats 1e-5 (border EMA 1e-6); hist last (e,mar,brow) 1e-6; debug string same format with float tolerances",
        notes="EAR formula (|p1-p5|+|p2-p4|)/(2|p0-p3|+1e-6), avg both eyes; ear_base deque(maxlen=90); blink closed when e<0.72*median(ear_base) after >=20 samples, reopen e>0.85*median within 0.6s appends blink. reset when t0 None or now-last_t>1.0. _border every 6th frame on 160x160 gray crop: GaussianBlur(3,3) + Canny(50,140)+dilate3x3, side hit when max projection sum >=0.65*length, >=3 sides -> border=0.85*border+0.15. Flags: NO_BLINK age>=10 & last_blink>10; STATIC_FACE age>=6, 30 rec samples, ear std/max(mean,1e-3)<0.04 & mar std<0.015 & brow std<0.006; RIGID_SHEET rig>=40 median<0.35; BORDER_RECT age>=3 & border>0.6.",
    )

    # ================= 15. EMA, AngularTracker, Blink, Yawn, Focus, Gesture =================
    ema_inputs = [0.0, 2.0, 4.0, 10.0, 4.0, -2.0, 6.0]
    ema = v8.EMA(0.45)
    ema_outputs = [float(ema.update(x)) for x in ema_inputs]
    ema2 = v8.EMA(0.3)
    ema2_outputs = [float(ema2.update(x)) for x in ema_inputs]
    ema.reset()
    ema_reset = None if ema.value is None else float(ema.value)

    ang_inputs = []
    ang_outputs = []
    ang = v8.AngularTracker()
    ts = [0.0, 0.033, 0.067, 0.100, 0.150, 0.200, 0.300, 0.400]
    vals = [(1.0, 2.0, 3.0), (1.5, 2.4, 3.3), (2.2, 2.8, 3.9), (3.0, 3.5, 4.5),
            (2.5, 3.0, 4.2), (1.0, 2.0, 3.5), (0.5, 1.5, 3.0), (0.2, 0.8, 2.5)]
    for t, (p, y, r) in zip(ts, vals):
        ang_inputs.append({"t": t, "p": p, "y": y, "r": r})
        pe, ye, re = ang.update(t, p, y, r)
        ang_outputs.append({
            "pe": float(pe), "ye": float(ye), "re": float(re),
            "op": float(ang.op), "oy": float(ang.oy), "or": float(ang.or_),
            "predict_0.05": [float(v) for v in ang.predict(0.05)],
        })
    ang.reset()
    ang_reset = {"predict_0.05": [float(v) for v in ang.predict(0.05)],
                 "p_value": ang.p.value}

    blink_steps = [
        (0.10, 0.10, 0.00),
        (0.80, 0.80, 0.05),
        (0.20, 0.20, 0.15),
        (0.80, 0.80, 0.20),
        (0.10, 0.10, 0.22),
        (0.80, 0.80, 0.30),
        (0.10, 0.10, 0.80),
        (0.80, 0.10, 0.85),
        (0.10, 0.10, 0.90),
        (0.80, 0.80, 1.00),
        (0.80, 0.80, 1.10),
        (0.10, 0.10, 1.30),
        (0.50, 0.50, 70.00),
        (0.80, 0.80, 70.02),
        (0.10, 0.10, 70.10),
        (0.46, 0.46, 70.15),
        (0.44, 0.44, 70.20),
        (0.44, 0.44, 70.25),
    ]
    blink = v8.BlinkDetector()
    blink_out = []
    for bl, br, now in blink_steps:
        blinked, p = blink.update(bl, br, now)
        blink_out.append({
            "blinked": bool(blinked), "perclos": float(p),
            "count": int(blink.count),
            "last_t": None if blink.last_t is None else float(blink.last_t),
            "prev": bool(blink.prev),
            "closed_since": None if blink.closed_since is None else float(blink.closed_since),
            "samples_len": len(blink.samples),
        })

    yawn_steps = [(0.60, 0.0), (0.60, 1.0), (0.60, 1.2), (0.30, 1.25),
                  (0.70, 2.0), (0.10, 2.5), (0.70, 3.0), (0.10, 5.0),
                  (0.10, 130.0), (0.56, 131.0), (0.54, 132.3), (0.10, 132.4)]
    yawn = v8.YawnDetector()
    yawn_out = []
    for jaw, now in yawn_steps:
        y = yawn.update(jaw, now)
        yawn_out.append({
            "yawn": bool(y), "count": int(yawn.count()),
            "open_since": None if yawn.open_since is None else float(yawn.open_since),
            "events_len": len(yawn.events),
        })
    yawn.reset()
    yawn_reset = {"count": int(yawn.count()), "open_since": yawn.open_since}

    focus_steps = []
    focus_out = []
    focus = v8.FocusTracker()
    focus_vals = [
        (0.0, 0.0, 0.0), (1.0, 19.9, -19.9), (2.0, 20.0, 0.0), (3.0, 20.1, 0.0),
        (4.0, -19.0, 19.0), (5.0, -21.0, 0.0), (10.0, 5.0, 5.0), (20.0, 30.0, 30.0),
        (31.0, 0.0, 0.0), (31.5, 10.0, -10.0), (40.0, 0.0, 0.0), (40.1, 25.0, 0.0),
    ]
    for now, yaw, pitch in focus_vals:
        focus_steps.append({"now": now, "yaw": yaw, "pitch": pitch})
        focus_out.append(float(focus.update(now, yaw, pitch)))
    focus.reset()
    focus_reset = {"score": float(focus.score), "samples_len": len(focus.samples)}

    flip_cases = [
        [], [5.0], [5.0, 5.0], [5.0, 5.0, 5.0],
        [3.0, -3.0, 3.0], [3.0, -3.0, 0.0, 4.0, -4.0],
        [1.0, 5.0, -1.0, -5.0, 2.0], [2.0, -2.0, 2.0],
        [2.1, -2.1, 2.1],
    ]
    flip_out = []
    for seq in flip_cases:
        flip_out.append({"input": list(seq),
                         "expected": int(v8.GestureDetector._flips(seq))})
    gest_inputs = []
    gest_outputs = []
    gest = v8.GestureDetector()
    for k in range(48):
        now = k / 30.0
        if k < 24:
            vy = 4.0 if k not in (10, 11, 12) else -3.0
            vx = 0.5 * math.sin(k)
        else:
            vy = 0.5 * math.sin(k)
            vx = 4.0 if (k % 12) not in (4, 5, 6) else -3.0
        gest_inputs.append({"vx": vx, "vy": vy, "now": now})
        lbl = gest.update(vx, vy, now)
        gest_outputs.append({"label": lbl, "last": dict(gest.last)})
    gest.reset()
    gest_reset = {"last": dict(gest.last), "vx_len": len(gest.vx), "vy_len": len(gest.vy)}

    b.add_json("trackers.json", {
        "constants": {
            "ema_alpha": v8.CFG.ema_alpha, "omega_alpha": v8.CFG.omega_alpha,
            "blink_thr": v8.CFG.blink_thr, "blink_min_s": v8.CFG.blink_min_s,
            "blink_max_s": v8.CFG.blink_max_s,
            "perclos_window_s": v8.CFG.perclos_window_s,
            "yawn_jaw_thr": v8.CFG.yawn_jaw_thr, "yawn_min_s": v8.CFG.yawn_min_s,
            "yawn_window_s": v8.CFG.yawn_window_s,
            "focus_yaw_lim": v8.CFG.focus_yaw_lim,
            "focus_pitch_lim": v8.CFG.focus_pitch_lim,
            "focus_window_s": v8.CFG.focus_window_s,
            "gest_window": v8.CFG.gest_window,
            "gest_min_vel": v8.CFG.gest_min_vel,
            "gest_cooldown": v8.CFG.gest_cooldown,
            "gest_min_flips": v8.CFG.gest_min_flips,
        },
        "EMA": {
            "inputs": ema_inputs, "outputs_alpha_0.45": ema_outputs,
            "outputs_alpha_0.3": ema2_outputs, "reset_value": ema_reset,
        },
        "AngularTracker": {
            "inputs": ang_inputs, "outputs": ang_outputs, "reset": ang_reset,
        },
        "BlinkDetector": {
            "inputs": [{"bl": bl, "br": br, "now": now} for bl, br, now in blink_steps],
            "outputs": blink_out,
        },
        "YawnDetector": {
            "inputs": [{"jaw": j, "now": n} for j, n in yawn_steps],
            "outputs": yawn_out, "reset": yawn_reset,
        },
        "FocusTracker": {
            "inputs": focus_steps, "outputs": focus_out, "reset": focus_reset,
        },
        "GestureDetector": {
            "flips_cases": flip_out,
            "update_inputs": gest_inputs, "update_outputs": gest_outputs,
            "reset": gest_reset,
        },
    })

    expr_keys = ["mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
                 "browInnerUp", "browDownLeft", "browDownRight", "mouthPressLeft",
                 "mouthPressRight", "jawOpen", "eyeWideLeft", "eyeWideRight"]
    expr_inputs = []
    for name in ("f00", "f03", "f05"):
        _, _, meta = load_fixture(name)
        bsl = {b["name"]: float(b["score"]) for b in meta["faces"][0]["blendshapes"]}
        expr_inputs.append({"name": name, "blendshapes": {k: bsl.get(k, 0.0) for k in expr_keys}})
    expr_inputs.append({"name": "partial_missing_keys",
                        "blendshapes": {"mouthSmileLeft": 0.8, "jawOpen": 0.2}})
    expr_inputs.append({"name": "zeros", "blendshapes": {}})
    expr_outputs = []
    for item in expr_inputs:
        sc = v8.expression_scores(item["blendshapes"])
        expr_outputs.append({"name": item["name"],
                             "scores": {k: float(v) for k, v in sc.items()}})

    smoother = v8.ExpressionSmoother()
    smooth_inputs = [
        {"HAPPY": 0.9, "SAD": 0.0, "ANGRY": 0.0, "SURPRISED": 0.0},
        {"HAPPY": 0.6, "SAD": 0.2, "ANGRY": 0.0, "SURPRISED": 0.1},
        {"HAPPY": 0.2, "SAD": 0.7, "ANGRY": 0.0, "SURPRISED": 0.0},
        {"HAPPY": 0.1, "SAD": 0.3, "ANGRY": 0.8, "SURPRISED": 0.0},
        {"HAPPY": 0.0, "SAD": 0.1, "ANGRY": 0.4, "SURPRISED": 0.9},
    ] + [{"HAPPY": 0.0, "SAD": 0.1, "ANGRY": 0.4, "SURPRISED": 0.0}] * 9 \
      + [{"HAPPY": 0.0, "SAD": 0.0, "ANGRY": 0.0, "SURPRISED": 0.0}] * 4
    smooth_outputs = []
    for sc in smooth_inputs:
        label = smoother.update(sc)
        smooth_outputs.append({
            "label": label,
            "vals": {k: float(v) for k, v in smoother.vals.items()},
        })
    smoother.reset()
    smooth_reset = {"vals_len": len(smoother.vals)}

    b.add_json("expression.json", {
        "expression_scores": {
            "v8_ref": "expression_scores (lines 1100-1105)",
            "inputs": expr_inputs,
            "outputs": expr_outputs,
        },
        "ExpressionSmoother": {
            "v8_ref": "ExpressionSmoother (lines 1107-1113)",
            "alpha": 0.3,
            "inputs": smooth_inputs,
            "outputs": smooth_outputs,
            "reset": smooth_reset,
        },
    })
    b.doc(
        file="trackers.json",
        v8_ref="EMA (1009-1014), AngularTracker (1016-1034), BlinkDetector (1036-1052), YawnDetector (1054-1067), FocusTracker (1069-1077), GestureDetector (1079-1098); CFG thresholds (116-124, 130-153)",
        inputs="JSON lists: EMA x sequence; AngularTracker 8 (t,p,y,r) steps; BlinkDetector 18 (bl,br,now) steps; YawnDetector 12 (jaw,now); FocusTracker 12 (now,yaw,pitch); GestureDetector 9 _flips cases + 48-step (vx,vy,now) sequence",
        expected=f"EMA final alpha .45={fmt_expected(ema_outputs[-1])}, alpha .3={fmt_expected(ema2_outputs[-1])}; Angular step2 predict={fmt_expected(ang_outputs[2]['predict_0.05'])}; Blink count={blink_out[-1]['count']} perclos={fmt_expected(blink_out[-1]['perclos'])}; Yawn count={yawn_out[7]['count']}, pruned count={yawn_out[8]['count']}; Focus final={fmt_expected(focus_out[-1])}; Gesture labels non-null={[i for i, o in enumerate(gest_outputs) if o['label']]}",
        tolerance="floats 1e-9 (pure math/numpy); ints/bools/strings/label lists exact",
        notes="BlinkDetector requires both bl,br>0.45; blink counted only if 0.04<=duration<=0.45; PERCLOS fraction closed over 60s. Yawn event when jaw>0.55 for >=1.2s then closes, events pruned >120s. Focus in-focus requires strict |yaw|<20 and |pitch|<20 over 30s window. Gesture _flips filters |a|>2.0 then counts sign changes; _flips<3 entries or <3 filtered ->0; NOD checks vy first, SHAKE vx, cooldown 0.9s.",
    )
    b.doc(
        file="expression.json",
        v8_ref="expression_scores (lines 1100-1105), ExpressionSmoother (lines 1107-1113)",
        inputs="12-key blendshape subsets of fixture f00/f03/f05 + partial/empty dicts; 18-step score dict sequence for smoother (alpha=0.3, ends with 4 zero steps to exercise NEUTRAL threshold)",
        expected=f"HAPPY(f03)={fmt_expected(expr_outputs[1]['scores']['HAPPY'])}; partial SAD={fmt_expected(expr_outputs[3]['scores']['SAD'])}; smoother labels={[o['label'] for o in smooth_outputs[:6]]}; tail labels={[o['label'] for o in smooth_outputs[-4:]]}; final label={smooth_outputs[-1]['label']}, vals={fmt_expected(smooth_outputs[-1]['vals'])}",
        tolerance="float 1e-9 absolute; labels strings exact; renormalized only by formula (no normalization in v8)",
        notes="expression_scores returns HAPPY/SAD/ANGRY/SURPRISED (no NEUTRAL). Smoother alpha*v+(1-alpha)*prev with prev=v on first key appearance; returns NEUTRAL if max smoothed value <0.25.",
    )

    b.docs.append(dict(
        file="inputs/*.bin and expected/*.bin",
        v8_ref="n/a (inputs/outputs referenced above)",
        inputs="inputs/fNN_lm.bin [478,3] float64 LE normalized (from fixtures/fNN.json); inputs/fNN_320x240_bgr.bin [240,320,3] uint8 BGR (fixture 640x480 resized INTER_AREA); inputs/fNN_320x240_gray.bin [240,320] uint8; inputs/f03_face_roi_bgr.bin [113,99,3] uint8 BGR; inputs/syn_*.bin patterns; inputs/screen_synth_*.bin synthetic quad frames; inputs/extra_border_frame_320x240_bgr.bin",
        expected="raw arrays; hashes/means/bboxes recorded in the JSON that references each file; expected/face_gray_roi_*.bin are uint8 grayscale outputs",
        tolerance="byte-exact for inputs; expected face_gray_roi pixels +/-1 (already listed)",
        notes="No RNG is needed by any Rust test: sequences use explicit integer/float arrays or documented closed-form recipes (eye-close factor, landmark translation, pulse deltas).",
    ))


def build_artifacts():
    v8 = load_v8()
    b = Builder()
    build_all(v8, b)
    readme = render_readme(b).encode("utf-8")
    b.artifacts["README.md"] = readme
    return b.artifacts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check", action="store_true",
                    help="verify existing files byte-identically instead of writing")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    artifacts = build_artifacts()
    if args.check:
        ok = True
        for rel in sorted(artifacts):
            p = out / rel
            expected = artifacts[rel]
            if not p.exists():
                print(f"MISSING {rel}")
                ok = False
                continue
            actual = p.read_bytes()
            if actual == expected:
                print(f"OK {rel} {sha256_hex(expected)} {len(expected)}")
            else:
                print(f"DIFF {rel} expected={sha256_hex(expected)} actual={sha256_hex(actual)}")
                ok = False
        existing = sorted(
            str(p.relative_to(out)) for p in out.rglob("*")
            if p.is_file() and str(p.relative_to(out)) not in artifacts
        ) if out.exists() else []
        if existing:
            print("EXTRA " + " ".join(existing))
        print(f"CHECK {'PASS' if ok else 'FAIL'} files={len(artifacts)}")
        return 0 if ok else 1

    out.mkdir(parents=True, exist_ok=True)
    for rel in sorted(artifacts):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(artifacts[rel])
        print(f"WROTE {rel} {sha256_hex(artifacts[rel])} {len(artifacts[rel])}")
    print(f"WROTE {len(artifacts)} files -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
