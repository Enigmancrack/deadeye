#!/usr/bin/env python3
"""Generate deterministic golden vectors from the read-only v8 reference.

The reference script imports cv2/mediapipe/onnxruntime at module import time.
Only the pure-Python/numpy predictor classes are needed for equivalence, so
missing GUI/ML modules are replaced by minimal stubs in sys.modules before
loading the reference file with importlib. The reference file itself is never
modified.

Usage:
    python3 aim-predict/tests/gen_v8_golden.py \
        > aim-predict/tests/data/v8_golden.txt
"""
import hashlib
import importlib.util
import math
import os
import sys
import types

REF = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "reference",
    "v8_predictor_reference.py",
)


def stub_modules():
    for name in (
        "cv2",
        "mediapipe",
        "mediapipe.tasks",
        "mediapipe.tasks.python",
        "mediapipe.tasks.python.vision",
    ):
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    setattr(sys.modules["cv2"], "setNumThreads", lambda *a, **k: None)
    setattr(sys.modules["mediapipe"], "tasks", sys.modules["mediapipe.tasks"])
    setattr(
        sys.modules["mediapipe.tasks"], "python", sys.modules["mediapipe.tasks.python"]
    )
    setattr(
        sys.modules["mediapipe.tasks.python"],
        "vision",
        sys.modules["mediapipe.tasks.python.vision"],
    )


def load_reference():
    stub_modules()
    spec = importlib.util.spec_from_file_location("v8_reference", REF)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v8_reference"] = mod
    spec.loader.exec_module(mod)
    return mod


def f(x):
    return format(float(x), ".17g")


def main():
    ref = load_reference()
    with open(REF, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print("# aim-predict v8 golden vectors")
    print("# generator: aim-predict/tests/gen_v8_golden.py")
    print("# reference_sha256: " + digest)
    print("# tolerance: 1e-9 (abs <= tol * (1 + |expected|))")
    print("# columns: key=value pairs, one record per line")

    kalman = ref.AdaptiveKalman()
    # Deterministic input trajectory: sinusoidal motion plus a reversal, with
    # irregular dt including duplicate timestamps and dt clamp boundaries.
    dts = [
        0.0,
        1 / 30,
        1 / 60,
        0.05,
        0.001,
        0.0,
        -0.01,
        0.5,
        1 / 30,
        1 / 30,
        1 / 30,
        0.02,
        0.02,
        1 / 45,
        1 / 90,
        0.12,
        1 / 30,
        1 / 30,
        0.0,
        0.033,
        0.033,
        0.033,
        1 / 60,
        1 / 60,
        0.08,
        0.08,
        0.001,
        0.25,
        0.4,
        1 / 30,
        1 / 30,
        1 / 30,
        1 / 30,
        1 / 30,
        1 / 30,
        1 / 30,
    ]
    t = 12.5
    xs = []
    ys = []
    ts = []
    for i, dt in enumerate(dts):
        t += dt
        ts.append(t)
        # smooth sweep + sinusoid + reversal at i=20
        phase = i / 36.0
        x = 640.0 + 180.0 * math.sin(2 * math.pi * phase) + 4.0 * (i % 3 - 1)
        if i >= 20:
            x = 640.0 - 120.0 * (0.5 + 0.5 * math.sin(2 * math.pi * (i - 20) / 12.0))
        y = 360.0 + 90.0 * math.cos(1.7 * math.pi * phase) - 2.5 * (i % 5 - 2)
        xs.append(x)
        ys.append(y)

    pred_secs = [0.0, 0.045, 0.08, 0.12, 0.3, 0.4, 0.5]
    for i, (now, x, y) in enumerate(zip(ts, xs, ys)):
        speed, vx, vy = kalman.update([x, y, 0.0], now)
        x0 = kalman.x
        P = kalman.P
        print(
            "KALMAN case={} t={} y0={} y1={} speed={} vx={} vy={} q={} "
            "x00={} x01={} x10={} x11={} x20={} x21={} "
            "p00={} p01={} p02={} p10={} p11={} p12={} p20={} p21={} p22={}".format(
                i,
                f(now),
                f(x),
                f(y),
                f(speed),
                f(vx),
                f(vy),
                f(kalman.q),
                f(x0[0, 0]),
                f(x0[0, 1]),
                f(x0[1, 0]),
                f(x0[1, 1]),
                f(x0[2, 0]),
                f(x0[2, 1]),
                f(P[0, 0]),
                f(P[0, 1]),
                f(P[0, 2]),
                f(P[1, 0]),
                f(P[1, 1]),
                f(P[1, 2]),
                f(P[2, 0]),
                f(P[2, 1]),
                f(P[2, 2]),
            )
        )
        for sec in pred_secs:
            out = kalman.predict_dt(sec)
            print(
                "PRED case={} sec={} px={} py={} vx={} vy={}".format(
                    i,
                    f(sec),
                    f(out[0, 0]),
                    f(out[1, 0]),
                    f(out[3, 0]),
                    f(out[4, 0]),
                )
            )

    # PinnedMarker is a separate f64 port; drive it with state velocity and
    # face width from the generated trajectory.
    kalman2 = ref.AdaptiveKalman()
    marker = ref.PinnedMarker()
    marker.lead_on = True
    for i, (now, x, y) in enumerate(zip(ts, xs, ys)):
        speed, vx, vy = kalman2.update([x, y, 0.0], now)
        raw_v = [kalman2.x[1, 0], kalman2.x[1, 1]]
        raw_a = [kalman2.x[2, 0], kalman2.x[2, 1]]
        fw = 150.0 + 20.0 * math.sin(i * 0.3)
        out = marker([x, y], raw_v, now, raw_a, fw)
        print(
            "MARK case={} m0={} m1={} v0={} v1={} a0={} a1={} now={} fw={} "
            "o0={} o1={} locked={}".format(
                i,
                f(x),
                f(y),
                f(raw_v[0]),
                f(raw_v[1]),
                f(raw_a[0]),
                f(raw_a[1]),
                f(now),
                f(fw),
                f(out[0]),
                f(out[1]),
                1 if marker.locked else 0,
            )
        )


if __name__ == "__main__":
    main()
