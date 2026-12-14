#!/usr/bin/env python3
"""Empirical probe of libmediapipe.so C ABI (struct offsets) against the fixtures.

The wheel ships the .so but no headers; upstream master headers may be newer than the
build. This script brute-forces the MpBaseOptions size (offset of running_mode) and
validates the winning layout against fixtures/f00.json.

Run: ~/.aim_venv/bin/python tools/probe_mp_abi.py
"""
import ctypes as C
import glob, gzip, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = os.path.expanduser("~/.aim_venv/lib/python3.14/site-packages/mediapipe/tasks/c/libmediapipe.so")
TASK = os.path.join(ROOT, "models", "face_landmarker.task")

lib = C.CDLL(SO)
lib.MpFaceLandmarkerCreate.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_char_p)]
lib.MpFaceLandmarkerCreate.restype = C.c_int
lib.MpFaceLandmarkerDetectForVideo.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p, C.POINTER(C.c_char_p)]
lib.MpFaceLandmarkerDetectForVideo.restype = C.c_int
lib.MpImageCreateFromUint8Data.argtypes = [C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_char_p)]
lib.MpImageCreateFromUint8Data.restype = C.c_int
lib.MpImageFree.argtypes = [C.c_void_p]
lib.MpFaceLandmarkerClose.argtypes = [C.c_void_p]


class Result(C.Structure):
    _fields_ = [
        ("face_landmarks", C.c_void_p),
        ("face_landmarks_count", C.c_uint32),
        ("face_blendshapes", C.c_void_p),
        ("face_blendshapes_count", C.c_uint32),
        ("matrixes", C.c_void_p),
        ("matrixes_count", C.c_uint32),
    ]


class Landmarks(C.Structure):  # struct MpNormalizedLandmarks
    _fields_ = [("landmarks", C.c_void_p), ("count", C.c_uint32)]


def put(buf, off, fmt, val):
    C.memmove(C.addressof(buf) + off, C.byref(fmt(val)), C.sizeof(fmt))


def build_opts(B, path_off=16):
    """Options buffer with MpBaseOptions=B bytes, running_mode right after it."""
    sz = B + 64
    buf = (C.c_char * sz)()
    p = C.c_char_p(TASK.encode())
    C.memmove(C.addressof(buf) + path_off, C.byref(C.cast(p, C.c_void_p)), 8)  # model_asset_path
    put(buf, 24, C.c_int, 0)      # file_descriptor
    put(buf, 28, C.c_int, 1)      # delegate = CPU
    put(buf, B + 0, C.c_int, 2)   # running_mode = VIDEO
    put(buf, B + 4, C.c_int, 5)   # num_faces
    put(buf, B + 8, C.c_float, 0.35)
    put(buf, B + 12, C.c_float, 0.4)
    put(buf, B + 16, C.c_float, 0.5)
    put(buf, B + 20, C.c_uint8, 1)  # output_face_blendshapes
    put(buf, B + 21, C.c_uint8, 1)  # output_facial_transformation_matrixes
    return buf, sz


def try_create(B, path_off=16):
    buf, sz = build_opts(B, path_off)
    lm = C.c_void_p()
    err = C.c_char_p()
    st = lib.MpFaceLandmarkerCreate(C.cast(buf, C.c_void_p), C.byref(lm), C.byref(err))
    msg = err.value.decode("utf-8", "replace") if err.value else ""
    return st, lm, msg, buf


def load_frame(i=0):
    with gzip.open(os.path.join(ROOT, "fixtures", f"f{i:02d}.bgr.gz"), "rb") as fh:
        raw = fh.read()
    return raw


def to_srgb_small(bgr, w=640, h=480, pw=320, ph=240):
    """nearest-ish box resize to proc size + BGR->RGB (parity with INTER_AREA is close enough for an ABI probe)."""
    import numpy as np
    a = np.frombuffer(bgr, np.uint8).reshape(h, w, 3)
    ys = (np.arange(ph) * h // ph)
    xs = (np.arange(pw) * w // pw)
    small = a[ys][:, xs]
    return np.ascontiguousarray(small[..., ::-1])


def main():
    best = None
    for B in list(range(16, 96, 4)) + [104, 120, 136, 152, 168, 184, 200]:
        for po in (0, 8, 16, 24, 32, 40, 48, 56, 64):
            if po >= B:
                continue
            st, lm, msg, _b = try_create(B, po)
            if st != 3 or po == 16:
                print(f"B={B:3d} path@{po:2d} status={st} {msg[:60]}")
            if st == 0 and lm:
                best = (B, po, lm)
                lib.MpFaceLandmarkerClose(lm)
                break
        if best:
            break
    if not best:
        print("no layout worked", file=sys.stderr)
        return 1
    B, PO, _ = best
    st, lm, msg, buf = try_create(B, PO)  # keep buffer alive
    print(f"\n=== layout: base_options={B} B, model_asset_path@{PO}, running_mode@{B} ===")

    rgb = to_srgb_small(load_frame(0))
    img = C.c_void_p()
    err = C.c_char_p()
    st = lib.MpImageCreateFromUint8Data(1, 320, 240, rgb.ctypes.data, rgb.nbytes, C.byref(img), C.byref(err))
    print(f"image create: {st} {err.value}")
    if st != 0:
        return 1

    res = Result()
    for i in range(3):  # video mode warmup
        st = lib.MpFaceLandmarkerDetectForVideo(lm, img, None, 33 * (i + 1), C.byref(res), C.byref(err))
    print(f"detect: status={st} err={err.value} faces={res.face_landmarks_count} blendshapes={res.face_blendshapes_count} matrixes={res.matrixes_count}")

    # read first face's landmark array
    lms = Landmarks.from_address(res.face_landmarks)
    print(f"landmarks ptr={lms.landmarks:#x} count={lms.count}")
    raw = C.string_at(lms.landmarks, 32)
    print("first 32 bytes:", raw.hex())
    import struct
    f = struct.unpack("<4f", raw[:16])
    print(f"as 4×float32: {f}")
    print("as 3×f32+u8+3pad+f32:", struct.unpack("<3fB3xf", raw[:20]))

    ref = json.load(open(os.path.join(ROOT, "fixtures", "f00.json")))
    if ref["faces"]:
        r0 = ref["faces"][0]["landmarks"][0]
        print(f"reference landmark0: x={r0['x']:.6f} y={r0['y']:.6f} z={r0['z']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
