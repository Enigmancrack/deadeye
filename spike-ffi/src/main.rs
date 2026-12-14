//! Spike: drive MediaPipe Tasks C API (libmediapipe.so from the wheel) via dlopen.
//! Goal: prove exact-parity Rust access to FaceLandmarker, with per-call timing.
//! ABI taken from the wheel's own ctypes modules (authoritative for this build):
//!   mediapipe/tasks/python/core/base_options_c.py
//!   mediapipe/tasks/python/vision/face_landmarker.py
//!   mediapipe/tasks/python/vision/core/image.py
//!   mediapipe/tasks/python/components/containers/{landmark,category,matrix}_c.py

use flate2::read::GzDecoder;
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::Read;
use std::time::Instant;

const LIB: &str = "/home/enigma/.aim_venv/lib/python3.14/site-packages/mediapipe/tasks/c/libmediapipe.so";
const MODEL: &str = "/home/enigma/projekty/aim-rs/models/face_landmarker.task";
const FIX_BGR: &str = "/home/enigma/projekty/aim-rs/fixtures/f00.bgr.gz";
const FIX_JSON: &str = "/home/enigma/projekty/aim-rs/fixtures/f00.json";

const RUNNING_MODE_VIDEO: c_int = 2;
const IMAGE_FORMAT_SRGB: c_int = 1;
const W: usize = 320;
const H: usize = 240;

#[repr(C)]
struct MpBaseOptions {
    model_asset_buffer: *const u8,       // 0
    model_asset_buffer_count: u32,       // 8
    _pad0: u32,                          // 12
    model_asset_path: *const c_char,     // 16
    file_descriptor: c_int,              // 24
    delegate: c_int,                     // 28  (0=DEFAULT, 1=CPU, 2=GPU)
    host_environment: c_int,             // 32
    host_system: c_int,                  // 36
    host_version: *const c_char,         // 40
    ca_bundle_path: *const c_char,       // 48
    app_id: *const c_char,               // 56
    app_version: *const c_char,          // 64
} // size 72

#[repr(C)]
struct MpFaceLandmarkerOptions {
    base_options: MpBaseOptions,                 // 0..72
    running_mode: c_int,                         // 72
    num_faces: c_int,                            // 76
    min_face_detection_confidence: f32,          // 80
    min_face_presence_confidence: f32,           // 84
    min_tracking_confidence: f32,                // 88
    output_face_blendshapes: bool,               // 92
    output_facial_transformation_matrixes: bool, // 93
    _pad1: [u8; 2],                              // 94
    result_callback: *mut c_void,                // 96
    result_callback_user_data: *mut c_void,      // 104
} // size 112

#[repr(C)]
struct MpNormalizedLandmark {
    x: f32,
    y: f32,
    z: f32,
    has_visibility: bool,
    _p0: [u8; 3],
    visibility: f32,
    has_presence: bool,
    _p1: [u8; 3],
    presence: f32,
    _p2: [u8; 4],
    name: *const c_char,
}

#[repr(C)]
struct MpNormalizedLandmarks {
    landmarks: *const MpNormalizedLandmark,
    landmarks_count: u32,
    _pad: u32,
}

#[repr(C)]
struct MpCategory {
    index: c_int,
    score: f32,
    category_name: *const c_char,
    display_name: *const c_char,
}

#[repr(C)]
struct MpCategories {
    categories: *const MpCategory,
    categories_count: u32,
    _pad: u32,
}

#[repr(C)]
struct MpMatrix {
    rows: u32,
    cols: u32,
    data: *const f32,
}

#[repr(C)]
#[derive(Default)]
struct MpFaceLandmarkerResult {
    face_landmarks: *const MpNormalizedLandmarks,
    face_landmarks_count: u32,
    _p0: u32,
    face_blendshapes: *const MpCategories,
    face_blendshapes_count: u32,
    _p1: u32,
    facial_transformation_matrixes: *const MpMatrix,
    facial_transformation_matrixes_count: u32,
    _p2: u32,
}

type CreateFn = unsafe extern "C" fn(*const MpFaceLandmarkerOptions, *mut *mut c_void, *mut *mut c_char) -> c_int;
type DetectVideoFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, i64, *mut MpFaceLandmarkerResult, *mut *mut c_char) -> c_int;
type CloseResultFn = unsafe extern "C" fn(*mut MpFaceLandmarkerResult);
type CloseFn = unsafe extern "C" fn(*mut c_void);
type ImageCreateFn = unsafe extern "C" fn(c_int, c_int, c_int, *const u8, c_int, *mut *mut c_void, *mut *mut c_char) -> c_int;
type ImageFreeFn = unsafe extern "C" fn(*mut c_void);

fn take_err(err: *mut c_char) -> String {
    if err.is_null() {
        return String::from("<null>");
    }
    unsafe { CStr::from_ptr(err).to_string_lossy().into_owned() }
}

fn load_gunzip(p: &str) -> Vec<u8> {
    let mut raw = Vec::new();
    std::fs::File::open(p).unwrap().read_to_end(&mut raw).unwrap();
    let mut out = Vec::new();
    GzDecoder::new(&raw[..]).read_to_end(&mut out).unwrap();
    out
}

fn main() {
    let bgr_640x480 = load_gunzip(FIX_BGR); // BGR HxWx3, 640x480
    assert_eq!(bgr_640x480.len(), 640 * 480 * 3, "fixture size");

    // argv[1] = "640" feeds the raw frame (matches how fixtures were recorded),
    // anything else does 640x480 BGR -> 320x240 sRGB with an exact 2x2 box average
    // (== cv2 INTER_AREA for an integer factor of 2).
    let full = std::env::args().nth(1).as_deref() == Some("640");
    let (w, h) = if full { (640usize, 480usize) } else { (W, H) };
    let mut rgb = vec![0u8; w * h * 3];
    if full {
        for i in 0..w * h {
            rgb[i * 3] = bgr_640x480[i * 3 + 2];
            rgb[i * 3 + 1] = bgr_640x480[i * 3 + 1];
            rgb[i * 3 + 2] = bgr_640x480[i * 3];
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let mut acc = 0u32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sy = y * 2 + dy;
                            let sx = x * 2 + dx;
                            acc += bgr_640x480[(sy * 640 + sx) * 3 + (2 - c)] as u32;
                        }
                    }
                    rgb[(y * w + x) * 3 + c] = (acc / 4) as u8;
                }
            }
        }
    }

    let lib = unsafe { Library::new(LIB) }.expect("dlopen libmediapipe.so");
    unsafe {
        let create: libloading::Symbol<CreateFn> = lib.get(b"MpFaceLandmarkerCreate\0").unwrap();
        let detect_video: libloading::Symbol<DetectVideoFn> = lib.get(b"MpFaceLandmarkerDetectForVideo\0").unwrap();
        let close_result: libloading::Symbol<CloseResultFn> = lib.get(b"MpFaceLandmarkerCloseResult\0").unwrap();
        let close_lm: libloading::Symbol<CloseFn> = lib.get(b"MpFaceLandmarkerClose\0").unwrap();
        let image_create: libloading::Symbol<ImageCreateFn> = lib.get(b"MpImageCreateFromUint8Data\0").unwrap();
        let image_free: libloading::Symbol<ImageFreeFn> = lib.get(b"MpImageFree\0").unwrap();

        let model_path = CString::new(MODEL).unwrap();
        let opts = MpFaceLandmarkerOptions {
            base_options: MpBaseOptions {
                model_asset_buffer: std::ptr::null(),
                model_asset_buffer_count: 0,
                _pad0: 0,
                model_asset_path: model_path.as_ptr(),
                file_descriptor: -1,
                delegate: std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(1), // 0=DEFAULT 1=CPU 2=GPU
                host_environment: 0,
                host_system: 0,
                host_version: std::ptr::null(),
                ca_bundle_path: std::ptr::null(),
                app_id: std::ptr::null(),
                app_version: std::ptr::null(),
            },
            running_mode: RUNNING_MODE_VIDEO,
            num_faces: 5,
            min_face_detection_confidence: 0.5,
            min_face_presence_confidence: 0.5,
            min_tracking_confidence: 0.5,
            output_face_blendshapes: true,
            output_facial_transformation_matrixes: true,
            _pad1: [0; 2],
            result_callback: std::ptr::null_mut(),
            result_callback_user_data: std::ptr::null_mut(),
        };
        println!("sizeof options = {} (expect 112)", std::mem::size_of::<MpFaceLandmarkerOptions>());
        println!("sizeof base    = {} (expect 72)", std::mem::size_of::<MpBaseOptions>());
        println!("sizeof result  = {} (expect 48)", std::mem::size_of::<MpFaceLandmarkerResult>());

        let t0 = Instant::now();
        let mut lm: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let st = create(&opts, &mut lm, &mut err);
        println!("create -> {st} lm={lm:?} in {:?} err={}", t0.elapsed(), take_err(err));
        if st != 0 || lm.is_null() {
            std::process::exit(1);
        }

        let mut img: *mut c_void = std::ptr::null_mut();
        let mut err2: *mut c_char = std::ptr::null_mut();
        let st = image_create(
            IMAGE_FORMAT_SRGB,
            w as c_int,
            h as c_int,
            rgb.as_ptr(),
            rgb.len() as c_int,
            &mut img,
            &mut err2,
        );
        println!("image -> {st} img={img:?} err={}", take_err(err2));
        if st != 0 || img.is_null() {
            std::process::exit(1);
        }

        let mut ts: i64 = 0;
        let mut timings = Vec::new();
        let mut last: Option<(Vec<(f32, f32, f32)>, usize, usize, [f32; 16])> = None;
        for i in 0..60 {
            ts += 33;
            let mut res = MpFaceLandmarkerResult::default();
            let mut err3: *mut c_char = std::ptr::null_mut();
            let t = Instant::now();
            let st = detect_video(lm, img, std::ptr::null(), ts, &mut res, &mut err3);
            let dt = t.elapsed();
            if st != 0 {
                println!("detect[{i}] -> {st} err={}", take_err(err3));
                break;
            }
            timings.push(dt.as_secs_f64() * 1000.0);
            if res.face_landmarks_count > 0 {
                let fs = std::slice::from_raw_parts(res.face_landmarks, res.face_landmarks_count as usize);
                let lms = std::slice::from_raw_parts(fs[0].landmarks, fs[0].landmarks_count as usize);
                let lmv: Vec<(f32, f32, f32)> = lms.iter().map(|l| (l.x, l.y, l.z)).collect();
                let mut mat = [0.0f32; 16];
                if res.facial_transformation_matrixes_count > 0 {
                    let m = &*res.facial_transformation_matrixes;
                    let n = (m.rows * m.cols).min(16) as usize;
                    mat[..n].copy_from_slice(std::slice::from_raw_parts(m.data, n));
                }
                last = Some((lmv, res.face_blendshapes_count as usize, fs[0].landmarks_count as usize, mat));
            }
            close_result(&mut res);
        }
        timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = timings[timings.len() / 2];
        let pmax = *timings.last().unwrap();
        println!("landmarker per-call ms: p50={p50:.2} max={pmax:.2} n={}", timings.len());

        match last {
            Some((lms, nshapes, nlm, mat)) => {
                println!("faces_landmarks={nlm} blendshape_sets={nshapes} matrix[0..4]={:?}", &mat[..4]);
                // compare to python fixture
                let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(FIX_JSON).unwrap()).unwrap();
                let fl = j["faces"][0]["landmarks"].as_array().unwrap();
                let mut sum_px = 0.0f64;
                let mut max_px = 0.0f64;
                let mut n = 0;
                for (i, p) in fl.iter().enumerate() {
                    if i >= lms.len() { break; }
                    let ex = p["x"].as_f64().unwrap();
                    let ey = p["y"].as_f64().unwrap();
                    let dx = (lms[i].0 as f64 - ex) * w as f64;
                    let dy = (lms[i].1 as f64 - ey) * h as f64;
                    let d = (dx * dx + dy * dy).sqrt();
                    sum_px += d;
                    max_px = max_px.max(d);
                    n += 1;
                }
                println!("PARITY vs python: n={n} mean_px={:.4} max_px={:.4}", sum_px / n as f64, max_px);
                // mediapipe matrices are column-major (Eigen); fixture is stored as rows
                let pj = j["faces"][0]["matrix"].as_array().unwrap();
                let mut worst = 0.0f64;
                for r in 0..4 {
                    for c in 0..4 {
                        let py = pj[r][c].as_f64().unwrap();
                        let rs = mat[c * 4 + r] as f64; // column-major read
                        worst = worst.max((rs - py).abs());
                    }
                }
                println!("matrix max|delta| (col-major) = {worst:.3e}   [rust[0..4]={:?}]", &mat[..4]);
            }
            None => println!("NO FACE DETECTED — parity not measurable"),
        }

        image_free(img);
        close_lm(lm);
    }
}
