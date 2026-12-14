//! Parallax liveness detector (v8 `ParallaxLiveness`).

use aim_vision::homography_dlt;
use std::collections::VecDeque;

use crate::util::median;

/// v8 `ParallaxLiveness`.
#[derive(Clone, Debug)]
pub struct ParallaxLiveness {
    /// Reference 4-point plane after calibration.
    pub ref_plane: Option<Vec<[f64; 2]>>,
    /// Reference nose point after calibration.
    pub ref_nose: Option<[f64; 2]>,
    /// Calibration frames collected so far.
    pub calib: VecDeque<(Vec<[f64; 2]>, [f64; 2])>,
    /// Residual samples collected while rotating.
    pub samples: VecDeque<f64>,
    /// Latest normalized residual percentage.
    pub res_pct: f64,
    /// 3D-ness decision, `None` until enough samples.
    pub is_3d: Option<bool>,
    sorted: Vec<f64>,
}

fn median_scratch(samples: &VecDeque<f64>, sorted: &mut Vec<f64>) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    sorted.clear();
    sorted.extend(samples.iter().copied());
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        Some(sorted[n / 2])
    } else {
        Some(0.5 * (sorted[n / 2 - 1] + sorted[n / 2]))
    }
}

impl Default for ParallaxLiveness {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallaxLiveness {
    /// Rotation threshold in degrees.
    pub const ROT_THR: f64 = 18.0;
    /// Minimum median residual percentage to flag 3D.
    pub const MIN_PCT: f64 = 3.0;
    /// Number of calibration frames.
    pub const REF_FRAMES: usize = 8;

    /// Fresh detector.
    pub fn new() -> Self {
        Self {
            ref_plane: None,
            ref_nose: None,
            calib: VecDeque::with_capacity(Self::REF_FRAMES),
            samples: VecDeque::with_capacity(200),
            res_pct: 0.0,
            is_3d: None,
            sorted: Vec::with_capacity(200),
        }
    }

    /// Feed one frame's plane quad, nose point, head rotation magnitude and inter-ocular distance.
    pub fn update(&mut self, plane: &[[f64; 2]], nose: [f64; 2], rot_mag: f64, ioc: f64) {
        if self.ref_plane.is_none() {
            if rot_mag < 10.0 {
                self.calib.push_back((plane.to_vec(), nose));
                if self.calib.len() > Self::REF_FRAMES {
                    self.calib.pop_front();
                }
                if self.calib.len() == Self::REF_FRAMES {
                    let np = plane.len();
                    let mut ref_plane = vec![[0.0f64; 2]; np];
                    for j in 0..np {
                        let mut vals = Vec::with_capacity(self.calib.len());
                        for (p, _) in &self.calib {
                            vals.push(p[j][0]);
                        }
                        ref_plane[j][0] = median(&vals).unwrap_or(0.0);
                        let mut vals_y = Vec::with_capacity(self.calib.len());
                        for (p, _) in &self.calib {
                            vals_y.push(p[j][1]);
                        }
                        ref_plane[j][1] = median(&vals_y).unwrap_or(0.0);
                    }
                    let xs: Vec<f64> = self.calib.iter().map(|(_, n)| n[0]).collect();
                    let ys: Vec<f64> = self.calib.iter().map(|(_, n)| n[1]).collect();
                    self.ref_plane = Some(ref_plane);
                    self.ref_nose = Some([median(&xs).unwrap_or(0.0), median(&ys).unwrap_or(0.0)]);
                }
            }
            return;
        }
        let h = {
            let ref_plane: &[[f64; 2]] = self.ref_plane.as_deref().unwrap_or(&[]);
            match homography_dlt(ref_plane, plane) {
                Some(h) => h,
                None => return,
            }
        };
        let rn = self.ref_nose.unwrap_or([0.0, 0.0]);
        let v = [
            h[0][0] * rn[0] + h[0][1] * rn[1] + h[0][2],
            h[1][0] * rn[0] + h[1][1] * rn[1] + h[1][2],
            h[2][0] * rn[0] + h[2][1] * rn[1] + h[2][2],
        ];
        if v[2].abs() < 1e-9 {
            return;
        }
        let pred = [v[0] / v[2], v[1] / v[2]];
        if ioc == 0.0 {
            return;
        }
        self.res_pct =
            100.0 * ((pred[0] - nose[0]).powi(2) + (pred[1] - nose[1]).powi(2)).sqrt() / ioc;
        if rot_mag > Self::ROT_THR {
            self.samples.push_back(self.res_pct);
            if self.samples.len() > 200 {
                self.samples.pop_front();
            }
        }
        if self.samples.len() >= 15 {
            let med = median_scratch(&self.samples, &mut self.sorted).unwrap_or(0.0);
            self.is_3d = Some(med >= Self::MIN_PCT);
        }
    }
}
