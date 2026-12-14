//! Micro-tremor energy (v8 `MicroTremor`).

use std::collections::VecDeque;

/// Rolling 60-sample jitter energy over x/y streams.
#[derive(Clone, Debug, Default)]
pub struct MicroTremor {
    /// X sample window (max 60).
    pub xs: VecDeque<f32>,
    /// Y sample window (max 60).
    pub ys: VecDeque<f32>,
    /// Latest energy.
    pub energy: f32,
}

impl MicroTremor {
    /// Fresh instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear streams and energy.
    pub fn reset(&mut self) {
        self.xs.clear();
        self.ys.clear();
        self.energy = 0.0;
    }

    /// Append a sample; returns 0 until at least 30 samples exist.
    pub fn update(&mut self, x: f32, y: f32) -> f64 {
        self.xs.push_back(x);
        self.ys.push_back(y);
        if self.xs.len() > 60 {
            self.xs.pop_front();
        }
        if self.ys.len() > 60 {
            self.ys.pop_front();
        }
        if self.xs.len() < 30 {
            self.energy = 0.0;
            return 0.0;
        }
        let xv: Vec<f32> = self.xs.iter().copied().collect();
        let yv: Vec<f32> = self.ys.iter().copied().collect();
        let vx = diff_f32(&xv);
        let vy = diff_f32(&yv);
        self.energy = std_f32(&vx) + std_f32(&vy);
        self.energy as f64
    }
}

fn diff_f32(v: &[f32]) -> Vec<f32> {
    v.windows(2).map(|w| w[1] - w[0]).collect()
}

fn pairwise_sum(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 8 {
        let mut s = 0.0f32;
        for &x in v {
            s += x;
        }
        return s;
    }
    if n <= 128 {
        let (mut a0, mut a1, mut a2, mut a3) = (v[0], v[1], v[2], v[3]);
        let (mut a4, mut a5, mut a6, mut a7) = (v[4], v[5], v[6], v[7]);
        let mut i = 8usize;
        while i + 7 < n {
            a0 += v[i];
            a1 += v[i + 1];
            a2 += v[i + 2];
            a3 += v[i + 3];
            a4 += v[i + 4];
            a5 += v[i + 5];
            a6 += v[i + 6];
            a7 += v[i + 7];
            i += 8;
        }
        let mut res = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        while i < n {
            res += v[i];
            i += 1;
        }
        return res;
    }
    let n2 = n / 2;
    pairwise_sum(&v[..n2]) + pairwise_sum(&v[n2..])
}

fn std_f32(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mean = pairwise_sum(v) / v.len() as f32;
    let sq: Vec<f32> = v
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .collect();
    (pairwise_sum(&sq) / v.len() as f32).sqrt()
}
