//! Expression scores and smoothing (v8 `expression_scores`, `ExpressionSmoother`).

use std::collections::BTreeMap;

/// v8 `expression_scores`: maps raw blendshape scores to 4 emotion scores.
pub fn expression_scores(bd: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    let g = |k: &str| bd.get(k).copied().unwrap_or(0.0);
    let mut out = BTreeMap::new();
    out.insert(
        "HAPPY".to_string(),
        0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")),
    );
    out.insert(
        "SAD".to_string(),
        0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")) + 0.4 * g("browInnerUp"),
    );
    out.insert(
        "ANGRY".to_string(),
        0.5 * (g("browDownLeft") + g("browDownRight"))
            + 0.4 * (g("mouthPressLeft") + g("mouthPressRight")),
    );
    out.insert(
        "SURPRISED".to_string(),
        (g("browInnerUp") + g("jawOpen") + 0.5 * (g("eyeWideLeft") + g("eyeWideRight"))) / 3.0,
    );
    out
}

/// Stack version of [`expression_scores`] in the same insertion order.
#[must_use]
pub fn expression_scores_fixed(bd: &BTreeMap<String, f64>) -> [(&'static str, f64); 4] {
    let g = |k: &str| bd.get(k).copied().unwrap_or(0.0);
    [
        ("HAPPY", 0.5 * (g("mouthSmileLeft") + g("mouthSmileRight"))),
        (
            "SAD",
            0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")) + 0.4 * g("browInnerUp"),
        ),
        (
            "ANGRY",
            0.5 * (g("browDownLeft") + g("browDownRight"))
                + 0.4 * (g("mouthPressLeft") + g("mouthPressRight")),
        ),
        (
            "SURPRISED",
            (g("browInnerUp") + g("jawOpen") + 0.5 * (g("eyeWideLeft") + g("eyeWideRight"))) / 3.0,
        ),
    ]
}

/// v8 `ExpressionSmoother`: insertion-ordered EMA over emotion scores.
#[derive(Clone, Debug)]
pub struct ExpressionSmoother {
    /// Smoothing factor.
    pub alpha: f64,
    /// Insertion-ordered `(key, value)` table.
    pub vals: Vec<(String, f64)>,
}

impl Default for ExpressionSmoother {
    fn default() -> Self {
        Self::new(0.3)
    }
}

impl ExpressionSmoother {
    /// New smoother with alpha.
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            vals: Vec::new(),
        }
    }

    /// Clear values.
    pub fn reset(&mut self) {
        self.vals.clear();
    }

    /// Smoothed value for `k`.
    pub fn get(&self, k: &str) -> Option<f64> {
        self.vals.iter().find(|(kk, _)| kk == k).map(|(_, v)| *v)
    }

    /// Update from ordered score pairs; returns dominant label or `"NEUTRAL"`.
    pub fn update(&mut self, s: &[(String, f64)]) -> String {
        for (k, v) in s {
            if let Some(entry) = self.vals.iter_mut().find(|(kk, _)| kk == k) {
                entry.1 = self.alpha * *v + (1.0 - self.alpha) * entry.1;
            } else {
                self.vals.push((k.clone(), *v));
            }
        }
        if self.vals.is_empty() {
            return "NEUTRAL".to_string();
        }
        let mut best_idx = 0usize;
        for i in 1..self.vals.len() {
            if self.vals[i].1 > self.vals[best_idx].1 {
                best_idx = i;
            }
        }
        let (best, val) = &self.vals[best_idx];
        if *val < 0.25 {
            "NEUTRAL".to_string()
        } else {
            best.clone()
        }
    }

    /// Zero-allocation steady-state update writing the label into `out`.
    pub fn update_fixed(&mut self, s: [(&'static str, f64); 4], out: &mut String) {
        for (k, v) in s {
            if let Some(entry) = self.vals.iter_mut().find(|(kk, _)| kk == k) {
                entry.1 = self.alpha * v + (1.0 - self.alpha) * entry.1;
            } else {
                self.vals.push((k.to_string(), v));
            }
        }
        out.clear();
        if self.vals.is_empty() {
            out.push_str("NEUTRAL");
            return;
        }
        let mut best_idx = 0usize;
        for i in 1..self.vals.len() {
            if self.vals[i].1 > self.vals[best_idx].1 {
                best_idx = i;
            }
        }
        let (best, val) = &self.vals[best_idx];
        if *val < 0.25 {
            out.push_str("NEUTRAL");
        } else {
            out.push_str(best);
        }
    }
}
