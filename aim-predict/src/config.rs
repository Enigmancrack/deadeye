//! Algorithm selection, configuration, and deterministic TOML preset table.
//!
//! The TOML dialect is hand-written so the library stays std-only. It emits
//! sections of the form:
//!
//! ```toml
//! # aim-predict preset table v1
//! [default.V8]
//! kind = "V8"
//! horizon_s = 4.000000000e-1
//! ...
//! ```
//!
//! Keys are emitted in alphabetical order, presets and algorithms in sorted
//! order, and every float is rendered in scientific notation with 9 fractional
//! digits (`{:.9e}`), which round-trips every finite `f32` exactly. Parsing
//! accepts the emitted format, ignores blank lines and `#` comments, allows
//! missing keys (filled from [`PredictCfg::for_kind`]), and rejects unknown
//! keys, non-finite values and malformed sections.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Algorithms exposed by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlgKind {
    V8,
    OneEuro,
    AlphaBeta,
    ConstAccel,
    DampedVelocity,
    Angle,
    AlphaBetaGamma,
    WeightedLsq,
    SelfTuning,
}

impl AlgKind {
    /// All algorithms in canonical order.
    pub fn all() -> Vec<AlgKind> {
        vec![
            AlgKind::V8,
            AlgKind::OneEuro,
            AlgKind::AlphaBeta,
            AlgKind::ConstAccel,
            AlgKind::DampedVelocity,
            AlgKind::Angle,
            AlgKind::AlphaBetaGamma,
            AlgKind::WeightedLsq,
            AlgKind::SelfTuning,
        ]
    }

    /// Canonical name used in TOML and benchmark tables.
    pub fn as_str(&self) -> &'static str {
        match self {
            AlgKind::V8 => "V8",
            AlgKind::OneEuro => "OneEuro",
            AlgKind::AlphaBeta => "AlphaBeta",
            AlgKind::ConstAccel => "ConstAccel",
            AlgKind::DampedVelocity => "DampedVelocity",
            AlgKind::Angle => "Angle",
            AlgKind::AlphaBetaGamma => "AlphaBetaGamma",
            AlgKind::WeightedLsq => "WeightedLsq",
            AlgKind::SelfTuning => "SelfTuning",
        }
    }

    /// Parse a canonical name or a common case-insensitive alias.
    pub fn parse(s: &str) -> Option<AlgKind> {
        let norm: String = s
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .flat_map(char::to_lowercase)
            .collect();
        match norm.as_str() {
            "v8" | "v8kalman" => Some(AlgKind::V8),
            "oneeuro" | "oneeurofilter" | "euro" => Some(AlgKind::OneEuro),
            "alphabeta" | "ab" => Some(AlgKind::AlphaBeta),
            "constaccel" | "constaccelkalman" | "ca" | "constantaccel" => Some(AlgKind::ConstAccel),
            "dampedvelocity" | "damped" | "damp" => Some(AlgKind::DampedVelocity),
            "angle" | "anglepredictor" | "angular" => Some(AlgKind::Angle),
            "alphabetagamma" | "abg" => Some(AlgKind::AlphaBetaGamma),
            "weightedlsq" | "wls" | "lsq" | "savitzkygolay" => Some(AlgKind::WeightedLsq),
            "selftuning" | "self-tuning" | "st" | "adaptive" => Some(AlgKind::SelfTuning),
            _ => None,
            // Aliases intentionally cover spelling variants used in the spec
            // and integration notes without being ambiguous.
        }
    }

    fn from_canonical(s: &str) -> Result<AlgKind, String> {
        AlgKind::all()
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| format!("unknown algorithm kind: {s}"))
    }
}

/// Flat configuration shared by all algorithms. Only the fields relevant to
/// `kind` are read by the corresponding predictor; the rest are preserved so
/// a preset table round-trips losslessly and tuning can switch kinds freely.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictCfg {
    pub kind: AlgKind,
    /// Maximum extrapolation horizon in seconds (hard clamp for V8 = 0.4).
    pub horizon_s: f32,
    /// Adaptive lead horizon bounds in milliseconds.
    pub lead_min_ms: f32,
    pub lead_max_ms: f32,
    pub lead_speed_ref: f32,
    /// V8 AdaptiveKalman parameters (defaults match reference constants).
    pub v8_r: f32,
    pub v8_q0: f32,
    pub v8_kf_scale: f32,
    /// OneEuroFilter parameters.
    pub one_euro_min_cutoff: f32,
    pub one_euro_beta: f32,
    pub one_euro_d_cutoff: f32,
    /// Alpha-beta filter parameters.
    pub ab_alpha: f32,
    pub ab_beta: f32,
    /// Constant-acceleration Kalman parameters.
    pub ca_q: f32,
    pub ca_r: f32,
    pub ca_accel_gain: f32,
    /// DampedVelocity parameters.
    pub damp_pos_alpha: f32,
    pub damp_vel_alpha: f32,
    pub damp_k: f32,
    pub damp_tau: f32,
    /// AnglePredictor (EMA + AngularTracker) parameters.
    pub angle_ema_alpha: f32,
    pub angle_omega_alpha: f32,
    /// AlphaBetaGamma parameters.
    pub abg_alpha: f32,
    pub abg_beta: f32,
    pub abg_gamma: f32,
    pub abg_accel_gain: f32,
    /// WeightedLsq parameters.
    pub wls_tau: f32,
    pub wls_window: f32,
    pub wls_near_alpha: f32,
    pub wls_near_beta: f32,
    pub wls_blend0: f32,
    pub wls_blend1: f32,
    pub wls_accel_gain: f32,
    pub wls_acc_window: f32,
    /// SelfTuning adaptation parameters.
    pub st_tau_min: f32,
    pub st_tau_max: f32,
    pub st_win_min: f32,
    pub st_win_max: f32,
    pub st_sigma_init: f32,
    pub st_sigma_min: f32,
    pub st_sigma_max: f32,
    pub st_sigma_tau: f32,
    pub st_act_tau: f32,
    pub st_act_lo: f32,
    pub st_act_hi: f32,
    pub st_hyst: f32,
    pub st_act_window: f32,
    pub st_dwell_s: f32,
    pub st_noise_hi: f32,
    pub st_noise_mult: f32,
}

const CFG_FIELDS: &[&str] = &[
    "horizon_s",
    "lead_min_ms",
    "lead_max_ms",
    "lead_speed_ref",
    "v8_r",
    "v8_q0",
    "v8_kf_scale",
    "one_euro_min_cutoff",
    "one_euro_beta",
    "one_euro_d_cutoff",
    "ab_alpha",
    "ab_beta",
    "ca_q",
    "ca_r",
    "ca_accel_gain",
    "damp_pos_alpha",
    "damp_vel_alpha",
    "damp_k",
    "damp_tau",
    "angle_ema_alpha",
    "angle_omega_alpha",
    "abg_alpha",
    "abg_beta",
    "abg_gamma",
    "abg_accel_gain",
    "wls_tau",
    "wls_window",
    "wls_near_alpha",
    "wls_near_beta",
    "wls_blend0",
    "wls_blend1",
    "wls_accel_gain",
    "wls_acc_window",
    "st_tau_min",
    "st_tau_max",
    "st_win_min",
    "st_win_max",
    "st_sigma_init",
    "st_sigma_min",
    "st_sigma_max",
    "st_sigma_tau",
    "st_act_tau",
    "st_act_lo",
    "st_act_hi",
    "st_hyst",
    "st_act_window",
    "st_dwell_s",
    "st_noise_hi",
    "st_noise_mult",
];

impl PredictCfg {
    /// Parameter defaults for `kind`.
    ///
    /// V8 values reproduce the reference constants (`R=0.5`, `Q0=2e6`,
    /// `kf_scale=12`, lead `80..220 ms` at `15 px/s`). New algorithms use
    /// smoother defaults with a shorter `45..80 ms` lead range.
    pub fn for_kind(kind: AlgKind) -> PredictCfg {
        let mut cfg = PredictCfg {
            kind,
            horizon_s: 0.4,
            lead_min_ms: 45.0,
            lead_max_ms: 80.0,
            lead_speed_ref: 15.0,
            v8_r: 0.5,
            v8_q0: 2.0e6,
            v8_kf_scale: 12.0,
            one_euro_min_cutoff: 1.0,
            one_euro_beta: 0.1,
            one_euro_d_cutoff: 1.0,
            ab_alpha: 0.5,
            ab_beta: 0.1,
            ca_q: 200.0,
            ca_r: 0.5,
            ca_accel_gain: 0.6,
            damp_pos_alpha: 0.5,
            damp_vel_alpha: 0.25,
            damp_k: 0.12,
            damp_tau: 0.008,
            angle_ema_alpha: 0.45,
            angle_omega_alpha: 0.35,
            abg_alpha: 0.55,
            abg_beta: 0.27,
            abg_gamma: 0.006,
            abg_accel_gain: 0.5,
            wls_tau: 0.04,
            wls_window: 0.15,
            wls_near_alpha: 0.5,
            wls_near_beta: 0.27,
            wls_blend0: 0.0,
            wls_blend1: 0.08,
            wls_accel_gain: 0.0,
            wls_acc_window: 0.35,
            st_tau_min: 0.032,
            st_tau_max: 0.10,
            st_win_min: 0.06,
            st_win_max: 0.32,
            st_sigma_init: 1.0,
            st_sigma_min: 0.05,
            st_sigma_max: 10.0,
            st_sigma_tau: 0.15,
            st_act_tau: 2.5,
            st_act_lo: 210.0,
            st_act_hi: 380.0,
            st_hyst: 0.25,
            st_act_window: 0.35,
            st_dwell_s: 0.08,
            st_noise_hi: 2.0,
            st_noise_mult: 1.4,
        };
        if kind == AlgKind::V8 {
            cfg.lead_min_ms = 80.0;
            cfg.lead_max_ms = 220.0;
            cfg.lead_speed_ref = 15.0;
        }
        cfg
    }

    /// Get a named float field by TOML key (used by the hand-written emitter).
    fn field(&self, name: &str) -> Option<f32> {
        Some(match name {
            "horizon_s" => self.horizon_s,
            "lead_min_ms" => self.lead_min_ms,
            "lead_max_ms" => self.lead_max_ms,
            "lead_speed_ref" => self.lead_speed_ref,
            "v8_r" => self.v8_r,
            "v8_q0" => self.v8_q0,
            "v8_kf_scale" => self.v8_kf_scale,
            "one_euro_min_cutoff" => self.one_euro_min_cutoff,
            "one_euro_beta" => self.one_euro_beta,
            "one_euro_d_cutoff" => self.one_euro_d_cutoff,
            "ab_alpha" => self.ab_alpha,
            "ab_beta" => self.ab_beta,
            "ca_q" => self.ca_q,
            "ca_r" => self.ca_r,
            "ca_accel_gain" => self.ca_accel_gain,
            "damp_pos_alpha" => self.damp_pos_alpha,
            "damp_vel_alpha" => self.damp_vel_alpha,
            "damp_k" => self.damp_k,
            "damp_tau" => self.damp_tau,
            "angle_ema_alpha" => self.angle_ema_alpha,
            "angle_omega_alpha" => self.angle_omega_alpha,
            "abg_alpha" => self.abg_alpha,
            "abg_beta" => self.abg_beta,
            "abg_gamma" => self.abg_gamma,
            "abg_accel_gain" => self.abg_accel_gain,
            "wls_tau" => self.wls_tau,
            "wls_window" => self.wls_window,
            "wls_near_alpha" => self.wls_near_alpha,
            "wls_near_beta" => self.wls_near_beta,
            "wls_blend0" => self.wls_blend0,
            "wls_blend1" => self.wls_blend1,
            "wls_accel_gain" => self.wls_accel_gain,
            "wls_acc_window" => self.wls_acc_window,
            "st_tau_min" => self.st_tau_min,
            "st_tau_max" => self.st_tau_max,
            "st_win_min" => self.st_win_min,
            "st_win_max" => self.st_win_max,
            "st_sigma_init" => self.st_sigma_init,
            "st_sigma_min" => self.st_sigma_min,
            "st_sigma_max" => self.st_sigma_max,
            "st_sigma_tau" => self.st_sigma_tau,
            "st_act_tau" => self.st_act_tau,
            "st_act_lo" => self.st_act_lo,
            "st_act_hi" => self.st_act_hi,
            "st_hyst" => self.st_hyst,
            "st_act_window" => self.st_act_window,
            "st_dwell_s" => self.st_dwell_s,
            "st_noise_hi" => self.st_noise_hi,
            "st_noise_mult" => self.st_noise_mult,
            _ => return None,
        })
    }

    fn set_field(&mut self, name: &str, value: f32) -> bool {
        match name {
            "horizon_s" => self.horizon_s = value,
            "lead_min_ms" => self.lead_min_ms = value,
            "lead_max_ms" => self.lead_max_ms = value,
            "lead_speed_ref" => self.lead_speed_ref = value,
            "v8_r" => self.v8_r = value,
            "v8_q0" => self.v8_q0 = value,
            "v8_kf_scale" => self.v8_kf_scale = value,
            "one_euro_min_cutoff" => self.one_euro_min_cutoff = value,
            "one_euro_beta" => self.one_euro_beta = value,
            "one_euro_d_cutoff" => self.one_euro_d_cutoff = value,
            "ab_alpha" => self.ab_alpha = value,
            "ab_beta" => self.ab_beta = value,
            "ca_q" => self.ca_q = value,
            "ca_r" => self.ca_r = value,
            "ca_accel_gain" => self.ca_accel_gain = value,
            "damp_pos_alpha" => self.damp_pos_alpha = value,
            "damp_vel_alpha" => self.damp_vel_alpha = value,
            "damp_k" => self.damp_k = value,
            "damp_tau" => self.damp_tau = value,
            "angle_ema_alpha" => self.angle_ema_alpha = value,
            "angle_omega_alpha" => self.angle_omega_alpha = value,
            "abg_alpha" => self.abg_alpha = value,
            "abg_beta" => self.abg_beta = value,
            "abg_gamma" => self.abg_gamma = value,
            "abg_accel_gain" => self.abg_accel_gain = value,
            "wls_tau" => self.wls_tau = value,
            "wls_window" => self.wls_window = value,
            "wls_near_alpha" => self.wls_near_alpha = value,
            "wls_near_beta" => self.wls_near_beta = value,
            "wls_blend0" => self.wls_blend0 = value,
            "wls_blend1" => self.wls_blend1 = value,
            "wls_accel_gain" => self.wls_accel_gain = value,
            "wls_acc_window" => self.wls_acc_window = value,
            "st_tau_min" => self.st_tau_min = value,
            "st_tau_max" => self.st_tau_max = value,
            "st_win_min" => self.st_win_min = value,
            "st_win_max" => self.st_win_max = value,
            "st_sigma_init" => self.st_sigma_init = value,
            "st_sigma_min" => self.st_sigma_min = value,
            "st_sigma_max" => self.st_sigma_max = value,
            "st_sigma_tau" => self.st_sigma_tau = value,
            "st_act_tau" => self.st_act_tau = value,
            "st_act_lo" => self.st_act_lo = value,
            "st_act_hi" => self.st_act_hi = value,
            "st_hyst" => self.st_hyst = value,
            "st_act_window" => self.st_act_window = value,
            "st_dwell_s" => self.st_dwell_s = value,
            "st_noise_hi" => self.st_noise_hi = value,
            "st_noise_mult" => self.st_noise_mult = value,
            _ => return false,
        }
        true
    }
}

impl Default for PredictCfg {
    /// Default configuration is the bit-exact V8 port.
    fn default() -> PredictCfg {
        PredictCfg::for_kind(AlgKind::V8)
    }
}

/// Deterministic per-preset configuration table.
///
/// Presets: `default`, `fast`, `balanced`, `quality`, `fortress` (the four
/// overrides named by the spec plus the canonical `default`). Every preset
/// carries one [`PredictCfg`] per algorithm; [`PresetTable::default`] fills all
/// cells with [`PredictCfg::for_kind`].
#[derive(Clone, Debug, PartialEq)]
pub struct PresetTable {
    /// preset name -> algorithm -> config
    table: BTreeMap<String, BTreeMap<AlgKind, PredictCfg>>,
}

/// Canonical preset names in report order.
pub const PRESET_NAMES: [&str; 5] = ["default", "fast", "balanced", "quality", "fortress"];

impl Default for PresetTable {
    fn default() -> PresetTable {
        let mut table = PresetTable {
            table: BTreeMap::new(),
        };
        for preset in PRESET_NAMES {
            for kind in AlgKind::all() {
                table.set(preset, kind, PredictCfg::for_kind(kind));
            }
        }
        table
    }
}

impl PresetTable {
    /// Preset names in canonical order.
    pub fn presets(&self) -> Vec<String> {
        let mut names: Vec<String> = self.table.keys().cloned().collect();
        // Keep the canonical order first, then any extra names alphabetically.
        let mut ordered: Vec<String> = PRESET_NAMES
            .iter()
            .filter(|p| self.table.contains_key(**p))
            .map(|p| (*p).to_string())
            .collect();
        names.retain(|n| !ordered.iter().any(|o| o == n));
        ordered.extend(names);
        ordered
    }

    /// All algorithm kinds in canonical order.
    pub fn kinds(&self) -> Vec<AlgKind> {
        AlgKind::all()
    }

    /// Look up one config.
    pub fn get(&self, preset: &str, kind: AlgKind) -> Option<&PredictCfg> {
        self.table.get(preset).and_then(|m| m.get(&kind))
    }

    /// Insert or replace one config. `cfg.kind` is forced to `kind`.
    pub fn set(&mut self, preset: &str, kind: AlgKind, mut cfg: PredictCfg) {
        cfg.kind = kind;
        self.table
            .entry(preset.to_string())
            .or_default()
            .insert(kind, cfg);
    }

    /// Emit the table as deterministic TOML.
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        out.push_str("# aim-predict preset table v1\n");
        // Emit presets in a strict deterministic order: canonical names first
        // if present, remaining names alphabetically; within each preset
        // algorithms sorted by canonical name.
        let mut preset_names: Vec<&String> = Vec::new();
        for p in PRESET_NAMES {
            if let Some((name, _)) = self.table.get_key_value(p) {
                preset_names.push(name);
            }
        }
        let mut extra: Vec<&String> = self
            .table
            .keys()
            .filter(|n| !PRESET_NAMES.contains(&n.as_str()))
            .collect();
        extra.sort();
        preset_names.extend(extra);

        for preset in preset_names {
            let Some(kinds) = self.table.get(preset) else {
                continue;
            };
            let mut sorted: Vec<(&AlgKind, &PredictCfg)> = kinds.iter().collect();
            sorted.sort_by_key(|(k, _)| k.as_str());
            for (kind, cfg) in sorted {
                let _ = writeln!(out, "[{}.{}]", preset, kind.as_str());
                let _ = writeln!(out, "kind = \"{}\"", kind.as_str());
                let mut keys: Vec<&str> = CFG_FIELDS.to_vec();
                keys.sort_unstable();
                for key in keys {
                    if let Some(v) = cfg.field(key) {
                        let _ = writeln!(out, "{key} = {}", fmt_f32(v));
                    }
                }
            }
        }
        out
    }

    /// Parse TOML emitted by [`PresetTable::to_toml`] (std-only parser).
    pub fn from_toml(text: &str) -> Result<PresetTable, String> {
        let mut table = PresetTable {
            table: BTreeMap::new(),
        };
        // Current section: (preset, kind, saw_kind_key)
        let mut current: Option<(String, AlgKind, PredictCfg, bool)> = None;

        fn flush(
            table: &mut PresetTable,
            cur: &mut Option<(String, AlgKind, PredictCfg, bool)>,
        ) -> Result<(), String> {
            if let Some((preset, kind, cfg, saw_kind)) = cur.take() {
                if saw_kind && cfg.kind != kind {
                    return Err(format!(
                        "section [{preset}.{}] has mismatched kind = \"{}\"",
                        kind.as_str(),
                        cfg.kind.as_str()
                    ));
                }
                let mut cfg = cfg;
                cfg.kind = kind;
                table.set(&preset, kind, cfg);
            }
            Ok(())
        }

        for (lineno, raw) in text.lines().enumerate() {
            let line_no = lineno + 1;
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                let Some(inner) = rest.strip_suffix(']') else {
                    return Err(format!("line {line_no}: unterminated section header"));
                };
                flush(&mut table, &mut current)?;
                let section = inner.trim();
                let Some((preset_raw, kind_raw)) = section.rsplit_once('.') else {
                    return Err(format!("line {line_no}: section must be [<preset>.<kind>]"));
                };
                let preset = unquote(preset_raw.trim()).to_string();
                let kind_str = unquote(kind_raw.trim());
                let kind = AlgKind::from_canonical(kind_str).or_else(|_| {
                    AlgKind::parse(kind_str).ok_or_else(|| {
                        format!("line {line_no}: unknown algorithm kind: {kind_str}")
                    })
                })?;
                if preset.is_empty() {
                    return Err(format!("line {line_no}: empty preset name"));
                }
                current = Some((preset, kind, PredictCfg::for_kind(kind), false));
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(format!("line {line_no}: expected key = value"));
            };
            let Some((_, kind, cfg, saw_kind)) = current.as_mut() else {
                return Err(format!("line {line_no}: key outside of a section"));
            };
            let key = key.trim();
            let value = value.trim();
            if key == "kind" {
                let val = unquote(value);
                let parsed = AlgKind::from_canonical(val).or_else(|_| {
                    AlgKind::parse(val)
                        .ok_or_else(|| format!("line {line_no}: unknown algorithm kind: {val}"))
                })?;
                if parsed != *kind {
                    return Err(format!(
                        "line {line_no}: kind = \"{val}\" does not match section kind {}",
                        kind.as_str()
                    ));
                }
                *saw_kind = true;
                continue;
            }
            if !CFG_FIELDS.contains(&key) {
                return Err(format!("line {line_no}: unknown key `{key}`"));
            }
            let v: f32 = value
                .replace('_', "")
                .parse()
                .map_err(|_| format!("line {line_no}: invalid float for `{key}`: {value}"))?;
            if !v.is_finite() {
                return Err(format!("line {line_no}: non-finite value for `{key}`"));
            }
            if !cfg.set_field(key, v) {
                return Err(format!("line {line_no}: unknown key `{key}`"));
            }
        }
        flush(&mut table, &mut current)?;
        Ok(table)
    }
}

fn strip_comment(line: &str) -> &str {
    // The emitted format never puts '#' inside quotes (only `kind = "..."`),
    // so a simple split is sufficient and documented.
    match line.find('#') {
        Some(i) => &line[..i],
        None => line,
    }
}

fn unquote(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Format an `f32` deterministically with 9 fractional mantissa digits.
/// Scientific notation with 10 significant digits round-trips every finite f32.
fn fmt_f32(v: f32) -> String {
    if v.is_finite() {
        let v = if v == 0.0 { 0.0 } else { v }; // canonicalise -0.0
        format!("{v:.9e}")
    } else {
        "0.000000000e0".to_string()
    }
}

/// Check that serialized float text round-trips its own parse.
pub fn float_roundtrip_ok(v: f32) -> bool {
    v.is_finite() && fmt_f32(v).parse::<f32>() == Ok(v)
}
