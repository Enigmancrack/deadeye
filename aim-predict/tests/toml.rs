//! Preset table, TOML emit/parse round-trip, and determinism tests.

use aim_predict::config::float_roundtrip_ok;
use aim_predict::{AlgKind, PredictCfg, PresetTable};

#[test]
fn default_table_contains_spec_presets_and_all_kinds() {
    let table = PresetTable::default();
    let presets = table.presets();
    for name in ["default", "fast", "balanced", "quality", "fortress"] {
        assert!(presets.contains(&name.to_string()), "missing preset {name}");
    }
    let kinds = table.kinds();
    assert_eq!(kinds, AlgKind::all());
    assert_eq!(kinds.len(), 9);
    for preset in &presets {
        for kind in &kinds {
            let cfg = table
                .get(preset, *kind)
                .unwrap_or_else(|| panic!("missing {preset}/{kind:?}"));
            assert_eq!(cfg.kind, *kind);
        }
    }
    assert!(table.get("does-not-exist", AlgKind::V8).is_none());
}

#[test]
fn to_toml_is_byte_deterministic() {
    let table = PresetTable::default();
    let a = table.to_toml();
    let b = table.to_toml();
    assert_eq!(a.as_bytes(), b.as_bytes());
    // Rebuild a fresh table and emit: also byte-identical.
    let c = PresetTable::default().to_toml();
    assert_eq!(a, c);
    assert!(a.starts_with("# aim-predict preset table v1\n"));
    assert!(a.contains("[default.V8]"));
    assert!(a.contains("kind = \"V8\""));
}

#[test]
fn toml_roundtrip_is_lossless_and_byte_identical() {
    let mut table = PresetTable::default();
    // Mutate a few values through set() so round-trip exercises non-defaults.
    let mut cfg = PredictCfg::for_kind(AlgKind::OneEuro);
    cfg.one_euro_min_cutoff = 1.234_567_9;
    cfg.one_euro_beta = 0.000_123_456_7;
    cfg.horizon_s = 0.42;
    table.set("fast", AlgKind::OneEuro, cfg);
    let mut cfg2 = PredictCfg::for_kind(AlgKind::ConstAccel);
    cfg2.ca_q = 1234.5678;
    cfg2.ca_accel_gain = 0.0;
    table.set("fortress", AlgKind::ConstAccel, cfg2);

    let text = table.to_toml();
    let parsed = PresetTable::from_toml(&text).expect("own TOML must parse");
    assert_eq!(parsed, table, "parsed table differs from original");
    let text2 = parsed.to_toml();
    assert_eq!(text, text2, "re-emitted TOML differs byte-wise");
    assert_eq!(parsed.presets(), table.presets());
    assert_eq!(parsed.kinds(), table.kinds());
    for preset in table.presets() {
        for kind in table.kinds() {
            assert_eq!(table.get(&preset, kind), parsed.get(&preset, kind));
        }
    }
    let got = parsed.get("fast", AlgKind::OneEuro).unwrap();
    assert_eq!(got.one_euro_min_cutoff, 1.234_567_9);
    assert_eq!(got.one_euro_beta, 0.000_123_456_7);
    assert_eq!(got.horizon_s, 0.42);
    let got2 = parsed.get("fortress", AlgKind::ConstAccel).unwrap();
    assert_eq!(got2.ca_q, 1234.5678);
    assert_eq!(got2.ca_accel_gain, 0.0);
}

#[test]
fn floats_roundtrip_through_formatter() {
    for v in [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5,
        0.4,
        1.0 / 3.0,
        2.0e6,
        1.0e-20,
        3.402_823_5e38,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        123_456.79,
    ] {
        assert!(float_roundtrip_ok(v), "float does not roundtrip: {v:e}");
    }
}

#[test]
fn parser_accepts_partial_sections_and_rejects_garbage() {
    let text = "\
# comment
[default.OneEuro]
kind = \"OneEuro\"
one_euro_beta = 0.01
";
    let table = PresetTable::from_toml(text).unwrap();
    let cfg = table.get("default", AlgKind::OneEuro).unwrap();
    assert_eq!(cfg.one_euro_beta, 0.01);
    assert_eq!(cfg.one_euro_min_cutoff, 1.0); // filled from for_kind default

    assert!(PresetTable::from_toml("[").is_err());
    assert!(PresetTable::from_toml("[default]\n").is_err());
    assert!(PresetTable::from_toml("[default.Bogus]\n").is_err());
    assert!(PresetTable::from_toml("[default.V8]\nunknown = 1\n").is_err());
    assert!(PresetTable::from_toml("[default.V8]\nkind = \"OneEuro\"\n").is_err());
    assert!(PresetTable::from_toml("[default.V8]\nv8_r = nan\n").is_err());
    assert!(PresetTable::from_toml("[default.V8]\nv8_r = 0.5\n").is_ok());
}

#[test]
fn set_forces_kind_and_handles_new_presets() {
    let mut table = PresetTable::default();
    let mut cfg = PredictCfg::for_kind(AlgKind::V8);
    cfg.kind = AlgKind::OneEuro; // wrong on purpose
    table.set("custom", AlgKind::DampedVelocity, cfg);
    let got = table.get("custom", AlgKind::DampedVelocity).unwrap();
    assert_eq!(got.kind, AlgKind::DampedVelocity);
    assert!(table.presets().contains(&"custom".to_string()));
    // Custom preset survives emit/parse.
    let parsed = PresetTable::from_toml(&table.to_toml()).unwrap();
    assert!(parsed.get("custom", AlgKind::DampedVelocity).is_some());
}
