//! `Preset` — the v8 `PRESETS` table (lines 51-76) plus the `PRESET_ALIASES` parser.

use std::fmt;
use std::str::FromStr;

/// One row of the v8 `PRESETS` dict: resolution, face budget and the 15 feature flags.
///
/// The flags are named exactly like the `Cfg` fields they overwrite, so
/// [`crate::Cfg::apply_preset`] is a plain field copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresetParams {
    /// Processing width fed to MediaPipe.
    pub proc_w: u32,
    /// Processing height fed to MediaPipe.
    pub proc_h: u32,
    /// Faces requested from the model.
    pub num_faces: u32,
    /// Faces the tracker keeps alive.
    pub max_tracks: u32,
    /// Feed blendshapes (expression, gaze, blink, yawn inputs).
    pub use_blendshapes: bool,
    /// Texture/detail liveness.
    pub use_texture: bool,
    /// Screen-quad detector.
    pub use_screen: bool,
    /// Expression classifier.
    pub use_expression: bool,
    /// Yawn detector.
    pub use_yawn: bool,
    /// Focus tracker.
    pub use_focus: bool,
    /// Remote photoplethysmography.
    pub use_rppg: bool,
    /// Moire detector.
    pub use_moire: bool,
    /// Micro-tremor detector.
    pub use_micro: bool,
    /// Gaze tracking.
    pub use_gaze: bool,
    /// Depth consistency.
    pub use_depth: bool,
    /// Boundary sharpness.
    pub use_boundary: bool,
    /// 3-D mesh overlay.
    pub use_mesh: bool,
    /// ArcFace identity embedding.
    pub use_arcface: bool,
    /// Neural PAD (MiniFASNet).
    pub use_neural_pad: bool,
}

/// `PRESETS["FAST"]` (v8 lines 52-57).
pub const PRESET_FAST: PresetParams = PresetParams {
    proc_w: 256,
    proc_h: 192,
    num_faces: 1,
    max_tracks: 1,
    use_blendshapes: false,
    use_texture: false,
    use_screen: false,
    use_expression: false,
    use_yawn: false,
    use_focus: false,
    use_rppg: false,
    use_moire: false,
    use_micro: true,
    use_gaze: false,
    use_depth: false,
    use_boundary: false,
    use_mesh: false,
    use_arcface: false,
    use_neural_pad: false,
};

/// `PRESETS["BALANCED"]` (v8 lines 58-63).
pub const PRESET_BALANCED: PresetParams = PresetParams {
    proc_w: 320,
    proc_h: 240,
    num_faces: 3,
    max_tracks: 3,
    use_blendshapes: true,
    use_texture: true,
    use_screen: true,
    use_expression: true,
    use_yawn: true,
    use_focus: true,
    use_rppg: false,
    use_moire: false,
    use_micro: true,
    use_gaze: false,
    use_depth: false,
    use_boundary: false,
    use_mesh: true,
    use_arcface: true,
    use_neural_pad: true,
};

/// `PRESETS["QUALITY"]` (v8 lines 64-69).
pub const PRESET_QUALITY: PresetParams = PresetParams {
    proc_w: 320,
    proc_h: 240,
    num_faces: 4,
    max_tracks: 4,
    use_blendshapes: true,
    use_texture: true,
    use_screen: true,
    use_expression: true,
    use_yawn: true,
    use_focus: true,
    use_rppg: true,
    use_moire: true,
    use_micro: true,
    use_gaze: true,
    use_depth: true,
    use_boundary: true,
    use_mesh: true,
    use_arcface: true,
    use_neural_pad: true,
};

/// `PRESETS["FORTRESS"]` (v8 lines 70-75).
pub const PRESET_FORTRESS: PresetParams = PresetParams {
    proc_w: 320,
    proc_h: 240,
    num_faces: 5,
    max_tracks: 5,
    use_blendshapes: true,
    use_texture: true,
    use_screen: true,
    use_expression: true,
    use_yawn: true,
    use_focus: true,
    use_rppg: true,
    use_moire: true,
    use_micro: true,
    use_gaze: true,
    use_depth: true,
    use_boundary: true,
    use_mesh: true,
    use_arcface: true,
    use_neural_pad: true,
};

/// The v8 preset table, indexed by [`Preset`] discriminant order.
pub const PRESETS: [PresetParams; 4] = [
    PRESET_FAST,
    PRESET_BALANCED,
    PRESET_QUALITY,
    PRESET_FORTRESS,
];

/// `PRESET_ALIASES` (v8 lines 1216-1217) — lookup is done on a lowercased string.
pub const PRESET_ALIASES: [(&str, Preset); 7] = [
    ("fast", Preset::Fast),
    ("bal", Preset::Balanced),
    ("balanced", Preset::Balanced),
    ("qual", Preset::Quality),
    ("quality", Preset::Quality),
    ("fort", Preset::Fortress),
    ("fortress", Preset::Fortress),
];

/// Runtime preset — the four v8 quality tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Preset {
    /// Fastest tier: 256x192, one face, only micro-tremor.
    Fast,
    /// Middle tier: 320x240, three faces, texture/screen/expression/yawn/focus/mesh/identity.
    Balanced,
    /// High tier: 320x240, four faces, every feature enabled.
    Quality,
    /// Top tier: 320x240, five faces, every feature enabled (v8 default).
    Fortress,
}

impl Preset {
    /// Every preset, in v8 table order.
    pub const ALL: [Preset; 4] = [
        Preset::Fast,
        Preset::Balanced,
        Preset::Quality,
        Preset::Fortress,
    ];

    /// Canonical uppercase name as printed by v8 (`FAST`, `BALANCED`, `QUALITY`, `FORTRESS`).
    pub const fn name(self) -> &'static str {
        match self {
            Preset::Fast => "FAST",
            Preset::Balanced => "BALANCED",
            Preset::Quality => "QUALITY",
            Preset::Fortress => "FORTRESS",
        }
    }

    /// Position in the table, 0..=3 (also the HUD hotkey digit minus one).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Hotkey digit that switches to this preset (v8 line 1621: `1..4`).
    pub const fn hotkey(self) -> char {
        match self {
            Preset::Fast => '1',
            Preset::Balanced => '2',
            Preset::Quality => '3',
            Preset::Fortress => '4',
        }
    }

    /// Reverse of [`Preset::hotkey`].
    pub const fn from_hotkey(key: char) -> Option<Self> {
        match key {
            '1' => Some(Preset::Fast),
            '2' => Some(Preset::Balanced),
            '3' => Some(Preset::Quality),
            '4' => Some(Preset::Fortress),
            _ => None,
        }
    }

    /// The preset row (resolution, face budget, flags).
    pub const fn params(self) -> PresetParams {
        match self {
            Preset::Fast => PRESET_FAST,
            Preset::Balanced => PRESET_BALANCED,
            Preset::Quality => PRESET_QUALITY,
            Preset::Fortress => PRESET_FORTRESS,
        }
    }

    /// v8 `PRESET_ALIASES` parse, case-insensitive (`fast|bal|balanced|qual|quality|fort|fortress`).
    pub fn parse(name: &str) -> Option<Self> {
        let lower = name.trim().to_ascii_lowercase();
        PRESET_ALIASES
            .iter()
            .find(|(alias, _)| *alias == lower)
            .map(|(_, preset)| *preset)
    }
}

impl Default for Preset {
    /// v8 defaults to FORTRESS (`AIM_START_PRESET=fort`).
    fn default() -> Self {
        Preset::Fortress
    }
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Returned by [`Preset::from_str`] for an unknown preset name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsePresetError;

impl fmt::Display for ParsePresetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown preset (expected fast|bal|balanced|qual|quality|fort|fortress)")
    }
}

impl std::error::Error for ParsePresetError {}

impl FromStr for Preset {
    type Err = ParsePresetError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Preset::parse(s).ok_or(ParsePresetError)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_cover_v8_table() {
        for (alias, preset) in PRESET_ALIASES {
            assert_eq!(Preset::parse(alias), Some(preset), "alias {alias}");
            assert_eq!(
                Preset::parse(&alias.to_ascii_uppercase()),
                Some(preset),
                "uppercase alias {alias}"
            );
        }
        assert_eq!(Preset::parse("fort"), Some(Preset::Fortress));
        assert_eq!(Preset::parse("bogus"), None);
        assert_eq!("qual".parse::<Preset>(), Ok(Preset::Quality));
        assert!("".parse::<Preset>().is_err());
    }

    #[test]
    fn hotkeys_roundtrip() {
        for preset in Preset::ALL {
            assert_eq!(Preset::from_hotkey(preset.hotkey()), Some(preset));
            assert_eq!(PRESETS[preset.index()], preset.params());
        }
        assert_eq!(Preset::from_hotkey('0'), None);
        assert_eq!(Preset::from_hotkey('5'), None);
    }
}
