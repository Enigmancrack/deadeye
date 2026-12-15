//! clap CLI definition and preset resolution (v8-compatible flag names).

use std::path::PathBuf;

use aim_core::{Cfg, Preset};
use clap::{Parser, Subcommand};

/// aim-rs — HEADPOSE FORTRESS v8.0 port
#[derive(Debug, Parser)]
#[command(
    name = "deadeye",
    version,
    about,
    long_about = None,
    subcommand_precedence_over_arg = true
)]
pub struct Cli {
    /// Start preset: fast | bal | qual | fort (or full FAST/BALANCED/QUALITY/FORTRESS)
    #[arg(value_name = "PRESET")]
    pub preset_pos: Option<String>,

    /// Optional non-camera subcommand
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Explicit start preset (overrides the positional preset)
    #[arg(long, value_name = "PRESET")]
    pub preset: Option<String>,

    /// V4L2 camera index
    #[arg(long, value_name = "IDX", default_value_t = 0)]
    pub camera: u32,

    /// Capture width
    #[arg(long, value_name = "PX", default_value_t = 640)]
    pub width: u32,

    /// Capture height
    #[arg(long, value_name = "PX", default_value_t = 480)]
    pub height: u32,

    /// Run without opening a HUD window (terminal status line only)
    #[arg(long)]
    pub headless: bool,

    /// Stop cleanly after N seconds (0 = run until quit)
    #[arg(long, value_name = "SECS", default_value_t = 0.0)]
    pub duration: f64,

    /// Write CSV telemetry to ./logs/log_YYYYMMDD_HHMMSS.csv (or AIM_AUTOLOG=1)
    #[arg(long)]
    pub log: bool,

    /// Enroll the first track under LABEL (v8 `N` key equivalent)
    #[arg(long, value_name = "LABEL")]
    pub enroll: Option<String>,

    /// Print environment / model / camera diagnostics and exit
    #[arg(long)]
    pub probe: bool,

    /// Run the synthetic-face selftest (timed when --duration > 0)
    #[arg(long)]
    pub selftest: bool,
}

/// Deterministic non-camera subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run one fixture frame through resize -> detect -> track -> PAD/ArcFace
    Replay {
        /// Path to a 640x480 BGR gzip fixture (e.g. fixtures/f00.bgr.gz)
        #[arg(value_name = "FIXTURE")]
        fixture: PathBuf,
        /// Print the full state as one JSON object
        #[arg(long)]
        json: bool,
    },
    /// Benchmark the full pipeline on fixture f00 and print latency percentiles
    BenchReplay {
        /// Number of measured frames
        #[arg(long, value_name = "N", default_value_t = 100)]
        frames: usize,
    },
}

/// Resolve the start preset: `--preset` > positional > `AIM_START_PRESET` > fort.
/// Unknown names warn and fall back to FORTRESS (v8 behaviour).
#[must_use]
pub fn resolve_preset(cli: &Cli) -> Preset {
    let raw = cli
        .preset
        .as_deref()
        .or(cli.preset_pos.as_deref())
        .map(str::to_owned)
        .or_else(|| std::env::var("AIM_START_PRESET").ok())
        .unwrap_or_else(|| "fort".to_owned());
    match Preset::parse(&raw) {
        Some(p) => p,
        None => {
            eprintln!("[diag] unknown preset '{raw}' -> FORTRESS");
            Preset::Fortress
        }
    }
}

/// Build the v8 config from CLI overrides.
#[must_use]
pub fn build_cfg(cli: &Cli, preset: Preset) -> Cfg {
    let mut cfg = Cfg::for_preset(preset);
    cfg.camera_idx = cli.camera;
    cfg.cap_w = cli.width;
    cfg.cap_h = cli.height;
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_v8_flags() {
        let cli = Cli::try_parse_from([
            "aim",
            "fast",
            "--camera",
            "2",
            "--width",
            "800",
            "--height",
            "600",
            "--headless",
            "--duration",
            "3",
            "--log",
            "--enroll",
            "alice",
            "--probe",
            "--selftest",
        ])
        .expect("parse");
        assert_eq!(cli.camera, 2);
        assert_eq!((cli.width, cli.height), (800, 600));
        assert!(cli.headless && cli.log && cli.probe && cli.selftest);
        assert_eq!(cli.enroll.as_deref(), Some("alice"));
        assert_eq!(resolve_preset(&cli), Preset::Fast);
        assert!(cli.command.is_none());
    }

    #[test]
    fn explicit_preset_wins() {
        let cli = Cli::try_parse_from(["aim", "fast", "--preset", "quality"]).expect("parse");
        assert_eq!(resolve_preset(&cli), Preset::Quality);
    }

    #[test]
    fn parses_replay_subcommand() {
        let cli =
            Cli::try_parse_from(["aim", "replay", "fixtures/f00.bgr.gz", "--json"]).expect("parse");
        match cli.command {
            Some(Command::Replay { fixture, json }) => {
                assert_eq!(fixture, PathBuf::from("fixtures/f00.bgr.gz"));
                assert!(json);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_bench_replay_subcommand() {
        let cli = Cli::try_parse_from(["aim", "bench-replay", "--frames", "200"]).expect("parse");
        match cli.command {
            Some(Command::BenchReplay { frames }) => assert_eq!(frames, 200),
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
