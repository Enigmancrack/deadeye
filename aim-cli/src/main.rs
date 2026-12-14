//! aim-cli — `aim` binary: HEADPOSE FORTRESS v8.0 Rust port (wave 1).

#![forbid(unsafe_code)]

mod args;
mod clock;
mod engine;
mod hudwire;
mod pipeline;
mod probe;
mod replay;
mod selftest;
mod status;

use clap::Parser;

use crate::args::{Cli, Command};

fn main() {
    let code = run(&Cli::parse());
    if code != 0 {
        std::process::exit(code);
    }
}

fn run(cli: &Cli) -> i32 {
    if let Some(cmd) = &cli.command {
        return match cmd {
            Command::Replay { fixture, json } => replay::run_replay(fixture, *json),
            Command::BenchReplay { frames } => replay::run_bench(*frames),
        };
    }
    let preset = args::resolve_preset(cli);
    let cfg = args::build_cfg(cli, preset);
    if cfg.cap_w == 0 || cfg.cap_h == 0 {
        eprintln!("[aim] invalid capture size {}x{}", cfg.cap_w, cfg.cap_h);
        return 2;
    }
    if !cli.duration.is_finite() || cli.duration < 0.0 {
        eprintln!("[aim] invalid --duration {}", cli.duration);
        return 2;
    }

    if cli.probe {
        return probe::run(&cfg);
    }

    println!(
        "[diag] aim-rs {} — {} (MediaPipe wrapper {})",
        env!("CARGO_PKG_VERSION"),
        aim_hud::HUD_TITLE,
        aim_mp::VERIFIED_MEDIAPIPE_VERSION
    );
    println!(
        "[diag] preset={}  proc={}x{}  cap={}x{}",
        preset.name(),
        cfg.proc_w,
        cfg.proc_h,
        cfg.cap_w,
        cfg.cap_h
    );

    if cli.selftest {
        let model = match aim_mp::find_model() {
            Ok(p) => p,
            Err(_) => {
                println!("[selftest] FAIL: chybí face_landmarker.task");
                return 1;
            }
        };
        return selftest::run(&cfg, &model, cli.duration, cli.headless);
    }

    let model = match aim_mp::find_model() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[aim] model: {e}");
            return 2;
        }
    };
    pipeline::run(
        cfg,
        model,
        cli.headless,
        cli.duration,
        cli.log,
        cli.enroll.clone(),
    )
}
