//! CSV telemetry logger, v8 `CsvLogger` port.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

/// Verbatim v8 CSV header.
pub const HEADER: &str = "t,track_id,identity,trust,pitch,yaw,roll,speed,perclos,expression,focus,blink,yawn,drowsy,pad,hard_pad,reasons,bpm,rppg_q,moire,tremor,pad_live,pad_print,pad_replay";

/// Writes `./logs/log_<stamp>.csv`; toggled with the `L` hotkey.
pub struct CsvLogger {
    dir: PathBuf,
    writer: Option<BufWriter<File>>,
}

impl CsvLogger {
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            writer: None,
        }
    }

    /// True while rows are being written.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.writer.is_some()
    }

    /// Start (or restart) logging. Prints `[log] <path>` like v8.
    pub fn start(&mut self) -> std::io::Result<()> {
        self.stop_if_active();
        fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(format!("log_{}.csv", crate::clock::stamp()));
        let file = File::create(&path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "{HEADER}")?;
        w.flush()?;
        println!("[log] {}", path.display());
        self.writer = Some(w);
        Ok(())
    }

    /// Stop logging and print `[log] stop` if it was active.
    pub fn stop(&mut self) {
        if self.stop_if_active() {
            println!("[log] stop");
        }
    }

    fn stop_if_active(&mut self) -> bool {
        let was = self.writer.take();
        if let Some(mut w) = was {
            let _ = w.flush();
            true
        } else {
            false
        }
    }

    /// Toggle on/off (v8 key `L`).
    pub fn toggle(&mut self) {
        if self.is_active() {
            self.stop();
        } else if let Err(e) = self.start() {
            eprintln!("[log] nelze otevrit: {e}");
        }
    }

    /// Append one pre-formatted CSV row.
    pub fn write_row(&mut self, line: &str) {
        let Some(w) = self.writer.as_mut() else {
            return;
        };
        if writeln!(w, "{line}").is_err() {
            eprintln!("[log] write failed");
        }
    }

    /// Flush buffered rows (called at shutdown).
    pub fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }
}

impl Drop for CsvLogger {
    fn drop(&mut self) {
        self.stop_if_active();
    }
}
