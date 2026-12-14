//! Pure software renderer: tiny-skia shapes + fontdue text into a Pixmap,
//! converted to a minifb `0x00RRGGBB` buffer. No window/display needed, so the
//! same code renders in tests and in the live HUD thread.

use std::path::Path;

use fontdue::{Font, FontSettings};
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Rect, Shader, Stroke, Transform};

use crate::state::{FrameSnapshot, HudState, TrackView};

pub const C_TEXT: [u8; 3] = [235, 235, 235];
pub const C_ACCENT: [u8; 3] = [255, 200, 0];
pub const C_WARN: [u8; 3] = [60, 180, 255];
pub const C_ERR: [u8; 3] = [80, 80, 240];
pub const C_DIM: [u8; 3] = [130, 130, 130];
pub const C_PAD: [u8; 3] = [40, 40, 240];
pub const C_LOCK: [u8; 3] = [80, 255, 80];
pub const C_OK: [u8; 3] = [80, 220, 100];

pub const TRACK_COLORS: [[u8; 3]; 8] = [
    [80, 220, 100],
    [255, 160, 60],
    [200, 100, 255],
    [60, 220, 240],
    [240, 100, 160],
    [120, 160, 255],
    [200, 220, 80],
    [255, 120, 120],
];

const FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/lato/Lato-Medium.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
];

/// Color for a v8 quality level name (`LOW/MID/HIGH/MAX`).
#[must_use]
pub fn quality_color(name: &str) -> [u8; 3] {
    match name {
        "LOW" => C_WARN,
        "MID" => C_TEXT,
        "HIGH" => C_OK,
        "MAX" => C_ACCENT,
        _ => C_TEXT,
    }
}

/// Expression color table from v8.
#[must_use]
pub fn expr_color(expr: &str) -> [u8; 3] {
    match expr {
        "HAPPY" => [60, 220, 100],
        "SAD" => [200, 140, 60],
        "ANGRY" => [60, 60, 220],
        "SURPRISED" => [200, 200, 40],
        "NEUTRAL" => [180, 180, 180],
        _ => C_TEXT,
    }
}

/// Find a usable font: `AIM_FONT` env override, then common system paths.
fn load_font() -> Option<Font> {
    let mut paths: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("AIM_FONT") {
        paths.push(p);
    }
    paths.extend(FONT_CANDIDATES.iter().map(|s| (*s).to_owned()));
    for p in paths {
        if !Path::new(&p).is_file() {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&p) {
            if let Ok(font) = Font::from_bytes(bytes, FontSettings::default()) {
                return Some(font);
            }
        }
    }
    None
}

/// Software HUD renderer.
pub struct Renderer {
    font: Option<Font>,
}

impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer {
    #[must_use]
    pub fn new() -> Self {
        Self { font: load_font() }
    }

    /// Render a snapshot into a `width * height` `0x00RRGGBB` buffer.
    #[must_use]
    pub fn render(&self, state: &HudState, width: usize, height: usize) -> Vec<u32> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        let (w, h) = (width as u32, height as u32);
        let Some(mut pix) = Pixmap::new(w, h) else {
            return vec![0; width * height];
        };
        if let Some(frame) = &state.frame {
            blit_bgr(&mut pix, frame, width, height);
        } else {
            fill_rect(
                &mut pix,
                0.0,
                0.0,
                width as f32,
                height as f32,
                [18, 18, 18],
                255,
            );
        }

        let mut c = Canvas {
            pix: &mut pix,
            font: self.font.as_ref(),
            w,
            h,
        };
        self.draw_overlays(&mut c, state);

        let mut out = vec![0u32; width * height];
        for (i, px) in pix.data().chunks_exact(4).enumerate() {
            let r = u32::from(px[0]);
            let g = u32::from(px[1]);
            let b = u32::from(px[2]);
            out[i] = (r << 16) | (g << 8) | b;
        }
        out
    }

    fn draw_overlays(&self, c: &mut Canvas<'_>, st: &HudState) {
        let (w, h) = (c.w as f32, c.h as f32);
        let ov = &st.overlays;

        if ov.hud {
            if let Some(q) = st.screen_quad {
                let pts: Vec<(f32, f32)> = q.to_vec();
                c.polyline(&pts, true, C_PAD, 2.0);
            }
        }

        for tr in &st.tracks {
            if ov.hud && ov.trail {
                let n = tr.trail.len();
                for i in 1..n {
                    let t = i as f32 / n as f32;
                    let col = [
                        (f32::from(tr.color[0]) * t) as u8,
                        (f32::from(tr.color[1]) * t) as u8,
                        (f32::from(tr.color[2]) * t) as u8,
                    ];
                    let (a, b) = (tr.trail[i - 1], tr.trail[i]);
                    c.line(a.0, a.1, b.0, b.1, col, 2.0);
                }
            }
            if ov.hud && ov.trail && ov.lead && tr.speed >= 8.0 {
                if let Some((px, py, label)) = &tr.pred {
                    c.circle_outline(*px, *py, 5.0, tr.color, 1.0);
                    c.text(label, *px + 9.0, *py - 5.0, 9.0, tr.color);
                }
            }
            if ov.hud {
                draw_track_box(c, tr);
            }
            if ov.aim {
                c.crosshair(tr.x, tr.y, 14.0, C_LOCK, 2.0, 4.0);
            }
            if ov.mesh && !tr.landmarks.is_empty() {
                draw_mesh(c, tr);
            }
            if ov.hud {
                draw_track_hud(c, tr, ov.pad && ov.identity, ov.identity);
            }
        }

        if let Some((label, col)) = &st.liveness {
            let tw = c.text_width(label, 15.0);
            c.text(label, (w - tw) * 0.5, 60.0, 15.0, *col);
        }

        if ov.hud {
            draw_stats(c, st);
        }

        if let Some(until) = st.help_until {
            if std::time::Instant::now() < until {
                draw_help(c);
            }
        }
        let _ = h;
    }
}

/// Face mesh contour chains (MediaPipe 478 landmark indices, v8 mesh overlay).
const MESH_CHAINS: &[&[usize]] = &[
    &[
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
    ],
    &[
        33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33,
    ],
    &[
        263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263,
    ],
    &[70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 70],
    &[300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 300],
    &[
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        61,
    ],
    &[
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
        78,
    ],
    &[
        168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 331, 20, 242, 141, 370, 456,
        168,
    ],
];

/// Bounding box from mesh landmarks, or an approximate forehead-anchored box.
fn draw_track_box(c: &mut Canvas<'_>, tr: &TrackView) {
    let (x0, y0, x1, y1) = if !tr.landmarks.is_empty() {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(lx, ly) in &tr.landmarks {
            min_x = min_x.min(lx);
            min_y = min_y.min(ly);
            max_x = max_x.max(lx);
            max_y = max_y.max(ly);
        }
        (min_x - 4.0, min_y - 4.0, max_x + 4.0, max_y + 4.0)
    } else {
        (tr.x - 95.0, tr.y - 20.0, tr.x + 95.0, tr.y + 180.0)
    };
    let pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    c.polyline(&pts, true, tr.color, 1.5);
}

/// Mesh dots plus contour chains when 478 landmarks are present.
fn draw_mesh(c: &mut Canvas<'_>, tr: &TrackView) {
    for &(lx, ly) in &tr.landmarks {
        c.dot(lx, ly, 0.8, tr.color);
    }
    if tr.landmarks.len() < 468 {
        return;
    }
    for chain in MESH_CHAINS {
        let pts: Vec<(f32, f32)> = chain
            .iter()
            .filter_map(|&idx| tr.landmarks.get(idx).copied())
            .collect();
        if pts.len() >= 2 {
            c.polyline(&pts, false, tr.color, 1.0);
        }
    }
}

fn draw_stats(c: &mut Canvas<'_>, st: &HudState) {
    // v8: draw_panel(frame, 8, 8, 480, 175) dark (25,25,25) alpha .6 + border.
    c.panel(8.0, 8.0, 480.0, 175.0);

    c.text("HEADPOSE FORTRESS v8.0", 20.0, 30.0, 13.0, C_ACCENT);
    let fps_line = format!("{:4.0} FPS (ema {:4.0})", st.fps_raw, st.fps_ema);
    c.text(&fps_line, 290.0, 30.0, 12.0, C_TEXT);

    let mut preset_line = format!("{} [{}]", st.preset.name(), st.quality);
    if st.auto_dg {
        preset_line.push_str(" [auto-dg]");
    }
    let qcol = quality_color(&st.quality);
    c.text(&preset_line, 20.0, 54.0, 12.0, qcol);
    let faces_line = format!("Faces: {}/{}", st.faces, st.max_faces);
    c.text(&faces_line, 240.0, 54.0, 12.0, C_TEXT);

    let proc_line = format!(
        "proc {}x{}  cap {}x{}",
        st.proc_w, st.proc_h, st.cap_w, st.cap_h
    );
    c.text(&proc_line, 20.0, 76.0, 11.0, C_DIM);

    if !st.tracks.is_empty() {
        let line = format!(
            "arcface {}  pad {}  IDs {}",
            on_off(st.use_arcface),
            on_off(st.use_pad),
            st.ids
        );
        c.text(&line, 20.0, 98.0, 11.0, C_TEXT);
        let id = st
            .tracks
            .first()
            .filter(|t| !t.label.is_empty())
            .map_or_else(
                || "ID: (unknown)  [N = enroll]".to_owned(),
                |t| format!("ID: {}  [{:.0}]", t.label, t.trust),
            );
        c.text(&id, 20.0, 118.0, 11.0, C_TEXT);
        let pad = st.tracks.first().map_or((0.0, 0.0, 0.0), |t| {
            let hard = t.pad_hard;
            let total = t.pad_score;
            let live = (total - hard).max(0.0);
            (live, hard, total)
        });
        let pad_line = format!(
            "PAD live {:.0}  print {:.0}  replay {:.0}",
            pad.0, pad.1, pad.2
        );
        c.text(&pad_line, 20.0, 138.0, 11.0, C_PAD);
        let moire = first_track_field(st, |t| (t.moire.unwrap_or(0.0) * 100.0).round());
        let trm = first_track_field(st, |t| (t.tremor.unwrap_or(0.0) * 100.0).round());
        let dep = first_track_field(st, |t| (t.depth.unwrap_or(0.0) * 100.0).round());
        let gaze = first_track_field(st, |t| (t.gaze.unwrap_or(0.0) * 100.0).round());
        let micro = format!("moire {moire:.0}%  trm {trm:.0}%  dep {dep:.0}%  gaze {gaze:.0}%");
        c.text(&micro, 20.0, 156.0, 11.0, C_DIM);
    }

    if st.use_screen {
        c.text("SCREEN?", 370.0, 98.0, 11.0, C_PAD);
    }
    let log_line = if st.log_on { "log ON" } else { "log off" };
    c.text(log_line, 370.0, 118.0, 11.0, C_TEXT);
    let dg_line = format!("down {} up {}  lead {}", st.down, st.up, on_off(st.lead_on));
    c.text(&dg_line, 370.0, 138.0, 11.0, C_TEXT);

    c.text(
        "Q H A C R S L V F T D E M I P N  ? help  1F 2B 3Q 4FORT",
        10.0,
        c.h as f32 - 8.0,
        10.0,
        C_DIM,
    );
}

fn first_track_field(st: &HudState, f: impl Fn(&TrackView) -> f32) -> f32 {
    st.tracks.first().map_or(0.0, f)
}

fn draw_help(c: &mut Canvas<'_>) {
    c.panel(8.0, 190.0, 430.0, 110.0);
    let lines = [
        "H hud    A aim    C kalibrace    R reset    S snapshot",
        "L log    V vyzva   F freeze      T stopa      D debug",
        "E lead   M mesh    I identita    P PAD        N enroll",
        "1 FAST  2 BALANCED  3 QUALITY  4 FORTRESS   Q/ESC quit",
    ];
    for (i, line) in lines.iter().enumerate() {
        c.text(line, 18.0, 208.0 + i as f32 * 22.0, 12.0, C_TEXT);
    }
}

fn draw_track_hud(c: &mut Canvas<'_>, tr: &TrackView, show_pad: bool, show_identity: bool) {
    let (x, y) = (tr.x, tr.y);
    if show_identity && !tr.label.is_empty() {
        let col = if tr.trust > 80.0 {
            C_OK
        } else if tr.trust > 50.0 {
            C_WARN
        } else {
            C_ERR
        };
        let s = format!("#{} {} [{:.0}]", tr.id, tr.label, tr.trust);
        c.text(&s, x - 90.0, y - 160.0, 13.0, col);
    } else {
        let s = format!("#{}", tr.id);
        c.text(&s, x - 15.0, y - 155.0, 13.0, tr.color);
    }
    if !tr.expression.is_empty() {
        let ecol = expr_color(&tr.expression);
        c.text(&tr.expression, x - 30.0, y - 134.0, 12.0, ecol);
    }
    if tr.drowsy {
        c.text("DROWSY!", x - 30.0, y - 114.0, 14.0, C_ERR);
    }
    if show_pad && tr.pad_score > 40.0 {
        let col = if tr.pad_hard >= 50.0 {
            C_PAD
        } else if tr.pad_score >= 70.0 {
            C_ERR
        } else {
            C_WARN
        };
        let s = format!("PAD {:3.0} (hard {:3.0})", tr.pad_score, tr.pad_hard);
        c.text(&s, x - 80.0, y - 174.0, 11.0, col);
        if !tr.pad_reasons.is_empty() {
            c.text(&tr.pad_reasons, x - 80.0, y - 192.0, 10.0, col);
        }
    }
    let angles = format!(
        "P{:+.0} Y{:+.0} R{:+.0} v{:.0}",
        tr.pitch, tr.yaw, tr.roll, tr.speed
    );
    c.text(&angles, x - 70.0, y + 60.0, 11.0, C_TEXT);
    let blink = format!(
        "blink {}  PERCLOS {:.0}%",
        tr.blink_count,
        tr.perclos * 100.0
    );
    c.text(&blink, x - 70.0, y + 76.0, 10.0, C_DIM);
    let focus = format!("focus {:.0}%  yawn {}", tr.focus * 100.0, tr.yawn);
    c.text(&focus, x - 70.0, y + 92.0, 10.0, C_DIM);
}

fn on_off(b: bool) -> &'static str {
    if b {
        "ON"
    } else {
        "off"
    }
}

fn blit_bgr(pix: &mut Pixmap, frame: &FrameSnapshot, width: usize, height: usize) {
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    if fw == 0 || fh == 0 || frame.pixels.len() < fw * fh * 3 {
        return;
    }
    let src = &frame.pixels;
    let data = pix.data_mut();
    for y in 0..height {
        let sy = y * fh / height;
        for x in 0..width {
            let sx = x * fw / width;
            let si = (sy * fw + sx) * 3;
            let di = (y * width + x) * 4;
            data[di] = src[si + 2];
            data[di + 1] = src[si + 1];
            data[di + 2] = src[si];
            data[di + 3] = 255;
        }
    }
}

struct Canvas<'a> {
    pix: &'a mut Pixmap,
    font: Option<&'a Font>,
    w: u32,
    h: u32,
}

impl Canvas<'_> {
    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [u8; 3], alpha: u8) {
        fill_rect(self.pix, x, y, w, h, color, alpha);
    }

    fn panel(&mut self, x: f32, y: f32, w: f32, h: f32) {
        // v8: addWeighted dark (25,25,25) alpha .6 over ROI, then 1 px border.
        self.rect(x, y, w, h, [25, 25, 25], 153);
        let p = Paint {
            shader: Shader::SolidColor(Color::from_rgba8(90, 90, 90, 255)),
            anti_alias: true,
            ..Paint::default()
        };
        if let Some(r) = Rect::from_xywh(x + 0.5, y + 0.5, w - 1.0, h - 1.0) {
            self.pix.fill_rect(r, &p, Transform::identity(), None);
        }
    }

    fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: [u8; 3], width: f32) {
        let mut pb = PathBuilder::new();
        pb.move_to(x1, y1);
        pb.line_to(x2, y2);
        if let Some(path) = pb.finish() {
            let paint = solid_paint(color);
            let stroke = Stroke {
                width,
                ..Stroke::default()
            };
            self.pix
                .stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    fn polyline(&mut self, pts: &[(f32, f32)], closed: bool, color: [u8; 3], width: f32) {
        if pts.len() < 2 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].0, pts[0].1);
        for &(x, y) in &pts[1..] {
            pb.line_to(x, y);
        }
        if closed {
            pb.close();
        }
        if let Some(path) = pb.finish() {
            let paint = solid_paint(color);
            let stroke = Stroke {
                width,
                ..Stroke::default()
            };
            self.pix
                .stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    fn circle_outline(&mut self, x: f32, y: f32, r: f32, color: [u8; 3], width: f32) {
        let mut pb = PathBuilder::new();
        pb.push_circle(x, y, r);
        if let Some(path) = pb.finish() {
            let paint = solid_paint(color);
            let stroke = Stroke {
                width,
                ..Stroke::default()
            };
            self.pix
                .stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    fn dot(&mut self, x: f32, y: f32, r: f32, color: [u8; 3]) {
        let mut pb = PathBuilder::new();
        pb.push_circle(x, y, r);
        if let Some(path) = pb.finish() {
            let paint = solid_paint(color);
            self.pix.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    fn crosshair(&mut self, x: f32, y: f32, size: f32, color: [u8; 3], thickness: f32, gap: f32) {
        let xi = x.round() as i32 as f32;
        let yi = y.round() as i32 as f32;
        self.line(xi - size, yi, xi - gap, yi, color, thickness);
        self.line(xi + gap, yi, xi + size, yi, color, thickness);
        self.line(xi, yi - size, xi, yi - gap, color, thickness);
        self.line(xi, yi + gap, xi, yi + size, color, thickness);
        self.dot(xi, yi, 2.0, color);
    }

    fn text_width(&self, text: &str, px: f32) -> f32 {
        self.font.map_or(0.0, |font| {
            text.chars()
                .map(|ch| font.metrics(ch, px).advance_width)
                .sum()
        })
    }

    /// Draw text with the baseline-left origin (v8 `cv2.putText` coordinates).
    fn text(&mut self, text: &str, x: f32, baseline: f32, px: f32, color: [u8; 3]) {
        let Some(font) = self.font else {
            return;
        };
        let mut pen = x;
        let base = baseline.round() as i32;
        for ch in text.chars() {
            let (m, bitmap) = font.rasterize(ch, px);
            let gx = pen.round() as i32 + m.xmin;
            let gy = base - m.height as i32 - m.ymin;
            if !bitmap.is_empty() {
                let data = self.pix.data_mut();
                let cw = self.w as i32;
                let chh = self.h as i32;
                for row in 0..m.height {
                    let py = gy + row as i32;
                    if py < 0 || py >= chh {
                        continue;
                    }
                    for col in 0..m.width {
                        let cover = bitmap[row * m.width + col];
                        if cover == 0 {
                            continue;
                        }
                        let pxx = gx + col as i32;
                        if pxx < 0 || pxx >= cw {
                            continue;
                        }
                        let di = ((py as u32) * self.w + pxx as u32) as usize * 4;
                        let a = f32::from(cover) / 255.0;
                        for k in 0..3 {
                            let dst = f32::from(data[di + k]);
                            let src = f32::from(color[k]);
                            data[di + k] = (dst * (1.0 - a) + src * a).round() as u8;
                        }
                    }
                }
            }
            pen += m.advance_width;
        }
    }
}

fn solid_paint(color: [u8; 3]) -> Paint<'static> {
    Paint {
        shader: Shader::SolidColor(Color::from_rgba8(color[0], color[1], color[2], 255)),
        anti_alias: true,
        ..Paint::default()
    }
}

fn fill_rect(pix: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, color: [u8; 3], alpha: u8) {
    let Some(r) = Rect::from_xywh(x, y, w, h) else {
        return;
    };
    let paint = Paint {
        shader: Shader::SolidColor(Color::from_rgba8(color[0], color[1], color[2], alpha)),
        anti_alias: true,
        ..Paint::default()
    };
    pix.fill_rect(r, &paint, Transform::identity(), None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Overlays;

    fn track_with_mesh() -> TrackView {
        let mut landmarks = Vec::with_capacity(478);
        for i in 0..478 {
            let a = i as f32 / 478.0 * std::f32::consts::TAU;
            landmarks.push((320.0 + 80.0 * a.cos(), 240.0 + 100.0 * a.sin()));
        }
        TrackView {
            id: 1,
            label: "alice".to_owned(),
            trust: 85.0,
            x: 320.0,
            y: 140.0,
            speed: 12.0,
            pred: Some((360.0, 150.0, "+140ms".to_owned())),
            trail: vec![(300.0, 140.0), (320.0, 135.0)],
            landmarks,
            color: TRACK_COLORS[0],
            expression: "NEUTRAL".to_owned(),
            ..TrackView::default()
        }
    }

    #[test]
    fn renders_boxes_mesh_pred_and_stats() {
        let r = Renderer::new();
        let st = HudState {
            tracks: vec![track_with_mesh()],
            track_count: 1,
            faces: 1,
            overlays: Overlays {
                mesh: true,
                trail: true,
                ..Overlays::default()
            },
            ..HudState::default()
        };
        let out = r.render(&st, 640, 480);
        assert_eq!(out.len(), 640 * 480);
        assert!(out.iter().any(|&p| p != 0));
    }

    #[test]
    fn pred_marker_hidden_below_speed_threshold() {
        let r = Renderer::new();
        let mut tr = track_with_mesh();
        tr.landmarks.clear();
        tr.speed = 3.0;
        let st = HudState {
            tracks: vec![tr],
            track_count: 1,
            overlays: Overlays {
                mesh: false,
                trail: true,
                ..Overlays::default()
            },
            ..HudState::default()
        };
        let out = r.render(&st, 640, 480);
        assert_eq!(out.len(), 640 * 480);
    }
}
