//! Debug renderer and replay viewer (spec §14): live mode, replay scrubbing,
//! exact-metric plots, a primitive inspector and a side-by-side diff that
//! highlights what differs between two runs.
//!
//! Drawing goes through egui's painter on eframe's wgpu backend; sims stay
//! headless and only fill `ctx.draw` (enabled here via `simkit-core/viz`).

// Viewer code never touches sim state, so platform float math is fine here.
#![allow(clippy::disallowed_methods)]

use eframe::egui::{
    self, Align2, Color32, FontId, Key, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind,
};
use egui_plot::{Line, Plot, VLine};
use simkit_bench::ViewSession;
use simkit_core::{Color, DrawCmd, Palette};
use simkit_math::Vec2;
use std::collections::BTreeMap;

/// Open a window over one session, or two for the diff view. Blocks until closed.
pub fn run(sessions: Vec<Box<dyn ViewSession>>) -> Result<(), String> {
    let opts = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "simkit view",
        opts,
        Box::new(|_| Ok(Box::new(Viewer::new(sessions)))),
    )
    .map_err(|e| e.to_string())
}

const MAGENTA: Color32 = Color32::from_rgb(255, 0, 200);
/// Keeps the UI responsive when the sim is slower than the requested speed.
const MAX_STEPS_PER_FRAME: u64 = 64;

/// World → screen mapping, y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub center: Vec2,
    /// Pixels per world unit.
    pub scale: f32,
}

impl Camera {
    pub fn fit(min: Vec2, max: Vec2, view: egui::Vec2) -> Self {
        let (w, h) = ((max.x - min.x).max(1e-6), (max.y - min.y).max(1e-6));
        Self {
            center: Vec2::new((min.x + max.x) / 2.0, (min.y + max.y) / 2.0),
            scale: 0.9 * (view.x / w).min(view.y / h),
        }
    }
    pub fn to_screen(&self, r: Rect, p: Vec2) -> Pos2 {
        let c = r.center();
        Pos2::new(
            c.x + (p.x - self.center.x) * self.scale,
            c.y - (p.y - self.center.y) * self.scale,
        )
    }
    pub fn to_world(&self, r: Rect, p: Pos2) -> Vec2 {
        let c = r.center();
        Vec2::new(
            self.center.x + (p.x - c.x) / self.scale,
            self.center.y - (p.y - c.y) / self.scale,
        )
    }
}

/// World-space bounding box of everything drawn.
pub fn bounds(cmds: &[DrawCmd]) -> Option<(Vec2, Vec2)> {
    let mut pts = Vec::new();
    for c in cmds {
        match c {
            DrawCmd::Line { a, b, .. } => pts.extend([*a, *b]),
            DrawCmd::Circle { center, radius, .. } => pts.extend([
                Vec2::new(center.x - radius, center.y - radius),
                Vec2::new(center.x + radius, center.y + radius),
            ]),
            DrawCmd::Aabb { min, max, .. } => pts.extend([*min, *max]),
            DrawCmd::Text { pos, .. } => pts.push(*pos),
            DrawCmd::Heatmap {
                origin,
                cell,
                width,
                values,
                ..
            } => {
                let w = (*width).max(1) as usize;
                let rows = values.len().div_ceil(w);
                pts.extend([
                    *origin,
                    Vec2::new(origin.x + w as f32 * cell, origin.y + rows as f32 * cell),
                ]);
            }
            DrawCmd::Cone { apex, dir, len, .. } => {
                let n = (dir.x * dir.x + dir.y * dir.y).sqrt().max(1e-9);
                pts.extend([
                    *apex,
                    Vec2::new(apex.x + dir.x / n * len, apex.y + dir.y / n * len),
                ]);
            }
        }
    }
    let first = *pts.first()?;
    Some(pts.iter().fold((first, first), |(lo, hi), p| {
        (
            Vec2::new(lo.x.min(p.x), lo.y.min(p.y)),
            Vec2::new(hi.x.max(p.x), hi.y.max(p.y)),
        )
    }))
}

/// Indices of `b`'s commands that differ from `a`'s at the same position.
/// Sims draw in a stable order (by entity id), so position = identity.
pub fn diff_mask(a: &[DrawCmd], b: &[DrawCmd]) -> Vec<usize> {
    (0..b.len()).filter(|&i| a.get(i) != Some(&b[i])).collect()
}

/// The point a command is picked and highlighted by.
pub fn anchor(c: &DrawCmd) -> Vec2 {
    match c {
        DrawCmd::Line { a, b, .. } => Vec2::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0),
        DrawCmd::Circle { center, .. } => *center,
        DrawCmd::Aabb { min, max, .. } => Vec2::new((min.x + max.x) / 2.0, (min.y + max.y) / 2.0),
        DrawCmd::Text { pos, .. } => *pos,
        DrawCmd::Heatmap { origin, .. } => *origin,
        DrawCmd::Cone { apex, .. } => *apex,
    }
}

/// Closest command whose anchor is within `radius` of `p`.
pub fn nearest(cmds: &[DrawCmd], p: Vec2, radius: f32) -> Option<usize> {
    cmds.iter()
        .enumerate()
        .map(|(i, c)| {
            let a = anchor(c);
            (i, (a.x - p.x).powi(2) + (a.y - p.y).powi(2))
        })
        .filter(|(_, d)| *d <= radius * radius)
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map(|(i, _)| i)
}

fn c32(c: Color) -> Color32 {
    let [r, g, b, a] = c.0;
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

fn palette(p: Palette, t: f32) -> Color32 {
    const VIRIDIS: [[u8; 3]; 5] = [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ];
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    match p {
        Palette::Grayscale => Color32::from_gray((t * 255.0) as u8),
        Palette::Viridis => {
            let x = t * 4.0;
            let i = (x as usize).min(3);
            let f = x - i as f32;
            let (a, b) = (VIRIDIS[i], VIRIDIS[i + 1]);
            let m = |k: usize| (a[k] as f32 + (b[k] as f32 - a[k] as f32) * f) as u8;
            Color32::from_rgb(m(0), m(1), m(2))
        }
    }
}

/// `over` replaces every colour (diff highlight).
fn paint(p: &egui::Painter, cam: &Camera, r: Rect, cmd: &DrawCmd, over: Option<Color32>) {
    let s = |w: Vec2| cam.to_screen(r, w);
    let stroke = |c: Color| Stroke::new(1.5, over.unwrap_or(c32(c)));
    match cmd {
        DrawCmd::Line { a, b, color } => {
            p.line_segment([s(*a), s(*b)], stroke(*color));
        }
        DrawCmd::Circle {
            center,
            radius,
            color,
        } => {
            p.circle_stroke(s(*center), (radius * cam.scale).max(1.5), stroke(*color));
        }
        DrawCmd::Aabb { min, max, color } => {
            p.rect_stroke(
                Rect::from_two_pos(s(*min), s(*max)),
                0.0,
                stroke(*color),
                StrokeKind::Middle,
            );
        }
        DrawCmd::Text { pos, text } => {
            p.text(
                s(*pos),
                Align2::LEFT_BOTTOM,
                text,
                FontId::monospace(12.0),
                over.unwrap_or(Color32::WHITE),
            );
        }
        DrawCmd::Heatmap {
            origin,
            cell,
            width,
            values,
            palette: pal,
        } => {
            let (lo, hi) = values
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| {
                    (l.min(*v), h.max(*v))
                });
            let w = (*width).max(1) as usize;
            for (i, v) in values.iter().enumerate() {
                let a = Vec2::new(
                    origin.x + (i % w) as f32 * cell,
                    origin.y + (i / w) as f32 * cell,
                );
                let b = Vec2::new(a.x + cell, a.y + cell);
                let t = if hi > lo { (v - lo) / (hi - lo) } else { 0.5 };
                p.rect_filled(
                    Rect::from_two_pos(s(a), s(b)),
                    0.0,
                    over.unwrap_or(palette(*pal, t)),
                );
            }
        }
        DrawCmd::Cone {
            apex,
            dir,
            angle,
            len,
            color,
        } => {
            let base = dir.y.atan2(dir.x);
            let arc = (0..=8).map(|k| {
                let th = base - angle / 2.0 + angle * k as f32 / 8.0;
                s(Vec2::new(apex.x + len * th.cos(), apex.y + len * th.sin()))
            });
            let pts: Vec<Pos2> = std::iter::once(s(*apex)).chain(arc).collect();
            p.add(Shape::closed_line(pts, stroke(*color)));
        }
    }
}

pub struct Viewer {
    /// One session, or two for the diff view (stepped and seeked in lockstep).
    sessions: Vec<Box<dyn ViewSession>>,
    playing: bool,
    speed: f32,
    /// Fractional ticks owed to the play clock.
    carry: f64,
    /// metric → per session → tick → value, for every tick visited.
    samples: BTreeMap<String, Vec<BTreeMap<u64, f64>>>,
    metric: Option<String>,
    cam: Option<Camera>,
    /// Diff view: first tick after which the two state hashes differed.
    diverged_at: Option<u64>,
    furthest: u64,
    error: Option<String>,
}

impl Viewer {
    pub fn new(sessions: Vec<Box<dyn ViewSession>>) -> Self {
        assert!(
            (1..=2).contains(&sessions.len()),
            "viewer takes 1 session, or 2 to diff"
        );
        let diff = sessions.len() == 2;
        let mut v = Self {
            sessions,
            // A diff runs fast to the first divergence and pauses there (spec §14.5).
            playing: diff,
            speed: if diff { 16.0 } else { 1.0 },
            carry: 0.0,
            samples: BTreeMap::new(),
            metric: None,
            cam: None,
            diverged_at: None,
            furthest: 0,
            error: None,
        };
        // Show tick 1, not an empty canvas.
        v.step();
        v
    }

    pub fn tick(&self) -> u64 {
        self.sessions[0].tick()
    }

    fn at_end(&self) -> bool {
        self.sessions
            .iter()
            .any(|s| s.end().is_some_and(|e| s.tick() >= e))
    }

    /// Record what the last step produced; in a diff, pause at the first divergence.
    fn sample(&mut self) {
        let n = self.sessions.len();
        for (k, s) in self.sessions.iter().enumerate() {
            let Some(t) = s.tick().checked_sub(1) else {
                continue;
            };
            for (m, v) in s.metrics() {
                self.samples
                    .entry(m)
                    .or_insert_with(|| vec![BTreeMap::new(); n])[k]
                    .insert(t, v);
            }
        }
        self.furthest = self.furthest.max(self.tick());
        if n == 2
            && self.diverged_at.is_none()
            && self.sessions[0].state_hash() != self.sessions[1].state_hash()
        {
            self.diverged_at = Some(self.tick());
            self.playing = false;
        }
    }

    pub fn step(&mut self) {
        if self.at_end() {
            return;
        }
        for s in &mut self.sessions {
            s.step();
        }
        self.sample();
    }

    pub fn seek(&mut self, t: u64) {
        let cur = self.tick();
        if t > cur {
            // Forward = stepping, so every tick on the way is sampled.
            for _ in cur..t {
                if self.at_end() {
                    break;
                }
                self.step();
            }
            return;
        }
        for s in &mut self.sessions {
            if let Err(e) = s.seek(t) {
                self.error = Some(e.to_string());
            }
        }
        self.sample();
    }

    fn advance(&mut self, ctx: &egui::Context) {
        let (space, left, right, fit, dt) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::F),
                i.stable_dt.min(0.1) as f64,
            )
        });
        if space {
            self.playing = !self.playing;
        }
        if fit {
            self.cam = None;
        }
        if right {
            self.step();
        }
        if left {
            self.seek(self.tick().saturating_sub(1));
        }
        if !self.playing {
            return;
        }
        self.carry += dt * self.speed as f64 / self.sessions[0].dt().as_f64();
        let n = self.carry.floor();
        self.carry -= n;
        for _ in 0..(n as u64).min(MAX_STEPS_PER_FRAME) {
            if self.at_end() || !self.playing {
                self.playing = false;
                break;
            }
            self.step();
        }
        ctx.request_repaint();
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.advance(ui.ctx());
        egui::Panel::top("controls").show(ui, |ui| self.controls(ui));
        egui::Panel::right("info")
            .default_size(360.0)
            .show(ui, |ui| self.info(ui));
        egui::CentralPanel::default().show(ui, |ui| self.canvas(ui));
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("|<").on_hover_text("to tick 0").clicked() {
                self.seek(0);
            }
            if ui.button("<").on_hover_text("step back (←)").clicked() {
                self.seek(self.tick().saturating_sub(1));
            }
            let play = if self.playing { "Pause" } else { "Play" };
            if ui.button(play).on_hover_text("space").clicked() {
                self.playing = !self.playing;
            }
            if ui.button(">").on_hover_text("step (→)").clicked() {
                self.step();
            }
            ui.add(
                egui::Slider::new(&mut self.speed, 0.1..=16.0)
                    .logarithmic(true)
                    .text("× speed"),
            );
            let max = self.sessions[0].end().unwrap_or(self.furthest).max(1);
            let mut t = self.tick();
            if ui
                .add(egui::Slider::new(&mut t, 0..=max).text("tick"))
                .changed()
            {
                self.seek(t);
            }
            if ui
                .button("Fit")
                .on_hover_text("re-fit the camera (F)")
                .clicked()
            {
                self.cam = None;
            }
        });
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
        }
    }

    fn info(&mut self, ui: &mut egui::Ui) {
        let diff = self.sessions.len() == 2;
        for (k, s) in self.sessions.iter().enumerate() {
            let who = if diff { ["A ", "B "][k] } else { "" };
            ui.label(RichText::new(format!("{who}{}", s.label())).strong());
            let end = s.end().map(|e| format!(" / {e}")).unwrap_or_default();
            ui.monospace(format!(
                "tick {}{end}   hash {:016x}",
                s.tick(),
                s.state_hash()
            ));
        }
        if diff {
            match self.diverged_at {
                Some(t) => ui.colored_label(
                    MAGENTA,
                    format!("diverged at tick {t}: differing primitives in magenta"),
                ),
                None => ui.colored_label(Color32::GREEN, "identical so far"),
            };
        }

        ui.separator();
        ui.label(RichText::new("Subsystem hashes").strong());
        let hs: Vec<_> = self.sessions.iter().map(|s| s.subsystem_hashes()).collect();
        egui::Grid::new("subsystems").striped(true).show(ui, |ui| {
            for (i, (name, h)) in hs[0].iter().enumerate() {
                let other = hs.get(1).and_then(|v| v.get(i));
                let differs = other.is_some_and(|o| o.1 != *h);
                ui.colored_label(
                    if differs {
                        MAGENTA
                    } else {
                        ui.visuals().text_color()
                    },
                    name,
                );
                ui.monospace(format!("{h:016x}"));
                if let Some(o) = other {
                    ui.monospace(format!("{:016x}", o.1));
                }
                ui.end_row();
            }
        });

        ui.separator();
        ui.label(RichText::new("Exact metrics").strong());
        let Some(first) = self.samples.keys().next().cloned() else {
            ui.label("none emitted yet");
            return;
        };
        let name = self.metric.get_or_insert(first).clone();
        egui::ComboBox::from_id_salt("metric")
            .selected_text(&name)
            .show_ui(ui, |ui| {
                for k in self.samples.keys() {
                    ui.selectable_value(&mut self.metric, Some(k.clone()), k);
                }
            });
        let series: Vec<Vec<[f64; 2]>> = self.samples[&name]
            .iter()
            .map(|m| m.iter().map(|(t, v)| [*t as f64, *v]).collect())
            .collect();
        let (now, div) = (self.tick() as f64, self.diverged_at);
        Plot::new("plot").height(200.0).show(ui, |p| {
            for (k, pts) in series.into_iter().enumerate() {
                p.line(Line::new(["A", "B"][k], pts));
            }
            p.vline(VLine::new("now", now));
            if let Some(t) = div {
                p.vline(VLine::new("diverged", t as f64).color(MAGENTA));
            }
        });
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let r = resp.rect;
        painter.rect_filled(r, 0.0, Color32::from_gray(18));
        let a = self.sessions[0].draw();
        if self.cam.is_none() {
            self.cam = bounds(a).map(|(lo, hi)| Camera::fit(lo, hi, r.size()));
        }
        let Some(mut cam) = self.cam else {
            painter.text(
                r.center(),
                Align2::CENTER_CENTER,
                "nothing drawn this tick (sims draw with ctx.draw.*)",
                FontId::proportional(14.0),
                Color32::GRAY,
            );
            return;
        };
        if resp.dragged() {
            let d = resp.drag_delta();
            cam.center.x -= d.x / cam.scale;
            cam.center.y += d.y / cam.scale;
        }
        if let Some(p) = resp.hover_pos() {
            let z = ui.input(|i| i.zoom_delta() * (i.smooth_scroll_delta.y / 200.0).exp());
            if z != 1.0 {
                let before = cam.to_world(r, p);
                cam.scale *= z;
                let after = cam.to_world(r, p);
                cam.center.x += before.x - after.x;
                cam.center.y += before.y - after.y;
            }
        }
        self.cam = Some(cam);

        for c in a {
            paint(&painter, &cam, r, c, None);
        }
        let b = self.sessions.get(1).map(|s| s.draw());
        if let Some(b) = b {
            for i in diff_mask(a, b) {
                paint(&painter, &cam, r, &b[i], Some(MAGENTA));
                painter.circle_stroke(
                    cam.to_screen(r, anchor(&b[i])),
                    6.0,
                    Stroke::new(1.0, MAGENTA),
                );
            }
        }

        // Inspector: the primitive under the cursor, and B's version if it differs.
        if let Some(p) = resp.hover_pos()
            && let Some(i) = nearest(a, cam.to_world(r, p), 8.0 / cam.scale)
        {
            let mut txt = format!("A[{i}] {:?}", a[i]);
            if let Some(bi) = b.and_then(|b| b.get(i))
                && bi != &a[i]
            {
                txt += &format!("\nB[{i}] {bi:?}");
            }
            resp.on_hover_text_at_pointer(txt);
        }
    }
}

impl eframe::App for Viewer {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        Viewer::ui(self, ui);
    }
}

#[cfg(test)]
mod tests;
