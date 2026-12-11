use super::*;
use simkit_core::Rational;

/// Draws one moving circle; `split_at` makes it a "B" that diverges.
struct Fake {
    tick: u64,
    end: u64,
    split_at: Option<u64>,
    draw: Vec<DrawCmd>,
}

impl Fake {
    fn boxed(split_at: Option<u64>) -> Box<dyn ViewSession> {
        Box::new(Self {
            tick: 0,
            end: 50,
            split_at,
            draw: Vec::new(),
        })
    }
    fn x(&self) -> f32 {
        let off = self.split_at.is_some_and(|s| self.tick > s);
        self.tick as f32 + if off { 0.5 } else { 0.0 }
    }
}

impl ViewSession for Fake {
    fn label(&self) -> &str {
        "fake"
    }
    fn dt(&self) -> Rational {
        Rational::HZ_60
    }
    fn tick(&self) -> u64 {
        self.tick
    }
    fn end(&self) -> Option<u64> {
        Some(self.end)
    }
    fn step(&mut self) {
        if self.tick < self.end {
            self.tick += 1;
            let p = Vec2::new(self.x(), 0.0);
            self.draw = vec![
                DrawCmd::Circle {
                    center: p,
                    radius: 1.0,
                    color: Color::GREEN,
                },
                DrawCmd::Text {
                    pos: p,
                    text: "car".into(),
                },
                DrawCmd::Heatmap {
                    origin: Vec2::new(0.0, -5.0),
                    cell: 1.0,
                    width: 2,
                    values: vec![0.0, 1.0, 2.0, 3.0],
                    palette: Palette::Viridis,
                },
                DrawCmd::Cone {
                    apex: p,
                    dir: Vec2::new(1.0, 0.0),
                    angle: 0.5,
                    len: 3.0,
                    color: Color::YELLOW,
                },
            ];
        }
    }
    fn seek(&mut self, tick: u64) -> simkit_bench::Result<()> {
        self.tick = tick.saturating_sub(1);
        self.step();
        Ok(())
    }
    fn draw(&self) -> &[DrawCmd] {
        &self.draw
    }
    fn state_hash(&self) -> u64 {
        self.x().to_bits() as u64
    }
    fn subsystem_hashes(&self) -> Vec<(String, u64)> {
        vec![("pos".into(), self.state_hash())]
    }
    fn metrics(&self) -> BTreeMap<String, f64> {
        BTreeMap::from([("x".to_string(), self.x() as f64)])
    }
}

fn frame(ctx: &egui::Context, v: &mut Viewer, hover: Option<Pos2>) {
    let mut input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0))),
        ..Default::default()
    };
    if let Some(p) = hover {
        input.events.push(egui::Event::PointerMoved(p));
    }
    // No renderer here: drop the font-atlas uploads explicitly.
    ctx.run_ui(input, |ui| v.ui(ui)).textures_delta.clear();
}

#[test]
fn camera_round_trips_and_fits() {
    let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(200.0, 100.0));
    let cam = Camera::fit(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 5.0), r.size());
    assert_eq!(cam.scale, 0.9 * 10.0);
    let w = Vec2::new(3.0, 4.0);
    let back = cam.to_world(r, cam.to_screen(r, w));
    assert!((back.x - w.x).abs() < 1e-4 && (back.y - w.y).abs() < 1e-4);
    // y up: a higher world point is higher on screen.
    assert!(cam.to_screen(r, Vec2::new(0.0, 5.0)).y < cam.to_screen(r, Vec2::new(0.0, 0.0)).y);
}

#[test]
fn bounds_diff_and_pick() {
    let c = |x: f32| DrawCmd::Circle {
        center: Vec2::new(x, 0.0),
        radius: 1.0,
        color: Color::RED,
    };
    let a = vec![c(0.0), c(10.0)];
    let (lo, hi) = bounds(&a).unwrap();
    assert_eq!((lo.x, lo.y, hi.x, hi.y), (-1.0, -1.0, 11.0, 1.0));
    assert!(bounds(&[]).is_none());

    let b = vec![c(0.0), c(10.5), c(20.0)];
    assert_eq!(diff_mask(&a, &b), vec![1, 2], "changed and extra commands");
    assert!(diff_mask(&a, &a).is_empty());

    assert_eq!(nearest(&a, Vec2::new(9.0, 0.0), 2.0), Some(1));
    assert_eq!(nearest(&a, Vec2::new(5.0, 0.0), 2.0), None);
}

#[test]
fn ui_plays_scrubs_and_stops_at_first_divergence() {
    let ctx = egui::Context::default();
    let mut v = Viewer::new(vec![Fake::boxed(None), Fake::boxed(Some(20))]);
    v.playing = true;
    v.speed = 16.0;
    for _ in 0..30 {
        frame(&ctx, &mut v, Some(Pos2::new(400.0, 400.0)));
    }
    assert_eq!(v.diverged_at, Some(21), "first tick whose hashes differ");
    assert!(!v.playing, "auto-paused at the divergence");
    assert_eq!(v.tick(), 21);
    assert_eq!(
        diff_mask(v.sessions[0].draw(), v.sessions[1].draw()).len(),
        3
    );

    v.seek(5);
    assert_eq!(v.tick(), 5);
    v.seek(40);
    assert_eq!(v.tick(), 40);
    let x = &v.samples["x"];
    assert_eq!(x[0].len(), 40, "every tick 0..40 was sampled once");
    assert_eq!(x[1][&39] - x[0][&39], 0.5);

    v.seek(1_000);
    assert_eq!(v.tick(), 50, "clamped to the end");
    v.playing = true;
    frame(&ctx, &mut v, None);
    assert!(!v.playing, "playing stops at the end");
}
