//! Debug draw API (spec §14.1). Write-only from the sim side; with the `viz`
//! feature off every call is a no-op the optimiser removes.

use serde::{Deserialize, Serialize};
use simkit_math::Vec2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Color(pub [u8; 4]);

impl Color {
    pub const RED: Self = Self([230, 60, 60, 255]);
    pub const GREEN: Self = Self([60, 200, 90, 255]);
    pub const BLUE: Self = Self([70, 120, 230, 255]);
    pub const YELLOW: Self = Self([240, 210, 60, 255]);
    pub const GRAY: Self = Self([140, 140, 140, 255]);
    pub const WHITE: Self = Self([255, 255, 255, 255]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Palette {
    Viridis,
    Grayscale,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DrawCmd {
    Line {
        a: Vec2,
        b: Vec2,
        color: Color,
    },
    Circle {
        center: Vec2,
        radius: f32,
        color: Color,
    },
    Aabb {
        min: Vec2,
        max: Vec2,
        color: Color,
    },
    Text {
        pos: Vec2,
        text: String,
    },
    Heatmap {
        origin: Vec2,
        cell: f32,
        width: u32,
        values: Vec<f32>,
        palette: Palette,
    },
    Cone {
        apex: Vec2,
        dir: Vec2,
        angle: f32,
        len: f32,
        color: Color,
    },
}

#[derive(Clone, Debug, Default)]
pub struct DebugDraw {
    #[cfg(feature = "viz")]
    cmds: Vec<DrawCmd>,
}

#[allow(unused_variables)]
impl DebugDraw {
    #[inline]
    pub fn line(&mut self, a: Vec2, b: Vec2, color: Color) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Line { a, b, color });
    }
    #[inline]
    pub fn circle(&mut self, center: Vec2, radius: f32, color: Color) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Circle {
            center,
            radius,
            color,
        });
    }
    #[inline]
    pub fn aabb(&mut self, min: Vec2, max: Vec2, color: Color) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Aabb { min, max, color });
    }
    #[inline]
    pub fn text(&mut self, pos: Vec2, text: &str) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Text {
            pos,
            text: text.to_string(),
        });
    }
    /// Row-major grid `width` cells wide.
    #[inline]
    pub fn heatmap(
        &mut self,
        origin: Vec2,
        cell: f32,
        width: u32,
        values: &[f32],
        palette: Palette,
    ) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Heatmap {
            origin,
            cell,
            width,
            values: values.to_vec(),
            palette,
        });
    }
    /// `angle` is the full opening angle in radians; `dir` need not be normalised.
    #[inline]
    pub fn cone(&mut self, apex: Vec2, dir: Vec2, angle: f32, len: f32, color: Color) {
        #[cfg(feature = "viz")]
        self.cmds.push(DrawCmd::Cone {
            apex,
            dir,
            angle,
            len,
            color,
        });
    }
    /// Commands recorded this tick (always empty without `viz`).
    pub fn commands(&self) -> &[DrawCmd] {
        #[cfg(feature = "viz")]
        return &self.cmds;
        #[cfg(not(feature = "viz"))]
        &[]
    }
    pub(crate) fn clear(&mut self) {
        #[cfg(feature = "viz")]
        self.cmds.clear();
    }
}
