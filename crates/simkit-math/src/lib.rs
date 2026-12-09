//! Portable deterministic math (spec §6).
//!
//! IEEE-754 `+ - * /` and `sqrt` are correctly rounded and therefore identical on
//! every conforming target. Transcendentals are not: each platform's libm makes
//! different rounding choices. Everything in [`det`] routes through the pure-Rust
//! `libm` crate, which produces the same bits everywhere.

use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Optional fixed-point type for state that must not depend on float semantics.
pub type Fx = fixed::types::I32F32;

pub mod det {
    //! Deterministic `f32` math. `det::f64` holds the `f64` variants.

    const CANONICAL_NAN_F32: u32 = 0x7fc0_0000;

    #[inline]
    pub fn sin(x: f32) -> f32 {
        libm::sinf(x)
    }
    #[inline]
    pub fn cos(x: f32) -> f32 {
        libm::cosf(x)
    }
    #[inline]
    pub fn tan(x: f32) -> f32 {
        libm::tanf(x)
    }
    #[inline]
    pub fn sin_cos(x: f32) -> (f32, f32) {
        libm::sincosf(x)
    }
    #[inline]
    pub fn asin(x: f32) -> f32 {
        libm::asinf(x)
    }
    #[inline]
    pub fn acos(x: f32) -> f32 {
        libm::acosf(x)
    }
    #[inline]
    pub fn atan(x: f32) -> f32 {
        libm::atanf(x)
    }
    #[inline]
    pub fn atan2(y: f32, x: f32) -> f32 {
        libm::atan2f(y, x)
    }
    #[inline]
    pub fn exp(x: f32) -> f32 {
        libm::expf(x)
    }
    #[inline]
    pub fn ln(x: f32) -> f32 {
        libm::logf(x)
    }
    #[inline]
    pub fn powf(x: f32, y: f32) -> f32 {
        libm::powf(x, y)
    }
    #[inline]
    pub fn hypot(x: f32, y: f32) -> f32 {
        libm::hypotf(x, y)
    }
    /// `sqrt` is IEEE-exact; routed here only so sim code has one import.
    #[inline]
    pub fn sqrt(x: f32) -> f32 {
        x.sqrt()
    }

    /// Replace any NaN payload with the single canonical quiet NaN.
    #[inline]
    pub fn canonical_nan(x: f32) -> f32 {
        if x.is_nan() {
            f32::from_bits(CANONICAL_NAN_F32)
        } else {
            x
        }
    }

    /// NaN-propagating min with a fixed answer for `min(-0.0, +0.0) == -0.0`.
    /// `f32::min` returns the non-NaN operand and leaves signed-zero order to the
    /// platform; both are hazards for bit-exact state.
    #[inline]
    pub fn min(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::from_bits(CANONICAL_NAN_F32)
        } else if a < b || (a == b && a.is_sign_negative()) {
            a
        } else {
            b
        }
    }

    /// NaN-propagating max with `max(-0.0, +0.0) == +0.0`.
    #[inline]
    pub fn max(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::from_bits(CANONICAL_NAN_F32)
        } else if a > b || (a == b && a.is_sign_positive()) {
            a
        } else {
            b
        }
    }

    #[inline]
    pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
        min(max(x, lo), hi)
    }

    pub mod f64 {
        //! Deterministic `f64` math.
        const CANONICAL_NAN_F64: u64 = 0x7ff8_0000_0000_0000;

        #[inline]
        pub fn sin(x: f64) -> f64 {
            libm::sin(x)
        }
        #[inline]
        pub fn cos(x: f64) -> f64 {
            libm::cos(x)
        }
        #[inline]
        pub fn sin_cos(x: f64) -> (f64, f64) {
            libm::sincos(x)
        }
        #[inline]
        pub fn atan2(y: f64, x: f64) -> f64 {
            libm::atan2(y, x)
        }
        #[inline]
        pub fn exp(x: f64) -> f64 {
            libm::exp(x)
        }
        #[inline]
        pub fn ln(x: f64) -> f64 {
            libm::log(x)
        }
        #[inline]
        pub fn powf(x: f64, y: f64) -> f64 {
            libm::pow(x, y)
        }
        /// ln Γ(x); used by the Poisson PTRS sampler.
        #[inline]
        pub fn lgamma(x: f64) -> f64 {
            libm::lgamma(x)
        }
        #[inline]
        pub fn sqrt(x: f64) -> f64 {
            x.sqrt()
        }
        #[inline]
        pub fn canonical_nan(x: f64) -> f64 {
            if x.is_nan() {
                f64::from_bits(CANONICAL_NAN_F64)
            } else {
                x
            }
        }
        #[inline]
        pub fn min(a: f64, b: f64) -> f64 {
            if a.is_nan() || b.is_nan() {
                f64::from_bits(CANONICAL_NAN_F64)
            } else if a < b || (a == b && a.is_sign_negative()) {
                a
            } else {
                b
            }
        }
        #[inline]
        pub fn max(a: f64, b: f64) -> f64 {
            if a.is_nan() || b.is_nan() {
                f64::from_bits(CANONICAL_NAN_F64)
            } else if a > b || (a == b && a.is_sign_positive()) {
                a
            } else {
                b
            }
        }
    }
}

/// True if denormals survive arithmetic, i.e. no linked library switched on
/// flush-to-zero (FTZ) or denormals-are-zero (DAZ). Either mode silently changes
/// results on one machine only (spec §16.1).
pub fn denormals_preserved() -> bool {
    let smallest = std::hint::black_box(f32::from_bits(1)); // smallest subnormal
    let two = std::hint::black_box(2.0f32);
    let daz_off = smallest * two != 0.0;
    let ftz_off = std::hint::black_box(f32::MIN_POSITIVE) / two != 0.0;
    daz_off && ftz_off
}

/// Startup check; call once from `main` or a sim constructor.
pub fn assert_no_ftz() {
    assert!(
        denormals_preserved(),
        "FTZ/DAZ is enabled on this thread: float results will not match other machines"
    );
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }
    /// Returns zero for the zero vector instead of NaN.
    #[inline]
    pub fn normalize_or_zero(self) -> Self {
        let l = self.length();
        if l > 0.0 { self / l } else { Self::ZERO }
    }
    /// Scale down to at most `max` length.
    #[inline]
    pub fn clamp_length(self, max: f32) -> Self {
        let l2 = self.length_sq();
        if l2 > max * max {
            self * (max / l2.sqrt())
        } else {
            self
        }
    }
    #[inline]
    pub fn from_angle(a: f32) -> Self {
        let (s, c) = det::sin_cos(a);
        Self::new(c, s)
    }
    #[inline]
    pub fn angle(self) -> f32 {
        det::atan2(self.y, self.x)
    }
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }
    #[inline]
    pub fn normalize_or_zero(self) -> Self {
        let l = self.length();
        if l > 0.0 { self / l } else { Self::ZERO }
    }
}

macro_rules! vec_ops {
    ($t:ident { $($f:ident),+ }) => {
        impl Add for $t { type Output = Self; #[inline] fn add(self, o: Self) -> Self { Self { $($f: self.$f + o.$f),+ } } }
        impl Sub for $t { type Output = Self; #[inline] fn sub(self, o: Self) -> Self { Self { $($f: self.$f - o.$f),+ } } }
        impl Mul<f32> for $t { type Output = Self; #[inline] fn mul(self, s: f32) -> Self { Self { $($f: self.$f * s),+ } } }
        impl Div<f32> for $t { type Output = Self; #[inline] fn div(self, s: f32) -> Self { Self { $($f: self.$f / s),+ } } }
        impl Neg for $t { type Output = Self; #[inline] fn neg(self) -> Self { Self { $($f: -self.$f),+ } } }
        impl AddAssign for $t { #[inline] fn add_assign(&mut self, o: Self) { $(self.$f += o.$f;)+ } }
        impl SubAssign for $t { #[inline] fn sub_assign(&mut self, o: Self) { $(self.$f -= o.$f;)+ } }
        impl MulAssign<f32> for $t { #[inline] fn mul_assign(&mut self, s: f32) { $(self.$f *= s;)+ } }
    };
}
vec_ops!(Vec2 { x, y });
vec_ops!(Vec3 { x, y, z });

#[cfg(test)]
mod tests {
    use super::*;

    // Reference bits from the musl/libm implementation. A failure on one target
    // and not another is exactly the cross-architecture bug this crate exists for.
    #[test]
    fn transcendental_reference_values() {
        assert_eq!(det::sin(1.0).to_bits(), 0x3f57_6aa4);
        assert_eq!(det::cos(1.0).to_bits(), 0x3f0a_5140);
        assert_eq!(det::exp(1.0).to_bits(), 0x402d_f854);
        assert_eq!(det::ln(2.0).to_bits(), 0x3f31_7218);
        assert_eq!(det::f64::sin(1.0).to_bits(), 0x3fea_ed54_8f09_0cee);
        // libm's exp(1) is 1 ULP above the correctly rounded e (…5769). That is
        // fine: the contract is "same bits on every target", not "best bits".
        assert_eq!(det::f64::exp(1.0).to_bits(), 0x4005_bf0a_8b14_576a);
        let (s, c) = det::sin_cos(0.5);
        assert_eq!((s, c), (det::sin(0.5), det::cos(0.5)));
    }

    #[test]
    fn nan_and_signed_zero_rules() {
        let weird_nan = f32::from_bits(0x7fc0_1234);
        assert_eq!(det::canonical_nan(weird_nan).to_bits(), 0x7fc0_0000);
        assert!(det::min(1.0, f32::NAN).is_nan());
        assert!(det::max(f32::NAN, 1.0).is_nan());
        assert!(det::min(-0.0, 0.0).is_sign_negative());
        assert!(det::min(0.0, -0.0).is_sign_negative());
        assert!(det::max(-0.0, 0.0).is_sign_positive());
        assert!(det::max(0.0, -0.0).is_sign_positive());
        assert_eq!(det::clamp(5.0, 0.0, 1.0), 1.0);
    }

    #[test]
    fn denormals_are_preserved_by_default() {
        assert_no_ftz();
    }

    #[test]
    fn vector_basics() {
        let v = Vec2::new(3.0, 4.0);
        assert_eq!(v.length(), 5.0);
        assert_eq!(v.normalize_or_zero(), Vec2::new(0.6, 0.8));
        assert_eq!(Vec2::ZERO.normalize_or_zero(), Vec2::ZERO);
        assert_eq!(v.clamp_length(1.0).length(), 1.0);
        assert_eq!(
            Vec3::new(1.0, 0.0, 0.0).cross(Vec3::new(0.0, 1.0, 0.0)),
            Vec3::new(0.0, 0.0, 1.0)
        );
        let x: Fx = Fx::from_num(1.5) * Fx::from_num(2);
        assert_eq!(x, Fx::from_num(3));
    }
}
