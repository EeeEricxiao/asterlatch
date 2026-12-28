//! Celestial directions, right-handed camera frames, and the common tangent scale.

use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

pub const ARCSEC: f64 = 180. * 3600. / PI;
pub const FOCAL: f64 = ARCSEC / 21.;
pub const MID: f64 = 1023.5;
pub const RADIUS: f64 = 1024.;

/// Cartesian coordinates. Unit when used for a direction on the sky.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct V3(pub f64, pub f64, pub f64);

impl Add for V3 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}

impl Sub for V3 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}

impl Mul<f64> for V3 {
    type Output = Self;
    fn mul(self, t: f64) -> Self {
        Self(self.0 * t, self.1 * t, self.2 * t)
    }
}

impl V3 {
    pub fn dot(self, b: Self) -> f64 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }

    pub fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }

    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn unit(self) -> Option<Self> {
        let n = self.norm();
        if n.is_finite() && n > 1e-14 {
            Some(self * (1. / n))
        } else {
            None
        }
    }

    pub fn array(self) -> [f64; 3] {
        [self.0, self.1, self.2]
    }

    /// Construct a unit vector from right ascension and declination in degrees.
    pub fn radec(ra: f64, dec: f64) -> Option<Self> {
        if !ra.is_finite() || !(-90.0..=90.0).contains(&dec) {
            return None;
        }
        let (s, c) = ra.rem_euclid(360.).to_radians().sin_cos();
        let (u, v) = dec.to_radians().sin_cos();
        Some(Self(c * v, s * v, u))
    }

    /// Right ascension in [0,360), declination in [-90,90], in degrees.
    pub fn angles(self) -> Option<[f64; 2]> {
        let a = self.unit()?;
        let ra = a.1.atan2(a.0).to_degrees().rem_euclid(360.);
        let dec = a.2.atan2(a.0.hypot(a.1)).to_degrees();
        Some([if ra >= 360. { 0. } else { ra }, dec])
    }

    /// Stable down to very small angular separations.
    pub fn arcseconds(self, b: Self) -> Option<f64> {
        let x = self.unit()?;
        let y = b.unit()?;
        Some(2. * ARCSEC * (x - y).norm().atan2((x + y).norm()))
    }

    pub(crate) fn ray(uv: [f64; 2]) -> Self {
        let a = Self(uv[0], uv[1], FOCAL);
        a * (1. / a.norm())
    }
}

/// Camera axes expressed in celestial coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axes {
    pub x: V3,
    pub y: V3,
    pub z: V3,
}

impl Axes {
    pub const IDENTITY: Self = Self {
        x: V3(1., 0., 0.),
        y: V3(0., 1., 0.),
        z: V3(0., 0., 1.),
    };

    /// Construct a frame with +Z on the boresight and +X toward the horizontal ray.
    pub fn new(z: V3, horizontal: V3) -> Option<Self> {
        let z = z.unit()?;
        let y = z.cross(horizontal).unit()?;
        Some(Self {
            x: y.cross(z),
            y,
            z,
        })
    }

    /// Put the first direction on its counterpart exactly, and align the second in roll.
    pub fn align(from: [V3; 2], to: [V3; 2]) -> Option<Self> {
        let a = Self::new(from[0], from[1])?;
        let b = Self::new(to[0], to[1])?;
        let transform = |v| b.apply(a.inverse(v));
        Some(Self {
            x: transform(Self::IDENTITY.x),
            y: transform(Self::IDENTITY.y),
            z: transform(Self::IDENTITY.z),
        })
    }

    pub fn apply(&self, v: V3) -> V3 {
        self.x * v.0 + self.y * v.1 + self.z * v.2
    }

    pub fn inverse(&self, v: V3) -> V3 {
        V3(v.dot(self.x), v.dot(self.y), v.dot(self.z))
    }

    pub fn project(&self, xyz: V3) -> Option<[f64; 2]> {
        let V3(x, y, z) = self.inverse(xyz);
        if z <= 0. {
            return None;
        }
        let p = [x * (FOCAL / z), y * (FOCAL / z)];
        p.iter().all(|q| q.is_finite()).then_some(p)
    }

    pub fn unproject(&self, uv: [f64; 2]) -> V3 {
        self.apply(V3::ray(uv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poles_and_seam() {
        for dec in [-89.9999, 0., 86.5] {
            let a = V3::radec(359.9999, dec).unwrap();
            let b = V3::radec(-0.0001, dec).unwrap();
            assert!(a.arcseconds(b).unwrap() < 1e-8);
            let [r, d] = a.angles().unwrap();
            assert!((r - 359.9999).abs() < 1e-8);
            assert!((d - dec).abs() < 1e-8);
        }
        assert!(V3::radec(0., 90.1).is_none());
        assert!(V3(0., 0., 0.).angles().is_none());
        let a = V3(1., 0., 0.);
        assert_eq!(a.arcseconds(a * (-1.)).unwrap(), 648000.);
        assert!(a.arcseconds(V3(1., 1e-12, 0.)).unwrap() > 2e-7);
    }

    #[test]
    fn pair_solve_and_roundtrip() {
        let target = Axes::new(V3(-0.1, 0.2, -0.3), V3(0.8, -0.1, -0.1)).unwrap();
        let rays = [V3::ray([517., -550.]), V3::ray([-600., 800.])];
        let solved = Axes::align(rays, rays.map(|a| target.apply(a))).unwrap();
        assert!(target.z.arcseconds(solved.z).unwrap() < 1e-7);
        for p in [[0., 0.], [1000., -989.]] {
            let q = solved.project(target.unproject(p)).unwrap();
            assert!((p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9);
        }
        assert!(target.project(target.z * (-1.)).is_none());
        assert!(Axes::align([rays[0]; 2], rays).is_none());
    }
}
