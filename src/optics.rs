//! Tangent offsets at a fixed reference focal length. Polynomials are in normalized
//! coordinates around the trimmed detector's center, ordered by total degree.

use crate::geometry::{Axes, MID, RADIUS, V3};

const PRIORS: &[u8; 5760] = include_bytes!("../models/optics.bin");
pub const TERMS: usize = 21;

pub(crate) fn powers(p: [f64; 2]) -> [f64; TERMS] {
    let [x, y] = p.map(|a| (a - MID) / RADIUS);
    let mut t = [0.; TERMS];
    t[0] = 1.;
    let mut start = 0;
    for k in 1..=5 {
        let next = start + k;
        for j in 0..k {
            t[next + j] = t[start + j] * x;
        }
        t[next + k] = t[next - 1] * y;
        start = next;
    }
    t
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// Terms 1, x, y, x², xy, y², …, y⁵. Each stores [horizontal, vertical].
    pub coeff: [[f64; 2]; TERMS],
}

impl Lens {
    /// Templates 0..15 are per detector. 16 and 17 are pooled by CCD parity.
    pub fn prior(index: usize) -> Option<Self> {
        if index >= 18 {
            return None;
        }
        let mut coeff = [[0.; 2]; TERMS];
        let a = index * 320;
        for (row, chunk) in coeff[1..]
            .iter_mut()
            .zip(PRIORS[a..a + 320].chunks_exact(16))
        {
            row[0] = f64::from_le_bytes(chunk[..8].try_into().unwrap());
            row[1] = f64::from_le_bytes(chunk[8..].try_into().unwrap());
        }
        Some(Self { coeff })
    }

    pub fn tangent(&self, p: [f64; 2]) -> [f64; 2] {
        let mut uv = [0.; 2];
        for (c, t) in self.coeff.iter().zip(powers(p)) {
            uv[0] += c[0] * t;
            uv[1] += c[1] * t;
        }
        uv
    }

    /// Tangent-plane Jacobian in pixel units. Rows correspond to u and v.
    pub fn jacobian(&self, p: [f64; 2]) -> [[f64; 2]; 2] {
        let b = powers(p);
        let mut a = [[0.; 2]; 2];
        let mut k = 1;
        for d in 1..=5 {
            for j in 0..=d {
                let i = d - j;
                for (row, c) in a.iter_mut().zip(self.coeff[k]) {
                    if i > 0 {
                        row[0] += c * (i as f64) * b[k - d] / RADIUS;
                    }
                    if j > 0 {
                        row[1] += c * (j as f64) * b[k - d - 1] / RADIUS;
                    }
                }
                k += 1;
            }
        }
        a
    }

    /// Newton inversion with a guard band. Returns None on a singular or divergent step.
    pub fn pixel(&self, uv: [f64; 2]) -> Option<[f64; 2]> {
        let mut p = uv.map(|a| MID + a);
        for _ in 0..8 {
            if !p.iter().all(|x| (-512.0..=2559.0).contains(x)) {
                return None;
            }
            let [u, v] = self.tangent(p);
            let (x, y) = (u - uv[0], v - uv[1]);
            if x.abs().max(y.abs()) < 1e-9 {
                return Some(p);
            }
            let [[a, b], [c, d]] = self.jacobian(p);
            let det = a * d - c * b;
            if det.abs() < 1e-8 {
                return None;
            }
            p[0] -= (d * x - b * y) / det;
            p[1] -= (a * y - c * x) / det;
        }
        None
    }
}

/// A calibrated map. The reference tangent origin can move relative to the detector center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plate {
    pub axes: Axes,
    pub lens: Lens,
}

impl Plate {
    pub fn direction(&self, p: [f64; 2]) -> V3 {
        self.axes.unproject(self.lens.tangent(p))
    }

    pub fn pixel(&self, xyz: V3) -> Option<[f64; 2]> {
        self.lens.pixel(self.axes.project(xyz)?)
    }

    pub fn center(&self) -> V3 {
        self.direction([MID; 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_monomials() {
        let a = powers([MID + 512., MID - 256.]);
        let mut n = 0;
        for d in 0..=5 {
            for j in 0..=d {
                assert_eq!(a[n], 0.5_f64.powi(d - j) * (-0.25_f64).powi(j));
                n += 1;
            }
        }
    }

    #[test]
    fn optical_inverse_and_analytic_differential() {
        assert!(Lens::prior(18).is_none());
        for index in 0..18 {
            let lens = Lens::prior(index).unwrap();
            assert_eq!(lens.tangent([MID; 2]), [0.; 2]);
            assert!(lens.pixel([1e6, 0.]).is_none());
            for x in [0., 14.2, 1023.5, 1697.3, 2047.] {
                for y in [0., 211.3, 1023.5, 2047.] {
                    let p = [x, y];
                    let q = lens.pixel(lens.tangent(p)).unwrap();
                    assert!((q[0] - x).abs().max((q[1] - y).abs()) < 2e-9);
                    let a = lens.jacobian(p);
                    for j in 0..2 {
                        let mut l = p;
                        let mut r = p;
                        l[j] -= 0.01;
                        r[j] += 0.01;
                        for (i, row) in a.iter().enumerate() {
                            let approx = (lens.tangent(r)[i] - lens.tangent(l)[i]) / 0.02;
                            assert!((row[j] - approx).abs() < 1e-8);
                        }
                    }
                }
            }
        }
    }
}
