//! Estimate a camera and CCD from a set of locally normalized 9 × 9 star stamps.

use crate::net::{Linear, Weights};
use crate::{STAMP, Spot};

const WEIGHTS: &[u8; 64832] = include_bytes!("../models/fingerprint.bin");

/// Detector IDs run from 0 to 15, in camera-major order.
#[derive(Debug, Clone)]
pub struct Identity {
    pub sensor: usize,
    /// Difference between the top two mean logits. No probability calibration implied.
    pub margin: f64,
    pub logits: [f64; 16],
}

pub struct Classifier {
    first: Linear<STAMP, 64>,
    second: Linear<64, 48>,
    spatial: Linear<48, 160>,
}

#[inline]
fn axis(u: u16) -> [f32; 4] {
    let z = (f32::from(u) - 1023.5) / 1024.;
    let t = z * z;
    [1., 1.7 * z, 3. * t - 1., z * (5. * t - 3.)]
}

fn basis(pixel: [u16; 2]) -> [f32; 10] {
    let [a, b] = pixel.map(axis);
    let mut t = [0.; 10];
    let mut k = 0;
    for d in 0..=3 {
        for j in 0..=d {
            t[k] = a[d - j] * b[j];
            k += 1;
        }
    }
    t
}

impl Classifier {
    pub fn embedded() -> Self {
        Self::from_bytes(WEIGHTS).expect("invalid embedded detector model")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut w = Weights::new(bytes);
        let model = Self {
            first: Linear::read(&mut w)?,
            second: Linear::read(&mut w)?,
            spatial: Linear::read(&mut w)?,
        };
        w.finish()?;
        Ok(model)
    }

    pub fn scores(&self, spot: &Spot) -> [f32; 16] {
        let p = basis(spot.pixel);
        let v = spot.stamp.map(|x| 4. * x.clamp(0., 1.).sqrt());
        let first = self.first.hidden(&v);
        let raw = self.spatial.apply(&self.second.hidden(&first));
        std::array::from_fn(|i| {
            p.iter()
                .zip(&raw[i * 10..(i + 1) * 10])
                .map(|(&x, &y)| x * y)
                .sum()
        })
    }

    pub fn predict(&self, probes: &[Spot]) -> Option<Identity> {
        if probes.is_empty() {
            return None;
        }
        let mut logits = [0f64; 16];
        for s in probes {
            for (mean, v) in logits.iter_mut().zip(self.scores(s)) {
                *mean += f64::from(v);
            }
        }
        for mean in &mut logits {
            *mean /= probes.len() as f64;
            if !mean.is_finite() {
                return None;
            }
        }
        let mut order: [usize; 16] = std::array::from_fn(|i| i);
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let sensor = order[0];
        let margin = logits[sensor] - logits[order[1]];
        Some(Identity {
            sensor,
            margin,
            logits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_order() {
        let t = basis([512, 1600]);
        let a = axis(512);
        let b = axis(1600);
        assert_eq!(
            t,
            [
                1.,
                a[1],
                b[1],
                a[2],
                a[1] * b[1],
                b[2],
                a[3],
                a[2] * b[1],
                a[1] * b[2],
                b[3]
            ]
        );
    }

    #[test]
    fn malformed_scores() {
        let model = Classifier::embedded();
        assert!(model.predict(&[]).is_none());
        assert!(Classifier::from_bytes(&WEIGHTS[..64831]).is_err());
        assert!(Classifier::from_bytes(&[0; 64833]).is_err());
    }
}
