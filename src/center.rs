//! Subpixel localization with an explicit fallback for uncertain or clipped sources.

use crate::Spot;
use crate::net::{Linear, Weights};

const MODEL: &[u8; 73100] = include_bytes!("../models/centroid.bin");

pub struct Localizer {
    first: Linear<102, 96>,
    second: Linear<96, 64>,
    third: Linear<64, 32>,
    output: Linear<32, 3>,
}

/// Corrections are relative to the integer peak in the input image.
#[derive(Debug, Clone, Copy)]
pub struct Center {
    /// Regularized output used for registration.
    pub offset: [f32; 2],
    /// Network estimate before fallback.
    pub learned: [f32; 2],
    /// Synthetic Student t scale, only used for ranking and relative weighting.
    pub scale: f32,
}

fn blend(moment: [f32; 2], raw: [f32; 3]) -> Center {
    let learned = std::array::from_fn(|i| moment[i] + 0.1 * raw[i].clamp(-4., 4.));
    let scale = (raw[2] - 3.).clamp(-5.8, -0.5).exp();
    let w = ((0.12 - scale) / 0.06).clamp(0., 1.);
    let offset = std::array::from_fn(|i| moment[i] + w * (learned[i] - moment[i]));
    Center {
        offset,
        learned,
        scale,
    }
}

fn input(spot: &Spot, sensor: usize) -> [f32; 102] {
    let mut x = [0.; 102];
    for (v, &px) in x[..81].iter_mut().zip(&spot.stamp) {
        *v = 3. * px.clamp(0., 1.).sqrt();
    }
    x[81] = (f32::from(spot.pixel[0]) - 1023.5) / 1024.;
    x[82] = (f32::from(spot.pixel[1]) - 1023.5) / 1024.;
    x[83 + sensor] = 1.;
    x[99] = (spot.peak / 100000.).clamp(0., 1.5);
    x[100] = 2. * spot.moment[0];
    x[101] = 2. * spot.moment[1];
    x
}

impl Localizer {
    pub fn embedded() -> Self {
        Self::from_bytes(MODEL).expect("invalid embedded centroid model")
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        let mut w = Weights::new(data);
        let model = Self {
            first: Linear::read(&mut w)?,
            second: Linear::read(&mut w)?,
            third: Linear::read(&mut w)?,
            output: Linear::read(&mut w)?,
        };
        w.finish()?;
        Ok(model)
    }

    pub fn locate(&self, spot: &Spot, sensor: usize) -> Option<Center> {
        if sensor >= 16 {
            return None;
        }
        let a = self.first.hidden(&input(spot, sensor));
        let b = self.second.hidden(&a);
        let c = self.third.hidden(&b);
        let center = blend(spot.moment, self.output.apply(&c));
        if !center.scale.is_finite() || !center.offset.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(center)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fall_back_in_the_uncertain_tail() {
        let m = [0.2, -0.25];
        let a = blend(m, [1., -1., -10.]);
        let b = blend(m, [1., -1., 8.]);
        assert_eq!(a.learned, a.offset);
        assert_eq!(b.offset, m);
        assert_eq!(a.learned, b.learned);
        assert!(a.scale < b.scale);
        let v = blend([0.; 2], [1., -1., 3. + 0.09_f32.ln()]);
        assert!((v.offset[0] - 0.05).abs() < 1e-6);
        assert_eq!(v.offset[0], -v.offset[1]);
    }

    #[test]
    fn invalid_hardware_is_not_an_index() {
        let spot = Spot {
            pixel: [999; 2],
            peak: 25000.,
            flux: 80000.,
            sky: 120.,
            edge: 0.1,
            moment: [0.1, -0.1],
            stamp: [0.1; 81],
        };
        let net = Localizer::embedded();
        assert!(net.locate(&spot, 16).is_none());
        assert!(net.locate(&spot, usize::MAX).is_none());
        for sensor in 0..16 {
            let c = net.locate(&spot, sensor).unwrap();
            assert!(c.offset.iter().all(|v| v.abs() <= 0.5));
            assert!((0.003..0.607).contains(&c.scale));
        }
    }
}
