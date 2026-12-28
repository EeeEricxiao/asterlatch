//! Optional measurements on sources outside the registration and probe stamps.
//! These offsets never participate in finding, selecting or adjusting a plate.

use crate::net::{Linear, Weights};
use crate::{FIELD, Pool, Spot, detect, log_peak};

const MODEL: &[u8; 136332] = include_bytes!("../models/faint.bin");
pub const MAX_FAINT: usize = 65_536;
const RAD: usize = 4;

pub struct Faint {
    first: Linear<131, 128>,
    second: Linear<128, 96>,
    third: Linear<96, 48>,
    output: Linear<48, 3>,
}

/// A peak whose 9 × 9 measurement patch touches no registration or detector probe patch.
/// Relative scale describes errors on injected stars. It is not an angular uncertainty.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub pixel: [u16; 2],
    pub peak: f32,
    pub flux: f32,
    pub sky: f32,
    pub edge: f32,
    pub moment: [f32; 2],
    pub offset: [f32; 2],
    pub scale: f32,
}

impl Source {
    pub fn position(&self) -> [f64; 2] {
        std::array::from_fn(|i| f64::from(self.pixel[i]) + f64::from(self.offset[i]))
    }
}

fn features(spot: &Spot, sensor: usize, vertex: [f32; 2]) -> [f32; 131] {
    let mut x = [0.; 131];
    for (v, &s) in x[..81].iter_mut().zip(&spot.stamp) {
        *v = 2. * s.abs().min(1.).sqrt().copysign(s);
    }
    for i in 0..25 {
        x[81 + i] = 3. * spot.stamp[20 + (i / 5) * 9 + i % 5].clamp(-1., 1.);
    }
    x[108 + sensor] = 1.;
    x[124] = (spot.peak.clamp(500., 5000.) / 1500.).ln();
    for i in 0..2 {
        x[106 + i] = (f32::from(spot.pixel[i]) - 1023.5) / 1024.;
        x[125 + i] = spot.moment[i] * 2.;
        x[127 + i] = vertex[i] * 2.;
        x[129 + i] = (vertex[i] - spot.moment[i]) * 5.;
    }
    x
}

impl Faint {
    pub fn embedded() -> Self {
        let mut w = Weights::new(MODEL);
        let model = Self {
            first: Linear::read(&mut w).expect("faint input"),
            second: Linear::read(&mut w).expect("faint hidden 1"),
            third: Linear::read(&mut w).expect("faint hidden 2"),
            output: Linear::read(&mut w).expect("faint output"),
        };
        w.finish().expect("faint length");
        model
    }

    fn infer(&self, spot: &Spot, sensor: usize) -> Source {
        let vertex = log_peak(spot);
        let a = self.first.hidden(&features(spot, sensor, vertex));
        let b = self.second.hidden(&a);
        let c = self.third.hidden(&b);
        let raw = self.output.apply(&c);
        Source {
            pixel: spot.pixel,
            peak: spot.peak,
            flux: spot.flux,
            sky: spot.sky,
            edge: spot.edge,
            moment: spot.moment,
            offset: std::array::from_fn(|i| vertex[i] + 0.1 * raw[i].clamp(-3., 3.)),
            scale: (raw[2] - 3.).clamp(-6., -0.5).exp(),
        }
    }

    /// Detector index must come from the already solved frame. This optional pass
    /// repeats the pixel-only candidate selection. It returns rows in array order.
    pub fn sources(&self, image: &[f32], sensor: usize) -> Result<Vec<Source>, &'static str> {
        if sensor >= 16 {
            return Err("expected an individual detector");
        }
        let pool = detect(image)?;
        let mask = exclusions(&pool);
        let mut out = Vec::new();
        for y in RAD..FIELD - RAD {
            for x in RAD..FIELD - RAD {
                let n = y * FIELD + x;
                let v = image[n];
                if v <= 600. || v >= 8000. || mask[n] || !maximum(image, x, y, v) {
                    continue;
                }
                if let Some(spot) = measure(image, x, y) {
                    if out.len() == MAX_FAINT {
                        return Err("too many faint sources");
                    }
                    out.push(self.infer(&spot, sensor));
                }
            }
        }
        Ok(out)
    }
}

fn exclusions(pool: &Pool) -> Vec<bool> {
    let mut mask = vec![false; FIELD * FIELD];
    for p in pool.bright.iter().chain(&pool.probes) {
        let [x, y] = p.pixel.map(usize::from);
        for j in y.saturating_sub(8)..(y + 9).min(FIELD) {
            mask[j * FIELD + x.saturating_sub(8)..j * FIELD + (x + 9).min(FIELD)].fill(true);
        }
    }
    mask
}

fn maximum(image: &[f32], x: usize, y: usize, v: f32) -> bool {
    // Keep equal maxima, exactly like the independent 7 × 7 SciPy check.
    for j in y - 3..=y + 3 {
        if image[j * FIELD + x - 3..=j * FIELD + x + 3]
            .iter()
            .any(|&p| p > v)
        {
            return false;
        }
    }
    true
}

fn measure(image: &[f32], x: usize, y: usize) -> Option<Spot> {
    // The original corner experiment uses the mean of the two central order
    // statistics. Compute the cuts in f64 before rounding the network input.
    let mut rim = [0f64; 32];
    let mut count = 0;
    let mut patch = [0f64; 81];
    for (i, v) in patch.iter_mut().enumerate() {
        let u = i % 9;
        let w = i / 9;
        *v = f64::from(image[(y - RAD + w) * FIELD + x - RAD + u]);
        if u == 0 || u == 8 || w == 0 || w == 8 {
            rim[count] = *v;
            count += 1;
        }
    }
    rim.sort_unstable_by(f64::total_cmp);
    let sky = (rim[15] + rim[16]) * 0.5;
    let peak = patch[40] - sky;
    let edge = (rim[31] - sky) / peak;
    if !(600.0..=4000.0).contains(&peak) || edge >= 0.25 {
        return None;
    }
    let mut flux = 0.;
    let mut mass = 0.;
    let mut m = [0., 0.];
    let mut stamp = [0.; 81];
    for (i, s) in patch.into_iter().enumerate() {
        let dx = (i % 9) as i32 - 4;
        let dy = (i / 9) as i32 - 4;
        let r = dx.abs().max(dy.abs());
        let v = (s - sky) / peak;
        stamp[i] = v as f32;
        if r <= 3 {
            flux += (s - sky).max(0.);
        }
        if r <= 2 {
            let w = v.clamp(0., 1.).powi(2);
            mass += w;
            m[0] += w * f64::from(dx);
            m[1] += w * f64::from(dy);
        }
    }
    if flux < 1.45 * peak || flux > 15. * peak {
        return None;
    }
    Some(Spot {
        pixel: [x as u16, y as u16],
        peak: peak as f32,
        flux: flux as f32,
        sky: sky as f32,
        edge: edge as f32,
        moment: m.map(|v| (v / mass) as f32),
        stamp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(image: &mut [f32], x: usize, y: usize, peak: f32) {
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let i = (x as i32 + dx) as usize;
                let j = (y as i32 + dy) as usize;
                image[j * FIELD + i] += peak * (-0.9 * (dx * dx + dy * dy) as f32).exp();
            }
        }
    }

    #[test]
    fn disjoint_stamps_and_borders() {
        let net = Faint::embedded();
        let mut im = vec![115.; FIELD * FIELD];
        put(&mut im, 4, 4, 3200.);
        put(&mut im, 12, 12, 800.);
        put(&mut im, 13, 4, 1000.);
        put(&mut im, 2043, 2043, 15000.);
        put(&mut im, 2035, 2035, 900.);
        put(&mut im, 3, 28, 1000.);
        put(&mut im, 4, 60, 650.);
        let a = net.sources(&im, 15).unwrap();
        assert_eq!(
            a.iter().map(|e| e.pixel).collect::<Vec<_>>(),
            [[13, 4], [4, 60]]
        );
        assert_eq!(a[0].peak, 1000.);
        assert!(a.iter().all(|e| e.position().iter().all(|p| p.is_finite())));
        assert!(a.iter().all(|s| (0.002..0.607).contains(&s.scale)));
        assert!(net.sources(&im, 16).is_err());
        assert!(net.sources(&im[1..], 0).is_err());
    }

    #[test]
    fn median_and_plateau() {
        let mut im = vec![101.; FIELD * FIELD];
        for k in 0..9 {
            im[(FIELD * 6) + 6 + k] = 99.;
            if k < 7 {
                im[(FIELD * 14) + 6 + k] = 99.;
            }
        }
        let i = 10 * FIELD + 10;
        im[i] = 900.;
        im[i + 1] = 900.;
        assert!(maximum(&im, 10, 10, 900.) && maximum(&im, 11, 10, 900.));
        let p = measure(&im, 10, 10).unwrap();
        assert_eq!((p.sky, p.peak), (100., 800.));
        // The other 23 core samples each contribute one unit of squared mass.
        let expected = (800.0 * 800.0 - 1.0) / (2.0 * 800.0 * 800.0 + 23.0);
        assert_eq!(p.moment[0], expected as f32);
        assert!(p.moment[1].abs() < 1.0e-12);
        im[i + 3] = 901.;
        assert!(!maximum(&im, 10, 10, 900.));
        im[i + 4] = 300.;
        assert!(measure(&im, 10, 10).is_none());
    }
}
