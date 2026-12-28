//! Photometric and geometric rejection before the local attitude fit.

use crate::orient::brightness;
use crate::{Plate, Sky, Spot, V3};

const RADIUS: f64 = 3.5;
const MAGNITUDE: i32 = 450;
const FRONT: f64 = 0.98;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Association {
    pub spot: usize,
    pub star: usize,
    pub phot: f64,
}

struct Projected {
    idx: usize,
    uv: [f64; 2],
    mmag: i16,
}

fn choose(points: &[Projected], x: f64, y: f64, m: i16) -> Option<(usize, f64, f64)> {
    let i = points.partition_point(|p| p.uv[0] < x - RADIUS);
    let mut best = None;
    let mut cost = f64::INFINITY;
    for p in &points[i..] {
        let dx = p.uv[0] - x;
        if dx > RADIUS {
            break;
        }
        let dy = p.uv[1] - y;
        let sep = dx * dx + dy * dy;
        let dm = i32::from(m) - i32::from(p.mmag);
        if sep > RADIUS * RADIUS || dm.abs() > MAGNITUDE {
            continue;
        }
        let phot = f64::from(dm) * 0.001;
        let penalty = sep + 4. * phot * phot;
        if penalty < cost {
            cost = penalty;
            best = Some((p.idx, phot, penalty));
        }
    }
    best
}

pub(crate) fn location(spot: &Spot, offset: [f32; 2]) -> [f64; 2] {
    std::array::from_fn(|i| f64::from(spot.pixel[i]) + f64::from(offset[i]))
}

pub(crate) fn chord(a: V3, b: V3) -> f64 {
    (a - b).norm() * crate::FOCAL
}

impl Sky {
    /// A common first-pass centroid keeps the association policy identical
    /// across subpixel methods. Competing detections cannot claim the same star.
    pub(crate) fn associate(&self, bright: &[Spot], initial: &Plate) -> Vec<Association> {
        let mut projected = Vec::new();
        for (idx, s) in self.entries().iter().enumerate() {
            if s.direction.dot(initial.axes.z) < FRONT {
                continue;
            }
            if let Some(uv) = initial.axes.project(s.direction)
                && uv[0].abs() <= 1150.
                && uv[1].abs() <= 1150.
            {
                projected.push(Projected {
                    idx,
                    uv,
                    mmag: s.mmag,
                });
            }
        }
        projected.sort_by(|a, b| a.uv[0].total_cmp(&b.uv[0]));
        let mut matches = Vec::new();
        for (spot, s) in bright.iter().enumerate() {
            if s.edge > 0.3 {
                continue;
            }
            let [x, y] = initial.lens.tangent(location(s, s.moment));
            if let Some((star, phot, cost)) = choose(&projected, x, y, brightness(s.flux)) {
                matches.push((cost, Association { spot, star, phot }));
            }
        }
        matches.sort_by(|a, b| a.1.star.cmp(&b.1.star).then_with(|| a.0.total_cmp(&b.0)));
        matches.dedup_by_key(|v| v.1.star);
        matches.into_iter().map(|(_, v)| v).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photometry_breaks_blends() {
        let field = [
            Projected {
                idx: 1,
                uv: [-1., 1.],
                mmag: 7400,
            },
            Projected {
                idx: 2,
                uv: [0., 0.],
                mmag: 6100,
            },
            Projected {
                idx: 3,
                uv: [0.1, 0.],
                mmag: 6300,
            },
        ];
        assert_eq!(choose(&field, 0., 0., 6300).unwrap().0, 3);
        assert_eq!(choose(&field, 0., 0., 6100).unwrap().0, 2);
        assert_eq!(choose(&field, 0., 0., 7400).unwrap().0, 1);
        assert!(choose(&field, 4., 0., 6300).is_none());
        assert!(choose(&field, 0., 0., 8100).is_none());
    }
}
