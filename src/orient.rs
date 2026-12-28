//! From pair votes to a rigid orientation hypothesis.
//!
//! Every eligible pair of assignments gets a chance. Keep at most one vote per
//! observation and catalog row when counting geometric support.

use crate::{Anchor, Axes, BRIGHT, FAINT, FOCAL, Lens, MAX_ANCHORS, Sky, Spot, V3, Vote};

const MIN_BASELINE: f64 = 300.;
const CONSENSUS_RADIUS: f64 = 1.8;
const MIN_SUPPORT: usize = 6;
const TOLERANCE: f64 = 0.8;

#[derive(Clone, Copy, Debug)]
pub struct Initial {
    pub axes: Axes,
    pub anchors: usize,
    pub proposals: usize,
    pub trials: usize,
    pub inliers: usize,
    pub score: f64,
}

pub(crate) fn brightness(flux: f32) -> i16 {
    ((20.57 - 2.5 * f64::from(flux).log10()) * 1000.).round() as i16
}

fn select(bright: &[Spot], lens: &Lens) -> Vec<Anchor> {
    let mut peaks: Vec<_> = bright
        .iter()
        .filter_map(|s| {
            let mmag = brightness(s.flux);
            if !(BRIGHT..=FAINT).contains(&mmag) {
                return None;
            }
            // Avoid saturated wings. When there are many anchors, stay close to the
            // reliable center of this brightness interval.
            let key = f64::from((mmag - 6120).abs()) + f64::from(s.edge) * 800.;
            let p = std::array::from_fn(|i| f64::from(s.pixel[i]) + f64::from(s.moment[i]));
            let ray = V3::ray(lens.tangent(p));
            Some((key, Anchor { ray, mmag }))
        })
        .collect();
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    peaks.into_iter().take(MAX_ANCHORS).map(|p| p.1).collect()
}

#[derive(Clone, Copy)]
struct Pair {
    from: V3,
    to: V3,
    observed: u64,
    star: u128,
}

fn assignments(sky: &Sky, anchors: &[Anchor], votes: &[Vote]) -> Vec<Pair> {
    let mut seen = Vec::new();
    votes
        .iter()
        .map(|v| {
            let slot = seen.iter().position(|&s| s == v.star).unwrap_or_else(|| {
                seen.push(v.star);
                seen.len() - 1
            });
            Pair {
                from: anchors[v.anchor].ray,
                to: sky.entries()[v.star].direction,
                observed: 1u64 << v.anchor,
                star: 1u128 << slot,
            }
        })
        .collect()
}

fn evaluate(r: &Axes, assignments: &[Pair]) -> (usize, f64) {
    let mut accepted = 0;
    let mut score = 0.;
    let mut rows = 0u128;
    let mut points = 0u64;
    for a in assignments {
        if (points & a.observed) != 0 || (rows & a.star) != 0 {
            continue;
        }
        let e = r.apply(a.from) - a.to;
        let q = e.dot(e) * (FOCAL * FOCAL) / (CONSENSUS_RADIUS * CONSENSUS_RADIUS);
        if q >= 1. {
            continue;
        }
        rows |= a.star;
        points |= a.observed;
        accepted += 1;
        score += 1. - q;
    }
    (accepted, score)
}

fn consensus(n: usize, pairs: &[Pair]) -> Option<Initial> {
    let mut best = Initial {
        axes: Axes::IDENTITY,
        anchors: n,
        proposals: pairs.len(),
        trials: 0,
        inliers: 0,
        score: 0.,
    };
    for (i, a) in pairs.iter().enumerate() {
        for b in &pairs[i + 1..] {
            if a.observed == b.observed || a.star == b.star {
                continue;
            }
            let baseline = (a.from - b.from).norm() * FOCAL;
            if baseline < MIN_BASELINE || (baseline - (a.to - b.to).norm() * FOCAL).abs() > 1.5 {
                continue;
            }
            let Some(axes) = Axes::align([a.from, b.from], [a.to, b.to]) else {
                continue;
            };
            let (inliers, score) = evaluate(&axes, pairs);
            best.trials += 1;
            if inliers >= MIN_SUPPORT && score > best.score {
                best.axes = axes;
                best.inliers = inliers;
                best.score = score;
            }
        }
    }
    (best.inliers >= MIN_SUPPORT && best.score >= 4.5).then_some(best)
}

impl Sky {
    /// Find a coarse orientation for one candidate optical template.
    /// The later full-catalog refinement is still required before accepting a solution.
    pub fn orient(&self, bright: &[Spot], lens: &Lens) -> Option<Initial> {
        let anchors = select(bright, lens);
        if anchors.len() < MIN_SUPPORT {
            return None;
        }
        let votes = self.vote(&anchors, TOLERANCE).ok()?;
        let pairs = assignments(self, &anchors, &votes);
        consensus(anchors.len(), &pairs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> (Axes, Vec<Pair>) {
        let axes = Axes::new(V3::radec(354., -76.).unwrap(), V3(0., 1., 0.)).unwrap();
        let matches = (0..10)
            .map(|i| {
                let from = V3::ray([
                    ((1033 * i) % 1841) as f64 - 900.,
                    ((731 * i) % 1227) as f64 - 500.,
                ]);
                Pair {
                    from,
                    to: axes.apply(from),
                    observed: 1 << i,
                    star: 1 << i,
                }
            })
            .collect();
        (axes, matches)
    }

    #[test]
    fn exact_and_wrong_correspondences() {
        let (axes, mut matches) = scene();
        matches[3].to = V3::radec(55., 5.).unwrap();
        matches[6].to = V3::radec(75., -90.).unwrap();
        let f = consensus(10, &matches).unwrap();
        assert_eq!(f.inliers, 8);
        assert!(f.axes.x.arcseconds(axes.x).unwrap() < 1e-7);
        assert!(f.axes.z.arcseconds(axes.z).unwrap() < 1e-7);
        assert!(consensus(5, &matches[..5]).is_none());
    }

    #[test]
    fn distinct_witnesses() {
        let (axes, mut pairs) = scene();
        pairs[3].observed = pairs[0].observed;
        pairs[4].star = pairs[1].star;
        assert_eq!(evaluate(&axes, &pairs).0, 8);
        assert!(consensus(10, &[pairs[0]; 8]).is_none());
    }
}
