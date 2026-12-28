//! Blind registration. The only observation input is a single calibrated pixel plane.

use std::fmt;

use crate::associate::{Association, chord, location};
use crate::rotation::{self, Constraint};
use crate::{Classifier, Identity, Initial, Lens, Localizer, Plate, Pool, Sky, Spot, V3, detect};

const MIN_TIES: usize = 24;
const MIN_CELLS: usize = 8;
const INLIER: f64 = 0.55;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// Spatial classifier, gated neural localization and log peak ensemble for pointing.
    #[default]
    Hybrid,
    /// Same model, use the gated neural center directly in the fit.
    Neural,
    /// Omit learned reliability weighting in the hybrid fit.
    FixedWeight,
    /// Same detector network with classical one-dimensional log peaks.
    LogPeak,
    /// Same detector network with squared-intensity center of light.
    Moment,
    /// No networks. Try two optical families and score all eight chips in each.
    Geometric,
    /// No networks. Keep the winning family template without resolving the detector.
    Pooled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Pixels,
    TooFewStars,
    NoIdentity,
    NoOrientation,
    Underconstrained,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pixels => "invalid pixel plane",
            Self::TooFewStars => "insufficient compact sources",
            Self::NoIdentity => "insufficient detector probes",
            Self::NoOrientation => "no consistent bright-star orientation",
            Self::Underconstrained => "insufficient independent support across the detector",
        })
    }
}

impl std::error::Error for Failure {}

#[derive(Debug, Clone)]
pub struct Tie {
    /// Unique catalog identifier.
    pub hip: u32,
    pub direction: V3,
    /// Fitted image position, zero-based in trimmed pixel coordinates.
    pub pixel: [f64; 2],
    /// Residual in chord length times the nominal focal length.
    pub error: f64,
    /// Photometric, isolation and reliability factor before robust reweighting.
    pub weight: f64,
    pub inlier: bool,
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub plate: Plate,
    pub method: Method,
    /// 0..15 for individual templates, 16..17 for the pooled control.
    pub template: usize,
    pub identity: Option<Identity>,
    pub initial: Initial,
    pub sources: usize,
    pub probes: usize,
    pub ties: Vec<Tie>,
    pub inliers: usize,
    pub cells: usize,
    pub score: f64,
}

impl Solution {
    pub fn sensor(&self) -> Option<usize> {
        (self.template < 16).then_some(self.template)
    }
    pub fn camera_ccd(&self) -> Option<(usize, usize)> {
        self.sensor().map(|s| (s / 4 + 1, s % 4 + 1))
    }
}

/// Quadratic interpolation of log intensity along each axis independently.
/// A plateau has no usable curvature and receives zero displacement.
pub fn log_peak(spot: &Spot) -> [f32; 2] {
    [1, 9].map(|step| {
        let l = spot.stamp[40 - step].clamp(1e-4, 1.).ln();
        let r = spot.stamp[40 + step].clamp(1e-4, 1.).ln();
        ((l - r) / (2. * (l + r).min(-1e-6))).clamp(-0.5, 0.5)
    })
}

struct FitInput<'a> {
    pool: &'a Pool,
    pairs: &'a [Association],
    method: Method,
    initial: Initial,
    id: Option<Identity>,
}

/// Read-only state, reusable across images or threads.
pub struct Solver {
    pub sky: Sky,
    detector: Classifier,
    localizer: Localizer,
}

impl Solver {
    pub fn new(sky: Sky) -> Self {
        Self {
            sky,
            detector: Classifier::embedded(),
            localizer: Localizer::embedded(),
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        Ok(Self::new(Sky::from_bytes(bytes)?))
    }

    pub fn solve(&self, pixels: &[f32]) -> Result<Solution, Failure> {
        self.compare(pixels, Method::Hybrid)
    }

    /// A research entry point. The same measurements feed all methods.
    pub fn compare(&self, pixels: &[f32], method: Method) -> Result<Solution, Failure> {
        let pool = detect(pixels).map_err(|_| Failure::Pixels)?;
        if pool.bright.len() < MIN_TIES {
            return Err(Failure::TooFewStars);
        }
        if matches!(method, Method::Geometric | Method::Pooled) {
            return self.enumerate(&pool, method);
        }
        if pool.probes.len() < 16 {
            return Err(Failure::NoIdentity);
        }
        let id = self
            .detector
            .predict(&pool.probes)
            .ok_or(Failure::NoIdentity)?;
        let index = id.sensor;
        let lens = Lens::prior(index).ok_or(Failure::NoIdentity)?;
        let initial = self
            .sky
            .orient(&pool.bright, &lens)
            .ok_or(Failure::NoOrientation)?;
        let pairs = self.sky.associate(
            &pool.bright,
            &Plate {
                axes: initial.axes,
                lens,
            },
        );
        let input = FitInput {
            pool: &pool,
            pairs: &pairs,
            method,
            initial,
            id: Some(id),
        };
        self.refine(&input, index, lens)
            .ok_or(Failure::Underconstrained)
    }

    fn enumerate(&self, pool: &Pool, method: Method) -> Result<Solution, Failure> {
        let mut best: Option<Solution> = None;
        let mut failure = Failure::NoOrientation;
        for parity in 0..2 {
            let lens = Lens::prior(16 + parity).unwrap();
            let Some(initial) = self.sky.orient(&pool.bright, &lens) else {
                continue;
            };
            failure = Failure::Underconstrained;
            let pairs = self.sky.associate(
                &pool.bright,
                &Plate {
                    axes: initial.axes,
                    lens,
                },
            );
            let input = FitInput {
                pool,
                pairs: &pairs,
                method,
                initial,
                id: None,
            };
            let indices = if method == Method::Pooled {
                16 + parity..18
            } else {
                parity..16
            };
            for index in indices.step_by(2) {
                if let Some(s) = self.refine(&input, index, Lens::prior(index).unwrap())
                    && best
                        .as_ref()
                        .is_none_or(|candidate| s.score > candidate.score)
                {
                    best = Some(s);
                }
            }
        }
        best.ok_or(failure)
    }

    fn center(&self, s: &Spot, method: Method, sensor: usize) -> Option<([f32; 2], f64)> {
        let classical_weight = 1. / (1. + (f64::from(s.peak) / 90000.).powi(6));
        match method {
            Method::Geometric | Method::Pooled | Method::LogPeak => {
                Some((log_peak(s), classical_weight))
            }
            Method::Moment => Some((s.moment, classical_weight)),
            _ => {
                let n = self.localizer.locate(s, sensor)?;
                let pos = if method == Method::Neural {
                    n.offset
                } else {
                    let log = log_peak(s);
                    std::array::from_fn(|i| 0.5 * (log[i] + n.offset[i]))
                };
                let weight = if method == Method::FixedWeight {
                    classical_weight
                } else {
                    1. / (1. + (f64::from(n.scale) / 0.012).powi(2))
                };
                Some((pos, weight))
            }
        }
    }

    fn refine(&self, input: &FitInput<'_>, index: usize, lens: Lens) -> Option<Solution> {
        if input.pairs.len() < MIN_TIES {
            return None;
        }
        let mut ties = Vec::with_capacity(input.pairs.len());
        let mut constraints = Vec::with_capacity(input.pairs.len());
        for pair in input.pairs {
            let spot = &input.pool.bright[pair.spot];
            let star = &self.sky.entries()[pair.star];
            let (offset, w) = self.center(spot, input.method, index)?;
            let pixel = location(spot, offset);
            let ray = V3::ray(lens.tangent(pixel));
            let weight =
                w / (1. + (pair.phot / 0.30).powi(2)) / (1. + (f64::from(spot.edge) / 0.2).powi(2));
            constraints.push(Constraint {
                ray,
                target: star.direction,
                weight,
            });
            ties.push(Tie {
                hip: star.hip,
                direction: star.direction,
                pixel,
                error: 0.,
                weight,
                inlier: false,
            });
        }
        let axes = rotation::fit(input.initial.axes, &constraints)?;
        let mut inliers = 0;
        let mut score = 0.;
        let mut mask = 0u16;
        for (tie, p) in ties.iter_mut().zip(constraints) {
            tie.error = chord(axes.apply(p.ray), p.target);
            tie.inlier = tie.error < INLIER;
            if tie.inlier {
                inliers += 1;
                score += 1. / (1. + (tie.error / 0.15).powi(2));
                let [x, y] = tie.pixel.map(|v| (v as usize / 512).min(3));
                mask |= 1 << (4 * y + x);
            }
        }
        let cells = mask.count_ones() as usize;
        if inliers < MIN_TIES || cells < MIN_CELLS || inliers * 2 < ties.len() {
            return None;
        }
        Some(Solution {
            plate: Plate { axes, lens },
            method: input.method,
            template: index,
            identity: input.id.clone(),
            initial: input.initial,
            sources: input.pool.accepted,
            probes: input.pool.probes.len(),
            ties,
            inliers,
            cells,
            score,
        })
    }
}
