//! Source extraction in FITS array order. No identifiers or celestial metadata.

use std::cmp::Ordering;

pub const FIELD: usize = 2048;
pub const EDGE: usize = 9;
pub const STAMP: usize = EDGE * EDGE;
const RAD: usize = EDGE / 2;
const HALF: usize = STAMP / 2;
const NEIGHBOR: usize = 2;
const CELLS: usize = 8;
const PER_CELL: usize = 8;
pub const FINGERPRINT: usize = CELLS * CELLS * PER_CELL;
pub const MAX_SPOTS: usize = 1536;
const FLOOR: f32 = 1500.;
const SAFE_PEAK: f32 = 50000.;
const BOUND: f32 = 1.0e9;

#[derive(Debug, Clone, PartialEq)]
pub struct Spot {
    /// Integer location of the local maximum, in trimmed FFI array order.
    pub pixel: [u16; 2],
    /// Local peak above a background from the outer ring.
    pub peak: f32,
    /// Positive signal in a 7 × 7 aperture.
    pub flux: f32,
    /// Background in electrons per second.
    pub sky: f32,
    /// Highest outer-ring pixel in units of the central signal.
    pub edge: f32,
    /// Classical, squared-intensity center of light in the central 5 × 5 pixels.
    pub moment: [f32; 2],
    /// Row-major, background-subtracted patch divided by the local peak.
    pub stamp: [f32; STAMP],
}

impl Spot {
    fn cell(&self) -> usize {
        let [x, y] = self.pixel.map(usize::from);
        (y / (FIELD / CELLS)) * CELLS + x / (FIELD / CELLS)
    }

    fn isolation(&self) -> f32 {
        // Penalize close blends smoothly. A peak floor limits sensitivity to shot noise.
        self.peak / (1.0 + 16.0 * self.edge)
    }
}

pub struct Pool {
    /// Candidate sources in descending aperture flux, then pixel order.
    pub bright: Vec<Spot>,
    /// Spatially stratified, unsaturated sources for detector identification.
    pub probes: Vec<Spot>,
    /// Count before the flux cap, after all acceptance tests.
    pub accepted: usize,
}

/// Lexicographic tie-breaking on plateaus is independent of vector width.
fn maximum(image: &[f32], center: usize, stride: usize) -> bool {
    let peak = image[center];
    for row in 0..=2 * NEIGHBOR {
        let start = center + row * stride - NEIGHBOR * stride - NEIGHBOR;
        for (i, &v) in image[start..start + 2 * NEIGHBOR + 1].iter().enumerate() {
            if v > peak || (v == peak && start + i < center) {
                return false;
            }
        }
    }
    true
}

fn measure(image: &[f32], x: usize, y: usize, stride: usize) -> Option<Spot> {
    let mut patch = [0f32; STAMP];
    let mut rim = [0f32; 4 * (EDGE - 1)];
    let mut used = 0;
    let mut border = f32::NEG_INFINITY;
    for (j, row) in patch.chunks_exact_mut(EDGE).enumerate() {
        let first = (y + j - RAD) * stride + x - RAD;
        row.copy_from_slice(&image[first..first + EDGE]);
        for (i, &v) in row.iter().enumerate() {
            if j == 0 || j == EDGE - 1 || i == 0 || i == EDGE - 1 {
                rim[used] = v;
                border = border.max(v);
                used += 1;
            }
        }
    }
    // Lower median. A broad sky gradient may be large compared to the faintest sources.
    let sky = *rim
        .select_nth_unstable_by(2 * (EDGE - 1) - 1, f32::total_cmp)
        .1;
    let peak = patch[HALF] - sky;
    if peak < FLOOR {
        return None;
    }
    let edge = (border - sky) / peak;
    if edge > 0.85 {
        return None;
    }

    let (mut flux, mut mass, mut mx, mut my) = (0f32, 0f32, 0f32, 0f32);
    for (i, v) in patch.iter_mut().enumerate() {
        let dx = (i % EDGE) as i32 - RAD as i32;
        let dy = (i / EDGE) as i32 - RAD as i32;
        let r = dx.abs().max(dy.abs());
        let value = *v - sky;
        *v = (value / peak).clamp(-1.0, 2.0);
        if r <= 3 {
            flux += value.max(0.);
        }
        if r <= 2 {
            let w = v.max(0.).powi(2);
            mass += w;
            mx += w * (dx as f32);
            my += w * (dy as f32);
        }
    }
    // Reject single-pixel events and extended or bleeding sources.
    if !(1.45..=15.0).contains(&(flux / peak)) || mass < 1.04 {
        return None;
    }
    Some(Spot {
        pixel: [x as u16, y as u16],
        peak,
        flux,
        sky,
        edge,
        moment: [mx / mass, my / mass],
        stamp: patch,
    })
}

fn by_flux(a: &Spot, b: &Spot) -> Ordering {
    b.flux
        .total_cmp(&a.flux)
        .then_with(|| a.pixel[1].cmp(&b.pixel[1]))
        .then_with(|| a.pixel[0].cmp(&b.pixel[0]))
}

// Keep a bounded set of bright sources even for dense fields or unexpected input.
fn prune(spots: &mut Vec<Spot>) {
    if spots.len() > MAX_SPOTS {
        spots.select_nth_unstable_by(MAX_SPOTS, by_flux);
        spots.truncate(MAX_SPOTS);
    }
}

fn scan(image: &[f32], stride: usize) -> Pool {
    let mut cells: [Vec<Spot>; CELLS * CELLS] = std::array::from_fn(|_| Vec::new());
    let mut bright = Vec::with_capacity(2 * MAX_SPOTS);
    let mut accepted = 0;
    for y in RAD..stride - RAD {
        let row = &image[y * stride..(y + 1) * stride];
        for (x, &v) in row.iter().enumerate().take(stride - RAD).skip(RAD) {
            if v < FLOOR || !maximum(image, y * stride + x, stride) {
                continue;
            }
            let Some(source) = measure(image, x, y, stride) else {
                continue;
            };
            accepted += 1;
            if source.peak <= SAFE_PEAK && source.edge <= 0.18 {
                let cell = &mut cells[source.cell()];
                let key = source.isolation();
                let idx = cell.partition_point(|s| s.isolation() >= key);
                if idx < PER_CELL {
                    cell.insert(idx, source.clone());
                    cell.truncate(PER_CELL);
                }
            }
            bright.push(source);
            if bright.len() == 2 * MAX_SPOTS {
                prune(&mut bright);
            }
        }
    }
    prune(&mut bright);
    bright.sort_unstable_by(by_flux);
    let probes = cells.into_iter().flatten().collect();
    Pool {
        bright,
        probes,
        accepted,
    }
}

pub(crate) fn validate(image: &[f32]) -> Result<(), &'static str> {
    if image.len() != FIELD * FIELD {
        return Err("expected 2048 × 2048 science pixels");
    }
    if image.iter().any(|v| !v.is_finite() || v.abs() > BOUND) {
        return Err("invalid or out-of-range science sample");
    }
    Ok(())
}

/// Validate one science plane and locate brightness peaks. No padding or bad-pixel imputation.
pub fn detect(image: &[f32]) -> Result<Pool, &'static str> {
    validate(image)?;
    Ok(scan(image, FIELD))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(im: &mut [f32], n: usize, x: f32, y: f32, peak: f32) {
        let cx = x.round() as usize;
        let cy = y.round() as usize;
        for j in cy - 4..=cy + 4 {
            for i in cx - 4..=cx + 4 {
                let d = (i as f32 - x).powi(2) + (j as f32 - y).powi(2);
                im[j * n + i] += peak * (-d / 1.5).exp();
            }
        }
    }

    #[test]
    fn isolated_star() {
        let mut im = vec![300.; 32 * 32];
        put(&mut im, 32, 8.15, 15.8, 22000.);
        let pool = scan(&im, 32);
        assert_eq!(
            (pool.accepted, pool.bright.len(), pool.probes.len()),
            (1, 1, 1)
        );
        let spot = &pool.bright[0];
        assert_eq!(spot.pixel, [8, 16]);
        assert_eq!(spot.stamp[HALF], 1.);
        assert!((spot.sky - 300.).abs() < 1.);
        assert!((spot.moment[0] - 0.15).abs() < 0.01);
        assert!((spot.moment[1] + 0.20).abs() < 0.01);
        assert_eq!(pool.bright, pool.probes);
    }

    #[test]
    fn bright_sky_and_bad_events() {
        let mut im = vec![8000.; 64 * 64];
        put(&mut im, 64, 13., 22., 1300.);
        im[40 * 64 + 11] = 96000.;
        for j in 7..51 {
            im[j * 64 + 42] = 110000.;
        }
        assert_eq!(scan(&im, 64).accepted, 0);
        put(&mut im, 64, 32., 36., 95000.);
        let pool = scan(&im, 64);
        assert_eq!(pool.accepted, 1);
        assert!(pool.probes.is_empty());
    }

    #[test]
    fn bounded_selection_and_equal_peaks() {
        let mut im = vec![200.; 128 * 128];
        for j in 0..9 {
            put(&mut im, 128, 10. + j as f32 * 10., 80., 14000.);
        }
        im[80 * 128 + 11] = im[80 * 128 + 10];
        assert!(maximum(&im, 80 * 128 + 10, 128));
        assert!(!maximum(&im, 80 * 128 + 11, 128));
        let pool = scan(&im, 128);
        assert_eq!(pool.accepted, 9);
        assert_eq!(pool.probes.len(), 8);
        assert_eq!(pool.bright[0].pixel, [10, 80]);
        assert_eq!(pool.bright[1].pixel, [20, 80]);
        assert!(pool.probes.iter().all(|p| p.pixel[0] < 90));
    }

    #[test]
    fn reject_bad_input() {
        assert!(detect(&[0.; 42]).is_err());
        let mut im = vec![0.; FIELD * FIELD];
        for v in [f32::INFINITY, f32::NAN, 2.0e9] {
            im[FIELD * FIELD - 1] = v;
            assert!(detect(&im).is_err());
        }
    }

    #[test]
    fn no_area_bias_in_probe_pool() {
        let mut im = vec![0.; FIELD * FIELD];
        for j in 0..CELLS {
            for i in 0..CELLS {
                for k in 0..12 {
                    put(
                        &mut im,
                        FIELD,
                        (256 * i + 10 + k * 10) as f32,
                        (256 * j + 6) as f32,
                        2000. + k as f32 * 100.,
                    );
                }
            }
        }
        let pool = detect(&im).unwrap();
        assert_eq!(pool.accepted, 12 * 64);
        assert_eq!(pool.probes.len(), FINGERPRINT);
        for (i, p) in pool.probes.iter().enumerate() {
            assert_eq!(p.cell(), i / PER_CELL);
            assert!(p.peak > 2399.);
        }
    }
}
