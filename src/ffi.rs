//! Small, explicit ABI for the reproducibility scripts. No ownership crosses the boundary.

use crate::detect::{FINGERPRINT, MAX_SPOTS};
use crate::{FIELD, STAMP, Spot, detect};

const COLUMNS: usize = 8 + STAMP;
const FLOATS: usize = 3 + (MAX_SPOTS + FINGERPRINT) * COLUMNS;

fn write_spot(out: &mut [f32], spot: &Spot) {
    let [x, y] = spot.pixel.map(f32::from);
    let [dx, dy] = spot.moment;
    out[..8].copy_from_slice(&[x, y, spot.peak, spot.flux, spot.sky, spot.edge, dx, dy]);
    out[8..].copy_from_slice(&spot.stamp);
}

/// Write [accepted, bright count, probe count] then the bright and probe matrices.
///
/// # Safety
/// The caller must provide valid, aligned, disjoint pointers covering the given
/// numbers of f32 elements, with exclusive access to the output for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_extract(
    image: *const f32,
    n: usize,
    output: *mut f32,
    size: usize,
) -> i32 {
    if image.is_null() || output.is_null() || n != FIELD * FIELD || size != FLOATS {
        return -1;
    }
    // SAFETY: required by the caller contract, sizes checked above.
    let data = unsafe { std::slice::from_raw_parts(image, n) };
    let Ok(pool) = detect(data) else { return -2 };
    // SAFETY: required by the caller contract, sizes checked above.
    let out = unsafe { std::slice::from_raw_parts_mut(output, size) };
    out[..3].copy_from_slice(&[
        pool.accepted as f32,
        pool.bright.len() as f32,
        pool.probes.len() as f32,
    ]);
    for (row, spot) in out[3..]
        .chunks_exact_mut(COLUMNS)
        .zip(pool.bright.iter().chain(&pool.probes))
    {
        write_spot(row, spot);
    }
    0
}

/// Write the 16 per-probe logits, with the same rows as the probe part of ast_extract.
///
/// # Safety
/// The input and output must be valid, aligned and non-overlapping for the supplied
/// lengths. No other thread may access the output for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_classifier(
    image: *const f32,
    n: usize,
    output: *mut f32,
    size: usize,
) -> i32 {
    if image.is_null() || output.is_null() || n != FIELD * FIELD || size != 16 * FINGERPRINT {
        return -1;
    }
    // SAFETY: caller contract and exact sizes above.
    let data = unsafe { std::slice::from_raw_parts(image, n) };
    let Ok(pool) = detect(data) else {
        return -2;
    };
    // SAFETY: caller contract and exact sizes above.
    let out = unsafe { std::slice::from_raw_parts_mut(output, size) };
    let model = crate::Classifier::embedded();
    for (row, probe) in out.chunks_exact_mut(16).zip(&pool.probes) {
        row.copy_from_slice(&model.scores(probe));
    }
    pool.probes.len() as i32
}
