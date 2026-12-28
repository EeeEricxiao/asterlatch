//! Small, explicit ABI for the reproducibility scripts. Sky handles must be freed by ast_close.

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

/// Evaluate an explicitly supplied detector for a research control. This is not
/// the blind solver interface. Output rows are [dx, dy, raw_dx, raw_dy, scale].
///
/// # Safety
/// The two f32 buffers must be aligned, disjoint and valid for their stated sizes.
/// The output must be exclusively accessible for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_centroids(
    image: *const f32,
    n: usize,
    sensor: usize,
    output: *mut f32,
    size: usize,
) -> i32 {
    if image.is_null()
        || output.is_null()
        || n != FIELD * FIELD
        || size != 5 * MAX_SPOTS
        || sensor >= 16
    {
        return -1;
    }
    // SAFETY: caller contract and exact sizes above.
    let data = unsafe { std::slice::from_raw_parts(image, n) };
    let Ok(pool) = detect(data) else {
        return -2;
    };
    // SAFETY: caller contract and exact sizes above.
    let out = unsafe { std::slice::from_raw_parts_mut(output, size) };
    let model = crate::Localizer::embedded();
    for (row, star) in out.chunks_exact_mut(5).zip(&pool.bright) {
        let Some(c) = model.locate(star, sensor) else {
            return -3;
        };
        row[..2].copy_from_slice(&c.offset);
        row[2..4].copy_from_slice(&c.learned);
        row[4] = c.scale;
    }
    pool.bright.len() as i32
}

/// Create a reusable pair index. Returns null on a malformed catalog.
///
/// # Safety
/// The catalog must be valid for reading n bytes. Call ast_close exactly once on
/// each non-null result, after all uses of this handle have ended.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_open(data: *const u8, n: usize) -> *mut crate::Sky {
    if n > crate::MAX_CATALOG_BYTES || data.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees the input extent.
    let bytes = unsafe { std::slice::from_raw_parts(data, n) };
    match crate::Sky::from_bytes(bytes) {
        Ok(sky) => Box::into_raw(Box::new(sky)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Release an index returned by ast_open.
///
/// # Safety
/// The handle is null or the exact, still-owned result of ast_open. No references
/// to that handle may remain and no parallel call may be using it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_close(sky: *mut crate::Sky) {
    if !sky.is_null() {
        // SAFETY: exclusive ownership transferred by the caller.
        drop(unsafe { Box::from_raw(sky) });
    }
}

/// Evaluate the coarse pair solution in isolation. No pointing or sensor input.
///
/// # Safety
/// The handle must be live and shared for this call. The two arrays must be
/// aligned, valid for the given lengths and disjoint from each other and the
/// index. The output must be exclusively accessible throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_initial(
    handle: *const crate::Sky,
    image: *const f32,
    n: usize,
    out: *mut f64,
    size: usize,
) -> i32 {
    if handle.is_null() || image.is_null() || n != FIELD * FIELD || out.is_null() || size != 18 {
        return -1;
    }
    // SAFETY: caller guarantees lifetime, sizes and disjoint memory.
    let (sky, values, output) = unsafe {
        (
            &*handle,
            std::slice::from_raw_parts(image, n),
            std::slice::from_raw_parts_mut(out, size),
        )
    };
    let Ok(pool) = detect(values) else {
        return -2;
    };
    let Some(id) = crate::Classifier::embedded().predict(&pool.probes) else {
        return 1;
    };
    let lens = crate::Lens::prior(id.sensor).unwrap();
    output[0] = sky.voter_count() as f64;
    output[1] = sky.pair_count() as f64;
    output[2] = id.sensor as f64;
    output[3] = id.margin;
    let Some(v) = sky.orient(&pool.bright, &lens) else {
        return 2;
    };
    output[4..9].copy_from_slice(&[
        v.anchors as f64,
        v.proposals as f64,
        v.trials as f64,
        v.inliers as f64,
        v.score,
    ]);
    output[9..12].copy_from_slice(&v.axes.x.array());
    output[12..15].copy_from_slice(&v.axes.y.array());
    output[15..18].copy_from_slice(&v.axes.z.array());
    0
}
