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
pub unsafe extern "C" fn ast_open(data: *const u8, n: usize) -> *mut crate::Solver {
    if n > crate::MAX_CATALOG_BYTES || data.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller guarantees the input extent.
    let bytes = unsafe { std::slice::from_raw_parts(data, n) };
    match crate::Solver::from_bytes(bytes) {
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
pub unsafe extern "C" fn ast_close(sky: *mut crate::Solver) {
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
    handle: *const crate::Solver,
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
            &(*handle).sky,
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

pub(crate) const RESULTS: usize = 96 + MAX_SPOTS * 9;

pub(crate) fn report(s: &crate::Solution, index: u32, out: &mut [f64]) {
    out.fill(0.);
    out[..16].copy_from_slice(&[
        1.,
        f64::from(index),
        s.template as f64,
        s.sources as f64,
        s.probes as f64,
        s.initial.anchors as f64,
        s.initial.proposals as f64,
        s.initial.trials as f64,
        s.initial.inliers as f64,
        s.initial.score,
        s.ties.len() as f64,
        s.inliers as f64,
        s.cells as f64,
        s.score,
        0.,
        -1.,
    ]);
    if let Some(id) = &s.identity {
        out[14] = id.margin;
        out[15] = id.sensor as f64;
        out[16..32].copy_from_slice(&id.logits);
    }
    for (i, a) in [(32, s.initial.axes), (41, s.plate.axes)] {
        out[i..i + 3].copy_from_slice(&a.x.array());
        out[i + 3..i + 6].copy_from_slice(&a.y.array());
        out[i + 6..i + 9].copy_from_slice(&a.z.array());
    }
    for (row, coeff) in out[50..92].chunks_exact_mut(2).zip(&s.plate.lens.coeff) {
        row.copy_from_slice(coeff);
    }
    for (row, t) in out[96..].chunks_exact_mut(9).zip(&s.ties) {
        row.copy_from_slice(&[
            f64::from(t.hip),
            t.pixel[0],
            t.pixel[1],
            t.direction.0,
            t.direction.1,
            t.direction.2,
            t.weight,
            t.error,
            f64::from(t.inlier),
        ]);
    }
}

pub(crate) fn method(value: u32) -> Option<crate::Method> {
    use crate::Method::*;
    [
        Hybrid,
        Neural,
        FixedWeight,
        LogPeak,
        Moment,
        Geometric,
        Pooled,
    ]
    .get(value as usize)
    .copied()
}

pub(crate) fn status(failure: crate::Failure) -> i32 {
    match failure {
        crate::Failure::Pixels => -2,
        crate::Failure::TooFewStars => 1,
        crate::Failure::NoIdentity => 2,
        crate::Failure::NoOrientation => 3,
        crate::Failure::Underconstrained => 4,
    }
}

/// Write a plate solution and correspondences to caller-owned memory.
///
/// # Safety
/// The handle must be live. All buffers must be aligned, disjoint, valid for the
/// supplied element counts and separate from the handle. Exclusive write access
/// to the result must be retained for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_solve(
    handle: *const crate::Solver,
    image: *const f32,
    n: usize,
    index: u32,
    out: *mut f64,
    size: usize,
) -> i32 {
    if handle.is_null() || image.is_null() || out.is_null() || n != FIELD * FIELD || size != RESULTS
    {
        return -1;
    }
    let Some(which) = method(index) else {
        return -1;
    };
    // SAFETY: caller contract and size checks above.
    let (solver, values, output) = unsafe {
        (
            &*handle,
            std::slice::from_raw_parts(image, n),
            std::slice::from_raw_parts_mut(out, size),
        )
    };
    match solver.compare(values, which) {
        Ok(solution) => {
            report(&solution, index, output);
            0
        }
        Err(e) => {
            output.fill(0.);
            status(e)
        }
    }
}

/// Export a WCS from a solved frame (nine axis components, template, geometry).
///
/// # Safety
/// The caller must provide a valid aligned input and a separate, exclusively
/// writable output byte buffer of the stated capacity for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_sip(
    data: *const f64,
    n: usize,
    index: usize,
    raw: u32,
    out: *mut u8,
    cap: usize,
) -> i32 {
    if data.is_null() || n != 9 || out.is_null() || cap != 8192 || raw > 1 {
        return -1;
    }
    let Some(lens) = crate::Lens::prior(index) else {
        return -1;
    };
    // SAFETY: caller contract and exact sizes above.
    let (v, buf) = unsafe {
        (
            std::slice::from_raw_parts(data, n),
            std::slice::from_raw_parts_mut(out, cap),
        )
    };
    let axis = |i: usize| crate::V3(v[i], v[i + 1], v[i + 2]);
    let axes = crate::Axes {
        x: axis(0),
        y: axis(3),
        z: axis(6),
    };
    let plate = crate::Plate { axes, lens };
    let Ok(cards) = plate.sip(raw == 1) else {
        return -2;
    };
    if cards.len() > cap {
        return -3;
    }
    buf[..cards.len()].copy_from_slice(cards.as_bytes());
    cards.len() as i32
}

/// Evaluate the optional faint-source readout without changing any plate.
/// Rows contain x, y, peak, flux, sky, edge, moment x/y, offset x/y and scale.
///
/// # Safety
/// The f32 arrays must be aligned, disjoint, valid for the stated lengths and
/// the output must be exclusively writable for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ast_faint(
    image: *const f32,
    n: usize,
    sensor: usize,
    output: *mut f32,
    size: usize,
) -> i32 {
    if image.is_null()
        || output.is_null()
        || n != FIELD * FIELD
        || size != 11 * crate::MAX_FAINT
        || sensor >= 16
    {
        return -1;
    }
    // SAFETY: caller contract and array extents above.
    let (im, out) = unsafe {
        (
            std::slice::from_raw_parts(image, n),
            std::slice::from_raw_parts_mut(output, size),
        )
    };
    let Ok(sources) = crate::Faint::embedded().sources(im, sensor) else {
        return -2;
    };
    for (p, s) in out.chunks_exact_mut(11).zip(&sources) {
        p[..2].copy_from_slice(&s.pixel.map(f32::from));
        p[2..6].copy_from_slice(&[s.peak, s.flux, s.sky, s.edge]);
        p[6..8].copy_from_slice(&s.moment);
        p[8..10].copy_from_slice(&s.offset);
        p[10] = s.scale;
    }
    sources.len() as i32
}
