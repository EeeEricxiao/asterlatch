//! Project a single pixel, or locate a sky direction, without any FITS metadata.
//! Run with stars.acat and the 2048 × 2048 sample.f32 from a release.

use asterlatch_core::{MAX_CATALOG_BYTES, MID, Solver, V3, fits};
use std::error::Error;
use std::fs::File;
use std::io::Read;

fn bounded(path: &std::ffi::OsStr, limit: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("input exceeds the allowed size".into());
    }
    Ok(bytes)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [catalog, plane] = args.as_slice() else {
        return Err("expected paths to stars.acat and a trimmed .f32 image".into());
    };
    // Build the read-only index once. Multiple images can share this same solver.
    let solver = Solver::from_bytes(&bounded(catalog, MAX_CATALOG_BYTES)?)?;
    let image = fits::Image::raw(&bounded(plane, fits::RAW_BYTES)?)?;
    let solution = solver.solve(&image.pixels)?;
    let sky = solution.plate.direction([MID, MID]);
    let [ra, dec] = sky.angles().ok_or("missing direction")?;
    println!(
        "Center {ra:.7} deg, {dec:.7} deg, {} inliers",
        solution.inliers
    );

    // A projected ray can be outside the image even if projection succeeds.
    let ray = V3::radec(121.66, -17.29).ok_or("bad sky position")?;
    if let Some([x, y]) = solution.plate.pixel(ray)
        && [x, y].iter().all(|v| (0.0..=2047.0).contains(v))
    {
        println!("Query at ({x:.4}, {y:.4})");
    } else {
        println!("Outside the measured field");
    }
    Ok(())
}
