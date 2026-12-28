//! Pixel-only plate solving for the TESS prime mission.
#![deny(unsafe_op_in_unsafe_fn)]

mod associate;
mod catalog;
mod center;
mod detect;
mod faint;
#[cfg(not(target_arch = "wasm32"))]
mod ffi;
pub mod fits;
mod geometry;
mod identity;
mod net;
mod optics;
mod orient;
mod pairs;
mod rotation;
mod sip;
mod solve;

pub use catalog::{Catalog, MAX_CATALOG_BYTES, Star};
pub use center::{Center, Localizer};
pub use detect::{EDGE, FIELD, Pool, STAMP, Spot, detect};
pub use faint::{Faint, MAX_FAINT, Source};
pub use geometry::{ARCSEC, Axes, FOCAL, MID, RADIUS, V3};
pub use identity::{Classifier, Identity};
pub use optics::{Lens, Plate};
pub use orient::Initial;
pub use pairs::{Anchor, BRIGHT, FAINT, MAX_ANCHORS, Sky, Vote};
pub use solve::{Failure, Method, Solution, Solver, Tie, log_peak};
