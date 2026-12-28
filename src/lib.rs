//! Pixel-only plate solving for the TESS prime mission.
#![deny(unsafe_op_in_unsafe_fn)]

mod center;
mod detect;
mod ffi;
mod identity;
mod net;

pub use identity::{Classifier, Identity};

pub use center::{Center, Localizer};
pub use detect::{EDGE, FIELD, Pool, STAMP, Spot, detect};
