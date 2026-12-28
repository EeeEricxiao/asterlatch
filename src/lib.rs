//! Pixel-only plate solving for the TESS prime mission.
#![deny(unsafe_op_in_unsafe_fn)]

mod catalog;
mod center;
pub use catalog::{Catalog, MAX_CATALOG_BYTES, Star};
mod detect;
mod ffi;
mod geometry;
mod optics;
mod orient;
pub use orient::Initial;
mod pairs;
pub use geometry::{ARCSEC, Axes, FOCAL, MID, RADIUS, V3};
pub use optics::{Lens, Plate};
pub use pairs::{Anchor, BRIGHT, FAINT, MAX_ANCHORS, Sky, Vote};
mod identity;
mod net;

pub use identity::{Classifier, Identity};

pub use center::{Center, Localizer};
pub use detect::{EDGE, FIELD, Pool, STAMP, Spot, detect};
