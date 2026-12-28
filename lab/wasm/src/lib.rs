//! Browser worker bridge. Wasm owns the buffers and every allocation.
//! JS passes lengths and selectors, never arbitrary addresses to Rust.
//! Copy returned views before calling another export, which can grow memory.

use core_sky::fits::{self, Image, PREFIX_LIMIT};
use core_sky::{Classifier, Failure, Faint, MAX_CATALOG_BYTES, Method, Solution, Solver, detect};
use std::cell::RefCell;

#[derive(Default)]
struct State {
    staging: Vec<u8>,
    sky: Option<Solver>,
    image: Option<Image>,
    solution: Option<Solution>,
    values: Vec<f64>,
    product: Vec<u8>,
}

thread_local! {
    static STATE:RefCell<State>=RefCell::default();
}

impl State {
    fn invalidate(&mut self) {
        self.solution = None;
        self.values.clear();
        self.product.clear();
    }

    fn fail(&mut self, s: &str) -> i32 {
        self.product.clear();
        self.product.extend_from_slice(s.as_bytes());
        -1
    }

    fn open(&mut self) -> i32 {
        self.invalidate();
        self.sky = None;
        if self.staging.len() > MAX_CATALOG_BYTES {
            return self.fail("invalid star table size");
        }
        match Solver::from_bytes(&self.staging) {
            Ok(s) => {
                self.sky = Some(s);
                0
            }
            Err(e) => self.fail(e),
        }
    }

    fn load(&mut self, raw: u32) -> i32 {
        self.invalidate();
        self.image = None;
        let res = match raw {
            0 => Image::fits(&self.staging),
            1 => Image::raw(&self.staging),
            _ => return self.fail("unexpected image mode"),
        };
        self.staging = Vec::new();
        match res {
            Ok(im) => {
                let code = i32::from(im.layout.full()) + 2 * i32::from(im.checked);
                self.image = Some(im);
                code
            }
            Err(e) => self.fail(e),
        }
    }

    fn solve(&mut self, method: u32) -> i32 {
        self.invalidate();
        let m = match method {
            0 => Method::Hybrid,
            1 => Method::Neural,
            2 => Method::FixedWeight,
            3 => Method::LogPeak,
            4 => Method::Moment,
            5 => Method::Geometric,
            6 => Method::Pooled,
            _ => return self.fail("unknown plate method"),
        };
        let (Some(sky), Some(image)) = (&self.sky, &self.image) else {
            return self.fail("load both catalog and image");
        };
        let solved = match sky.compare(&image.pixels, m) {
            Ok(s) => s,
            Err(e) => {
                self.fail(&e.to_string());
                return match e {
                    Failure::Pixels => 1,
                    Failure::TooFewStars => 2,
                    Failure::NoIdentity => 3,
                    Failure::NoOrientation => 4,
                    Failure::Underconstrained => 5,
                };
            }
        };
        let out = &mut self.values;
        let origin = solved.plate.center().angles().unwrap();
        let init = solved.initial;
        out.extend_from_slice(&[
            1.,
            solved.template as f64,
            solved.sources as f64,
            solved.probes as f64,
            init.anchors as f64,
            init.proposals as f64,
            init.trials as f64,
            init.inliers as f64,
            solved.ties.len() as f64,
            solved.inliers as f64,
            solved.cells as f64,
            solved.identity.as_ref().map_or(-1., |i| i.margin),
            origin[0],
            origin[1],
            sky.sky.pair_count() as f64,
            sky.sky.entries().len() as f64,
        ]);
        out.extend_from_slice(&solved.identity.as_ref().map_or([0.; 16], |i| i.logits));
        let axes = solved.plate.axes;
        for axis in [axes.x, axes.y, axes.z] {
            out.extend_from_slice(&axis.array());
        }
        for c in solved.plate.lens.coeff {
            out.extend_from_slice(&c);
        }
        for axis in [init.axes.x, init.axes.y, init.axes.z] {
            out.extend_from_slice(&axis.array());
        }
        out.resize(96, 0.);
        for t in &solved.ties {
            let actual = solved.plate.direction(t.pixel);
            let [a, d] = actual.angles().unwrap();
            let [u, v] = t.direction.angles().unwrap();
            let Some(q) = solved.plate.pixel(t.direction) else {
                self.values.clear();
                return self.fail("non-invertible reference direction");
            };
            out.extend_from_slice(&[
                f64::from(t.hip),
                t.pixel[0],
                t.pixel[1],
                q[0],
                q[1],
                a,
                d,
                u,
                v,
                t.error,
                actual.arcseconds(t.direction).unwrap(),
                t.weight,
                f64::from(t.inlier),
            ]);
        }
        self.solution = Some(solved);
        0
    }

    fn probes(&mut self) -> i32 {
        self.values.clear();
        let Some(im) = &self.image else {
            return self.fail("no image");
        };
        let Ok(pool) = detect(&im.pixels) else {
            return self.fail("invalid image");
        };
        let model = Classifier::embedded();
        for p in &pool.probes {
            self.values.extend_from_slice(&[
                f64::from(p.pixel[0]),
                f64::from(p.pixel[1]),
                f64::from(p.peak),
                f64::from(p.flux),
            ]);
            self.values
                .extend_from_slice(&model.scores(p).map(f64::from));
        }
        pool.probes.len() as i32
    }

    fn sources(&mut self) -> i32 {
        self.values.clear();
        let (Some(img), Some(s)) = (&self.image, &self.solution) else {
            return self.fail("solve an image first");
        };
        let Some(sensor) = s.sensor() else {
            return self.fail("no individual detector");
        };
        let rows = match Faint::embedded().sources(&img.pixels, sensor) {
            Ok(rows) => rows,
            Err(e) => return self.fail(e),
        };
        for p in &rows {
            let [x, y] = p.position();
            let [ra, dec] = s.plate.direction([x, y]).angles().unwrap();
            self.values.extend_from_slice(&[
                x,
                y,
                ra,
                dec,
                f64::from(p.peak),
                f64::from(p.flux),
                f64::from(p.sky),
                f64::from(p.edge),
                f64::from(p.scale),
            ]);
        }
        rows.len() as i32
    }

    fn export(&mut self, mode: u32) -> i32 {
        let (Some(im), Some(s)) = (&self.image, &self.solution) else {
            return self.fail("solve an image first");
        };
        let output = match mode {
            0 => s.plate.sip(im.layout.full()).map(String::into_bytes),
            1 => s.plate.sip(false).map(String::into_bytes),
            2 => fits::write(&im.pixels, &s.plate),
            _ => return self.fail("unknown output"),
        };
        match output {
            Ok(bytes) => {
                self.product = bytes;
                0
            }
            Err(e) => self.fail(e),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn stage(n: usize) -> *mut u8 {
    STATE.with_borrow_mut(|w| {
        w.staging.clear();
        if n == 0 || n > PREFIX_LIMIT {
            return std::ptr::null_mut();
        }
        w.staging.resize(n, 0);
        w.staging.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn open_sky() -> i32 {
    STATE.with_borrow_mut(State::open)
}
#[unsafe(no_mangle)]
pub extern "C" fn load_image(raw: u32) -> i32 {
    STATE.with_borrow_mut(|w| w.load(raw))
}
#[unsafe(no_mangle)]
pub extern "C" fn solve(method: u32) -> i32 {
    STATE.with_borrow_mut(|w| w.solve(method))
}
#[unsafe(no_mangle)]
pub extern "C" fn probes() -> i32 {
    STATE.with_borrow_mut(State::probes)
}
#[unsafe(no_mangle)]
pub extern "C" fn sources() -> i32 {
    STATE.with_borrow_mut(State::sources)
}
#[unsafe(no_mangle)]
pub extern "C" fn export_file(mode: u32) -> i32 {
    STATE.with_borrow_mut(|w| w.export(mode))
}
#[unsafe(no_mangle)]
pub extern "C" fn max_prefix() -> usize {
    PREFIX_LIMIT
}
#[unsafe(no_mangle)]
pub extern "C" fn pixels() -> *const f32 {
    STATE.with_borrow(|w| {
        w.image
            .as_ref()
            .map_or(std::ptr::null(), |im| im.pixels.as_ptr())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn values() -> *const f64 {
    STATE.with_borrow(|w| w.values.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn value_count() -> usize {
    STATE.with_borrow(|w| w.values.len())
}
#[unsafe(no_mangle)]
pub extern "C" fn product() -> *const u8 {
    STATE.with_borrow(|w| w.product.as_ptr())
}
#[unsafe(no_mangle)]
pub extern "C" fn byte_count() -> usize {
    STATE.with_borrow(|w| w.product.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_transitions() {
        assert!(stage(0).is_null());
        assert!(stage(usize::MAX).is_null());
        assert!(pixels().is_null());
        assert_eq!(open_sky(), -1);
        assert_eq!(solve(0), -1);
        assert_eq!(load_image(0), -1);
        assert_eq!(probes(), -1);
        assert_eq!(sources(), -1);
        assert_eq!(export_file(0), -1);
        assert_eq!(value_count(), 0);
        assert!(byte_count() > 0);
    }

    #[test]
    fn bad_input_clears_prior_image() {
        let mut w = State {
            staging: vec![0; fits::RAW_BYTES],
            ..Default::default()
        };
        assert_eq!(w.load(1), 0);
        assert!(w.image.is_some());
        assert_eq!(w.probes(), 0);
        assert_eq!(w.load(1), -1);
        assert!(w.image.is_none());
        assert_eq!(w.probes(), -1);
    }
}
