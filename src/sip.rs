//! Convert the native fifth-order tangent polynomial to a conventional FITS
//! TAN-SIP mapping. This is an algebraic basis change, with no grid refit.

use crate::{FOCAL, MID, Plate, RADIUS, V3};
use std::fmt::Write;

fn insert(out: &mut String, key: &str, value: &str) {
    debug_assert!(key.len() <= 8 && value.len() <= 70 && value.is_ascii());
    writeln!(out, "{key:<8}= {value:<70}").unwrap();
}

fn number(out: &mut String, key: &str, x: f64) {
    let value = format!("{x:.15E}");
    insert(out, key, &format!("{value:>20}"));
}

impl Plate {
    /// Return the WCS cards only, with one 80-character ASCII record per line.
    /// raw_ffi=true adds 44 columns of serial offset for the original image extension.
    pub fn sip(&self, raw_ffi: bool) -> Result<String, &'static str> {
        let c = &self.lens.coeff;
        if c[0] != [0.; 2] || !c.iter().flatten().all(|v| v.is_finite()) {
            return Err("SIP export requires a centered finite lens");
        }
        let r = &self.axes;
        if [r.x, r.y, r.z]
            .iter()
            .any(|axis| !(0.999999999..=1.000000001).contains(&axis.norm()))
            || (r.x.cross(r.y) - r.z).norm() > 1e-9
            || r.x.dot(r.y).abs() > 1e-9
        {
            return Err("expected an orthonormal camera frame");
        }
        let [ra, dec] = r.z.angles().ok_or("invalid pointing")?;
        let (s, h) = ra.to_radians().sin_cos();
        let east = V3(-s, h, 0.);
        let north = r.z.cross(east);
        let angular = (1. / FOCAL).to_degrees() / RADIUS;
        // The unit conversion is linear degrees per unit tangent offset.
        let cd = |axis: V3, k: usize| angular * (axis.dot(r.x) * c[k][0] + axis.dot(r.y) * c[k][1]);
        let det = c[1][0] * c[2][1] - c[2][0] * c[1][1];
        if !det.is_finite() || det.abs() < 1e-8 {
            return Err("singular optical model");
        }
        let mut out = String::new();
        insert(&mut out, "WCSAXES", "                   2");
        insert(&mut out, "RADESYS", "'ICRS    '");
        insert(&mut out, "CTYPE1", "'RA---TAN-SIP'");
        insert(&mut out, "CTYPE2", "'DEC--TAN-SIP'");
        insert(&mut out, "CUNIT1", "'deg     '");
        insert(&mut out, "CUNIT2", "'deg     '");
        number(
            &mut out,
            "CRPIX1",
            MID + 1. + if raw_ffi { 44. } else { 0. },
        );
        number(&mut out, "CRPIX2", MID + 1.);
        number(&mut out, "CRVAL1", ra);
        number(&mut out, "CRVAL2", dec);
        number(&mut out, "LONPOLE", 180.);
        number(&mut out, "CD1_1", cd(east, 1));
        number(&mut out, "CD1_2", cd(east, 2));
        number(&mut out, "CD2_1", cd(north, 1));
        number(&mut out, "CD2_2", cd(north, 2));
        insert(&mut out, "A_ORDER", "                   5");
        insert(&mut out, "B_ORDER", "                   5");
        let mut k = 3;
        for d in 2..=5 {
            let scale = RADIUS.powi(1 - d) / det;
            for j in 0..=d {
                let i = d - j;
                let [u, v] = c[k];
                let a = (c[2][1] * u - c[2][0] * v) * scale;
                let b = (c[1][0] * v - c[1][1] * u) * scale;
                if !a.is_finite() || !b.is_finite() {
                    return Err("invalid SIP coefficient");
                }
                number(&mut out, &format!("A_{i}_{j}"), a);
                number(&mut out, &format!("B_{i}_{j}"), b);
                k += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Axes, Lens};

    #[test]
    fn fits_origin_and_scale() {
        let p = Plate {
            lens: Lens::prior(0).unwrap(),
            axes: Axes::new(V3(1., 0., 0.), V3(0., 1., 0.)).unwrap(),
        };
        for raw in [false, true] {
            let text = p.sip(raw).unwrap();
            assert!(text.lines().all(|s| s.len() == 80 && s.is_ascii()));
            assert_eq!(text.lines().count(), 53);
            let card = |key: &str| {
                text.lines().find(|s| s[..8].trim() == key).unwrap()[10..]
                    .trim()
                    .parse::<f64>()
                    .unwrap()
            };
            assert_eq!(card("CRPIX1"), if raw { 1068.5 } else { 1024.5 });
            assert_eq!(card("CRPIX2"), 1024.5);
            assert!((card("CD1_1") - p.lens.coeff[1][0] * 21. / (3600. * 1024.)).abs() < 1e-15);
            assert!(card("CD2_1").abs() < 1e-15);
        }
    }
}
