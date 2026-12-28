//! File products and a stable, path-free JSON record for each successful solve.

use super::{Args, Error};
use asterlatch_core::fits::{self, Image};
use asterlatch_core::{Method, Solution, Source, V3};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::Path;

pub(crate) fn method(m: Method) -> &'static str {
    match m {
        Method::Hybrid => "hybrid",
        Method::Neural => "neural",
        Method::FixedWeight => "fixed",
        Method::LogPeak => "log",
        Method::Moment => "moment",
        Method::Geometric => "geometric",
        Method::Pooled => "pooled",
    }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let rank = p * (sorted.len() - 1) as f64;
    let a = sorted[rank.floor() as usize];
    let b = sorted[rank.ceil() as usize];
    a + (b - a) * rank.fract()
}

pub(crate) fn report(
    s: &Solution,
    im: &Image,
    args: &Args,
    input: usize,
    sources: Option<&[Source]>,
) -> Result<String, Error> {
    let format = if args.raw {
        "raw-f32"
    } else if im.layout.full() {
        "ffi"
    } else {
        "trimmed"
    };
    let [ra, dec] = s.plate.center().angles().ok_or("invalid plate")?;
    let mut out = format!(
        r#"{{"schema":1,"input":{input},"status":"ok","format":"{format}","checked":{},"method":"{}","center_deg":[{ra:.12},{dec:.12}]"#,
        im.checked,
        method(s.method)
    );
    if let Some((camera, ccd)) = s.camera_ccd() {
        write!(out, r#","camera":{camera},"ccd":{ccd}"#)?;
    } else {
        out.push_str(r#","camera":null,"ccd":null"#);
    }
    let mut residuals: Vec<_> = s.ties.iter().map(|t| t.error).collect();
    residuals.sort_unstable_by(f64::total_cmp);
    write!(
        out,
        r#","template":{},"peaks":{},"probes":{},"anchors":{},"ties":{},"inliers":{},"cells":{},"fit_p50_px":{:.9},"fit_p95_px":{:.9}"#,
        s.template,
        s.sources,
        s.probes,
        s.initial.anchors,
        s.ties.len(),
        s.inliers,
        s.cells,
        quantile(&residuals, 0.50),
        quantile(&residuals, 0.95)
    )?;
    if let Some(id) = s.identity.as_ref() {
        write!(out, r#","logit_margin":{:.9}"#, id.margin)?;
    }
    if let Some(list) = sources {
        write!(out, r#","faint_count":{}"#, list.len())?;
    }
    out.push_str(r#","pixel_to_deg":["#);
    for (j, &p) in args.pixels.iter().enumerate() {
        if j != 0 {
            out.push(',');
        }
        let [a, b] = s.plate.direction(p).angles().ok_or("bad sky direction")?;
        write!(out, "[{a:.12},{b:.12}]")?;
    }
    out.push_str(r#"],"deg_to_pixel":["#);
    for (j, &[a, b]) in args.radec.iter().enumerate() {
        if j != 0 {
            out.push(',');
        }
        let ray = V3::radec(a, b).ok_or("invalid sky coordinate")?;
        let inside = |p: &[f64; 2]| p.iter().all(|v| (-1e-7..=2047.0000001).contains(v));
        if let Some(xy) = s.plate.pixel(ray).filter(inside) {
            let [x, y] = xy.map(|v| v.clamp(0., 2047.));
            write!(out, "[{x:.9},{y:.9}]")?;
        } else {
            out.push_str("null");
        }
    }
    out.push_str("]}");
    Ok(out)
}

fn ties(s: &Solution) -> String {
    let mut text = String::from(
        "hip,x,y,measured_ra_deg,measured_dec_deg,weight,residual_nominal_px,inlier\n",
    );
    for tie in &s.ties {
        let [a, b] = s.plate.direction(tie.pixel).angles().unwrap();
        let [x, y] = tie.pixel;
        writeln!(
            text,
            "{},{x:.9},{y:.9},{a:.12},{b:.12},{:.9},{:.9},{}",
            tie.hip,
            tie.weight,
            tie.error,
            u8::from(tie.inlier)
        )
        .unwrap();
    }
    text
}

fn faint(s: &Solution, items: &[Source]) -> String {
    let mut text = String::from(
        "x,y,ra_deg,dec_deg,peak_e_s,aperture_e_s,background_e_s,edge_ratio,model_scale_px\n",
    );
    for source in items {
        let [x, y] = source.position();
        let [a, b] = s.plate.direction([x, y]).angles().unwrap();
        writeln!(
            text,
            "{x:.9},{y:.9},{a:.12},{b:.12},{},{},{},{},{}",
            source.peak, source.flux, source.sky, source.edge, source.scale
        )
        .unwrap();
    }
    text
}

pub(crate) fn save(
    dir: &Path,
    s: &Solution,
    img: &Image,
    report: &str,
    write_fits: bool,
    sources: Option<&[Source]>,
) -> Result<(), Error> {
    let put = |name: &str, bytes: &[u8]| -> io::Result<()> {
        let mut file = File::create_new(dir.join(name))?;
        file.write_all(bytes)?;
        file.flush()
    };
    put("input.hdr", s.plate.sip(img.layout.full())?.as_bytes())?;
    if img.layout.full() {
        put("science.hdr", s.plate.sip(false)?.as_bytes())?;
    }
    put("ties.csv", ties(s).as_bytes())?;
    if let Some(rows) = sources {
        put("sources.csv", faint(s, rows).as_bytes())?;
    }
    if write_fits {
        put("science.fits", &fits::write(&img.pixels, &s.plate)?)?;
    }
    // Write the summary last so that incomplete output directories are recognizable.
    put("summary.json", format!("{report}\n").as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn linear_interpolation() {
        assert_eq!(super::quantile(&[4., 7., 9., 10.], 0.5), 8.);
        assert_eq!(super::quantile(&[0., 5.], 0.95), 4.75);
    }
}
