//! Batch CLI. Processing an image never opens a network connection.
#![forbid(unsafe_code)]
mod export;

use asterlatch_core::fits::{Image, PREFIX_LIMIT, RAW_BYTES};
use asterlatch_core::{Faint, MAX_CATALOG_BYTES, Method, Solver, V3};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP: &str = "AsterLatch · blind TESS plate solver

  asterlatch solve [OPTIONS] FILE [FILE...]
  asterlatch solve observation.fits --out plate --fits --sources

Each file must be a calibrated 2136 x 2078 TESS FFI or a 2048 x 2048 science
image, float32 electrons/s, FITS array order. All queries use zero-based pixel
centers in the 2048 x 2048 field. Right ascension and declination are in degrees.

  --catalog PATH       stars.acat (defaults to the executable's directory)
  --out NEW_DIR        Create WCS cards, registration ties and summary.json
  --fits               Also write a trimmed, checksummed science.fits
  --sources            Also measure disjoint faint peaks after registration
  --pixel X Y          Return the sky direction for a pixel, repeatable
  --radec RA DEC       Find a direction on this image, repeatable
  --require-checksum   Require a verified CHECKSUM on every input HDU read
  --raw-f32            Explicitly read trimmed little-endian raw science pixels
  --method NAME        hybrid (default), geometric, log, moment, neural, fixed, pooled
  --                   Interpret all remaining arguments as filenames

One JSON record per input on stdout. Diagnostics go to stderr. Multiple files
share one index and get numbered subdirectories. Existing outputs are refused.
Exit 0 on success, 1 for any rejected or failed input, 2 for setup errors.
";

#[derive(Debug, Default)]
struct Args {
    paths: Vec<PathBuf>,
    catalog: Option<PathBuf>,
    out: Option<PathBuf>,
    fits: bool,
    raw: bool,
    checksum: bool,
    sources: bool,
    method: Method,
    pixels: Vec<[f64; 2]>,
    radec: Vec<[f64; 2]>,
}

fn method(s: &OsStr) -> Result<Method, &'static str> {
    match s.to_str() {
        Some("hybrid") => Ok(Method::Hybrid),
        Some("neural") => Ok(Method::Neural),
        Some("fixed") => Ok(Method::FixedWeight),
        Some("log") => Ok(Method::LogPeak),
        Some("moment") => Ok(Method::Moment),
        Some("geometric") => Ok(Method::Geometric),
        Some("pooled") => Ok(Method::Pooled),
        _ => Err("unknown method"),
    }
}

fn next_value(it: &mut impl Iterator<Item = OsString>) -> Result<OsString, &'static str> {
    it.next()
        .filter(|v| !v.is_empty() && !v.to_string_lossy().starts_with("--"))
        .ok_or("missing option value")
}

fn pair(it: &mut impl Iterator<Item = OsString>) -> Result<[f64; 2], &'static str> {
    let mut number = || {
        next_value(it)?
            .to_str()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or("expected finite numeric coordinates")
    };
    Ok([number()?, number()?])
}

fn parse(mut it: impl Iterator<Item = OsString>) -> Result<Args, &'static str> {
    let mut a = Args::default();
    let mut set = false;
    while let Some(arg) = it.next() {
        match arg.to_str() {
            Some("--catalog") if a.catalog.is_none() => {
                a.catalog = Some(next_value(&mut it)?.into())
            }
            Some("--out") if a.out.is_none() => a.out = Some(next_value(&mut it)?.into()),
            Some("--fits") if !a.fits => a.fits = true,
            Some("--sources") if !a.sources => a.sources = true,
            Some("--raw-f32") if !a.raw => a.raw = true,
            Some("--require-checksum") if !a.checksum => a.checksum = true,
            Some("--method") if !set => {
                a.method = method(&next_value(&mut it)?)?;
                set = true;
            }
            Some("--pixel") => {
                let p = pair(&mut it)?;
                if p.iter().any(|x| !(0.0..=2047.0).contains(x)) {
                    return Err("pixel outside science field");
                }
                a.pixels.push(p);
            }
            Some("--radec") => {
                let [ra, dec] = pair(&mut it)?;
                if !(0.0..360.).contains(&ra) || V3::radec(ra, dec).is_none() {
                    return Err("expected RA in [0,360) and Dec in [-90,90]");
                }
                a.radec.push([ra, dec]);
            }
            Some("--") => {
                a.paths.extend(it.map(PathBuf::from));
                break;
            }
            Some(s) if s.starts_with('-') => return Err("unknown or repeated option"),
            _ => a.paths.push(arg.into()),
        }
    }
    if a.paths.is_empty() {
        return Err("expected one or more input images");
    }
    if a.raw && a.checksum {
        return Err("raw data carries no FITS checksum");
    }
    if (a.fits || a.sources) && a.out.is_none() {
        return Err("--fits and --sources require --out");
    }
    if a.method == Method::Pooled && a.sources {
        return Err("faint localization requires an individual detector");
    }
    Ok(a)
}

fn read(path: &Path, limit: usize, allow_suffix: bool) -> io::Result<Vec<u8>> {
    let input = File::open(path)?;
    let meta = input.metadata()?;
    if !meta.is_file() || (!allow_suffix && meta.len() > limit as u64) {
        return Err(io::Error::other(
            "expected a regular file within the size limit",
        ));
    }
    let mut data = Vec::with_capacity(meta.len().min(limit as u64) as usize);
    input
        .take(limit as u64 + u64::from(!allow_suffix))
        .read_to_end(&mut data)?;
    if data.len() > limit {
        return Err(io::Error::other("file grew beyond limit"));
    }
    Ok(data)
}

type Error = Box<dyn std::error::Error>;

impl Args {
    fn image(&self, path: &Path) -> Result<Image, Error> {
        if self.raw {
            return Ok(Image::raw(&read(path, RAW_BYTES, false)?)?);
        }
        let img = Image::fits(&read(path, PREFIX_LIMIT, true)?)?;
        if self.checksum && !img.checked {
            return Err("missing required FITS checksum".into());
        }
        Ok(img)
    }

    fn process(
        &self,
        solver: &Solver,
        faint: Option<&Faint>,
        i: usize,
        path: &Path,
    ) -> Result<String, Error> {
        let image = self.image(path)?;
        let solved = solver.compare(&image.pixels, self.method)?;
        let sources = if let Some(net) = faint {
            Some(net.sources(&image.pixels, solved.sensor().ok_or("missing detector")?)?)
        } else {
            None
        };
        let report = export::report(&solved, &image, self, i, sources.as_deref())?;
        if let Some(dir) = self.out.as_ref() {
            let mut target = dir.clone();
            if self.paths.len() > 1 {
                target.push(format!("{i:04}"));
                fs::create_dir(&target)?;
            }
            export::save(
                &target,
                &solved,
                &image,
                &report,
                self.fits,
                sources.as_deref(),
            )?;
        }
        Ok(report)
    }

    fn run(&self) -> Result<ExitCode, Error> {
        let path = if let Some(p) = &self.catalog {
            p.clone()
        } else {
            std::env::current_exe()?.with_file_name("stars.acat")
        };
        let bytes = read(&path, MAX_CATALOG_BYTES, false)
            .map_err(|e| format!("cannot read catalog {} ({e})", path.display()))?;
        let solver = Solver::from_bytes(&bytes)?;
        let faint = self.sources.then(Faint::embedded);
        if let Some(dir) = &self.out {
            fs::create_dir(dir).map_err(|e| {
                format!("cannot create new output directory {} ({e})", dir.display())
            })?;
        }
        let mut result = ExitCode::SUCCESS;
        let mut stdout = io::stdout().lock();
        for (n, path) in self.paths.iter().enumerate() {
            let i = n + 1;
            match self.process(&solver, faint.as_ref(), i, path) {
                Ok(row) => writeln!(stdout, "{row}")?,
                Err(err) => {
                    result = ExitCode::FAILURE;
                    eprintln!("input {i} {} ({err})", path.display());
                    writeln!(stdout, "{{\"input\":{i},\"status\":\"failed\"}}")?;
                }
            }
        }
        Ok(result)
    }
}

fn main() -> ExitCode {
    let mut it = std::env::args_os().skip(1);
    let command = it.next();
    match command.as_deref().and_then(OsStr::to_str) {
        Some("solve") => match parse(it).map_err(Error::from).and_then(|a| a.run()) {
            Ok(exit) => exit,
            Err(e) => {
                eprintln!("asterlatch ({e})\nUse asterlatch --help for usage.");
                ExitCode::from(2)
            }
        },
        Some("--version" | "-V") => {
            println!("asterlatch {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        _ => {
            eprint!("{HELP}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(s: &str) -> Result<Args, &'static str> {
        parse(s.split_whitespace().map(OsString::from))
    }

    #[test]
    fn reject_ambiguous_or_invalid_flags() {
        for s in [
            "",
            "a --pixel 3",
            "a --radec 4 NaN",
            "a --pixel 2048 4",
            "--fits x",
            "a --sources",
            "a --out plate --sources --method pooled",
            "--raw-f32 --require-checksum a",
            "a --method unknown",
            "a --catalog",
            "--catalog --sources x",
            "x --out a --out b",
            "x --method log --method hybrid",
            "x --raw-f32 --raw-f32",
            "--",
        ] {
            assert!(args(s).is_err(), "{s}");
        }
    }

    #[test]
    fn options_and_literal_paths() {
        let a = args("one --pixel 0 2047 --pixel 35.5 1 --radec 0 -90 --method geometric -- -two")
            .unwrap();
        assert_eq!(a.paths, [PathBuf::from("one"), PathBuf::from("-two")]);
        assert_eq!(a.method, Method::Geometric);
        assert_eq!(a.pixels, [[0., 2047.], [35.5, 1.]]);
        assert_eq!(a.radec, [[0., -90.]]);
    }
}
