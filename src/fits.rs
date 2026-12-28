//! Narrow FITS reader and checked writer for the two supported science layouts.
//!
//! The reader interprets only structural cards, data scaling and checksums. It
//! never looks up attitude, detector IDs, target names or original WCS values.
//! No other extensions are needed. See the FITS checksum convention, Appendix A,
//! <https://fits.gsfc.nasa.gov/registry/checksum/checksum.pdf>.

use crate::detect::validate;
use crate::{FIELD, Plate};
use std::collections::BTreeMap;

const BLOCK: usize = 2880;
const HEADER_LIMIT: usize = BLOCK * 32;
const WIDTH: usize = 2136;
const HEIGHT: usize = 2078;
const OFFSET: usize = 44;
const COUNT: usize = FIELD * FIELD;
pub const RAW_BYTES: usize = COUNT * 4;
/// Maximum amount to read from any FITS file, regardless of further extensions.
pub const PREFIX_LIMIT: usize = HEADER_LIMIT + padded(WIDTH * HEIGHT * 4);

const fn padded(n: usize) -> usize {
    n.div_ceil(BLOCK) * BLOCK
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// 2136 × 2078. The science field starts in column 44 (zero based).
    Full,
    /// 2048 × 2048 science array already trimmed by the caller.
    Trimmed,
}

impl Layout {
    pub fn full(self) -> bool {
        self == Self::Full
    }
    fn shape(self) -> (usize, usize, usize) {
        match self {
            Self::Full => (WIDTH, HEIGHT, OFFSET),
            Self::Trimmed => (FIELD, FIELD, 0),
        }
    }
}

#[derive(Debug)]
pub struct Image {
    pub pixels: Vec<f32>,
    pub layout: Layout,
    /// True only for FITS input with a valid CHECKSUM on every HDU read.
    pub checked: bool,
    /// End of the last HDU read, or length of the raw array.
    pub consumed: usize,
}

fn fold(mut n: u64) -> u32 {
    while n > u64::from(u32::MAX) {
        n = (n >> 32) + (n & u64::from(u32::MAX));
    }
    n as u32
}

fn sum(bytes: &[u8]) -> u32 {
    debug_assert!(bytes.len().is_multiple_of(4) && bytes.len() <= PREFIX_LIMIT);
    let total = bytes
        .chunks_exact(4)
        .map(|p| u64::from(u32::from_be_bytes(p.try_into().unwrap())))
        .sum();
    fold(total)
}

fn encode_sum(n: u32) -> [u8; 16] {
    let mut result = [0u8; 16];
    for (lane, b) in (!n).to_be_bytes().into_iter().enumerate() {
        let base = b'0' + b / 4;
        for group in 0..2 {
            let mut hi = base + if group == 0 { b % 4 } else { 0 };
            let mut lo = base;
            while !hi.is_ascii_alphanumeric() || !lo.is_ascii_alphanumeric() {
                hi += 1;
                lo -= 1;
            }
            result[8 * group + lane] = hi;
            result[8 * group + 4 + lane] = lo;
        }
    }
    result.rotate_right(1);
    result
}

type Fields<'a> = BTreeMap<&'a str, &'a str>;
struct Header<'a> {
    cards: Fields<'a>,
    start: usize,
    end: usize,
}

fn number(s: &str) -> Result<i32, &'static str> {
    s.parse().map_err(|_| "expected a FITS integer")
}

fn unquote(s: &str) -> Result<&str, &'static str> {
    s.strip_prefix('\'')
        .and_then(|v| v.strip_suffix('\''))
        .map(str::trim_end)
        .ok_or("expected a quoted FITS value")
}

impl<'a> Header<'a> {
    fn read(data: &'a [u8], start: usize) -> Result<Self, &'static str> {
        let mut cards = Fields::new();
        let first = if start == 0 { "SIMPLE" } else { "XTENSION" };
        for (i, raw) in data[start..data.len().min(HEADER_LIMIT)]
            .chunks_exact(80)
            .enumerate()
        {
            if !raw.iter().all(|v| (32..=126).contains(v)) {
                return Err("non-ASCII or control character in FITS header");
            }
            let card = std::str::from_utf8(raw).map_err(|_| "non-ASCII FITS header")?;
            let key = card[..8].trim_end();
            if !key.is_empty() && card.starts_with(' ') {
                return Err("invalid structural keyword");
            }
            if (i == 0 && key != first) || (i == 1 && key != "BITPIX") || (i == 2 && key != "NAXIS")
            {
                return Err("missing or misplaced FITS structure");
            }
            if (3..7).contains(&i) && !matches!(cards.get("NAXIS"), Some(&"0")) {
                let expected = ["NAXIS1", "NAXIS2", "PCOUNT", "GCOUNT"];
                if (i < 5 || start != 0) && key != expected[i - 3] {
                    return Err("wrong order of FITS dimensions");
                }
            }
            if key == "END" {
                let end = padded(start + (i + 1) * 80);
                if card[3..].trim().is_empty()
                    && end <= data.len()
                    && data[start + (i + 1) * 80..end].iter().all(|&v| v == b' ')
                {
                    return Ok(Self { cards, start, end });
                }
                return Err("invalid FITS end card or padding");
            }
            if key.starts_with("NAXIS") && !matches!(key, "NAXIS" | "NAXIS1" | "NAXIS2") {
                return Err("unsupported FITS dimensionality");
            }
            if !matches!(
                key,
                "SIMPLE"
                    | "XTENSION"
                    | "BITPIX"
                    | "NAXIS"
                    | "NAXIS1"
                    | "NAXIS2"
                    | "PCOUNT"
                    | "GCOUNT"
                    | "EXTEND"
                    | "GROUPS"
                    | "BSCALE"
                    | "BZERO"
                    | "CHECKSUM"
                    | "DATASUM"
            ) {
                continue;
            }
            if &card[8..10] != "= " {
                return Err("expected a FITS value card");
            }
            let value = card[10..].split('/').next().unwrap().trim();
            if value.is_empty() || cards.insert(key, value).is_some() {
                return Err("empty or duplicate FITS structural card");
            }
        }
        Err("missing FITS END within header limit")
    }

    fn get(&self, key: &str) -> Result<&'a str, &'static str> {
        self.cards
            .get(key)
            .copied()
            .ok_or("missing required FITS card")
    }

    fn layout(&self) -> Result<Layout, &'static str> {
        let extension = self.start != 0;
        if extension
            && (self.cards.contains_key("SIMPLE")
                || unquote(self.get("XTENSION")?)? != "IMAGE"
                || number(self.get("PCOUNT")?)? != 0
                || number(self.get("GCOUNT")?)? != 1)
        {
            return Err("expected one uncompressed FITS IMAGE extension");
        }
        if !extension && (self.cards.contains_key("PCOUNT") || self.cards.contains_key("GCOUNT")) {
            return Err("unexpected grouping in primary FITS array");
        }
        if self.cards.get("GROUPS").is_some_and(|&s| s != "F")
            || number(self.get("NAXIS")?)? != 2
            || number(self.get("BITPIX")?)? != -32
        {
            return Err("expected a two-dimensional float32 FITS image");
        }
        for (key, expected) in [("BSCALE", 1.0), ("BZERO", 0.0)] {
            if let Some(v) = self.cards.get(key) {
                let actual = v.replace(['D', 'd'], "E").parse::<f64>();
                if actual != Ok(expected) {
                    return Err("scaled FITS pixels are unsupported");
                }
            }
        }
        match (number(self.get("NAXIS1")?)?, number(self.get("NAXIS2")?)?) {
            (2136, 2078) => Ok(Layout::Full),
            (2048, 2048) => Ok(Layout::Trimmed),
            _ => Err("expected 2136 x 2078 or 2048 x 2048"),
        }
    }

    fn verify(&self, data: &[u8], end: usize) -> Result<bool, &'static str> {
        if end > data.len() {
            return Err("truncated FITS image or padding");
        }
        let check = self.cards.get("CHECKSUM");
        let value = self.cards.get("DATASUM");
        if check.is_none() && value.is_none() {
            return Ok(false);
        }
        let d = sum(&data[self.end..end]);
        if let Some(s) = value {
            let declared = unquote(s)?
                .trim()
                .parse::<u32>()
                .map_err(|_| "bad FITS DATASUM")?;
            if declared != d {
                return Err("FITS DATASUM mismatch");
            }
        }
        if let Some(s) = check {
            let encoded = unquote(s)?;
            let header = sum(&data[self.start..self.end]);
            if encoded.len() != 16
                || !encoded.bytes().all(|b| b.is_ascii_alphanumeric())
                || fold(u64::from(header) + u64::from(d)) != u32::MAX
            {
                return Err("FITS CHECKSUM mismatch");
            }
        }
        Ok(check.is_some())
    }
}

impl Image {
    /// Parse only the leading science HDU, either primary or immediately after
    /// an empty primary. Later HDUs are ignored and can be omitted.
    pub fn fits(data: &[u8]) -> Result<Self, &'static str> {
        let p = Header::read(data, 0)?;
        if p.get("SIMPLE")? != "T" || p.cards.contains_key("XTENSION") {
            return Err("invalid FITS primary HDU");
        }
        let (h, prev) = match number(p.get("NAXIS")?)? {
            0 => {
                if p.get("EXTEND")? != "T"
                    || number(p.get("BITPIX")?)? != 8
                    || ["NAXIS1", "NAXIS2", "GROUPS", "PCOUNT", "GCOUNT"]
                        .iter()
                        .any(|k| p.cards.contains_key(k))
                {
                    return Err("unexpected empty primary HDU");
                }
                (Header::read(data, p.end)?, p.verify(data, p.end)?)
            }
            2 => (p, true),
            _ => return Err("unsupported primary FITS image"),
        };
        let layout = h.layout()?;
        let (width, height, skip) = layout.shape();
        let end = h.end + padded(4 * width * height);
        // Verify this HDU even when the empty primary has no checksum.
        let checked = h.verify(data, end)? && prev;
        let mut pixels = Vec::with_capacity(COUNT);
        for row in data[h.end..end].chunks_exact(width * 4).take(FIELD) {
            for p in row[skip * 4..(skip + FIELD) * 4].chunks_exact(4) {
                pixels.push(f32::from_be_bytes(p.try_into().unwrap()));
            }
        }
        validate(&pixels)?;
        Ok(Self {
            pixels,
            layout,
            checked,
            consumed: end,
        })
    }

    /// Explicit alternate input. No format guessing or byte swapping heuristics.
    pub fn raw(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != RAW_BYTES {
            return Err("raw input must contain 2048 x 2048 little-endian float32 values");
        }
        let pixels: Vec<_> = bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        validate(&pixels)?;
        Ok(Self {
            pixels,
            layout: Layout::Trimmed,
            checked: false,
            consumed: bytes.len(),
        })
    }
}

fn card(head: &mut Vec<u8>, text: &str) {
    debug_assert!(text.is_ascii() && text.len() <= 80);
    head.extend_from_slice(text.as_bytes());
    head.resize(head.len() + 80 - text.len(), b' ');
}

fn seal(mut head: Vec<u8>, pixels: &[u8]) -> Vec<u8> {
    debug_assert!(head.len().is_multiple_of(80));
    let data = sum(pixels);
    card(&mut head, &format!("DATASUM = '{data:<10}'"));
    let start = head.len() + 11;
    card(&mut head, "CHECKSUM= '0000000000000000'");
    card(&mut head, "END");
    head.resize(padded(head.len()), b' ');
    let checksum = encode_sum(fold(u64::from(sum(&head)) + u64::from(data)));
    head[start..start + 16].copy_from_slice(&checksum);
    head.extend_from_slice(pixels);
    head.resize(padded(head.len()), 0);
    head
}

/// Emit a *new* trimmed, big-endian primary image with a forward TAN-SIP
/// solution. No card from the original observation is copied.
pub fn write(pixels: &[f32], plate: &Plate) -> Result<Vec<u8>, &'static str> {
    validate(pixels)?;
    let mut head = Vec::with_capacity(RAW_BYTES + BLOCK * 3);
    for s in [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        "NAXIS1  =                 2048",
        "NAXIS2  =                 2048",
        "BUNIT   = 'electrons/s'",
        "ORIGIN  = 'AsterLatch'",
        "HISTORY Science cutout with pixel-only astrometry. Original metadata omitted.",
    ] {
        card(&mut head, s);
    }
    for row in plate.sip(false)?.lines() {
        card(&mut head, row);
    }
    let mut bytes = Vec::with_capacity(RAW_BYTES);
    for p in pixels {
        bytes.extend_from_slice(&p.to_be_bytes());
    }
    Ok(seal(head, &bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Axes, Lens, V3};

    fn header(rows: &[&str]) -> Vec<u8> {
        let mut h = Vec::new();
        for s in rows {
            card(&mut h, s);
        }
        h
    }

    fn base() -> Vec<u8> {
        header(&[
            "SIMPLE  = T",
            "BITPIX  = -32",
            "NAXIS   = 2",
            "NAXIS1  = 2048",
            "NAXIS2  = 2048",
        ])
    }

    fn primary() -> Vec<u8> {
        seal(
            header(&["SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 0", "EXTEND  = T"]),
            &[],
        )
    }

    #[test]
    fn standard_vector_and_carry() {
        // Checksum convention, Appendix A.4.
        assert_eq!(&encode_sum(0x33c0201d), b"hcHjjc9ghcEghc9g");
        assert_eq!(sum(&[255, 255, 255, 255, 0, 0, 0, 3]), 3);
        for b in 0..=255u32 {
            let value = b * 0x01010101;
            let encoded = encode_sum(value);
            assert!(encoded.iter().all(u8::is_ascii_alphanumeric));
            let mut plain = encoded.map(|p| p - b'0');
            plain.rotate_left(1);
            assert_eq!(sum(&plain), !value);
        }
    }

    #[test]
    fn structural_rejections() {
        assert!(Image::fits(&[]).is_err() && Image::raw(&[]).is_err());
        assert!(Image::fits(&vec![b' '; HEADER_LIMIT + BLOCK]).is_err());
        assert!(Image::fits(&primary()).is_err());
        for extra in [
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "BSCALE  = 1.01",
            "BZERO   = NaN",
            "GROUPS  = T",
            "NAXIS3  = 1",
            "SIMPLE  = F",
            "NAXIS   = 2",
            "BSCALE  = 'bad'",
        ] {
            let mut h = base();
            card(&mut h, extra);
            let file = seal(h, &[]);
            assert!(
                Header::read(&file, 0).and_then(|r| r.layout()).is_err(),
                "{extra}"
            );
        }
        let mut h = base();
        card(&mut h, "BSCALE  = 1.0D+00");
        card(&mut h, "BZERO   = 0.0E0");
        let mut file = seal(h, &[]);
        assert_eq!(
            Header::read(&file, 0).unwrap().layout().unwrap(),
            Layout::Trimmed
        );
        assert!(Image::fits(&file).is_err());
        file[BLOCK - 1] = 0;
        assert!(Header::read(&file, 0).is_err());
    }

    #[test]
    fn checked_primary_roundtrip_and_tamper() {
        let plate = Plate {
            lens: Lens::prior(1).unwrap(),
            axes: Axes::new(V3(1., 0., 0.), V3(0., 1., 0.)).unwrap(),
        };
        let mut im = vec![0.; COUNT];
        im[0] = 0.015625;
        im[COUNT - 1] = -123.5;
        let mut encoded = write(&im, &plate).unwrap();
        assert_eq!(sum(&encoded), u32::MAX);
        let got = Image::fits(&encoded).unwrap();
        assert_eq!(got.layout, Layout::Trimmed);
        assert_eq!(got.consumed, encoded.len());
        assert_eq!(got.pixels, im);
        assert!(got.checked);
        encoded[BLOCK * 2 + 31] ^= 1;
        assert!(Image::fits(&encoded).is_err());
        encoded[BLOCK * 2 + 31] ^= 1;
        encoded[6 * 80 + 13] ^= 1;
        assert!(Image::fits(&encoded).is_err());
        im[32] = f32::NAN;
        assert!(write(&im, &plate).is_err());
    }

    #[test]
    fn full_extension_checks_original_padding_and_science_window() {
        let mut bytes = primary();
        let meta = header(&[
            "XTENSION= 'IMAGE   '",
            "BITPIX  = -32",
            "NAXIS   = 2",
            "NAXIS1  = 2136",
            "NAXIS2  = 2078",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "CAMERA  = 88",
            "CRVAL1  = 'irrelevant'",
        ]);
        let mut data = vec![0; WIDTH * HEIGHT * 4];
        for (i, n) in [
            (0, f32::NAN),
            (44, 3.25),
            (WIDTH * FIELD - 45, -6.75),
            (WIDTH * FIELD, 42.),
        ] {
            data[4 * i..4 * i + 4].copy_from_slice(&n.to_be_bytes());
        }
        bytes.extend_from_slice(&seal(meta, &data));
        let end = bytes.len();
        bytes.extend_from_slice(&[1, 2, 3]);
        let view = Image::fits(&bytes).unwrap();
        assert!(view.checked && view.layout.full());
        assert_eq!(view.consumed, end);
        assert_eq!(view.pixels.len(), COUNT);
        assert_eq!(view.pixels[0], 3.25);
        assert_eq!(view.pixels[COUNT - 1], -6.75);
        assert_eq!(view.pixels.iter().filter(|&&v| v != 0.).count(), 2);
        assert!(Image::fits(&bytes[..end - 1]).is_err());
        bytes[end - 1] ^= 2;
        assert!(Image::fits(&bytes).is_err());
    }

    #[test]
    fn optional_checksums_and_explicit_raw() {
        let mut h = base();
        card(&mut h, "END");
        h.resize(BLOCK, b' ');
        h.resize(BLOCK + padded(RAW_BYTES), 0);
        h[BLOCK..BLOCK + 4].copy_from_slice(&250.0f32.to_be_bytes());
        let img = Image::fits(&h).unwrap();
        assert_eq!(img.pixels[0], 250.);
        assert!(!img.checked);
        h[BLOCK..BLOCK + 4].copy_from_slice(&f32::INFINITY.to_be_bytes());
        assert!(Image::fits(&h).is_err());
        let raw = &mut h[BLOCK..BLOCK + RAW_BYTES];
        raw[..4].copy_from_slice(&1.5f32.to_le_bytes());
        assert_eq!(Image::raw(raw).unwrap().pixels[0], 1.5);
        raw[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Image::raw(raw).is_err());
    }
}
