//! Reader for a replaceable, brightness-ordered star table.
//! See DATA.md for the license of the HYG conversion distributed separately.

use crate::geometry::V3;

const MAGIC: &[u8; 8] = b"ALSTARS1";
const ROW: usize = 18;
const MAX: usize = 125000;
pub const MAX_CATALOG_BYTES: usize = 16 + MAX * ROW;

const fn crc_table() -> [u32; 256] {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut n = i as u32;
        let mut j = 0;
        while j < 8 {
            n = if n & 1 == 1 {
                0xedb88320 ^ (n >> 1)
            } else {
                n >> 1
            };
            j += 1;
        }
        out[i] = n;
        i += 1;
    }
    out
}

pub(crate) fn crc32(data: &[u8]) -> u32 {
    const LUT: [u32; 256] = crc_table();
    let mut state = u32::MAX;
    for &byte in data {
        state = (state >> 8) ^ LUT[((state & 255) as u8 ^ byte) as usize];
    }
    !state
}

#[derive(Clone, Copy, Debug)]
pub struct Star {
    pub hip: u32,
    pub direction: V3,
    /// Approximate instrument brightness in thousandths of a magnitude.
    pub mmag: i16,
}

#[derive(Debug)]
pub struct Catalog {
    pub(crate) stars: Box<[Star]>,
}

fn unsigned(a: &[u8]) -> u32 {
    u32::from_le_bytes(a[..4].try_into().unwrap())
}

impl Catalog {
    /// Validate the header, length, checksum, exclusions, directions, uniqueness and order.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 16 || &bytes[..8] != MAGIC {
            return Err("bad sky table signature");
        }
        let n = unsigned(&bytes[8..]) as usize;
        if !(1..=MAX).contains(&n) || bytes.len() != n * ROW + 16 {
            return Err("bad sky table length");
        }
        let (body, crc) = bytes.split_at(bytes.len() - 4);
        if unsigned(crc) != crc32(body) {
            return Err("bad sky table CRC");
        }
        let mut ids = vec![false; 200001];
        let mut stars = Vec::with_capacity(n);
        let mut previous = (i16::MIN, 0);
        for row in body[12..].chunks_exact(ROW) {
            let hip = unsigned(row);
            if !(1..=200000).contains(&hip) || hip % 5 == 4 || ids[hip as usize] {
                return Err("invalid, reserved or repeated HIP");
            }
            ids[hip as usize] = true;
            let value = |k: usize| (unsigned(&row[k..]) as i32) as f64 / 1073741824.;
            let xyz = V3(value(4), value(8), value(12));
            let norm = xyz.norm();
            if (norm - 1.).abs() > 1e-8 {
                return Err("bad sky direction");
            }
            let mmag = i16::from_le_bytes([row[16], row[17]]);
            if !(-25000..=25000).contains(&mmag) || (mmag, hip) <= previous {
                return Err("invalid brightness or ordering");
            }
            previous = (mmag, hip);
            stars.push(Star {
                hip,
                direction: xyz * (1. / norm),
                mmag,
            });
        }
        Ok(Self {
            stars: stars.into_boxed_slice(),
        })
    }

    pub fn entries(&self) -> &[Star] {
        &self.stars
    }

    /// Indices for a closed brightness interval in millimagnitudes.
    pub fn window(&self, lo: i16, hi: i16) -> std::ops::Range<usize> {
        let l = self.stars.partition_point(|s| s.mmag < lo);
        let r = self.stars.partition_point(|s| s.mmag <= hi);
        l..r.max(l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(sample: &[(u32, i16)]) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend((sample.len() as u32).to_le_bytes());
        for (i, m) in sample {
            b.extend(i.to_le_bytes());
            b.extend((1_i32 << 30).to_le_bytes());
            b.extend([0; 8]);
            b.extend(m.to_le_bytes());
        }
        b.extend(crc32(&b).to_le_bytes());
        b
    }

    #[test]
    fn integrity() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        let mut record = encode(&[(1, 45), (2, 5000)]);
        for i in 0..record.len() {
            assert!(Catalog::from_bytes(&record[..i]).is_err());
            record[i] ^= 1;
            assert!(Catalog::from_bytes(&record).is_err());
            record[i] ^= 1;
        }
        assert_eq!(Catalog::from_bytes(&record).unwrap().entries().len(), 2);
    }

    #[test]
    fn restrictions() {
        for records in [
            [(0, 45), (1, 46)],
            [(4, 45), (5, 46)],
            [(1, 45), (1, 46)],
            [(3, 45), (2, 45)],
            [(1, 46), (2, 45)],
            [(1, 45), (3, 26000)],
        ] {
            assert!(Catalog::from_bytes(&encode(&records)).is_err());
        }
    }

    #[test]
    fn brightness_range() {
        let v =
            Catalog::from_bytes(&encode(&[(11, -400), (2, 3000), (3, 3000), (1, 5000)])).unwrap();
        assert_eq!(v.window(3000, 3000), 1..3);
        assert_eq!(v.window(-400, 3000), 0..3);
        assert_eq!(v.window(3001, 4999), 3..3);
        assert_eq!(v.window(-400, 5000), 0..4);
        assert!(v.window(5000, 3000).is_empty());
    }
}
