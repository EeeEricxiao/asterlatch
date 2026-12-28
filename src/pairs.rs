//! Brightness-windowed angular voting. The full pair list is rebuilt from the
//! separate catalog in memory. Each retained pair occupies one u32 in one bin.

use std::ops::Range;

use crate::{Catalog, FOCAL, Star, V3};

const NEAR: f64 = 100.;
const FAR: f64 = 3000.;
const PER_PIXEL: f64 = 4.;
const BINS: usize = (FAR * PER_PIXEL) as usize;
const BIN_MIN: usize = (NEAR * PER_PIXEL) as usize;
const DIM: usize = 7;
const LIMIT: usize = 5_000_000;
const MAX_ACTIVE: usize = 24000;
pub const MAX_ANCHORS: usize = 48;
pub const BRIGHT: i16 = 5600;
pub const FAINT: i16 = 6500;
const WIDTH: i16 = 300;

struct Buckets {
    start: usize,
    active: usize,
    count: usize,
    lists: Vec<Box<[u32]>>,
}

fn cell(x: V3) -> [usize; 3] {
    // FAR / FOCAL < 1/3, so every valid pair lies within one cell per axis.
    x.array().map(|v| (((v + 1.) * 3.) as usize).min(DIM - 1))
}

fn around(i: usize) -> Range<usize> {
    i.saturating_sub(1)..(i + 2).min(DIM)
}
fn at([x, y, z]: [usize; 3]) -> usize {
    (x * DIM + y) * DIM + z
}

impl Buckets {
    fn build(cat: &Catalog) -> Result<Self, &'static str> {
        let active = cat.window(BRIGHT - WIDTH, FAINT + WIDTH);
        let start = active.start;
        let n = active.len();
        if !(2..=MAX_ACTIVE).contains(&n) {
            return Err("unsupported number of voting stars");
        }
        let mut lists = vec![Vec::new(); BINS];
        let mut cells: Vec<Vec<usize>> = vec![Vec::new(); DIM * DIM * DIM];
        let entries = &cat.stars[active];
        let mut count = 0;
        for (i, source) in entries.iter().enumerate() {
            let coord = cell(source.direction);
            let [cx, cy, cz] = coord;
            for x in around(cx) {
                for y in around(cy) {
                    for z in around(cz) {
                        for &j in &cells[at([x, y, z])] {
                            let d = (source.direction - entries[j].direction).norm() * FOCAL;
                            if !(NEAR..FAR).contains(&d) {
                                continue;
                            }
                            let bin = (d * PER_PIXEL) as usize;
                            if count == LIMIT {
                                return Err("excessive local catalog density");
                            }
                            // Nondecreasing high half by construction. The low half is unsorted.
                            lists[bin].push(((i as u32) << 16) | j as u32);
                            count += 1;
                        }
                    }
                }
            }
            cells[at(coord)].push(i);
        }
        Ok(Self {
            start,
            active: n,
            count,
            lists: lists.into_iter().map(Vec::into_boxed_slice).collect(),
        })
    }
}

/// All-sky catalog plus a compact index of plausible bright pairs.
pub struct Sky {
    pub(crate) catalog: Catalog,
    pairs: Buckets,
}

/// One image peak in camera coordinates, after applying a candidate lens model.
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub ray: V3,
    pub mmag: i16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vote {
    pub anchor: usize,
    /// Absolute row in the brightness-sorted star table.
    pub star: usize,
    /// Number of distinct other observed anchors supporting this assignment.
    pub support: u8,
}

/// The high byte records which observed neighbor cast the last vote. Several
/// catalog stars can satisfy a single interval, but at most one vote counts.
#[inline]
fn mark(slot: &mut u16, other: usize) {
    let tag = ((other + 1) as u16) << 8;
    if *slot & 0xff00 != tag {
        *slot = tag | ((*slot & 255) + 1);
    }
}

#[inline]
fn accumulate(
    list: &[u32],
    a: &Range<usize>,
    b: &Range<usize>,
    dest: &mut [u16],
    n: usize,
    i: usize,
    j: usize,
) {
    let lo = (a.start as u32) << 16;
    let hi = (a.end as u32) << 16;
    let begin = list.partition_point(|&x| x < lo);
    let end = list.partition_point(|&x| x < hi);
    for &word in &list[begin..end] {
        let y = (word & 65535) as usize;
        if b.contains(&y) {
            let x = (word >> 16) as usize;
            mark(&mut dest[i * n + x], j);
            mark(&mut dest[j * n + y], i);
        }
    }
}

impl Sky {
    pub fn build(catalog: Catalog) -> Result<Self, &'static str> {
        let pairs = Buckets::build(&catalog)?;
        Ok(Self { catalog, pairs })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, &'static str> {
        Self::build(Catalog::from_bytes(data)?)
    }

    pub fn entries(&self) -> &[Star] {
        self.catalog.entries()
    }
    pub fn pair_count(&self) -> usize {
        self.pairs.count
    }
    pub fn voter_count(&self) -> usize {
        self.pairs.active
    }

    /// Count quantized chord-distance coincidences. Tolerance is in nominal
    /// pixels. Bins intersecting the interval contribute, including either edge.
    pub fn vote(&self, anchors: &[Anchor], radius: f64) -> Result<Vec<Vote>, &'static str> {
        if anchors.len() > MAX_ANCHORS || !(0.0..=4.).contains(&radius) {
            return Err("unsupported voting request");
        }
        let mut windows = Vec::with_capacity(anchors.len());
        for a in anchors {
            let mag = a.mmag;
            if !(BRIGHT..=FAINT).contains(&mag) || !(0.999999..=1.000001).contains(&a.ray.norm()) {
                return Err("bad anchor");
            }
            let r = self.catalog.window(mag - WIDTH, mag + WIDTH);
            windows.push(r.start - self.pairs.start..r.end - self.pairs.start);
        }
        let n = self.pairs.active;
        let mut votes = vec![0u16; anchors.len() * n];
        for i in 0..anchors.len() {
            for j in 0..i {
                let d = (anchors[i].ray - anchors[j].ray).norm() * FOCAL;
                if d + radius < NEAR || d - radius >= FAR {
                    continue;
                }
                let lo = (((d - radius) * PER_PIXEL) as usize).max(BIN_MIN);
                let hi = ((d + radius) * PER_PIXEL) as usize;
                let a = &windows[i];
                let b = &windows[j];
                for list in &self.pairs.lists[lo..=hi.min(BINS - 1)] {
                    if a.end > b.start {
                        accumulate(list, a, b, &mut votes, n, i, j);
                    }
                    if b.end > a.start {
                        accumulate(list, b, a, &mut votes, n, j, i);
                    }
                }
            }
        }
        let mut result = Vec::new();
        for (i, window) in windows.into_iter().enumerate() {
            // Keep two hypotheses per observation to allow for aliases.
            let mut top = [(0u8, 0usize); 2];
            for j in window {
                let v = votes[i * n + j] as u8;
                if v > top[0].0 {
                    top[1] = top[0];
                    top[0] = (v, j);
                } else if v > top[1].0 {
                    top[1] = (v, j);
                }
            }
            for (support, j) in top {
                if support >= 3 {
                    result.push(Vote {
                        anchor: i,
                        star: self.pairs.start + j,
                        support,
                    });
                }
            }
        }
        result.sort_by_key(|v| std::cmp::Reverse(v.support));
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize) -> Catalog {
        let stars = (0..n)
            .map(|i| {
                let z = (2. * i as f64 + 1.) / n as f64 - 1.;
                let phi = 2.399963229728653 * i as f64;
                let q = (1. - z * z).sqrt();
                Star {
                    hip: 5 * i as u32 + 1,
                    direction: V3(phi.cos() * q, phi.sin() * q, z),
                    mmag: 5250 + (i * 1600 / n) as i16,
                }
            })
            .collect();
        Catalog { stars }
    }

    #[test]
    fn all_neighbor_pairs_once() {
        let sky = Sky::build(rows(657)).unwrap();
        let index = &sky.pairs;
        let active = &sky.catalog.stars[index.start..index.start + index.active];
        let mut wanted = Vec::new();
        for (i, x) in active.iter().enumerate() {
            for (j, y) in active[..i].iter().enumerate() {
                let d = (x.direction - y.direction).norm() * FOCAL;
                if (NEAR..FAR).contains(&d) {
                    wanted.push(((d * PER_PIXEL) as usize, ((i as u32) << 16) + j as u32));
                }
            }
        }
        let mut got = Vec::new();
        for (k, v) in index.lists.iter().enumerate() {
            assert!(v.iter().map(|p| p >> 16).is_sorted());
            got.extend(v.iter().map(|&p| (k, p)));
        }
        wanted.sort_unstable();
        got.sort_unstable();
        assert_eq!(got.len(), sky.pair_count());
        assert_eq!(wanted, got);
    }

    fn brute(sky: &Sky, anchors: &[Anchor], radius: f64) -> Vec<Vote> {
        let mut results = Vec::new();
        for (i, a) in anchors.iter().enumerate() {
            let mut candidates = Vec::new();
            for (index, x) in sky.entries().iter().enumerate() {
                if (x.mmag - a.mmag).abs() > WIDTH {
                    continue;
                }
                let mut support = 0;
                for (j, b) in anchors.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let d = (a.ray - b.ray).norm() * FOCAL;
                    let ok = sky.entries().iter().any(|y| {
                        if (y.mmag - b.mmag).abs() > WIDTH {
                            return false;
                        }
                        let c = (x.direction - y.direction).norm() * FOCAL;
                        (NEAR..FAR).contains(&c)
                            && (c * 4.).floor() >= ((d - radius) * 4.).floor()
                            && (c * 4.).floor() <= ((d + radius) * 4.).floor()
                    });
                    support += u8::from(ok);
                }
                if support >= 3 {
                    candidates.push(Vote {
                        anchor: i,
                        star: index,
                        support,
                    });
                }
            }
            candidates.sort_by_key(|x| std::cmp::Reverse(x.support));
            results.extend(candidates.into_iter().take(2));
        }
        results.sort_by_key(|x| std::cmp::Reverse(x.support));
        results
    }

    #[test]
    fn votes_equal_exhaustive_with_ambiguous_neighbors() {
        let mut cat = rows(95);
        // Dense pairs of nearly identical directions must not produce duplicate votes.
        for (i, s) in cat.stars.iter_mut().enumerate() {
            let j = i / 2;
            s.direction = V3::ray([
                ((j * 37) % 91) as f64 * 20. + (i % 2) as f64 * 0.03,
                ((j * 133) % 101) as f64 * 9.,
            ]);
        }
        let sky = Sky::build(cat).unwrap();
        let anchors: Vec<_> = [25, 35, 61, 40, 27, 65, 56, 51]
            .map(|i| {
                let s = sky.entries()[i];
                Anchor {
                    ray: s.direction,
                    mmag: s.mmag,
                }
            })
            .to_vec();
        for radius in [0., 0.55, 2.] {
            let fast = sky.vote(&anchors, radius).unwrap();
            let exact = brute(&sky, &anchors, radius);
            assert!(fast.len() >= anchors.len());
            assert!(fast.iter().all(|v| v.support < anchors.len() as u8));
            assert_eq!(fast, exact);
        }
        assert!(sky.vote(&[anchors[0]; MAX_ANCHORS + 1], 1.).is_err());
        assert!(sky.vote(&[], f64::NAN).is_err());
        assert!(
            sky.vote(
                &[Anchor {
                    ray: V3::default(),
                    mmag: 6000
                }],
                1.
            )
            .is_err()
        );
    }
}
