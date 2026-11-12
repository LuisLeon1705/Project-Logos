//! Word vectors learned by Random Indexing (Kanerva, Kristofersson & Holst 2000).
//!
//! Every word has a fixed *index vector*: 8192 dimensions, all zero except
//! [`INDEX_NONZERO`] entries of +1 or -1 at positions given by the word's hash (nothing is
//! stored). Its *context vector* is the sum of the index vectors of the content words that
//! appeared within [`WINDOW`] words of it. Words used in similar places end up with similar
//! context vectors: no gradients, only local additions.
//!
//! Context vectors are kept as `i8` rows in a hashed table ([`WORD_ROWS`] rows, 512 MiB); a row
//! is halved when an entry would overflow. Each row belongs to one word (32-bit tag) and has a
//! vote counter: another word that maps to the same row takes a vote away, and only takes the
//! row over when no votes are left (as in the Space-Saving / Misra-Gries counters). Frequent
//! words keep their rows; two words never share a vector. Before comparing, the vectors are normalized and
//! the direction shared by every word (the sum of all additions) is removed.
//!
//! Similar vectors are turned into equal keys with SimHash (Charikar 2002): the signs of the
//! vector's projections on fixed random ±1 hyperplanes. Two vectors at angle θ get each
//! bit equal with probability 1 - θ/π.

use anyhow::Result;
use std::io::{Read, Write};

use crate::context_tables::mix64;

/// Dimensions of a word vector (the same hyperdimensional size as the rest of the brain).
pub const WORD_DIM: usize = 8192;
/// Rows of the hashed context-vector table: 65 536 x 8192 bytes = 512 MiB.
pub const WORD_ROWS: usize = 65536;
/// Non-zero entries of an index vector.
pub const INDEX_NONZERO: usize = 8;
/// Content words on each side that count as context.
pub const WINDOW: usize = 2;
/// SimHash bits of the question topic: 64 topics. With 1024, the 150 held-out questions got
/// 83 different topics at 20 MB and the topic table shared almost nothing.
pub const TOPIC_BITS: usize = 6;
/// SimHash bits of a single word: 4096 word groups.
pub const CLUSTER_BITS: usize = 12;

/// Context vectors of every word, and the hyperplanes used to compare them.
#[derive(Clone)]
pub struct WordSpace {
    rows: Vec<i8>,
    n_rows: usize,
    /// Word owning each row (0 = free).
    tags: Vec<u32>,
    /// Votes of the owner: +1 per addition of its own, -1 per addition of another word.
    votes: Vec<u32>,
    /// Sum of every addition: the direction all words share, removed before comparing.
    total: Vec<f32>,
    /// `TOPIC_BITS + CLUSTER_BITS` random ±1 hyperplanes (derived from a fixed seed, not saved).
    planes: Vec<f32>,
}

/// Position and sign of each non-zero entry of a word's index vector.
#[inline]
fn index_entries(word: u64) -> [(usize, f32); INDEX_NONZERO] {
    let mut out = [(0usize, 0.0f32); INDEX_NONZERO];
    let mut z = word ^ 0x1D8E_4E27_C47D_124F;
    for e in out.iter_mut() {
        z = mix64(z.wrapping_add(0x9E37_79B9_7F4A_7C15));
        *e = ((z as usize) & (WORD_DIM - 1), if z >> 63 == 0 { 1.0 } else { -1.0 });
    }
    out
}

impl WordSpace {
    /// `divisor` shrinks the table for tests (1 = the real 512 MiB).
    pub fn new(divisor: usize) -> Self {
        let n_rows = (WORD_ROWS / divisor.max(1)).max(16).next_power_of_two();
        let n_planes = TOPIC_BITS + CLUSTER_BITS;
        let mut planes = vec![0.0f32; n_planes * WORD_DIM];
        let mut z = 0x5EED_0F_4B1D_u64;
        for p in planes.iter_mut() {
            z = mix64(z.wrapping_add(0x9E37_79B9_7F4A_7C15));
            *p = if z & 1 == 0 { 1.0 } else { -1.0 };
        }
        Self {
            rows: vec![0; n_rows * WORD_DIM],
            n_rows,
            tags: vec![0; n_rows],
            votes: vec![0; n_rows],
            total: vec![0.0; WORD_DIM],
            planes,
        }
    }

    #[inline]
    fn row_index(&self, word: u64) -> usize {
        (mix64(word ^ 0xA076_1D64_78BD_642F) as usize) & (self.n_rows - 1)
    }

    #[inline]
    fn tag(word: u64) -> u32 {
        ((mix64(word ^ 0x2545_F491_4F6C_DD1D) >> 32) as u32).max(1)
    }

    /// Adds the index vector of `neighbor` to the context vector of `word`.
    pub fn add(&mut self, word: u64, neighbor: u64) {
        let r = self.row_index(word);
        let tag = Self::tag(word);
        let row = &mut self.rows[r * WORD_DIM..(r + 1) * WORD_DIM];
        if self.tags[r] != tag {
            if self.votes[r] > 1 {
                self.votes[r] -= 1;
                return;
            }
            // Take the row over: the previous owner's additions leave the shared direction.
            for (t, v) in self.total.iter_mut().zip(row.iter_mut()) {
                *t -= *v as f32;
                *v = 0;
            }
            self.tags[r] = tag;
            self.votes[r] = 0;
        }
        self.votes[r] = self.votes[r].saturating_add(1);
        let entries = index_entries(neighbor);
        if entries.iter().any(|&(p, s)| (row[p] as f32 + s).abs() > 127.0) {
            for (t, v) in self.total.iter_mut().zip(row.iter_mut()) {
                let half = *v / 2;
                *t -= (*v - half) as f32;
                *v = half;
            }
        }
        for &(p, s) in &entries {
            row[p] = (row[p] as f32 + s) as i8;
            self.total[p] += s;
        }
    }

    /// Normalized context vector of `word` without the shared direction, or `None` if the
    /// word was never seen with a neighbor.
    pub fn centered(&self, word: u64) -> Option<Vec<f32>> {
        let r = self.row_index(word);
        if self.tags[r] != Self::tag(word) {
            return None;
        }
        let row = &self.rows[r * WORD_DIM..(r + 1) * WORD_DIM];
        let mut v: Vec<f32> = row.iter().map(|&x| x as f32).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm == 0.0 {
            return None;
        }
        let g_norm = self.total.iter().map(|x| x * x).sum::<f32>().sqrt();
        let along = if g_norm > 0.0 {
            v.iter().zip(&self.total).map(|(a, b)| a * b).sum::<f32>() / (norm * g_norm)
        } else {
            0.0
        };
        for (x, &g) in v.iter_mut().zip(&self.total) {
            *x = *x / norm - if g_norm > 0.0 { along * g / g_norm } else { 0.0 };
        }
        Some(v)
    }

    /// Cosine similarity of two words (diagnostics).
    pub fn similarity(&self, a: u64, b: u64) -> Option<f32> {
        let (x, y) = (self.centered(a)?, self.centered(b)?);
        let dot: f32 = x.iter().zip(&y).map(|(p, q)| p * q).sum();
        let nx = x.iter().map(|p| p * p).sum::<f32>().sqrt();
        let ny = y.iter().map(|p| p * p).sum::<f32>().sqrt();
        (nx > 0.0 && ny > 0.0).then(|| dot / (nx * ny))
    }

    fn simhash(&self, v: &[f32], first_plane: usize, bits: usize) -> u32 {
        let mut code = 0u32;
        for k in 0..bits {
            let plane = &self.planes[(first_plane + k) * WORD_DIM..(first_plane + k + 1) * WORD_DIM];
            let dot: f32 = plane.iter().zip(v).map(|(p, x)| p * x).sum();
            code |= ((dot >= 0.0) as u32) << k;
        }
        code
    }

    /// Topic of a question: SimHash of the weighted sum of its words' vectors. 0 = no word of
    /// the question has a vector; otherwise 1 + a [`TOPIC_BITS`]-bit code.
    pub fn topic(&self, words: &[(u64, f64)]) -> u32 {
        let mut sum = vec![0.0f32; WORD_DIM];
        let mut any = false;
        for &(w, weight) in words {
            if let Some(v) = self.centered(w) {
                any = true;
                for (s, x) in sum.iter_mut().zip(&v) {
                    *s += weight as f32 * x;
                }
            }
        }
        if any { 1 + self.simhash(&sum, 0, TOPIC_BITS) } else { 0 }
    }

    /// Group of a single word (similar words share it with high probability). 0 = no vector.
    pub fn cluster(&self, word: u64) -> u32 {
        match self.centered(word) {
            Some(v) => 1 + self.simhash(&v, TOPIC_BITS, CLUSTER_BITS),
            None => 0,
        }
    }

    /// Fraction of rows that have some content.
    pub fn occupancy(&self) -> (u64, u64) {
        let used = self.tags.iter().filter(|&&t| t != 0).count();
        (used as u64, self.n_rows as u64)
    }

    pub fn write_to(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(&(self.n_rows as u64).to_le_bytes())?;
        // i8 and u8 have the same layout.
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(self.rows.as_ptr() as *const u8, self.rows.len()) };
        w.write_all(bytes)?;
        for (t, v) in self.tags.iter().zip(&self.votes) {
            w.write_all(&t.to_le_bytes())?;
            w.write_all(&v.to_le_bytes())?;
        }
        for x in &self.total {
            w.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read_from(&mut self, r: &mut impl Read) -> Result<()> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let n_rows = u64::from_le_bytes(buf) as usize;
        if n_rows != self.n_rows {
            self.n_rows = n_rows;
            self.rows = vec![0; n_rows * WORD_DIM];
            self.tags = vec![0; n_rows];
            self.votes = vec![0; n_rows];
        }
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.rows.as_mut_ptr() as *mut u8, self.rows.len())
        };
        r.read_exact(bytes)?;
        let mut f = [0u8; 4];
        for (t, v) in self.tags.iter_mut().zip(self.votes.iter_mut()) {
            r.read_exact(&mut f)?;
            *t = u32::from_le_bytes(f);
            r.read_exact(&mut f)?;
            *v = u32::from_le_bytes(f);
        }
        for x in self.total.iter_mut() {
            r.read_exact(&mut f)?;
            *x = f32::from_le_bytes(f);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words that share neighbors become similar; words with different neighbors do not.
    #[test]
    fn shared_contexts_make_words_similar() {
        let mut ws = WordSpace::new(64);
        let (a, b, c) = (101u64, 202u64, 303u64);
        for n in 0..40u64 {
            ws.add(a, 1000 + n % 10);
            ws.add(b, 1000 + (n + 3) % 10);
            ws.add(c, 5000 + n % 10);
            // Background words, so that a and b are not the direction shared by everything.
            for k in 0..20u64 {
                ws.add(10_000 + k, 20_000 + 10 * k + n % 10);
            }
        }
        let ab = ws.similarity(a, b).unwrap();
        let ac = ws.similarity(a, c).unwrap();
        assert!(ab > 0.5, "ab = {ab}");
        assert!(ab > ac + 0.3, "ab = {ab}, ac = {ac}");
        assert_eq!(ws.cluster(999_999), 0);
        assert!(ws.topic(&[(a, 1.0)]) > 0);
    }

    /// With few rows, a frequent word keeps its vector while many rare words pass through.
    #[test]
    fn frequent_words_keep_their_rows() {
        let mut ws = WordSpace::new(usize::MAX);
        for n in 0..200u64 {
            ws.add(7, 1000 + n % 10);
        }
        for k in 0..64u64 {
            ws.add(50_000 + k, 9);
        }
        assert!(ws.centered(7).is_some());
        // A rare word that lost its row has no vector instead of someone else's.
        let lost = (50_000..50_064u64).filter(|&w| ws.centered(w).is_none()).count();
        assert!(lost > 0);
    }
}
