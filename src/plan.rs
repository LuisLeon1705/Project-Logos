//! Episodic skeleton: which content words an answer touches, and in which order.
//!
//! While an answer is read, its content words (4+ bytes, not function words) are collected as
//! 32-bit ids. At the end of the sample the [`PLAN_LEN`] rarest ones (by their learned document
//! frequency among answers) are kept in order of appearance and turned into transitions
//! `(question word or pair, previous keyword) -> next keyword`, from [`START`] to [`END`]. The
//! list itself is thrown away: only the transition counts stay ([`WordTable`]), so nothing is a
//! stored answer.
//!
//! The [`Lexicon`] keeps how each keyword is written (lowercase bytes, up to
//! [`SPELLING_LEN`]), so that generation can push the bytes that complete a target word.

use anyhow::Result;
use std::io::{Read, Write};

use crate::context_tables::mix64;

/// Keywords kept per answer (and longest plan).
pub const PLAN_LEN: usize = 6;
/// Longest spelling stored in the lexicon.
pub const SPELLING_LEN: usize = 24;
/// Shortest keyword, in bytes.
pub const MIN_KEYWORD_LEN: usize = 4;
/// Pseudo-keywords for the start and the end of an answer.
pub const START: u32 = 1;
pub const END: u32 = 2;
/// Word pairs per transition slot.
const PAIRS: usize = 10;
/// Ways per set of the transition table.
const WAYS: usize = 2;

/// Id of a keyword (never [`START`] or [`END`]).
#[inline]
pub fn keyword_id(spelling: &[u8]) -> u32 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &c in spelling {
        h = (h ^ c as u64).wrapping_mul(0x1000_0000_01B3);
    }
    ((mix64(h) >> 32) as u32).max(16)
}

/// A word of an answer: id and spelling.
#[derive(Clone, Copy)]
pub struct AnswerWord {
    pub id: u32,
    pub len: u8,
    pub bytes: [u8; SPELLING_LEN],
}

/// Splits answer text into content words the same way the stream tracker does: letters are
/// ASCII alphanumerics and UTF-8 bytes, ASCII is lowercased, words of 4..=24 bytes that are not
/// function words are kept.
#[derive(Clone)]
pub struct AnswerTokenizer {
    buf: [u8; SPELLING_LEN],
    len: usize,
    overflow: bool,
}

impl Default for AnswerTokenizer {
    fn default() -> Self {
        Self { buf: [0; SPELLING_LEN], len: 0, overflow: false }
    }
}

impl AnswerTokenizer {
    #[inline]
    pub fn is_letter(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b >= 0x80
    }

    /// Feeds one byte; returns the word that this byte closes, if any.
    #[inline]
    pub fn push(&mut self, b: u8) -> Option<AnswerWord> {
        if Self::is_letter(b) {
            if self.len < SPELLING_LEN {
                self.buf[self.len] = b.to_ascii_lowercase();
                self.len += 1;
            } else {
                self.overflow = true;
            }
            return None;
        }
        self.flush()
    }

    /// Ends the current word (if any) and returns it when it is a keyword candidate.
    pub fn flush(&mut self) -> Option<AnswerWord> {
        let out = if !self.overflow
            && self.len >= MIN_KEYWORD_LEN
            && !crate::hdc_memory::is_function_word(&self.buf[..self.len])
        {
            Some(AnswerWord { id: keyword_id(&self.buf[..self.len]), len: self.len as u8, bytes: self.buf })
        } else {
            None
        };
        self.len = 0;
        self.overflow = false;
        out
    }

    /// The word being written (lowercased), for matching targets.
    pub fn partial(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.overflow = false;
    }

    /// All keyword candidates of a text (evaluation).
    pub fn words_of(text: &[u8]) -> Vec<AnswerWord> {
        let mut t = Self::default();
        let mut out: Vec<AnswerWord> = text.iter().filter_map(|&b| t.push(b)).collect();
        out.extend(t.flush());
        out
    }
}

/// Inverse document frequency of an answer word (document = answer).
#[inline]
pub fn answer_idf(df: f32, answers_seen: f64) -> f64 {
    ((answers_seen + 1.0) / (df as f64 + 0.5)).ln().max(0.05)
}

/// The [`PLAN_LEN`] rarest distinct words, in order of appearance.
pub fn keywords(words: &[AnswerWord], idf: impl Fn(u32) -> f64) -> Vec<AnswerWord> {
    let mut distinct: Vec<(usize, AnswerWord, f64)> = Vec::new();
    for (i, w) in words.iter().enumerate() {
        if !distinct.iter().any(|(_, d, _)| d.id == w.id) {
            distinct.push((i, *w, idf(w.id)));
        }
    }
    distinct.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    distinct.truncate(PLAN_LEN);
    distinct.sort_by_key(|d| d.0);
    distinct.into_iter().map(|d| d.1).collect()
}

/// Key of a transition: (question word or pair, previous keyword).
#[inline]
pub fn transition_key(question: u64, prev: u32) -> u64 {
    mix64(mix64(question ^ 0x5E1E_7000_0000_0005) ^ prev as u64)
}

// -------------------------------------------------------------------------------------------
// Transition table: key -> next keyword counts
// -------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
#[repr(C)]
struct WordSlot {
    tag: u16,
    _pad: u16,
    ids: [u32; PAIRS],
    counts: [u16; PAIRS],
}

const _: () = assert!(std::mem::size_of::<WordSlot>() == 64);

impl WordSlot {
    const EMPTY: Self = Self { tag: 0, _pad: 0, ids: [0; PAIRS], counts: [0; PAIRS] };

    fn total(&self) -> u32 {
        self.counts.iter().map(|&c| c as u32).sum()
    }

    fn add(&mut self, id: u32, amount: u16) {
        if let Some(i) = self.ids.iter().position(|&x| x == id && x != 0) {
            if self.counts[i] as u32 + amount as u32 > u16::MAX as u32 {
                for c in self.counts.iter_mut() {
                    *c /= 2;
                }
            }
            self.counts[i] = self.counts[i].saturating_add(amount);
            return;
        }
        // New next word: replaces the weakest pair.
        let (i, _) = self
            .counts
            .iter()
            .enumerate()
            .min_by_key(|&(_, &c)| c)
            .expect("PAIRS > 0");
        self.ids[i] = id;
        self.counts[i] = amount;
    }
}

/// Sparse table from a 64-bit context to counts of next keywords (2 ways per set, 64-byte
/// slots with a 16-bit tag and 10 `(id, count)` pairs).
#[derive(Clone)]
pub struct WordTable {
    slots: Vec<WordSlot>,
    sets: usize,
}

impl WordTable {
    pub fn new(budget_bytes: usize) -> Self {
        let n = (budget_bytes / (64 * WAYS)).max(1);
        let sets = if n.is_power_of_two() { n } else { n.next_power_of_two() / 2 };
        Self { slots: vec![WordSlot::EMPTY; sets * WAYS], sets }
    }

    #[inline]
    fn locate(&self, key: u64) -> (usize, u16) {
        let set = ((key >> 16) as usize) & (self.sets - 1);
        (set * WAYS, (key as u16).max(1))
    }

    /// Adds `amount` (in whole counts) for `id` after `key`.
    pub fn update(&mut self, key: u64, id: u32, amount: f32) {
        let (base, tag) = self.locate(key);
        let amount = amount.round().clamp(1.0, 255.0) as u16;
        let ways = &mut self.slots[base..base + WAYS];
        if let Some(s) = ways.iter_mut().find(|s| s.tag == tag) {
            s.add(id, amount);
            return;
        }
        let s = ways.iter_mut().min_by_key(|s| s.total()).expect("WAYS > 0");
        *s = WordSlot::EMPTY;
        s.tag = tag;
        s.add(id, amount);
    }

    /// Next keywords after `key`, as `(id, probability)`; empty if the context is unknown.
    pub fn next(&self, key: u64) -> Vec<(u32, f32)> {
        let (base, tag) = self.locate(key);
        match self.slots[base..base + WAYS].iter().find(|s| s.tag == tag) {
            Some(s) => {
                let total = s.total().max(1) as f32;
                s.ids
                    .iter()
                    .zip(s.counts.iter())
                    .filter(|&(&id, &c)| id != 0 && c > 0)
                    .map(|(&id, &c)| (id, c as f32 / total))
                    .collect()
            }
            None => Vec::new(),
        }
    }

    pub fn occupancy(&self) -> (u64, u64) {
        (self.slots.iter().filter(|s| s.tag != 0).count() as u64, self.slots.len() as u64)
    }

    pub fn write_to(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(&(self.sets as u64).to_le_bytes())?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.slots.as_ptr() as *const u8, self.slots.len() * 64)
        };
        w.write_all(bytes)?;
        Ok(())
    }

    pub fn read_from(&mut self, r: &mut impl Read) -> Result<()> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let sets = u64::from_le_bytes(buf) as usize;
        if sets != self.sets {
            self.sets = sets;
            self.slots = vec![WordSlot::EMPTY; sets * WAYS];
        }
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.slots.as_mut_ptr() as *mut u8, self.slots.len() * 64)
        };
        r.read_exact(bytes)?;
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------
// Lexicon: keyword id -> spelling
// -------------------------------------------------------------------------------------------

/// Entries of the lexicon: 1 M x 32 bytes = 32 MiB.
pub const LEXICON_ENTRIES: usize = 1 << 20;

#[derive(Clone, Copy)]
#[repr(C)]
struct LexEntry {
    id: u32,
    len: u8,
    bytes: [u8; SPELLING_LEN],
    _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<LexEntry>() == 32);

/// How each keyword is written. A slot keeps the first word stored in it.
#[derive(Clone)]
pub struct Lexicon {
    entries: Vec<LexEntry>,
}

impl Lexicon {
    pub fn new(divisor: usize) -> Self {
        let n = (LEXICON_ENTRIES / divisor.max(1)).max(64).next_power_of_two();
        Self { entries: vec![LexEntry { id: 0, len: 0, bytes: [0; SPELLING_LEN], _pad: [0; 3] }; n] }
    }

    #[inline]
    fn index(&self, id: u32) -> usize {
        (mix64(id as u64 ^ 0x1E81_C000_0000_0000) as usize) & (self.entries.len() - 1)
    }

    pub fn insert(&mut self, w: &AnswerWord) {
        let i = self.index(w.id);
        let e = &mut self.entries[i];
        if e.id == 0 {
            *e = LexEntry { id: w.id, len: w.len, bytes: w.bytes, _pad: [0; 3] };
        }
    }

    pub fn get(&self, id: u32) -> Option<AnswerWord> {
        let e = &self.entries[self.index(id)];
        (e.id == id).then_some(AnswerWord { id, len: e.len, bytes: e.bytes })
    }

    pub fn occupancy(&self) -> (u64, u64) {
        (self.entries.iter().filter(|e| e.id != 0).count() as u64, self.entries.len() as u64)
    }

    pub fn write_to(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(&(self.entries.len() as u64).to_le_bytes())?;
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.entries.as_ptr() as *const u8, self.entries.len() * 32)
        };
        w.write_all(bytes)?;
        Ok(())
    }

    pub fn read_from(&mut self, r: &mut impl Read) -> Result<()> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let n = u64::from_le_bytes(buf) as usize;
        if n != self.entries.len() {
            self.entries = vec![LexEntry { id: 0, len: 0, bytes: [0; SPELLING_LEN], _pad: [0; 3] }; n];
        }
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.entries.as_mut_ptr() as *mut u8, self.entries.len() * 32)
        };
        r.read_exact(bytes)?;
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------
// The plan of one answer
// -------------------------------------------------------------------------------------------

/// One target word of a plan, with the probability that the answer ends right after it.
#[derive(Clone, Copy)]
pub struct PlanStep {
    pub word: AnswerWord,
    pub end_after: f32,
}

/// Builds a plan by following the transitions from [`START`]. `votes(prev)` returns the
/// weighted next-keyword votes of every question word / pair after `prev`. The next word is the
/// one with the highest vote x `rarity(word)` (otherwise the plan is made of the keywords that
/// follow every question, measured: precision 0.18 at 20 MB); ending is decided on the raw votes.
/// Stops at [`END`], at [`PLAN_LEN`] words or when no known word follows. Returns the steps and
/// the probability of ending right away.
pub fn build_plan(
    votes: impl Fn(u32) -> Vec<(u32, f32)>,
    rarity: impl Fn(u32) -> f32,
    lexicon: &Lexicon,
) -> (Vec<PlanStep>, f32) {
    let mut steps: Vec<PlanStep> = Vec::new();
    let mut prev = START;
    let mut end_first = 0.0f32;
    for _ in 0..PLAN_LEN {
        let v = votes(prev);
        let total: f32 = v.iter().map(|x| x.1).sum();
        if total <= 0.0 {
            break;
        }
        let p_end = v.iter().filter(|x| x.0 == END).map(|x| x.1).sum::<f32>() / total;
        match steps.last_mut() {
            Some(last) => last.end_after = p_end,
            None => end_first = p_end,
        }
        let best = v
            .iter()
            .filter(|x| x.0 != END && x.0 != START && !steps.iter().any(|s| s.word.id == x.0))
            .filter_map(|x| lexicon.get(x.0).map(|w| (w, x.1, x.1 * rarity(x.0))))
            .max_by(|a, b| a.2.total_cmp(&b.2).then(b.0.id.cmp(&a.0.id)));
        let Some((word, score, _)) = best else { break };
        // END is the most voted continuation: the answer is complete.
        if p_end * total > score {
            break;
        }
        steps.push(PlanStep { word, end_after: 1.0 });
        prev = word.id;
    }
    if let Some(last) = steps.last_mut() {
        if last.end_after >= 1.0 {
            // Not measured (plan cut at PLAN_LEN or no known follower): ask the table.
            let v = votes(last.word.id);
            let total: f32 = v.iter().map(|x| x.1).sum();
            last.end_after = if total > 0.0 {
                v.iter().filter(|x| x.0 == END).map(|x| x.1).sum::<f32>() / total
            } else {
                0.5
            };
        }
    }
    (steps, end_first)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(s: &str) -> AnswerWord {
        AnswerTokenizer::words_of(s.as_bytes())[0]
    }

    #[test]
    fn tokenizer_keeps_content_words_in_order() {
        let ws = AnswerTokenizer::words_of("La fotosíntesis es el proceso de las plantas.".as_bytes());
        let names: Vec<String> =
            ws.iter().map(|w| String::from_utf8_lossy(&w.bytes[..w.len as usize]).into_owned()).collect();
        assert_eq!(names, ["fotosíntesis", "proceso", "plantas"]);
    }

    #[test]
    fn transitions_build_the_learned_plan() {
        let mut t = WordTable::new(1 << 16);
        let mut lex = Lexicon::new(1 << 10);
        let (a, b) = (word("plantas"), word("clorofila"));
        lex.insert(&a);
        lex.insert(&b);
        let q = 12345u64;
        for _ in 0..3 {
            t.update(transition_key(q, START), a.id, 1.0);
            t.update(transition_key(q, a.id), b.id, 1.0);
            t.update(transition_key(q, b.id), END, 1.0);
        }
        let votes = |prev: u32| t.next(transition_key(q, prev));
        let (plan, end_first) = build_plan(votes, |_| 1.0, &lex);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].word.id, a.id);
        assert_eq!(plan[1].word.id, b.id);
        assert_eq!(end_first, 0.0);
        assert!(plan[1].end_after > 0.99);
        // An unknown question gets no plan.
        let (none, _) = build_plan(|prev| t.next(transition_key(999, prev)), |_| 1.0, &lex);
        assert!(none.is_empty());
    }

    #[test]
    fn keywords_are_the_rarest_in_order() {
        let ws = AnswerTokenizer::words_of(b"agua comun rara comun agua especial");
        let rare = keyword_id(b"rara");
        let special = keyword_id(b"especial");
        let k = keywords(&ws, |id| if id == rare || id == special { 5.0 } else { 1.0 });
        assert_eq!(k[0].id, keyword_id(b"agua")); // ties keep the first ones
        assert!(k.iter().position(|w| w.id == rare) < k.iter().position(|w| w.id == special));
    }
}
