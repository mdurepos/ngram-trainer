//! N-gram corpus loaded from compile-time-generated frequency tables.

#[derive(Debug, Clone)]
pub struct NgramEntry {
    pub text: String,
    pub size: u8,
    pub base_freq: u64,
}

const BIGRAMS: &str = include_str!(concat!(env!("OUT_DIR"), "/ngrams_2.txt"));
const TRIGRAMS: &str = include_str!(concat!(env!("OUT_DIR"), "/ngrams_3.txt"));
const TETRAGRAMS: &str = include_str!(concat!(env!("OUT_DIR"), "/ngrams_4.txt"));

pub fn load_all() -> Vec<NgramEntry> {
    let mut out = Vec::with_capacity(4400);
    for (raw, n) in [(BIGRAMS, 2u8), (TRIGRAMS, 3), (TETRAGRAMS, 4)] {
        for line in raw.lines() {
            let mut parts = line.split('\t');
            let text = match parts.next() {
                Some(t) if !t.is_empty() => t.to_string(),
                _ => continue,
            };
            let base_freq: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            out.push(NgramEntry { text, size: n, base_freq });
        }
    }
    out
}
