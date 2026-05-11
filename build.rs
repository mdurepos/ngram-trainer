//! Build script: reads data/google-books-common-words.txt and emits
//! per-size n-gram frequency tables (top-K each) to $OUT_DIR.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

const SIZES: [usize; 3] = [2, 3, 4];
const TOP_K: [usize; 3] = [400, 1500, 2500];

fn main() {
    println!("cargo:rerun-if-changed=data/google-books-common-words.txt");
    println!("cargo:rerun-if-changed=build.rs");

    let src = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("data/google-books-common-words.txt");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    let file = fs::File::open(&src).expect("missing data/google-books-common-words.txt");
    let reader = BufReader::new(file);

    let mut counts: [HashMap<String, u64>; 3] = Default::default();

    for line in reader.lines() {
        let line = line.unwrap();
        let mut parts = line.split('\t');
        let word = match parts.next() {
            Some(w) => w.to_lowercase(),
            None => continue,
        };
        let freq: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        if freq == 0 {
            continue;
        }
        if !word.chars().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let chars: Vec<char> = word.chars().collect();
        for (i, &n) in SIZES.iter().enumerate() {
            if chars.len() < n {
                continue;
            }
            for w in chars.windows(n) {
                let s: String = w.iter().collect();
                *counts[i].entry(s).or_insert(0) += freq;
            }
        }
    }

    for (i, &n) in SIZES.iter().enumerate() {
        let mut v: Vec<(String, u64)> = counts[i].drain().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v.truncate(TOP_K[i]);
        let path = out.join(format!("ngrams_{n}.txt"));
        let mut f = fs::File::create(&path).unwrap();
        for (s, c) in &v {
            writeln!(f, "{s}\t{c}").unwrap();
        }
    }
}
