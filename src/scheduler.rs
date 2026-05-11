//! Pick the next n-gram via weighted sampling on a hardness score.

use crate::db::NgramStat;
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use std::collections::VecDeque;

pub struct Scheduler {
    pool: Vec<NgramStat>,
    recent: VecDeque<String>,
    cooldown: usize,
    rng: ThreadRng,
}

impl Scheduler {
    pub fn pool_ref(&self) -> &[NgramStat] {
        &self.pool
    }

    pub fn new(pool: Vec<NgramStat>) -> Self {
        Self {
            pool,
            recent: VecDeque::new(),
            cooldown: 3,
            rng: thread_rng(),
        }
    }

    pub fn pick(&mut self) -> &NgramStat {
        // Compute z-scores over seen subset for activation and execution.
        let seen: Vec<&NgramStat> = self
            .pool
            .iter()
            .filter(|s| s.attempts > 0 && s.ewma_execution_ms.is_some())
            .collect();
        let (act_mean, act_std) = mean_std(seen.iter().filter_map(|s| s.ewma_activation_ms));
        // Per-interval execution: divide by (size - 1) so 2/3/4-grams are comparable.
        let (exec_mean, exec_std) = mean_std(seen.iter().filter_map(|s| {
            s.ewma_execution_ms
                .map(|v| v / (s.size.saturating_sub(1).max(1) as f64))
        }));

        // Base-frequency cold-start: weight by log(base_freq) so unseen are sampled
        // roughly proportional to natural frequency. Total weight then blends:
        //   weight = freq_prior * (1 + 4 * hardness_score)
        let max_base = self.pool.iter().map(|s| s.base_freq).max().unwrap_or(1) as f64;

        let weights: Vec<f64> = self
            .pool
            .iter()
            .map(|s| {
                if self.recent.iter().any(|r| r == &s.text) {
                    return 0.0;
                }
                let freq_prior = ((s.base_freq as f64 + 1.0).ln())
                    / ((max_base + 1.0).ln());
                let hardness = if s.attempts == 0 {
                    0.5 // unknown — moderate
                } else {
                    let za = match (s.ewma_activation_ms, act_std) {
                        (Some(v), std) if std > 0.0 => (v - act_mean) / std,
                        _ => 0.0,
                    };
                    let exec_per = s
                        .ewma_execution_ms
                        .map(|v| v / (s.size.saturating_sub(1).max(1) as f64));
                    let ze = match (exec_per, exec_std) {
                        (Some(v), std) if std > 0.0 => (v - exec_mean) / std,
                        _ => 0.0,
                    };
                    let err = s.errors as f64 / s.attempts as f64;
                    // Equal weight on activation and execution; small bump for errors.
                    let raw = 0.4 * za + 0.4 * ze + 0.2 * err * 5.0;
                    // Squash to [0,1]ish
                    1.0 / (1.0 + (-raw).exp())
                };
                freq_prior * (1.0 + 4.0 * hardness)
            })
            .collect();

        let idx = match WeightedIndex::new(&weights) {
            Ok(d) => d.sample(&mut self.rng),
            Err(_) => self.rng.gen_range(0..self.pool.len()),
        };
        let chosen = &self.pool[idx];
        self.recent.push_back(chosen.text.clone());
        while self.recent.len() > self.cooldown {
            self.recent.pop_front();
        }
        &self.pool[idx]
    }

    /// Update an in-memory stat after an attempt so subsequent picks see fresh hardness.
    pub fn update(&mut self, text: &str, activation_ms: Option<u64>, execution_ms: u64, errors: u32) {
        let alpha = 0.2f64;
        if let Some(s) = self.pool.iter_mut().find(|s| s.text == text) {
            s.attempts += 1;
            s.errors += errors as u64;
            s.ewma_execution_ms = Some(match s.ewma_execution_ms {
                Some(p) => alpha * execution_ms as f64 + (1.0 - alpha) * p,
                None => execution_ms as f64,
            });
            if let Some(v) = activation_ms {
                s.ewma_activation_ms = Some(match s.ewma_activation_ms {
                    Some(p) => alpha * v as f64 + (1.0 - alpha) * p,
                    None => v as f64,
                });
            }
        }
    }
}

fn mean_std<I: Iterator<Item = f64>>(it: I) -> (f64, f64) {
    let v: Vec<f64> = it.collect();
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64;
    (mean, var.sqrt())
}
