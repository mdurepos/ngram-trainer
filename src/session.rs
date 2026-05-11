//! Session driver — runs a fixed-count session, owns timing + UI loop.

use crate::db::Db;
use crate::scheduler::Scheduler;
use crate::ui;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub struct SessionRunner<'a> {
    pub db: &'a Db,
    pub session_id: i64,
    pub scheduler: Scheduler,
    pub target: usize,
    pub warmup: usize,
}

#[derive(Debug, Clone)]
pub struct LiveState {
    /// Full ordered list of all n-grams for the session (warmup first, then counted).
    pub all_ngrams: Vec<String>,
    /// Index into `all_ngrams` of the current n-gram.
    pub cursor: usize,
    pub typed_current: String,    // correctly-typed prefix of current
    pub completed: usize,
    pub target: usize,
    pub warmup_remaining: usize,
    pub warmup_total: usize,
    pub recent_activations: Vec<u64>,
    pub recent_executions: Vec<u64>,
    pub wpm: f64,
    pub worst: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SessionSummary {
    pub completed: usize,
    pub target: usize,
    pub elapsed_secs: f64,
    pub total_chars: u64,
    pub total_errors: u64,
    pub wpm: f64,
    pub activations: Vec<u64>,
    pub executions: Vec<u64>,
    /// Top n-grams by avg activation_ms within this session.
    /// (text, avg_activation_ms (None if no activation samples), avg_exec_ms, errors)
    pub worst_ngrams: Vec<(String, Option<f64>, f64, u64)>,
    /// True if user aborted with esc/ctrl-c.
    pub aborted: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum PostAction {
    Again,
    Quit,
}

impl<'a> SessionRunner<'a> {
    pub fn run<B: ratatui::backend::Backend>(
        mut self,
        terminal: &mut ratatui::Terminal<B>,
    ) -> Result<SessionSummary> {
        let total = self.target + self.warmup;
        let mut all_ngrams = Vec::with_capacity(total);
        for _ in 0..total {
            all_ngrams.push(self.scheduler.pick().text.clone());
        }
        let mut state = LiveState {
            all_ngrams,
            cursor: 0,
            typed_current: String::new(),
            completed: 0,
            target: self.target,
            warmup_remaining: self.warmup,
            warmup_total: self.warmup,
            recent_activations: Vec::new(),
            recent_executions: Vec::new(),
            wpm: 0.0,
            worst: Vec::new(),
        };
        self.refresh_worst(&mut state);

        let session_start = Instant::now();
        let mut prev_end: Option<Instant> = None;
        let mut first_keystroke: Option<Instant> = None;
        let mut total_chars: u64 = 0;
        let mut total_errors: u64 = 0;
        let mut error_flash_until: Option<Instant> = None;
        // Per-ngram in-session aggregates:
        //   (sum_exec_ms, sum_act_ms, attempts_completed, act_samples, errors)
        let mut per_ngram: HashMap<String, (u64, u64, u32, u32, u32)> = HashMap::new();
        let mut all_activations: Vec<u64> = Vec::new();
        let mut all_executions: Vec<u64> = Vec::new();
        let mut aborted = false;

        loop {
            terminal.draw(|f| ui::draw(f, &state, error_flash_until.is_some()))?;

            if let Some(until) = error_flash_until {
                if Instant::now() >= until {
                    error_flash_until = None;
                }
            }

            if !event::poll(Duration::from_millis(30))? {
                continue;
            }
            let Event::Key(k) = event::read()? else { continue };
            if k.kind != KeyEventKind::Press {
                continue;
            }
            if matches!(k.code, KeyCode::Esc)
                || (k.modifiers.contains(KeyModifiers::CONTROL)
                    && matches!(k.code, KeyCode::Char('c')))
            {
                aborted = true;
                break;
            }
            let KeyCode::Char(c) = k.code else { continue };

            let current = state.all_ngrams[state.cursor].clone();
            let next_expected = current.chars().nth(state.typed_current.chars().count());
            let Some(expected) = next_expected else { continue };

            let now = Instant::now();
            if c == expected {
                if state.typed_current.is_empty() {
                    first_keystroke = Some(now);
                }
                state.typed_current.push(c);
                let in_warmup = state.warmup_remaining > 0;
                if !in_warmup {
                    total_chars += 1;
                    self.db.record_letter(c, false)?;
                }

                if state.typed_current == current {
                    let exec_ms = first_keystroke
                        .map(|s| now.duration_since(s).as_millis() as u64)
                        .unwrap_or(0);
                    let act_ms = match (prev_end, first_keystroke) {
                        (Some(p), Some(f)) => Some(f.duration_since(p).as_millis() as u64),
                        _ => None,
                    };
                    if in_warmup {
                        state.warmup_remaining -= 1;
                    } else {
                        self.db
                            .record_attempt(self.session_id, &current, act_ms, exec_ms, 0)?;
                        self.scheduler.update(&current, act_ms, exec_ms, 0);
                        let entry = per_ngram.entry(current.clone()).or_insert((0, 0, 0, 0, 0));
                        entry.0 += exec_ms;
                        entry.2 += 1;
                        if let Some(v) = act_ms {
                            entry.1 += v;
                            entry.3 += 1;
                        }
                        all_executions.push(exec_ms);
                        if let Some(v) = act_ms {
                            all_activations.push(v);
                            state.recent_activations.push(v);
                            if state.recent_activations.len() > 20 {
                                state.recent_activations.remove(0);
                            }
                        }
                        state.recent_executions.push(exec_ms);
                        if state.recent_executions.len() > 20 {
                            state.recent_executions.remove(0);
                        }
                        state.completed += 1;
                    }
                    prev_end = Some(now);
                    first_keystroke = None;
                    state.typed_current.clear();
                    state.cursor += 1;

                    let elapsed = session_start.elapsed().as_secs_f64().max(0.001);
                    state.wpm = (total_chars as f64 / 5.0) / (elapsed / 60.0);
                    self.refresh_worst(&mut state);

                    if state.cursor >= state.all_ngrams.len() {
                        break;
                    }
                }
            } else {
                let in_warmup = state.warmup_remaining > 0;
                if !in_warmup {
                    self.db.record_letter(c, true)?;
                    self.db
                        .record_attempt(self.session_id, &current, None, 0, 1)?;
                    self.scheduler.update(&current, None, 0, 1);
                    let entry = per_ngram.entry(current.clone()).or_insert((0, 0, 0, 0, 0));
                    entry.4 += 1;
                    total_errors += 1;
                }
                state.typed_current.clear();
                first_keystroke = None;
                error_flash_until = Some(now + Duration::from_millis(180));
            }
        }
        self.db.end_session(self.session_id, state.completed as u64)?;

        let elapsed = session_start.elapsed().as_secs_f64().max(0.001);
        let wpm = (total_chars as f64 / 5.0) / (elapsed / 60.0);
        let mut worst: Vec<(String, Option<f64>, f64, u64)> = per_ngram
            .into_iter()
            .filter(|(_, (_, _, n, _, _))| *n >= 1)
            .map(|(t, (sum_e, sum_a, n, n_a, errs))| {
                let avg_exec = sum_e as f64 / n as f64;
                let avg_act = if n_a > 0 {
                    Some(sum_a as f64 / n_a as f64)
                } else {
                    None
                };
                (t, avg_act, avg_exec, errs as u64)
            })
            .collect();
        // Sort by activation desc; entries without activation samples go last.
        // Desc by activation; n-grams without an activation sample sort last.
        worst.sort_by(|a, b| match (a.1, b.1) {
            (Some(av), Some(bv)) => bv.partial_cmp(&av).unwrap(),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => b.2.partial_cmp(&a.2).unwrap(),
        });
        worst.truncate(5);

        Ok(SessionSummary {
            completed: state.completed,
            target: state.target,
            elapsed_secs: elapsed,
            total_chars,
            total_errors,
            wpm,
            activations: all_activations,
            executions: all_executions,
            worst_ngrams: worst,
            aborted,
        })
    }

    fn refresh_worst(&self, state: &mut LiveState) {
        // Rank by activation EWMA (the current training focus). Fall back to
        // execution-per-stroke for ngrams that have execution but no activation
        // sample yet (only happens for the very first ngram of session 1).
        let mut v: Vec<_> = self
            .scheduler
            .pool_ref()
            .iter()
            .filter(|s| s.attempts >= 3 && s.ewma_activation_ms.is_some())
            .collect();
        v.sort_by(|a, b| {
            b.ewma_activation_ms
                .unwrap()
                .partial_cmp(&a.ewma_activation_ms.unwrap())
                .unwrap()
        });
        state.worst = v.iter().take(3).map(|s| s.text.clone()).collect();
    }
}

/// Render a post-session summary and wait for the user to choose Again or Quit.
pub fn post_session<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    summary: &SessionSummary,
) -> Result<PostAction> {
    loop {
        terminal.draw(|f| ui::draw_summary(f, summary))?;
        if !event::poll(Duration::from_millis(50))? {
            continue;
        }
        let Event::Key(k) = event::read()? else { continue };
        if k.kind != KeyEventKind::Press {
            continue;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
            return Ok(PostAction::Quit);
        }
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return Ok(PostAction::Quit),
            KeyCode::Enter | KeyCode::Char('r') | KeyCode::Char(' ') => {
                return Ok(PostAction::Again)
            }
            _ => {}
        }
    }
}
