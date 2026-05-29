//! Raw-data export for offline analysis (CSV / JSON to stdout).
//!
//! `--export csv`  emits the per-attempt event log (one row per typed n-gram).
//! `--export json` emits a self-contained dump of every table, ideal for
//! feeding to a notebook or an LLM for analysis.

use crate::db::{now_ms, Db};
use anyhow::Result;
use std::io::Write;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Format {
    Csv,
    Json,
}

pub fn export(db: &Db, format: Format) -> Result<()> {
    match format {
        Format::Csv => export_csv(db),
        Format::Json => export_json(db),
    }
}

/// Per-attempt event log: the granular table most useful for plotting.
fn export_csv(db: &Db) -> Result<()> {
    let mut out = String::new();
    out.push_str("session_id,ts,ngram,size,activation_ms,execution_ms,errors\n");
    let mut stmt = db.conn.prepare(
        "SELECT a.session_id, a.ts, a.ngram,
                COALESCE(n.size, length(a.ngram)) AS size,
                a.activation_ms, a.execution_ms, a.errors
         FROM attempts a
         LEFT JOIN ngrams n ON n.text = a.ngram
         ORDER BY a.ts",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, Option<i64>>(4)?,
            r.get::<_, i64>(5)?,
            r.get::<_, i64>(6)?,
        ))
    })?;
    for row in rows {
        let (sid, ts, ngram, size, act, exec, errs) = row?;
        out.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            sid,
            ts,
            csv_field(&ngram),
            size,
            act.map(|v| v.to_string()).unwrap_or_default(),
            exec,
            errs,
        ));
    }
    write_stdout(&out)
}

/// Full dump of every table as one self-describing JSON object.
fn export_json(db: &Db) -> Result<()> {
    let mut out = String::with_capacity(256 * 1024);
    out.push_str("{\n");
    out.push_str(&format!("  \"exported_at_ms\": {},\n", now_ms()));

    // sessions
    out.push_str("  \"sessions\": [");
    let mut stmt = db
        .conn
        .prepare("SELECT id, started_at, ended_at, count FROM sessions ORDER BY id")?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, Option<i64>>(2)?,
            r.get::<_, i64>(3)?,
        ))
    })?;
    let mut first = true;
    for row in rows {
        let (id, started, ended, count) = row?;
        push_sep(&mut out, &mut first);
        out.push_str(&format!(
            "{{\"id\":{},\"started_at\":{},\"ended_at\":{},\"count\":{}}}",
            id,
            started,
            opt_i64(ended),
            count
        ));
    }
    out.push_str("],\n");

    // attempts
    out.push_str("  \"attempts\": [");
    let mut stmt = db.conn.prepare(
        "SELECT session_id, ngram, activation_ms, execution_ms, errors, ts
         FROM attempts ORDER BY ts",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, Option<i64>>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, i64>(4)?,
            r.get::<_, i64>(5)?,
        ))
    })?;
    let mut first = true;
    for row in rows {
        let (sid, ngram, act, exec, errs, ts) = row?;
        push_sep(&mut out, &mut first);
        out.push_str(&format!(
            "{{\"session_id\":{},\"ngram\":\"{}\",\"activation_ms\":{},\"execution_ms\":{},\"errors\":{},\"ts\":{}}}",
            sid,
            esc(&ngram),
            opt_i64(act),
            exec,
            errs,
            ts
        ));
    }
    out.push_str("],\n");

    // ngrams (aggregate state)
    out.push_str("  \"ngrams\": [");
    let mut stmt = db.conn.prepare(
        "SELECT text, size, base_freq, attempts, errors,
                ewma_activation_ms, ewma_execution_ms, last_seen
         FROM ngrams WHERE attempts > 0 ORDER BY text",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, i64>(4)?,
            r.get::<_, Option<f64>>(5)?,
            r.get::<_, Option<f64>>(6)?,
            r.get::<_, Option<i64>>(7)?,
        ))
    })?;
    let mut first = true;
    for row in rows {
        let (text, size, freq, attp, errs, act, exec, last) = row?;
        push_sep(&mut out, &mut first);
        out.push_str(&format!(
            "{{\"text\":\"{}\",\"size\":{},\"base_freq\":{},\"attempts\":{},\"errors\":{},\"ewma_activation_ms\":{},\"ewma_execution_ms\":{},\"last_seen\":{}}}",
            esc(&text),
            size,
            freq,
            attp,
            errs,
            opt_f64(act),
            opt_f64(exec),
            opt_i64(last)
        ));
    }
    out.push_str("],\n");

    // letter_errors
    out.push_str("  \"letters\": [");
    let mut stmt = db
        .conn
        .prepare("SELECT letter, attempts, errors FROM letter_errors ORDER BY letter")?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
        ))
    })?;
    let mut first = true;
    for row in rows {
        let (letter, attp, errs) = row?;
        push_sep(&mut out, &mut first);
        out.push_str(&format!(
            "{{\"letter\":\"{}\",\"attempts\":{},\"errors\":{}}}",
            esc(&letter),
            attp,
            errs
        ));
    }
    out.push_str("]\n}\n");

    write_stdout(&out)
}

/// Write to stdout, treating a closed pipe (e.g. `| head`) as a clean exit
/// rather than a panic.
fn write_stdout(s: &str) -> Result<()> {
    match std::io::stdout().write_all(s.as_bytes()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn push_sep(out: &mut String, first: &mut bool) {
    if *first {
        *first = false;
    } else {
        out.push(',');
    }
}

fn opt_i64(v: Option<i64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{}", x),
        _ => "null".into(),
    }
}

/// Quote a CSV field and escape embedded quotes (RFC-4180).
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Escape a string for inclusion in a JSON string literal.
fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}
