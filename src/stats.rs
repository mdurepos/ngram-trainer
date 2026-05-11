//! Stats report (printed to stdout, not in TUI).

use crate::db::Db;
use anyhow::Result;

pub fn report(db: &Db) -> Result<()> {
    let mut stmt = db.conn.prepare(
        "SELECT text, size, attempts, errors, ewma_activation_ms, ewma_execution_ms
         FROM ngrams
         WHERE attempts > 0
         ORDER BY ewma_execution_ms DESC NULLS LAST
         LIMIT 25",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, Option<f64>>(4)?,
            r.get::<_, Option<f64>>(5)?,
        ))
    })?;
    println!("\n{:<8} {:>3} {:>8} {:>7} {:>10} {:>10}", "ngram", "n", "attempts", "errors", "act ms", "exec ms");
    println!("{}", "-".repeat(54));
    for row in rows {
        let (text, size, attempts, errors, act, exec) = row?;
        println!(
            "{:<8} {:>3} {:>8} {:>7} {:>10} {:>10}",
            text,
            size,
            attempts,
            errors,
            act.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into()),
            exec.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into()),
        );
    }

    println!("\nLetter error rates (>= 5 attempts):");
    let mut stmt = db.conn.prepare(
        "SELECT letter, attempts, errors FROM letter_errors WHERE attempts >= 5
         ORDER BY (CAST(errors AS REAL)/attempts) DESC LIMIT 15",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?))
    })?;
    for row in rows {
        let (l, a, e) = row?;
        let rate = e as f64 / a as f64 * 100.0;
        println!("  {}  {:>5} attempts  {:>4} errors  {:>5.1}%", l, a, e, rate);
    }
    Ok(())
}
