//! SQLite persistence layer.

use anyhow::Result;
use directories::ProjectDirs;
use rusqlite::{params, Connection};
use std::path::PathBuf;

pub struct Db {
    pub conn: Connection,
}

#[derive(Debug, Clone)]
pub struct NgramStat {
    pub text: String,
    #[allow(dead_code)]
    pub size: u8,
    pub base_freq: u64,
    pub attempts: u64,
    pub errors: u64,
    pub ewma_activation_ms: Option<f64>,
    pub ewma_execution_ms: Option<f64>,
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS ngrams (
    text TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    base_freq INTEGER NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0,
    ewma_activation_ms REAL,
    ewma_execution_ms REAL,
    last_seen INTEGER
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    ngram TEXT NOT NULL,
    activation_ms INTEGER,
    execution_ms INTEGER NOT NULL,
    errors INTEGER NOT NULL,
    ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS letter_errors (
    letter TEXT PRIMARY KEY,
    attempts INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_attempts_session ON attempts(session_id);
"#;

pub fn data_path() -> Result<PathBuf> {
    let dirs = ProjectDirs::from("org", "bemade", "ngram-trainer")
        .ok_or_else(|| anyhow::anyhow!("no data dir"))?;
    let p = dirs.data_dir().to_path_buf();
    std::fs::create_dir_all(&p)?;
    Ok(p.join("trainer.sqlite"))
}

impl Db {
    pub fn open() -> Result<Self> {
        let path = data_path()?;
        let conn = Connection::open(path)?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self { conn })
    }

    /// Insert any corpus entries not already present in `ngrams`.
    pub fn seed_corpus(&self, entries: &[crate::corpus::NgramEntry]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO ngrams(text, size, base_freq) VALUES (?1, ?2, ?3)",
            )?;
            for e in entries {
                stmt.execute(params![e.text, e.size as i64, e.base_freq as i64])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn load_stats(&self) -> Result<Vec<NgramStat>> {
        let mut stmt = self.conn.prepare(
            "SELECT text, size, base_freq, attempts, errors,
                    ewma_activation_ms, ewma_execution_ms FROM ngrams",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(NgramStat {
                text: r.get(0)?,
                size: r.get::<_, i64>(1)? as u8,
                base_freq: r.get::<_, i64>(2)? as u64,
                attempts: r.get::<_, i64>(3)? as u64,
                errors: r.get::<_, i64>(4)? as u64,
                ewma_activation_ms: r.get(5)?,
                ewma_execution_ms: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn start_session(&self) -> Result<i64> {
        let now = now_ms();
        self.conn
            .execute("INSERT INTO sessions(started_at) VALUES (?1)", params![now])?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn end_session(&self, id: i64, count: u64) -> Result<()> {
        let now = now_ms();
        self.conn.execute(
            "UPDATE sessions SET ended_at = ?1, count = ?2 WHERE id = ?3",
            params![now, count as i64, id],
        )?;
        Ok(())
    }

    pub fn record_attempt(
        &self,
        session_id: i64,
        ngram: &str,
        activation_ms: Option<u64>,
        execution_ms: u64,
        errors: u32,
    ) -> Result<()> {
        let now = now_ms();
        self.conn.execute(
            "INSERT INTO attempts(session_id, ngram, activation_ms, execution_ms, errors, ts)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                session_id,
                ngram,
                activation_ms.map(|v| v as i64),
                execution_ms as i64,
                errors as i64,
                now
            ],
        )?;
        // EWMA update with alpha=0.2
        let alpha = 0.2f64;
        let existing: (Option<f64>, Option<f64>) = self
            .conn
            .query_row(
                "SELECT ewma_activation_ms, ewma_execution_ms FROM ngrams WHERE text = ?1",
                params![ngram],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((None, None));
        let new_act = match (existing.0, activation_ms) {
            (Some(prev), Some(v)) => Some(alpha * v as f64 + (1.0 - alpha) * prev),
            (None, Some(v)) => Some(v as f64),
            (prev, None) => prev,
        };
        let new_exec = match existing.1 {
            Some(prev) => alpha * execution_ms as f64 + (1.0 - alpha) * prev,
            None => execution_ms as f64,
        };
        self.conn.execute(
            "UPDATE ngrams
             SET attempts = attempts + 1,
                 errors = errors + ?1,
                 ewma_activation_ms = ?2,
                 ewma_execution_ms = ?3,
                 last_seen = ?4
             WHERE text = ?5",
            params![errors as i64, new_act, new_exec, now, ngram],
        )?;
        Ok(())
    }

    pub fn record_letter(&self, letter: char, errored: bool) -> Result<()> {
        let s = letter.to_string();
        self.conn.execute(
            "INSERT INTO letter_errors(letter, attempts, errors) VALUES (?1, 1, ?2)
             ON CONFLICT(letter) DO UPDATE SET
                attempts = attempts + 1,
                errors = errors + ?2",
            params![s, if errored { 1i64 } else { 0 }],
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SessionLogRow {
    #[allow(dead_code)]
    pub id: i64,
    pub started_at_ms: i64,
    pub duration_s: f64,
    pub count: u64,
    pub errors: u64,
    pub avg_activation_ms: Option<f64>,
    pub avg_execution_ms: Option<f64>,
    pub wpm: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct PriorStats {
    pub sessions: u64,
    pub total_attempts: u64,
    pub total_errors: u64,
    pub avg_activation_ms: Option<f64>,
    pub avg_execution_ms: Option<f64>,
    pub avg_wpm: Option<f64>,
    /// (text, ewma_activation_ms, ewma_exec_ms, attempts, errors)
    pub worst_ngrams: Vec<(String, f64, f64, u64, u64)>,
    /// (letter, attempts, errors, rate%)
    pub worst_letters: Vec<(String, u64, u64, f64)>,
}

impl Db {
    pub fn session_log(&self, limit: usize) -> Result<Vec<SessionLogRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.started_at, COALESCE(s.ended_at, s.started_at), s.count,
                    (SELECT COALESCE(SUM(errors),0) FROM attempts a WHERE a.session_id = s.id),
                    (SELECT AVG(activation_ms) FROM attempts a
                       WHERE a.session_id = s.id AND a.activation_ms IS NOT NULL),
                    (SELECT AVG(execution_ms) FROM attempts a
                       WHERE a.session_id = s.id AND a.execution_ms > 0),
                    (SELECT COALESCE(SUM(length(ngram)),0) FROM attempts a
                       WHERE a.session_id = s.id AND a.execution_ms > 0)
             FROM sessions s
             WHERE s.ended_at IS NOT NULL AND s.count > 0
             ORDER BY s.started_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit as i64], |r| {
            let id: i64 = r.get(0)?;
            let start: i64 = r.get(1)?;
            let end: i64 = r.get(2)?;
            let count: i64 = r.get(3)?;
            let errors: i64 = r.get(4)?;
            let avg_act: Option<f64> = r.get(5)?;
            let avg_exec: Option<f64> = r.get(6)?;
            let chars: i64 = r.get(7)?;
            let duration_s = ((end - start) as f64 / 1000.0).max(0.0);
            let wpm = if duration_s > 0.5 && chars > 0 {
                Some((chars as f64 / 5.0) / (duration_s / 60.0))
            } else {
                None
            };
            Ok(SessionLogRow {
                id,
                started_at_ms: start,
                duration_s,
                count: count as u64,
                errors: errors as u64,
                avg_activation_ms: avg_act,
                avg_execution_ms: avg_exec,
                wpm,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Slowest n-grams by EWMA execution time, for the analytics bar chart.
    /// Returns (ngram, ewma_execution_ms) descending.
    pub fn worst_ngrams_exec(&self, limit: usize) -> Result<Vec<(String, f64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT text, ewma_execution_ms FROM ngrams
             WHERE attempts >= 2 AND ewma_execution_ms IS NOT NULL
             ORDER BY ewma_execution_ms DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Most error-prone letters (>=5 attempts), for the analytics bar chart.
    /// Returns (letter, error_rate_percent) descending.
    pub fn worst_letters_rate(&self, limit: usize) -> Result<Vec<(String, f64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT letter, CAST(errors AS REAL) / attempts * 100.0 AS rate
             FROM letter_errors WHERE attempts >= 5
             ORDER BY rate DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn prior_stats(&self) -> Result<PriorStats> {
        let mut s = PriorStats::default();
        s.sessions = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sessions WHERE ended_at IS NOT NULL",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as u64;
        let (att, errs): (i64, i64) = self
            .conn
            .query_row(
                "SELECT COALESCE(SUM(attempts),0), COALESCE(SUM(errors),0) FROM ngrams",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, 0));
        s.total_attempts = att as u64;
        s.total_errors = errs as u64;

        s.avg_activation_ms = self
            .conn
            .query_row(
                "SELECT AVG(activation_ms) FROM attempts WHERE activation_ms IS NOT NULL",
                [],
                |r| r.get::<_, Option<f64>>(0),
            )
            .unwrap_or(None);
        s.avg_execution_ms = self
            .conn
            .query_row(
                "SELECT AVG(execution_ms) FROM attempts WHERE execution_ms > 0",
                [],
                |r| r.get::<_, Option<f64>>(0),
            )
            .unwrap_or(None);

        // WPM per completed session: chars over session window / 5 / minutes.
        // Approximate chars = sum(length(ngram)) for that session's attempts (only completions
        // i.e. execution_ms>0). Minutes = (ended_at - started_at)/60000.
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.started_at, s.ended_at,
                    (SELECT COALESCE(SUM(length(ngram)),0) FROM attempts a
                     WHERE a.session_id = s.id AND a.execution_ms > 0) AS chars
             FROM sessions s
             WHERE s.ended_at IS NOT NULL AND s.ended_at > s.started_at",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })?;
        let mut wpms = Vec::new();
        for row in rows {
            let (_id, start, end, chars) = row?;
            let minutes = (end - start) as f64 / 60_000.0;
            if minutes > 0.005 && chars > 0 {
                wpms.push((chars as f64 / 5.0) / minutes);
            }
        }
        if !wpms.is_empty() {
            s.avg_wpm = Some(wpms.iter().sum::<f64>() / wpms.len() as f64);
        }

        let mut stmt = self.conn.prepare(
            "SELECT text, ewma_activation_ms, ewma_execution_ms, attempts, errors FROM ngrams
             WHERE attempts >= 2 AND ewma_activation_ms IS NOT NULL
             ORDER BY ewma_activation_ms DESC LIMIT 5",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, f64>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, i64>(3)? as u64,
                r.get::<_, i64>(4)? as u64,
            ))
        })?;
        s.worst_ngrams = rows.collect::<Result<Vec<_>, _>>()?;

        let mut stmt = self.conn.prepare(
            "SELECT letter, attempts, errors FROM letter_errors
             WHERE attempts >= 5
             ORDER BY (CAST(errors AS REAL)/attempts) DESC LIMIT 5",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? as u64,
                r.get::<_, i64>(2)? as u64,
            ))
        })?;
        for row in rows {
            let (l, a, e) = row?;
            let rate = if a > 0 {
                e as f64 / a as f64 * 100.0
            } else {
                0.0
            };
            s.worst_letters.push((l, a, e, rate));
        }
        Ok(s)
    }
}

pub fn now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
