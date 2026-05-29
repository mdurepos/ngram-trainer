mod corpus;
mod db;
mod export;
mod scheduler;
mod session;
mod stats;
mod ui;

use anyhow::Result;
use clap::Parser;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{backend::CrosstermBackend, Terminal};
use std::io;
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "ngram-trainer", about = "Adaptive n-gram typing trainer")]
struct Cli {
    /// N-grams per session
    #[arg(short = 'n', long, default_value_t = 50)]
    count: usize,

    /// Print stats report and exit
    #[arg(long)]
    stats: bool,

    /// Dump raw data to stdout for analysis: "csv" or "json"
    #[arg(long, value_enum, value_name = "FORMAT")]
    export: Option<export::Format>,

    /// Wipe all stats and reseed corpus
    #[arg(long)]
    reset: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let db = db::Db::open()?;
    db.seed_corpus(&corpus::load_all())?;

    if cli.reset {
        db.conn.execute_batch(
            "DELETE FROM attempts; DELETE FROM sessions; DELETE FROM letter_errors;
             UPDATE ngrams SET attempts=0, errors=0, ewma_activation_ms=NULL,
             ewma_execution_ms=NULL, last_seen=NULL;",
        )?;
        println!("stats reset.");
        return Ok(());
    }

    if cli.stats {
        return stats::report(&db);
    }

    if let Some(format) = cli.export {
        return export::export(&db, format);
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let result = run_loop(&db, cli.count, &mut terminal);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    result?;

    println!("session done. run with --stats for a full report.");
    Ok(())
}

enum StartAction {
    Start,
    Log,
    Analytics,
    Quit,
}

fn run_loop<B: ratatui::backend::Backend>(
    db: &db::Db,
    count: usize,
    terminal: &mut ratatui::Terminal<B>,
) -> Result<()> {
    loop {
        let prior = db.prior_stats()?;
        match start_screen(terminal, &prior, count)? {
            StartAction::Quit => return Ok(()),
            StartAction::Log => {
                let rows = db.session_log(50)?;
                if log_screen(terminal, &rows)? {
                    return Ok(());
                }
                continue;
            }
            StartAction::Analytics => {
                let rows = db.session_log(50)?;
                let worst_ngrams = db.worst_ngrams_exec(10)?;
                let worst_letters = db.worst_letters_rate(10)?;
                if analytics_screen(terminal, &rows, &worst_ngrams, &worst_letters)? {
                    return Ok(());
                }
                continue;
            }
            StartAction::Start => {}
        }
        // Run sessions until user picks Quit on post-screen.
        loop {
            let pool = db.load_stats()?;
            let scheduler = scheduler::Scheduler::new(pool);
            let session_id = db.start_session()?;
            let runner = session::SessionRunner {
                db,
                session_id,
                scheduler,
                target: count,
                warmup: 2,
            };
            let summary = runner.run(terminal)?;
            match session::post_session(terminal, &summary)? {
                session::PostAction::Again => continue,
                session::PostAction::Quit => break,
            }
        }
    }
}

fn start_screen<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    prior: &db::PriorStats,
    target: usize,
) -> Result<StartAction> {
    loop {
        terminal.draw(|f| ui::draw_start(f, prior, target))?;
        if !event::poll(Duration::from_millis(50))? {
            continue;
        }
        let Event::Key(k) = event::read()? else {
            continue;
        };
        if k.kind != KeyEventKind::Press {
            continue;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
            return Ok(StartAction::Quit);
        }
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return Ok(StartAction::Quit),
            KeyCode::Enter | KeyCode::Char(' ') => return Ok(StartAction::Start),
            KeyCode::Char('l') | KeyCode::Char('L') => return Ok(StartAction::Log),
            KeyCode::Char('a') | KeyCode::Char('A') => return Ok(StartAction::Analytics),
            _ => {}
        }
    }
}

/// Returns true if user wants to quit; false if they want back to start.
fn log_screen<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    rows: &[db::SessionLogRow],
) -> Result<bool> {
    loop {
        terminal.draw(|f| ui::draw_log(f, rows))?;
        if !event::poll(Duration::from_millis(50))? {
            continue;
        }
        let Event::Key(k) = event::read()? else {
            continue;
        };
        if k.kind != KeyEventKind::Press {
            continue;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
            return Ok(true);
        }
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return Ok(true),
            _ => return Ok(false),
        }
    }
}

/// Returns true if user wants to quit; false if they want back to start.
fn analytics_screen<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    rows: &[db::SessionLogRow],
    worst_ngrams: &[(String, f64)],
    worst_letters: &[(String, f64)],
) -> Result<bool> {
    loop {
        terminal.draw(|f| ui::draw_analytics(f, rows, worst_ngrams, worst_letters))?;
        if !event::poll(Duration::from_millis(50))? {
            continue;
        }
        let Event::Key(k) = event::read()? else {
            continue;
        };
        if k.kind != KeyEventKind::Press {
            continue;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
            return Ok(true);
        }
        match k.code {
            KeyCode::Esc | KeyCode::Char('q') => return Ok(true),
            _ => return Ok(false),
        }
    }
}
