//! Ratatui rendering.

use crate::db::{PriorStats, SessionLogRow};
use crate::session::{LiveState, SessionSummary};
use chrono::{DateTime, Local};
use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    symbols,
    text::{Line, Span},
    widgets::{
        Axis, Bar, BarChart, BarGroup, Block, Borders, Chart, Dataset, GraphType, Paragraph, Wrap,
    },
    Frame,
};

pub fn draw(f: &mut Frame, state: &LiveState, error_flash: bool) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(6),    // typing paragraph (wraps; needs room)
            Constraint::Length(3), // progress / wpm
            Constraint::Length(4), // activation/execution avgs
            Constraint::Length(5), // worst + help
        ])
        .split(f.area());

    draw_typing(f, chunks[0], state, error_flash);
    draw_progress(f, chunks[1], state);
    draw_timings(f, chunks[2], state);
    draw_worst(f, chunks[3], state);
}

fn draw_typing(f: &mut Frame, area: Rect, state: &LiveState, error_flash: bool) {
    // Cap typing-area width at 88 cols, left-aligned.
    let max_w: u16 = 88;
    let inner = if area.width > max_w {
        Rect::new(area.x, area.y, max_w, area.height)
    } else {
        area
    };
    let mut spans: Vec<Span> = Vec::new();
    let warmup_end = state.warmup_total;
    for (i, ng) in state.all_ngrams.iter().enumerate() {
        if i > 0 {
            spans.push(Span::raw("  "));
        }
        if i < state.cursor {
            // Past: very dim
            spans.push(Span::styled(
                ng.clone(),
                Style::default().fg(Color::DarkGray),
            ));
        } else if i == state.cursor {
            let typed_len = state.typed_current.chars().count();
            let typed: String = ng.chars().take(typed_len).collect();
            let rest: String = ng.chars().skip(typed_len).collect();
            let cur_style = if error_flash {
                Style::default()
                    .bg(Color::Red)
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .bg(Color::Rgb(40, 40, 40))
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD)
            };
            if !typed.is_empty() {
                spans.push(Span::styled(
                    typed,
                    Style::default()
                        .fg(Color::DarkGray)
                        .bg(Color::Rgb(40, 40, 40)),
                ));
            }
            spans.push(Span::styled(rest, cur_style));
        } else {
            // Upcoming: warmup remainder yellow-tinted, counted neutral
            let fg = if i < warmup_end {
                Color::Yellow
            } else {
                Color::Gray
            };
            spans.push(Span::styled(ng.clone(), Style::default().fg(fg)));
        }
    }
    let line = Line::from(spans);
    let title = if state.warmup_remaining > 0 {
        " typing  (yellow = warmup) "
    } else {
        " typing "
    };
    let p = Paragraph::new(line)
        .block(Block::default().borders(Borders::ALL).title(title))
        .wrap(Wrap { trim: false });
    f.render_widget(p, inner);
}

fn draw_progress(f: &mut Frame, area: Rect, state: &LiveState) {
    let line = if state.warmup_remaining > 0 {
        let done = state.warmup_total - state.warmup_remaining;
        Line::from(vec![
            Span::styled(
                format!("warmup  {}/{}", done, state.warmup_total),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("    (not counted)", Style::default().fg(Color::DarkGray)),
        ])
    } else {
        Line::from(format!(
            "session  {}/{}    wpm  {:.0}",
            state.completed, state.target, state.wpm
        ))
    };
    let p = Paragraph::new(line).block(Block::default().borders(Borders::ALL).title(" progress "));
    f.render_widget(p, area);
}

fn draw_timings(f: &mut Frame, area: Rect, state: &LiveState) {
    let act_avg = avg(&state.recent_activations);
    let exec_avg = avg(&state.recent_executions);
    let lines = vec![
        Line::from(format!(
            "activation  {}  avg {:.0}ms  (n={})",
            sparkline(&state.recent_activations),
            act_avg,
            state.recent_activations.len()
        )),
        Line::from(format!(
            "execution   {}  avg {:.0}ms",
            sparkline(&state.recent_executions),
            exec_avg
        )),
    ];
    let p = Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" timings "));
    f.render_widget(p, area);
}

fn draw_worst(f: &mut Frame, area: Rect, state: &LiveState) {
    let worst = if state.worst.is_empty() {
        "(not enough samples yet)".to_string()
    } else {
        state.worst.join("   ")
    };
    let lines = vec![
        Line::from(format!("worst now:  {}", worst)),
        Line::from(""),
        Line::from(Span::styled(
            "esc / ctrl-c to quit",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    let p = Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" hardest "));
    f.render_widget(p, area);
}

pub fn draw_start(f: &mut Frame, p: &PriorStats, target: usize) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(7),
            Constraint::Min(5),
            Constraint::Length(3),
        ])
        .split(f.area());

    let title = Paragraph::new(Line::from(Span::styled(
        format!(" ngram-trainer  —  next session: {} n-grams ", target),
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    let err_rate = if p.total_attempts > 0 {
        p.total_errors as f64 / p.total_attempts as f64 * 100.0
    } else {
        0.0
    };
    let lines = vec![
        Line::from(format!(
            "sessions      {:>6}        n-grams typed  {}",
            p.sessions, p.total_attempts
        )),
        Line::from(format!(
            "errors        {:>6}  ({:.1}%)",
            p.total_errors, err_rate
        )),
        Line::from(format!(
            "activation    {}    execution  {}    wpm  {}",
            fmt_ms(p.avg_activation_ms),
            fmt_ms(p.avg_execution_ms),
            fmt_num(p.avg_wpm),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "(averages across all prior attempts)",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    let stats = Paragraph::new(lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" all-time stats "),
    );
    f.render_widget(stats, chunks[1]);

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(chunks[2]);

    let ng_lines: Vec<Line> = if p.worst_ngrams.is_empty() {
        vec![Line::from(Span::styled(
            "(no data yet — type a session and come back)",
            Style::default().fg(Color::DarkGray),
        ))]
    } else {
        let mut v = vec![Line::from(format!(
            "{:<8} {:>10} {:>10} {:>8} {:>6}",
            "ngram", "act ewma", "exec ewma", "attempts", "errors"
        ))];
        v.push(Line::from("-".repeat(48)));
        for (text, act, exec, attp, errs) in &p.worst_ngrams {
            v.push(Line::from(format!(
                "{:<8} {:>8.0}ms {:>8.0}ms {:>8} {:>6}",
                text, act, exec, attp, errs
            )));
        }
        v
    };
    let ngrams = Paragraph::new(ng_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" slowest activation "),
    );
    f.render_widget(ngrams, body[0]);

    let l_lines: Vec<Line> = if p.worst_letters.is_empty() {
        vec![Line::from(Span::styled(
            "(need 5+ attempts per letter)",
            Style::default().fg(Color::DarkGray),
        ))]
    } else {
        let mut v = vec![Line::from(format!(
            "{:<3} {:>7} {:>7}",
            "ltr", "att", "err%"
        ))];
        v.push(Line::from("-".repeat(21)));
        for (l, a, _e, rate) in &p.worst_letters {
            v.push(Line::from(format!("{:<3} {:>7} {:>6.1}%", l, a, rate)));
        }
        v
    };
    let letters = Paragraph::new(l_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" error-prone letters "),
    );
    f.render_widget(letters, body[1]);

    let prompt = Paragraph::new(Line::from(vec![
        Span::styled(
            "[enter/space]",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" start    "),
        Span::styled(
            "[l]",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" session log    "),
        Span::styled(
            "[a]",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" analytics    "),
        Span::styled(
            "[q/esc]",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" quit"),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(prompt, chunks[3]);
}

pub fn draw_log(f: &mut Frame, rows: &[SessionLogRow]) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(3),
        ])
        .split(f.area());

    let title = Paragraph::new(Line::from(Span::styled(
        format!(" session log  ({} most-recent) ", rows.len()),
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    let mut lines: Vec<Line> = Vec::with_capacity(rows.len() + 2);
    lines.push(Line::from(Span::styled(
        format!(
            "{:<17} {:>6} {:>7} {:>7} {:>6} {:>9} {:>9}",
            "when", "ngrams", "time", "wpm", "err", "avg act", "avg exec"
        ),
        Style::default()
            .fg(Color::Gray)
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from("-".repeat(72)));
    if rows.is_empty() {
        lines.push(Line::from(Span::styled(
            "(no completed sessions yet)",
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        for r in rows {
            let dt = DateTime::<Local>::from(
                std::time::UNIX_EPOCH + std::time::Duration::from_millis(r.started_at_ms as u64),
            );
            let when = dt.format("%Y-%m-%d %H:%M").to_string();
            let dur = format!("{:.0}s", r.duration_s);
            let wpm = r
                .wpm
                .map(|v| format!("{:.0}", v))
                .unwrap_or_else(|| "-".into());
            let act = r
                .avg_activation_ms
                .map(|v| format!("{:.0}ms", v))
                .unwrap_or_else(|| "-".into());
            let exec = r
                .avg_execution_ms
                .map(|v| format!("{:.0}ms", v))
                .unwrap_or_else(|| "-".into());
            lines.push(Line::from(format!(
                "{:<17} {:>6} {:>7} {:>7} {:>6} {:>9} {:>9}",
                when, r.count, dur, wpm, r.errors, act, exec
            )));
        }
    }
    let body = Paragraph::new(lines).block(Block::default().borders(Borders::ALL));
    f.render_widget(body, chunks[1]);

    let prompt = Paragraph::new(Line::from(vec![
        Span::styled(
            "[any key]",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" back to start    "),
        Span::styled(
            "[q/esc]",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" quit"),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(prompt, chunks[2]);
}

pub fn draw_analytics(
    f: &mut Frame,
    rows: &[SessionLogRow],
    worst_ngrams: &[(String, f64)],
    worst_letters: &[(String, f64)],
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(8),
            Constraint::Length(13),
            Constraint::Length(3),
        ])
        .split(f.area());

    let title = Paragraph::new(Line::from(Span::styled(
        " analytics ",
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    draw_wpm_chart(f, chunks[1], rows);

    let bars_row = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(chunks[2]);
    draw_ngram_bars(f, bars_row[0], worst_ngrams);
    draw_letter_bars(f, bars_row[1], worst_letters);

    let prompt = Paragraph::new(Line::from(vec![
        Span::styled(
            "[any key]",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" back to start    "),
        Span::styled(
            "[q/esc]",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" quit"),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(prompt, chunks[3]);
}

fn draw_wpm_chart(f: &mut Frame, area: Rect, rows: &[SessionLogRow]) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" wpm over time (oldest → newest) ");

    // rows arrive newest-first; reverse to chronological and keep sessions with a wpm.
    let data: Vec<(f64, f64)> = rows
        .iter()
        .rev()
        .filter_map(|r| r.wpm)
        .enumerate()
        .map(|(i, w)| (i as f64, w))
        .collect();

    if data.len() < 2 {
        let p = Paragraph::new(Line::from(Span::styled(
            "(need at least 2 completed sessions for a trend)",
            Style::default().fg(Color::DarkGray),
        )))
        .block(block);
        f.render_widget(p, area);
        return;
    }

    let x_max = (data.len() - 1) as f64;
    let y_max = data.iter().map(|&(_, y)| y).fold(0.0_f64, f64::max);
    let y_top = (y_max * 1.15).max(10.0);

    let datasets = vec![Dataset::default()
        .name("wpm")
        .marker(symbols::Marker::Braille)
        .graph_type(GraphType::Line)
        .style(Style::default().fg(Color::Cyan))
        .data(&data)];

    let chart = Chart::new(datasets)
        .block(block)
        .x_axis(
            Axis::default()
                .style(Style::default().fg(Color::DarkGray))
                .bounds([0.0, x_max])
                .labels(vec![
                    Span::raw("oldest"),
                    Span::raw(format!("{} sessions", data.len())),
                ]),
        )
        .y_axis(
            Axis::default()
                .style(Style::default().fg(Color::DarkGray))
                .bounds([0.0, y_top])
                .labels(vec![
                    Span::raw("0"),
                    Span::raw(format!("{:.0}", y_top / 2.0)),
                    Span::raw(format!("{:.0}", y_top)),
                ]),
        );
    f.render_widget(chart, area);
}

fn draw_ngram_bars(f: &mut Frame, area: Rect, worst: &[(String, f64)]) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" slowest n-grams (exec ms) ");
    if worst.is_empty() {
        let p = Paragraph::new(Line::from(Span::styled(
            "(not enough data yet)",
            Style::default().fg(Color::DarkGray),
        )))
        .block(block);
        f.render_widget(p, area);
        return;
    }
    let bars: Vec<Bar> = worst
        .iter()
        .map(|(text, ms)| {
            Bar::default()
                .value(ms.round() as u64)
                .label(Line::from(text.clone()))
                .style(Style::default().fg(Color::Red))
                .value_style(Style::default().fg(Color::White).bg(Color::Red))
        })
        .collect();
    let chart = BarChart::default()
        .block(block)
        .direction(Direction::Horizontal)
        .bar_width(1)
        .bar_gap(0)
        .data(BarGroup::default().bars(&bars));
    f.render_widget(chart, area);
}

fn draw_letter_bars(f: &mut Frame, area: Rect, worst: &[(String, f64)]) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" error-prone letters (%) ");
    if worst.is_empty() {
        let p = Paragraph::new(Line::from(Span::styled(
            "(need 5+ attempts per letter)",
            Style::default().fg(Color::DarkGray),
        )))
        .block(block);
        f.render_widget(p, area);
        return;
    }
    let bars: Vec<Bar> = worst
        .iter()
        .map(|(letter, rate)| {
            Bar::default()
                .value(rate.round() as u64)
                .label(Line::from(letter.clone()))
                .style(Style::default().fg(Color::Yellow))
                .value_style(Style::default().fg(Color::Black).bg(Color::Yellow))
        })
        .collect();
    let chart = BarChart::default()
        .block(block)
        .direction(Direction::Horizontal)
        .bar_width(1)
        .bar_gap(0)
        .data(BarGroup::default().bars(&bars));
    f.render_widget(chart, area);
}

fn fmt_ms(v: Option<f64>) -> String {
    v.map(|x| format!("{:>5.0}ms", x))
        .unwrap_or_else(|| "    -".into())
}

fn fmt_num(v: Option<f64>) -> String {
    v.map(|x| format!("{:>4.0}", x))
        .unwrap_or_else(|| "   -".into())
}

pub fn draw_summary(f: &mut Frame, s: &SessionSummary) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(7),
            Constraint::Min(5),
            Constraint::Length(3),
        ])
        .split(f.area());

    let title = if s.aborted {
        format!(" session aborted  ({}/{}) ", s.completed, s.target)
    } else {
        format!(" session complete  ({}/{}) ", s.completed, s.target)
    };
    let header = Paragraph::new(Line::from(Span::styled(
        title.clone(),
        Style::default()
            .fg(if s.aborted {
                Color::Yellow
            } else {
                Color::Green
            })
            .add_modifier(Modifier::BOLD),
    )))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(header, chunks[0]);

    let act_avg = avg(&s.activations);
    let act_med = median(&s.activations);
    let exec_avg = avg(&s.executions);
    let exec_med = median(&s.executions);
    let err_rate = if s.total_chars > 0 {
        s.total_errors as f64 / (s.total_chars + s.total_errors) as f64 * 100.0
    } else {
        0.0
    };
    let stats_lines = vec![
        Line::from(format!(
            "time        {:.1}s    wpm  {:.0}",
            s.elapsed_secs, s.wpm
        )),
        Line::from(format!(
            "chars       {}    errors  {}  ({:.1}%)",
            s.total_chars, s.total_errors, err_rate
        )),
        Line::from(format!(
            "activation  avg {:>5.0}ms   median {:>5.0}ms   n={}",
            act_avg,
            act_med,
            s.activations.len()
        )),
        Line::from(format!(
            "execution   avg {:>5.0}ms   median {:>5.0}ms   n={}",
            exec_avg,
            exec_med,
            s.executions.len()
        )),
    ];
    let stats = Paragraph::new(stats_lines)
        .block(Block::default().borders(Borders::ALL).title(" session "));
    f.render_widget(stats, chunks[1]);

    let worst_lines: Vec<Line> = if s.worst_ngrams.is_empty() {
        vec![Line::from("(no n-grams completed)")]
    } else {
        let mut v = vec![Line::from(format!(
            "{:<8} {:>10} {:>10} {:>8}",
            "ngram", "avg act", "avg exec", "errors"
        ))];
        v.push(Line::from("-".repeat(40)));
        for (text, act, exec, errors) in &s.worst_ngrams {
            let act_s = act
                .map(|v| format!("{:>8.0}ms", v))
                .unwrap_or_else(|| "       -".into());
            v.push(Line::from(format!(
                "{:<8} {:>10} {:>8.0}ms {:>8}",
                text, act_s, exec, errors
            )));
        }
        v
    };
    let worst = Paragraph::new(worst_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" hardest this session "),
    );
    f.render_widget(worst, chunks[2]);

    let prompt = Paragraph::new(Line::from(vec![
        Span::styled(
            "[enter/r/space]",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" again    "),
        Span::styled(
            "[q/esc]",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" quit"),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(prompt, chunks[3]);
}

fn median(v: &[u64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort();
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2] as f64
    } else {
        (s[n / 2 - 1] as f64 + s[n / 2] as f64) / 2.0
    }
}

fn avg(v: &[u64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<u64>() as f64 / v.len() as f64
    }
}

fn sparkline(v: &[u64]) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if v.is_empty() {
        return String::new();
    }
    let max = *v.iter().max().unwrap_or(&1) as f64;
    let min = *v.iter().min().unwrap_or(&0) as f64;
    let span = (max - min).max(1.0);
    v.iter()
        .map(|&x| {
            let n = ((x as f64 - min) / span * 7.0).round() as usize;
            BARS[n.min(7)]
        })
        .collect()
}
