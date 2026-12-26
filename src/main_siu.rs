// Copyright (C) 2020-2026 Andy Kurnia.

use std::io::{BufRead as _, Write as _};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use wolges::siu::{Engine, Next, line_in_search};
use wolges::{endgame_watch, error, game_args};

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;

#[derive(clap::Parser)]
#[command(
    about = "an engine that speaks SIU on its standard input and output",
    version = wolges::VERSION
)]
struct Cli {
    #[arg(
        long,
        value_name = "GB",
        default_value_t = endgame_watch::DEFAULT_MAX_MEMORY_GB,
        help = "keep the program within GB gigabytes (10^9 bytes each; 0: no limit)"
    )]
    max_memory: f64,
    #[command(flatten)]
    game: game_args::GameArgs,
}

enum Heard {
    Line(String),
    End,
    Searched(std::thread::Result<(Box<Engine>, String)>), // its last line
}

fn now() -> std::time::Duration {
    static START: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);
    START.elapsed()
}

fn read(name: &str) -> error::Returns<Option<Vec<u8>>> {
    match std::path::Path::new(name).is_file() {
        true => Ok(Some(std::fs::read(name)?)),
        false => Ok(None),
    }
}

fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}").and_then(|()| out.flush()).ok();
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let stop = Arc::new(AtomicBool::new(false));
    let engine = Engine::new(
        Arc::new(cli.game.make_game_config()?),
        endgame_watch::memory_limit(cli.max_memory)?,
        now,
        Arc::clone(&stop),
    )?;
    let (heard, hear) = std::sync::mpsc::channel();
    let lines = heard.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().split(b'\n') {
            let Ok(line) = line else {
                break;
            };
            let line = String::from_utf8_lossy(&line).into_owned();
            if lines.send(Heard::Line(line)).is_err() {
                return;
            }
        }
        lines.send(Heard::End).ok();
    });
    let (mut idle, mut quitting) = (Some(Box::new(engine)), false);
    while let Ok(next) = hear.recv() {
        let next = match (next, idle.take()) {
            (Heard::Line(line), Some(mut engine)) => {
                let next = engine.line(&line, &mut read, &mut say);
                if let Next::Search = next {
                    let heard = heard.clone();
                    let search = std::thread::spawn(move || {
                        loop {
                            if let Some(last) = engine.step(None, &mut say) {
                                return (engine, last);
                            }
                        }
                    });
                    std::thread::spawn(move || heard.send(Heard::Searched(search.join())));
                } else {
                    idle = Some(engine);
                }
                next
            }
            (Heard::Line(line), None) => line_in_search(&line, &stop, &mut say),
            (Heard::End, engine) => {
                stop.store(true, SeqCst);
                idle = engine;
                Next::Quit
            }
            (Heard::Searched(searched), _) => {
                let (engine, last) = searched.map_err(|_| "the search failed")?;
                say(&last);
                idle = Some(engine);
                Next::Listen
            }
        };
        quitting |= matches!(next, Next::Quit);
        if quitting && idle.is_some() {
            break;
        }
    }
    Ok(())
}
