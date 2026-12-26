// Copyright (C) 2020-2026 Andy Kurnia.

// siu's lines read and said, its searches run on a thread of their own

use super::{
    endgame, error,
    game_config::GameConfig,
    game_kind::{Arms, GameKind, Words},
    siu::{Engine, Next, line_in_search},
};
use std::io::{BufRead as _, Write as _};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

enum Heard<K: GameKind, const LEAN: bool>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    Line(String),
    End,
    Searched(std::thread::Result<(Box<Engine<K, LEAN>>, String)>), // its last line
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

// a thread that runs the search of the engine sent to it, and one that hears
// it end, where the system gives both
fn search_apart<K: GameKind, const LEAN: bool>(
    heard: std::sync::mpsc::Sender<Heard<K, LEAN>>,
) -> std::io::Result<std::sync::mpsc::Sender<Box<Engine<K, LEAN>>>>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    let (given, taken) = std::sync::mpsc::channel::<Box<Engine<K, LEAN>>>();
    let search = std::thread::Builder::new().spawn(move || {
        let mut engine = taken.recv().ok()?;
        loop {
            if let Some(last) = engine.step(None, &mut say) {
                return Some((engine, last));
            }
        }
    })?;
    std::thread::Builder::new().spawn(move || {
        if let Some(searched) = search.join().transpose() {
            heard.send(Heard::Searched(searched)).ok();
        }
    })?;
    Ok(given)
}

// the engine of words, compiled here with what the library shares
pub fn run_words(rules: GameConfig, memory: Option<endgame::MemoryLimit>) -> error::Returns<()> {
    run::<Words, false>(rules, memory)
}

// the engine of a kind of game, from its first line to quit or the last
pub fn run<K: GameKind, const LEAN: bool>(
    rules: GameConfig,
    memory: Option<endgame::MemoryLimit>,
) -> error::Returns<()>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    let stop = Arc::new(AtomicBool::new(false));
    let engine = Engine::<K, LEAN>::new(Arc::new(rules), memory, now, Arc::clone(&stop))?;
    let (heard, hear) = std::sync::mpsc::channel();
    let lines = heard.clone();
    std::thread::Builder::new().spawn(move || {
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
    })?;
    let (mut idle, mut quitting) = (Some(Box::new(engine)), false);
    while let Ok(next) = hear.recv() {
        let next = match (next, idle.take()) {
            (Heard::Line(line), Some(mut engine)) => {
                let next = engine.line(&line, &mut read, &mut say);
                if let Next::Search = next {
                    match search_apart(heard.clone()) {
                        Ok(given) => given.send(engine).map_err(|_| "the search failed")?,
                        Err(e) => {
                            engine.leave_off();
                            say(&format!("info string error cannot-search {e}"));
                            idle = Some(engine);
                        }
                    }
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
