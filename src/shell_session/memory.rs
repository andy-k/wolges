// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use crate::endgame_watch;
use std::io::Write;
use wolges::{endgame, error};

const USAGE: &str = "memory, memory endgame GB, or memory sim GB, GB 0 or more";

// a cap's line: its gigabytes, or none
fn write_cap(
    out: &mut impl Write,
    what: &str,
    cap: &Option<endgame::MemoryLimit>,
) -> error::Returns<()> {
    match cap {
        Some(cap) => writeln!(out, "{what} cap {} GB", cap.bytes as f64 / 1e9)?,
        None => writeln!(out, "{what} cap none")?,
    }
    Ok(())
}

// GB typed as a cap: none at 0
fn read_cap(gb: &str) -> error::Returns<Option<endgame::MemoryLimit>> {
    let gb = gb.parse::<f64>().map_err(|_| USAGE)?;
    if !(gb.is_finite() && gb >= 0.0) {
        return Err(USAGE.into());
    }
    endgame_watch::memory_limit(gb)
}

impl Session {
    // memory: the bytes the shell holds, as its allocator counts them, and the
    // caps on an endgame's and a sim's memory. memory endgame GB: an endgame
    // solve's cap from here on. memory sim GB: a sim's, a sim under way
    // starting again under it
    pub(super) fn memory_command(
        &mut self,
        args: &[String],
        out: &mut impl Write,
    ) -> error::Returns<()> {
        match args {
            [] => {
                writeln!(out, "held {} bytes", endgame_watch::held_bytes())?;
                write_cap(out, "endgame", &self.memory)?;
                write_cap(out, "sim", &self.sim_memory)?;
            }
            [endgame, gb] if endgame == "endgame" => self.memory = read_cap(gb)?,
            [sim, gb] if sim == "sim" => {
                let cap = read_cap(gb)?;
                self.end_sim();
                self.sim_driver = None;
                self.sim_memory = cap;
            }
            _ => return Err(USAGE.into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{run, session};

    // the bytes held, the first line; anything after memory refused
    #[test]
    fn memory_says_the_bytes_held() {
        let mut session = session();
        let mut out = Vec::new();
        session.memory_command(&[], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let first = text.lines().next().unwrap();
        let held = (first.strip_prefix("held ")).and_then(|t| t.strip_suffix(" bytes"));
        assert!(held.unwrap().parse::<usize>().unwrap() > 0, "{text}");
        let args = ["x".to_string()];
        assert!(session.memory_command(&args, &mut Vec::new()).is_err());
    }

    // the caps set, then said; 0 for none; a cap below 0 refused
    #[test]
    fn memory_caps_an_endgame_and_a_sim() {
        let mut session = session();
        for line in ["memory endgame 2", "memory sim 1.5"] {
            run(&mut session, line).unwrap();
        }
        let mut out = Vec::new();
        session.memory_command(&[], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines[1..], ["endgame cap 2 GB", "sim cap 1.5 GB"]);
        assert_eq!(session.sim_memory.as_ref().unwrap().bytes, 1_500_000_000);
        run(&mut session, "memory sim 0").unwrap();
        assert!(session.sim_memory.is_none());
        assert!(run(&mut session, "memory endgame -1").is_err());
        assert!(run(&mut session, "memory endgame x").is_err());
    }
}
