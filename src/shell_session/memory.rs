// Copyright (C) 2020-2026 Andy Kurnia.

use super::Session;
use crate::endgame_watch;
use std::io::Write;
use wolges::error;

const USAGE: &str = "memory";

impl Session {
    // memory: the bytes the shell holds, as its allocator counts them
    pub(super) fn memory_command(
        &mut self,
        args: &[String],
        out: &mut impl Write,
    ) -> error::Returns<()> {
        match args {
            [] => writeln!(out, "held {} bytes", endgame_watch::held_bytes())?,
            _ => return Err(USAGE.into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::session;

    // the bytes held, as one line; anything after memory refused
    #[test]
    fn memory_says_the_bytes_held() {
        let mut session = session();
        let mut out = Vec::new();
        session.memory_command(&[], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let held = text
            .strip_prefix("held ")
            .and_then(|t| t.strip_suffix(" bytes\n"));
        assert!(held.unwrap().parse::<usize>().unwrap() > 0, "{text}");
        let args = ["x".to_string()];
        assert!(session.memory_command(&args, &mut Vec::new()).is_err());
    }
}
