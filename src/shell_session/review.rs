// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Ranked, Session, Turn};
use std::io::Write;
use wolges::{error, movegen};

const USAGE: &str = "review";

// what a player's moves graded add up to: how many, and the gaps to the best
struct ReviewTotal {
    graded: usize,
    gap: f64,
}

impl ReviewTotal {
    // the ReviewTotal holding nothing
    fn empty() -> Self {
        Self {
            graded: 0,
            gap: 0.0,
        }
    }
}

// what graded a move: its rank by equity
enum Graded {
    Static,
}

impl Session {
    // review: the game shown walked from its first move to its last on a spare
    // session, the game shown here unmoved, each move whose rack is known
    // graded (review_move), a line each; then each player's total
    pub(super) fn review(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        if !args.is_empty() {
            return Err(USAGE.into());
        }
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        self.kwg()?;
        let mut spare = match self.spares.pop() {
            Some(session) => session,
            None => Box::new(Session::new(
                self.quiet,
                self.memory.clone(),
                std::sync::Arc::clone(&self.game_config),
                self.printer.clone(),
            )?),
        };
        let reviewed = (spare.take_position_of(self)).and_then(|()| spare.review_walk(out));
        self.spares.push(spare);
        reviewed
    }

    // each move of the game graded in turn, the position before it made by
    // goto's change, and each player's total said at the end
    fn review_walk(&mut self, out: &mut impl Write) -> error::Returns<()> {
        let count = self.game.as_ref().map_or(0, |game| game.turns.len());
        let mut totals = (0..self.seats.len())
            .map(|_| ReviewTotal::empty())
            .collect::<Vec<_>>();
        for at in 0..count {
            self.change(|game| {
                let game = game.as_mut().ok_or("no game: new first")?;
                game.at = at;
                game.rack = None;
                Ok(())
            })?;
            let turn = (self.game.as_ref())
                .map(|game| game.turns[at].clone())
                .ok_or("no game: new first")?;
            let mover = self.state.turn as usize;
            if let Some((gap, by)) = self.review_move(at, &turn, out)? {
                let total = &mut totals[mover];
                total.graded += 1;
                total.gap += gap;
                match by {
                    Graded::Static => {}
                }
            }
        }
        for (seat, total) in totals.iter().enumerate() {
            let (nickname, _) = self.gcg_name(seat);
            let moves = if total.graded == 1 { "move" } else { "moves" };
            writeln!(
                out,
                "{nickname}: {} {moves} graded, {:.3} below the best in all",
                total.graded, total.gap
            )?;
        }
        Ok(())
    }

    // whether the rack the move at the position shown was played from is known
    // whole: a rack the side to move's seat makes known (rack_known), or one
    // the game recorded for the move (typed, or read from a GCG file) that is
    // full, or short of full only once the bag is empty
    fn review_rack_known(&self, turn: &Turn) -> bool {
        let held = self.state.current_player().rack.len();
        let whole = held >= self.game_config.rack_size() as usize
            || (held > 0 && self.state.bag.is_empty());
        !turn.hidden && (self.rack_known() || (turn.rack.is_some() && whole))
    }

    // the move at (the position shown is the one before it), if its rack is
    // known, graded and said in a line: its number, its player, the move as
    // played with its score (a move taken back is ranked as the pass it left),
    // its rank by equity among its rack's moves, its gap to the best, and the
    // best with its leave. The gap it is graded by and what graded it, or none
    fn review_move(
        &mut self,
        at: usize,
        turn: &Turn,
        out: &mut impl Write,
    ) -> error::Returns<Option<(f64, Graded)>> {
        if !self.review_rack_known(turn) {
            return Ok(None);
        }
        let withdrawn = turn.withdrawn();
        let played = turn.played().into_owned();
        let Some(ranked) = self.ranked(&played)? else {
            return Ok(None);
        };
        let mover = self.state.turn as usize;
        let (nickname, _) = self.gcg_name(mover);
        let walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let as_played = self.shown_play(&turn.play, board_snapshot)?;
        let withdrawn_text = if withdrawn { " withdrawn" } else { "" };
        let Ranked { rank, of, gap, .. } = ranked;
        let of = of.map_or_else(String::new, |of| format!(" of {of}"));
        writeln!(
            out,
            "{:>3}. {nickname} {as_played}{withdrawn_text}: rank {rank}{of}, gap {gap:.3}, best {}",
            at + 1,
            ranked.best_text,
        )?;
        Ok(Some((gap, Graded::Static)))
    }
}
