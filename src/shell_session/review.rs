// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Ranked, Session, Turn, kept_text, same_move};
use std::io::Write;
use wolges::{error, move_picker, movegen, sim};

const USAGE: &str = "review [sim N]";

// what a review does beyond ranking each move by equity: a sim of so many
// iterations of each move
struct ReviewOptions {
    sim: Option<u64>,
}

// what a player's moves graded add up to: how many, the gaps to the best (the
// sim's where it ran, else the static), and how many of them the sim graded
struct ReviewTotal {
    graded: usize,
    gap: f64,
    by_sim: usize,
}

impl ReviewTotal {
    // the ReviewTotal holding nothing
    fn empty() -> Self {
        Self {
            graded: 0,
            gap: 0.0,
            by_sim: 0,
        }
    }
}

// what graded a move: its rank by equity, or a sim
enum Graded {
    Static,
    Sim,
}

impl Session {
    // review: the game shown walked from its first move to its last on a spare
    // session, the game shown here unmoved, each move whose rack is known
    // graded (review_move), a line each; then each player's total
    pub(super) fn review(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        let mut options = ReviewOptions { sim: None };
        let mut rest = args;
        while !rest.is_empty() {
            let taken = match rest {
                [word, n, ..] if word == "sim" => {
                    options.sim = Some(n.parse::<u64>().map_err(|_| USAGE)?);
                    2
                }
                _ => return Err(USAGE.into()),
            };
            rest = &rest[taken..];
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
        let reviewed =
            (spare.take_position_of(self)).and_then(|()| spare.review_walk(&options, out));
        self.spares.push(spare);
        reviewed
    }

    // each move of the game graded in turn, the position before it made by
    // goto's change, and each player's total said at the end
    fn review_walk(&mut self, options: &ReviewOptions, out: &mut impl Write) -> error::Returns<()> {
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
            if let Some((gap, by)) = self.review_move(at, &turn, options, out)? {
                let total = &mut totals[mover];
                total.graded += 1;
                total.gap += gap;
                match by {
                    Graded::Static => {}
                    Graded::Sim => total.by_sim += 1,
                }
            }
        }
        for (seat, total) in totals.iter().enumerate() {
            let (nickname, _) = self.gcg_name(seat);
            let moves = if total.graded == 1 { "move" } else { "moves" };
            write!(
                out,
                "{nickname}: {} {moves} graded, {:.3} below the best in all",
                total.graded, total.gap
            )?;
            if options.sim.is_some() {
                write!(out, ", {} by sim", total.by_sim)?;
            }
            writeln!(out)?;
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
    // best with its leave; then with sim, its rank and gap in a sim against
    // the field the shell's sim starts with. The gap it is graded by and what
    // graded it, or none
    fn review_move(
        &mut self,
        at: usize,
        turn: &Turn,
        options: &ReviewOptions,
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
        let mut graded = (gap, Graded::Static);
        if let Some(iterations) = options.sim
            && let Some((rank, of, gap, best)) =
                self.review_sim(iterations, (&turn.play, withdrawn), ranked.equity)?
        {
            writeln!(
                out,
                "     sim {iterations}: rank {rank} of {of}, gap {gap:.3}, best {best}"
            )?;
            graded = (gap, Graded::Sim);
        }
        Ok(Some(graded))
    }

    // the move played (taken back, if withdrawn) in a sim of the position
    // shown, of these many iterations, started as the sim command given a
    // count starts one (sim_started: the move picker's field, the opponent's
    // rack drawn as bot sim draws it, the position's own seed), the move
    // played added if it is not in that field, and pruned by none: its rank by
    // the equity the sim found (its mean over the rollouts, in points as the
    // static gap is, where the sim's objective adds the chance to win at a
    // weight far past any points), of how many candidates, its gap to the
    // best, and the best with its leave; none where the sim ran no iteration
    // of it
    fn review_sim(
        &mut self,
        iterations: u64,
        (play, withdrawn): (&movegen::Play, bool),
        static_equity: f64,
    ) -> error::Returns<Option<(usize, usize, f64, String)>> {
        self.end_sim();
        self.sim_started()?;
        let mut made = self.sim.take().ok_or("no sim: sim first")?.sim;
        let among =
            (made.candidates()).any(|c| c.challenged_off == withdrawn && same_move(c.play, play));
        let vocab = self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &vocab,
            &self.klv,
        );
        if !among {
            made.change_at(
                sim::SimChange::Add,
                None,
                None,
                (play, withdrawn, static_equity),
            );
        }
        let pause = self.pause;
        let stop = || pause.load(std::sync::atomic::Ordering::SeqCst);
        let stepped = made.step::<false>(
            (iterations, move_picker::Prune::Off, self.sim_memory.clone()),
            stop,
            &mut |_, _| Ok(()),
        );
        let found = stepped.and_then(|_| {
            // each candidate with its mean equity and whether it rolled out at
            // all: one that did not (no iteration ran, or the sim stopped
            // before its first) has a mean of nothing, so it goes last, in the
            // order the candidates joined
            let mut candidates = (made.candidates())
                .map(|c| {
                    let rolled = c.equity.count() > 0.0;
                    (c.play.clone(), c.challenged_off, c.equity.mean(), rolled)
                })
                .collect::<Vec<_>>();
            candidates.sort_by(|a, b| b.3.cmp(&a.3).then(b.2.total_cmp(&a.2)));
            let at = candidates.iter().position(|(its, its_withdrawn, ..)| {
                *its_withdrawn == withdrawn && same_move(its, play)
            });
            let (Some(at), Some(best)) = (at, candidates.first()) else {
                return Ok(None);
            };
            if !candidates[at].3 {
                return Ok(None);
            }
            let rack = &self.state.current_player().rack;
            let best_text = format!(
                "{}{} {}",
                self.shown_play(&best.0, board_snapshot)?,
                if best.1 { " withdrawn" } else { "" },
                kept_text(self.game_config.alphabet(), &self.klv, rack, &best.0),
            );
            Ok(Some((
                at + 1,
                candidates.len(),
                best.2 - candidates[at].2,
                best_text,
            )))
        });
        // kept for the next sim on the same tables, as an ended sim is
        self.sim_kept = Some((self.sim_made_for, made));
        found
    }
}
