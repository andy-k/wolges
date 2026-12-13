// Copyright (C) 2020-2026 Andy Kurnia.

use super::{Ranked, Session, Turn, kept_text, same_move, solve_endgame};
use std::io::Write;
use wolges::{endgame, error, move_picker, movegen, sim};

const USAGE: &str = "review [sim N [gap G]] [endgame]";

// the static gap, in points of equity, under which review sim sims a move when
// no gap is given: a judgment, not a measurement, of how far behind the best a
// move can be and still be a close call that a few plies of rollouts may turn
// over
const REVIEW_GAP: f64 = 5.0;

// how many of the static best moves review sim sims a move against: the few
// that a close call is between, kept small so that each sim's iterations are
// spread over few candidates
const REVIEW_FIELD: usize = 5;

// what a review does beyond ranking each move by equity: a sim of so many
// iterations of each move whose static gap is under the gap given, and a solve
// of each position whose bag is empty
struct ReviewOptions {
    sim: Option<(u64, f64)>,
    endgame: bool,
}

// what a player's moves graded add up to: how many, the gaps to the best (the
// endgame's where it was solved, else the sim's where it ran, else the
// static), and how many of them the sim and the endgame graded
#[derive(Default)]
struct ReviewTotal {
    graded: usize,
    gap: f64,
    by_sim: usize,
    by_endgame: usize,
}

impl Session {
    // review: the game shown walked from its first move to its last on a spare
    // session, the game shown here unmoved, each move whose rack is known
    // graded (review_move), a line each; then each player's total
    pub(super) fn review(&mut self, args: &[String], out: &mut impl Write) -> error::Returns<()> {
        let mut options = ReviewOptions {
            sim: None,
            endgame: false,
        };
        let mut rest = args;
        while !rest.is_empty() {
            let taken = match rest {
                [word, n, gap, g, ..] if word == "sim" && gap == "gap" => {
                    let n = n.parse::<u64>().map_err(|_| USAGE)?;
                    let g = g.parse::<f64>().map_err(|_| USAGE)?;
                    options.sim = Some((n, g));
                    4
                }
                [word, n, ..] if word == "sim" => {
                    options.sim = Some((n.parse::<u64>().map_err(|_| USAGE)?, REVIEW_GAP));
                    2
                }
                [word, ..] if word == "endgame" => {
                    options.endgame = true;
                    1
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
                self.game_config,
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
            .map(|_| ReviewTotal::default())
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
                    Graded::Endgame => total.by_endgame += 1,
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
            if options.sim.is_some() || options.endgame {
                write!(
                    out,
                    ", {} by sim and {} by endgame",
                    total.by_sim, total.by_endgame
                )?;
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
    // best with its leave; then with sim, if the gap is under the one given,
    // its rank and gap in a sim against the static best few; and with endgame,
    // if the bag is empty, what it gains against the best by the endgame's
    // solve. The gap it is graded by and what graded it, or none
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
            self.game_config,
            &walk,
            &self.klv,
        );
        let as_played = turn.play.fmt(board_snapshot)?.to_string();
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
        if let Some((iterations, under)) = options.sim
            && gap < under
            && let Some((rank, of, gap, best)) =
                self.review_sim(iterations, (&turn.play, withdrawn), ranked.equity)?
        {
            writeln!(
                out,
                "     sim {iterations}: rank {rank} of {of}, gap {gap:.3}, best {best}"
            )?;
            graded = (gap, Graded::Sim);
        }
        if options.endgame
            && let Some((gains, gap, best)) = self.review_endgame(&turn.play, withdrawn)?
        {
            writeln!(
                out,
                "     endgame: gains {gains}, gap {:.3}, best {best}",
                gap
            )?;
            graded = (gap, Graded::Endgame);
        }
        Ok(Some(graded))
    }

    // the move played (taken back, if withdrawn) in a sim of the position
    // shown, of these many iterations, against the static best few, started as
    // sim starts one (the opponent's rack drawn as bot sim draws it, the
    // position's own seed) and pruned by none: its rank by the equity the sim
    // found (its mean over the rollouts, in points as the static gap is, where
    // the sim's objective adds the chance to win at a weight far past any
    // points), of how many candidates, its gap to the best, and the best with
    // its leave; none where the sim ran no iteration of it
    fn review_sim(
        &mut self,
        iterations: u64,
        (play, withdrawn): (&movegen::Play, bool),
        static_equity: f64,
    ) -> error::Returns<Option<(usize, usize, f64, String)>> {
        self.end_sim();
        let (kept, packed) = self.sim_leaves()?;
        let next = (usize::from(self.state.turn) + 1) % self.seats.len();
        let inferred = (packed.into_iter())
            .find(|held| usize::from(held.seat) == next)
            .map(|held| (held.leaves, held.racks));
        let opponent = sim::OpponentTiles {
            known: &[],
            kept,
            inferred,
        };
        let rolled = (
            Some(move_picker::DEFAULT_NUM_SIM_PLIES),
            false,
            self.position_seed(),
        );
        let mut made = self.begin_sim(opponent, rolled, (0, std::num::NonZeroU64::MIN))?;
        let vocab = self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            self.game_config,
            &vocab,
            &self.klv,
        );
        self.move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot,
                rack: &self.state.current_player().rack,
                max_gen: REVIEW_FIELD,
                num_exchanges_by_this_player: self.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })?;
        let mut among = false;
        for valued in &self.move_generator.plays {
            among |= !withdrawn && same_move(&valued.play, play);
            let held = (&valued.play, false, valued.equity.as_f64());
            made.change_at(sim::SimChange::Add, None, None, held);
        }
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
            let mut candidates = (made.candidates())
                .map(|c| (c.play.clone(), c.challenged_off, c.equity.mean()))
                .collect::<Vec<_>>();
            candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
            let at = candidates.iter().position(|(its, its_withdrawn, _)| {
                *its_withdrawn == withdrawn && same_move(its, play)
            });
            let (Some(at), Some(best)) = (at, candidates.first()) else {
                return Ok(None);
            };
            if candidates[at].2.is_nan() {
                return Ok(None);
            }
            let rack = &self.state.current_player().rack;
            let best_text = format!(
                "{}{} {}",
                best.0.fmt(board_snapshot)?,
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

    // with the bag empty (as an endgame sees it), of two players, what the
    // move played (taken back, if withdrawn) gains on the spread, its gap to
    // what the best gains, and the best as the solve found it with what it
    // gains; none with tiles in the bag, or where a solve proved no value
    fn review_endgame(
        &mut self,
        play: &movegen::Play,
        withdrawn: bool,
    ) -> error::Returns<Option<(String, f64, String)>> {
        let state = self.endgame_state();
        if !state.bag.is_empty() || state.players.len() != 2 {
            return Ok(None);
        }
        let limits = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause),
        };
        let printer = self.printer.clone();
        let mut solver = self.take_endgame_solver::<true>(&state, true)?;
        let mut line = Vec::new();
        let solved = solve_endgame(&mut solver, &state, &limits, self.quiet, printer.as_ref())
            .and_then(|solved| {
                solver.collect_pv(state.turn, &mut line, &mut None)?;
                Ok(solved)
            });
        self.keep_endgame_solver(solver)?;
        let solved = solved?;
        let held = (play.clone(), withdrawn);
        let (gains, _) = self.played_endgame(&state, &held, &limits, printer.as_ref())?;
        let (Some(best), Some(gains), Some((_, best_play))) = (solved.value, gains, line.first())
        else {
            return Ok(None);
        };
        let walk = self.walk_vocab()?;
        let board_snapshot =
            &movegen::BoardSnapshot::new(&state.board_tiles, self.game_config, &walk, &self.klv);
        let best_text = format!("{} (gains {best})", best_play.fmt(board_snapshot)?);
        let gap = best.as_f64() - gains.as_f64();
        Ok(Some((gains.to_string(), gap, best_text)))
    }
}

// what graded a move: its rank by equity, a sim, or an endgame's solve
enum Graded {
    Static,
    Sim,
    Endgame,
}
