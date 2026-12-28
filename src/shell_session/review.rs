// Copyright (C) 2020-2027 Andy Kurnia.

use super::{
    After, Ranked, Session, Turn, how_solved, kept_text, listened, moves_deep, same_move,
    takes_whole_rack,
};
use crate::game_kind::{Arms, GameKind, ScorerOf};
use crate::{endgame, equity, error, move_filter, move_picker, movegen, sim, simmer, text};
use std::io::Write;

const USAGE: &str = "review [--sim N] [--endgame [SECONDS]]";

// what a review does beyond ranking each move by equity: a sim of so many
// iterations of each move, and a solve of each position whose bag is empty,
// each solve in the time given if any (none: to its end)
struct ReviewOptions {
    sim: Option<u64>,
    endgame: bool,
    endgame_time: Option<std::time::Duration>,
}

// what a player's moves graded add up to: how many, the gaps to the best (the
// endgame's where it was solved, else the sim's where it ran, else the
// static), and how many of them the sim and the endgame graded
struct ReviewTotal {
    graded: usize,
    gap: f64,
    by_sim: usize,
    by_endgame: usize,
    results: usize, // the endgame moves that changed the game's result
    win_lost: f64,  // the chance to win those lost
}

impl ReviewTotal {
    // the ReviewTotal holding nothing
    fn empty() -> Self {
        Self {
            graded: 0,
            gap: 0.0,
            by_sim: 0,
            by_endgame: 0,
            results: 0,
            win_lost: 0.0,
        }
    }
}

// a move whose best was a bingo and that was none: its place in the game, the
// move as played, and the best
type Missed = (usize, String, String);

// the best move as written, and whether it took a whole rack
type Best = (String, bool);

// an endgame's best (Best), and the chance to win the move played lost where
// it changed the game's result
type EndgameBest = (String, bool, Option<f64>);

// what a challenge that stood cost the challenger: points, or the game
enum Lost {
    Points(i32),
    Game,
}

// what graded a move: its rank by equity, a sim, or an endgame's solve, by
// points lost, or where the move changed the game's result, by the chance to
// win lost, ties broken by points lost
enum Graded {
    Static,
    Sim,
    Endgame,
    EndgameResult(f64), // the chance to win lost
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // review: the game shown walked from its first move to its last on a spare
    // session, the game shown here unmoved, each move given a line
    // (review_move): a graded one its rank, an ungraded one why; then each
    // player's total
    pub(super) fn review(
        &mut self,
        sim: Option<u64>,
        endgame: Option<Option<f64>>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let endgame_time = match endgame.flatten() {
            Some(seconds) => Some(crate::shell_session::seconds_of(seconds).map_err(|_| USAGE)?),
            None => None,
        };
        let options = ReviewOptions {
            sim,
            endgame: endgame.is_some(),
            endgame_time,
        };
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
                std::sync::Arc::clone(&self.commands),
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
        let mut totals = (0..self.players.len())
            .map(|_| ReviewTotal::empty())
            .collect::<Vec<_>>();
        let mut missed = (0..self.players.len())
            .map(|_| Vec::new())
            .collect::<Vec<Vec<Missed>>>();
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
            writeln!(out)?;
            if let Some((gap, by)) =
                self.review_move(at, &turn, options, (&mut missed[mover], out))?
            {
                let total = &mut totals[mover];
                total.graded += 1;
                match by {
                    Graded::Static => total.gap += gap,
                    Graded::Sim => {
                        total.gap += gap;
                        total.by_sim += 1;
                    }
                    Graded::Endgame => {
                        total.gap += gap;
                        total.by_endgame += 1;
                    }
                    Graded::EndgameResult(lost) => {
                        total.gap += gap;
                        total.win_lost += lost;
                        total.results += 1;
                        total.by_endgame += 1;
                    }
                }
            }
            let challenger = (mover + 1) % self.players.len();
            let points = (turn.bonus().filter(|&bonus| bonus > 0).unwrap_or(0))
                .checked_add(turn.penalty(challenger).max(0))
                .ok_or("too many points")?;
            let lost = if turn.withdrawn() {
                None
            } else if turn.loser() == Some(challenger) {
                Some(Lost::Game)
            } else {
                (points > 0).then_some(Lost::Points(points))
            };
            if let Some(lost) = lost {
                self.review_failed_challenge(at, (mover, lost), out)?;
            }
            self.review_challenge_decision(at, (mover, &turn), out)?;
        }
        for (player, total) in totals.iter().enumerate() {
            let (nickname, _) = self.gcg_name(player);
            let moves = text::plural(&total.graded, "move", "moves");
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
            if options.endgame {
                write!(
                    out,
                    ", {} {} the result, {:.3} chance to win lost",
                    total.results,
                    text::plural(&total.results, "move changing", "moves changing"),
                    total.win_lost
                )?;
            }
            writeln!(out)?;
            let missed = &missed[player];
            writeln!(out, "{nickname}: best-play bingos missed: {}", missed.len())?;
            for (at, as_played, best) in missed {
                writeln!(out, "{:>5}. {as_played}, best {best}", at + 1)?;
            }
        }
        Ok(())
    }

    // a challenge of the move at that stood, said in a line: what it cost the
    // challenger (the player after the mover), the bonus its mover was given
    // or the penalty the challenger was given (one a challenge that stood
    // leaves, as challenge reads one), or the game, lost on it under triple;
    // and the chance to win that cost it, as its chance to win without the
    // loss less its chance with it, from the position after the move (the
    // game's result if it is over, else the simmer's curve over the tiles
    // unseen, as the sim reads one where it has no win% table). The curve is
    // for two players: with more, only what it cost is said
    fn review_failed_challenge(
        &mut self,
        at: usize,
        (mover, lost): (usize, Lost),
        out: &mut impl Write,
    ) -> error::Returns<()> {
        self.change(|game| {
            let game = game.as_mut().ok_or("no game: new first")?;
            game.at = at + 1;
            game.rack = None;
            Ok(())
        })?;
        let players = self.players.len();
        let challenger = (mover + 1) % players;
        let (_, name) = self.gcg_name(challenger);
        let cost = match lost {
            Lost::Points(points) => {
                format!("{points} {}", text::plural(&points, "point", "points"))
            }
            Lost::Game => "the game".to_string(),
        };
        if players != 2 {
            writeln!(
                out,
                "     failed challenge: {name} lost {cost}, chance to win not graded with more than two players"
            )?;
            return Ok(());
        }
        // a game lost on the challenge is not over before it
        let over = match lost {
            Lost::Points(_) => self.final_scores.as_ref(),
            Lost::Game => None,
        };
        let score = |player: usize| match over {
            Some(scores) => scores[player],
            None => self.state.players[player].score.raw(),
        };
        let with = score(challenger)
            .checked_sub(score(mover))
            .ok_or("score overflow")?;
        let unseen = match over {
            Some(_) => None,
            None => Some(
                self.state.bag.len()
                    + (self.state.players.iter())
                        .map(|player| player.rack.len())
                        .sum::<usize>(),
            ),
        };
        let chance = |spread: i32| match unseen {
            Some(unseen) => simmer::win_prob_unfinished(spread, unseen),
            None => match spread.signum() {
                1 => 1.0,
                -1 => 0.0,
                _ => 0.5,
            },
        };
        let (kept, left) = match lost {
            Lost::Points(points) => {
                let back = (equity::Points::new(points).checked_scaled())
                    .and_then(|points| with.checked_add(points.raw()))
                    .ok_or("score overflow")?;
                (chance(back), chance(with))
            }
            Lost::Game => (chance(with), 0.0),
        };
        writeln!(
            out,
            "     failed challenge: {name} lost {cost}, {:.3} chance to win lost",
            kept - left
        )?;
        Ok(())
    }

    // graded for a move with an invalid word, forbidden, or challenged
    fn review_challenge_decision(
        &mut self,
        at: usize,
        (mover, turn): (usize, &Turn),
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let players = self.players.len();
        let challenger = (mover + 1) % players;
        let placed = !matches!(&turn.play, movegen::Play::Exchange { tiles } if tiles.is_empty());
        if !placed {
            return Ok(());
        }
        self.change(|game| {
            let game = game.as_mut().ok_or("no game: new first")?;
            game.at = at + 1;
            game.rack = None;
            Ok(())
        })?;
        let facts = self.challenge_facts(&[])?;
        if facts.exchange && !facts.forbidden {
            return Ok(());
        }
        let penalized = (turn.after.iter())
            .any(|after| matches!(after, After::Penalty(player, _) if *player == challenger));
        let challenged =
            turn.withdrawn() || turn.bonus().is_some() || penalized || turn.loser().is_some();
        let (_, name) = self.gcg_name(challenger);
        if facts.stands() {
            if challenged {
                writeln!(
                    out,
                    "     challenge: {name} challenged a move that stood, letting it stand was better"
                )?;
            }
            return Ok(());
        }
        let mut gen_moves = move_filter::GenMoves::Unfiltered;
        let values = self.challenge_values(&mut gen_moves, &facts, (challenger, mover))?;
        let gain = values.withdrawn.value() - values.stand.value();
        let (did, with) = if challenged {
            ("took it back", gain)
        } else {
            ("let it stand", -gain)
        };
        let how = if with >= 0.0 { "better" } else { "worse" };
        let other = if challenged {
            "letting it stand"
        } else {
            "taking it back"
        };
        writeln!(
            out,
            "     challenge: {name} {did}, {:.3} {how} than {other}",
            with.abs()
        )?;
        Ok(())
    }

    // whether the rack the move at the position shown was played from is known
    // whole: a rack the side to move's player makes known (rack_known), or one
    // the game recorded for the move (typed, or read from a GCG file) that is
    // full, or short of full only once the bag is empty
    fn review_rack_known(&self, turn: &Turn) -> bool {
        let held = self.state.current_player().rack.len();
        let whole = held >= self.game_config.rack_size() as usize
            || (held > 0 && self.state.bag.is_empty());
        !turn.hidden && (self.rack_known() || (turn.rack.is_some() && whole))
    }

    // the move at (the position shown is the one before it) said in a line:
    // its number, its player, and the move as played with its score (a move
    // taken back is ranked as the pass it left); if its rack is known whole
    // and its play can be valued from it, graded too: its rank by equity among
    // its rack's moves, its gap to the best, and the best with its leave; then
    // with sim, its rank and gap in a sim against the field the shell's sim
    // starts with; and with endgame, if the bag is empty, what it gains
    // against the best by the endgame's one solve, and how deep that solve cut
    // short by its time saw the best and the move played; else why it is not
    // graded. The gap it is graded by and what graded it, or none
    fn review_move(
        &mut self,
        at: usize,
        turn: &Turn,
        options: &ReviewOptions,
        (missed, out): (&mut Vec<Missed>, &mut impl Write),
    ) -> error::Returns<Option<(f64, Graded)>> {
        let withdrawn = turn.withdrawn();
        let mover = self.state.turn as usize;
        let (_, name) = self.gcg_name(mover);
        let walk = self.walk_vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let as_played = self.shown_play(&turn.play, board_snapshot)?;
        let withdrawn_text = if withdrawn { " withdrawn" } else { "" };
        // a move whose rack is not known whole is not graded, and its line
        // says so (an exchange no one saw with its tiles hidden, as list shows
        // it)
        if !self.review_rack_known(turn) {
            let as_played = self.exchange_shown(mover, turn).unwrap_or(as_played);
            writeln!(
                out,
                "{:>3}. {name} {as_played}{withdrawn_text}: not graded, its rack not known whole",
                at + 1,
            )?;
            return Ok(None);
        }
        let played = turn.played().into_owned();
        // nor is one whose play its rack cannot value (ranked finds no equity
        // for it), and its line says so
        let Some(ranked) = self.ranked(&played)? else {
            writeln!(
                out,
                "{:>3}. {name} {as_played}{withdrawn_text}: not graded, its move not valued from its rack",
                at + 1,
            )?;
            return Ok(None);
        };
        let Ranked { rank, of, gap, .. } = ranked;
        let of = of.map_or_else(String::new, |of| format!(" of {of}"));
        writeln!(
            out,
            "{:>3}. {name} {as_played}{withdrawn_text}: rank {rank}{of}, gap {gap:.3}, best {}",
            at + 1,
            ranked.best_text,
        )?;
        let mut graded = (gap, Graded::Static);
        let mut best_bingo = (ranked.best_bingo, ranked.best_text);
        if let Some(iterations) = options.sim
            && let Some((rank, of, gap, (best, bingo))) =
                self.review_sim(iterations, (&turn.play, withdrawn), ranked.equity)?
        {
            writeln!(
                out,
                "     sim {iterations}: rank {rank} of {of}, gap {gap:.3}, best {best}"
            )?;
            graded = (gap, Graded::Sim);
            best_bingo = (bingo, best);
        }
        if options.endgame
            && let Some((gains, gap, (best, bingo, changed), how)) =
                self.review_endgame(&turn.play, withdrawn, options.endgame_time)?
        {
            match changed {
                None => {
                    writeln!(
                        out,
                        "     endgame: gains {gains}, gap {:.3}, best {best}{how}",
                        gap
                    )?;
                    graded = (gap, Graded::Endgame);
                }
                Some(lost) => {
                    writeln!(
                        out,
                        "     endgame: gains {gains}, the result changed, chance to win lost {lost:.3}, gap {gap:.3}, best {best}{how}"
                    )?;
                    graded = (gap, Graded::EndgameResult(lost));
                }
            }
            best_bingo = (bingo, best);
        }
        let rack_size = self.game_config.rack_size();
        // a play that cost nothing (a tie with the best) missed nothing
        let cost = match graded.1 {
            Graded::EndgameResult(lost) => lost > 0.0 || graded.0 > 0.0,
            _ => graded.0 > 0.0,
        };
        if best_bingo.0 && cost && (withdrawn || !takes_whole_rack(&turn.play, rack_size)) {
            missed.push((at, format!("{as_played}{withdrawn_text}"), best_bingo.1));
        }
        Ok(Some(graded))
    }

    // the move played (taken back, if withdrawn) in a sim of the position
    // shown, of these many iterations, started as the sim command given a
    // count starts one (sim_started: the move picker's field, the opponent's
    // rack drawn as a simmer bot draws it, the position's own seed), the move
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
    ) -> error::Returns<Option<(usize, usize, f64, Best)>> {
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
                &sim::SimChange::Add,
                None,
                None,
                (play, withdrawn, static_equity),
            );
        }
        let pause = self.pause.clone();
        let stop = || pause.load(std::sync::atomic::Ordering::SeqCst);
        let stepped = made.step::<false>(
            (iterations, move_picker::Prune::Off, self.sim_memory.clone()),
            (Some(&pause), None),
            stop,
            &mut |_, _| Ok(std::time::Duration::ZERO),
        );
        let found = stepped.and_then(|_| {
            // each candidate with its mean equity and whether it rolled out at
            // all: one that did not (no iteration ran, or the sim stopped
            // before its first) has a mean of nothing, so it goes last
            let mut candidates = (made.candidates())
                .map(|c| {
                    let rolled = c.equity.count() > 0.0;
                    (c.play, c.challenged_off, c.equity.mean(), rolled)
                })
                .collect::<Vec<_>>();
            candidates.sort_unstable_by(|a, b| b.3.cmp(&a.3).then(b.2.total_cmp(&a.2)));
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
                self.shown_play(best.0, board_snapshot)?,
                if best.1 { " withdrawn" } else { "" },
                kept_text::<ScorerOf<K>>(self.game_config.alphabet(), &self.klv, rack, best.0),
            );
            let bingo = takes_whole_rack(best.0, self.game_config.rack_size());
            Ok(Some((
                at + 1,
                candidates.len(),
                best.2 - candidates[at].2,
                (best_text, bingo),
            )))
        });
        // kept for the next sim on the same tables, as an ended sim is
        self.sim_kept = Some((self.sim_made_for, made));
        found
    }

    // with the bag empty (as an endgame sees it), of two players, what the
    // move played (taken back, if withdrawn) gains on the spread, its gap to
    // what the best gains, the best as the solve found it with what it gains,
    // and how deep the solve cut short saw the best and the move played
    // (nothing where it saw both to every line's end); none with tiles in the
    // bag, or where the solve proved no value. One solve of the position
    // before the move gives both, the move played searched first at its root
    // (solve_within_first); given a time, it stops past it, at the deepest
    // depth it finished, the move played valued at the deepest depth its own
    // search finished
    pub(super) fn review_endgame(
        &mut self,
        play: &movegen::Play,
        withdrawn: bool,
        time: Option<std::time::Duration>,
    ) -> error::Returns<Option<(String, f64, EndgameBest, String)>> {
        let state = self.endgame_state();
        if !state.bag.is_empty() || state.players.len() != 2 {
            return Ok(None);
        }
        let limits = endgame::Limits {
            time,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        let printer = self.printer.clone();
        let mut solver = self.take_endgame_solver::<true>(&state, true)?;
        let mut line = Vec::new();
        let solved = listened(&mut solver, self.quiet, printer.as_ref(), |solver| {
            solver.solve_within_first(state.turn, &limits, &mut None, (play, withdrawn))
        })
        .and_then(|solved| {
            solver.collect_pv(state.turn, &mut line, &mut None)?;
            Ok(solved)
        });
        self.keep_endgame_solver(solver)?;
        let (solved, played) = solved?;
        let (Some(best), Some(gains), Some((_, best_play))) =
            (solved.value, played.value, line.first())
        else {
            return Ok(None);
        };
        let walk = self.walk_vocab()?;
        let board_snapshot =
            &movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        let best_text = format!(
            "{} (gains {best})",
            self.shown_play(best_play, board_snapshot)?
        );
        let gap = best.as_f64() - gains.as_f64();
        let mut how = String::new();
        if !solved.exact {
            how = format!("; the best {}", how_solved(&solved, 0));
        }
        if !played.exact {
            how = format!(
                "{how}; the move played as {} saw it, cut short",
                moves_deep(played.depth)
            );
        }
        let bingo = takes_whole_rack(best_play, self.game_config.rack_size());
        // the game's result each gives the side to move, as a chance to win (a
        // draw half), from the spread as it stands
        let turn = usize::from(state.turn);
        let spread = i64::from(state.players[turn].score.raw())
            - i64::from(state.players[1 - turn].score.raw());
        let result = |gains: equity::Equity| (spread + i64::from(gains.raw())).signum();
        let (kept, made) = (result(best), result(gains));
        let changed = (kept != made).then(|| (kept - made) as f64 / 2.0);
        Ok(Some((
            gains.to_string(),
            gap,
            (best_text, bingo, changed),
            how,
        )))
    }
}
