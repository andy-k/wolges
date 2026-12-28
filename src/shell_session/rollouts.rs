// Copyright (C) 2020-2027 Andy Kurnia.

use super::opponent_rack::Told;
use super::{Session, commands, coordinates, say_on};
use crate::game_kind::{Arms, GameKind};
use crate::movegen::Moves as _;
use crate::play_scorer::Scores as _;
use crate::{
    equity, error, glance, inferred, kwg, move_filter, move_picker, movegen, opponent, sim, simmer,
    text,
};
use std::io::Write;

// the sim of the position shown, as sim::Sim runs one: the sim, and how its
// steps prune: by the move picker's budget, until one candidate is left (one
// that sim ITERS or sim add starts, of the move picker's field), or else as
// sim prune sets, if at all (one sim new starts, of the caller's plays alone)
pub(super) struct ShellSim<M: movegen::Moves, const LEAN: bool>
where
    crate::endgame::Arm<LEAN>: Arms<M>,
{
    pub(super) sim: SimBox<M, LEAN>,
    pub(super) budget: bool,
    pub(super) pruning: Option<sim::Pruning>,
}

// an ended sim, kept for the next on the same tables, which it names by
// address: the rules, the lexicon, its anagram tables, and the leaves
pub(super) type KeptSim<M, const LEAN: bool> = ([usize; 4], SimBox<M, LEAN>);

// a sim, boxed: tens of kilobytes held by the session, never on the stack
pub(super) type SimBox<M, const LEAN: bool> =
    Box<sim::Sim<'static, kwg::Node24, kwg::Node24, M, LEAN>>;

type Opponent = (
    Vec<u8>,
    Vec<(Vec<u8>, f64)>,
    Option<(u32, inferred::Inferred)>,
);

// what a sim verb does to a candidate (sim add, pin, unpin, drop, remove,
// pause, or resume)
pub(super) enum SimVerb {
    Add,
    Pin,
    Unpin,
    Drop,
    Remove,
    Pause,
    Resume,
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    crate::endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // a sim command but a sim of so many iterations: whether it was a setting
    // (sim endgame, sim emptying, sim exact, sim split, sim replies on or off,
    // or sim cutbingo), which ends the sim and the one kept for the next
    pub(super) fn sim_command(&mut self, what: &commands::Sim) -> error::Returns<bool> {
        match what {
            commands::Sim::New(new) => self.sim_new(new)?,
            commands::Sim::Add(held)
            | commands::Sim::Pin(held)
            | commands::Sim::Unpin(held)
            | commands::Sim::Drop(held)
            | commands::Sim::Remove(held)
            | commands::Sim::Pause(held)
            | commands::Sim::Resume(held) => self.sim_change(what, held)?,
            commands::Sim::Show { n, errors } => {
                let mut out = self.out();
                self.sim_show(*n, *errors, &mut out)?;
            }
            commands::Sim::Fresh { iterations } => self.sim_run(*iterations, true)?,
            commands::Sim::Against(held) => self.sim_against(held)?,
            commands::Sim::Prune {
                every, z, decided, ..
            } => self.sim_prune(*every, *z, *decided)?,
            commands::Sim::Z { alpha } => self.sim_z(*alpha)?,
            commands::Sim::Set { plies, told } => self.sim_set(plies.clone(), told)?,
            commands::Sim::Stop => self.end_sim(),
            commands::Sim::Endgame { plies, bag, .. } => {
                // its plies given, else off
                self.sim_endgame = plies.map(|plies| simmer::EndgameSearch {
                    plies,
                    most_in_bag: *bag,
                });
            }
            commands::Sim::Emptying { moves, plies, .. } => {
                // its values given, else off
                self.sim_emptying = match (moves, plies) {
                    (Some(moves), Some(plies)) => Some(simmer::EmptyingSearch {
                        moves: *moves,
                        plies: *plies,
                    }),
                    _ => None,
                };
            }
            commands::Sim::Exact { on } => self.sim_exact = *on == commands::OnOff::On,
            commands::Sim::Split { most } => self.sim_split = *most,
            commands::Sim::Replies(replies) => match &replies.keep {
                Some(keep) => self.sim_replies = *keep == commands::KeepReplies::On,
                None => self.sim_replies_show(replies)?,
            },
            commands::Sim::CutBingo { most, ms, .. } => {
                self.sim_cut_bingo = most.map(|most| (most, *ms));
            }
        }
        let setting = matches!(
            what,
            commands::Sim::Endgame { .. }
                | commands::Sim::Emptying { .. }
                | commands::Sim::Exact { .. }
                | commands::Sim::Split { .. }
                | commands::Sim::Replies(commands::Replies { keep: Some(_), .. })
                | commands::Sim::CutBingo { .. }
        );
        if setting {
            self.end_sim();
            self.sim_kept = None;
        }
        Ok(setting)
    }

    // the ended sim kept for the next, if it was on these tables, else none
    fn kept_sim(&mut self, made_for: [usize; 4]) -> Option<SimBox<K::Moves, LEAN>> {
        match self.sim_kept.take() {
            Some((was_for, sim)) if was_for == made_for => Some(sim),
            _ => None,
        }
    }

    // the tables a sim of the position is made on, by address: the rules, the
    // lexicon, its anagram tables, and the leaves
    fn sim_tables(&self) -> error::Returns<[usize; 4]> {
        Ok([
            std::sync::Arc::as_ptr(&self.game_config).addr(),
            std::sync::Arc::as_ptr(self.kwg()?).addr(),
            self.vocab()?.tables_addr(),
            std::sync::Arc::as_ptr(&self.klv).addr(),
        ])
    }

    // a sim of the position shown, with no candidates, its rollouts playing
    // plies after a candidate, drawn from seed as part of parts, with the
    // opponents passing in them if so, and the opponent holding what is given;
    // the side to move, if its player is given, known to hold its rack (the
    // rest drawn on each iteration); on every core
    fn begin_sim(
        &mut self,
        opponent: opponent::OpponentRack<'_>,
        (plies, opponents_pass, seed): (Option<usize>, bool, super::GameSeed),
        (part, parts): (u64, std::num::NonZeroU64),
    ) -> error::Returns<SimBox<K::Moves, LEAN>> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let made_for = self.sim_tables()?;
        let kept = self.kept_sim(made_for);
        let state = &self.state;
        let scores = (state.players.iter())
            .map(|player| player.score)
            .collect::<Vec<equity::Equity>>();
        let params = sim::SimParams {
            board_tiles: &state.board_tiles,
            rack: &state.current_player().rack,
            rack_whole: !self.racks_given[usize::from(state.turn)],
            scores: &scores,
            turn: state.turn,
            zero_turns: state.zero_turns,
            pass_turns: state.pass_turns,
            opponent,
            plies,
            opponents_pass,
            seed,
            part,
            parts,
            stratified: true,
            theirs: None,
            pruned: false,
            random: false,
        };
        let game_config = &self.game_config.clone();
        let made = match kept {
            Some(mut kept) => kept.again(game_config, params).map(|()| kept),
            None => {
                let policy = simmer::RolloutPolicy {
                    positional: None,
                    endgame_search: (self.sim_endgame.as_ref()).map(|search| {
                        simmer::EndgameSearch {
                            plies: search.plies,
                            most_in_bag: search.most_in_bag,
                        }
                    }),
                    emptying_search: (self.sim_emptying.as_ref()).map(|search| {
                        simmer::EmptyingSearch {
                            moves: search.moves,
                            plies: search.plies,
                        }
                    }),
                    exact_emptying: self.sim_exact,
                    exact_split: self.sim_split,
                };
                let (vocab, klv) = (self.vocab()?, self.klv.clone());
                sim::Sim::new(
                    sim::SimRun {
                        game_config,
                        vocab: &vocab,
                        klv: &klv,
                        threads: self.threads,
                        policy,
                        win_pct_table: None,
                        keeps_moves: self.sim_replies,
                    },
                    params,
                )
                .map(Box::new)
            }
        };
        self.sim_made_for = made_for;
        made
    }

    // the sim of the position shown, started if there is none, as the move
    // picker's sim starts one: its field, the opponent's rack drawn as a
    // simmer bot draws it, and the position's own seed, so that a sim of it
    // repeats; pruned by the budget
    pub(super) fn sim_started(&mut self) -> error::Returns<&mut ShellSim<K::Moves, LEAN>> {
        let plies = Some(move_picker::DEFAULT_NUM_SIM_PLIES);
        self.sim_started_with((plies, self.position_seed()), move_picker::SIMMER_FIELD)
    }

    // sim_started, its rollouts playing plies after a candidate (none: to the
    // game's end), drawn from seed, its field the best max_gen moves
    pub(super) fn sim_started_with(
        &mut self,
        (plies, seed): (Option<usize>, super::GameSeed),
        max_gen: usize,
    ) -> error::Returns<&mut ShellSim<K::Moves, LEAN>> {
        if self.sim.is_none() {
            if self.final_scores.is_some() {
                return Err("the game is over".into());
            }
            if self.game.is_none() {
                return Err("no game: new first".into());
            }
            let (kept, packed) = self.sim_leaves()?;
            let mover = usize::from(self.state.turn);
            let next = (mover + 1) % self.players.len();
            // what a mover alone is known to hold is no opponent's
            let inferred = (packed.into_iter())
                .find(|held| next != mover && usize::from(held.player) == next)
                .map(|held| inferred::Inferred {
                    leaves: held.leaves,
                    racks: held.racks,
                });
            let opponent = opponent::OpponentRack {
                known: Vec::new(),
                kept,
                inferred: inferred.as_ref().map(|made| (None, made)),
            };
            let rolled = (plies, false, seed);
            let mut made = self.begin_sim(opponent, rolled, (0, std::num::NonZeroU64::MIN))?;
            let (vocab, klv) = (self.vocab()?, self.klv.clone());
            let mut field =
                (self.sim_generator.take()).unwrap_or_else(|| K::Moves::new_in(&self.game_config));
            let made_field = move_picker::gen_simmer_candidates(
                &mut move_filter::GenMoves::Unfiltered,
                &mut field,
                &movegen::BoardSnapshot::new(
                    &self.state.board_tiles,
                    &self.game_config,
                    &vocab,
                    &klv,
                ),
                &self.state.current_player().rack,
                self.state.current_player().num_exchanges,
                max_gen,
            );
            if made_field.is_ok() {
                for valued in field.plays() {
                    let equity = f64::from(valued.equity.raw()) / f64::from(equity::SCALE);
                    let held = (&valued.play, false, equity);
                    made.change_at(&sim::SimChange::Add, None, None, held);
                }
            }
            let cut = match made_field.is_ok() {
                true => self.sim_cut_bingo_add(&mut made, &mut field),
                false => Ok(()),
            };
            self.sim_generator = Some(field);
            made_field?;
            cut?;
            self.sim = Some(ShellSim {
                sim: made,
                budget: true,
                pruning: None,
            });
        }
        Ok(self.sim.as_mut().ok_or("no sim: sim first")?)
    }

    pub(super) fn sim_mut(&mut self) -> error::Returns<&mut ShellSim<K::Moves, LEAN>> {
        Ok(self.sim.as_mut().ok_or("no sim: sim first")?)
    }

    // the sim ended, kept for the next on the same tables
    pub(super) fn end_sim(&mut self) {
        if let Some(ended) = self.sim.take() {
            self.sim_kept = Some((self.sim_made_for, ended.sim));
        }
    }

    // what the opponent holds, as told, as a sim takes it (OpponentRack): the
    // tiles known, the leaves kept, and the inference job's inference
    fn opponent_told(&self, told: Told) -> error::Returns<Opponent> {
        let inferred = match told.inferred {
            Some(n) => Some((n as u32, self.inference_of_job(n)?)),
            None => None,
        };
        Ok((
            told.known.unwrap_or_default(),
            told.kept.unwrap_or_default(),
            inferred,
        ))
    }

    // sim new: a sim of the position shown with no candidates, its rollouts
    // playing --plies N after a candidate (end: to the game's end; the move
    // picker's count if not given), drawn from the seed --seed gives (a random
    // one, said, if not given), as --part K N (1 of 1 if not given), with the
    // opponents passing in them if --pass is given, and the opponent holding
    // what is told (with nothing told, a whole rack drawn from the tiles
    // unseen); pruned by none until sim prune
    pub(super) fn sim_new(&mut self, new: &commands::SimNew) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let plies = match new.plies {
            None => Some(move_picker::DEFAULT_NUM_SIM_PLIES),
            Some(commands::Plies::Plies(n)) => Some(n),
            Some(commands::Plies::End) => None,
        };
        let part = match new.part.as_deref() {
            Some(&[k, n]) => match std::num::NonZeroU64::new(n) {
                Some(n) if (1..=n.get()).contains(&k) => (k - 1, n),
                _ => return Err("sim new --part K N, K from 1 to N".into()),
            },
            _ => (0, std::num::NonZeroU64::MIN),
        };
        let (seed, opponents_pass) = (new.seed.clone(), new.pass);
        let told = self.read_told(&new.told)?;
        let seed = match seed {
            Some(seed) => seed,
            None => {
                let seed = super::GameSeed::random()?;
                writeln!(self.out(), "sim new: seed {seed}")?;
                seed
            }
        };
        let (known, kept, inferred) = self.opponent_told(told)?;
        let opponent = opponent::OpponentRack {
            known,
            kept,
            inferred: inferred.as_ref().map(|(n, made)| (Some(*n), made)),
        };
        self.end_sim();
        let made = self.begin_sim(opponent, (plies, opponents_pass, seed), part)?;
        self.sim = Some(ShellSim {
            sim: made,
            budget: false,
            pruning: None,
        });
        Ok(())
    }

    // a play as sim add takes it, held by the sim
    pub(super) fn sim_held(&mut self, held: &commands::Held) -> error::Returns<sim::HeldPlay> {
        let (play, withdrawn) = self.read_sim_play(&held.play, held.bonus, held.withdraw)?;
        self.sim_held_play(play, withdrawn)
    }

    // a play read, as the sim holds it: its bonus over the board's score
    fn sim_held_play(
        &mut self,
        play: movegen::Play,
        withdrawn: bool,
    ) -> error::Returns<sim::HeldPlay> {
        let bonus = match (&play, withdrawn) {
            (movegen::Play::Place { score, .. }, false) => {
                let board = self.play_scorer.compute_score(
                    &movegen::BoardSnapshot::new(
                        &self.state.board_tiles,
                        &self.game_config,
                        &self.walk_vocab()?,
                        &self.klv,
                    ),
                    &play,
                );
                (score.raw() - board) / equity::SCALE
            }
            _ => 0,
        };
        let (game_config, graphs, klv) = (
            &self.game_config.clone(),
            self.walk_vocab()?,
            self.klv.clone(),
        );
        let sim = &mut self.sim_mut()?.sim;
        sim.held(game_config, &graphs, &klv, (&play, bonus, withdrawn))
    }

    // a candidate added (started, with no sim; one out runs again, with what
    // it had), pinned (added so, never pruned until unpinned), unpinned,
    // dropped (held out, its rollouts kept, unpinned), removed (its rollouts
    // forgotten), paused (held out, its rollouts kept), or resumed, said with
    // where it stood
    pub(super) fn sim_change(
        &mut self,
        what: &commands::Sim,
        held: &commands::Held,
    ) -> error::Returns<()> {
        let verb = match what {
            commands::Sim::Add(_) => SimVerb::Add,
            commands::Sim::Pin(_) => SimVerb::Pin,
            commands::Sim::Unpin(_) => SimVerb::Unpin,
            commands::Sim::Drop(_) => SimVerb::Drop,
            commands::Sim::Remove(_) => SimVerb::Remove,
            commands::Sim::Resume(_) => SimVerb::Resume,
            _ => SimVerb::Pause,
        };
        if matches!(verb, SimVerb::Add | SimVerb::Pin) {
            self.sim_started()?;
        }
        let (play, withdrawn) = self.read_sim_play(&held.play, held.bonus, held.withdraw)?;
        self.sim_change_held(verb, play, withdrawn)
    }

    fn sim_change_held(
        &mut self,
        verb: SimVerb,
        play: movegen::Play,
        withdrawn: bool,
    ) -> error::Returns<()> {
        let held = self.sim_held_play(play, withdrawn)?;
        let sim = &mut self.sim_mut()?.sim;
        let was = sim
            .candidates()
            .find(|c| held.is(c))
            .map(|c| c.state.name());
        let out = matches!(was, Some("paused" | "pruned"));
        let (change, then) = match verb {
            SimVerb::Add if out => (sim::SimChange::Resume, None),
            SimVerb::Add => (sim::SimChange::Add, None),
            SimVerb::Pin if out => (sim::SimChange::Resume, Some(sim::SimChange::Pin)),
            SimVerb::Pin => (sim::SimChange::Pin, None),
            SimVerb::Unpin => (sim::SimChange::Unpin, None),
            // one held out already, or absent, is only unpinned
            SimVerb::Drop => match was {
                Some("running") => (sim::SimChange::Pause, Some(sim::SimChange::Unpin)),
                _ => (sim::SimChange::Unpin, None),
            },
            SimVerb::Remove => (sim::SimChange::Remove, None),
            SimVerb::Resume => (sim::SimChange::Resume, None),
            SimVerb::Pause => (sim::SimChange::Pause, None),
        };
        sim.change(change, &held);
        if let Some(then) = then {
            sim.change(then, &held);
        }
        writeln!(self.out(), "it was {}", was.unwrap_or("absent"))?;
        Ok(())
    }

    // the sim run this many more iterations (started, with none), until the
    // pause flag is raised, while a candidate runs (pruned by the budget,
    // while two do), a line a second (unless quiet) on how far it is; then
    // what it found
    pub(super) fn sim_run(&mut self, iterations: u64, fresh: bool) -> error::Returns<()> {
        if self.sim.is_none() {
            self.sim_started()?;
        }
        let t0 = std::time::Instant::now();
        let (quiet, pause, memory) = (self.quiet, self.pause.clone(), self.sim_memory.clone());
        let (how_far, printer) = (self.how_far.clone(), self.printer.clone());
        let shell_sim = self.sim_mut()?;
        let after = shell_sim.sim.iterations();
        let prune = match (&shell_sim.pruning, shell_sim.budget) {
            _ if fresh => move_picker::Prune::Off,
            (Some(pruning), _) => move_picker::Prune::Every(pruning),
            (None, true) => move_picker::Prune::Budget,
            (None, false) => move_picker::Prune::Off,
        };
        let mut ticked = 0;
        let mut look = |done: u64, left: usize| -> error::Returns<std::time::Duration> {
            use std::fmt::Write as _;
            let secs = t0.elapsed().as_secs();
            if !quiet && secs > ticked {
                ticked = secs;
                let line = format!(
                    "sim: {done} of {iterations} more {}, {left} left in, {secs} s\n",
                    text::plural(&iterations, "iteration", "iterations")
                );
                say_on(printer.as_ref(), line)?;
            }
            let mut how_far = how_far.lock().map_err(|_| "a job failed")?;
            how_far.clear();
            write!(
                how_far,
                "{done} of {iterations} {}, {left} left in",
                text::plural(&iterations, "iteration", "iterations")
            )?;
            Ok(std::time::Duration::ZERO)
        };
        let stop = || pause.load(std::sync::atomic::Ordering::SeqCst);
        let (stepped, _) = (shell_sim.sim).step::<false>(
            (iterations, prune, memory),
            (Some(&pause), None),
            stop,
            &mut look,
        )?;
        self.sim_left = iterations - stepped;
        if self.said_on_stop() {
            if fresh {
                let mut out = self.out();
                self.sim_fresh_show(after, (iterations, stepped), t0, &mut out)?;
            } else {
                let found = self.sim_found(iterations, stepped, t0)?;
                write!(self.out(), "{found}")?;
            }
        }
        Ok(())
    }

    // the survivors, the leader first by the objective of the iterations after
    // the first after of the sim's alone, listed for their numbers: each one's
    // state, its iterations after those, its chance to win, its equity, its
    // objective (each a mean and a standard deviation), and its static equity
    fn sim_fresh_show(
        &mut self,
        after: u64,
        (iterations, stepped): (u64, u64),
        t0: std::time::Instant,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        let walk = self.walk_vocab()?;
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let snapshot = movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let shell_sim = self.sim.as_mut().ok_or("no sim: sim first")?;
        write!(
            out,
            "sim fresh: {stepped} of {iterations} more {}, after iteration {after}, {ms:.0} ms",
            text::plural(&iterations, "iteration", "iterations")
        )?;
        if shell_sim.sim.out_of_memory() {
            write!(out, ", the memory limit stopped it")?;
        }
        writeln!(out)?;
        let mut fresh = shell_sim.sim.fresh(after).collect::<Vec<_>>();
        fresh.sort_unstable_by(|a, b| (b.1.objective.mean()).total_cmp(&a.1.objective.mean()));
        self.listed_moves.clear();
        for (rank, (c, f)) in fresh.iter().enumerate() {
            let stat = |stats: &crate::stats::Stats| {
                format!("{:.3} sd {:.3}", stats.mean(), stats.standard_deviation())
            };
            writeln!(
                out,
                "{:>3}. {}{} [{}{}] n {}: win% {}, equity {}, objective {}, static {:.3}",
                rank + 1,
                coordinates::shown_text(
                    coordinates::written(c.play.fmt(&snapshot)?.to_string()),
                    flipped,
                    dim
                ),
                if c.challenged_off { " withdrawn" } else { "" },
                c.state.name(),
                if c.pinned { ", pinned" } else { "" },
                f.objective.count(),
                stat(&f.win),
                stat(&f.equity),
                stat(&f.objective),
                c.static_equity,
            )?;
            (self.listed_moves).push((c.play.clone(), c.challenged_off));
        }
        drop(fresh);
        self.list_here();
        Ok(())
    }

    // what a sim run found, since t0: how many more iterations it ran (of how
    // many, if it stopped short), in what time, whether the memory limit
    // stopped it, and its best candidate
    pub(super) fn sim_found(
        &mut self,
        iterations: u64,
        stepped: u64,
        t0: std::time::Instant,
    ) -> error::Returns<String> {
        use std::fmt::Write as _;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut found = String::new();
        if stepped < iterations {
            write!(
                found,
                "sim: {stepped} of {iterations} more {}, {ms:.0} ms",
                text::plural(&iterations, "iteration", "iterations")
            )?;
        } else {
            write!(
                found,
                "sim: {iterations} more {}, {ms:.0} ms",
                text::plural(&iterations, "iteration", "iterations")
            )?;
        }
        let walk = self.walk_vocab()?;
        let snapshot = movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let sim = &mut self.sim.as_mut().ok_or("no sim: sim first")?.sim;
        if sim.out_of_memory() {
            found.push_str(", the memory limit stopped it");
        }
        let best =
            (sim.candidates()).max_by(|a, b| a.objective.mean().total_cmp(&b.objective.mean()));
        if let Some(best) = best {
            let withdrawn = if best.challenged_off {
                " withdrawn"
            } else {
                ""
            };
            let text = coordinates::written(best.play.fmt(&snapshot)?.to_string());
            let text = coordinates::shown_text(text, flipped, dim);
            write!(found, ", best {text}{withdrawn}")?;
        }
        found.push('\n');
        Ok(found)
    }

    // the candidates, the leader first by objective, n of them, listed for
    // their numbers: each one's state, its iterations, its chance to win, its
    // equity, the equity's spread and leaves parts, its objective (each a mean
    // and a standard deviation), its static equity, and each ply's score and
    // share of whole racks played
    fn sim_show(&mut self, n: usize, errors: bool, out: &mut impl Write) -> error::Returns<()> {
        let walk = self.walk_vocab()?;
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let snapshot = movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let shell_sim = self.sim.as_mut().ok_or("no sim: sim first")?;
        let iterations = shell_sim.sim.iterations();
        writeln!(
            out,
            "{iterations} {}",
            text::plural(&iterations, "iteration", "iterations")
        )?;
        let plies = shell_sim.sim.listed_plies();
        let mut candidates = shell_sim.sim.candidates().collect::<Vec<_>>();
        candidates.sort_unstable_by(|a, b| (b.objective.mean()).total_cmp(&a.objective.mean()));
        self.listed_moves.clear();
        for (rank, c) in candidates.iter().take(n).enumerate() {
            let stat = |stats: &crate::stats::Stats| {
                let (mean, sd) = (stats.mean(), stats.standard_deviation());
                match errors && stats.count() > 0.0 {
                    true => format!("{mean:.3} sd {sd:.3} se {:.3}", sd / stats.count().sqrt()),
                    false => format!("{mean:.3} sd {sd:.3}"),
                }
            };
            writeln!(
                out,
                "{:>3}. {}{} [{}{}] n {}: win% {}, equity {} (spread {}, leaves {}), objective {}, static {:.3}",
                rank + 1,
                coordinates::shown_text(
                    coordinates::written(c.play.fmt(&snapshot)?.to_string()),
                    flipped,
                    dim
                ),
                if c.challenged_off { " withdrawn" } else { "" },
                c.state.name(),
                if c.pinned { ", pinned" } else { "" },
                c.equity.count(),
                stat(c.win),
                stat(c.equity),
                stat(c.spread),
                stat(c.leaves),
                stat(c.objective),
                c.static_equity,
            )?;
            for ply in 0..plies {
                let unreached = sim::SimPly::unreached();
                let p = c.plies.get(ply).unwrap_or(&unreached);
                writeln!(
                    out,
                    "       ply {}: score {:.3}, whole racks {:.3}, n {}",
                    ply + 1,
                    p.score.mean(),
                    p.bingo.mean(),
                    p.score.count(),
                )?;
            }
            (self.listed_moves).push((c.play.clone(), c.challenged_off));
        }
        drop(candidates);
        self.list_here();
        Ok(())
    }

    // each candidate less MOVE, on the iterations both ran: in the chance to
    // win, in equity, and in objective, each with its count, mean, and
    // standard deviation
    fn sim_against(&mut self, held: &commands::Held) -> error::Returns<()> {
        let held = self.sim_held(held)?;
        let walk = self.walk_vocab()?;
        let mut out = self.out();
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let snapshot = movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &walk,
            &self.klv,
        );
        let shell_sim = self.sim.as_mut().ok_or("no sim: sim first")?;
        let shown = |play: &movegen::Play| -> error::Returns<String> {
            let text = coordinates::written(play.fmt(&snapshot)?.to_string());
            Ok(coordinates::shown_text(text, flipped, dim))
        };
        let texts = (shell_sim.sim.candidates())
            .map(|c| Ok((held.is(&c), shown(c.play)?)))
            .collect::<error::Returns<Vec<_>>>()?;
        let other = (texts.iter().position(|(is, _)| *is)).ok_or("not a candidate")?;
        for (at, (_, text)) in texts.iter().enumerate().filter(|&(at, _)| at != other) {
            let Some(against) = shell_sim.sim.against(at, other) else {
                continue;
            };
            let stat = |stats: &crate::stats::Stats| {
                format!(
                    "n {} mean {:.3} sd {:.3}",
                    stats.count(),
                    stats.mean(),
                    stats.standard_deviation()
                )
            };
            writeln!(
                out,
                "{text}: win {}; equity {}; objective {}",
                stat(&against.win),
                stat(&against.equity),
                stat(&against.objective),
            )?;
        }
        Ok(())
    }

    // the opponent's replies a candidate's rollouts played, the most played
    // first, as many as asked for (all, if not), only those of a whole rack if
    // so: each one's score, and how many rollouts played it
    fn sim_replies_show(&mut self, replies: &commands::Replies) -> error::Returns<()> {
        let held = self.sim_held(&replies.held)?;
        if !self.sim_replies {
            return Err("the sim keeps no replies: sim replies on first".into());
        }
        let walk = self.walk_vocab()?;
        let mut out = self.out();
        let mut board_tiles = self.state.board_tiles.to_vec();
        if !held.challenged_off {
            glance::board_after(
                &self.game_config,
                &self.state.board_tiles,
                &held.play,
                &mut board_tiles,
            );
        }
        let snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &self.game_config, &walk, &self.klv);
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let sim = &mut self.sim.as_mut().ok_or("no sim: sim first")?.sim;
        let c = (sim.candidates().find(|c| held.is(c))).ok_or("not a candidate")?;
        let none = sim::PlyMoves::none(dim);
        let moves = c.moves.first().unwrap_or(&none);
        let mut listed = moves.listed(usize::from(self.game_config.rack_size()));
        write!(
            out,
            "{} {}",
            moves.total,
            text::plural(&moves.total, "reply", "replies")
        )?;
        if replies.bingos {
            listed.retain(|(.., bingo)| *bingo);
            let bingos = listed.iter().map(|(_, seen, _)| seen.count).sum::<u64>();
            write!(
                out,
                ", {bingos} {}",
                text::plural(&bingos, "bingo", "bingos")
            )?;
        }
        if moves.other > 0 {
            write!(out, ", {} not kept, by the memory limit", moves.other)?;
        }
        writeln!(out)?;
        let count = replies.count.unwrap_or(listed.len());
        for (rank, (play, seen, bingo)) in listed.iter().take(count).enumerate() {
            let mut play = play.play.clone();
            if let movegen::Play::Place { score, .. } = &mut play {
                *score = equity::Equity::new(seen.score);
            }
            let text = coordinates::written(play.fmt(&snapshot)?.to_string());
            writeln!(
                out,
                "{:>3}. {}{}: n {} ({:.1}%)",
                rank + 1,
                coordinates::shown_text(text, flipped, dim),
                if *bingo { " bingo" } else { "" },
                seen.count,
                100.0 * seen.count as f64 / moves.total as f64,
            )?;
        }
        Ok(())
    }

    // sim prune EVERY Z DECIDED: every EVERY iterations, each running
    // candidate behind the leader by Z standard errors is pruned, a chance to
    // win within DECIDED of 0 or 1 counting as decided, in place of the
    // budget's pruning; sim prune off, none
    fn sim_prune(
        &mut self,
        every: Option<std::num::NonZeroU64>,
        z: Option<f64>,
        decided: Option<f64>,
    ) -> error::Returns<()> {
        // its values given, else off
        let pruning = match (every, z, decided) {
            (Some(every), Some(z), Some(decided)) => Some(sim::Pruning { every, z, decided }),
            _ => None,
        };
        let shell_sim = self.sim_mut()?;
        shell_sim.pruning = pruning;
        shell_sim.budget = false;
        Ok(())
    }

    // sim z ALPHA: the z at the sim's iterations so far that keeps within
    // ALPHA the chance of ever pruning the best candidate
    fn sim_z(&mut self, alpha: f64) -> error::Returns<()> {
        let iterations = self.sim_mut()?.sim.iterations();
        let z = move_picker::stitched_z(iterations, alpha);
        writeln!(
            self.out(),
            "z {z:.6} at {iterations} {}",
            text::plural(&iterations, "iteration", "iterations")
        )?;
        Ok(())
    }

    // sim set --plies N|end, or what the opponent holds, as sim new takes it,
    // the results so far kept
    fn sim_set(
        &mut self,
        plies: Option<commands::Plies>,
        told: &commands::Told,
    ) -> error::Returns<()> {
        let game_config = &self.game_config.clone();
        match plies {
            Some(plies) => {
                let plies = match plies {
                    commands::Plies::Plies(n) => Some(n),
                    commands::Plies::End => None,
                };
                self.sim_mut()?.sim.set(game_config, Some(plies), None)
            }
            None => {
                let told = self.read_told(told)?;
                let (known, kept, inferred) = self.opponent_told(told)?;
                let opponent = opponent::OpponentRack {
                    known,
                    kept,
                    inferred: inferred.as_ref().map(|(n, made)| (Some(*n), made)),
                };
                self.sim_mut()?.sim.set(game_config, None, Some(opponent))
            }
        }
    }
}
