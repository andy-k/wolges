// Copyright (C) 2020-2026 Andy Kurnia.

use super::opponent_rack::{TOLD, Told};
use super::{GameRng, Session, commands, coordinates, say_on};
use rand::{Rng as _, SeedableRng as _};
use std::io::Write;
use wolges::{equity, error, kwg, move_filter, move_picker, movegen, sim, simmer};

// the sim of the position shown, as sim::Sim runs one: the sim, and how its
// steps prune: by the move picker's budget, until one candidate is left (one
// that sim ITERS or sim add starts, of the move picker's field), or else as
// sim prune sets, if at all (one sim new starts, of the caller's plays alone)
pub(super) struct ShellSim {
    pub(super) sim: SimBox,
    pub(super) budget: bool,
    pub(super) pruning: Option<sim::Pruning>,
}

// an ended sim, kept for the next on the same tables, which it names by
// address: the rules, the lexicon, its anagram tables, and the leaves
pub(super) type KeptSim = ([usize; 4], SimBox);

// a sim, boxed: tens of kilobytes held by the session, never on the stack
pub(super) type SimBox = Box<sim::Sim<'static, kwg::Node24, kwg::Node24>>;

type Opponent = (
    Vec<u8>,
    Vec<(Vec<u8>, f64)>,
    Option<(
        std::sync::Arc<wolges::infer::PackedLeaves>,
        Option<std::sync::Arc<wolges::infer::ExchangeRacks>>,
    )>,
);

const NEW: &str = "sim new [plies N|end] [seed SEED] [part K N] [pass] [known TILES] [inferred N] [kept LEAVE WEIGHT ...]";

const USAGE: &str = "sim ITERS, sim new ..., sim add|pin MOVE [bonus POINTS | withdraw], sim unpin|drop|remove|pause|resume MOVE, sim show N, sim against MOVE, sim prune EVERY Z DECIDED | off, sim z ALPHA, sim set plies N|end, sim set known TILES | inferred N | kept LEAVE WEIGHT ..., sim stop, sim endgame PLIES [BAG] | off, sim emptying MOVES PLIES | off, or sim exact on|off";

impl Session {
    // a sim command, but sim endgame, sim emptying, and sim exact
    pub(super) fn sim_command(&mut self, args: &[String]) -> error::Returns<()> {
        match args.first().map(String::as_str) {
            Some("new") => self.sim_new(&args[1..]),
            Some(n) if args.len() == 1 && n.parse::<u64>().is_ok() => {
                self.sim_run(n.parse::<u64>()?)
            }
            Some(verb @ ("add" | "pin" | "unpin" | "drop" | "remove" | "pause" | "resume")) => {
                self.sim_change(verb, &args[1..])
            }
            Some("show") => {
                let [n] = &args[1..] else {
                    return Err(USAGE.into());
                };
                let n = n.parse::<usize>().map_err(|_| USAGE)?;
                let mut out = self.out();
                self.sim_show(n, &mut out)
            }
            Some("against") => self.sim_against(&args[1..]),
            Some("prune") => self.sim_prune(&args[1..]),
            Some("z") => self.sim_z(&args[1..]),
            Some("set") => self.sim_set(&args[1..]),
            Some("stop") if args.len() == 1 => {
                self.end_sim();
                Ok(())
            }
            _ => Err(USAGE.into()),
        }
    }

    // the ended sim kept for the next, if it was on these tables, else none
    fn kept_sim(&mut self, made_for: [usize; 4]) -> Option<SimBox> {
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
    // the side to move, if its seat is given, known to hold its rack (the rest
    // drawn on each iteration); on every core
    fn begin_sim(
        &mut self,
        opponent: sim::OpponentTiles<'_>,
        (plies, opponents_pass, seed): (Option<usize>, bool, u64),
        (part, parts): (u64, std::num::NonZeroU64),
    ) -> error::Returns<SimBox> {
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
                };
                let (vocab, klv) = (self.vocab()?, self.klv.clone());
                sim::Sim::new(
                    sim::SimRun {
                        game_config,
                        vocab: &vocab,
                        klv: &klv,
                        threads: self.threads,
                        policy,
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
    pub(super) fn sim_started(&mut self) -> error::Returns<&mut ShellSim> {
        let plies = Some(move_picker::DEFAULT_NUM_SIM_PLIES);
        self.sim_started_with((plies, self.position_seed()), move_picker::SIMMER_FIELD)
    }

    // sim_started, its rollouts playing plies after a candidate (none: to the
    // game's end), drawn from seed, its field the best max_gen moves
    pub(super) fn sim_started_with(
        &mut self,
        (plies, seed): (Option<usize>, u64),
        max_gen: usize,
    ) -> error::Returns<&mut ShellSim> {
        if self.sim.is_none() {
            if self.final_scores.is_some() {
                return Err("the game is over".into());
            }
            if self.game.is_none() {
                return Err("no game: new first".into());
            }
            let (kept, packed) = self.sim_leaves(false)?;
            let next = (usize::from(self.state.turn) + 1) % self.seats.len();
            let inferred = (packed.into_iter())
                .find(|held| usize::from(held.seat) == next)
                .map(|held| (held.leaves, held.racks));
            let opponent = sim::OpponentTiles {
                known: &[],
                kept,
                inferred,
            };
            let rolled = (plies, false, seed);
            let mut made = self.begin_sim(opponent, rolled, (0, std::num::NonZeroU64::MIN))?;
            let (vocab, klv) = (self.vocab()?, self.klv.clone());
            let mut field = (self.sim_generator.take())
                .unwrap_or_else(|| movegen::KurniaMoveGenerator::new(&self.game_config));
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
                for valued in &field.plays {
                    let equity = f64::from(valued.equity.raw()) / f64::from(equity::SCALE);
                    let held = (&valued.play, false, equity);
                    made.change_at(sim::SimChange::Add, None, None, held);
                }
            }
            self.sim_generator = Some(field);
            made_field?;
            self.sim = Some(ShellSim {
                sim: made,
                budget: true,
                pruning: None,
            });
        }
        Ok(self.sim.as_mut().ok_or("no sim: sim first")?)
    }

    pub(super) fn sim_mut(&mut self) -> error::Returns<&mut ShellSim> {
        Ok(self.sim.as_mut().ok_or("no sim: sim first")?)
    }

    // the sim ended, kept for the next on the same tables
    pub(super) fn end_sim(&mut self) {
        if let Some(ended) = self.sim.take() {
            self.sim_kept = Some((self.sim_made_for, ended.sim));
        }
    }

    // what the opponent holds, as told, as a sim takes it (OpponentTiles,
    // which borrows the tiles known): the tiles known, the leaves kept, and
    // the inference job's inference
    fn opponent_told(&self, told: Told) -> error::Returns<Opponent> {
        let inferred = match told.inferred {
            Some(n) => {
                let made = self.inference_of_job(n)?;
                Some((made.leaves, made.racks))
            }
            None => None,
        };
        Ok((
            told.known.unwrap_or_default(),
            told.kept.unwrap_or_default(),
            inferred,
        ))
    }

    // sim new: a sim of the position shown with no candidates, its rollouts
    // playing plies N after a candidate (end: to the game's end; the move
    // picker's count if not given), drawn from seed SEED (a random one, said,
    // if not given), as part K of N (1 of 1 if not given), with the opponents
    // passing in them if pass is given, and the opponent holding what is told
    // (with nothing told, a whole rack drawn from the tiles unseen); pruned by
    // none until sim prune
    pub(super) fn sim_new(&mut self, mut args: &[String]) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let mut plies = Some(move_picker::DEFAULT_NUM_SIM_PLIES);
        let mut seed = None;
        let mut part = (0, std::num::NonZeroU64::MIN);
        let mut opponents_pass = false;
        let mut told = crate::shell_session::commands::Told::empty();
        while !args.is_empty() {
            let taken = match args {
                [word, n, ..] if word == "plies" => {
                    plies = match n.as_str() {
                        "end" => None,
                        n => Some(n.parse::<usize>().map_err(|_| NEW)?),
                    };
                    2
                }
                [word, s, ..] if word == "seed" => {
                    seed = Some(s.parse::<u64>().map_err(|_| NEW)?);
                    2
                }
                [word, k, n, ..] if word == "part" => {
                    let n = n.parse::<std::num::NonZeroU64>().map_err(|_| NEW)?;
                    let k = k.parse::<u64>().map_err(|_| NEW)?;
                    if k == 0 || k > n.get() {
                        return Err("sim new part K N, K from 1 to N".into());
                    }
                    part = (k - 1, n);
                    3
                }
                [word, ..] if word == "pass" => {
                    opponents_pass = true;
                    1
                }
                _ => told_words(args, &mut told)?,
            };
            if taken == 0 {
                return Err(NEW.into());
            }
            args = &args[taken..];
        }
        let told = self.read_told(&told)?;
        let seed = match seed {
            Some(seed) => seed,
            None => {
                let seed = GameRng::try_from_rng(&mut rand::rngs::SysRng)?.next_u64();
                writeln!(self.out(), "sim new: seed {seed}")?;
                seed
            }
        };
        let (known, kept, inferred) = self.opponent_told(told)?;
        let opponent = sim::OpponentTiles {
            known: &known,
            kept,
            inferred,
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
    pub(super) fn sim_held(&mut self, args: &[String]) -> error::Returns<sim::HeldPlay> {
        let (play, withdrawn) = self.read_sim_play(args)?;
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
    pub(super) fn sim_change(&mut self, verb: &str, args: &[String]) -> error::Returns<()> {
        if matches!(verb, "add" | "pin") {
            self.sim_started()?;
        }
        let held = self.sim_held(args)?;
        let sim = &mut self.sim_mut()?.sim;
        let was = sim
            .candidates()
            .find(|c| held.is(c))
            .map(|c| c.state.name());
        let out = matches!(was, Some("paused" | "pruned"));
        let (change, then) = match verb {
            "add" if out => (sim::SimChange::Resume, None),
            "add" => (sim::SimChange::Add, None),
            "pin" if out => (sim::SimChange::Resume, Some(sim::SimChange::Pin)),
            "pin" => (sim::SimChange::Pin, None),
            "unpin" => (sim::SimChange::Unpin, None),
            // one held out already, or absent, is only unpinned
            "drop" => match was {
                Some("running") => (sim::SimChange::Pause, Some(sim::SimChange::Unpin)),
                _ => (sim::SimChange::Unpin, None),
            },
            "remove" => (sim::SimChange::Remove, None),
            "resume" => (sim::SimChange::Resume, None),
            _ => (sim::SimChange::Pause, None),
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
    fn sim_run(&mut self, iterations: u64) -> error::Returns<()> {
        if self.sim.is_none() {
            self.sim_started()?;
        }
        let t0 = std::time::Instant::now();
        let (quiet, pause, memory) = (self.quiet, self.pause, self.sim_memory.clone());
        let (how_far, printer) = (self.how_far.clone(), self.printer.clone());
        let shell_sim = self.sim_mut()?;
        let prune = match (&shell_sim.pruning, shell_sim.budget) {
            (Some(pruning), _) => move_picker::Prune::Every(pruning),
            (None, true) => move_picker::Prune::Budget,
            (None, false) => move_picker::Prune::Off,
        };
        let mut ticked = 0;
        let mut look = |done: u64, left: usize| -> error::Returns<()> {
            use std::fmt::Write as _;
            let secs = t0.elapsed().as_secs();
            if !quiet && secs > ticked {
                ticked = secs;
                let line = format!(
                    "sim: {done} of {iterations} more iterations, {left} left in, {secs} s\n"
                );
                say_on(printer.as_ref(), line)?;
            }
            let mut how_far = how_far.lock().map_err(|_| "a job failed")?;
            how_far.clear();
            write!(how_far, "{done} of {iterations} iterations, {left} left in")?;
            Ok(())
        };
        let stop = || pause.load(std::sync::atomic::Ordering::SeqCst);
        let stepped =
            (shell_sim.sim).step::<false>((iterations, prune, memory), stop, &mut look)?;
        self.sim_left = iterations - stepped;
        if self.said_on_stop() {
            let found = self.sim_found(iterations, stepped, t0)?;
            write!(self.out(), "{found}")?;
        }
        Ok(())
    }

    // what a sim run found, since t0: how many more iterations it ran (of how
    // many, if it stopped short), in what time, and its best candidate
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
                "sim: {stepped} of {iterations} more iterations, {ms:.0} ms"
            )?;
        } else {
            write!(found, "sim: {iterations} more iterations, {ms:.0} ms")?;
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
        let best =
            (sim.candidates()).max_by(|a, b| a.objective.mean().total_cmp(&b.objective.mean()));
        if let Some(best) = best {
            let withdrawn = if best.challenged_off {
                " withdrawn"
            } else {
                ""
            };
            let text = best.play.fmt(&snapshot)?.to_string();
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
    fn sim_show(&mut self, n: usize, out: &mut impl Write) -> error::Returns<()> {
        let state = self.state.clone();
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let shell_sim = self.sim.as_mut().ok_or("no sim: sim first")?;
        writeln!(out, "{} iterations", shell_sim.sim.iterations())?;
        let plies = shell_sim.sim.listed_plies();
        let mut candidates = shell_sim.sim.candidates().collect::<Vec<_>>();
        candidates.sort_unstable_by(|a, b| (b.objective.mean()).total_cmp(&a.objective.mean()));
        self.listed_moves.clear();
        for (rank, c) in candidates.iter().take(n).enumerate() {
            let stat = |stats: &wolges::stats::Stats| {
                format!("{:.3} sd {:.3}", stats.mean(), stats.standard_deviation())
            };
            writeln!(
                out,
                "{:>3}. {}{} [{}{}] n {}: win% {}, equity {} (spread {}, leaves {}), objective {}, static {:.3}",
                rank + 1,
                coordinates::shown_text(c.play.fmt(&snapshot)?.to_string(), flipped, dim),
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
    fn sim_against(&mut self, args: &[String]) -> error::Returns<()> {
        let held = self.sim_held(args)?;
        let state = self.state.clone();
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        let mut out = self.out();
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let shell_sim = self.sim.as_mut().ok_or("no sim: sim first")?;
        let shown = |play: &movegen::Play| -> error::Returns<String> {
            let text = play.fmt(&snapshot)?.to_string();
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
            let stat = |stats: &wolges::stats::Stats| {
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

    // sim prune EVERY Z DECIDED: every EVERY iterations, each running
    // candidate behind the leader by Z standard errors is pruned, a chance to
    // win within DECIDED of 0 or 1 counting as decided, in place of the
    // budget's pruning; sim prune off, none
    fn sim_prune(&mut self, args: &[String]) -> error::Returns<()> {
        const USAGE: &str = "sim prune EVERY Z DECIDED | off";
        let pruning = match args {
            [off] if off == "off" => None,
            [every, z, decided] => Some(sim::Pruning {
                every: every.parse().map_err(|_| USAGE)?,
                z: z.parse().map_err(|_| USAGE)?,
                decided: decided.parse().map_err(|_| USAGE)?,
            }),
            _ => return Err(USAGE.into()),
        };
        let shell_sim = self.sim_mut()?;
        shell_sim.pruning = pruning;
        shell_sim.budget = false;
        Ok(())
    }

    // sim z ALPHA: the z at the sim's iterations so far that keeps within
    // ALPHA the chance of ever pruning the best candidate
    fn sim_z(&mut self, args: &[String]) -> error::Returns<()> {
        let [alpha] = args else {
            return Err("sim z ALPHA".into());
        };
        let alpha = alpha.parse::<f64>().map_err(|_| "sim z ALPHA")?;
        let iterations = self.sim_mut()?.sim.iterations();
        let z = move_picker::stitched_z(iterations, alpha);
        writeln!(self.out(), "z {z:.6} at {iterations} iterations")?;
        Ok(())
    }

    // sim set plies N|end, or what the opponent holds, as sim new takes it,
    // the results so far kept
    fn sim_set(&mut self, args: &[String]) -> error::Returns<()> {
        let game_config = &self.game_config.clone();
        match args {
            [word, n] if word == "plies" => {
                let plies = match n.as_str() {
                    "end" => None,
                    n => Some(n.parse::<usize>().map_err(|_| "sim set plies N|end")?),
                };
                self.sim_mut()?.sim.set(game_config, Some(plies), None)
            }
            _ => {
                let mut told = crate::shell_session::commands::Told::empty();
                let mut rest = args;
                while !rest.is_empty() {
                    let taken = told_words(rest, &mut told)?;
                    if taken == 0 {
                        return Err(format!("sim set plies N|end, or sim set {TOLD}").into());
                    }
                    rest = &rest[taken..];
                }
                let told = self.read_told(&told)?;
                let (known, kept, inferred) = self.opponent_told(told)?;
                let opponent = sim::OpponentTiles {
                    known: &known,
                    kept,
                    inferred,
                };
                self.sim_mut()?.sim.set(game_config, None, Some(opponent))
            }
        }
    }
}

// an option at the start of words telling what is known of the opponent's
// rack, as sim new and sim set take it, read into told: known TILES, inferred
// N (the inference job N holds), or kept LEAVE WEIGHT ..., whose pairs run to
// the end of the line; how many words it took, none where words start with no
// such option. Each is told once
fn told_words(words: &[String], told: &mut commands::Told) -> error::Returns<usize> {
    match words {
        [known, tiles, ..] if known == "known" && told.known.is_none() => {
            told.known = Some(tiles.clone());
            Ok(2)
        }
        [inferred, n, ..] if inferred == "inferred" && told.inferred.is_none() => {
            told.inferred = Some(n.parse::<usize>().map_err(|_| TOLD)?);
            Ok(2)
        }
        [kept, pairs @ ..] if kept == "kept" && told.kept.is_none() => {
            if pairs.is_empty() {
                return Err(TOLD.into());
            }
            told.kept = Some(pairs.to_vec());
            Ok(words.len())
        }
        _ => Ok(0),
    }
}
