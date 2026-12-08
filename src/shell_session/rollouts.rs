// Copyright (C) 2020-2026 Andy Kurnia.

use super::opponent_rack::{TOLD, Told};
use super::{GameRng, Session};
use rand::{Rng as _, SeedableRng as _};
use std::io::Write;
use wolges::{equity, error, kwg, move_picker, movegen, parallelism, sim, simmer};

// a sim of the caller's plays alone (sim new), as sim::Sim runs one: the sim,
// and how its steps prune, if they do
pub(super) struct CallerSim {
    pub(super) sim: sim::Sim<'static, kwg::Node24, kwg::Node24>,
    pruning: Option<sim::Pruning>,
}

type Opponent = (
    Vec<u8>,
    Vec<(Vec<u8>, f64)>,
    Option<(
        std::sync::Arc<wolges::infer::PackedLeaves>,
        Option<std::sync::Arc<wolges::infer::ExchangeRacks>>,
    )>,
);

const NEW: &str = "sim new [plies N|end] [seed S] [part K N] [pass] [known TILES] [inferred N] [kept LEAVE WEIGHT ...]";

impl Session {
    // whether a sim command is one of the caller's sim (sim new and, while one
    // is the sim of this session, its commands)
    pub(super) fn is_caller_sim_command(&self, args: &[String]) -> bool {
        match args.first().map(String::as_str) {
            Some("new") => true,
            Some("endgame" | "emptying") => false,
            _ => self.caller.is_some(),
        }
    }

    // a sim command of the caller's sim
    pub(super) fn caller_sim_command(&mut self, args: &[String]) -> error::Returns<()> {
        match args.first().map(String::as_str) {
            Some("new") => self.caller_sim_new(&args[1..]),
            Some(n) if args.len() == 1 && n.parse::<u64>().is_ok() => {
                self.caller_sim_run(n.parse::<u64>()?)
            }
            Some(verb @ ("add" | "remove" | "pause" | "resume" | "drop" | "pin" | "unpin")) => {
                let change = match verb {
                    "add" => sim::SimChange::Add,
                    "remove" => sim::SimChange::Remove,
                    "resume" => sim::SimChange::Resume,
                    "pin" => sim::SimChange::Pin,
                    "unpin" => sim::SimChange::Unpin,
                    _ => sim::SimChange::Pause,
                };
                self.caller_sim_change(change, &args[1..])
            }
            Some("show") => {
                let n = match &args[1..] {
                    [] => usize::MAX,
                    [n] => n.parse::<usize>()?,
                    _ => return Err("sim show [N]".into()),
                };
                let mut out = self.out();
                self.caller_sim_show(n, &mut out)
            }
            Some("against") => self.caller_sim_against(&args[1..]),
            Some("prune") => self.caller_sim_prune(&args[1..]),
            Some("z") => self.caller_sim_z(&args[1..]),
            Some("set") => self.caller_sim_set(&args[1..]),
            Some("stop") if args.len() == 1 => {
                self.caller = None;
                Ok(())
            }
            _ => Err("with sim new's sim: sim ITERATIONS, sim add MOVE [bonus POINTS | withdraw], sim remove|pause|resume MOVE, sim pin|unpin MOVE, sim show [N], sim against MOVE, sim prune EVERY Z DECIDED | off, sim z ALPHA, sim set plies N|end, sim set known TILES | inferred N | kept LEAVE WEIGHT ..., or sim stop".into()),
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
    // picker's count if not given), drawn from seed S (a random one, said, if
    // not given), as part K of N (1 of 1 if not given), with the opponents
    // passing in them if pass is given, and the opponent holding what is told
    // (with nothing told, a whole rack drawn from the tiles unseen)
    fn caller_sim_new(&mut self, mut args: &[String]) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let mut plies = Some(move_picker::DEFAULT_NUM_SIM_PLIES);
        let mut seed = None;
        let mut part = (0, std::num::NonZeroU64::MIN);
        let mut opponents_pass = false;
        let mut told = Told::new();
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
                _ => self.read_told(args, &mut told)?,
            };
            if taken == 0 {
                return Err(NEW.into());
            }
            args = &args[taken..];
        }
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
        let state = &self.state;
        let scores = (state.players.iter())
            .map(|player| player.score)
            .collect::<Vec<equity::Equity>>();
        let policy = simmer::RolloutPolicy {
            positional: None,
            endgame_search: (self.sim_endgame.as_ref()).map(|search| simmer::EndgameSearch {
                plies: search.plies,
                most_in_bag: search.most_in_bag,
            }),
            emptying_search: (self.sim_emptying.as_ref()).map(|search| simmer::EmptyingSearch {
                moves: search.moves,
                plies: search.plies,
            }),
        };
        let (vocab, klv) = (self.vocab()?, self.klv.clone());
        let made = sim::Sim::new(
            sim::SimRun {
                game_config: self.game_config,
                vocab: &vocab,
                klv: &klv,
                threads: parallelism::available(),
                policy,
            },
            sim::SimParams {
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
                part: part.0,
                parts: part.1,
            },
        )?;
        self.end_sim();
        self.caller = Some(CallerSim {
            sim: made,
            pruning: None,
        });
        Ok(())
    }

    fn caller_sim(&mut self) -> error::Returns<&mut CallerSim> {
        Ok(self.caller.as_mut().ok_or("no sim: sim new first")?)
    }

    // a play as sim add takes it, held by the caller's sim
    fn caller_held(&mut self, args: &[String]) -> error::Returns<sim::HeldPlay> {
        let (play, withdrawn) = self.read_sim_play(args)?;
        let bonus = match (&play, withdrawn) {
            (movegen::Play::Place { score, .. }, false) => {
                let board = self.play_scorer.compute_score(
                    &movegen::BoardSnapshot::new(
                        &self.state.board_tiles,
                        self.game_config,
                        &self.walk_vocab()?,
                        &self.klv,
                    ),
                    &play,
                );
                (score.raw() - board) / equity::SCALE
            }
            _ => 0,
        };
        let (game_config, graphs, klv) = (self.game_config, self.walk_vocab()?, self.klv.clone());
        let caller = self.caller_sim()?;
        caller
            .sim
            .held(game_config, &graphs, &klv, (&play, bonus, withdrawn))
    }

    // a candidate added, removed (its rollouts forgotten), paused (held out,
    // its rollouts kept; sim drop too), resumed, pinned, or unpinned, said
    // with where it stood
    fn caller_sim_change(&mut self, change: sim::SimChange, args: &[String]) -> error::Returns<()> {
        let held = self.caller_held(args)?;
        let was = self.caller_sim()?.sim.change(change, &held);
        writeln!(self.out(), "it was {was}")?;
        Ok(())
    }

    // the sim stepped this many more iterations, or until the pause flag is
    // raised, pruning as set; then what it shows
    fn caller_sim_run(&mut self, iterations: u64) -> error::Returns<()> {
        let (pause, memory) = (self.pause, self.sim_memory.clone());
        let t0 = std::time::Instant::now();
        let caller = self.caller.as_mut().ok_or("no sim: sim new first")?;
        let prune =
            (caller.pruning.as_ref()).map_or(move_picker::Prune::Off, move_picker::Prune::Every);
        let stop = || pause.load(std::sync::atomic::Ordering::SeqCst);
        let stepped =
            caller
                .sim
                .step::<false>((iterations, prune, memory), stop, &mut |_, _| Ok(()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = self.out();
        writeln!(out, "sim: {stepped} more iterations, {ms:.0} ms")?;
        self.caller_sim_show(usize::MAX, &mut out)
    }

    // the candidates, the leader first by objective, n of them: each one's
    // state, its iterations, its chance to win, its equity, the equity's
    // spread and leaves parts, its objective (each a mean and a standard
    // deviation), its static equity, and each ply's score and share of whole
    // racks played
    fn caller_sim_show(&mut self, n: usize, out: &mut impl Write) -> error::Returns<()> {
        let state = self.state.clone();
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, self.game_config, &walk, &self.klv);
        let caller = self.caller.as_mut().ok_or("no sim: sim new first")?;
        writeln!(out, "{} iterations", caller.sim.iterations())?;
        let plies = caller.sim.listed_plies();
        let mut candidates = caller.sim.candidates().collect::<Vec<_>>();
        candidates.sort_unstable_by(|a, b| (b.objective.mean()).total_cmp(&a.objective.mean()));
        for (rank, c) in candidates.iter().take(n).enumerate() {
            let stat = |stats: &wolges::stats::Stats| {
                format!("{:.3} sd {:.3}", stats.mean(), stats.standard_deviation())
            };
            writeln!(
                out,
                "{:>3}. {}{} [{}{}] n {}: win% {}, equity {} (spread {}, leaves {}), objective {}, static {:.3}",
                rank + 1,
                c.play.fmt(&snapshot)?,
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
        }
        Ok(())
    }

    // each candidate less MOVE, on the iterations both ran: in the chance to
    // win, in equity, and in objective, each with its count, mean, and
    // standard deviation
    fn caller_sim_against(&mut self, args: &[String]) -> error::Returns<()> {
        let held = self.caller_held(args)?;
        let state = self.state.clone();
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, self.game_config, &walk, &self.klv);
        let mut out = self.out();
        let caller = self.caller.as_mut().ok_or("no sim: sim new first")?;
        let texts = (caller.sim.candidates())
            .map(|c| Ok((held.is(&c), c.play.fmt(&snapshot)?.to_string())))
            .collect::<error::Returns<Vec<_>>>()?;
        let other = (texts.iter().position(|(is, _)| *is)).ok_or("not a candidate")?;
        for (at, (_, text)) in texts.iter().enumerate().filter(|&(at, _)| at != other) {
            let Some(against) = caller.sim.against(at, other) else {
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
    // win within DECIDED of 0 or 1 counting as decided; sim prune off, none
    fn caller_sim_prune(&mut self, args: &[String]) -> error::Returns<()> {
        const USAGE: &str = "sim prune EVERY Z DECIDED, or sim prune off";
        let pruning = match args {
            [off] if off == "off" => None,
            [every, z, decided] => Some(sim::Pruning {
                every: every.parse().map_err(|_| USAGE)?,
                z: z.parse().map_err(|_| USAGE)?,
                decided: decided.parse().map_err(|_| USAGE)?,
            }),
            _ => return Err(USAGE.into()),
        };
        self.caller_sim()?.pruning = pruning;
        Ok(())
    }

    // sim z ALPHA: the z at the sim's iterations so far that keeps within
    // ALPHA the chance of ever pruning the best candidate
    fn caller_sim_z(&mut self, args: &[String]) -> error::Returns<()> {
        let [alpha] = args else {
            return Err("sim z ALPHA".into());
        };
        let alpha = alpha.parse::<f64>().map_err(|_| "sim z ALPHA")?;
        let iterations = self.caller_sim()?.sim.iterations();
        let z = move_picker::stitched_z(iterations, alpha);
        writeln!(self.out(), "z {z:.6} at {iterations} iterations")?;
        Ok(())
    }

    // sim set plies N|end, or what the opponent holds, as sim new takes it,
    // the results so far kept
    fn caller_sim_set(&mut self, args: &[String]) -> error::Returns<()> {
        let game_config = self.game_config;
        match args {
            [word, n] if word == "plies" => {
                let plies = match n.as_str() {
                    "end" => None,
                    n => Some(n.parse::<usize>().map_err(|_| "sim set plies N|end")?),
                };
                self.caller_sim()?.sim.set(game_config, Some(plies), None)
            }
            _ => {
                let mut told = Told::new();
                let mut rest = args;
                while !rest.is_empty() {
                    let taken = self.read_told(rest, &mut told)?;
                    if taken == 0 {
                        return Err(format!("sim set plies N|end, or sim set {TOLD}").into());
                    }
                    rest = &rest[taken..];
                }
                let (known, kept, inferred) = self.opponent_told(told)?;
                let opponent = sim::OpponentTiles {
                    known: &known,
                    kept,
                    inferred,
                };
                self.caller_sim()?
                    .sim
                    .set(game_config, None, Some(opponent))
            }
        }
    }
}
