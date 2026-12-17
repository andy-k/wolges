// Copyright (C) 2020-2026 Andy Kurnia.

// what the SIU engine (siu) asks of a session: a position set from a CGP line
// and the moves after it, and a search of it, each line the search says in the
// protocol's words; its moves written as CGP's last move is written. An error
// is the protocol's: its code, a space, and what went wrong

use super::{
    ChallengeRule, GameRng, Session, commands, pre_endgame_progress, rollouts::ShellSim, same_move,
};
use rand::SeedableRng as _;
use std::sync::atomic::Ordering::SeqCst;
use wolges::{cgp, endgame, equity, error, game_state, move_filter, move_picker, movegen, stats};

// how a search is asked for: its mode and its parameters, as go gives them
#[derive(Clone, PartialEq)]
pub enum Mode {
    Gen,
    Sim,
    Infer,
    Endgame,
    Peg,
    Auto,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Gen => "gen",
            Mode::Sim => "sim",
            Mode::Infer => "infer",
            Mode::Endgame => "endgame",
            Mode::Peg => "peg",
            Mode::Auto => "auto",
        }
    }
}

// a go: its mode, the moves it is to analyze alone (only) and besides its own
// (also), and its limits and choices; the parameters known and not honored,
// each said as ignored
pub struct Go {
    pub mode: Mode,
    pub only: Vec<String>,
    pub also: Vec<String>,
    pub depth: Option<usize>,
    pub iterations: Option<u64>,
    pub candidates: Option<usize>,
    pub top: Option<usize>,
    pub movetime: Option<u64>,
    pub seed: Option<u64>,
    pub threads: Option<usize>,
    pub ignored: Vec<String>,
}

// a protocol error: its code and what went wrong
type Said<T> = Result<T, String>;

fn said(code: &str) -> impl Fn(error::BoxAnyError) -> String + '_ {
    move |e| format!("{code} {e}")
}

impl Go {
    // a go's words after go: a mode (auto if none), then parameters, each with
    // its value; a move list runs to the next parameter
    pub fn read(words: &[&str]) -> Said<Self> {
        let mut words = words;
        let mode = match words.first().copied() {
            Some("gen") => Mode::Gen,
            Some("sim") => Mode::Sim,
            Some("infer") => Mode::Infer,
            Some("endgame") => Mode::Endgame,
            Some("peg") => Mode::Peg,
            Some("auto") => Mode::Auto,
            _ => Mode::Auto,
        };
        let mode = mode.clone();
        if words
            .first()
            .is_some_and(|word| *word == mode.clone().name())
        {
            words = &words[1..];
        }
        let mut go = Self {
            mode,
            only: Vec::new(),
            also: Vec::new(),
            depth: None,
            iterations: None,
            candidates: None,
            top: None,
            movetime: None,
            seed: None,
            threads: None,
            ignored: Vec::new(),
        };
        const LISTS: &[&str] = &["only", "also"];
        const NUMBERS: &[&str] = &[
            "depth",
            "iterations",
            "candidates",
            "top",
            "movetime",
            "seed",
            "threads",
            "stopcondition",
        ];
        const FLAGS: &[&str] = &["firstwin", "useinference"];
        let known = |word: &str| {
            [LISTS, NUMBERS, FLAGS]
                .iter()
                .any(|kind| kind.contains(&word))
        };
        while let Some((&word, rest)) = words.split_first() {
            words = rest;
            if LISTS.contains(&word) {
                let n = words
                    .iter()
                    .position(|word| known(word))
                    .unwrap_or(words.len());
                let moves = words[..n].iter().map(|word| word.to_string());
                match word {
                    "only" => go.only.extend(moves),
                    _ => go.also.extend(moves),
                }
                words = &words[n..];
            } else if NUMBERS.contains(&word) {
                let Some((value, rest)) = words.split_first() else {
                    return Err(format!("bad-go {word}"));
                };
                words = rest;
                let bad = |_| format!("bad-go {word} {value}");
                match word {
                    "depth" => go.depth = Some(value.parse().map_err(bad)?),
                    "iterations" => go.iterations = Some(value.parse().map_err(bad)?),
                    "candidates" => go.candidates = Some(value.parse().map_err(bad)?),
                    "top" => go.top = Some(value.parse().map_err(bad)?),
                    "movetime" => go.movetime = Some(value.parse().map_err(bad)?),
                    "seed" => go.seed = Some(value.parse().map_err(bad)?),
                    "threads" => go.threads = Some(value.parse().map_err(bad)?),
                    _ => {
                        value
                            .parse::<f64>()
                            .map_err(|_| format!("bad-go {word} {value}"))?;
                        go.ignored.push(word.to_string());
                    }
                }
            } else if word == "firstwin" {
                go.ignored.push(word.to_string());
            } else if word == "useinference" {
                // a sim reads the inference of the last move always
            } else {
                return Err(format!("bad-go {word}"));
            }
        }
        Ok(go)
    }
}

// a candidate of a sim as said: its move, its chance to win and its equity
// with their standard errors, its rollouts, whether it was pruned and whether
// it is pinned, and each ply's score, its spread, its share of whole racks
// played, and its rollouts
struct SimRow {
    play: movegen::Play,
    win: (f64, f64),
    equity: (f64, f64),
    iterations: f64,
    pruned: bool,
    pinned: bool,
    plies: Vec<(f64, f64, f64, f64)>,
}

// a statistic's mean and the standard error of that mean
fn mean_and_error(stats: &stats::Stats) -> (f64, f64) {
    let count = stats.count();
    let error = match count > 0.0 {
        true => stats.standard_deviation() / count.sqrt(),
        false => 0.0,
    };
    (stats.mean(), error)
}

impl Session {
    // a lexicon held already, by a name, in place of a file read (for tests)
    #[cfg(test)]
    pub fn siu_use_kwg(
        &mut self,
        name: &str,
        kwg: std::sync::Arc<wolges::kwg::Kwg<wolges::kwg::Node24>>,
    ) -> error::Returns<()> {
        self.use_kwg(name, kwg)
    }

    // the challenge rule as the ChallengeRule option names it, if it does
    pub fn siu_challenge_rule(&self) -> Option<&'static str> {
        match self.challenge_rule {
            ChallengeRule::Double => Some("double"),
            ChallengeRule::Triple => Some("triple"),
            ChallengeRule::Bonus { points: 0, .. } => Some("single"),
            ChallengeRule::Bonus {
                points: 5,
                per_word: true,
            } => Some("five_point"),
            ChallengeRule::Bonus {
                points: 10,
                per_word: true,
            } => Some("ten_point"),
            ChallengeRule::Bonus { .. } | ChallengeRule::Minus { .. } => None,
        }
    }

    // what a sim, an inference, and a pre-endgame run on from here on: at
    // least one thread, and past the most the Threads option takes (the cores
    // available), the most
    pub fn siu_threads(&mut self, threads: usize) {
        let threads = threads.clamp(1, wolges::parallelism::available().max(1));
        if threads != self.threads {
            self.threads = threads;
            self.end_sim();
            self.sim_kept = None;
        }
    }

    // the position a CGP line says, then each move after it, a rack. alone
    // last the side to move's rack: the session's log begun again, and no
    // board shown (it would go to standard output, the protocol's)
    pub fn siu_position(&mut self, line: &str, moves: &[&str]) -> Said<()> {
        self.log.clear();
        self.printing = false;
        self.cgp_load(line).map_err(said("bad-position"))?;
        for (at, &word) in moves.iter().enumerate() {
            if let Some(tiles) = word.strip_prefix("rack.") {
                if at + 1 != moves.len() {
                    return Err(format!("bad-move {word} (a rack. comes last)"));
                }
                let rack = if tiles.is_empty() { "-" } else { tiles };
                self.run_line(&format!("rack {rack}"))
                    .map_err(|e| format!("bad-move {word} {e}"))?;
                continue;
            }
            self.siu_play(word)
                .map_err(|e| format!("bad-move {word} {e}"))?;
        }
        Ok(())
    }

    // a move after the position, as the moves list gives it: its mover's rack
    // set first if given, a challenge's points to its player after it
    fn siu_play(&mut self, word: &str) -> error::Returns<()> {
        let game_config = &self.game_config.clone();
        let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
        let (read, rest) = cgp::Move::read(word, alphabet, dim)?;
        let mut fields = rest.unwrap_or_default().split('.');
        if let Some(rack) = fields.next().filter(|rack| !rack.is_empty()) {
            self.run_line(&format!("rack {rack}"))?;
        }
        let (lines, withdrawn) = self.siu_lines(&read)?;
        for line in lines {
            self.run_file_line(&line)?;
        }
        if withdrawn {
            self.run_line("withdraw")?;
        }
        if let Some(points) = fields.next().filter(|points| !points.is_empty()) {
            let points = points.parse::<i32>()?;
            if points != 0 {
                self.run_line(&format!("bonus {points}"))?;
            }
        }
        Ok(())
    }

    // a move as play takes it, and whether it is a phony taken back
    fn siu_lines(&self, read: &cgp::Move) -> error::Returns<(Vec<String>, bool)> {
        let alphabet = self.game_config.alphabet();
        let dim = self.game_config.board_layout().dim();
        let place = |place: &cgp::Place| -> error::Returns<String> {
            if !place.fits(dim, &self.state.board_tiles) {
                return Err(
                    "its tiles played through go in parentheses, the rest on empty squares".into(),
                );
            }
            let mut text = String::new();
            place.write(alphabet, &mut text)?;
            Ok(format!("play {}", text.replacen('.', " ", 1)))
        };
        Ok(match read {
            cgp::Move::Place(placed) => (vec![place(placed)?], false),
            cgp::Move::Phony(placed) => (vec![place(placed)?], true),
            cgp::Move::Exchange(tiles) => (
                vec![format!("play exch {}", alphabet.fmt_rack(tiles))],
                false,
            ),
            cgp::Move::Hidden(n) => (vec![format!("play exch {n}")], false),
            cgp::Move::Pass => (vec!["play pass".to_string()], false),
        })
    }

    // a move to analyze, read against the position shown: a placement, an
    // exchange, or a pass
    fn siu_read_play(&mut self, word: &str) -> Said<movegen::Play> {
        let game_config = &self.game_config.clone();
        let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
        let bad = |e: error::BoxAnyError| format!("bad-move {word} {e}");
        let (read, rest) = cgp::Move::read(word, alphabet, dim).map_err(bad)?;
        let (lines, withdrawn) = self.siu_lines(&read).map_err(bad)?;
        if withdrawn || rest.is_some() || matches!(read, cgp::Move::Hidden(_)) {
            return Err(format!("bad-move {word} (not a move to analyze)"));
        }
        let args = (lines[0].split_whitespace().skip(1))
            .map(String::from)
            .collect::<Vec<_>>();
        self.read_play(&args).map_err(bad)
    }

    // a play of the position shown, as a move writes it
    fn siu_move(&self, play: &movegen::Play) -> Said<String> {
        siu_move_on(&self.game_config, &self.state.board_tiles, play)
    }

    // a search of the position set, its lines said as it goes: the provenance
    // (the engine; the leaves named as given; the chance to win as wolges, as
    // it computes it itself, with no win% table; and the lexicon the search
    // uses, its file's name, CSW24 for CSW24.kwg), then the best move found
    // (none for an inference)
    pub fn siu_go(
        &mut self,
        go: &Go,
        leaves: &str,
        say: &mut dyn FnMut(String),
    ) -> Said<Option<String>> {
        if self.game.is_none() {
            return Err("no-position".to_string());
        }
        let lexicon = (self.lexicon_name()).ok_or_else(|| "data-not-found lexicon".to_string())?;
        say(format!(
            "info string provenance engine=wolges/{} leaves={leaves} winpct=wolges lexicon={lexicon}",
            wolges::VERSION.replace(' ', "-"),
        ));
        let t0 = std::time::Instant::now();
        let deadline = go
            .movetime
            .map(|ms| t0 + std::time::Duration::from_millis(ms));
        for ignored in &go.ignored {
            say(format!("info string ignored {ignored}"));
        }
        let threads = self.threads;
        if let Some(n) = go.threads {
            self.siu_threads(n);
        }
        let mode = match go.mode.clone() {
            Mode::Auto => {
                let mode = match self.endgame_state().bag.is_empty() {
                    true => Mode::Endgame,
                    false => Mode::Sim,
                };
                say(format!("info string mode {}", mode.clone().name()));
                mode
            }
            mode => mode,
        };
        let found = match mode {
            Mode::Gen => self.siu_gen(go, say),
            Mode::Sim => self.siu_sim(go, (t0, deadline), say),
            Mode::Infer => self.siu_infer(go, say),
            Mode::Endgame | Mode::Peg => self.siu_endgame(go, mode, (t0, deadline), say),
            Mode::Auto => Ok(None),
        };
        self.siu_threads(threads);
        found
    }

    // the best moves by equity, top of them (the best alone if not given, as
    // the SIU spec's go top says: 1 for gen), or the moves given alone,
    // ranked; each move given also said
    fn siu_gen(&mut self, go: &Go, say: &mut dyn FnMut(String)) -> Said<Option<String>> {
        let mut rows = Vec::<(movegen::Play, f64)>::new();
        if go.only.is_empty() {
            let vocab = &self.vocab().map_err(said("data-not-found"))?;
            let board_snapshot = &movegen::BoardSnapshot::new(
                &self.state.board_tiles,
                &self.game_config,
                vocab,
                &self.klv,
            );
            self.move_generator
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot,
                    rack: &self.state.current_player().rack,
                    max_gen: go.top.unwrap_or(1),
                    num_exchanges_by_this_player: self.state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .map_err(said("bad-position"))?;
            let plays = self.move_generator.plays.iter();
            rows.extend(plays.map(|valued| (valued.play.clone(), valued.equity.as_f64())));
        }
        for word in go.only.iter().chain(&go.also) {
            let play = self.siu_read_play(word)?;
            if !rows.iter().any(|(had, _)| same_move(had, &play)) {
                let equity = self.siu_equity(&play)?;
                rows.push((play, equity));
            }
        }
        if !go.only.is_empty() {
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        let rack = self.state.current_player().rack.clone();
        for (play, equity) in &rows {
            let (leave, score) = super::leave_and_score(&rack, play);
            say(format!(
                "info gen move {} score {} eq {equity:.3} leave {}",
                self.siu_move(play)?,
                score.descaled().raw(),
                self.siu_tiles(&leave),
            ));
        }
        rows.first()
            .map(|(play, _)| self.siu_move(play))
            .transpose()
    }

    // a play's equity, its leave valued as the generator values it
    fn siu_equity(&mut self, play: &movegen::Play) -> Said<f64> {
        let vocab = self.vocab().map_err(said("data-not-found"))?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &vocab,
            &self.klv,
        );
        let score = match play {
            movegen::Play::Place { score, .. } => *score,
            movegen::Play::Exchange { .. } => equity::Equity::ZERO,
        };
        let equity = self
            .play_scorer
            .compute_equity(
                board_snapshot,
                &self.state,
                play,
                move_filter::LEAVE_SCALE_DENOM,
                score.raw(),
            )
            .map_err(said("bad-move"))?;
        Ok(equity::Equity::new(equity).as_f64())
    }

    // tiles as a leave is said: - for none
    fn siu_tiles(&self, tiles: &[u8]) -> String {
        match tiles {
            [] => "-".to_string(),
            tiles => self.game_config.alphabet().fmt_rack(tiles).to_string(),
        }
    }

    // a sim of the position shown: of the move picker's field (candidates
    // moves, if given) and the moves given besides, pinned, or of the moves
    // given alone; its rollouts depth plies deep, drawn from the seed given
    // (else the position's own), run until its iterations, its time, a stop,
    // or a budget that leaves one candidate; a report, of the best top
    // candidates and those given besides, after each step that ends a second
    // or more after the last report
    fn siu_sim(
        &mut self,
        go: &Go,
        (t0, deadline): (std::time::Instant, Option<std::time::Instant>),
        say: &mut dyn FnMut(String),
    ) -> Said<Option<String>> {
        if self.final_scores.is_some() {
            return Err("bad-position the game is over".to_string());
        }
        let plies = go.depth.unwrap_or(move_picker::DEFAULT_NUM_SIM_PLIES);
        let seed = go.seed.unwrap_or_else(|| self.position_seed());
        self.end_sim();
        // a move given, checked, as sim add takes it
        let to_add = |session: &mut Self, word: &str| -> Said<commands::Held> {
            session.siu_read_play(word)?;
            let game_config = &session.game_config.clone();
            let (alphabet, dim) = (game_config.alphabet(), game_config.board_layout().dim());
            let (read, _) = cgp::Move::read(word, alphabet, dim).map_err(said("bad-move"))?;
            let (lines, _) = session.siu_lines(&read).map_err(said("bad-move"))?;
            let play = lines[0].split_whitespace().skip(1).map(String::from);
            Ok(commands::Held {
                play: play.collect(),
                bonus: None,
                withdraw: false,
            })
        };
        // a move given, pinned
        let pin = |session: &mut Self, word: &str| -> Said<()> {
            let held = to_add(session, word)?;
            let pin = commands::Sim::Pin(held.clone());
            session.sim_change(&pin, &held).map_err(said("bad-move"))
        };
        if go.only.is_empty() {
            let field = go.candidates.unwrap_or(move_picker::SIMMER_FIELD);
            self.sim_started_with((Some(plies), seed), field)
                .map_err(said("bad-position"))?;
            for word in &go.also {
                pin(self, word)?;
            }
        } else {
            let new = commands::SimNew {
                plies: Some(commands::Plies::Plies(plies)),
                seed: Some(seed),
                part: None,
                pass: false,
                told: crate::shell_session::commands::Told::empty(),
            };
            self.sim_new(&new).map_err(said("bad-position"))?;
            for word in go.only.iter().chain(&go.also) {
                pin(self, word)?;
            }
        }
        let top = go.top.unwrap_or(usize::MAX);
        let limit = go.iterations.unwrap_or(u64::MAX);
        let (mut done, mut chunk, mut said_at) = (0u64, 1u64, t0);
        // the SIU spec's info progress, about once a second
        let report_every = std::time::Duration::from_secs(1);
        let reason = loop {
            if self.pause.load(SeqCst) {
                break "stop";
            }
            if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                break "movetime";
            }
            if done >= limit {
                break "iterations";
            }
            let asked = chunk.min(limit - done);
            let stepped = self.siu_sim_step(asked)?;
            done += stepped;
            if stepped < asked {
                break if self.pause.load(SeqCst) {
                    "stop"
                } else {
                    "budget"
                };
            }
            // a report once a step ends a second or more after the last (the
            // SIU spec's info progress, about once a second): the steps double
            // while one ends sooner, so a report may come later than a second
            // after the last, by as long as a step takes
            if said_at.elapsed() < report_every {
                chunk = chunk.saturating_mul(2);
            }
            if said_at.elapsed() >= report_every {
                said_at = std::time::Instant::now();
                let rows = self.siu_sim_rows()?;
                let rollouts = rows.iter().map(|row| row.iterations).sum::<f64>();
                let ms = t0.elapsed().as_millis();
                if let Some(best) = rows.first() {
                    say(format!(
                        "info progress time {ms} nodes {rollouts} nps {:.0} iters {} wp {:.3} eq {:.3} best {}",
                        rollouts / t0.elapsed().as_secs_f64().max(1e-9),
                        self.sim_iterations()?,
                        best.win.0 * 100.0,
                        best.equity.0,
                        self.siu_move(&best.play)?,
                    ));
                }
                self.siu_sim_lines(&rows, top, say)?;
            }
        };
        let rows = self.siu_sim_rows()?;
        let rollouts = rows.iter().map(|row| row.iterations).sum::<f64>();
        say(format!(
            "info sim status {reason} iters {} rollouts {rollouts} time {} threads {}",
            self.sim_iterations()?,
            t0.elapsed().as_millis(),
            self.threads,
        ));
        self.siu_sim_lines(&rows, top, say)?;
        rows.first().map(|row| self.siu_move(&row.play)).transpose()
    }

    // the sim run so many more iterations, until the pause flag is raised: how
    // many it ran
    fn siu_sim_step(&mut self, iterations: u64) -> Said<u64> {
        let (pause, memory) = (self.pause.clone(), self.sim_memory.clone());
        let shell_sim: &mut ShellSim = self.sim_mut().map_err(said("bad-position"))?;
        let prune = match (&shell_sim.pruning, shell_sim.budget) {
            (Some(pruning), _) => move_picker::Prune::Every(pruning),
            (None, true) => move_picker::Prune::Budget,
            (None, false) => move_picker::Prune::Off,
        };
        let stop = || pause.load(SeqCst);
        (shell_sim.sim)
            .step::<false>((iterations, prune, memory), stop, &mut |_, _| Ok(()))
            .map_err(said("bad-position"))
    }

    fn sim_iterations(&mut self) -> Said<u64> {
        Ok(self
            .sim_mut()
            .map_err(said("bad-position"))?
            .sim
            .iterations())
    }

    // the sim's candidates, the leader first
    fn siu_sim_rows(&mut self) -> Said<Vec<SimRow>> {
        let shell_sim = self.sim_mut().map_err(said("bad-position"))?;
        let plies = shell_sim.sim.listed_plies();
        let mut rows = (shell_sim.sim.candidates())
            .map(|c| {
                let ply = |k: usize| {
                    let unreached = wolges::sim::SimPly::unreached();
                    let p = c.plies.get(k).unwrap_or(&unreached);
                    let score = &p.score;
                    (
                        score.mean(),
                        score.standard_deviation(),
                        p.bingo.mean(),
                        score.count(),
                    )
                };
                (
                    c.objective.mean(),
                    SimRow {
                        play: c.play.clone(),
                        win: mean_and_error(c.win),
                        equity: mean_and_error(c.equity),
                        iterations: c.equity.count(),
                        pruned: c.state.name() == "pruned",
                        pinned: c.pinned,
                        plies: (0..plies).map(ply).collect(),
                    },
                )
            })
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(rows.into_iter().map(|(_, row)| row).collect())
    }

    // the sim's lines: the best top candidates, and any pinned (given)
    fn siu_sim_lines(&self, rows: &[SimRow], top: usize, say: &mut dyn FnMut(String)) -> Said<()> {
        use std::fmt::Write as _;
        let rack = &self.state.current_player().rack;
        for (rank, row) in rows.iter().enumerate() {
            if rank >= top && !row.pinned {
                continue;
            }
            let (leave, score) = super::leave_and_score(rack, &row.play);
            let mut line = format!(
                "info sim move {} score {} leave {} wp {:.3} wpse {:.3} eq {:.3} eqse {:.3} iters {}",
                self.siu_move(&row.play)?,
                score.descaled().raw(),
                self.siu_tiles(&leave),
                row.win.0 * 100.0,
                row.win.1 * 100.0,
                row.equity.0,
                row.equity.1,
                row.iterations,
            );
            if row.pruned {
                line.push_str(" pruned 1");
            }
            for (k, &(mean, sd, bingo, count)) in (1..).zip(&row.plies) {
                write!(
                    line,
                    " ply{k}score {mean:.3} ply{k}sd {sd:.3} ply{k}bingo {:.3} ply{k}iters {count}",
                    bingo * 100.0
                )
                .ok();
            }
            say(line);
        }
        Ok(())
    }

    // the inference of the last mover's last move: how many leaves it holds,
    // and its top likeliest (every one if not given), each with its chance
    fn siu_infer(&mut self, go: &Go, say: &mut dyn FnMut(String)) -> Said<Option<String>> {
        let Some((_, made)) = self.inferred().map_err(said("cannot-infer"))? else {
            return Err("cannot-infer no move yet to infer".to_string());
        };
        let leaves = &made.leaves;
        say(format!("info infer leaves {}", leaves.len()));
        let mut at = Vec::new();
        made.likeliest(go.top.unwrap_or(usize::MAX), &mut at);
        for i in at {
            let leave = leaves.leave(i as usize);
            say(format!(
                "info infer leave {} prob {:.6}",
                self.siu_tiles(leave),
                leaves.weight(i as usize)
            ));
        }
        Ok(None)
    }

    // the endgame (with tiles in the bag, the pre-endgame) of the position
    // shown, searched within the time given until stopped
    fn siu_endgame(
        &mut self,
        go: &Go,
        mode: Mode,
        times: (std::time::Instant, Option<std::time::Instant>),
        say: &mut dyn FnMut(String),
    ) -> Said<Option<String>> {
        if self.final_scores.is_some() {
            return Err("bad-position the game is over".to_string());
        }
        let state = self.endgame_state();
        if state.players.len() != 2 {
            return Err("unsupported-mode two players only".to_string());
        }
        let empty = state.bag.is_empty();
        if empty != (mode == Mode::Endgame) {
            let other = if empty { Mode::Endgame } else { Mode::Peg };
            say(format!("info string mode {}", other.name()));
        }
        let mut only = Vec::new();
        for word in &go.only {
            only.push(self.siu_read_play(word)?);
        }
        if empty {
            for (asked, what) in [
                (go.top.is_some_and(|top| top > 1), "top"),
                (!go.also.is_empty(), "also"),
            ] {
                if asked {
                    say(format!("info string ignored {what}"));
                }
            }
            self.siu_solve(&state, only, go.depth, times, say)
        } else {
            for (asked, what) in [(go.depth.is_some(), "depth"), (!go.also.is_empty(), "also")] {
                if asked {
                    say(format!("info string ignored {what}"));
                }
            }
            self.siu_pre_endgame(&state, only, go.top, times, say)
        }
    }

    // the empty bag's endgame solved a pass at a time, each said as it ends,
    // until it is exact, a pass depth deep (if given) ends, its time runs out,
    // or it is stopped
    fn siu_solve(
        &mut self,
        state: &game_state::GameState,
        only: Vec<movegen::Play>,
        depth: Option<usize>,
        (t0, deadline): (std::time::Instant, Option<std::time::Instant>),
        say: &mut dyn FnMut(String),
    ) -> Said<Option<String>> {
        let mut roots = match only.is_empty() {
            true => None,
            false => Some(self.root_moves(state, &only).map_err(said("bad-move"))?),
        };
        let (pass_stop, pass_ended, pause) = (
            self.pass_stop.clone(),
            self.pass_ended.clone(),
            self.pause.clone(),
        );
        let by_pass = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(pass_stop.clone()),
        };
        let nodes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let seen = nodes.clone();
        let late = move || deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline);
        let watch = {
            let (pass_stop, pass_ended, pause) =
                (pass_stop.clone(), pass_ended.clone(), pause.clone());
            move |progress: &endgame::Progress| {
                seen.store(progress.nodes, SeqCst);
                if progress.value.is_some() {
                    pass_ended.store(true, SeqCst);
                    pass_stop.store(true, SeqCst);
                } else if pause.load(SeqCst) || late() {
                    pass_stop.store(true, SeqCst);
                }
                Ok(())
            }
        };
        let mut solver = self
            .take_endgame_solver::<true>(state, true)
            .map_err(said("bad-position"))?;
        let game_config = &self.game_config.clone();
        let mut best = None;
        // a pass's best line, said as it ends
        let mut say_line = |solved: &endgame::Solved, line: &[(equity::Equity, movegen::Play)]| {
            let mut moves = Vec::new();
            let mut after = state.clone();
            let mut rng = GameRng::seed_from_u64(0);
            for (_, play) in line {
                moves.push(siu_move_on(game_config, &after.board_tiles, play)?);
                after
                    .play(game_config, &mut rng, play)
                    .map_err(said("bad-position"))?;
                after.next_turn().map_err(said("bad-position"))?;
            }
            if let Some(first) = moves.first() {
                say(format!(
                    "info endgame depth {} move {first} spread {} exact {} nodes {} time {} line {}",
                    solved.depth,
                    solved
                        .value
                        .map_or_else(|| "-".to_string(), |value| value.to_string()),
                    u8::from(solved.exact),
                    nodes.load(SeqCst),
                    t0.elapsed().as_millis(),
                    moves.join(" "),
                ));
                best = Some(first.clone());
            }
            Ok::<(), String>(())
        };
        let solved = solver.listening(watch, |solver| -> error::Returns<endgame::Solved> {
            let mut finished = None;
            loop {
                pass_stop.store(false, SeqCst);
                pass_ended.store(false, SeqCst);
                let solved = match finished {
                    None => solver.solve_within(state.turn, &by_pass, &mut roots),
                    Some(finished) => {
                        solver.solve_within_after(state.turn, &by_pass, finished, &mut roots)
                    }
                }?;
                let mut line = Vec::new();
                solver.collect_pv(state.turn, &mut line, &mut roots)?;
                say_line(&solved, &line)?;
                if !pass_ended.load(SeqCst) {
                    return Ok(solved);
                }
                finished = solved.value.map(|value| (solved.depth, value));
                let deep = depth.is_some_and(|depth| solved.depth as usize >= depth);
                if solved.exact || pause.load(SeqCst) || late() || deep {
                    return Ok(solved);
                }
            }
        });
        self.keep_endgame_solver(solver)
            .map_err(said("bad-position"))?;
        let solved = solved.map_err(said("bad-position"))?;
        if best.is_none() && !solved.exact {
            return Err("bad-position the solve found no move".to_string());
        }
        Ok(best.or_else(|| Some("pass".to_string())))
    }

    // the pre-endgame of the position shown, its moves (only those given, if
    // any) valued over each way the unseen tiles may be drawn, each pass said
    // as it ends; then its top moves (every one if not given), best first
    fn siu_pre_endgame(
        &mut self,
        state: &game_state::GameState,
        only: Vec<movegen::Play>,
        top: Option<usize>,
        (t0, deadline): (std::time::Instant, Option<std::time::Instant>),
        say: &mut dyn FnMut(String),
    ) -> Said<Option<String>> {
        let other = 1 - usize::from(state.turn);
        let opponent_known = match self.racks_given[other] {
            true => self.state.players[other].rack.clone(),
            false => Vec::new(),
        };
        let (rack, bag_size, unknown) = self.pre_endgame_rack(state);
        let roots = match only.is_empty() {
            true => endgame::PegBagRoots::Every,
            false => {
                endgame::PegBagRoots::Only(self.root_moves(state, &only).map_err(said("bad-move"))?)
            }
        };
        let mut search = pre_endgame_progress(
            &self.game_config,
            (state, &rack, &opponent_known),
            (bag_size, unknown),
            (roots, &self.peg),
        )
        .map_err(said("bad-position"))?;
        let limits = endgame::Limits {
            time: deadline.map(|deadline| deadline.saturating_duration_since(t0)),
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        let mut solver = self
            .take_solver::<true>(true)
            .map_err(said("bad-position"))?;
        let (game_config, board) = (&self.game_config.clone(), state.board_tiles.clone());
        let threads = self.threads;
        let solved = solver.resume_peg_reporting(&mut search, &limits, threads, &[], |pass| {
            say(format!(
                "info peg depth {} moves {} time {} best {} winpct {:.4}",
                pass.depth,
                pass.moves,
                t0.elapsed().as_millis(),
                siu_move_on(game_config, &board, &pass.leader.play)?,
                pass.leader.win_pct * 100.0,
            ));
            Ok(())
        });
        self.keep_endgame_solver(solver)
            .map_err(said("bad-position"))?;
        let solved =
            (solved.map_err(said("bad-position"))?).map_err(|e| format!("unsupported-mode {e}"))?;
        // the orderings the search counted
        let deals = search.splits().1 as f64;
        let status = match (solved.exact, self.pause.load(SeqCst)) {
            (true, _) => "done",
            (false, true) => "stopped",
            (false, false) => "movetime",
        };
        say(format!(
            "info peg status {status} depth {} moves {} time {} orderings {deals}",
            solved.depth,
            solved.moves.len(),
            t0.elapsed().as_millis(),
        ));
        for row in search.answer_moves(0..top.unwrap_or(usize::MAX)) {
            let play = siu_move_on(game_config, &board, &row.play)?;
            match (row.cut, row.expected_margin) {
                (true, _) => say(format!("info peg move {play} cut 1")),
                (false, margin) => say(format!(
                    "info peg move {play} points {:.1} winpct {:.4}{}",
                    row.win_pct * deals,
                    row.win_pct * 100.0,
                    margin.map_or_else(String::new, |margin| format!(" spread {margin}")),
                )),
            }
        }
        solved
            .best_move
            .map(|play| siu_move_on(game_config, &board, &play))
            .transpose()
    }
}

// a play as a move writes it, on board (before it)
fn siu_move_on(
    game_config: &wolges::game_config::GameConfig,
    board: &[u8],
    play: &movegen::Play,
) -> Said<String> {
    let alphabet = game_config.alphabet();
    let mut text = String::new();
    match play {
        movegen::Play::Exchange { tiles } if tiles.is_empty() => text.push_str("pass"),
        movegen::Play::Exchange { tiles } => {
            cgp::Move::Exchange(tiles.to_vec())
                .write(alphabet, &mut text)
                .map_err(said("bad-move"))?;
        }
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } => {
            let dim = game_config.board_layout().dim();
            let place = cgp::Place::of_word(dim, board, (*down, *lane, *idx), word)
                .map_err(said("bad-move"))?;
            place.write(alphabet, &mut text).map_err(said("bad-move"))?;
        }
    }
    Ok(text)
}
