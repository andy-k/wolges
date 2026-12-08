// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::io::Write as _;
use wolges::glance::{
    BoardOpenness, Glance, OpennessScratch, board_after, exact_openness, glance_at,
};
use wolges::infer::{LnBinom, SpellTables};
use wolges::{
    census, equity, error, game_config, game_state, klv, kwg, move_filter, move_picker, movegen,
};

mod game_args;
mod leave_shared;
mod run_line;
use leave_shared::{
    GameRng, Streams, boxed_stdout_or_stderr, checked_rounded_millipoints, read_klv, read_kwg,
    seed_or_random, write_run_line,
};

#[derive(clap::Args)]
struct OpennessMoves {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    klv: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_DEFT_WINDOW as f64 / equity::SCALE as f64,
        help = "how many points of equity below the best a candidate may be"
    )]
    window: f64,
    #[arg(long, default_value_t = 5, help = "how many candidates a move at most")]
    candidates: usize,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct SimRecall {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(long, default_value_t = 100, help = "how many positions to decide")]
    positions: u64,
    #[arg(long, help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(long, default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS, help = "the decision's iterations")]
    iters: u64,
    #[arg(long, default_value_t = move_picker::SIMMER_FIELD.max_gen, help = "the decision's tile plays")]
    field: usize,
    #[arg(long, default_value_t = 10 * move_picker::DEFAULT_NUM_SIM_ITERS, help = "the reference's iterations")]
    reference_iters: u64,
    #[arg(long, default_value_t = 4 * move_picker::SIMMER_FIELD.max_gen, help = "the reference's tile plays")]
    reference_field: usize,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
}

enum Task {
    OpennessMoves(OpennessMoves),
    SimRecall(SimRecall),
}

// the tasks, as clap reads them
impl clap::FromArgMatches for Task {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        match matches.subcommand() {
            Some(("openness-moves", matches)) => Ok(Self::OpennessMoves(
                clap::FromArgMatches::from_arg_matches(matches)?,
            )),
            Some(("sim-recall", matches)) => Ok(Self::SimRecall(
                clap::FromArgMatches::from_arg_matches(matches)?,
            )),
            _ => Err(clap::Error::new(clap::error::ErrorKind::MissingSubcommand)),
        }
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl clap::Subcommand for Task {
    fn augment_subcommands(command: clap::Command) -> clap::Command {
        command
            .subcommand(
                <OpennessMoves as clap::Args>::augment_args(clap::Command::new("openness-moves"))
                    .about("play hasty games and weigh, at every move, the candidates near its best by how open each leaves the board for the opponent, exactly, and how well each glance at the board orders them"),
            )
            .subcommand(
                <SimRecall as clap::Args>::augment_args(clap::Command::new("sim-recall"))
                    .about("on the positions of hasty games, sim each with a bigger field and budget as the reference: how often its best was not among the decision's candidates, and how often it was but lost, with the reference best's static rank"),
            )
    }

    fn augment_subcommands_for_update(command: clap::Command) -> clap::Command {
        Self::augment_subcommands(command)
    }

    fn has_subcommand(name: &str) -> bool {
        matches!(name, "openness-moves" | "sim-recall")
    }
}

struct Cli {
    digest: run_line::DigestArgs,
    kbwg: bool,
    threads: Option<std::num::NonZeroUsize>,
    task: Task,
    game: game_args::GameArgs,
}

// the lab's command line, as clap reads it
impl clap::FromArgMatches for Cli {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self {
            digest: clap::FromArgMatches::from_arg_matches(matches)?,
            kbwg: matches.get_flag("kbwg"),
            threads: matches
                .get_one::<std::num::NonZeroUsize>("threads")
                .copied(),
            task: clap::FromArgMatches::from_arg_matches(matches)?,
            game: clap::FromArgMatches::from_arg_matches(matches)?,
        })
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl clap::CommandFactory for Cli {
    fn command() -> clap::Command {
        let command = clap::Command::new(env!("CARGO_PKG_NAME"))
            .about("research and fitting measurements")
            .version(wolges::VERSION);
        let command = <run_line::DigestArgs as clap::Args>::augment_args(command)
            .arg(
                clap::Arg::new("kbwg")
                    .long("kbwg")
                    .action(clap::ArgAction::SetTrue)
                    .help("the word graph is a kbwg"),
            )
            .arg(
                clap::Arg::new("threads")
                    .long("threads")
                    .value_name("THREADS")
                    .value_parser(clap::value_parser!(std::num::NonZeroUsize))
                    .help("worker threads [default: every core]"),
            );
        let command = <Task as clap::Subcommand>::augment_subcommands(command)
            .subcommand_required(true)
            .arg_required_else_help(true);
        <game_args::GameArgs as clap::Args>::augment_args(command)
    }

    fn command_for_update() -> clap::Command {
        Self::command()
    }
}

impl clap::Parser for Cli {}

#[inline]
fn run(
    task: Task,
    game_config: game_config::GameConfig,
    threads: usize,
    kbwg: bool,
) -> error::Returns<()> {
    match task {
        Task::OpennessMoves(a) => {
            if a.window.is_nan() || a.window < 0.0 || a.candidates < 1 {
                wolges::return_error!(
                    "the window is a number of points not below 0, and candidates 1 or more"
                        .to_string()
                );
            }
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            openness_moves(
                game_config,
                kwg,
                klv,
                OpennessMovesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    window: checked_rounded_millipoints(a.window * f64::from(equity::SCALE))?,
                    num_candidates: a.candidates,
                    quiet: a.quiet,
                },
            )
        }
        Task::SimRecall(a) => {
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.klv)?);
            let kwg = std::sync::Arc::new(read_kwg(&game_config, &a.kwg, kbwg)?);
            let game_config = std::sync::Arc::new(game_config);

            let tally = sim_recall(&game_config, &kwg, &klv, &a, threads)?;
            print_sim_recall(&tally, &a)
        }
    }
}

fn main() -> error::Returns<()> {
    let args = std::env::args_os().collect::<Vec<_>>();
    let cli: Cli = clap::Parser::parse_from(&args);
    cli.digest.apply();
    let t0 = std::time::Instant::now();
    let game_config = cli.game.make_game_config()?;
    let threads = cli
        .threads
        .map_or_else(wolges::parallelism::available, std::num::NonZeroUsize::get);
    let ran = run(cli.task, game_config, threads, cli.kbwg);
    write_run_line(&args)?;
    ran?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

#[derive(Debug, PartialEq)]
struct RecallOne {
    static_rank: Option<usize>,
    in_field: bool,
    chosen: bool,
}

// a sim's decision of the position on a field of this many tile plays, by a
// driver kept for the run, reseeded
struct RecallBudget {
    field: usize,
    iters: u64,
}

#[inline]
fn sim_decide<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    game_state: &game_state::GameState,
    move_generator: &mut movegen::KurniaMoveGenerator,
    driver: &mut move_picker::Simmer<'_, N, L, false>,
    scratch: &mut Vec<movegen::ValuedMove>,
    RecallBudget { field, iters }: RecallBudget,
    seed: u64,
) -> error::Returns<movegen::Play> {
    move_picker::gen_simmer_candidates(
        &mut move_filter::GenMoves::Unfiltered,
        move_generator,
        board_snapshot,
        &game_state.current_player().rack,
        game_state.current_player().num_exchanges,
        move_picker::FieldShape {
            max_gen: field,
            nonplacing_quota: move_picker::SIMMER_FIELD.nonplacing_quota,
        },
        scratch,
    )?;
    driver.reseed(seed);
    driver.begin_decision(move_generator, game_state, iters, &[])?;
    Ok(move_generator.plays[driver.best_so_far()].play.clone())
}

#[inline]
fn sim_recall<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
    game_config: &std::sync::Arc<game_config::GameConfig>,
    kwg: &std::sync::Arc<kwg::Kwg<N>>,
    klv: &std::sync::Arc<klv::Klv<L>>,
    a: &SimRecall,
    sim_threads: usize,
) -> error::Returns<Vec<RecallOne>> {
    let vocab = &wolges::movegen::Vocab::new(
        game_config,
        kwg,
        if a.lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;
    let seed = seed_or_random(a.seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let mut rng = GameRng::seed_from_u64(seed);
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut game_state = game_state::GameState::new(game_config);
    game_state.reset_and_draw_tiles(game_config, &mut rng);
    let mut tally = Vec::new();
    let mut final_scores = vec![0i32; game_config.num_players() as usize];
    // the reference's driver and the decision's, made once, and their scratch
    let driver = |iters| {
        move_picker::Simmer::<_, _, false>::new(
            game_config,
            vocab,
            klv,
            move_picker::SimmerParams {
                num_sim_iters: iters,
                num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                sim_threads,
                win_pct_table: None,
                quiet: true,
                memory: None,
            },
        )
    };
    let mut reference_driver = driver(a.reference_iters)?;
    let mut chosen_driver = driver(a.iters)?;
    let mut scratch = Vec::new();
    let mut ranked = Vec::new(); // each position's plays, best first
    let graphs = vocab;
    while (tally.len() as u64) < a.positions {
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &board_snapshot,
            rack: &game_state.current_player().rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        ranked.clear();
        ranked.extend((move_generator.plays.iter()).map(|valued_move| valued_move.play.clone()));
        let static_best = ranked[0].clone();
        if game_state.bag.len() >= game_config.rack_size() as usize {
            let reference = sim_decide(
                &board_snapshot,
                &game_state,
                &mut move_generator,
                &mut reference_driver,
                &mut scratch,
                RecallBudget {
                    field: a.reference_field,
                    iters: a.reference_iters,
                },
                rng.next_u64(),
            )?;
            let chosen = sim_decide(
                &board_snapshot,
                &game_state,
                &mut move_generator,
                &mut chosen_driver,
                &mut scratch,
                RecallBudget {
                    field: a.field,
                    iters: a.iters,
                },
                rng.next_u64(),
            )?;
            tally.push(RecallOne {
                static_rank: ranked.iter().position(|play| *play == reference),
                in_field: (move_generator.plays.iter())
                    .any(|valued_move| valued_move.play == reference),
                chosen: chosen == reference,
            });
        }
        game_state.play(game_config, &mut rng, &static_best)?;
        match game_state.check_game_ended(game_config, &mut final_scores)? {
            game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
            _ => game_state.reset_and_draw_tiles(game_config, &mut rng),
        }
    }
    Ok(tally)
}

#[inline]
fn wilson_interval(k: usize, n: usize) -> (f64, f64) {
    const Z: f64 = 1.96;
    let (k, n) = (k as f64, n as f64);
    let p = k / n;
    let center = (p + Z * Z / (2.0 * n)) / (1.0 + Z * Z / n);
    let half = Z * (p * (1.0 - p) / n + Z * Z / (4.0 * n * n)).sqrt() / (1.0 + Z * Z / n);
    ((center - half).max(0.0), (center + half).min(1.0))
}

#[inline]
fn print_sim_recall(tally: &[RecallOne], a: &SimRecall) -> error::Returns<()> {
    let n = tally.len();
    let mut out = std::io::stdout();
    let line = |out: &mut std::io::Stdout, what: &str, k: usize| -> std::io::Result<()> {
        let (lo, hi) = wilson_interval(k, n);
        writeln!(
            out,
            "{what}: {k} of {n} ({:.2}%, 95% {:.2}%..{:.2}%)",
            100.0 * k as f64 / n as f64,
            100.0 * lo,
            100.0 * hi
        )
    };
    writeln!(
        out,
        "decision: {} tile plays, {} iterations; reference: {} tile plays, {} iterations",
        a.field, a.iters, a.reference_field, a.reference_iters
    )?;
    line(
        &mut out,
        "reference best not among the decision's candidates",
        tally.iter().filter(|one| !one.in_field).count(),
    )?;
    line(
        &mut out,
        "reference best among them but not chosen",
        tally
            .iter()
            .filter(|one| one.in_field && !one.chosen)
            .count(),
    )?;
    line(
        &mut out,
        "reference best chosen",
        tally.iter().filter(|one| one.chosen).count(),
    )?;
    let mut ranks = tally
        .iter()
        .map(|one| one.static_rank.map_or(usize::MAX, |rank| rank + 1))
        .collect::<Vec<_>>();
    ranks.sort_unstable();
    let mut top = 1;
    while top < a.reference_field {
        line(
            &mut out,
            &format!("reference best within the static top {top}"),
            ranks.partition_point(|&rank| rank <= top),
        )?;
        top *= 2;
    }
    writeln!(
        out,
        "worst static rank of a reference best: {}",
        match ranks.last() {
            Some(&usize::MAX) => "unranked (a pass)".to_string(),
            Some(rank) => rank.to_string(),
            None => "-".to_string(),
        }
    )?;
    Ok(())
}

// the index of the item f makes least, the first of equals
#[inline]
fn least_of<T>(items: &[T], mut f: impl FnMut(&T) -> f64) -> usize {
    let mut least = (0, f64::INFINITY);
    for (i, item) in items.iter().enumerate() {
        let key = f(item);
        if key < least.1 {
            least = (i, key);
        }
    }
    least.0
}

struct OpennessMovesParams {
    num_games: u64,
    seed: Option<u64>,
    threads: usize,
    window: i32,
    num_candidates: usize,
    quiet: bool,
}

// hasty plays both seats; at every move with tiles in the bag, its candidates
// within window of the best (at most num_candidates of them), each with the
// exact openness of the board it leaves for the opponent -- the pool the
// opponent draws from being the tiles off that board less the mover's leave --
// and the glance counts of that board. Then, over the positions, how far the
// candidates' openness spreads, what the least open one costs and saves, and
// how often each count, and the equity, order the candidates as the openness
// does.
#[inline]
fn openness_moves<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    OpennessMovesParams {
        num_games,
        seed,
        threads,
        window,
        num_candidates,
        quiet,
    }: OpennessMovesParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    let seed = seed_or_random(seed)?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let no_leave = lat.dense(0i32)?;
    let ln_binom = LnBinom::new(game_config.alphabet().num_tiles() as usize);
    let t0 = std::time::Instant::now();
    let claimed_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    type Candidate = (i32, BoardOpenness, Glance);
    // a position: its game and turn, and where its candidates start and end in
    // the candidates' one list
    type Position = ((u64, u32), usize, usize);
    let (mut positions, all_cands) = std::thread::scope(
        |s| -> error::Returns<(Vec<Position>, Vec<Candidate>)> {
            let mut thread_handles = Vec::new();
            for _ in 0..threads {
                let (game_config, klv, claimed_games) = (&game_config, &klv, &claimed_games);
                let (lat, leave, no_leave, ln_binom) = (&lat, &leave, &no_leave, &ln_binom);
                let (tick, weighed) = (&tick, &weighed);
                thread_handles.push(s.spawn(move || -> error::Returns<(Vec<Position>, Vec<Candidate>)> {
                let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                let mut sheet_generator = movegen::KurniaMoveGenerator::new(game_config);
                let mut scratch = OpennessScratch::default();
                let mut game_state = game_state::GameState::new(game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut after = Vec::new();
                let mut pool = Vec::new();
                let mut play = None::<movegen::Play>;
                let mut out = Vec::new();
                let mut cands = Vec::new();
                let graphs = vocab;
                loop {
                    let game_idx = claimed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if game_idx >= num_games {
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    let mut num_turns = 0u32;
                    loop {
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                            board_snapshot: &board_snapshot,
                            rack: &game_state.current_player().rack,
                            max_gen: num_candidates,
                            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                            pass_policy: movegen::PassPolicy::OnlyWhenForced,
                            dynamic_leaves: None,
                        })?;
                        let best = move_generator.plays[0].equity.raw();
                        let within = move_generator
                            .plays
                            .iter()
                            .take_while(|m| best - m.equity.raw() <= window)
                            .count();
                        // the opponent's rack was dealt from the tiles the
                        // mover cannot see, whichever move the mover makes:
                        // one pool
                        game_config.tiles_off_board_into(&game_state.board_tiles, &mut pool)?;
                        game_config.take_rack(&mut pool, &game_state.current_player().rack)?;
                        if !game_state.bag.is_empty()
                            && within >= 2
                            && pool.iter().map(|&c| c as usize).sum::<usize>() > rack_size
                        {
                            let start = cands.len();
                            for m in &move_generator.plays[..within] {
                                board_after(
                                    game_config,
                                    &game_state.board_tiles,
                                    &m.play,
                                    &mut after,
                                );
                                let openness = exact_openness(
                                    &mut sheet_generator,
                                    &after,
                                    SpellTables {
                                        game_config,
                                        graphs,
                                        klv,
                                        lat,
                                    },
                                    (leave, no_leave),
                                    &pool,
                                    ln_binom,
                                    &mut scratch,
                                )?;
                                cands.push((
                                    m.equity.raw(),
                                    openness,
                                    glance_at(game_config, &after),
                                ));
                            }
                            if cands.len() - start >= 2 {
                                out.push(((game_idx, num_turns), start, cands.len()));
                                weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                cands.truncate(start);
                            }
                        }
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(&move_generator.plays[0].play);
                                play
                            }
                            None => play.insert(move_generator.plays[0].play.clone()),
                        };
                        game_state.play(game_config, &mut rng, play)?;
                        num_turns += 1;
                        let secs = t0.elapsed().as_secs();
                        if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} seconds, have begun {} of {num_games} games, weighed {} positions",
                                claimed_games.load(std::sync::atomic::Ordering::Relaxed).min(num_games),
                                weighed.load(std::sync::atomic::Ordering::Relaxed),
                            )
                            .ok();
                        }
                        match game_state.check_game_ended(game_config, &mut final_scores)? {
                            game_state::CheckGameEnded::PlayedOut
                            | game_state::CheckGameEnded::ZeroScores => break,
                            game_state::CheckGameEnded::NotEnded => {}
                        }
                        game_state.next_turn()?;
                    }
                }
                Ok((out, cands))
            }));
            }
            let mut positions = Vec::new();
            let mut all_cands = Vec::new();
            for handle in thread_handles {
                let (theirs, cands) =
                    handle.join().map_err(|_| "an openness thread panicked")??;
                let base = all_cands.len();
                positions.extend(
                    (theirs.into_iter()).map(|(at, start, end)| (at, base + start, base + end)),
                );
                all_cands.extend(cands);
            }
            Ok((positions, all_cands))
        },
    )?;
    // in game and turn order, whichever thread played them
    positions.sort_unstable_by_key(|&(at, ..)| at);
    let n = positions.len();
    if n == 0 {
        writeln!(
            std::io::stdout(),
            "0 positions with 2 to {num_candidates} candidates within {} points of the best, in {:?}",
            f64::from(window) / f64::from(equity::SCALE),
            t0.elapsed(),
        )?;
        return Ok(());
    }
    let points = f64::from(equity::SCALE);
    let num_cands: usize = positions.iter().map(|&(_, start, end)| end - start).sum();
    writeln!(
        std::io::stdout(),
        "{n} positions with 2 to {num_candidates} candidates within {} points of the best ({:.2} a position), in {:?}",
        f64::from(window) / points,
        num_cands as f64 / n as f64,
        t0.elapsed(),
    )?;
    // what the candidates leave the opponent: its spread, and the least open
    // candidate's saving against the best's, and the equity it costs, each
    // position's labels in one kept list
    let mut labels = Vec::new();
    for (name, label) in [
        (
            "best score",
            (|o: &BoardOpenness| o.best_score / f64::from(equity::SCALE))
                as fn(&BoardOpenness) -> f64,
        ),
        ("best equity", |o: &BoardOpenness| {
            o.best_equity / f64::from(equity::SCALE)
        }),
        ("bingo%", |o: &BoardOpenness| 100.0 * o.bingo),
    ] {
        let (mut spread, mut saved, mut cost) = (0.0, 0.0, 0.0);
        for &(_, start, end) in &positions {
            let cands = &all_cands[start..end];
            labels.clear();
            labels.extend(cands.iter().map(|(_, o, _)| label(o)));
            let lo = labels.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = labels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let least = least_of(&labels, |&x| x);
            spread += hi - lo;
            saved += labels[0] - labels[least];
            cost += f64::from(cands[0].0 - cands[least].0) / points;
        }
        writeln!(
            std::io::stdout(),
            "  the opponent's {name}: spread {:.3} a position; the least open candidate leaves {:.3} less than the best by equity, for {:.3} points of equity",
            spread / n as f64,
            saved / n as f64,
            cost / n as f64,
        )?;
    }
    // over every pair of candidates in a position, how often a count orders
    // them as the opponent's best score does (Kendall's rank correlation over
    // the pairs they tell apart), and how often its least is the least open
    // candidate
    type Count = fn(&Candidate) -> f64;
    let counts: [(&str, Count); 8] = [
        ("equity", |c| f64::from(c.0)),
        ("anchors", |c| f64::from(c.2.anchors)),
        ("premium anchors", |c| f64::from(c.2.premium_anchors)),
        ("word-premium anchors", |c| {
            f64::from(c.2.word_premium_anchors)
        }),
        ("bingo lanes", |c| f64::from(c.2.bingo_lanes)),
        ("stretches", |c| f64::from(c.2.stretches)),
        ("bingo stretches", |c| f64::from(c.2.bingo_stretches)),
        ("word-premium stretches", |c| {
            f64::from(c.2.word_premium_stretches)
        }),
    ];
    writeln!(
        std::io::stdout(),
        "  against the opponent's best score  kendall   picks the least open"
    )?;
    for (name, count) in counts {
        let (mut agree, mut disagree, mut picks) = (0u64, 0u64, 0u64);
        for &(_, start, end) in &positions {
            let cands = &all_cands[start..end];
            for a in 0..cands.len() {
                for b in a + 1..cands.len() {
                    let dx = count(&cands[a]) - count(&cands[b]);
                    let dy = cands[a].1.best_score - cands[b].1.best_score;
                    if dx * dy > 0.0 {
                        agree += 1;
                    } else if dx * dy < 0.0 {
                        disagree += 1;
                    }
                }
            }
            picks += u64::from(least_of(cands, count) == least_of(cands, |c| c.1.best_score));
        }
        writeln!(
            std::io::stdout(),
            "  {name:<34} {:>+.3}    {:>6.2}%",
            (agree as f64 - disagree as f64) / (agree + disagree).max(1) as f64,
            100.0 * picks as f64 / n as f64,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wolges::{bites, build};

    #[test]
    #[inline]
    fn a_reference_from_the_decisions_own_field_is_always_among_its_candidates() {
        let game_config = game_config::make_english_game_config();
        let mut words = [
            "AA", "AE", "AT", "TA", "EA", "ET", "TE", "IN", "NI", "IT", "TI", "ON", "NO", "TO",
            "OR", "RE", "ER", "ES", "SO", "OS", "AS", "IS", "SI", "AN", "NA", "EN", "NE", "ERA",
            "ATE", "EAT", "TEA", "TAN", "ANT", "NET", "TEN", "RAN", "ART", "RAT", "TAR", "SAT",
            "SET", "SIT", "TIN", "NIT", "ION", "TON", "NOT", "ORE", "ROE", "RES", "SEA", "TOE",
        ]
        .iter()
        .map(|word| word.bytes().map(|b| b - b'A' + 1).collect::<Vec<u8>>()[..].into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg = kwg::Kwg::<kwg::Node24>::from_bytes_alloc(
            &build::build_for_game(&game_config, &words).unwrap(),
        )
        .unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let field = 3;
        let a = SimRecall {
            kwg: String::new(),
            klv: String::new(),
            positions: 6,
            seed: Some(1),
            iters: 32,
            field,
            reference_iters: 64,
            reference_field: field,
            lean: false,
        };
        let (game_config, kwg, klv) = (
            std::sync::Arc::new(game_config),
            std::sync::Arc::new(kwg),
            std::sync::Arc::new(klv),
        );
        let tally = sim_recall(&game_config, &kwg, &klv, &a, 1).unwrap();

        assert_eq!(tally.len(), 6);
        assert!(tally.iter().all(|one| one.in_field));
        assert_eq!(tally, sim_recall(&game_config, &kwg, &klv, &a, 1).unwrap());
    }

    #[test]
    #[inline]
    fn board_after_puts_down_what_a_move_places_and_least_of_keeps_the_first() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        board_tiles[dim.at_row_col(7, 8).unwrap()] = 9;
        let mut after = Vec::new();
        board_after(
            &game_config,
            &board_tiles,
            &movegen::Play::Place {
                down: false,
                lane: 7,
                idx: 7,
                word: [17u8, 0, 19][..].into(),
                score: equity::Equity::new(0),
            },
            &mut after,
        );
        assert_eq!(
            (
                after[dim.at_row_col(7, 7).unwrap()],
                after[dim.at_row_col(7, 8).unwrap()],
                after[dim.at_row_col(7, 9).unwrap()]
            ),
            (17, 9, 19)
        );
        assert_eq!(after.iter().filter(|&&t| t != 0).count(), 3);
        assert_eq!(least_of(&[3.0, 1.0, 1.0, 2.0], |&x| x), 1);
        assert_eq!(least_of(&[] as &[f64], |&x| x), 0);
    }

    #[test]
    fn openness_moves_takes_one_candidate() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 5,
            ..english
        });
        let mut words = ["AE", "AT", "EAT", "TEA", "ATE", "TA", "TE"]
            .iter()
            .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let dir = format!(
            "{}/target/openness_moves-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let kwg_path = format!("{dir}/words.kwg");
        std::fs::write(&kwg_path, &kwg_bytes).unwrap();
        // openness_moves itself, not run: run reaches every command, and its
        // codegen is the whole binary's
        let kwg = read_kwg(&game_config, &kwg_path, false).unwrap();
        let klv = read_klv(&game_config, "-").unwrap();
        openness_moves(
            game_config,
            kwg,
            klv,
            OpennessMovesParams {
                num_games: 1,
                seed: Some(1),
                threads: 1,
                window: 0,
                num_candidates: 1,
                quiet: true,
            },
        )
        .unwrap();
        std::fs::remove_file(&kwg_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
