// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::io::Write as _;
use wolges::glance::{
    BoardOpenness, Glance, OpennessScratch, board_after, exact_openness, glance_at,
};
use wolges::infer::{
    InferSheet, LnBinom, MoveTiles, SpellTables, WeighScratch, fuzz_ln_weight, infer_sheet_for,
    move_tiles_and_value, weigh_racks,
};
use wolges::{
    census, equity, error, game_config, game_state, klv, kwg, move_filter, move_picker, movegen,
};

mod game_args;
mod leave_shared;
mod run_line;
use leave_shared::{
    BulkGenerator, GameRng, SeatParams, SeatPicker, Streams, boxed_stdout_or_stderr, census_mix64,
    checked_rounded_millipoints, full_rack_values, picker_name, read_klv, read_kwg, seat_picker,
    seed_or_random, write_run_line,
};

#[derive(clap::Args)]
struct InferFit {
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
        value_enum,
        default_value_t = SeatPicker::Simmer,
        help = "how the mover picks its moves"
    )]
    mover: SeatPicker,
    #[arg(long, default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS, help = "rollouts a move")]
    iters: u64,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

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
    InferFit(InferFit),
    OpennessMoves(OpennessMoves),
    SimRecall(SimRecall),
}

// the tasks, as clap reads them
impl clap::FromArgMatches for Task {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        match matches.subcommand() {
            Some(("infer-fit", matches)) => Ok(Self::InferFit(
                clap::FromArgMatches::from_arg_matches(matches)?,
            )),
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
                <InferFit as clap::Args>::augment_args(clap::Command::new("infer-fit"))
                    .about("play games and find the fuzz of infer under which the movers' true racks were likeliest"),
            )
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
        matches!(name, "infer-fit" | "openness-moves" | "sim-recall")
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
        Task::InferFit(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            infer_fit(
                game_config,
                kwg,
                klv,
                InferFitParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    num_sim_iters: a.iters,
                    mover: a.mover,
                    lean: a.lean,
                    quiet: a.quiet,
                },
            )
        }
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

// one move the fit saw (game and turn): the racks the pool could have dealt
// the mover, summed by the equity each gives up (gap ascending, each with its
// racks' chance to be dealt; where they begin and end in the buckets' one
// list), and the true rack's chance and gap
struct FitMove {
    at: (u64, u32),
    buckets: (usize, usize),
    true_prior: f64,
    true_gap: i32,
    num_short: usize,
    kind: MoveKind,
}

// the moves a fit saw, and the one list of their buckets
type FitMoves = (Vec<FitMove>, Vec<(i32, f64)>);

#[derive(PartialEq)]
enum MoveKind {
    Placed,
    Exchanged,
    Passed,
}

// the log of the chance that each true rack made its move, summed over the
// moves: exp(-gap / fuzz) times the chance to be dealt, over the same for
// every rack the pool could have dealt. At fuzz 0 it is minus infinity once a
// true rack gave up more than the smallest gap.
#[inline]
fn fit_log_likelihood(moves: &[FitMove], buckets: &[(i32, f64)], fuzz: f64) -> f64 {
    let fuzz = fuzz * f64::from(equity::SCALE);
    moves
        .iter()
        .map(|m| {
            let buckets = &buckets[m.buckets.0..m.buckets.1];
            let g0 = buckets[0].0.max(0);
            let z: f64 = buckets
                .iter()
                .map(|&(g, s)| s * fuzz_ln_weight(g, g0, fuzz).exp())
                .sum();
            m.true_prior.ln() + fuzz_ln_weight(m.true_gap, g0, fuzz) - z.ln()
        })
        .sum()
}

struct InferFitParams {
    num_games: u64,
    seed: Option<u64>,
    threads: usize,
    num_sim_iters: u64,
    mover: SeatPicker,
    lean: bool,
    quiet: bool,
}

// play games, the mover against a hasty watcher, and at every move the mover
// makes that leaves tiles in the bag after its own draw (the moves an
// inference serves: one that draws the bag empty leaves the mover every unseen
// tile, whatever they kept) weigh every rack the watcher cannot rule out, as
// infer does; then the fuzz under which the true racks were likeliest
#[inline]
fn infer_fit<N: kwg::Node + Sync + Send + 'static, L: kwg::Node + Sync + Send + 'static>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    InferFitParams {
        num_games,
        seed,
        threads,
        num_sim_iters,
        mover,
        lean,
        quiet,
    }: InferFitParams,
) -> error::Returns<()> {
    let seed = seed_or_random(seed)?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let ln_binom = LnBinom::new(game_config.alphabet().num_tiles() as usize);
    let (game_config, kwg, klv) = (
        std::sync::Arc::new(game_config),
        std::sync::Arc::new(kwg),
        std::sync::Arc::new(klv),
    );
    let vocab = &if lean {
        wolges::movegen::Vocab::bare(&kwg)
    } else {
        wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?
    };

    let dyn_ctx = if matches!(mover, SeatPicker::Dynamic | SeatPicker::SimmerDynamicRoot) {
        Some((
            census::AddTable::new_with_threads(&lat, threads),
            full_rack_values(&lat, &klv)?,
        ))
    } else {
        None
    };
    let dyn_ref = dyn_ctx.as_ref().map(|(add, full_v)| klv::DynamicLeavesRef {
        lat: &lat,
        add,
        full_v,
        min_keep: 0,
        take_kept: false,
    });
    writeln!(
        std::io::stdout(),
        "infer-fit: the mover {}{}, the watcher hasty; {num_games} games{}",
        picker_name(mover.clone()),
        if matches!(mover, SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot) {
            format!(" ({num_sim_iters} rollouts a move)")
        } else {
            String::new()
        },
        if lean { " on the lean arm" } else { "" },
    )?;
    let t0 = std::time::Instant::now();
    let claimed_games = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    let (mut moves, buckets) = std::thread::scope(|s| -> error::Returns<FitMoves> {
        let mut thread_handles = Vec::new();
        for _ in 0..threads {
            let game_config = &game_config;
            let klv = &klv;
            let claimed_games = &claimed_games;
            let (finished_games, tick, weighed) = (&finished_games, &tick, &weighed);
            let is = InferSheet {
                lat: &lat,
                sheet: &[],
                leave: &leave,
                ln_binom: &ln_binom,
            };
            let dyn_ref = dyn_ref.clone();
            let mover = mover.clone();
            thread_handles.push(s.spawn(move || -> error::Returns<FitMoves> {
                let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                // the watcher's and the hasty mover's moves, only their top
                // plays
                let mut top_generator = BulkGenerator::new(game_config, lean);
                let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
                let mut driver = seat_picker(
                    mover,
                    game_config,
                    vocab,
                    klv,
                    SeatParams {
                        dynamic_leaves: dyn_ref,
                        turn_time: None,
                        simmer_params: move_picker::SimmerParams {
                            num_sim_iters,
                            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                            sim_threads: 1,
                            win_pct_table: None,
                            quiet: true,
                            memory: None,
                        },
                        deft_window: move_picker::DEFAULT_DEFT_WINDOW,
                        positional: None,
                    },
                );
                let mut game_state = game_state::GameState::new(game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut sheet = Vec::new();
                let (mut movegen_rack, mut blank_deltas) = (Vec::new(), Vec::new());
                let mut placed = vec![0u8; num_letters];
                let mut true_tally = vec![0u8; num_letters];
                let mut racks = Vec::new();
                let mut out = Vec::new();
                let mut buckets: Vec<(i32, f64)> = Vec::new();
                let mut weigh = WeighScratch::new();
                let mut pool = Vec::new();
                let mut play = None::<movegen::Play>;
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
                        let is_mover = game_state.turn == 0;
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        let plays = if !is_mover || matches!(driver, move_picker::MovePicker::Hasty) {
                            let gen_params = movegen::GenMovesParams {
                                board_snapshot: &board_snapshot,
                                rack: &game_state.current_player().rack,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            };
                            top_generator.gen_moves_unfiltered(&gen_params)?;
                            top_generator.plays()
                        } else {
                            if let move_picker::MovePicker::Simmer(simmer_driver) = &mut driver {
                                // https://doi.org/10.1145/2714064.2660195
                                // https://prng.di.unimi.it/splitmix64.c
                                simmer_driver.reseed(census_mix64(seed.wrapping_add(
                                    census_mix64(
                                        game_idx
                                            .wrapping_mul(0x9e3779b97f4a7c15)
                                            .wrapping_add(u64::from(num_turns)),
                                    ),
                                )));
                            }
                            driver.pick_a_move(
                                &mut filtered_movegen,
                                &mut move_generator,
                                &board_snapshot,
                                &game_state,
                                &game_state.current_player().rack,
                            )?;
                            &move_generator.plays
                        };
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(&plays[0].play);
                                &*play
                            }
                            None => &*play.insert(plays[0].play.clone()),
                        };
                        // the moves an inference serves: tiles are left in the
                        // bag after the move's own draw (an exchange leaves
                        // the bag as it was)
                        let num_placed = match play {
                            movegen::Play::Place { word, .. } => {
                                word.iter().filter(|&&tile| tile != 0).count()
                            }
                            movegen::Play::Exchange { .. } => 0,
                        };
                        if is_mover && num_placed < game_state.bag.len() {
                            // what the watcher cannot see: the bag and the
                            // mover's rack
                            game_config.tiles_off_board_into(&game_state.board_tiles, &mut pool)?;
                            game_config.take_rack(&mut pool, &game_state.players[1].rack)?;
                            let (exchanged, move_value) =
                                move_tiles_and_value(&board_snapshot, play, &mut placed)?;
                            let can_exchange = game_state.bag.len()
                                >= game_config.exchange_tile_limit() as usize;
                            infer_sheet_for(
                                &mut move_generator,
                                &game_state.board_tiles,
                                SpellTables {
                                    game_config,
                                    graphs,
                                    klv,
                                    lat: is.lat,
                                },
                                &pool,
                                can_exchange,
                                (&mut movegen_rack, &mut blank_deltas),
                                &mut sheet,
                            )?;
                            true_tally.iter_mut().for_each(|c| *c = 0);
                            for &t in game_state.current_player().rack.iter() {
                                true_tally[t as usize] += 1;
                            }
                            let true_rank = is.lat.rank(&true_tally)?;
                            let kind = match exchanged {
                                Some(_) => MoveKind::Exchanged,
                                None if placed.iter().all(|&c| c == 0) => MoveKind::Passed,
                                None => MoveKind::Placed,
                            };
                            let mut seen = None;
                            let mut num_short = 0usize;
                            racks.clear();
                            weigh_racks(
                                &InferSheet {
                                    lat: is.lat,
                                    sheet: &sheet,
                                    leave: is.leave,
                                    ln_binom: is.ln_binom,
                                },
                                &pool,
                                match exchanged {
                                    Some(n) => MoveTiles::Exchanged(n),
                                    None => MoveTiles::Placed(&placed),
                                },
                                move_value,
                                1,
                                &mut weigh,
                                &mut |rank, ln_prior, gap, _| {
                                    let prior = ln_prior.exp();
                                    if rank == true_rank {
                                        seen = Some((prior, gap));
                                    }
                                    num_short += usize::from(gap < 0);
                                    racks.push((gap, prior));
                                },
                            );
                            let (true_prior, true_gap) = seen.ok_or_else(|| {
                                format!(
                                    "game {game_idx} turn {num_turns}: the mover's own rack is not among the racks that make its move"
                                )
                            })?;
                            racks.sort_unstable_by_key(|&(gap, _)| gap);
                            let start = buckets.len();
                            for &(gap, prior) in &racks {
                                match buckets[start..].last_mut() {
                                    Some(last) if last.0 == gap => last.1 += prior,
                                    _ => buckets.push((gap, prior)),
                                }
                            }
                            out.push(FitMove {
                                at: (game_idx, num_turns),
                                buckets: (start, buckets.len()),
                                true_prior,
                                true_gap,
                                num_short,
                                kind,
                            });
                            weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        game_state.play(game_config, &mut rng, play)?;
                        num_turns += 1;
                        let secs = t0.elapsed().as_secs();
                        if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} seconds, have played {} of {num_games} games, weighed {} moves",
                                finished_games.load(std::sync::atomic::Ordering::Relaxed),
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
                    finished_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok((out, buckets))
            }));
        }
        let mut moves = Vec::new();
        let mut all_buckets = Vec::new();
        for handle in thread_handles {
            let (theirs, buckets) = handle.join().map_err(|_| "a fit thread panicked")??;
            let base = all_buckets.len();
            moves.extend(theirs.into_iter().map(|m| FitMove {
                buckets: (base + m.buckets.0, base + m.buckets.1),
                ..m
            }));
            all_buckets.extend(buckets);
        }
        Ok((moves, all_buckets))
    })?;
    // in game and turn order, whichever thread played them, so the sums are
    // the same at any thread count
    moves.sort_unstable_by_key(|m| m.at);
    let n = moves.len();
    if n == 0 {
        wolges::return_error!("no move leaving tiles in the bag: play more games".to_string());
    }
    let count_of = |kind: MoveKind| moves.iter().filter(|m| m.kind == kind).count();
    writeln!(
        std::io::stdout(),
        "{n} moves leaving tiles in the bag ({} placing, {} exchanges, {} passes) in {:?}",
        count_of(MoveKind::Placed),
        count_of(MoveKind::Exchanged),
        count_of(MoveKind::Passed),
        t0.elapsed(),
    )?;
    let zero = moves.iter().filter(|m| m.true_gap <= 0).count();
    let mut gaps: Vec<i32> = moves.iter().map(|m| m.true_gap.max(0)).collect();
    gaps.sort_unstable();
    let points = |g: i32| equity::Equity::new(g).as_f64();
    writeln!(
        std::io::stdout(),
        "  the true rack gave up nothing in {zero} ({:.2}%); its gap: mean {:.3}, median {:.3}, 90th percentile {:.3}, largest {:.3}",
        100.0 * zero as f64 / n as f64,
        gaps.iter().map(|&g| points(g)).sum::<f64>() / n as f64,
        points(gaps[n.div_ceil(2) - 1]),
        points(gaps[(n * 9).div_ceil(10) - 1]),
        points(gaps[n - 1]),
    )?;
    let num_short: usize = moves.iter().map(|m| m.num_short).sum();
    let short_moves = moves.iter().filter(|m| m.num_short > 0).count();
    writeln!(
        std::io::stdout(),
        "  racks whose best is below the move itself: {num_short} in {short_moves} moves"
    )?;
    let prior_only: f64 = moves
        .iter()
        .map(|m| {
            let buckets = &buckets[m.buckets.0..m.buckets.1];
            (m.true_prior / buckets.iter().map(|&(_, s)| s).sum::<f64>()).ln()
        })
        .sum();
    // fuzz is in points; the likelihood is read on a grid of 0.01 to 1000,
    // then narrowed by golden sections around the grid's best
    let grid: Vec<f64> = (0..=250)
        .map(|i| 10f64.powf(-2.0 + f64::from(i) / 50.0))
        .collect();
    let lls: Vec<f64> = grid
        .iter()
        .map(|&fuzz| fit_log_likelihood(&moves, &buckets, fuzz))
        .collect();
    let best_i = (1..grid.len()).fold(0, |best, i| if lls[i] > lls[best] { i } else { best });
    let (mut lo, mut hi) = (
        grid[best_i.saturating_sub(1)].ln(),
        grid[(best_i + 1).min(grid.len() - 1)].ln(),
    );
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let a = hi - golden * (hi - lo);
        let b = lo + golden * (hi - lo);
        if fit_log_likelihood(&moves, &buckets, a.exp())
            < fit_log_likelihood(&moves, &buckets, b.exp())
        {
            lo = a;
        } else {
            hi = b;
        }
    }
    let fuzz = ((lo + hi) / 2.0).exp();
    let ll = fit_log_likelihood(&moves, &buckets, fuzz);
    // the likelihood's curvature in ln fuzz at its top gives one standard
    // error; at the grid's edge there is no top to read it from
    let h = 0.01f64;
    let curvature = (fit_log_likelihood(&moves, &buckets, fuzz * h.exp()) - 2.0 * ll
        + fit_log_likelihood(&moves, &buckets, fuzz / h.exp()))
        / (h * h);
    let within = if curvature < 0.0 {
        let se = (-1.0 / curvature).sqrt();
        format!(
            " ({:.3} to {:.3} within one standard error)",
            fuzz / se.exp(),
            fuzz * se.exp()
        )
    } else {
        String::new()
    };
    writeln!(
        std::io::stdout(),
        "fuzz {fuzz:.3} points is the likeliest{within}: {:.4} nats a move, against {:.4} for the pool alone; the move tells {:.3} bits of the rack",
        ll / n as f64,
        prior_only / n as f64,
        (ll - prior_only) / n as f64 / std::f64::consts::LN_2,
    )?;
    if best_i == 0 || best_i == grid.len() - 1 {
        writeln!(
            std::io::stdout(),
            "  at the grid's edge: the likeliest fuzz may lie beyond {:.2} points",
            grid[best_i]
        )?;
    }
    writeln!(std::io::stdout(), "        fuzz nats a move")?;
    for (fuzz, ll) in grid.iter().zip(&lls).step_by(25) {
        writeln!(std::io::stdout(), "  {fuzz:>10.3} {:.4}", ll / n as f64)?;
    }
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
    fn fit_log_likelihood_reads_the_true_rack_against_the_rest() {
        let buckets = [(0, 0.5), (1_000, 0.5)];
        let moves = [FitMove {
            at: (0, 0),
            buckets: (0, 2),
            true_prior: 0.5,
            true_gap: 0,
            num_short: 0,
            kind: MoveKind::Placed,
        }];
        let want = -(1.0 + (-1.0f64).exp()).ln();
        assert!((fit_log_likelihood(&moves, &buckets, 1.0) - want).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn fit_log_likelihood_at_0_is_minus_infinity_past_the_smallest_gap() {
        let buckets = [(-300, 0.25), (0, 0.25), (1_000, 0.5)];
        let fit_move = |true_gap| FitMove {
            at: (0, 0),
            buckets: (0, 3),
            true_prior: 0.25,
            true_gap,
            num_short: 1,
            kind: MoveKind::Placed,
        };
        assert_eq!(
            fit_log_likelihood(&[fit_move(1_000)], &buckets, 0.0),
            f64::NEG_INFINITY
        );
        assert_eq!(
            fit_log_likelihood(&[fit_move(0), fit_move(1_000)], &buckets, 0.0),
            f64::NEG_INFINITY
        );
        // at the smallest gap, the true rack's share of the racks there
        assert!((fit_log_likelihood(&[fit_move(0)], &buckets, 0.0) - 0.5f64.ln()).abs() < 1e-12);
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
