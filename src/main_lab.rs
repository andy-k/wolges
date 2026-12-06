// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::io::Write as _;
use wolges::{error, game_config, game_state, klv, kwg, move_filter, move_picker, movegen};

mod game_args;
mod leave_shared;
mod run_line;
use leave_shared::{
    GameRng, boxed_stdout_or_stderr, read_klv, read_kwg, seed_or_random, write_run_line,
};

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
    SimRecall(SimRecall),
}

// the tasks, as clap reads them
impl clap::FromArgMatches for Task {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        match matches.subcommand() {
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
                <SimRecall as clap::Args>::augment_args(clap::Command::new("sim-recall"))
                    .about("on the positions of hasty games, sim each with a bigger field and budget as the reference: how often its best was not among the decision's candidates, and how often it was but lost, with the reference best's static rank"),
            )
    }

    fn augment_subcommands_for_update(command: clap::Command) -> clap::Command {
        Self::augment_subcommands(command)
    }

    fn has_subcommand(name: &str) -> bool {
        matches!(name, "sim-recall")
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
}
