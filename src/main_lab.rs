// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::fmt::Write;
use std::io::Write as _;
use std::str::FromStr;
use wolges::glance::{
    BoardOpenness, Glance, OpennessScratch, board_after, exact_openness, glance_at,
    premium_reaches, reach_into,
};
use wolges::infer::{
    InferSheet, LnBinom, MoveTiles, SpellTables, WeighScratch, fuzz_ln_weight, infer_sheet_for,
    move_tiles_and_value, weigh_racks,
};
use wolges::simmer::CopyState;
use wolges::{
    alphabet, bites, census, equity, error, fash, game_config, game_state, klv, kwg, move_filter,
    move_picker, movegen, play_scorer, text,
};

mod game_args;
mod leave_shared;
use leave_shared::{
    BulkGenerator, CompareMoveGenerator, GameRng, RunSeed, boxed_stdout_or_stderr,
    claim_output_path, compare_hasty_params, lexicon_holds, make_reader, read_klv, read_kwg,
    run_stamp, seed_or_random, use_writer, write_whole,
};
use wolges::move_picker::{
    PlayerParams, PlayerPicker, checked_rounded_millipoints, picker_name, player_picker,
};
use wolges::streams::{Streams, census_mix64};

#[derive(clap::Args)]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct InferFit {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    klv: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        value_enum,
        default_value_t = PlayerPicker::Hasty,
        help = "how the mover picks its moves"
    )]
    mover: PlayerPicker,
    #[arg(
        long,
        required_if_eq_any([("mover", "simmer"), ("mover", "simmer-dynamic-root")]),
        help = "rollouts a move, of a mover that sims"
    )]
    iters: Option<u64>,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct OpennessMoves {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    klv: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_DEFT_WINDOW as f64 / equity::SCALE as f64,
        help = "how many points of equity below the best a candidate may be"
    )]
    window: f64,
    #[arg(long, help = "how many candidates a move at most")]
    candidates: usize,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct SimRecall {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(long, help = "how many positions to decide")]
    positions: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(long, help = "the decision's iterations")]
    iters: u64,
    #[arg(long, default_value_t = move_picker::SIMMER_FIELD, help = "the decision's moves")]
    field: usize,
    #[arg(long, help = "the reference's iterations")]
    reference_iters: u64,
    #[arg(long, help = "the reference's moves")]
    reference_field: usize,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Study {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(value_name = "KLV", help = "the leaves (- for none)")]
    leave: String,
    #[arg(help = "a playability file with its losses, of a run of its own seed")]
    playability: String,
    #[arg(help = "the lists' sizes in words, comma-separated")]
    sizes: String,
    #[arg(help = "the game pairs to play")]
    pairs: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

enum Task {
    InferFit(InferFit),
    OpennessMoves(OpennessMoves),
    PositionalFit {
        kwg: String,
        klv: String,
        out: String,
        games: u64,
        moves: usize,
        seed: Option<RunSeed>,
        seeds: std::num::NonZeroU64,
        quiet: bool,
    },
    SimRecall(SimRecall),
    Study(Study),
}

// a required argument, as clap has read it
fn required<T: Clone + Send + Sync + 'static>(
    matches: &clap::ArgMatches,
    id: &str,
) -> Result<T, clap::Error> {
    matches
        .get_one::<T>(id)
        .cloned()
        .ok_or_else(|| clap::Error::new(clap::error::ErrorKind::MissingRequiredArgument))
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
            Some(("positional-fit", matches)) => Ok(Self::PositionalFit {
                kwg: required(matches, "kwg")?,
                klv: required(matches, "klv")?,
                out: required(matches, "out")?,
                games: required(matches, "games")?,
                moves: required(matches, "moves")?,
                seed: matches.get_one::<RunSeed>("seed").cloned(),
                seeds: required(matches, "seeds")?,
                quiet: matches.get_flag("quiet"),
            }),
            Some(("sim-recall", matches)) => Ok(Self::SimRecall(
                clap::FromArgMatches::from_arg_matches(matches)?,
            )),
            Some(("study", matches)) => Ok(Self::Study(clap::FromArgMatches::from_arg_matches(
                matches,
            )?)),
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
                clap::Command::new("positional-fit")
                    .about("play hasty games, at every turn with tiles in the bag play out by hasty each move within deft's window of the best and at least the best MOVES by equity, with every move tied with the last of them, and fit the positional term's values to how each did against its equity")
                    .arg(
                        clap::Arg::new("kwg")
                            .value_name("KWG")
                            .required(true)
                            .value_parser(clap::value_parser!(String))
                            .help("the word graph (- for stdin)"),
                    )
                    .arg(
                        clap::Arg::new("klv")
                            .value_name("KLV")
                            .required(true)
                            .value_parser(clap::value_parser!(String))
                            .help("the leaves both players use (- for none)"),
                    )
                    .arg(
                        clap::Arg::new("out")
                            .value_name("OUT")
                            .required(true)
                            .value_parser(clap::value_parser!(String))
                            .help("the values file to write"),
                    )
                    .arg(
                        clap::Arg::new("games")
                            .value_name("GAMES")
                            .required(true)
                            .value_parser(clap::value_parser!(u64))
                            .help("games a seed"),
                    )
                    .arg(
                        clap::Arg::new("moves")
                            .value_name("MOVES")
                            .required(true)
                            .value_parser(clap::value_parser!(usize))
                            .help(
                                "the fewest moves played out at a turn: the best by equity, with every move tied with the last of them",
                            ),
                    )
                    .arg(
                        clap::Arg::new("seed")
                            .long("seed")
                            .value_name("SEED")
                            .value_parser(|s: &str| s.parse::<RunSeed>())
                            .help(RunSeed::help("the first seed; prints the one it picks if omitted")),
                    )
                    .arg(
                        clap::Arg::new("seeds")
                            .long("seeds")
                            .value_name("SEEDS")
                            .required(true)
                            .value_parser(clap::value_parser!(std::num::NonZeroU64))
                            .help(
                                "the seeds, the first and those after it, each also fitted alone for the weights' errors",
                            ),
                    )
                    .arg(
                        clap::Arg::new("quiet")
                            .long("quiet")
                            .action(clap::ArgAction::SetTrue)
                            .overrides_with("quiet_twin")
                            .help("print no progress"),
                    )
                    .arg(wolges::twin!(quiet, "no-quiet"))
                    .after_help(wolges::flags::TWINS_HELP),
            )
            .subcommand(
                <SimRecall as clap::Args>::augment_args(clap::Command::new("sim-recall"))
                    .about("on the positions of hasty games, sim each with a bigger field and budget as the reference: how often its best was not among the decision's candidates, and how often it was but lost, with the reference best's static rank"),
            )
            .subcommand(
                <Study as clap::Args>::augment_args(clap::Command::new("study"))
                    .about("play bots knowing a study list, by count or by loss, against the lexicon"),
            )
    }

    fn augment_subcommands_for_update(command: clap::Command) -> clap::Command {
        Self::augment_subcommands(command)
    }

    fn has_subcommand(name: &str) -> bool {
        matches!(
            name,
            "infer-fit" | "openness-moves" | "positional-fit" | "sim-recall" | "study"
        )
    }
}

struct Cli {
    kbwg: bool,
    threads: Option<i64>,
    task: Task,
    game: game_args::GameArgs,
}

// the lab's command line, as clap reads it
impl clap::FromArgMatches for Cli {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        Ok(Self {
            kbwg: matches.get_flag("kbwg"),
            threads: matches.get_one::<i64>("threads").copied(),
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
            .version(wolges::VERSION)
            .after_help(wolges::flags::TWINS_HELP)
            .arg(
                clap::Arg::new("kbwg")
                    .long("kbwg")
                    .action(clap::ArgAction::SetTrue)
                    .overrides_with("kbwg_twin")
                    .help("the word graph is a kbwg"),
            )
            .arg(wolges::twin!(kbwg, "no-kbwg"))
            .arg(
                clap::Arg::new("threads")
                    .long("threads")
                    .value_name("THREADS")
                    .value_parser(clap::value_parser!(i64))
                    .allow_negative_numbers(true)
                    .help(wolges::parallelism::THREADS_HELP),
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
        Task::PositionalFit {
            kwg: kwg_path,
            klv: klv_path,
            out,
            games,
            moves,
            seed,
            seeds,
            quiet,
        } => {
            let kwg = read_kwg(&game_config, &kwg_path, kbwg)?;
            let klv = read_klv(&game_config, &klv_path)?;
            positional_fit(
                game_config,
                kwg,
                klv,
                PositionalFitParams {
                    out,
                    num_games: games,
                    min_moves: moves,
                    seed,
                    num_seeds: seeds.get(),
                    threads,
                    quiet,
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
        Task::Study(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.leave)?;
            let sizes = a
                .sizes
                .split(',')
                .map(|size| size.parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            study_lists(
                game_config,
                kwg,
                klv,
                StudyParams {
                    playability: &a.playability,
                    sizes: &sizes,
                    num_pairs: a.pairs,
                    seed: a.seed,
                    threads,
                    quiet: a.quiet,
                },
            )
        }
    }
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let t0 = std::time::Instant::now();
    let game_config = cli.game.make_game_config()?;
    let threads = cli.threads.map_or_else(
        wolges::parallelism::available,
        wolges::parallelism::requested,
    );
    run(cli.task, game_config, threads, cli.kbwg)?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

// a line of a word file: the word, its count, and its losses (its own, its
// rack's, and its moves')
struct Studied {
    word: bites::Bites,
    count: u64,
    loss: f64,
    rack_loss: f64,
    move_loss: f64,
}

// what study_lists takes beyond the game: the word file, the lists' sizes, the
// number of pairs per list and size, the seed, the threads, and whether it is
// quiet
struct StudyParams<'a> {
    playability: &'a str,
    sizes: &'a [usize],
    num_pairs: u64,
    seed: Option<RunSeed>,
    threads: usize,
    quiet: bool,
}

// find every word of the lexicon that uses all of a rack's tiles, given its
// key (its tiles sorted); tally must be all zeros on entry (a tile's count at
// its index), and is left so
fn rack_words<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    key: &[u8],
    tally: &mut [u8],
    found: &mut Vec<bites::Bites>,
) {
    for &tile in key {
        tally[tile as usize] += 1;
    }
    found.clear();
    let root = kwg.0[0].arc_index();
    words_of_rack(kwg, root, tally, key.len(), &mut Vec::new(), found);
    for &tile in key {
        tally[tile as usize] -= 1;
    }
}

// find the words that use all the tiles a tally holds: from p, a run of the
// dawg's arcs, with left tiles still to place and the word so far
fn words_of_rack<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    mut p: i32,
    tally: &mut [u8],
    left: usize,
    word: &mut Vec<u8>,
    found: &mut Vec<bites::Bites>,
) {
    if p <= 0 {
        return;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            word.push(tile as u8);
            if left == 1 {
                if node.accepts() {
                    found.push(word[..].into());
                }
            } else {
                words_of_rack(kwg, node.arc_index(), tally, left - 1, word, found);
            }
            word.pop();
            tally[tile] += 1;
        }
        if node.is_end() {
            return;
        }
        p += 1;
    }
}

#[inline]
fn study_rack_words<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    rules: &game_config::GameRules,
    key: &[u8],
    (tally, spelled): (&mut [u8], &mut Vec<u8>),
    found: &mut Vec<bites::Bites>,
) {
    match rules {
        game_config::GameRules::Classic => rack_words(kwg, key, tally, found),
        game_config::GameRules::Woadwage => {
            found.clear();
            for &tile in key {
                tally[tile as usize] += 1;
            }
            spelled.clear();
            let root = kwg.0[0].arc_index();
            joined_words_of_rack(kwg, (root, true), tally, key.len(), spelled, found);
            for &tile in key {
                tally[tile as usize] -= 1;
            }
            found.sort_unstable();
            found.dedup();
        }
        game_config::GameRules::Jumbled => {
            found.clear();
            spelled.clear();
            spelled.extend_from_slice(key);
            if lexicon_holds(kwg, false, spelled) {
                found.push(key.into());
            }
        }
        game_config::GameRules::JumbledWoadwage => {
            found.clear();
            for &tile in key {
                tally[tile as usize] += 1;
            }
            spelled.clear();
            spelled.extend_from_slice(key);
            let held = lexicon_holds(kwg, false, spelled)
                || splits_in_two(kwg, kwg.0[0].arc_index(), tally, key.len(), spelled);
            for &tile in key {
                tally[tile as usize] -= 1;
            }
            if held {
                found.push(key.into());
            }
        }
    }
}

fn joined_words_of_rack<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    (mut p, first): (i32, bool),
    tally: &mut [u8],
    left: usize,
    word: &mut Vec<u8>,
    found: &mut Vec<bites::Bites>,
) {
    if p <= 0 {
        return;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            word.push(tile as u8);
            if left == 1 {
                if node.accepts() {
                    found.push(word[..].into());
                }
            } else {
                joined_words_of_rack(kwg, (node.arc_index(), first), tally, left - 1, word, found);
                if first && node.accepts() {
                    let root = kwg.0[0].arc_index();
                    joined_words_of_rack(kwg, (root, false), tally, left - 1, word, found);
                }
            }
            word.pop();
            tally[tile] += 1;
        }
        if node.is_end() {
            return;
        }
        p += 1;
    }
}

fn splits_in_two<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    mut p: i32,
    tally: &mut [u8],
    left: usize,
    rest: &mut Vec<u8>,
) -> bool {
    if p <= 0 || left < 2 {
        return false;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            let found = node.accepts() && {
                rest.clear();
                for (t, &n) in tally.iter().enumerate() {
                    rest.extend(std::iter::repeat_n(t as u8, n as usize));
                }
                lexicon_holds(kwg, false, rest)
            } || splits_in_two(kwg, node.arc_index(), tally, left - 1, rest);
            tally[tile] += 1;
            if found {
                return true;
            }
        }
        if node.is_end() {
            return false;
        }
        p += 1;
    }
}

// make four study lists from a playability run's word file, ranked by count,
// by word loss, by rack loss, and by move loss (highest first, ties by the
// word): the rack list adds racks, each with every word of its tiles in the
// lexicon, until it holds a size's words, and the three word lists take that
// many words. A list's bot plays the best equity among the plays whose words
// it all knows (exchanges, and the pass when nothing else is legal, as they
// come) against the bot of the whole lexicon, both keeping one play, for a
// number of player-swapped pairs per list and size, each pair dealt the same
// for every list, from a seed other than the list run's. Prints each list's
// words, games, and wins, a tie counting half.
fn study_lists<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    params: StudyParams<'_>,
) -> error::Returns<()> {
    let (rows, t0, num_tasks) = study_results(game_config, kwg, klv, params)?;
    let run_identifier = run_stamp();
    let mut csv_out =
        csv::Writer::from_path(claim_output_path(&format!("study-{run_identifier}"))?)?;
    for &(size, name, words, halves, games) in &rows {
        let wins = halves as f64 / 2.0;
        writeln!(
            boxed_stdout_or_stderr(),
            "size {size}: {name}: {words} {}, {wins} of {games} {}, {:.2}%",
            text::plural(&words, "word", "words"),
            text::plural(&games, "game", "games"),
            100.0 * wins / games.max(1) as f64
        )?;
        csv_out.serialize((size, name, words, games, wins))?;
    }
    let secs = t0.elapsed().as_secs();
    writeln!(
        boxed_stdout_or_stderr(),
        "After {secs} {}, played {num_tasks} {} for study-{run_identifier}",
        text::plural(&secs, "second", "seconds"),
        text::plural(&num_tasks, "pair", "pairs")
    )?;
    Ok(())
}

type StudyRows = Vec<(usize, &'static str, usize, u64, u64)>;

fn study_results<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    StudyParams {
        playability,
        sizes,
        num_pairs,
        seed,
        threads,
        quiet,
    }: StudyParams<'_>,
) -> error::Returns<(StudyRows, std::time::Instant, u64)> {
    let rules = game_config.game_rules().clone();
    let jumbled = match rules {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
    };
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let alphabet = game_config.alphabet();
    let reader = alphabet::AlphabetReader::new_for_words(alphabet);
    // the word file's words, each with its count and its losses
    let mut words = Vec::<Studied>::new();
    let mut word = Vec::new();
    let mut csv_in = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(make_reader(playability)?);
    // each line read into the one record
    let mut record = csv::StringRecord::new();
    while csv_in.read_record(&mut record)? {
        if record.len() != 6 {
            return Err("a playability line with its losses has 6 fields".into());
        }
        if record[0].is_empty() {
            continue;
        }
        reader.set_word(&record[0], &mut word)?;
        words.push(Studied {
            word: word[..].into(),
            count: u64::from_str(&record[2])?,
            loss: f64::from_str(&record[3])?,
            rack_loss: f64::from_str(&record[4])?,
            move_loss: f64::from_str(&record[5])?,
        });
    }
    let by = |column: fn(&Studied) -> f64| {
        let mut order = words.iter().collect::<Vec<_>>();
        order.sort_unstable_by(|a, b| {
            column(b)
                .total_cmp(&column(a))
                .then_with(|| a.word.cmp(&b.word))
        });
        order
            .into_iter()
            .map(|w| w.word.clone())
            .collect::<Vec<_>>()
    };
    let by_count = by(|w| w.count as f64);
    let by_loss = by(|w| w.loss);
    let by_move = by(|w| w.move_loss);
    // the racks by rack loss, each once
    let mut racks = Vec::<(bites::Bites, f64)>::new();
    let mut seen = fash::MyHashSet::<bites::Bites>::default();
    let mut key = Vec::new();
    for studied in &words {
        key.clear();
        key.extend_from_slice(&studied.word);
        key.sort_unstable();
        if seen.insert(key[..].into()) {
            racks.push((key[..].into(), studied.rack_loss));
        }
    }
    racks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut lists = Vec::<(usize, &'static str, fash::MyHashSet<bites::Bites>)>::new();
    let mut tally = vec![0u8; alphabet.len() as usize];
    let mut spelled = Vec::new();
    for &size in sizes {
        let mut known = fash::MyHashSet::<bites::Bites>::default();
        let mut found = Vec::new();
        for (key, _) in &racks {
            if known.len() >= size {
                break;
            }
            study_rack_words(&kwg, &rules, key, (&mut tally, &mut spelled), &mut found);
            known.extend(found.drain(..));
        }
        let held = known.len();
        lists.push((size, "rack loss", known));
        for (name, order) in [
            ("count", &by_count),
            ("word loss", &by_loss),
            ("move loss", &by_move),
        ] {
            lists.push((size, name, order.iter().take(held).cloned().collect()));
        }
    }

    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let klv = std::sync::Arc::new(klv);
    let vocab =
        &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)?;
    let num_tasks = lists.len() as u64 * num_pairs;
    let claimed = std::sync::atomic::AtomicU64::new(0);
    let finished = std::sync::atomic::AtomicU64::new(0);
    let reported_secs = std::sync::atomic::AtomicU64::new(0);
    let t0 = std::time::Instant::now();
    // by list: its half wins (a win counts two, a tie one) and its games
    let results = std::thread::scope(|s| -> error::Returns<Vec<(u64, u64)>> {
        let mut handles = Vec::new();
        for _ in 0..threads {
            let (game_config, klv, lists) = (&game_config, &klv, &lists);
            let (claimed, finished, reported_secs) = (&claimed, &finished, &reported_secs);
            let seed = seed.clone();
            handles.push(s.spawn(move || -> error::Returns<Vec<(u64, u64)>> {
                    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                    // the side that knows every word plays only its top plays
                    let mut top_generator = BulkGenerator::new(game_config, false);
                    let mut checker = move_filter::LimitedVocabChecker::new();
                    let mut sorted = Vec::new();
                    let mut game_state = game_state::GameState::new(game_config);
                    let mut saved = game_state.clone();
                    let mut final_scores = vec![0i32; game_config.num_players() as usize];
                    let mut results = vec![(0u64, 0u64); lists.len()];
                    let graphs = vocab;
                    loop {
                        let task = claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if task >= num_tasks {
                            break;
                        }
                        let (list, pair) = ((task / num_pairs) as usize, task % num_pairs);
                        let known = &lists[list].2;
                        let mut rng = GameRng::from_stream(&seed, pair);
                        game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
                        saved.clone_from(&game_state);
                        let saved_rng = rng.copy_state();
                        for swapped in [false, true] {
                            if swapped {
                                game_state.clone_from(&saved);
                                rng = saved_rng.copy_state();
                            }
                            loop {
                                let board_snapshot = &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                                let params = movegen::GenMovesParams {
                                    board_snapshot,
                                    rack: &game_state.current_player().rack,
                                    max_gen: 1,
                                    num_exchanges_by_this_player: game_state
                                        .current_player()
                                        .num_exchanges,
                                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                    dynamic_leaves: None,
                                };
                                let plays = if (game_state.turn == 0) != swapped {
                                    move_generator.gen_moves_filtered(
                                    &params,
                                    movegen::PlacePredicate::Dyn(
                                        &mut |down: bool, lane: i8, idx: i8, word: &[u8], _: equity::Equity| {
                                            checker.words_placed_are_ok(
                                                board_snapshot,
                                                down,
                                                lane,
                                                idx,
                                                word,
                                                |word: &[u8]| {
                                                    if jumbled {
                                                        sorted.clear();
                                                        sorted.extend_from_slice(word);
                                                        sorted.sort_unstable();
                                                        known.contains(&sorted[..])
                                                    } else {
                                                        known.contains(word)
                                                    }
                                                },
                                            )
                                        },
                                    ),
                                    klv::AdjustLeave::Identity,
                                    movegen::EquityPredicate::AcceptAll,
                                )?;
                                    &move_generator.plays[..]
                                } else {
                                    top_generator.gen_moves_unfiltered(&params)?;
                                    top_generator.plays()
                                };
                                game_state.play(
                                    game_config,
                                    &mut rng,
                                    &plays[0].play,
                                )?;
                                match game_state.check_game_ended(game_config, &mut final_scores)? {
                                    game_state::CheckGameEnded::PlayedOut
                                    | game_state::CheckGameEnded::ZeroScores => break,
                                    game_state::CheckGameEnded::NotEnded => {}
                                }
                                game_state.next_turn()?;
                            }
                            let (theirs, whole) = if swapped {
                                (final_scores[1], final_scores[0])
                            } else {
                                (final_scores[0], final_scores[1])
                            };
                            results[list].0 += match theirs.cmp(&whole) {
                                std::cmp::Ordering::Greater => 2,
                                std::cmp::Ordering::Equal => 1,
                                std::cmp::Ordering::Less => 0,
                            };
                            results[list].1 += 1;
                        }
                        let done = finished.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        let secs = t0.elapsed().as_secs();
                        let prev =
                            reported_secs.fetch_max(secs, std::sync::atomic::Ordering::Relaxed);
                        if !quiet && secs > prev {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs}s: {done} of {num_tasks} {}",
                                text::plural(&num_tasks, "pair", "pairs")
                            )
                            .ok();
                        }
                    }
                    Ok(results)
                }));
        }
        let mut all = vec![(0u64, 0u64); lists.len()];
        for handle in handles {
            let results = handle.join().map_err(|_| "a study thread panicked")??;
            for (all, part) in all.iter_mut().zip(results) {
                all.0 += part.0;
                all.1 += part.1;
            }
        }
        Ok(all)
    })?;

    let rows = lists
        .iter()
        .zip(results)
        .map(|((size, name, known), (halves, games))| (*size, *name, known.len(), halves, games))
        .collect();
    Ok((rows, t0, num_tasks))
}

#[derive(Debug, PartialEq)]
struct RecallOne {
    static_rank: Option<usize>,
    in_field: bool,
    chosen: bool,
}

// a sim's decision of the position on a field of this many moves, by a driver
// kept for the run, reseeded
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
    RecallBudget { field, iters }: RecallBudget,
    seed: u64,
) -> error::Returns<movegen::Play> {
    move_picker::gen_simmer_candidates(
        &mut move_filter::GenMoves::Unfiltered,
        move_generator,
        board_snapshot,
        &game_state.current_player().rack,
        game_state.current_player().num_exchanges,
        field,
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
    let seed = seed_or_random(a.seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let mut rng = seed.rng();
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut game_state = game_state::GameState::new(game_config);
    game_state.reset_and_draw_tiles(game_config, &mut rng);
    // who goes first, drawn from the game's own stream, as autoplay draws it
    game_state.turn = rng.random_range(0..game_config.num_players());
    let mut tally = Vec::new();
    let mut final_scores = vec![0i32; game_config.num_players() as usize];
    // the reference's driver and the decision's, made once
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
                positional: None,
                dynamic_root: None,
                turn_time: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                to_win: false,
                infer_leaves: None,
                fresh: None,
            },
        )
    };
    let mut reference_driver = driver(a.reference_iters)?;
    let mut chosen_driver = driver(a.iters)?;
    let mut ranked = Vec::new(); // each position's plays, best first
    let graphs = vocab;
    let t0 = std::time::Instant::now();
    let mut reported_secs = 0;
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
            let secs = t0.elapsed().as_secs();
            if !a.quiet && secs > reported_secs {
                reported_secs = secs;
                writeln!(
                    boxed_stdout_or_stderr(),
                    "After {secs} {}, have decided {} of {} {}",
                    text::plural(&secs, "second", "seconds"),
                    tally.len(),
                    a.positions,
                    text::plural(&a.positions, "position", "positions")
                )?;
            }
        }
        game_state.play(game_config, &mut rng, &static_best)?;
        match game_state.check_game_ended(game_config, &mut final_scores)? {
            game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
            _ => {
                game_state.reset_and_draw_tiles(game_config, &mut rng);
                // who goes first, drawn from the game's own stream, as
                // autoplay draws it
                game_state.turn = rng.random_range(0..game_config.num_players());
            }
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
        // no position has no share to give
        if n == 0 {
            return writeln!(out, "{what}: {k} of {n}");
        }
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
        "decision: {} {}, {} {}; reference: {} {}, {} {}",
        a.field,
        text::plural(&a.field, "move", "moves"),
        a.iters,
        text::plural(&a.iters, "iteration", "iterations"),
        a.reference_field,
        text::plural(&a.reference_field, "move", "moves"),
        a.reference_iters,
        text::plural(&a.reference_iters, "iteration", "iterations")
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

// the likelihood at a fuzz, with its first and second derivatives in ln fuzz
struct FitAt {
    log_likelihood: f64,
    slope: f64,
    curvature: f64,
}

// the log of the chance that each true rack made its move, summed over the
// moves: exp(-gap / fuzz) times the chance to be dealt, over the same for
// every rack the pool could have dealt. At fuzz 0 it is minus infinity once a
// true rack gave up more than the smallest gap. Each rack's log weight w is
// -gap / fuzz, whose derivative in ln fuzz is -w and second derivative w, so a
// move's slope is the mean w over its racks (weighted as they are summed) less
// the true rack's w, and its curvature the true rack's w less that mean and
// less the variance of w
#[inline]
fn fit_at(moves: &[FitMove], buckets: &[(i32, f64)], fuzz: f64) -> FitAt {
    let fuzz = fuzz * f64::from(equity::SCALE);
    let mut at = FitAt {
        log_likelihood: 0.0,
        slope: 0.0,
        curvature: 0.0,
    };
    for m in moves {
        let buckets = &buckets[m.buckets.0..m.buckets.1];
        let g0 = buckets[0].0.max(0);
        // each rack's weight and log weight; a weight of 0 adds nothing, and
        // its log weight (minus infinity at fuzz 0) is left out of the sums
        let weighed = || {
            buckets.iter().filter_map(|&(g, s)| {
                let w = fuzz_ln_weight(g, g0, fuzz);
                let weight = s * w.exp();
                (weight != 0.0).then_some((weight, w))
            })
        };
        let z: f64 = weighed().map(|(weight, _)| weight).sum();
        let mean = weighed().map(|(weight, w)| weight * w).sum::<f64>() / z;
        let variance = weighed()
            .map(|(weight, w)| weight * (w - mean) * (w - mean))
            .sum::<f64>()
            / z;
        let true_w = fuzz_ln_weight(m.true_gap, g0, fuzz);
        at.log_likelihood += m.true_prior.ln() + true_w - z.ln();
        at.slope += mean - true_w;
        at.curvature += true_w - mean - variance;
    }
    at
}

// what infer_fit takes beyond the game; the rollouts a move are given for a
// mover that sims, which alone reads them
struct InferFitParams {
    num_games: u64,
    seed: Option<RunSeed>,
    threads: usize,
    num_sim_iters: Option<u64>,
    mover: PlayerPicker,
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
    let seed = seed_or_random(seed.as_ref())?;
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

    let dyn_ctx = if matches!(
        mover,
        PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot
    ) {
        Some((
            census::AddTable::new_with_threads(&lat, threads, false),
            census::full_rack_values(&lat, &klv)?,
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
        "infer-fit: the mover {}{}, the watcher hasty; {num_games} {}{}",
        picker_name(mover.clone()),
        if matches!(
            mover,
            PlayerPicker::Simmer | PlayerPicker::SimmerDynamicRoot
        ) {
            let iters = num_sim_iters.unwrap_or_default();
            format!(
                " ({iters} {} a move)",
                text::plural(&iters, "rollout", "rollouts")
            )
        } else {
            String::new()
        },
        text::plural(&num_games, "game", "games"),
        if lean { " with the lean arm" } else { "" },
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
            let seed = seed.clone();
            thread_handles.push(s.spawn(move || -> error::Returns<FitMoves> {
                let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                // the watcher's and the hasty mover's moves, only their top
                // plays
                let mut top_generator = BulkGenerator::new(game_config, lean);
                let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
                let mut driver = player_picker(
                    mover,
                    game_config,
                    vocab,
                    klv,
                    PlayerParams {
                        dynamic_leaves: dyn_ref,
                        simmer_params: move_picker::SimmerParams {
                            num_sim_iters: num_sim_iters.unwrap_or_default(),
                            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                            sim_threads: 1,
                            win_pct_table: None,
                            quiet: true,
                            memory: None,
                            positional: None,
                            dynamic_root: None,
                            turn_time: None,
                            endgame_search: None,
                            emptying_search: None,
                            exact_emptying: false,
                            to_win: false,
                            infer_leaves: None,
                            fresh: None,
                        },
                        deft_window: move_picker::DEFAULT_DEFT_WINDOW,
                    },
                );
                let mut game_state = game_state::GameState::new(game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut sheet = Vec::new();
                let (mut movegen_rack, mut blank_deltas) = (Vec::new(), Vec::new());
                let mut placed = vec![0u8; num_letters];
                let mut scorer = play_scorer::PlayScorer::new();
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
                    let mut rng = GameRng::from_stream(&seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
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
                                simmer_driver.reseed_by(
                                    &seed
                                        .wrapping_add(census_mix64(
                                            game_idx
                                                .wrapping_mul(0x9e3779b97f4a7c15)
                                                .wrapping_add(u64::from(num_turns)),
                                        ))
                                        .mixed(),
                                );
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
                                move_tiles_and_value(&mut scorer, &board_snapshot, play, &mut placed)?;
                            let can_exchange =
                                game_config.bag_allows_exchange(game_state.bag.len());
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
                            let weighed = weighed.load(std::sync::atomic::Ordering::Relaxed);
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} {}, have played {} of {num_games} {}, weighed {weighed} {}",
                                text::plural(&secs, "second", "seconds"),
                                finished_games.load(std::sync::atomic::Ordering::Relaxed),
                                text::plural(&num_games, "game", "games"),
                                text::plural(&weighed, "move", "moves"),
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
    let (exchanged, passed) = (count_of(MoveKind::Exchanged), count_of(MoveKind::Passed));
    writeln!(
        std::io::stdout(),
        "{n} {} leaving tiles in the bag ({} placing, {exchanged} {}, {passed} {}) in {:?}",
        text::plural(&n, "move", "moves"),
        count_of(MoveKind::Placed),
        text::plural(&exchanged, "exchange", "exchanges"),
        text::plural(&passed, "pass", "passes"),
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
        "  racks whose best is below the move itself: {num_short} in {short_moves} {}",
        text::plural(&short_moves, "move", "moves")
    )?;
    let prior_only: f64 = moves
        .iter()
        .map(|m| {
            let buckets = &buckets[m.buckets.0..m.buckets.1];
            (m.true_prior / buckets.iter().map(|&(_, s)| s).sum::<f64>()).ln()
        })
        .sum();
    // fuzz is in points; the likeliest is where the slope turns from rising to
    // falling, found by halving the positive floats between 0 and infinity (in
    // the order of their bits, which is theirs) until two adjacent ones hold
    // it
    let (mut lo, mut hi) = (0f64.to_bits(), f64::INFINITY.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fit_at(&moves, &buckets, f64::from_bits(mid)).slope > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (at_lo, at_hi) = (
        fit_at(&moves, &buckets, f64::from_bits(lo)),
        fit_at(&moves, &buckets, f64::from_bits(hi)),
    );
    let (fuzz, at) = if at_lo.log_likelihood > at_hi.log_likelihood {
        (f64::from_bits(lo), at_lo)
    } else {
        (f64::from_bits(hi), at_hi)
    };
    let ll = at.log_likelihood;
    // the likelihood's curvature in ln fuzz at its top gives one standard
    // error; where it is not below 0 there is no top to read it from
    let within = if at.curvature < 0.0 {
        let se = (-1.0 / at.curvature).sqrt();
        format!(
            " ({:.3} to {:.3} within one standard error)",
            fuzz / se.exp(),
            fuzz * se.exp()
        )
    } else {
        String::new()
    };
    let nats = ll / n as f64;
    let bits = (ll - prior_only) / n as f64 / std::f64::consts::LN_2;
    writeln!(
        std::io::stdout(),
        "fuzz {fuzz:.3} {} the likeliest{within}: {nats:.4} {} a move, against {:.4} for the pool alone; the move tells {bits:.3} {} of the rack",
        text::plural(&fuzz, "point is", "points is"),
        text::plural(&nats, "nat", "nats"),
        prior_only / n as f64,
        text::plural(&bits, "bit", "bits"),
    )?;
    if lo == 0f64.to_bits() {
        writeln!(
            std::io::stdout(),
            "  the likelihood falls with any fuzz: the likeliest is none"
        )?;
    } else if hi == f64::INFINITY.to_bits() {
        writeln!(
            std::io::stdout(),
            "  the likelihood rises with the fuzz as far as a float goes"
        )?;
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
    seed: Option<RunSeed>,
    threads: usize,
    window: i32,
    num_candidates: usize,
    quiet: bool,
}

// hasty plays both players; at every move with tiles in the bag, its
// candidates within window of the best (at most num_candidates of them), each
// with the exact openness of the board it leaves for the opponent -- the pool
// the opponent draws from being the tiles off that board less the mover's
// leave -- and the glance counts of that board. Then, over the positions, how
// far the candidates' openness spreads, what the least open one costs and
// saves, and how often each count, and the equity, order the candidates as the
// openness does.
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
    let seed = seed_or_random(seed.as_ref())?;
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
                let seed = seed.clone();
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
                    let mut rng = GameRng::from_stream(&seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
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
                            let weighed = weighed.load(std::sync::atomic::Ordering::Relaxed);
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} {}, have begun {} of {num_games} {}, weighed {weighed} {}",
                                text::plural(&secs, "second", "seconds"),
                                claimed_games.load(std::sync::atomic::Ordering::Relaxed).min(num_games),
                                text::plural(&num_games, "game", "games"),
                                text::plural(&weighed, "position", "positions"),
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
        let within = f64::from(window) / f64::from(equity::SCALE);
        writeln!(
            std::io::stdout(),
            "0 positions with 2 to {num_candidates} {} within {within} {} of the best, in {:?}",
            text::plural(&num_candidates, "candidate", "candidates"),
            text::plural(&within, "point", "points"),
            t0.elapsed(),
        )?;
        return Ok(());
    }
    let points = f64::from(equity::SCALE);
    let num_cands: usize = positions.iter().map(|&(_, start, end)| end - start).sum();
    let within = f64::from(window) / points;
    writeln!(
        std::io::stdout(),
        "{n} {} with 2 to {num_candidates} {} within {within} {} of the best ({:.2} a position), in {:?}",
        text::plural(&n, "position", "positions"),
        text::plural(&num_candidates, "candidate", "candidates"),
        text::plural(&within, "point", "points"),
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
        let cost = cost / n as f64;
        writeln!(
            std::io::stdout(),
            "  the opponent's {name}: spread {:.3} a position; the least open candidate leaves {:.3} less than the best by equity, for {cost:.3} {} of equity",
            spread / n as f64,
            saved / n as f64,
            text::plural(&cost, "point", "points"),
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

// a part's sums over its turns, kept by how many moves a turn weighs (k): a
// move's values less the turn's means, times k, are integers, so their
// products in pairs sum exactly; a fit divides each k's sums by k squared
struct WithinSums {
    columns: usize,
    by_moves: Vec<(usize, MovesSums)>, // by k, the fewest moves first
    rows: u64,
    positions: u64,
}

struct MovesSums {
    xx: Vec<i128>,
    xy: Vec<i128>,
    yy: i128,
}

struct WithinScratch {
    column_sums: Vec<i64>,
    nonzero: Vec<(usize, i128)>,
}

impl WithinSums {
    fn new(columns: usize) -> Self {
        Self {
            columns,
            by_moves: Vec::new(),
            rows: 0,
            positions: 0,
        }
    }

    // the sums of the turns weighing k moves, empty until one is added
    #[inline]
    fn of_moves(&mut self, k: usize) -> &mut MovesSums {
        let n = self.columns;
        let at = match self.by_moves.binary_search_by_key(&k, |&(moves, _)| moves) {
            Ok(at) => at,
            Err(at) => {
                let empty = MovesSums {
                    xx: vec![0; n * n],
                    xy: vec![0; n],
                    yy: 0,
                };
                self.by_moves.insert(at, (k, empty));
                at
            }
        };
        &mut self.by_moves[at].1
    }

    fn add(&mut self, other: &Self) {
        for (k, theirs) in &other.by_moves {
            let ours = self.of_moves(*k);
            for (sum, part) in ours.xx.iter_mut().zip(&theirs.xx) {
                *sum += part;
            }
            for (sum, part) in ours.xy.iter_mut().zip(&theirs.xy) {
                *sum += part;
            }
            ours.yy += theirs.yy;
        }
        self.rows += other.rows;
        self.positions += other.positions;
    }

    #[inline]
    fn add_position(&mut self, xs: &[i64], ys: &[i64], scratch: &mut WithinScratch) {
        let n = self.columns;
        let k = ys.len();
        debug_assert!(k > 0 && xs.len() == k * n);
        let WithinScratch {
            column_sums,
            nonzero,
        } = scratch;
        column_sums.clear();
        column_sums.resize(n, 0);
        for row in xs.chunks_exact(n) {
            for (sum, &x) in column_sums.iter_mut().zip(row) {
                *sum += x;
            }
        }
        let y_sum = ys.iter().sum::<i64>() as i128;
        let times = k as i128;
        let sums = self.of_moves(k);
        for (row, &y) in xs.chunks_exact(n).zip(ys) {
            nonzero.clear();
            nonzero.extend((row.iter().zip(column_sums.iter()).enumerate()).filter_map(
                |(j, (&x, &sum))| {
                    let d = times * x as i128 - sum as i128;
                    (d != 0).then_some((j, d))
                },
            ));
            let dy = times * y as i128 - y_sum;
            for (at, &(a, da)) in nonzero.iter().enumerate() {
                sums.xy[a] += da * dy;
                for &(b, db) in &nonzero[at..] {
                    sums.xx[a * n + b] += da * db;
                }
            }
            sums.yy += dy * dy;
        }
        self.rows += k as u64;
        self.positions += 1;
    }
}

struct WithinFit {
    weights: Vec<f64>,
    varies: Vec<bool>,
    errors: Vec<f64>,
    shares: Vec<f64>,
}

// the fit of a part's sums, or the first column that is a sum of the columns
// before it
#[inline]
fn fit_within(sums: &WithinSums) -> Result<WithinFit, usize> {
    let n = sums.columns;
    // the turns' values less their means, multiplied in pairs and summed: each
    // k's exact sums divided by k squared, the fewest moves first
    let (mut sum_xx, mut sum_xy, mut sum_yy) = (vec![0.0f64; n * n], vec![0.0f64; n], 0.0f64);
    for (k, part) in &sums.by_moves {
        let square = *k as f64 * *k as f64;
        for (to, &from) in sum_xx.iter_mut().zip(&part.xx) {
            *to += from as f64 / square;
        }
        for (to, &from) in sum_xy.iter_mut().zip(&part.xy) {
            *to += from as f64 / square;
        }
        sum_yy += part.yy as f64 / square;
    }
    let varies = (0..n).map(|j| sum_xx[j * n + j] != 0.0).collect::<Vec<_>>();
    let on = (0..n).filter(|&j| varies[j]).collect::<Vec<_>>();
    let m = on.len();
    let table = |a: usize, b: usize| sum_xx[a.min(b) * n + a.max(b)];
    // the Cholesky factor of the table of the columns that vary, row by row
    let mut lower = vec![0.0f64; m * m];
    let mut shares = vec![0.0f64; n];
    for j in 0..m {
        let own = table(on[j], on[j]);
        let rest = own - (0..j).map(|k| lower[j * m + k].powi(2)).sum::<f64>();
        if rest <= 0.0 {
            return Err(on[j]);
        }
        shares[on[j]] = rest / own;
        lower[j * m + j] = rest.sqrt();
        for i in j + 1..m {
            let dot = (0..j)
                .map(|k| lower[i * m + k] * lower[j * m + k])
                .sum::<f64>();
            lower[i * m + j] = (table(on[i], on[j]) - dot) / lower[j * m + j];
        }
    }
    let xy = on.iter().map(|&j| sum_xy[j]).collect::<Vec<_>>();
    let mut solved = vec![0.0f64; m];
    for i in 0..m {
        let dot = (0..i).map(|k| lower[i * m + k] * solved[k]).sum::<f64>();
        solved[i] = (xy[i] - dot) / lower[i * m + i];
    }
    for i in (0..m).rev() {
        let dot = (i + 1..m)
            .map(|k| lower[k * m + i] * solved[k])
            .sum::<f64>();
        solved[i] = (solved[i] - dot) / lower[i * m + i];
    }
    let left = sum_yy - solved.iter().zip(&xy).map(|(w, v)| w * v).sum::<f64>();
    let variance = left / (sums.rows as f64 - sums.positions as f64 - m as f64);
    let mut weights = vec![0.0f64; n];
    let mut errors = vec![f64::NAN; n];
    let mut column = vec![0.0f64; m];
    for j in 0..m {
        weights[on[j]] = solved[j];
        // the inverse's diagonal: the squared length of the inverse factor's
        // column j
        column.iter_mut().for_each(|v| *v = 0.0);
        for i in j..m {
            let dot = (j..i).map(|k| lower[i * m + k] * column[k]).sum::<f64>();
            column[i] = ((i == j) as u8 as f64 - dot) / lower[i * m + i];
        }
        errors[on[j]] = (variance * column.iter().map(|v| v * v).sum::<f64>()).sqrt();
    }
    Ok(WithinFit {
        weights,
        varies,
        errors,
        shares,
    })
}

// the number and name of a column the fit cannot tell apart from the columns
// before it
fn sum_of_before(columns: &PositionalColumns, column: usize) -> String {
    format!(
        "column {column} ({}) is a sum of the columns before it",
        columns.name(column)
    )
}

// the error when the pooled fit cannot tell a column apart from the columns
// before it
fn cannot_fit(columns: &PositionalColumns, column: usize) -> String {
    format!(
        "positional-fit: {}: these games cannot tell it apart; play more games",
        sum_of_before(columns, column)
    )
}

#[inline]
fn play_out_hasty<N: kwg::Node, L: kwg::Node>(
    generator: &mut CompareMoveGenerator<false>,
    (game_config, graphs, klv): PositionalTables<'_, N, L>,
    state: &mut game_state::GameState,
    rng: &mut GameRng,
    first: &movegen::Play,
    final_scores: &mut [i32],
) -> error::Returns<()> {
    state.play(game_config, rng, first)?;
    while matches!(
        state.check_game_ended(game_config, final_scores)?,
        game_state::CheckGameEnded::NotEnded
    ) {
        state.next_turn()?;
        let board_snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, game_config, graphs, klv);
        let play = generator.best(&compare_hasty_params(
            &board_snapshot,
            state.current_player(),
        ))?;
        state.play(game_config, rng, play)?;
    }
    Ok(())
}

struct PositionalColumns {
    kinds: Vec<(i8, i8)>, // the layout's premium kinds, the most first
    rack_size: usize,
}

impl PositionalColumns {
    #[inline(always)]
    fn premium(&self) -> usize {
        self.kinds.len() * self.rack_size
    }

    #[inline(always)]
    fn count(&self) -> usize {
        self.premium() + 3 * self.rack_size + 1
    }

    #[inline(always)]
    fn of(&self, (word, letter, reach): (i8, i8, u8)) -> Option<usize> {
        (self.kinds.iter().position(|&kind| kind == (word, letter)))
            .map(|k| k * self.rack_size + reach as usize - 1)
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.premium()
    }

    #[inline(always)]
    fn exchange(&self) -> usize {
        self.premium() + 1
    }

    #[inline(always)]
    fn tiles(&self, placed: usize) -> usize {
        self.premium() + placed
    }

    #[inline(always)]
    fn bag(&self, after: i64) -> usize {
        (self.premium() as i64 + 2 * self.rack_size as i64 + after) as usize
    }

    fn name(&self, j: usize) -> String {
        let (premium, rack_size) = (self.premium(), self.rack_size);
        if j < premium {
            let (word, letter) = self.kinds[j / rack_size];
            format!("premium {word} {letter} at reach {}", j % rack_size + 1)
        } else if j == self.lanes() {
            "bingo lanes".to_string()
        } else if j == self.exchange() {
            "an exchange or a pass".to_string()
        } else if j <= premium + rack_size {
            format!(
                "{} {} placed",
                j - premium,
                text::plural(&(j - premium), "tile", "tiles")
            )
        } else {
            let after = j as i64 - premium as i64 - 2 * rack_size as i64;
            format!("{after} in the bag after")
        }
    }
}

struct PositionalWork {
    hasty: CompareMoveGenerator<false>,
    copy: game_state::GameState,
    final_scores: Vec<i32>,
    after: Vec<u8>,
    reach: Vec<u8>,
    before: Vec<i64>,
    xs: Vec<i64>,
    ys: Vec<i64>,
}

type PositionalTables<'a, N, L> = (
    &'a game_config::GameConfig,
    &'a wolges::movegen::Vocab<N>,
    &'a klv::Klv<L>,
);

#[inline]
fn positional_rows<N: kwg::Node, L: kwg::Node>(
    columns: &PositionalColumns,
    tables: PositionalTables<'_, N, L>,
    (state, rng): (&game_state::GameState, &GameRng),
    plays: &[movegen::ValuedMove],
    work: &mut PositionalWork,
) -> error::Returns<()> {
    let game_config = tables.0;
    let n = columns.count();
    let (bag, mover) = (state.bag.len() as i64, state.turn as usize);
    let PositionalWork {
        hasty,
        copy,
        final_scores,
        after,
        reach,
        before,
        xs,
        ys,
    } = work;
    reach_into(game_config, &state.board_tiles, reach);
    before.clear();
    before.resize(columns.premium(), 0);
    for key in premium_reaches(game_config, reach) {
        if let Some(c) = columns.of(key) {
            before[c] += 1;
        }
    }
    let lanes_before = glance_at(game_config, &state.board_tiles).bingo_lanes as i64;
    let spread_before = game_state::lead_over_best_opponent(
        mover,
        (state.players.iter()).map(|player| i64::from(player.score.raw())),
    );
    xs.clear();
    xs.resize(plays.len() * n, 0);
    ys.clear();
    for (m, row) in plays.iter().zip(xs.chunks_exact_mut(n)) {
        board_after(game_config, &state.board_tiles, &m.play, after);
        reach_into(game_config, after, reach);
        for key in premium_reaches(game_config, reach) {
            if let Some(c) = columns.of(key) {
                row[c] += 1;
            }
        }
        for (x, count) in row.iter_mut().zip(before.iter()) {
            *x -= count;
        }
        row[columns.lanes()] = glance_at(game_config, after).bingo_lanes as i64 - lanes_before;
        let placed = match &m.play {
            movegen::Play::Exchange { .. } => {
                row[columns.exchange()] = 1;
                0
            }
            movegen::Play::Place { word, .. } => word.iter().filter(|&&tile| tile != 0).count(),
        };
        if placed >= 2 {
            row[columns.tiles(placed)] = 1;
        }
        let bag_after = bag - placed as i64;
        if bag_after <= columns.rack_size as i64 {
            row[columns.bag(bag_after)] = 1;
        }
        copy.clone_from(state);
        let mut copy_rng = rng.copy_state();
        play_out_hasty(hasty, tables, copy, &mut copy_rng, &m.play, final_scores)?;
        let spread =
            game_state::lead_over_best_opponent(mover, final_scores.iter().map(|&s| i64::from(s)));
        ys.push(spread - spread_before - m.equity.raw() as i64);
    }
    Ok(())
}

struct PositionalFitParams {
    out: String,
    num_games: u64,
    min_moves: usize,
    seed: Option<RunSeed>,
    num_seeds: u64,
    threads: usize,
    quiet: bool,
}

#[inline]
fn positional_fit<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    PositionalFitParams {
        out,
        num_games,
        min_moves,
        seed,
        num_seeds,
        threads,
        quiet,
    }: PositionalFitParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed.as_ref())?;
    use_writer(&out);
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let rack_size = game_config.rack_size() as usize;
    let mut kinds = (game_config.board_layout().premiums().iter())
        .map(|premium| (premium.word_multiplier, premium.tile_multiplier))
        .filter(|&kind| kind != (1, 1) && kind != (0, 0))
        .collect::<Vec<_>>();
    kinds.sort_unstable_by(|a, b| b.cmp(a));
    kinds.dedup();
    let columns = PositionalColumns { kinds, rack_size };
    let most_in_bag = (game_config.alphabet().num_tiles() as usize)
        .saturating_sub(game_config.num_players() as usize * rack_size);
    let num_bands = most_in_bag.div_ceil(rack_size).max(1);
    let vocab =
        &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)?;
    let t0 = std::time::Instant::now();
    let total_games = num_seeds * num_games;
    let claimed = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    let parts = num_seeds as usize * num_bands;
    // each part's sums, shared by the threads: exact, so in any order
    let sums = (0..parts)
        .map(|_| std::sync::Mutex::new(WithinSums::new(columns.count())))
        .collect::<Vec<_>>();
    let seed = seed.clone();
    std::thread::scope(|s| -> error::Returns<()> {
        let mut thread_handles = Vec::new();
        for _ in 0..threads {
            let tables = (&game_config, vocab, &klv);
            let (claimed, tick, weighed, columns) = (&claimed, &tick, &weighed, &columns);
            let sums = &sums;
            let seed = seed.clone();
            thread_handles.push(s.spawn(move || -> error::Returns<()> {
                let (game_config, _, klv) = tables;
                let mut candidates = movegen::KurniaMoveGenerator::new(game_config);
                let mut game_state = game_state::GameState::new(game_config);
                let mut work = PositionalWork {
                    hasty: CompareMoveGenerator::<false>::new(game_config),
                    copy: game_state.clone(),
                    final_scores: vec![0; game_config.num_players() as usize],
                    after: Vec::new(),
                    reach: Vec::new(),
                    before: Vec::new(),
                    xs: Vec::new(),
                    ys: Vec::new(),
                };
                let mut within = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
                let mut play = None::<movegen::Play>;
                let graphs = vocab;
                loop {
                    let job = claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if job >= total_games {
                        break;
                    }
                    let (seed_at, game) = (job / num_games, job % num_games);
                    let mut rng = GameRng::from_stream(&seed.wrapping_add(seed_at), game);
                    game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
                    loop {
                        let bag = game_state.bag.len();
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        let player = game_state.current_player();
                        if bag > 0 {
                            move_picker::gen_deft_window(
                                &mut candidates,
                                &board_snapshot,
                                (&player.rack, player.num_exchanges),
                                (move_picker::DEFAULT_DEFT_WINDOW, min_moves),
                            )?;
                            if candidates.plays.len() >= 2 {
                                let at = (&game_state, &rng);
                                positional_rows(columns, tables, at, &candidates.plays, &mut work)?;
                                let band = ((bag - 1) / rack_size).min(num_bands - 1);
                                sums[seed_at as usize * num_bands + band]
                                    .lock()
                                    .map_err(|_| "a positional-fit thread panicked")?
                                    .add_position(&work.xs, &work.ys, &mut within);
                                weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        let params = compare_hasty_params(&board_snapshot, player);
                        let best = work.hasty.best(&params)?;
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(best);
                                play
                            }
                            None => play.insert(best.clone()),
                        };
                        game_state.play(game_config, &mut rng, play)?;
                        match game_state.check_game_ended(game_config, &mut work.final_scores)? {
                            game_state::CheckGameEnded::PlayedOut
                            | game_state::CheckGameEnded::ZeroScores => break,
                            game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
                        }
                    }
                    let secs = t0.elapsed().as_secs();
                    if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs
                    {
                        let weighed = weighed.load(std::sync::atomic::Ordering::Relaxed);
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "After {secs} {}, have begun {} of {total_games} {}, weighed {weighed} {}",
                            text::plural(&secs, "second", "seconds"),
                            claimed.load(std::sync::atomic::Ordering::Relaxed).min(total_games),
                            text::plural(&total_games, "game", "games"),
                            text::plural(&weighed, "position", "positions"),
                        )
                        .ok();
                    }
                }
                Ok(())
            }));
        }
        for handle in thread_handles {
            handle
                .join()
                .map_err(|_| "a positional-fit thread panicked")??;
        }
        Ok(())
    })?;
    let sums = (sums.into_iter())
        .map(|part| part.into_inner())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "a positional-fit thread panicked")?;
    let n = columns.count();
    let mut by_seed = (0..num_seeds as usize)
        .map(|_| WithinSums::new(n))
        .collect::<Vec<_>>();
    let mut by_band = (0..num_bands)
        .map(|_| WithinSums::new(n))
        .collect::<Vec<_>>();
    let mut pooled = WithinSums::new(n);
    for (i, part) in sums.iter().enumerate() {
        by_seed[i / num_bands].add(part);
        by_band[i % num_bands].add(part);
        pooled.add(part);
    }
    let fit = fit_within(&pooled).map_err(|column| cannot_fit(&columns, column))?;
    let seed_fits = (by_seed.iter())
        .filter_map(|part| fit_within(part).ok())
        .collect::<Vec<_>>();
    let points = equity::SCALE as f64;
    writeln!(
        boxed_stdout_or_stderr(),
        "{num_games} {} on each of {num_seeds} {} from {seed}: {} {}, {} {}, in {:?}",
        text::plural(&num_games, "game", "games"),
        text::plural(&num_seeds, "seed", "seeds"),
        pooled.positions,
        text::plural(&pooled.positions, "position", "positions"),
        pooled.rows,
        text::plural(&pooled.rows, "move", "moves"),
        t0.elapsed(),
    )?;
    writeln!(
        boxed_stdout_or_stderr(),
        "each column's weight in points, its error by the spread of the seeds' own fits and by least squares, and the share of its variation the columns before it leave"
    )?;
    for j in 0..n {
        let theirs = (seed_fits.iter())
            .filter(|seed_fit| seed_fit.varies[j])
            .map(|seed_fit| seed_fit.weights[j])
            .collect::<Vec<_>>();
        let spread = if theirs.len() >= 2 {
            let count = theirs.len() as f64;
            let mean = theirs.iter().sum::<f64>() / count;
            let variance = theirs.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / (count - 1.0);
            (variance / count).sqrt()
        } else {
            f64::NAN
        };
        writeln!(
            boxed_stdout_or_stderr(),
            "  {:<28} {:>+10.3} {:>9.3} {:>9.3} {:>7.4}{}",
            columns.name(j),
            fit.weights[j] / points,
            spread / points,
            fit.errors[j] / points,
            fit.shares[j],
            if theirs.len() as u64 == num_seeds {
                String::new()
            } else {
                format!(
                    " ({} of the seeds' fits {} it)",
                    theirs.len(),
                    text::plural(&theirs.len(), "varies", "vary")
                )
            },
        )?;
    }
    for (band, part) in by_band.iter().enumerate() {
        if part.positions == 0 {
            continue;
        }
        let (lo, hi) = (band * rack_size + 1, (band + 1) * rack_size);
        match fit_within(part) {
            Err(column) => writeln!(
                boxed_stdout_or_stderr(),
                "with {lo} to {hi} in the bag before the move: {} {}, no fit: {}",
                part.positions,
                text::plural(&part.positions, "position", "positions"),
                sum_of_before(&columns, column),
            )?,
            Ok(band_fit) => {
                writeln!(
                    boxed_stdout_or_stderr(),
                    "with {lo} to {hi} in the bag before the move: {} {}; the premium weights in points by reach, 1 to {rack_size}",
                    part.positions,
                    text::plural(&part.positions, "position", "positions"),
                )?;
                for (k, &(word, letter)) in columns.kinds.iter().enumerate() {
                    let mut line = format!("  {word} {letter}");
                    for weight in &band_fit.weights[k * rack_size..(k + 1) * rack_size] {
                        write!(line, " {:+.3}", weight / points).ok();
                    }
                    writeln!(boxed_stdout_or_stderr(), "{line}")?;
                }
            }
        }
    }
    let mut text = String::new();
    writeln!(text, "# word multiplier, letter multiplier, reach, points").ok();
    for (k, &(word, letter)) in columns.kinds.iter().enumerate() {
        for (r, weight) in fit.weights[k * rack_size..(k + 1) * rack_size]
            .iter()
            .enumerate()
        {
            let millipoints = weight.round() as i64;
            writeln!(
                text,
                "{word} {letter} {} {:.3}",
                r + 1,
                millipoints as f64 / points
            )
            .ok();
        }
    }
    let path = write_whole(&out, text.as_bytes())?;
    writeln!(
        boxed_stdout_or_stderr(),
        "wrote {}",
        error::ShellWord(&path)
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wolges::{board_layout, build};

    #[test]
    fn study_plays_its_games_under_every_rules() {
        let mut words = [
            "AE", "AI", "AN", "AR", "AS", "AT", "EA", "EN", "ER", "ES", "ET", "IN", "IS", "IT",
            "NA", "NE", "NO", "ON", "OR", "OS", "RE", "SO", "TA", "TE", "TI", "TO", "ANT", "ATE",
            "EAT", "EON", "ERA", "ETA", "ION", "ITS", "NET", "NIT", "NOR", "NOT", "ONE", "ORE",
            "RAN", "RAT", "ROE", "SAT", "SEA", "SET", "SIT", "TAN", "TEA", "TEN", "TIE", "TIN",
            "TOE", "TON", "NOTE", "RAIN", "RATE", "REST", "SEAT", "STAR", "TEAR", "TONE", "STONE",
            "TEARS",
        ]
        .iter()
        .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let gaddawg = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let alphagrams = build::make_alphagrams(&words).unwrap();
        let alphadawg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &alphagrams,
        )
        .unwrap();
        let dir = format!(
            "{}/target/study_variants-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/playability");
        // racks of five, so that each game's plays are few
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let classic = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 5,
            ..english
        });
        let spelled = |list: &[bites::Bites]| {
            list.iter()
                .enumerate()
                .map(|(i, word)| {
                    let word = word
                        .iter()
                        .map(|&t| (b'A' + t - 1) as char)
                        .collect::<String>();
                    format!("{word},0,{},{}.5,{}.25,{}.75\n", i + 1, i % 7, i % 5, i % 3)
                })
                .collect::<String>()
        };
        let joined = [&[1u8, 20, 1, 20][..], &[20, 15, 1, 20]]
            .iter()
            .map(|&word| word.into())
            .collect::<Vec<bites::Bites>>();
        let jumbled_joined = build::make_alphagrams(&joined).unwrap();
        for (rules, game_config, kwg_bytes, file, joins) in [
            ("classic", classic.clone(), &gaddawg, spelled(&words), None),
            (
                "jumbled",
                classic.jumbled(),
                &alphadawg,
                spelled(&alphagrams),
                None,
            ),
            (
                "woadwage",
                classic.woadwage(),
                &gaddawg,
                spelled(&[&words[..], &joined[..]].concat()),
                Some(&joined[0]),
            ),
            (
                "jumbled woadwage",
                classic.jumbled_woadwage(),
                &alphadawg,
                spelled(&[&alphagrams[..], &jumbled_joined[..]].concat()),
                Some(&jumbled_joined[0]),
            ),
        ] {
            std::fs::write(&path, file).unwrap();
            let kwg = kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap();
            let mut tally = vec![0u8; game_config.alphabet().len() as usize];
            let (mut found, mut spelled) = (Vec::new(), Vec::new());
            let mut key = vec![1u8, 5, 20];
            study_rack_words(
                &kwg,
                game_config.game_rules(),
                &key,
                (&mut tally, &mut spelled),
                &mut found,
            );
            found.sort_unstable();
            let want: Vec<bites::Bites> = match game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                    vec![
                        [1u8, 20, 5][..].into(),
                        [5, 1, 20][..].into(),
                        [5, 20, 1][..].into(),
                        [20, 5, 1][..].into(),
                    ]
                }
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                    vec![key[..].into()]
                }
            };
            assert_eq!(found, want, "{rules}");
            if let Some(joined) = joins {
                key.clear();
                key.extend_from_slice(joined);
                key.sort_unstable();
                study_rack_words(
                    &kwg,
                    game_config.game_rules(),
                    &key,
                    (&mut tally, &mut spelled),
                    &mut found,
                );
                assert!(found.contains(joined), "{rules}");
                study_rack_words(
                    &kwg,
                    classic.game_rules(),
                    &key,
                    (&mut tally, &mut spelled),
                    &mut found,
                );
                assert!(!found.contains(joined), "{rules}");
            }
            assert!(tally.iter().all(|&n| n == 0), "{rules}");
            let study = |game_config: game_config::GameConfig| {
                study_results(
                    game_config,
                    kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                    read_klv(&classic, "-").unwrap(),
                    StudyParams {
                        playability: &path,
                        sizes: &[4],
                        num_pairs: 1,
                        seed: Some(RunSeed::Short(2)),
                        threads: 2,
                        quiet: true,
                    },
                )
                .unwrap()
            };
            let (rows, _, num_tasks) = study(game_config);
            assert_eq!(num_tasks, 4, "{rules}");
            assert_eq!(rows.len(), 4, "{rules}");
            for &(size, name, held, halves, games) in &rows {
                assert_eq!(games, 2, "{rules} {size} {name}");
                assert!(halves <= 2 * games, "{rules} {size} {name}");
                assert!(held > 0, "{rules} {size} {name}");
            }
            if rules != "classic" {
                let (classic_rows, _, _) = study(classic.clone());
                let halves = |rows: &StudyRows| rows.iter().map(|row| row.3).collect::<Vec<_>>();
                assert_ne!(halves(&rows), halves(&classic_rows), "{rules}");
            }
        }
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    #[inline]
    fn rack_words_finds_every_word_of_its_tiles() {
        // A, E, and T are 1, 5, and 20
        let mut words = [
            &[1u8, 20][..],
            &[20, 1],
            &[1, 20, 5],
            &[5, 1, 20],
            &[20, 5, 1],
        ]
        .iter()
        .map(|&word| word.into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap();
        let mut tally = [0u8; 27];
        let mut found = |key: &[u8]| {
            let mut found = Vec::new();
            rack_words(&kwg, key, &mut tally, &mut found);
            assert!(tally.iter().all(|&n| n == 0));
            found.iter().map(|word| word.to_vec()).collect::<Vec<_>>()
        };
        assert_eq!(found(&[1, 20]), [vec![1, 20], vec![20, 1]]);
        assert_eq!(
            found(&[1, 5, 20]),
            [vec![1, 20, 5], vec![5, 1, 20], vec![20, 5, 1]]
        );
        assert!(found(&[5, 5]).is_empty());
    }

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
            seed: Some(RunSeed::Short(1)),
            iters: 32,
            field,
            reference_iters: 64,
            reference_field: field,
            lean: false,
            quiet: true,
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
        assert!((fit_at(&moves, &buckets, 1.0).log_likelihood - want).abs() < 1e-12);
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
            fit_at(&[fit_move(1_000)], &buckets, 0.0).log_likelihood,
            f64::NEG_INFINITY
        );
        assert_eq!(
            fit_at(&[fit_move(0), fit_move(1_000)], &buckets, 0.0).log_likelihood,
            f64::NEG_INFINITY
        );
        // at the smallest gap, the true rack's share of the racks there
        assert!((fit_at(&[fit_move(0)], &buckets, 0.0).log_likelihood - 0.5f64.ln()).abs() < 1e-12);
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
                seed: Some(RunSeed::Short(1)),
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

    #[test]
    fn positional_fit_runs_on_a_board_with_no_premium_square() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            board_layout: board_layout::BoardLayout::new_static_from_text(
                "|     |\n|     |\n|     |\n|     |\n|     |\nstar 2 2\n",
            )
            .unwrap(),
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
            "{}/target/positional_fit-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let out = format!("{dir}/fit");
        positional_fit(
            game_config,
            kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
            klv::Klv::<kwg::Node24>::empty().unwrap(),
            PositionalFitParams {
                out: out.clone(),
                num_games: 1,
                min_moves: 2,
                seed: Some(RunSeed::Short(1)),
                num_seeds: 1,
                threads: 1,
                quiet: true,
            },
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            "# word multiplier, letter multiplier, reach, points\n"
        );
        std::fs::remove_file(&out).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // whether two parts' sums are the same, number of moves by number of moves
    fn same_sums(a: &WithinSums, b: &WithinSums) -> bool {
        (a.rows, a.positions) == (b.rows, b.positions)
            && a.by_moves.len() == b.by_moves.len()
            && (a.by_moves.iter().zip(&b.by_moves))
                .all(|((k, x), (l, y))| k == l && x.xx == y.xx && x.xy == y.xy && x.yy == y.yy)
    }

    // the rows of a position, its moves' values in three columns and how each
    // did, from the weights 2 and -3 and the position's own offset
    fn rows_of(position: i64, moves: usize) -> (Vec<i64>, Vec<i64>) {
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for i in 0..moves as i64 {
            let (a, b) = ((i * 7 + position) % 5, (i * i + 2 * position) % 4);
            xs.extend([a, b, position]);
            ys.push(1000 * position + 2 * a - 3 * b);
        }
        (xs, ys)
    }

    #[test]
    fn a_fit_within_positions_finds_the_weights_its_rows_were_made_with() {
        let mut sums = WithinSums::new(3);
        let mut scratch = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
        // as many moves as a position has, however many
        for position in 0..60i64 {
            let (xs, ys) = rows_of(position, 2 + position as usize % 29);
            sums.add_position(&xs, &ys, &mut scratch);
        }
        assert!(sums.by_moves.iter().any(|&(k, _)| k > 16));
        let fit = fit_within(&sums).unwrap();
        assert!((fit.weights[0] - 2.0).abs() < 1e-9, "{}", fit.weights[0]);
        assert!((fit.weights[1] + 3.0).abs() < 1e-9, "{}", fit.weights[1]);
        assert_eq!((fit.weights[2], fit.varies[2]), (0.0, false));
        let mut orders = (WithinSums::new(3), WithinSums::new(3));
        orders
            .0
            .add_position(&[1, 0, 0, 0, 1, 0], &[5, 7], &mut scratch);
        orders
            .1
            .add_position(&[0, 1, 0, 1, 0, 0], &[7, 5], &mut scratch);
        assert!(same_sums(&orders.0, &orders.1));
    }

    #[test]
    fn a_fit_within_positions_says_which_column_it_cannot_tell_apart() {
        let mut sums = WithinSums::new(2);
        let mut scratch = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
        sums.add_position(&[0, 0, 0, 0, 2, 2, 2, 2], &[1, 2, 3, 4], &mut scratch);
        assert!(matches!(fit_within(&sums), Err(1)));
        let columns = PositionalColumns {
            kinds: vec![(3, 1)],
            rack_size: 5,
        };
        assert_eq!(
            cannot_fit(&columns, columns.bag(-2)),
            "positional-fit: column 13 (-2 in the bag after) is a sum of the columns before it: these games cannot tell it apart; play more games"
        );
        assert_eq!(
            sum_of_before(&columns, columns.of((3, 1, 2)).unwrap()),
            "column 1 (premium 3 1 at reach 2) is a sum of the columns before it"
        );
    }

    // the sums are exact, so the positions give the same ones whichever part
    // each is added to and in whatever order the parts are added up
    #[test]
    fn within_sums_are_the_same_however_the_positions_are_split() {
        let mut scratch = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
        let mut whole = WithinSums::new(3);
        let mut halves = (WithinSums::new(3), WithinSums::new(3));
        for position in 0..40i64 {
            let (xs, ys) = rows_of(position, 2 + (position as usize * 5) % 13);
            whole.add_position(&xs, &ys, &mut scratch);
            let half = if position % 3 == 0 {
                &mut halves.0
            } else {
                &mut halves.1
            };
            half.add_position(&xs, &ys, &mut scratch);
        }
        let (mut forward, mut backward) = (WithinSums::new(3), WithinSums::new(3));
        forward.add(&halves.0);
        forward.add(&halves.1);
        backward.add(&halves.1);
        backward.add(&halves.0);
        assert!(same_sums(&whole, &forward) && same_sums(&whole, &backward));
    }
}
