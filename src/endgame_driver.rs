// Copyright (C) 2020-2027 Andy Kurnia.

use super::game_kind::{GameKind, ScorerOf, Words};
use super::leave::{LeaveKind, WordGraphFormat};
use super::movegen::Moves;
use super::play_scorer::Scores;
use super::{
    alphabet, bites, build, display, endgame, endgame_watch, equity, error, flags, game_args,
    game_config, klv, kwg, movegen, parallelism, text, whole_file,
};
use std::io::Write;

static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
// where a line goes beside an output named by filename: stdout, or stderr when
// that output is "-" (stdout)
fn stdout_unless_dash(filename: &str) -> Box<dyn std::io::Write> {
    if filename == "-" {
        Box::new(std::io::stderr())
    } else {
        Box::new(std::io::stdout())
    }
}

fn make_writer(filename: &str) -> std::io::Result<whole_file::Output> {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    whole_file::Output::create(filename)
}

// bytes written whole to filename, as make_writer writes
#[inline]
fn write_out(filename: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut out = make_writer(filename)?;
    out.write_all(bytes)?;
    out.done()
}

#[inline]
fn boxed_stdout_or_stderr() -> Box<dyn std::io::Write> {
    if USED_STDOUT.load(std::sync::atomic::Ordering::Relaxed) {
        Box::new(std::io::stderr()) as Box<dyn std::io::Write>
    } else {
        Box::new(std::io::stdout())
    }
}

// a position to solve: your rack, and the tiles on the board, by square
pub struct Question {
    pub lexicon: String,
    pub rack: Vec<u8>,
    pub board_tiles: Vec<u8>,
}

impl Question {
    #[inline(always)]
    pub fn from_fen(
        game_config: &game_config::GameConfig,
        lexicon: &str,
        fen_str: &str,
        rack: &str,
    ) -> Result<Question, error::MyError> {
        let alphabet = game_config.alphabet();
        let racks_alphabet_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let board_layout = game_config.board_layout();
        let mut v = Vec::new(); // temp buffer
        let parse_rack = |v: &mut Vec<_>, rack: &str| -> Result<(), _> {
            racks_alphabet_reader.set_word(rack, v)
        };
        let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
        let parsed_fen = fen_parser.parse(fen_str)?;
        let board_tiles = parsed_fen.to_vec();
        parse_rack(&mut v, rack).map_err(|e| {
            error::new(format!(
                "invalid rack {rack}: {e}",
                rack = error::Quoted(&rack)
            ))
        })?;
        Ok(Question {
            lexicon: lexicon.to_string(),
            rack: v,
            board_tiles,
        })
    }
}

// what the endgame program asks of a game: its word graph where it has one,
// and the command that writes one
pub trait EndgameKind: LeaveKind {
    type Words: clap::Args;
    type Prune: clap::Args;

    // the graph of the board's position, and what is said of it
    fn graph(
        game_config: &game_config::GameConfig,
        words: &Self::Words,
        format: &Self::Format,
        lexicon: Option<&str>,
    ) -> error::Returns<kwg::Kwg<kwg::Node24>>;

    // whether it is asked to write one, which it then does
    fn prunes(
        game_config: &game_config::GameConfig,
        prune: &Self::Prune,
        words: &Self::Words,
        format: &Self::Format,
        fen: Option<&str>,
    ) -> error::Returns<bool>;
}

#[derive(clap::Args)]
pub struct SolverGraph {
    #[arg(long, help = "path to a word graph built for the game")]
    kwg: String,
}

#[derive(clap::Args)]
pub struct PruneWords {
    #[arg(
        long,
        value_name = "OUT",
        conflicts_with_all = ["batch", "rack"],
        help = "write to OUT (- for stdout) the word graph of the words this board can still \
                take, built for the game in the given graph's format, and solve \
                nothing; give a word graph and a fen"
    )]
    prune_words: Option<String>,
}

// scoreless holds the preceding pass count followed by the scoreless count
struct Solving {
    lean: bool,
    limits: endgame::Limits,
    reserve_table_bytes: usize,
    threads: usize,
    quiet: bool,
    scoreless: [u16; 2],
    exchanges: [i16; 2],
    peg_model: endgame::PegModel,
    peg_estimates: bool,
    peg_cuts: bool,
}

// the models of a search with tiles in the bag (endgame::PegModel)
#[derive(Clone, clap::ValueEnum)]
enum PegModelArg {
    InfoSets,
    Determinized,
    RandomDraws,
    Adversarial,
    Cooperative,
}

// the solver's table reserved from the start, as --reserve-table-mb asks; none
// at 0
type AnySolver<'a, K, const LEAN_ONLY: bool, const TWO_PLAYERS: bool> = endgame::EndgameSolver<
    'a,
    kwg::Node24,
    kwg::Node24,
    LEAN_ONLY,
    <K as GameKind>::Moves,
    TWO_PLAYERS,
>;

fn reserve_table<K: GameKind, const LEAN_ONLY: bool, const TWO_PLAYERS: bool>(
    egs: &mut AnySolver<'_, K, LEAN_ONLY, TWO_PLAYERS>,
    solving: &Solving,
) where
    endgame::Arm<LEAN_ONLY>: endgame::ArmPool,
{
    if solving.reserve_table_bytes != 0 {
        egs.reserve_table(solving.reserve_table_bytes);
    }
}

struct Line<'l> {
    game_config: &'l game_config::GameConfig,
    graphs: &'l movegen::Vocab<kwg::Node24>,
    run_letters: kwg::RunLetters<'l>,
    board_tiles: &'l [u8],
    racks: &'l [Vec<u8>],
    scoreless: [u16; 2],
    player: u8,
    line_number: usize,
}

fn solve_line<K: GameKind, const LEAN_ONLY: bool, const TWO_PLAYERS: bool>(
    line: Line<'_>,
    solving: &Solving,
    mut generator: K::Moves,
) -> error::Returns<(endgame::Solved, K::Moves)>
where
    endgame::Arm<LEAN_ONLY>: endgame::ArmPool,
{
    let line_number = line.line_number;
    generator.reset_for_another_kwg();
    let mut egs = AnySolver::<K, LEAN_ONLY, TWO_PLAYERS>::with_generator(
        line.game_config,
        line.graphs,
        line.run_letters,
        generator,
    )?;
    egs.init_players_after_scoreless_turns(
        line.board_tiles,
        line.racks.iter().map(|rack| &rack[..]),
        line.scoreless[0],
        line.scoreless[1],
    );
    reserve_table::<K, LEAN_ONLY, TWO_PLAYERS>(&mut egs, solving);
    let solve = |egs: &mut AnySolver<'_, K, LEAN_ONLY, TWO_PLAYERS>| {
        egs.solve_within_on_threads(line.player, &solving.limits, solving.threads, &mut None)
    };
    let solved = if solving.quiet {
        solve(&mut egs)
    } else {
        let watch = endgame_watch::ticking(move |progress, elapsed| {
            writeln!(
                boxed_stdout_or_stderr(),
                "{line_number}: {}",
                progress.after(elapsed)
            )?;
            Ok(())
        });
        egs.listening(watch, solve)
    }?;
    Ok((solved, egs.into_generator()))
}

// a batch line's player to move, given from 1, as the player it names
fn player_to_move(field: &str, players: usize) -> Result<u8, String> {
    match field.parse::<u8>() {
        Ok(player) if player >= 1 && usize::from(player) <= players => Ok(player - 1),
        Ok(_) => Err(format!(
            "bad player {field}: the player to move is 1 to {players}",
            field = error::Quoted(&field)
        )),
        Err(e) => Err(format!(
            "bad player {field}: {e}",
            field = error::Quoted(&field)
        )),
    }
}

#[inline(always)]
fn run_batch<K: GameKind, const LEAN_ONLY: bool>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<kwg::Node24>,
    path: &str,
    out_path: &str,
    solving: &Solving,
) -> error::Returns<()>
where
    endgame::Arm<LEAN_ONLY>: endgame::ArmPool,
{
    let kwg = std::sync::Arc::new(kwg);
    let mut out = make_writer(out_path)?;
    let empty_klv = klv::Klv::<kwg::Node24>::empty()?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let racks_alphabet_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    // the solves', kept from line to line
    let mut solver_generator = K::Moves::new_in(&game_config);
    let players = usize::from(game_config.num_players());
    let mut racks = vec![Vec::new(); players];
    let mut off_board = Vec::new();
    // each line's prune: its words, the builder of its graph, and the graph,
    // kept from line to line (the graph is refilled before it is read)
    let mut vec_of_words = Vec::<bites::Bites>::new();
    let mut builder = build::Builder::default();
    let mut smaller_graph = build::GameGraph::default();
    let file_contents = std::fs::read_to_string(path)?;
    let graphs = &movegen::Vocab::bare(&kwg);
    for (line_number, line) in (1..).zip(text::lines(&file_contents)) {
        let t0 = std::time::Instant::now();
        let mut fields = line.split('\t');
        let fen_str = fields
            .next()
            .ok_or_else(|| error::new(format!("line {line_number}: missing fen")))?;
        for (player, rack) in racks.iter_mut().enumerate() {
            let rack_str = fields.next().ok_or_else(|| {
                error::new(format!(
                    "line {line_number}: missing player {} rack",
                    player + 1
                ))
            })?;
            racks_alphabet_reader
                .set_word(rack_str, rack)
                .map_err(|e| {
                    error::new(format!(
                        "line {line_number}: bad rack {rack_str}: {e}",
                        rack_str = error::Quoted(&rack_str)
                    ))
                })?;
        }
        let player_str = fields
            .next()
            .ok_or_else(|| error::new(format!("line {line_number}: missing player to move")))?;
        let board_tiles = fen_parser.parse(fen_str)?;
        let player = player_to_move(player_str, players)
            .map_err(|e| error::new(format!("line {line_number}: {e}")))?;
        if racks.iter().any(|rack| rack.is_empty()) {
            crate::return_error!(format!(
                "line {line_number}: a rack is empty, so the game is over"
            ));
        }
        // the scoreless turns before the position: the line's own, else the
        // run's
        let mut scoreless = solving.scoreless;
        for (count, what) in scoreless.iter_mut().zip(["passes", "zeros"]) {
            if let Some(field) = fields.next() {
                *count = field.parse::<u16>().map_err(|e| {
                    error::new(format!(
                        "line {line_number}: bad {what} {field}: {e}",
                        field = error::Quoted(&field)
                    ))
                })?;
            }
        }
        game_config.tiles_off_board_of::<ScorerOf<K>>(board_tiles, &mut off_board)?;
        for rack in &racks {
            game_config
                .take_rack(&mut off_board, rack)
                .map_err(|e| error::new(format!("line {line_number}: {e}")))?;
        }

        vec_of_words.clear();
        if K::TAKES_GRAPH {
            move_generator.gen_remaining_words(
                &movegen::BoardSnapshot::new(board_tiles, &game_config, graphs, &empty_klv),
                |word: &[u8]| vec_of_words.push(word.into()),
            )?;
        }
        builder.refill_graph_for_game(&mut smaller_graph, &game_config, &vec_of_words)?;
        let smaller_kwg = smaller_graph.kwg();

        let line = Line {
            game_config: &game_config,
            graphs: &movegen::Vocab::new(&game_config, smaller_kwg, solver_tables(solving.lean))?,
            run_letters: smaller_graph.run_letters(),
            board_tiles,
            racks: &racks,
            scoreless,
            player,
            line_number,
        };
        let (solved, generator) = if players == 2 {
            solve_line::<K, LEAN_ONLY, true>(line, solving, solver_generator)
        } else {
            solve_line::<K, LEAN_ONLY, false>(line, solving, solver_generator)
        }?;
        solver_generator = generator;
        let elapsed = t0.elapsed();
        match solved.value {
            Some(value) => write!(out, "{line_number}\t{value}")?,
            None => write!(out, "{line_number}\t-")?,
        }
        if solved.exact {
            writeln!(out, "\t{elapsed:?}")?;
        } else if let Some(partway) = solved.partway {
            writeln!(
                out,
                "\t{elapsed:?}\tcut short after depth {}; a move in depth {partway} beat its \
                 best",
                solved.depth,
            )?;
        } else {
            writeln!(out, "\t{elapsed:?}\tcut short after depth {}", solved.depth)?;
        }
    }
    out.done()?;
    Ok(())
}

#[derive(clap::Parser)]
#[command(about = "solve an endgame position; with no arguments, solve the built-in example")]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(arg(crate::twin!(peg_estimates, "no-peg-estimates")))]
#[command(arg(crate::twin!(no_peg_cuts, "peg-cuts")))]
#[command(after_help = flags::TWINS_HELP)]
struct Cli<K: EndgameKind> {
    #[command(flatten)]
    format: K::Format,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(long, allow_negative_numbers = true, help = parallelism::THREADS_HELP)]
    threads: Option<i64>,
    #[arg(
        long,
        value_name = "MIB",
        default_value = "32",
        help = "each solve's table from the start, in MiB (0: none; it grows from one \
                bucket)"
    )]
    reserve_table_mb: Option<usize>,
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with_all = ["fen", "rack"],
        help = "solve each line of FILE (fen, each player's rack, the player to move \
                (from 1), tab-separated, then the passes and the scoreless turns before it if \
                not --passes and --zeros) and write to --out its line number (from 1), its \
                value, the time it took, and the depth it reached when a limit cut it short"
    )]
    batch: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        default_value = "-",
        requires = "batch",
        help = "where --batch writes its results (- for stdout); the progress goes to stdout, \
                or to stderr when this is -"
    )]
    out: String,
    #[arg(
        long,
        value_name = "SECONDS",
        help = "stop each solve after SECONDS, answering from the deepest search that finished"
    )]
    time_limit: Option<f64>,
    #[arg(
        long,
        value_name = "STATES",
        help = "stop each solve once its table holds STATES positions, answering the same way"
    )]
    max_states: Option<usize>,
    #[arg(
        long,
        value_name = "GB",
        default_value_t = endgame_watch::DEFAULT_MAX_MEMORY_GB,
        help = "keep the program within GB gigabytes (of 10^9 bytes), its word graph and tables \
                included (0: no limit): the solver's table grows only while it fits, then \
                reuses its room; a solve stops, answering the same way, only if the program \
                passes it anyway"
    )]
    max_memory: f64,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "passes in a row before the position, as the game counts them (a phony withdrawn \
                is one); a line of --batch may give its own as a fifth field"
    )]
    passes: u16,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "scoreless turns in a row before the position, the passes among them; a line of \
                --batch may give its own as a sixth field"
    )]
    zeros: u16,
    #[arg(
        long,
        value_name = "YOURS,THEIRS",
        default_value = "0,0",
        value_parser = exchanges_made,
        help = "with tiles in the bag, the exchanges you and the opponent made before the \
                position"
    )]
    exchanges_made: [i16; 2],
    #[arg(
        long,
        value_enum,
        default_value = "info-sets",
        help = "with tiles in the bag, what each player knows: info-sets, each player \
                sees only its own rack; determinized, after the first move both racks and the \
                bag's order are known; random-draws, after the first move both racks are known, \
                each draw at random (a faster approximation); adversarial, the opponent knows the \
                bag's order and both racks and on each order replies worst for the player to \
                move, whose later turns are blind; cooperative, the same, the opponent replying \
                best for the player to move (a pass or a play opening the board among them)"
    )]
    peg_model: PegModelArg,
    #[arg(
        long,
        help = "for positions with tiles in the bag, estimate lines that still have tiles in the bag at each pass's cutoff"
    )]
    #[arg(overrides_with = "peg_estimates_twin")]
    peg_estimates: bool,
    #[arg(
        long,
        help = "for positions with tiles in the bag, value every move whole; without it, a \
                move is no longer valued once it cannot win as often as the best so far (its \
                win% then the most it could reach, marked <=)"
    )]
    #[arg(overrides_with = "no_peg_cuts_twin")]
    no_peg_cuts: bool,
    #[command(flatten)]
    words: K::Words,
    #[arg(long, help = "the board, as a fen (quote it -- it contains '/')")]
    fen: Option<String>,
    #[arg(long, help = "your tiles, for example ADENOOO (? for a blank)")]
    rack: Option<String>,
    #[arg(
        long = "spread",
        value_name = "POINTS",
        allow_negative_numbers = true,
        default_value_t = 0,
        help = "how many points you are AHEAD of the opponent right now (negative if you are \
                behind)"
    )]
    score_diff: i32,
    #[command(flatten)]
    prune: K::Prune,
    #[command(flatten)]
    game: game_args::GameArgs,
}

// the exchanges each player made before the position, YOURS,THEIRS, each 0 or
// more
fn exchanges_made(text: &str) -> Result<[i16; 2], String> {
    let made = (text.split_once(',')).and_then(|(yours, theirs)| {
        Some([yours.parse::<i16>().ok()?, theirs.parse::<i16>().ok()?])
    });
    match made {
        Some(made) if made.iter().all(|&n| n >= 0) => Ok(made),
        _ => Err(format!(
            "{text}: YOURS,THEIRS, each a whole number, 0 or more",
            text = error::Quoted(&text)
        )),
    }
}

const WIN_PLACES: usize = 4;

fn bound_pct(pct: f64) -> String {
    let mut places = WIN_PLACES;
    while pct > 0.0
        && format!("{pct:.places$}")
            .bytes()
            .all(|b| b == b'0' || b == b'.')
    {
        places += 1;
    }
    let scale = 10f64.powi(places as i32);
    let most = (pct * scale).ceil() / scale;
    format!("{most:.places$}")
}

// the endgame program of words, compiled here with what the library shares
pub fn main_of_words(
    example: fn() -> error::Returns<(game_config::GameConfig, Question)>,
) -> error::MainReturns {
    main::<Words, false>(example)
}

// the endgame program of a game, with the position it solves where none is
// given; LEAN_ONLY as leave's
pub fn main<K: EndgameKind, const LEAN_ONLY: bool>(
    example: fn() -> error::Returns<(game_config::GameConfig, Question)>,
) -> error::MainReturns
where
    endgame::Arm<LEAN_ONLY>: endgame::ArmPool,
{
    let commands = <Cli<K> as clap::CommandFactory>::command()
        .name(K::PROGRAM)
        .version(K::VERSION);
    let cli = <Cli<K> as clap::FromArgMatches>::from_arg_matches(&commands.get_matches())
        .unwrap_or_else(|e| e.exit());
    let game_config = K::game_config(&cli.game)?;
    if K::prunes(
        &game_config,
        &cli.prune,
        &cli.words,
        &cli.format,
        cli.fen.as_deref(),
    )? {
        return Ok(());
    }
    game_config.supports(game_config::Op::Endgame)?;
    let solving = Solving {
        lean: K::lean(&cli.arm),
        limits: endgame::Limits {
            time: cli
                .time_limit
                .map(std::time::Duration::try_from_secs_f64)
                .transpose()
                .map_err(|e| error::new(format!("--time-limit: {e}")))?,
            states: cli.max_states,
            memory: endgame_watch::memory_limit(cli.max_memory)?,
            clock: None,
            stop: None,
        },
        reserve_table_bytes: (cli.reserve_table_mb).map_or(0, |mb| mb.saturating_mul(1 << 20)),
        threads: (cli.threads).map_or_else(parallelism::available, parallelism::requested),
        quiet: cli.quiet,
        scoreless: [cli.passes, cli.zeros],
        exchanges: cli.exchanges_made,
        peg_estimates: cli.peg_estimates,
        peg_cuts: !cli.no_peg_cuts,
        peg_model: match cli.peg_model {
            PegModelArg::InfoSets => endgame::PegModel::InfoSets,
            PegModelArg::Determinized => endgame::PegModel::Determinized,
            PegModelArg::RandomDraws => endgame::PegModel::RandomDraws,
            PegModelArg::Adversarial => endgame::PegModel::Adversarial,
            PegModelArg::Cooperative => endgame::PegModel::Cooperative,
        },
    };
    match (cli.batch, cli.fen, cli.rack) {
        (Some(batch_path), None, None) => {
            let kwg = K::graph(&game_config, &cli.words, &cli.format, None)?;
            return Ok(run_batch::<K, LEAN_ONLY>(
                game_config,
                kwg,
                &batch_path,
                &cli.out,
                &solving,
            )?);
        }
        (None, Some(fen), Some(rack)) => {
            let question = Question::from_fen(&game_config, "", &fen, &rack)?;
            let graph = K::graph(&game_config, &cli.words, &cli.format, None)?;
            return Ok(solve_position::<K, LEAN_ONLY>(
                &game_config,
                &std::sync::Arc::new(graph),
                &question,
                cli.score_diff,
                &solving,
            )?);
        }
        (None, None, None) => {}
        _ => crate::return_error!("give a fen and a rack, or --batch".to_string()),
    }

    let (game_config, question) = example()?;
    let graph = K::graph(
        &game_config,
        &cli.words,
        &cli.format,
        Some(&question.lexicon),
    )?;
    Ok(solve_position::<K, LEAN_ONLY>(
        &game_config,
        &std::sync::Arc::new(graph),
        &question,
        0,
        &solving,
    )?)
}

// the words of the graph at kwg_path that this board can still take (each a
// word a play could still form, under the game's rules: classic, jumbled,
// woadwage, or jumbled woadwage), as a word graph built for the game, written
// to out_path
fn prune_words(
    game_config: &game_config::GameConfig,
    kbwg: bool,
    kwg_path: &str,
    fen: &str,
    out_path: &str,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(read_graph(game_config, kwg_path, kbwg, None)?);
    let mut fen_parser =
        display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
    let board_tiles = fen_parser.parse(fen)?.to_vec();
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut words = Vec::<bites::Bites>::new();
    move_generator.gen_remaining_words(
        &movegen::BoardSnapshot::new(
            &board_tiles,
            game_config,
            &crate::movegen::Vocab::bare(&kwg),
            &klv::Klv::<kwg::Node24>::empty()?,
        ),
        |word: &[u8]| words.push(word.into()),
    )?;
    // built as build_for_game builds (of its words in ascending order: a
    // gaddawg, under jumbled rules a dawg of their alphagrams), in the given
    // graph's format, a kwg or a kbwg
    words.sort_unstable();
    words.dedup();
    let (content, words) = match game_config.game_rules() {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
            (build::BuildContent::Gaddawg, words)
        }
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => (
            build::BuildContent::DawgOnly,
            build::make_alphagrams(&words)?.into_vec(),
        ),
    };
    let make = if kbwg { build::build_big } else { build::build };
    let bytes = make(
        content,
        build::BuildLayout::Wolges,
        build::BuildOrder::Sorted,
        &words,
    )?;
    write_out(out_path, &bytes)?;
    // stdout, or stderr while the word graph takes stdout
    writeln!(
        stdout_unless_dash(out_path),
        "{} {} the board can still take, {} {}",
        words.len(),
        text::plural(&words.len(), "word", "words"),
        bytes.len(),
        text::plural(&bytes.len(), "byte", "bytes")
    )?;
    Ok(())
}

#[inline]
fn refuse_a_wider_graph(
    kwg: &kwg::Kwg<kwg::Node24>,
    game_config: &game_config::GameConfig,
    kwg_path: &str,
) -> error::Returns<()> {
    let alphabet_len = game_config.alphabet().len();
    if kwg.fits_alphabet(alphabet_len) {
        return Ok(());
    }
    crate::return_error!(format!(
        "{} has tiles past this game's {alphabet_len}",
        error::ShellWord(kwg_path),
    ));
}

// what a search with tiles in the bag answered from when it was not exact, by
// the pass it is of
fn say_where_a_limit_stopped(depth: i8) -> std::io::Result<()> {
    match depth {
        0 => writeln!(
            std::io::stdout(),
            "a limit stopped the solve in its first pass: the answer is the best of the moves \
             it valued"
        ),
        i8::MAX => writeln!(
            std::io::stdout(),
            "a limit cut an endgame inside the solve short: its value is the deepest depth \
             that finished"
        ),
        depth => writeln!(
            std::io::stdout(),
            "a limit stopped the solve: the answer is that of depth {depth}, the deepest every \
             endgame inside it was searched to"
        ),
    }
}

// the solver generates every move raw, which reads no anagram table, so the
// default arm builds none; the lean arm adds the rack lengths' prune
#[inline]
fn solver_tables(lean: bool) -> crate::movegen::Tables {
    if lean {
        crate::movegen::Tables::RackLengths
    } else {
        crate::movegen::Tables::None
    }
}

#[inline]
fn graph_names_lexicon(kwg_path: &str, lexicon: &str) -> bool {
    std::path::Path::new(kwg_path)
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        == Some(lexicon)
}

// the graph at kwg_path as the rules read it, the lexicon it should be named
// for said where it is not
fn read_graph(
    game_config: &game_config::GameConfig,
    kwg_path: &str,
    kbwg: bool,
    lexicon: Option<&str>,
) -> error::Returns<kwg::Kwg<kwg::Node24>> {
    let kwg = kwg::kbwg_from_bytes_alloc(whole_file::read_whole(kwg_path)?, kbwg)?;
    if let Some(lexicon) = lexicon.filter(|lexicon| !graph_names_lexicon(kwg_path, lexicon)) {
        writeln!(
            std::io::stderr(),
            "warning: {kwg_path} is not named for the question's lexicon {lexicon}"
        )?;
    }
    refuse_a_wider_graph(&kwg, game_config, kwg_path)?;
    movegen::into_graph_for_rules(game_config, kwg)
}

impl EndgameKind for Words {
    type Words = SolverGraph;
    type Prune = PruneWords;

    fn graph(
        game_config: &game_config::GameConfig,
        words: &SolverGraph,
        format: &WordGraphFormat,
        lexicon: Option<&str>,
    ) -> error::Returns<kwg::Kwg<kwg::Node24>> {
        read_graph(game_config, &words.kwg, format.kbwg, lexicon)
    }

    fn prunes(
        game_config: &game_config::GameConfig,
        prune: &PruneWords,
        words: &SolverGraph,
        format: &WordGraphFormat,
        fen: Option<&str>,
    ) -> error::Returns<bool> {
        let Some(out_path) = &prune.prune_words else {
            return Ok(false);
        };
        let Some(fen) = fen else {
            crate::return_error!("--prune-words needs a fen".to_string());
        };
        prune_words(game_config, format.kbwg, &words.kwg, fen, out_path)?;
        Ok(true)
    }
}

// the graph of the words the board can still take, and how big it is said
fn pruned(
    game_config: &game_config::GameConfig,
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    board_tiles: &[u8],
) -> error::Returns<kwg::Kwg<kwg::Node24>> {
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    // these always allocate for now.
    let mut vec_of_words = Vec::<bites::Bites>::new();
    move_generator.gen_remaining_words(
        &movegen::BoardSnapshot::new(
            board_tiles,
            game_config,
            &movegen::Vocab::bare(kwg),
            &klv::Klv::<kwg::Node24>::empty()?,
        ),
        |word: &[u8]| vec_of_words.push(word.into()),
    )?;
    writeln!(
        std::io::stdout(),
        "word_prune: {} {}",
        vec_of_words.len(),
        text::plural(&vec_of_words.len(), "word", "words")
    )?;
    let smaller_kwg_bytes = build::build_for_game(game_config, &vec_of_words)?;
    writeln!(
        std::io::stdout(),
        "word_prune: {} {} kwg",
        smaller_kwg_bytes.len(),
        text::plural(&smaller_kwg_bytes.len(), "byte", "bytes")
    )?;
    kwg::Kwg::from_bytes_alloc(&smaller_kwg_bytes)
}

#[inline(always)]
fn solve_position<K: GameKind, const LEAN_ONLY: bool>(
    game_config: &game_config::GameConfig,
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    question: &Question,
    score_diff: i32,
    solving: &Solving,
) -> error::Returns<()>
where
    endgame::Arm<LEAN_ONLY>: endgame::ArmPool,
{
    let alphabet = game_config.alphabet();
    let alphabet_len_without_blank = alphabet.len() - 1;

    // note: this allocates
    let mut available_tally = (0..alphabet.len())
        .map(|tile| alphabet.freq(tile))
        .collect::<Box<_>>();

    if question.rack.len() > game_config.rack_size() as usize {
        crate::return_error!(format!(
            "rack has {} {}, a rack holds {}",
            question.rack.len(),
            text::plural(&question.rack.len(), "tile", "tiles"),
            game_config.rack_size(),
        ));
    }
    for &tile in &question.rack {
        if tile > alphabet_len_without_blank {
            crate::return_error!(format!(
                "rack has invalid tile {tile}, alphabet size is {alphabet_len_without_blank}",
            ));
        }
        if available_tally[tile as usize] > 0 {
            available_tally[tile as usize] -= 1;
        } else {
            crate::return_error!(format!(
                "too many tile {} (bag contains only {})",
                tile,
                alphabet.freq(tile),
            ));
        }
    }

    let board_tiles = &question.board_tiles[..];
    for &placed in board_tiles.iter().filter(|&&tile| tile != 0) {
        let tile = ScorerOf::<K>::held_tile(placed);
        if available_tally[tile as usize] > 0 {
            available_tally[tile as usize] -= 1;
        } else {
            crate::return_error!(format!(
                "too many tile {} (bag contains only {})",
                tile,
                alphabet.freq(tile),
            ));
        }
    }

    if game_config.num_players() != 2 {
        crate::return_error!("the racks of the other players are not given".into());
    }
    // this allocates
    let oppo_rack = (0u8..)
        .zip(available_tally.iter())
        .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
        .collect::<Box<_>>();
    let rack_size = game_config.rack_size() as usize;
    // the unseen tiles past a full rack for the opponent are in the bag
    let bag_size = oppo_rack.len().saturating_sub(rack_size);

    if oppo_rack.is_empty() {
        crate::return_error!("the opponent holds no tiles, so the game is over".into());
    }

    let smaller_kwg = std::sync::Arc::new(if K::TAKES_GRAPH {
        pruned(game_config, kwg, board_tiles)?
    } else {
        kwg::Kwg::from_bytes_alloc(kwg::EMPTY_KBWG_BYTES)?
    });
    let vocab = movegen::Vocab::new(game_config, &smaller_kwg, solver_tables(solving.lean))?;
    let run_letters = match vocab.rack_lengths() {
        Some(rack_lengths) => rack_lengths.run_letters().of(vocab.words())?,
        None => vocab.words().run_letters(),
    };
    let mut egs = AnySolver::<K, LEAN_ONLY, true>::with_generator(
        game_config,
        &vocab,
        run_letters,
        K::Moves::new_in(game_config),
    )?;
    reserve_table::<K, LEAN_ONLY, true>(&mut egs, solving);
    let solve = |egs: &mut AnySolver<'_, K, LEAN_ONLY, true>| -> error::Returns<()> {
        if bag_size != 0 {
            let scaled_score_diff =
                (equity::Points::new(score_diff).checked_scaled()).ok_or("score overflow")?;
            let mut progress = endgame::PegBagProgress::new_within_of::<ScorerOf<K>>(
                game_config,
                endgame::PegBagPosition {
                    mover: 0,
                    board: board_tiles.to_vec(),
                    mover_rack: question.rack.to_vec(),
                    unseen_tally: available_tally.to_vec(),
                    bag_size,
                    score_diff: scaled_score_diff,
                    scoreless: solving.scoreless,
                    exchanges: solving.exchanges,
                    model: solving.peg_model.clone(),
                    opponent_known: Vec::new(),
                },
                endgame::PegBagChoices {
                    part: (0, 1),
                    estimates: solving.peg_estimates,
                    cuts: solving.peg_cuts,
                    mover_unknown: 0,
                    roots: endgame::PegBagRoots::Every,
                },
                None,
            )?
            .ok_or("no room for the splits")?;
            let named = |play: &movegen::Play| -> error::Returns<String> {
                Ok(match play {
                    movegen::Play::Exchange { tiles } if tiles.is_empty() => "pass".to_string(),
                    movegen::Play::Exchange { tiles } => {
                        format!("exchange {}", alphabet.fmt_rack(tiles))
                    }
                    movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        score,
                    } => {
                        let coord = if *down {
                            format!("{}{}", display::column(*lane)?, idx + 1)
                        } else {
                            format!("{}{}", lane + 1, display::column(*idx)?)
                        };
                        let mut word_str = String::new();
                        for &t in word.iter() {
                            if t == 0 {
                                word_str.push('.');
                            } else {
                                word_str.push_str(
                                    alphabet.of_board(t).ok_or("a placed tile has no name")?,
                                );
                            }
                        }
                        format!("{coord} {word_str} (scores {})", *score)
                    }
                })
            };
            let result = if solving.quiet {
                egs.resume_peg(&mut progress, &solving.limits, solving.threads, &[])?
            } else {
                let began = std::time::Instant::now();
                egs.resume_peg_reporting(
                    &mut progress,
                    &solving.limits,
                    solving.threads,
                    &[],
                    |pass| {
                        writeln!(
                            std::io::stdout(),
                            "peg: depth {} ranked all {} {} after {:.2?}; leader {}: win% {:.4}, expected game margin {}{}",
                            pass.depth,
                            pass.moves,
                            text::plural(&pass.moves, "move", "moves"),
                            began.elapsed(),
                            named(&pass.leader.play)?,
                            pass.leader.win_pct * 100.0,
                            (pass.leader.expected_margin)
                                .map_or_else(|| "-".to_string(), |margin| margin.to_string()),
                            if pass.leader.exact { "" } else { " (provisional)" },
                        )?;
                        Ok(())
                    },
                )?
            };
            let result = match result {
                Ok(result) => result,
                Err(unsupported) => {
                    writeln!(std::io::stdout(), "peg: {unsupported}")?;
                    return Ok(());
                }
            };
            writeln!(
                std::io::stdout(),
                "peg: model = {}; best move = {}",
                match solving.peg_model {
                    endgame::PegModel::InfoSets => {
                        "info-sets (each player sees only its own rack)"
                    }
                    endgame::PegModel::Determinized => {
                        "determinized (after the first move both racks and the bag's order are \
                         known)"
                    }
                    endgame::PegModel::RandomDraws => {
                        "random-draws (after the first move both racks are known, each draw at \
                         random, a faster approximation)"
                    }
                    endgame::PegModel::Adversarial => {
                        "adversarial (the opponent knows the bag's order and both racks and \
                         replies worst for the player to move, whose later turns are blind)"
                    }
                    endgame::PegModel::Cooperative => {
                        "cooperative (the opponent knows the bag's order and both racks and \
                         replies best for the player to move, whose later turns are blind)"
                    }
                },
                match result.best_move.as_ref() {
                    Some(best) => named(best)?,
                    None => "none: a limit stopped the search before it valued one".to_string(),
                },
            )?;
            if result.best_move.is_none() {
                writeln!(
                    std::io::stdout(),
                    "peg: {bag_size} {} in the bag of {} unseen {} (current score \
                     {score_diff:+}): no move valued yet",
                    text::plural(&bag_size, "tile", "tiles"),
                    oppo_rack.len(),
                    text::plural(&oppo_rack.len(), "tile", "tiles"),
                )?;
                return Ok(());
            }
            let (splits, deals) = progress.splits();
            writeln!(
                std::io::stdout(),
                "peg: {bag_size} {} in the bag, {splits} distinct {} over {deals} {} of {} \
                 unseen {} (current score {score_diff:+})",
                text::plural(&bag_size, "tile", "tiles"),
                text::plural(&splits, "split", "splits"),
                text::plural(&deals, "deal", "deals"),
                oppo_rack.len(),
                text::plural(&oppo_rack.len(), "tile", "tiles"),
            )?;
            let best = result.best_move.as_ref().unwrap();
            let rows = egs.peg_bag_rows(&mut progress, best, 0..splits, &solving.limits)?;
            let hypotheses = match rows {
                Ok(rows) => rows.hypotheses,
                Err(missing) => {
                    writeln!(
                        std::io::stdout(),
                        "peg: no rows of the best move: {missing}"
                    )?;
                    Vec::new()
                }
            };
            for (bag, ways, value) in hypotheses.iter() {
                let mut opp = Vec::new();
                for (u, &c) in available_tally.iter().enumerate() {
                    let in_bag = bag.iter().filter(|&&t| t as usize == u).count() as u8;
                    opp.extend(std::iter::repeat_n(u as u8, (c - in_bag) as usize));
                }
                writeln!(
                    std::io::stdout(),
                    "  bag={} (x{ways}): opp rack [{}] -> mean game margin {value:>4}",
                    alphabet.fmt_rack(bag),
                    alphabet.fmt_rack(&opp),
                )?;
            }
            writeln!(
                std::io::stdout(),
                "peg: win% {:.4}, expected game margin {}",
                result.win_pct * 100.0,
                result.expected_margin,
            )?;
            if let Some((_, total)) = progress.moves() {
                writeln!(
                    std::io::stdout(),
                    "peg: {} of {total} {} ranked, best first:",
                    result.moves.len(),
                    text::plural(&total, "move", "moves"),
                )?;
            }
            for valued in &result.moves {
                match valued.expected_margin {
                    Some(margin) if !valued.cut => writeln!(
                        std::io::stdout(),
                        "  {}: win% {:.places$}, expected game margin {}{}",
                        named(&valued.play)?,
                        valued.win_pct * 100.0,
                        margin,
                        if valued.exact { "" } else { " (provisional)" },
                        places = WIN_PLACES,
                    )?,
                    _ => writeln!(
                        std::io::stdout(),
                        "  {}: win% <={}, expected game margin unknown (cut)",
                        named(&valued.play)?,
                        bound_pct(valued.win_pct * 100.0),
                    )?,
                }
            }
            if !result.exact {
                say_where_a_limit_stopped(result.depth)?;
            }
        } else {
            egs.init_after_scoreless_turns(
                board_tiles,
                [&question.rack, &oppo_rack],
                solving.scoreless[0],
                solving.scoreless[1],
            );
            let solved = egs.evaluate_on_threads(0, &solving.limits, solving.threads, &mut None)?;
            if let Some(future_margin) = solved.value {
                let total_margin = (equity::Points::new(score_diff).checked_scaled())
                    .and_then(|diff| diff.checked_add(future_margin))
                    .ok_or("score overflow")?;
                writeln!(
                    std::io::stdout(),
                    "total game margin (current score {score_diff:+} + future {future_margin}) = \
                     {total_margin}",
                )?;
            } else {
                writeln!(
                    std::io::stdout(),
                    "total game margin (current score {score_diff:+} + future -) = -",
                )?;
            }
            if let Some(partway) = solved.partway {
                // the lines so far stop at the finished depth; this one starts
                // with the stopped pass's answer
                writeln!(
                    std::io::stdout(),
                    "a limit cut the solve short in depth {partway}: the future is the value there \
                     of a move that beat depth {}'s best",
                    solved.depth,
                )?;
                egs.print_best_line(0, &mut None)?;
            } else if !solved.exact {
                writeln!(
                    std::io::stdout(),
                    "a limit cut the solve short: the future is depth {}'s value",
                    solved.depth,
                )?;
            }
        }

        Ok(())
    };
    if solving.quiet {
        solve(&mut egs)
    } else {
        let watch = endgame_watch::ticking(|progress, elapsed| {
            writeln!(std::io::stdout(), "{}", progress.after(elapsed))?;
            Ok(())
        });
        egs.listening(watch, solve)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[inline]
    fn the_command_line_is_sound() {
        <super::Cli<super::Words> as clap::CommandFactory>::command().debug_assert();
    }

    // the exchanges made are read as yours then theirs, one value with a comma
    // between; any other form, or a count below 0, refused
    #[test]
    fn the_exchanges_made_read_yours_then_theirs() {
        assert_eq!(super::exchanges_made("1,2"), Ok([1, 2]));
        assert_eq!(super::exchanges_made("0,0"), Ok([0, 0]));
        for bad in ["1", "1,2,3", "-1,2", "1,x", ""] {
            assert!(super::exchanges_made(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_positive_bound_never_shows_as_zero() {
        assert_eq!(super::bound_pct(12.5), "12.5000");
        assert_eq!(super::bound_pct(0.0), "0.0000");
        assert_eq!(super::bound_pct(0.00004), "0.00004");
        assert_eq!(super::bound_pct(0.0000007), "0.000001");
        assert_eq!(super::bound_pct(12.34561), "12.3457");
    }

    use super::*;

    #[test]
    #[inline]
    fn a_graph_is_named_for_its_lexicon() {
        assert!(graph_names_lexicon("dir/ECWL.kwg", "ECWL"));
        assert!(!graph_names_lexicon("dir/ECWL.kwg", "CSW24"));
    }

    #[test]
    #[inline]
    fn a_question_reads_the_given_kwg() {
        let game_config = game_config::make_english_game_config();
        let error = read_graph(
            &game_config,
            "no-such-lexicon.kwg",
            false,
            Some("no-such-lexicon"),
        )
        .err()
        .unwrap();
        let read = error.downcast_ref::<std::io::Error>().unwrap();
        assert_eq!(read.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    #[inline]
    fn a_batch_line_names_its_player_to_move_from_1() {
        assert_eq!(player_to_move("1", 2), Ok(0));
        assert_eq!(player_to_move("2", 2), Ok(1));
        for bad in ["0", "3", "-1", "x"] {
            assert!(player_to_move(bad, 2).is_err(), "{bad}");
        }
        assert_eq!(
            player_to_move("3", 2).unwrap_err(),
            "bad player \"3\": the player to move is 1 to 2"
        );
    }
}
