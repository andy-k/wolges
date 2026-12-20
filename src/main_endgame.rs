// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use wolges::{
    alphabet, bites, build, display, endgame, equity, error, game_config, game_state, klv, kwg,
    movegen, notation, parallelism, play_scorer, text,
};

mod endgame_watch;
mod game_args;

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

fn make_writer(filename: &str) -> std::io::Result<wolges::whole_file::Output> {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    wolges::whole_file::Output::create(filename)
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

// this is reusing most of main_json, but main_json is the most current code.

// tile numbering follows alphabet order (not necessarily unicode order).
// rack: array of numbers. 0 for blank, 1 for A.
// board: 2D array of numbers. 0 for empty, 1 for A, -1 for blank-as-A.
// lexicon: this implies board size and other rules too.
#[derive(serde::Deserialize)]
struct Question {
    lexicon: String,
    rack: Vec<u8>,
    #[serde(rename = "board")]
    board_tiles: Vec<Vec<i8>>,
}

// note: only this representation uses -1i8 for blank-as-A (in "board" input
// and "word" response for "action":"play"). everywhere else, use 0x81u8.

// /^[+-](?:0|[1-9]\d*)$/
#[inline(always)]
fn is_score_token(coord: &str) -> bool {
    let b = coord.as_bytes();
    if !(!b.is_empty() && (b[0] == b'+' || b[0] == b'-')) {
        return false;
    }
    let b = &b[1..];
    if b.is_empty() {
        return false;
    }
    if b[0] == b'0' {
        return b.len() == 1;
    }
    let l1 = b
        .iter()
        .position(|c| !c.is_ascii_digit())
        .unwrap_or(b.len());
    l1 == b.len()
}

// /^-?\d+$/
#[inline(always)]
fn is_cum_token(coord: &str) -> bool {
    let b = coord.as_bytes();
    let b = &b[usize::from(!b.is_empty() && b[0] == b'-')..];
    if b.is_empty() {
        return false;
    }
    let l1 = b
        .iter()
        .position(|c| !c.is_ascii_digit())
        .unwrap_or(b.len());
    l1 == b.len()
}

use std::io::Write;
use std::str::FromStr;

impl Question {
    // not-very-strict gcg parser
    #[inline(always)]
    fn from_gcg(
        ps: &mut play_scorer::PlayScorer,
        game_config: &game_config::GameConfig,
        lexicon: &str,
        gcg: &str,
        rack: &str,
    ) -> Result<Question, error::MyError> {
        let empty_kwg = std::sync::Arc::new(
            kwg::Kwg::<kwg::Node24>::from_bytes_alloc(kwg::EMPTY_KBWG_BYTES)
                .map_err(|e| error::new(format!("{}", e)))?,
        );
        let empty_klv =
            klv::Klv::<kwg::Node24>::empty().map_err(|e| error::new(format!("{}", e)))?;
        let alphabet = game_config.alphabet();
        let plays_alphabet_reader = alphabet::AlphabetReader::new_for_plays(alphabet);
        let racks_alphabet_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let dim = game_config.board_layout().dim();
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::try_from_rng(&mut rand::rngs::SysRng)
            .map_err(|e| error::new(format!("{}", e)))?;
        let mut game_state = game_state::GameState::new(game_config);
        game_state.reset_and_draw_tiles(game_config, &mut rng);
        let mut game_state_undo = game_state.clone();
        let mut can_withdraw = false;
        let mut v = Vec::new(); // temp buffer
        let parse_rack = |v: &mut Vec<_>, rack: &str| -> Result<(), _> {
            racks_alphabet_reader.set_word(rack, v)
        };
        let graphs = &wolges::movegen::Vocab::bare(&empty_kwg);
        for (line_number, line) in (1usize..).zip(text::lines(gcg)) {
            if !line.starts_with('>') {
                continue;
            }
            let mut tokens = line.split_whitespace();
            macro_rules! fmt_error {
                ($msg: expr) => {
                    error::new(format!(
                        "{} on line {} {}",
                        $msg,
                        line_number,
                        error::Quoted(&line)
                    ))
                };
            }
            macro_rules! next_token {
                ($what: tt) => {
                    tokens
                        .next()
                        .ok_or_else(|| fmt_error!(concat!("missing ", $what, " token")))
                };
            }
            let player_token = next_token!("player")?;
            let mut rack_token = next_token!("rack")?;
            let mut coord_token = if rack_token.starts_with('(') && rack_token.ends_with(')') {
                std::mem::take(&mut rack_token)
            } else {
                next_token!("coord")?
            };
            let word_token = if notation::parse_coord(coord_token, dim).is_none() {
                std::mem::take(&mut coord_token)
            } else {
                next_token!("word")?
            };
            let score_token = next_token!("score")?;
            if !is_score_token(score_token) {
                return Err(fmt_error!("invalid score token"));
            }
            let cum_token = next_token!("cum")?;
            if !is_cum_token(cum_token) {
                return Err(fmt_error!("invalid cum token"));
            }
            if tokens.next().is_some() {
                return Err(fmt_error!("too many tokens"));
            }
            let _ = player_token;
            let _ = cum_token;
            let mut move_score = i32::from_str(score_token)
                .map_err(|e| fmt_error!(format_args!("invalid score token: {e}")))?
                * equity::SCALE;
            parse_rack(&mut v, rack_token)
                .map_err(|e| fmt_error!(format_args!("invalid rack token: {e}")))?;
            game_state.set_current_rack(&v);
            let mut move_to_play = None;
            if coord_token.is_empty() {
                if word_token == "-" && move_score == 0 {
                    // pass
                    move_to_play = Some(movegen::Play::Exchange {
                        tiles: [][..].into(),
                    })
                } else if word_token == "(challenge)" && move_score >= 0 {
                    // bonus, unsuccessful challenge
                    // do nothing, even if there is additional score
                } else if word_token == "--" && move_score <= 0 {
                    // withdraw, successful challenge
                    if !can_withdraw {
                        return Err(fmt_error!("cannot withdraw"));
                    }
                    game_state.clone_from(&game_state_undo);
                    // make a pass
                    move_to_play = Some(movegen::Play::Exchange {
                        tiles: [][..].into(),
                    });
                    move_score = 0;
                } else if word_token.starts_with('-') && word_token.len() >= 2 && move_score == 0 {
                    // exchange tiles
                    let exchanged = &word_token[1..];
                    move_to_play = Some(movegen::Play::Exchange {
                        tiles: match parse_rack(&mut v, exchanged) {
                            Ok(()) => v[..].into(),
                            Err(e) => {
                                // could be number of tiles
                                if !match usize::from_str(exchanged) {
                                    Ok(num) => {
                                        num >= 1 && num <= game_state.current_player().rack.len()
                                    }
                                    Err(_) => false,
                                } {
                                    return Err(fmt_error!(format_args!(
                                        "invalid exchanged tiles {exchanged}: {e}",
                                        exchanged = error::Quoted(&exchanged)
                                    )));
                                }
                                [][..].into()
                            }
                        },
                    })
                } else if word_token == "(time)" && move_score <= 0 {
                    // time penalty
                    // do nothing
                } else if word_token.starts_with('(')
                    && word_token.ends_with(')')
                    && word_token.len() >= 3
                {
                    // rack adjustments
                    // do nothing
                } else {
                    return Err(fmt_error!("invalid line"));
                }
                can_withdraw = false;
            } else {
                // this is a place move
                let coord = notation::parse_coord(coord_token, dim)
                    .ok_or_else(|| fmt_error!("invalid coord token"))?;
                game_state_undo.clone_from(&game_state);
                can_withdraw = true;

                // for skipped tiles, this parser supports:
                // - '.' (preferred)
                // - "X" (tile must exactly match the tile already on board)
                // - optional '('...')' denoting one or more tiles already on board, each can be '.' or "X"
                notation::read_place_word(
                    &plays_alphabet_reader,
                    &game_state.board_tiles,
                    dim,
                    &coord,
                    word_token,
                    &mut v,
                )
                .map_err(|e| fmt_error!(e))?;
                move_to_play = Some(movegen::Play::Place {
                    down: coord.down,
                    lane: coord.lane,
                    idx: coord.idx,
                    word: v[..].into(),
                    score: equity::Equity::new(move_score),
                });
            }
            if let Some(play) = move_to_play {
                let board_snapshot = &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    game_config,
                    graphs,
                    &empty_klv,
                );
                match ps.validate_play(board_snapshot, &game_state, &play) {
                    Err(err) => {
                        return Err(fmt_error!(format_args!(
                            "invalid play {}: {}",
                            play.fmt(board_snapshot)
                                .map_err(|e| error::new(e.to_string()))?,
                            err
                        )));
                    }
                    Ok(_adjusted_play) => {
                        let recounted_score = ps.compute_score(board_snapshot, &play);
                        if move_score != recounted_score {
                            return Err(fmt_error!(format_args!(
                                "wrong score for {}: should score {}",
                                play.fmt(board_snapshot)
                                    .map_err(|e| error::new(e.to_string()))?,
                                recounted_score,
                            )));
                        } else {
                            // ok
                        }
                    }
                }
                game_state
                    .play(game_config, &mut rng, &play)
                    .map_err(|e| fmt_error!(format_args!("invalid play: {e}")))?;
                game_state
                    .next_turn()
                    .map_err(|e| error::new(e.to_string()))?;
            }
        }
        let board_tiles = game_state
            .board_tiles
            .chunks_exact(dim.rows as usize)
            .map(|row| {
                row.iter()
                    .map(|&x| {
                        // turn 0x81u8, 0x82u8 into -1i8, -2i8
                        if x & 0x80 == 0 {
                            x as i8
                        } else {
                            -0x80i8 - (x as i8)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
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

    #[inline(always)]
    fn from_fen(
        game_config: &game_config::GameConfig,
        lexicon: &str,
        fen_str: &str,
        rack: &str,
    ) -> Result<Question, error::MyError> {
        let alphabet = game_config.alphabet();
        let racks_alphabet_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let board_layout = game_config.board_layout();
        let dim = board_layout.dim();
        let mut v = Vec::new(); // temp buffer
        let parse_rack = |v: &mut Vec<_>, rack: &str| -> Result<(), _> {
            racks_alphabet_reader.set_word(rack, v)
        };
        let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
        let parsed_fen = fen_parser.parse(fen_str)?;
        let board_tiles = parsed_fen
            .chunks_exact(dim.rows as usize)
            .map(|row| {
                row.iter()
                    .map(|&x| {
                        // turn 0x81u8, 0x82u8 into -1i8, -2i8
                        if x & 0x80 == 0 {
                            x as i8
                        } else {
                            -0x80i8 - (x as i8)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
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
type AnySolver<'a, const TWO_PLAYERS: bool> =
    endgame::EndgameSolver<'a, kwg::Node24, kwg::Node24, false, u128, true, true, TWO_PLAYERS>;

fn reserve_table<const TWO_PLAYERS: bool>(egs: &mut AnySolver<'_, TWO_PLAYERS>, solving: &Solving) {
    if solving.reserve_table_bytes != 0 {
        egs.reserve_table(solving.reserve_table_bytes);
    }
}

struct Line<'l> {
    game_config: &'l game_config::GameConfig,
    graphs: &'l wolges::movegen::Vocab<kwg::Node24>,
    run_letters: kwg::RunLetters<'l>,
    board_tiles: &'l [u8],
    racks: &'l [Vec<u8>],
    scoreless: [u16; 2],
    player: u8,
    line_number: usize,
}

fn solve_line<const TWO_PLAYERS: bool>(
    line: Line<'_>,
    solving: &Solving,
    mut generator: movegen::KurniaMoveGenerator,
) -> error::Returns<(endgame::Solved, movegen::KurniaMoveGenerator)> {
    let line_number = line.line_number;
    generator.reset_for_another_kwg();
    let mut egs = AnySolver::<TWO_PLAYERS>::with_generator(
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
    reserve_table(&mut egs, solving);
    let solve = |egs: &mut AnySolver<'_, TWO_PLAYERS>| {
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
fn run_batch<N: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    path: &str,
    out_path: &str,
    solving: &Solving,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let mut out = make_writer(out_path)?;
    let empty_klv = klv::Klv::<kwg::Node24>::empty()?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let racks_alphabet_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    // the solves', kept from line to line
    let mut solver_generator = movegen::KurniaMoveGenerator::new(&game_config);
    let players = usize::from(game_config.num_players());
    let mut racks = vec![Vec::new(); players];
    let mut off_board = Vec::new();
    // each line's prune: its words, the builder of its graph, and the graph,
    // kept from line to line (the graph is refilled before it is read)
    let mut vec_of_words = Vec::<bites::Bites>::new();
    let mut builder = build::Builder::default();
    let mut smaller_graph = build::GameGraph::default();
    let file_contents = std::fs::read_to_string(path)?;
    let graphs = &wolges::movegen::Vocab::bare(&kwg);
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
            wolges::return_error!(format!(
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
        game_config.tiles_off_board_into(board_tiles, &mut off_board)?;
        for rack in &racks {
            game_config
                .take_rack(&mut off_board, rack)
                .map_err(|e| error::new(format!("line {line_number}: {e}")))?;
        }

        vec_of_words.clear();
        move_generator.gen_remaining_words(
            &movegen::BoardSnapshot::new(board_tiles, &game_config, graphs, &empty_klv),
            |word: &[u8]| vec_of_words.push(word.into()),
        )?;
        builder.refill_graph_for_game(&mut smaller_graph, &game_config, &vec_of_words)?;
        let smaller_kwg = smaller_graph.kwg();

        let line = Line {
            game_config: &game_config,
            graphs: &wolges::movegen::Vocab::new(
                &game_config,
                smaller_kwg,
                solver_tables(solving.lean),
            )?,
            run_letters: smaller_graph.run_letters(),
            board_tiles,
            racks: &racks,
            scoreless,
            player,
            line_number,
        };
        let (solved, generator) = if players == 2 {
            solve_line::<true>(line, solving, solver_generator)
        } else {
            solve_line::<false>(line, solving, solver_generator)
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
#[command(
    about = "solve an endgame position; with no arguments, solve the built-in example",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
#[command(arg(wolges::twin!(peg_estimates, "no-peg-estimates")))]
#[command(arg(wolges::twin!(no_peg_cuts, "peg-cuts")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, help = "worker threads [default: every core]")]
    threads: Option<std::num::NonZeroUsize>,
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
    #[arg(long, help = "path to a word graph built for the game")]
    kwg: String,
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
    #[arg(
        long,
        value_name = "OUT",
        conflicts_with_all = ["batch", "rack"],
        help = "write to OUT (- for stdout) the word graph of the words this board can still \
                take, built for the game in the given graph's format, and solve \
                nothing; give a word graph and a fen"
    )]
    prune_words: Option<String>,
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

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let game_config = cli.game.make_game_config()?;
    if let Some(out_path) = &cli.prune_words {
        let Some(fen) = &cli.fen else {
            wolges::return_error!("--prune-words needs a fen".to_string());
        };
        return Ok(prune_words(
            &game_config,
            cli.kbwg,
            &cli.kwg,
            fen,
            out_path,
        )?);
    }
    game_config.supports(game_config::Op::Endgame)?;
    let solving = Solving {
        lean: cli.lean,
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
        threads: (cli.threads).map_or_else(parallelism::available, std::num::NonZeroUsize::get),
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
    let kwg_path = cli.kwg;
    match (cli.batch, cli.fen, cli.rack) {
        (Some(batch_path), None, None) => {
            let kwg =
                kwg::kbwg_from_bytes_alloc(wolges::whole_file::read_whole(&kwg_path)?, cli.kbwg)?;
            refuse_a_wider_graph(&kwg, &game_config, &kwg_path)?;
            let kwg = movegen::into_graph_for_rules(&game_config, kwg)?;
            return Ok(run_batch(
                game_config,
                kwg,
                &batch_path,
                &cli.out,
                &solving,
            )?);
        }
        (None, Some(fen), Some(rack)) => {
            return Ok(run_cli(
                &game_config,
                cli.kbwg,
                &kwg_path,
                &fen,
                &rack,
                cli.score_diff,
                &solving,
            )?);
        }
        (None, None, None) => {}
        _ => wolges::return_error!("give a fen and a rack, or --batch".to_string()),
    }

    let data = [
        r#"
      {
        "actual_lexicon": "NWL18",
        "lexicon": "NWL23",
        "rack": [ 0, 1, 5, 9, 14, 18, 21 ],
        "board": [
          [  0,  0,  0,  0,  0,  2,  5, 18,  7, 19,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0, 16,  1,  0,  0,  0, 21,  0,  0,  0,  0,  0 ],
          [  0,  0, 17,  1,  9,  4,  0,  0,  0, 18,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  2,  5,  5,  0,  0,  0,  6,  0,  0, 19,  0,  0 ],
          [  0, 16,  0,  5, 20,  0,  0, 22,  9,  1, 20,  9,  3,  0,  0 ],
          [ 13,  1,  0, 20,  1, 23,  0,  0,  0, -3,  0,  0,  8,  0,  0 ],
          [  5, 19,  0,  0,  0,  9, 19,  0,  0,  5,  0,  0,  1,  0,  0 ],
          [  1, 20,  0,  6, 15, 12,  9,  1,  0,  0,  0,  0, 22,  0,  0 ],
          [ 12,  9,  0, 12,  0,  5, 24,  0,  5,  0,  0,  0,  0,  0,  0 ],
          [  0, 14,  0, 15,  0,  4,  0,  0, 14,  0,  0, 25,  0,  0,  0 ],
          [  0,  7, 14, 21,  0,  0,  3,  0, 10,  5, 20,  5,  0,  0,  0 ],
          [  0,  0,  5, 18,  0,  0, 15,  8, 15,  0,  0, 14,  0,  0,  0 ],
          [  0,  0, 15,  0,  0,  0,  7, 15, 25,  0,  0,  0,  0,  0,  0 ],
          [  0,  9, 14,  4, 15, 23,  0, 21,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  4, 15, 18, 18,  0,  0,  0,  0,  0,  0,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL18",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/SBRtWRzo?turn=22",
        "rack": [ 5, 9, 10, 12, 13, 19, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 17,  9 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0, 18 ],
          [  0,  0,  0,  0,  0,  0,  0,  0, 22,  9, 18,  5,-12,  1, 25 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 14,  0,  0 ],
          [  0, 11,  0,  0,  0,  0,  0,  0,  0,  6,  0, 20,  9, 26,  0 ],
          [  0,  1,  0,  0,  0,  0,  0,  0,  0, 12,  0,  0,  3,  0,  0 ],
          [  3, 18,  9,  2,  0, 19,  8,  1, 22,  5,  0,  2, 15, 14,  4 ],
          [  0, 18,  0,  0,  7, 21, 13,  0,  0,  5, 23,  5, 19,  0,  9 ],
          [ 16,  9,  0,  0,  0, 12,  0,  0,  0, 20,  1, 14,  0,  0, 19 ],
          [ 12,  0,  0,  0,  0,  6,  0,  7,  0,  0,  5, 20,  0,  0,  5 ],
          [ 21,  0, 21,  8,  0,  9,  0, 21,  0,  0,  0, 15,  0, 16,  1 ],
          [ 14,  0, 14, 15,  0, 20,  0, 25,  0,  0,  0,  0,  0, 15,-19 ],
          [  7,  1,  4,  1, 18,  5, 14,  5,  0,  0,  0,  0,  0, 15,  5 ],
          [  5,  0, 15, 24,  0,  0,  0,  4,  0,  0,  0,  0,  0,  0,  4 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL18",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/SBRtWRzo?turn=22, LIM(A)S, G(AE)",
        "rack": [ 5, 10, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 17,  9 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0, 18 ],
          [  0,  0,  0,  0,  0,  0,  0,  0, 22,  9, 18,  5,-12,  1, 25 ],
          [  0,  0,  0,  0,  0,  0,  0, 12,  0,  0,  0,  0, 14,  0,  0 ],
          [  0, 11,  0,  0,  0,  0,  0,  9,  0,  6,  0, 20,  9, 26,  0 ],
          [  0,  1,  0,  0,  0,  0,  0, 13,  0, 12,  0,  0,  3,  0,  0 ],
          [  3, 18,  9,  2,  0, 19,  8,  1, 22,  5,  0,  2, 15, 14,  4 ],
          [  0, 18,  0,  0,  7, 21, 13, 19,  0,  5, 23,  5, 19,  0,  9 ],
          [ 16,  9,  0,  0,  1, 12,  0,  0,  0, 20,  1, 14,  0,  0, 19 ],
          [ 12,  0,  0,  0,  5,  6,  0,  7,  0,  0,  5, 20,  0,  0,  5 ],
          [ 21,  0, 21,  8,  0,  9,  0, 21,  0,  0,  0, 15,  0, 16,  1 ],
          [ 14,  0, 14, 15,  0, 20,  0, 25,  0,  0,  0,  0,  0, 15,-19 ],
          [  7,  1,  4,  1, 18,  5, 14,  5,  0,  0,  0,  0,  0, 15,  5 ],
          [  5,  0, 15, 24,  0,  0,  0,  4,  0,  0,  0,  0,  0,  0,  4 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL18",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/SBRtWRzo?turn=22, MIS",
        "rack": [ 1, 5, 9, 15, 15, 18, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 17,  9 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0, 18 ],
          [  0,  0,  0,  0,  0,  0,  0,  0, 22,  9, 18,  5,-12,  1, 25 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 14,  0,  0 ],
          [  0, 11,  0,  0,  0,  0,  0,  0,  0,  6,  0, 20,  9, 26,  0 ],
          [  0,  1,  0,  0,  0,  0,  0,  0,  0, 12,  0,  0,  3,  0,  0 ],
          [  3, 18,  9,  2,  0, 19,  8,  1, 22,  5,  0,  2, 15, 14,  4 ],
          [  0, 18,  0,  0,  7, 21, 13,  0,  0,  5, 23,  5, 19,  0,  9 ],
          [ 16,  9,  0,  0,  0, 12,  0,  0,  0, 20,  1, 14,  0,  0, 19 ],
          [ 12,  0,  0,  0,  0,  6,  0,  7,  0,  0,  5, 20,  0,  0,  5 ],
          [ 21,  0, 21,  8,  0,  9,  0, 21,  0,  0,  0, 15,  0, 16,  1 ],
          [ 14,  0, 14, 15,  0, 20,  0, 25,  0, 13,  9, 19,  0, 15,-19 ],
          [  7,  1,  4,  1, 18,  5, 14,  5,  0,  0,  0,  0,  0, 15,  5 ],
          [  5,  0, 15, 24,  0,  0,  0,  4,  0,  0,  0,  0,  0,  0,  4 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL20",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/iUsasmWy?turn=24",
        "rack": [ 1, 5, 5, 15, 19, 23, 0 ],
        "board": [
          [ 22,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  9,  0,  0,  0,  0,  0,  0,  0,  0,  0,  7,  0,  0,  0,  0 ],
          [ 14,  0,  0, 20,  0,  0,  0,  0,  0,  0, 18,  0,  0,  0,  0 ],
          [ 25,  0,  0,  5,  0,  0,  0, 19, 17, 21,  9,  4,  0,  0,  0 ],
          [ 12, 15,  1, 20,  8,  0,  0,  0,  1,  0, 16,  9,  0,  0,  0 ],
          [  0, 23,  9, 18,  5,  0, 20,  5, 20,  0,  0,-22,  0,  0,  0 ],
          [ 15, 12, 12,  1,  0,  2,  1,  7,  0,  0,  0, 15,  0,  0,  0 ],
          [  0,  0,  0,  3, 18,  5,  4, 15,  0,  0,  2, 18,  1,  9, 14 ],
          [  0,  0, 18,  9,  5, 12, 19,  0,  0,  0,  0,  3,  0,  0,  0 ],
          [  0, 26,  5,  4,  0,  0,  0, 13,  0,  0,  0,  5,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 15,  0,  0, 25,  5,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 22,  9, 14, 15, 19,  0,  0,  0 ],
          [  0, 24, 21,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0 ],
          [  0, 21, 14, 10,  1, 13,  0, 14,  0, 11,  5,  6,  0,  0,  0 ],
          [  0,  0,  0,  0,  0, 15, 21, 20,  6,  9, 18,  5,  4,  0,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL20",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/iUsasmWy?turn=25",
        "rack": [ 1, 7, 8, 9, 14, 16, 20 ],
        "board": [
          [ 22,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  9,  0,  0,  0,  0,  0,  0,  0,  0,  0,  7,  0,  0,  0,  0 ],
          [ 14,  0,  0, 20,  0,  0,  0,  0,  0,  0, 18,  0,  0,  0,  0 ],
          [ 25,  0,  0,  5,  0,  0,  0, 19, 17, 21,  9,  4,  0,  0,  0 ],
          [ 12, 15,  1, 20,  8,  0,  0,  0,  1,  0, 16,  9,  0,  0,  0 ],
          [  0, 23,  9, 18,  5,  0, 20,  5, 20,  0,  0,-22,  0,  0,  0 ],
          [ 15, 12, 12,  1,  0,  2,  1,  7,  0,  0,  0, 15,  0,  0,  0 ],
          [  0,  0,  0,  3, 18,  5,  4, 15,  0,  0,  2, 18,  1,  9, 14 ],
          [  0,  0, 18,  9,  5, 12, 19,  0,  0,  0,  0,  3,  0,  0,  0 ],
          [  0, 26,  5,  4,  0,  0,  0, 13,  0,  0,  0,  5,  0,  0,  0 ],
          [ 23,  1,  5, 19,  0,  0,  0, 15,  0,  0, 25,  5,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 22,  9, 14, 15, 19,  0,  0,  0 ],
          [  0, 24, 21,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0 ],
          [  0, 21, 14, 10,  1, 13,  0, 14,  0, 11,  5,  6,  0,  0,  0 ],
          [  0,  0,  0,  0,  0, 15, 21, 20,  6,  9, 18,  5,  4,  0,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "NWL20",
        "lexicon": "NWL23",
        "source": "https://woogles.io/game/iUsasmWy?turn=26",
        "rack": [ 5, 15, 0 ],
        "board": [
          [ 22,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  9,  0,  0,  0,  0,  0,  0,  0,  0,  0,  7,  0,  0,  0,  0 ],
          [ 14,  0,  0, 20,  0,  0,  0,  0,  0,  0, 18,  0,  0,  0,  0 ],
          [ 25,  0,  0,  5,  0,  0,  0, 19, 17, 21,  9,  4,  0,  0,  0 ],
          [ 12, 15,  1, 20,  8,  0,  0,  0,  1,  0, 16,  9,  0,  0,  0 ],
          [  0, 23,  9, 18,  5,  0, 20,  5, 20,  0,  0,-22,  0,  0,  0 ],
          [ 15, 12, 12,  1,  0,  2,  1,  7,  0,  0,  0, 15,  0, 16,  0 ],
          [  0,  0,  0,  3, 18,  5,  4, 15,  0,  0,  2, 18,  1,  9, 14 ],
          [  0,  0, 18,  9,  5, 12, 19,  0,  0,  0,  0,  3,  0, 20,  0 ],
          [  0, 26,  5,  4,  0,  0,  0, 13,  0,  0,  0,  5,  0,  8,  0 ],
          [ 23,  1,  5, 19,  0,  0,  0, 15,  0,  0, 25,  5,  0,  9,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 22,  9, 14, 15, 19,  0, 14,  0 ],
          [  0, 24, 21,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  7,  0 ],
          [  0, 21, 14, 10,  1, 13,  0, 14,  0, 11,  5,  6,  0,  0,  0 ],
          [  0,  0,  0,  0,  0, 15, 21, 20,  6,  9, 18,  5,  4,  0,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "CSW19",
        "lexicon": "CSW24",
        "source": "https://woogles.io/game/mQLyde5N?turn=29",
        "rack": [ 4, 9, 12, 12, 19, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 16,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23,  5,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0, 20, 15,  5,  4,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  3, 15, 19, 13,  9,  3,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 15,  8, 13,  0,  0,  0, 18,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  5, 18,  0, 17,  9, 14 ],
          [  0,  0,  0,  0,  0,  0, 22, 15, 24,  0, 21, 18,  9, 14,  5 ],
          [  0,  0,  0,  0,  0,  0,  0, 15, 21, 16,  1,  0,  0,  7,  0 ],
          [  0,  0,  0,  0,  0, 11,  1, 20,  0,  5, 14,  0, 26,  5,  4 ],
          [  7,  0,  0,  0,  6,  1,  5,  0,  2,  8,  1, 10,  9,  0,  1 ],
          [ 21, 18,  0,  7,  1,  5,  0,  0, 18,  0,  0,  5, 14,  0, 23 ],
          [ 22,  1, 21,  0,  0,  0,  0,  0, 18,  0,  0,  1,  5,  0, 20 ],
          [  0,  9, -7, 14, 15,  2, 12,  5,  0,  9, 15, 14,  0,  0,  0 ],
          [  0,  4,  0, 25, 15,  0,  0, 19,  1, 20,  9, 19,  6, 25,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "CSW19",
        "lexicon": "CSW24",
        "source": "https://woogles.io/game/mQLyde5N?turn=30",
        "rack": [ 0, 5, 9, 12, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 12,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 16,  9,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23,  5,  4,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0, 20, 15,  5,  4,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  3, 15, 19, 13,  9,  3,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 15,  8, 13,  0,  0,  0, 18,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  5, 18,  0, 17,  9, 14 ],
          [  0,  0,  0,  0,  0,  0, 22, 15, 24,  0, 21, 18,  9, 14,  5 ],
          [  0,  0,  0,  0,  0,  0,  0, 15, 21, 16,  1,  0,  0,  7,  0 ],
          [  0,  0,  0,  0,  0, 11,  1, 20,  0,  5, 14,  0, 26,  5,  4 ],
          [  7,  0,  0,  0,  6,  1,  5,  0,  2,  8,  1, 10,  9,  0,  1 ],
          [ 21, 18,  0,  7,  1,  5,  0,  0, 18,  0,  0,  5, 14,  0, 23 ],
          [ 22,  1, 21,  0,  0,  0,  0,  0, 18,  0,  0,  1,  5,  0, 20 ],
          [  0,  9, -7, 14, 15,  2, 12,  5,  0,  9, 15, 14,  0,  0,  0 ],
          [  0,  4,  0, 25, 15,  0,  0, 19,  1, 20,  9, 19,  6, 25,  0 ]
        ]
      }
    "#,
        r#"
      {
        "actual_lexicon": "CSW19",
        "lexicon": "CSW24",
        "source": "https://woogles.io/game/mQLyde5N?turn=28",
        "rack": [ 0, 5, 5, 9, 12, 16, 20 ],
        "board": [
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 23,  0,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0, 20, 15,  5,  4,  0,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  3, 15, 19, 13,  9,  3,  0 ],
          [  0,  0,  0,  0,  0,  0,  0, 15,  8, 13,  0,  0,  0, 18,  0 ],
          [  0,  0,  0,  0,  0,  0,  0,  0,  0,  5, 18,  0, 17,  9, 14 ],
          [  0,  0,  0,  0,  0,  0, 22, 15, 24,  0, 21, 18,  9, 14,  5 ],
          [  0,  0,  0,  0,  0,  0,  0, 15, 21, 16,  1,  0,  0,  7,  0 ],
          [  0,  0,  0,  0,  0, 11,  1, 20,  0,  5, 14,  0, 26,  5,  4 ],
          [  7,  0,  0,  0,  6,  1,  5,  0,  2,  8,  1, 10,  9,  0,  1 ],
          [ 21, 18,  0,  7,  1,  5,  0,  0, 18,  0,  0,  5, 14,  0, 23 ],
          [ 22,  1, 21,  0,  0,  0,  0,  0, 18,  0,  0,  1,  5,  0, 20 ],
          [  0,  9, -7, 14, 15,  2, 12,  5,  0,  9, 15, 14,  0,  0,  0 ],
          [  0,  4,  0, 25, 15,  0,  0, 19,  1, 20,  9, 19,  6, 25,  0 ]
        ]
      }
    "#,
    ][9];
    let question = serde_json::from_str::<Question>(data)?;
    let _ = question;
    let mut ps = play_scorer::PlayScorer::new();
    // https://github.com/domino14/macondo/issues/154
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_polish_game_config(),
        "OSPS49", // actually "OSPS44",
        r"#character-encoding UTF-8
#player1 1 ptf1559
#player2 2 smut3k
>1: AHIJOUY 8F HUJA +20 20
>1: AHIJOUY --  -20 0
>2: ĆĘIKPST 8G STĘPIĆ +46 46
>1: AHIJOUY 7I HOI +24 24
>2: CFKNWYZ J5 CZ..Y +10 56
>1: AJMSUWY -  +0 24
>2: FKLNŃWW -  +0 56
>1: AJMSUWY -J +0 24
>2: FKLNŃWW -KWŃW +0 56
>1: AAMSUWY 9F AU +14 38
>2: AFLLŁNO 5J .ŁA +12 68
>1: AAMSWYZ 10E SAMY +18 56
>2: CEFLLNO 11C CLE +14 82
>1: AEŁNRWZ 12D AR +13 69
>2: FLNOOOW L3 FL.N +18 100
>1: DEŁNTWZ 13E WENT +10 79
>2: EJNOOOW H13 .EJ +18 118
>1: ?ADIŁZZ 15A ZDZIAŁa. +89 168
>2: IKNOOOW I13 ON +12 130
>1: ABEIMNS 12I SAMBIE +21 189
>2: IIKOOTW M11 K.I +8 138
>1: ?EJNŚWW A14 E. +2 191
>2: AILOOTW C11 .LI +14 152
>1: ?JNNŚWW 12C (.A.)W +7 198
>2: AOOOTWŹ -Ź +0 152
>1: ?AJNNŚW 3L .iŚ +20 218
>2: AGOOOTW K10 GA.O +14 166
>1: AIJNNRW 4L .I +4 222
>2: OORSTWY N12 .WY +10 176
>1: AJNNRRW 11J J. +8 230
>2: ADOORST 12C ....O +8 184
>1: ANNPRRW 9F ..R +10 240
>2: ADORSTY J14 DY +16 200
>1: ACNNPRW 13A CN. +8 248
>2: AOOPRST 10B PO +13 213
>1: ADNPRWZ H8 ...P +7 255
>2: AEKORST 2M KET +25 238
>2: AEKORST --  -25 213
>1: AĄDNRWZ 15J .ARD +7 262
>2: AEKORST 2N ET +18 231
>1: ĄBEGNWZ O1 E. +9 271
>2: AKKORSŹ C10 ....S. +8 239
>1: ĄBGNWZZ 13M ..Ą +7 278
>2: AIKKORŹ M9 RA... +7 246
>1: BGNŃWZZ 10K .N.Ń +26 304
>2: IKKMOŹŻ 9M .OK +12 258
#>1: BGHUWZZ N7 ZG.. +12 316
#>2: IKMÓŹŻ M1 ŻM.. +13 271
#>1: BHUWZ -  +0 316
#>2: IKÓŹ B8 KÓ. +9 280
#>1: BHUWZ -  +0 316
#>2: IŹ 8B .IŹ +21 301
#>2:  (BHUWZ) +22 323
    ",
        "BGHUWZZ",
    )?;
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_polish_game_config(),
        "OSPS49", // actually "OSPS44",
        r"#character-encoding UTF-8
#player1 1 ptf1559
#player2 2 smut3k
>1: AHIJOUY 8F HUJA +20 20
>1: AHIJOUY --  -20 0
>2: ĆĘIKPST 8G STĘPIĆ +46 46
>1: AHIJOUY 7I HOI +24 24
>2: CFKNWYZ J5 CZ..Y +10 56
>1: AJMSUWY -  +0 24
>2: FKLNŃWW -  +0 56
>1: AJMSUWY -J +0 24
>2: FKLNŃWW -KWŃW +0 56
>1: AAMSUWY 9F AU +14 38
>2: AFLLŁNO 5J .ŁA +12 68
>1: AAMSWYZ 10E SAMY +18 56
>2: CEFLLNO 11C CLE +14 82
>1: AEŁNRWZ 12D AR +13 69
>2: FLNOOOW L3 FL.N +18 100
>1: DEŁNTWZ 13E WENT +10 79
>2: EJNOOOW H13 .EJ +18 118
>1: ?ADIŁZZ 15A ZDZIAŁa. +89 168
>2: IKNOOOW I13 ON +12 130
>1: ABEIMNS 12I SAMBIE +21 189
>2: IIKOOTW M11 K.I +8 138
>1: ?EJNŚWW A14 E. +2 191
>2: AILOOTW C11 .LI +14 152
>1: ?JNNŚWW 12C ...W +7 198
>2: AOOOTWŹ -Ź +0 152
>1: ?AJNNŚW 3L .iŚ +20 218
>2: AGOOOTW K10 GA.O +14 166
>1: AIJNNRW 4L .I +4 222
>2: OORSTWY N12 .WY +10 176
>1: AJNNRRW 11J J. +8 230
>2: ADOORST 12C ....O +8 184
>1: ANNPRRW 9F ..R +10 240
>2: ADORSTY J14 DY +16 200
>1: ACNNPRW 13A CN. +8 248
>2: AOOPRST 10B PO +13 213
>1: ADNPRWZ H8 ...P +7 255
>2: AEKORST 2M KET +25 238
>2: AEKORST --  -25 213
>1: AĄDNRWZ 15J .ARD +7 262
>2: AEKORST 2N ET +18 231
>1: ĄBEGNWZ O1 E. +9 271
>2: AKKORSŹ C10 ....S. +8 239
>1: ĄBGNWZZ 13M ..Ą +7 278
>2: AIKKORŹ M9 RA... +7 246
>1: BGNŃWZZ 10K .N.Ń +26 304
>2: IKKMOŹŻ 9M .OK +12 258
>1: BGHUWZZ N7 ZG.. +12 316
#>2: IKMÓŹŻ M1 ŻM.. +13 271
#>1: BHUWZ -  +0 316
#>2: IKÓŹ B8 KÓ. +9 280
#>1: BHUWZ -  +0 316
#>2: IŹ 8B .IŹ +21 301
#>2:  (BHUWZ) +22 323
    ",
        "IKMÓŹŻ",
    )?;
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_polish_game_config(),
        "OSPS49", // actually "OSPS44",
        r"#character-encoding UTF-8
#player1 1 ptf1559
#player2 2 smut3k
>1: AHIJOUY 8F HUJA +20 20
>1: AHIJOUY --  -20 0
>2: ĆĘIKPST 8G STĘPIĆ +46 46
>1: AHIJOUY 7I HOI +24 24
>2: CFKNWYZ J5 CZ..Y +10 56
>1: AJMSUWY -  +0 24
>2: FKLNŃWW -  +0 56
>1: AJMSUWY -J +0 24
>2: FKLNŃWW -KWŃW +0 56
>1: AAMSUWY 9F AU +14 38
>2: AFLLŁNO 5J .ŁA +12 68
>1: AAMSWYZ 10E SAMY +18 56
>2: CEFLLNO 11C CLE +14 82
>1: AEŁNRWZ 12D AR +13 69
>2: FLNOOOW L3 FL.N +18 100
>1: DEŁNTWZ 13E WENT +10 79
>2: EJNOOOW H13 .EJ +18 118
>1: ?ADIŁZZ 15A ZDZIAŁa. +89 168
>2: IKNOOOW I13 ON +12 130
>1: ABEIMNS 12I SAMBIE +21 189
>2: IIKOOTW M11 K.I +8 138
>1: ?EJNŚWW A14 E. +2 191
>2: AILOOTW C11 .LI +14 152
>1: ?JNNŚWW 12C ...W +7 198
>2: AOOOTWŹ -Ź +0 152
>1: ?AJNNŚW 3L .iŚ +20 218
>2: AGOOOTW K10 GA.O +14 166
>1: AIJNNRW 4L .I +4 222
>2: OORSTWY N12 .WY +10 176
>1: AJNNRRW 11J J. +8 230
>2: ADOORST 12C ....O +8 184
>1: ANNPRRW 9F ..R +10 240
>2: ADORSTY J14 DY +16 200
>1: ACNNPRW 13A CN. +8 248
>2: AOOPRST 10B PO +13 213
>1: ADNPRWZ H8 ...P +7 255
>2: AEKORST 2M KET +25 238
>2: AEKORST --  -25 213
>1: AĄDNRWZ 15J .ARD +7 262
>2: AEKORST 2N ET +18 231
>1: ĄBEGNWZ O1 E. +9 271
>2: AKKORSŹ C10 ....S. +8 239
>1: ĄBGNWZZ 13M ..Ą +7 278
>2: AIKKORŹ M9 RA... +7 246
>1: BGNŃWZZ 10K .N.Ń +26 304
>2: IKKMOŹŻ 9M .OK +12 258
>1: BGHUWZZ N7 ZG.. +12 316
>2: IKMÓŹŻ M1 ŻM.. +13 271
>1: BHUWZ -  +0 316
>2: IKÓŹ 1L I. +7 280
#>1: BHUWZ -  +0 316
#>2: IŹ 8B .IŹ +21 301
#>2:  (BHUWZ) +22 323
    ",
        "BHUWZ",
    )?;
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_polish_game_config(),
        "OSPS49", // actually "OSPS44",
        r"#character-encoding UTF-8
#player1 1 ptf1559
#player2 2 smut3k
>1: AHIJOUY 8F HUJA +20 20
>1: AHIJOUY --  -20 0
>2: ĆĘIKPST 8G STĘPIĆ +46 46
>1: AHIJOUY 7I HOI +24 24
>2: CFKNWYZ J5 CZ..Y +10 56
>1: AJMSUWY -  +0 24
>2: FKLNŃWW -  +0 56
>1: AJMSUWY -J +0 24
>2: FKLNŃWW -KWŃW +0 56
>1: AAMSUWY 9F AU +14 38
>2: AFLLŁNO 5J .ŁA +12 68
>1: AAMSWYZ 10E SAMY +18 56
>2: CEFLLNO 11C CLE +14 82
>1: AEŁNRWZ 12D AR +13 69
>2: FLNOOOW L3 FL.N +18 100
>1: DEŁNTWZ 13E WENT +10 79
>2: EJNOOOW H13 .EJ +18 118
>1: ?ADIŁZZ 15A ZDZIAŁa. +89 168
>2: IKNOOOW I13 ON +12 130
>1: ABEIMNS 12I SAMBIE +21 189
>2: IIKOOTW M11 K.I +8 138
>1: ?EJNŚWW A14 E. +2 191
>2: AILOOTW C11 .LI +14 152
>1: ?JNNŚWW 12C ...W +7 198
>2: AOOOTWŹ -Ź +0 152
>1: ?AJNNŚW 3L .iŚ +20 218
>2: AGOOOTW K10 GA.O +14 166
>1: AIJNNRW 4L .I +4 222
>2: OORSTWY N12 .WY +10 176
>1: AJNNRRW 11J J. +8 230
>2: ADOORST 12C ....O +8 184
>1: ANNPRRW 9F ..R +10 240
>2: ADORSTY J14 DY +16 200
>1: ACNNPRW 13A CN. +8 248
>2: AOOPRST 10B PO +13 213
>1: ADNPRWZ H8 ...P +7 255
>2: AEKORST 2M KET +25 238
>2: AEKORST --  -25 213
>1: AĄDNRWZ 15J .ARD +7 262
>2: AEKORST 2N ET +18 231
>1: ĄBEGNWZ O1 E. +9 271
>2: AKKORSŹ C10 ....S. +8 239
>1: ĄBGNWZZ 13M ..Ą +7 278
>2: AIKKORŹ M9 RA... +7 246
>1: BGNŃWZZ 10K .N.Ń +26 304
>2: IKKMOŹŻ 9M .OK +12 258
>1: BGHUWZZ N7 ZG.. +12 316
>2: IKMÓŹŻ M1 ŻM.. +13 271
>1: BHUWZ -  +0 316
>2: IKÓŹ 1L I. +7 280
>1: BHUWZ 7M B.U +10 316
    ",
        "KÓŹ",
    )?;
    // https://woogles.io/game/8hg8XMSK?turn=28
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_english_game_config(),
        "ECWL",
        r"#character-encoding UTF-8
#description Created with Macondo
#id io.woogles 8hg8XMSK
#lexicon ECWL
#note Variant: classic
#note BoardLayout: CrosswordGame
#note LetterDistribution: english
#player1 deldar182 deldar182
#player2 BobaFett BobaFett
>deldar182: EFHIIST H8 IF +10 10
>BobaFett: ADENRRV -RV +0 0
>deldar182: EEHIOST G8 OI +11 21
>BobaFett: ACDEFNR 9F D..F +15 15
>deldar182: EEHPSTU 7F UP +15 36
>BobaFett: ACEEINR E5 NICE +19 34
>deldar182: EEEHLST D8 HEELS +33 69
>BobaFett: ACEERST C2 CREATES +76 110
>deldar182: EETTUUV 11D .UV +12 81
>BobaFett: EIKLTWX 4A WE.K +30 140
>deldar182: EEOTTUY F9 .U.ET +11 92
>BobaFett: EEILLTX A4 .ILLET +27 167
>deldar182: EGOTTYZ -GOTYZ +0 92
>BobaFett: DEGHIOX B9 OX +27 194
>deldar182: AEEGOPT 10I AGE +13 105
>BobaFett: BDEGHIO 11I BOD +29 223
>deldar182: ELOPRTY L11 YO +20 125
>BobaFett: AAEGHIT C12 AHI +14 237
>deldar182: ELMPRTT K5 TEMPT.. +24 149
>BobaFett: AAEGRTW B12 WAG +31 268
>deldar182: ADLNRSU 13K DUAL +16 165
>BobaFett: AEOOORT 2C .OO +5 273
>deldar182: ?MNNORS 1E NORM +20 185
>BobaFett: AAEORRT 14J AORTA +30 303
>deldar182: ?EGINNS 15F ENdINGS +90 275
>BobaFett: DENRRVY 8K .ERVY +42 345
>deldar182: AABIIJS J4 JAB +30 305
    ",
        "DNNQRRZ",
    )?;
    // https://woogles.io/game/YDRLWKJj?turn=23
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_english_game_config(),
        "CSW24", // actually "CSW21",
        r"#character-encoding UTF-8
#description Created with Macondo
#id io.woogles YDRLWKJj
#lexicon CSW21
#note BoardLayout: CrosswordGame
#note LetterDistribution: english
#player1 thams Adheesha Dissanayake
#player2 STEEBot STEEBot
>thams: CDIKNNY 8H DICKY +38 38
>STEEBot: GILOQUW K5 GOW. +24 24
>thams: BEIMNNP L4 PINE. +30 68
>STEEBot: EFGILQU I7 F.QUE +31 55
>thams: BLMNRRU 11H B.RM +16 84
>STEEBot: GGIILNR H11 .LING +27 82
>thams: AILNRRU 12K UR +8 92
>STEEBot: GIIPRST M3 GIP +22 104
>thams: AAILNRS 15D LARI.ANS +60 152
>STEEBot: EEIRSST 12G E.S +21 125
>thams: AANSTTZ 14E ZA +28 180
>STEEBot: AEIORST H1 ASTEROI. +85 210
>thams: AENSTTX 2A SEXTANT. +84 264
>STEEBot: DEEINNU 3B NIED +35 245
>thams: ADEHIOR 1A OH +27 291
>STEEBot: ?EHNTUV F10 HUT +18 263
>thams: ADEEIOR 4D DOE +20 311
>STEEBot: ??AENTV M9 VAuNTEd +77 340
>thams: AACEILR 10D AC. +8 319
>STEEBot: EEIJOVY C7 JIVE +35 375
>thams: ABEILRU B10 BURIAL +46 365
>STEEBot: AEOOOTY A13 OYE +31 406
#>thams: DEEMORW 8A WE.D +30 395
#>STEEBot: AFLOOT N1 FOOT +22 428
#>thams: EMOR O1 EM +31 426
#>STEEBot: AL D6 LA. +13 441
#>STEEBot: (OR) +4 445
    ",
        "DEEMORW",
    )?;
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_german_game_config(),
        "RD28",
        r"#player1 Thomas Thomas
#player2 Alex Alex
#description Saved by Elise version 0.1.8
#lexicon GERMAN
>Thomas: DEEINNR H4 DIENERN +66 66
>Alex: EEHORSZ 7F ZON +8 8
>Thomas: FO 10F FON +15 81
>Alex: EEEHJRS G6 JO +15 23
>Thomas: AGLRTÖÜ -LÖÜ +0 81
>Alex: EEEHRSS I7 EH +15 38
>Thomas: U F7 ZU +4 85
>Alex: EEMMRSS 11H SEMS +20 58
>Thomas: CEEHIRS K4 SCHIERES +74 159
>Alex: EMMNNRU 4A NUMMERND +76 134
>Thomas: ADEEHRT A3 ANDREHTE +77 236
>Alex: GILOSÖ? 4J ÖSI +20 154
>Thomas: NNV E3 VENN +18 254
>Alex: EGLOST? M2 LOSGEhT +79 233
>Thomas: ADS N1 DAS +15 269
>Alex: EHKNRTY 10J HENRY +48 281
#note 4-ply winprob simulation (1150), +11.25 / 45.5% [54.18s]
>Thomas: AKM C2 KAMM +22 291
>Alex: EEKNTTÄ 8M TÄT +24 305
>Thomas: ABST O1 ABTS +37 328
>Alex: EEEGKNT F10 FEG +7 312
>Thomas: IX B9 IX +52 380
>Alex: EEKNTUÜ 11A TENÜ +29 341
>Thomas: CENT 13C CENT +22 402
>Alex: EGKRSU? D9 KRÜGE +28 369
>Thomas: FL 7A ELF +11 413
>Alex: EIILSU? 6J UH +5 374
>Thomas: UW O6 WUT +5 418
#>Alex: EIILQS? O10 SEIL +22 396
#>Alex: EIILQS? -- -22 374
#>Thomas: ABDEPUU J3 BÖ +11 429
#>Alex: EIILQS? N10 YEtI +12 386
#>Thomas: ADEPUU M13 PUD +22 451
#>Alex: ILQS 14L LUS +34 420
#>Thomas: AEU G1 AUEN +5 456
#>Thomas: (IQ) +22 478
    ",
        "EIILQS?",
    )?;
    let question = Question::from_fen(
        &game_config::make_english_game_config(),
        "NWL23", // actually "NWL20",
        "5BERGS5/4PA3U5/2QAID3R5/3BEE3F2S2/1P1ET2VIATIC2/MA1TAW3c2H2/ES3IS2E2A2/AT1FOLIA4V2/LI1L1EX1E6/1N1O1D2N2Y3/1GNU2C1JETE3/2ER2OHO2N3/2O3GOY6/1INDOW1U7/4DORR7",
        "IKLMTZ",
    )?;
    let _ = question;
    let question = Question::from_fen(
        &game_config::make_english_game_config(),
        "CSW24", // actually "CSW21",
        "3J1Q1CILIA3/1GLUEISH3LAP1/3S1N5OXO1/3T3E2ZO3/4BROMATEs3/5E1Y2N4/2DUIT1DE6/1DIG1A1EM6/5I2p6/5L2OF2P2/4WO2REV1U2/4AR1KITINGS1/4U3ATT1HEY/4R5A2WE/CONFS1ABOVE2NA",
        "DEEIN",
    )?;
    // https://discord.com/channels/741321677828522035/768655474467012608/1010179294665916476
    // 353-236: +117
    let _ = question;
    let question = Question::from_fen(
        &game_config::make_english_game_config(),
        "CSW24", // actually "CSW19",
        "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA5A1/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOA1/UT1AT1N1L2FEH1/GUR2WIRER5/SNEEZED8", // 353-236: +117 "AHIILMM"
        "ADENOOO",
    )?;
    // 353-236: +117
    // Bob must helplessly pass 6 times in a row as Alfred starts with M8 PHO, then HAM/MAX, MAXI, MAXIM, MAXIMA, MAXIMAL. once Alfred is done now Bob can do AL/DAL/ODAL/NODAL/ENODAL, then LO/RORE to the E in ENODAL, then NOLO, to win by 1 point, for a total of 25 moves, 12 of which are passes
    let _ = question;
    // the question solved, and the rules it is asked under
    let game_config = game_config::make_english_game_config();
    let question = Question::from_fen(
        &game_config,
        "CSW24", // actually "CSW19",
        // "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HA1/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOA1/UT1AT1N1L2FEH1/GUR2WIRER5/SNEEZED8", // 9M H(A): +21 -96 "AIILMM"
        // "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HAM/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOA1/UT1AT1N1L2FEH1/GUR2WIRER5/SNEEZED8", // 9M (HA)M: +20 -76 "AIILM"
        // "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HAM/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOAI/UT1AT1N1L2FEH1/GUR2WIRER5/SNEEZED8", // 12I (mOA)I: +18 -58 "AILM"
        // "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HAM/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOAI/UT1AT1N1L2FEHM/GUR2WIRER5/SNEEZED8", // 13I (FEH)M: +28 -30 "AIL"
        // "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HAM/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOAI/UT1AT1N1L2FEHM/GUR2WIRER4A/SNEEZED8", // O9 (MAXIM)A: +17 -13 "IL"
        "14C/13QI/12FIE/10VEE1R/9KIT2G/8CIG1IDE/8UTA2AS/7ST1SYPh1/6JA4HAM/5WOLD2BOBA/3PLOT1R1NU1EX/Y1VEIN1NOR1mOAI/UT1AT1N1L2FEHM/GUR2WIRER4A/SNEEZED7L", // O9 (MAXIMA)L: +54 +41 "I"
        "ADENOOO",
    )?;
    let _ = question;
    // https://woogles.io/game/BLRma3oH?turn=20
    let _question = Question::from_gcg(
        &mut ps,
        &game_config::make_english_game_config(),
        "CSW24", // actually "CSW21",
        r"#character-encoding UTF-8
#description Created with Macondo
#id io.woogles BLRma3oH
#lexicon CSW21
#note Variant: classic
#note BoardLayout: CrosswordGame
#note LetterDistribution: english
#player1 STEEBot STEEBot
#player2 rak1507 rak1507
>STEEBot: AEHNORT 8H ANOTHER +78 78
>rak1507: AADEOOR 9J ROADEO +25 25
>STEEBot: AIIOOPU 7M POI +20 98
>rak1507: ABIMRSW 6K BRAW +39 64
>STEEBot: AINOOTU 5K OUT +24 122
>rak1507: AEGIIMS 10G IMAGE +23 87
>STEEBot: ?AINOST 4F rATIONS +75 197
>rak1507: EEFILSS 11D SELFIES +86 173
>STEEBot: EILNTXY 3G YEX +53 250
>rak1507: AIIMRUU -IIMUU +0 173
>STEEBot: ABIILNT 12A BINIT +26 276
>rak1507: AAEPRVY O9 .VERPAY +48 221
>STEEBot: AIKLNRS 14J KIRAN. +40 316
>rak1507: AAEFHMT B10 FA.TH +38 259
>STEEBot: ELLRSUW 7E WULL +10 326
>rak1507: AEEGIMO 6D MAGE +25 284
>STEEBot: DEORSVZ 15H DZO +45 371
>rak1507: DEEILNO C3 ELOINED +80 364
>STEEBot: EEJQRSV 8A RE.VES +49 420
#>rak1507: ?CGINTU 13K GUT +17 381
#>STEEBot: CDJQU E5 J...D +32 452
#>rak1507: ?CIN 13A I. +6 387
#>STEEBot: CQU H10 ..C +10 462
#>rak1507: ?CN A12 ..Ce +28 415
#>STEEBot: QU M12 U.. +3 465
#>rak1507: N D11 ..N +3 418
#>rak1507: (Q) +20 438
    ",
        "CGINTU?",
    )?;

    Ok(solve_question(
        &game_config,
        cli.kbwg,
        &kwg_path,
        &question,
        0,
        &solving,
    )?)
}

#[inline(always)]
fn run_cli(
    game_config: &game_config::GameConfig,
    kbwg: bool,
    kwg_path: &str,
    fen: &str,
    rack: &str,
    score_diff: i32,
    solving: &Solving,
) -> error::Returns<()> {
    let question = Question::from_fen(game_config, kwg_path, fen, rack)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(kwg_path)?,
        kbwg,
    )?);
    refuse_a_wider_graph(&kwg, game_config, kwg_path)?;
    let kwg = movegen::graph_for_rules(game_config, &kwg)?;
    solve_position(game_config, &kwg, &question, score_diff, solving)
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
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(kwg_path)?,
        kbwg,
    )?);
    refuse_a_wider_graph(&kwg, game_config, kwg_path)?;
    let kwg = movegen::graph_for_rules(game_config, &kwg)?;
    let mut fen_parser =
        display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
    let board_tiles = fen_parser.parse(fen)?.to_vec();
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut words = Vec::<bites::Bites>::new();
    move_generator.gen_remaining_words(
        &movegen::BoardSnapshot::new(
            &board_tiles,
            game_config,
            &wolges::movegen::Vocab::bare(&kwg),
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
fn refuse_a_wider_graph<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    game_config: &game_config::GameConfig,
    kwg_path: &str,
) -> error::Returns<()> {
    let alphabet_len = game_config.alphabet().len();
    if kwg.fits_alphabet(alphabet_len) {
        return Ok(());
    }
    wolges::return_error!(format!(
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
fn solver_tables(lean: bool) -> wolges::movegen::Tables {
    if lean {
        wolges::movegen::Tables::RackLengths
    } else {
        wolges::movegen::Tables::None
    }
}

#[inline]
fn graph_names_lexicon(kwg_path: &str, lexicon: &str) -> bool {
    std::path::Path::new(kwg_path)
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        == Some(lexicon)
}

#[inline(always)]
fn solve_question(
    game_config: &game_config::GameConfig,
    kbwg: bool,
    kwg_path: &str,
    question: &Question,
    score_diff: i32,
    solving: &Solving,
) -> error::Returns<()> {
    // of course this should be cached
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(kwg_path)?,
        kbwg,
    )?);
    if !graph_names_lexicon(kwg_path, &question.lexicon) {
        writeln!(
            std::io::stderr(),
            "warning: {kwg_path} is not named for the question's lexicon {}",
            question.lexicon
        )?;
    }
    refuse_a_wider_graph(&kwg, game_config, kwg_path)?;
    let kwg = movegen::graph_for_rules(game_config, &kwg)?;

    solve_position(game_config, &kwg, question, score_diff, solving)
}

#[inline(always)]
fn solve_position<N: kwg::Node>(
    game_config: &game_config::GameConfig,
    kwg: &std::sync::Arc<kwg::Kwg<N>>,
    question: &Question,
    score_diff: i32,
    solving: &Solving,
) -> error::Returns<()> {
    let alphabet = game_config.alphabet();
    let alphabet_len_without_blank = alphabet.len() - 1;

    // note: this allocates
    let mut available_tally = (0..alphabet.len())
        .map(|tile| alphabet.freq(tile))
        .collect::<Box<_>>();

    if question.rack.len() > game_config.rack_size() as usize {
        wolges::return_error!(format!(
            "rack has {} {}, a rack holds {}",
            question.rack.len(),
            text::plural(&question.rack.len(), "tile", "tiles"),
            game_config.rack_size(),
        ));
    }
    for &tile in &question.rack {
        if tile > alphabet_len_without_blank {
            wolges::return_error!(format!(
                "rack has invalid tile {tile}, alphabet size is {alphabet_len_without_blank}",
            ));
        }
        if available_tally[tile as usize] > 0 {
            available_tally[tile as usize] -= 1;
        } else {
            wolges::return_error!(format!(
                "too many tile {} (bag contains only {})",
                tile,
                alphabet.freq(tile),
            ));
        }
    }

    let expected_dim = game_config.board_layout().dim();
    if question.board_tiles.len() != expected_dim.rows as usize {
        wolges::return_error!(format!(
            "board: need {} {}, found {} {}",
            expected_dim.rows,
            text::plural(&expected_dim.rows, "row", "rows"),
            question.board_tiles.len(),
            text::plural(&question.board_tiles.len(), "row", "rows"),
        ));
    }
    for (row_num, row) in (0..).zip(question.board_tiles.iter()) {
        if row.len() != expected_dim.cols as usize {
            wolges::return_error!(format!(
                "board row {} (0-based): need {} {}, found {} {}",
                row_num,
                expected_dim.cols,
                text::plural(&expected_dim.cols, "col", "cols"),
                row.len(),
                text::plural(&row.len(), "col", "cols"),
            ));
        }
    }
    let mut board_tiles =
        Vec::with_capacity((expected_dim.rows as usize) * (expected_dim.cols as usize));
    for (row_num, row) in (0..).zip(question.board_tiles.iter()) {
        for (col_num, &signed_tile) in (0..).zip(row) {
            if signed_tile == 0 {
                board_tiles.push(0);
            } else if signed_tile as u8 <= alphabet_len_without_blank {
                let tile = signed_tile as u8;
                board_tiles.push(tile);
                if available_tally[tile as usize] > 0 {
                    available_tally[tile as usize] -= 1;
                } else {
                    wolges::return_error!(format!(
                        "too many tile {} (bag contains only {})",
                        tile,
                        alphabet.freq(tile),
                    ));
                }
            } else if (!signed_tile as u8) < alphabet_len_without_blank {
                // turn -1i8, -2i8 into 0x81u8, 0x82u8
                board_tiles.push(0x81 + !signed_tile as u8);
                // verify usage of blank tile
                if available_tally[0] > 0 {
                    available_tally[0] -= 1;
                } else {
                    wolges::return_error!(format!(
                        "too many tile {} (bag contains only {})",
                        0,
                        alphabet.freq(0),
                    ));
                }
            } else {
                wolges::return_error!(format!(
                    "board row {row_num} col {col_num} (0-based): invalid tile {signed_tile}, alphabet size is {alphabet_len_without_blank}",
                ));
            }
        }
    }

    if game_config.num_players() != 2 {
        wolges::return_error!("the racks of the other players are not given".into());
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
        wolges::return_error!("the opponent holds no tiles, so the game is over".into());
    }

    // perform word prune.

    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    // these always allocate for now.
    let mut vec_of_words = Vec::<bites::Bites>::new();
    move_generator.gen_remaining_words(
        &movegen::BoardSnapshot::new(
            &board_tiles,
            game_config,
            &wolges::movegen::Vocab::bare(kwg),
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
    let smaller_kwg = std::sync::Arc::new(kwg::Kwg::<kwg::Node24>::from_bytes_alloc(
        &smaller_kwg_bytes,
    )?);
    move_generator.reset_for_another_kwg();

    let vocab =
        wolges::movegen::Vocab::new(game_config, &smaller_kwg, solver_tables(solving.lean))?;
    let mut egs = endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(game_config, &vocab)?;
    reserve_table(&mut egs, solving);
    let solve = |egs: &mut endgame::EndgameSolver<kwg::Node24, kwg::Node24>| -> error::Returns<()> {
        if bag_size != 0 {
            let scaled_score_diff =
                (equity::Points::new(score_diff).checked_scaled()).ok_or("score overflow")?;
            let mut progress = endgame::PegBagProgress::new(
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
            )?;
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
                &board_tiles,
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
        assert_eq!(super::bound_pct(0.000_000_7), "0.000001");
        assert_eq!(super::bound_pct(12.345_61), "12.3457");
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
        let question = Question {
            lexicon: "no-such-lexicon".to_string(),
            rack: Vec::new(),
            board_tiles: Vec::new(),
        };
        let solving = Solving {
            lean: false,
            limits: endgame::Limits::NONE,
            reserve_table_bytes: 0,
            threads: 1,
            quiet: true,
            scoreless: [0, 0],
            exchanges: [0, 0],
            peg_model: endgame::PegModel::RandomDraws,
            peg_estimates: false,
            peg_cuts: true,
        };
        let game_config = game_config::make_english_game_config();
        let error = solve_question(
            &game_config,
            false,
            "no-such-lexicon.kwg",
            &question,
            0,
            &solving,
        )
        .unwrap_err();
        let read = error.downcast_ref::<std::io::Error>().unwrap();
        assert_eq!(read.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    #[inline]
    fn from_fen_empty_board_parses() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();

        let empty_fen = std::iter::repeat_n(dim.cols.to_string(), dim.rows as usize)
            .collect::<Vec<_>>()
            .join("/");
        let question = Question::from_fen(&game_config, "CSW24", &empty_fen, "AB").unwrap();
        assert_eq!(question.lexicon, "CSW24");
        assert_eq!(question.rack, vec![1u8, 2u8]); // A, B
        assert_eq!(question.board_tiles.len(), dim.rows as usize);
        assert!(
            question
                .board_tiles
                .iter()
                .all(|row| row.len() == dim.cols as usize && row.iter().all(|&t| t == 0))
        );
    }

    #[test]
    #[inline]
    fn a_gcg_reads_the_same_whatever_its_line_endings() {
        let game_config = game_config::make_english_game_config();
        let gcg = "#player1 ann Ann\n>ann: AETAETE 8G AT +4 4\n>bob: AETAETE 9H EA +5 5\n";
        let mut ps = play_scorer::PlayScorer::new();
        let want = Question::from_gcg(&mut ps, &game_config, "CSW24", gcg, "AB").unwrap();
        assert_eq!(want.board_tiles[7][6..8], [1, 20]);
        assert_eq!(want.board_tiles[8][7..9], [5, 1]);
        for ending in ["\r\n", "\r"] {
            let read = Question::from_gcg(
                &mut ps,
                &game_config,
                "CSW24",
                &gcg.replace('\n', ending),
                "AB",
            )
            .unwrap();
            assert_eq!(read.board_tiles, want.board_tiles, "{ending:?}");
            assert_eq!(read.rack, want.rack);
        }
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
