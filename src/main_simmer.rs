// Copyright (C) 2020-2026 Andy Kurnia.

use std::io::Write;
use wolges::{
    alphabet, bites, build, display, equity, error, fash, game_config, game_state, klv, kwg,
    move_picker, movegen, racks, simmer, text,
};

// its counting allocator and --max-memory; its endgame watching goes unused
#[allow(dead_code)]
use wolges::endgame_watch;

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;
use wolges::game_args;

// most of this is copied from main_endgame.
// parsing board into Vec<Vec<i8>> then back into Vec<u8> does not make sense,
// but here we are.

// tile numbering follows alphabet order (not necessarily unicode order).
// rack: array of numbers. 0 for blank, 1 for A.
// board: 2D array of numbers. 0 for empty, 1 for A, -1 for blank-as-A.
struct Question {
    rack: Vec<u8>,
    board_tiles: Vec<Vec<i8>>,
}

// note: only this representation uses -1i8 for blank-as-A (in "board" input
// and "word" response for "action":"play"). everywhere else, use 0x81u8.

impl Question {
    #[inline(always)]
    fn from_fen(
        game_config: &game_config::GameConfig,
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
            .chunks_exact(dim.cols as usize)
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
            rack: v,
            board_tiles,
        })
    }
}

#[derive(clap::Parser)]
#[command(
    about = "simulate the built-in position, printing the leaderboard every 50 iterations",
    version = wolges::VERSION
)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(racks_build, "no-krt-build")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct Cli {
    #[arg(
        long,
        value_name = "GB",
        default_value_t = 0.0,
        help = "keep the program within GB gigabytes (of 10^9 bytes), its word graph \
                included (0: no limit): the late graph is pruned only where it fits, else \
                the sim walks the whole lexicon, and a decision is refused where no room is \
                left"
    )]
    max_memory: f64,
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    // actually "NWL20"
    #[arg(long, help = "the word graph")]
    kwg: String,
    #[arg(long, help = "the leaves (- for none)")]
    klv: String,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "the rack table the leaves make (leave racks), read for each full rack in place of walking the leaves"
    )]
    racks: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make the rack table the leaves make (leave racks) from them at the start in place of reading one"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long,
        value_name = "PLIES",
        help = "a rollout whose bag is empty after its candidate searches the rest of its game \
                PLIES deep, counting the spread at the end the search finds (else it plays it \
                out by equity)"
    )]
    endgame_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        value_name = "TILES",
        requires = "endgame_plies",
        help = "search a rollout's endgame only where the bag holds at most TILES tiles at the \
                decision"
    )]
    endgame_bag: Option<usize>,
    #[arg(
        long,
        value_name = "MOVES",
        requires = "emptying_plies",
        help = "the player on turn in a rollout with at most a rack's worth of tiles in the bag \
                picks, of its MOVES best moves by equity, the one worth the most: a move that \
                empties the bag by what follows it searched, on a draw of the tiles it cannot \
                see, and any other by its equity (else the best by equity)"
    )]
    emptying_moves: Option<std::num::NonZeroUsize>,
    #[arg(
        long,
        value_name = "PLIES",
        requires = "emptying_moves",
        help = "how deep --emptying-moves searches what follows each move that empties the bag"
    )]
    emptying_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        help = wolges::streams::Seed::<wolges::simmer::DefaultRng>::help(
            "the simulation's seed, printed; random if omitted"
        )
    )]
    seed: Option<wolges::streams::Seed<wolges::simmer::DefaultRng>>,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    let game_config = std::sync::Arc::new(cli.game.make_game_config()?);
    // of course this should be cached
    let klv = if cli.klv == "-" {
        klv::Klv::<kwg::Node24>::empty()?
    } else {
        klv::kbwg_from_bytes_alloc(wolges::whole_file::read_whole(&cli.klv)?)?
    };
    let klv = std::sync::Arc::new(match (&cli.racks, cli.racks_build) {
        (Some(path), _) => {
            let krt = wolges::whole_file::read_whole(path)?;
            racks::RackTable::check_krt(&krt, game_config.alphabet().len())
                .map_err(|e| format!("{}: {e}", error::ShellWord(path)))?;
            let table = racks::RackTable::from_krt(&klv, &krt);
            klv.with_racks(table)
        }
        (None, true) => {
            let table = racks::RackTable::from_klv(&klv, &game_config, 1)?;
            klv.with_racks(table)
        }
        (None, false) => klv,
    });
    game_config.check_klv(&klv)?;
    let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
        wolges::whole_file::read_whole(&cli.kwg)?,
        cli.kbwg,
    )?);
    refuse_a_wider_graph(&kwg, &game_config, &cli.kwg)?;
    // the graph these rules generate on, made of it if it is of another kind
    let kwg = movegen::graph_for_rules(&game_config, &kwg)?;
    Ok(simulate(
        &kwg,
        &klv,
        &game_config,
        cli.seed,
        cli.lean,
        endgame_watch::memory_limit(cli.max_memory)?,
        (
            (cli.endgame_plies).map(|plies| simmer::EndgameSearch {
                plies,
                most_in_bag: cli.endgame_bag,
            }),
            (cli.emptying_moves.zip(cli.emptying_plies))
                .map(|(moves, plies)| simmer::EmptyingSearch { moves, plies }),
        ),
    )?)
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

#[inline(always)]
fn simulate(
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    seed: Option<wolges::streams::Seed<wolges::simmer::DefaultRng>>,
    lean: bool,
    memory: Option<wolges::endgame::MemoryLimit>,
    (endgame_search, emptying_search): (
        Option<simmer::EndgameSearch>,
        Option<simmer::EmptyingSearch>,
    ),
) -> error::Returns<()> {
    // https://github.com/domino14/macondo/issues/43
    let scores = [336000, 298000];
    let question = Question::from_fen(
        game_config,
        "C14/O2TOY9/mIRADOR8/F4DAB2PUGH1/I5GOOEY3V/T4XI2MALTHA/14N/6GUM3OWN/7PEW2DOE/9EF1DOR/2KUNA1J1BEVELS/3TURRETs2S2/7A4T2/7N7/7S7",
        "EEEIILZ",
    )?;

    let alphabet = game_config.alphabet();
    let alphabet_len_without_blank = alphabet.len() - 1;

    // note: this allocates
    let mut available_tally = (0..alphabet.len())
        .map(|tile| alphabet.freq(tile))
        .collect::<Box<_>>();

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

    // rebuild game state
    let mut game_state = game_state::GameState::new(game_config);
    if game_state.players.len() < scores.len() {
        wolges::return_error!(format!(
            "the question scores {} {}",
            scores.len(),
            text::plural(&scores.len(), "player", "players")
        ));
    }
    for (i, &score) in scores.iter().enumerate() {
        game_state.players[i].score = equity::Equity::new(score);
    }
    game_state.board_tiles[..].clone_from_slice(&board_tiles);
    game_state.set_current_rack(&question.rack);
    game_state.bag.set_from_iter(
        (0u8..)
            .zip(available_tally.iter())
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
    );
    for (i, player) in game_state.players.iter_mut().enumerate() {
        game_state
            .bag
            .replenish(&mut player.rack, game_config.rack_size() as usize, i);
    }
    display::print_game_state(game_config, &game_state, None)?;

    // perform word prune.

    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    // these always allocate for now.
    let mut set_of_words = fash::MyHashSet::<bites::Bites>::default();
    move_generator.gen_remaining_words(
        &movegen::BoardSnapshot::new(
            &game_state.board_tiles,
            game_config,
            &wolges::movegen::Vocab::bare(kwg),
            klv,
        ),
        |word: &[u8]| {
            set_of_words.insert(word.into());
        },
    )?;
    writeln!(
        std::io::stdout(),
        "word_prune: {} {}",
        set_of_words.len(),
        text::plural(&set_of_words.len(), "word", "words")
    )?;
    let mut vec_of_words = set_of_words.into_iter().collect::<Vec<_>>();
    vec_of_words.sort_unstable();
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
    let vocab = movegen::Vocab::new(
        game_config,
        &smaller_kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    move_generator.reset_for_another_kwg();

    // ok, let's sim...

    let board_snapshot =
        &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, &vocab, klv);
    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot,
        rack: &game_state.current_player().rack,
        max_gen: 5,
        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    })?;

    let sim_iters = 10000u64;
    let mut driver = move_picker::Simmer::<_, _, true>::new(
        game_config,
        &vocab,
        klv,
        move_picker::SimmerParams {
            num_sim_iters: sim_iters,
            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
            sim_threads: 1,
            win_pct_table: None,
            quiet: true,
            memory,
            positional: None,
            dynamic_root: None,
            turn_time: None,
            endgame_search,
            emptying_search,
            exact_emptying: false,
            exact_split: 0,
            to_win: false,
            infer_leaves: None,
            fresh: None,
        },
    )?;
    let seed = wolges::streams::Seed::or_random(seed.as_ref())?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    driver.reseed_by(&seed);

    let chunk = 50u64;
    let mut done = 0u64;
    let t0 = std::time::Instant::now();
    driver.begin_decision(&move_generator.plays, &game_state, chunk, &[])?;
    done += chunk;
    let mut leaders = Vec::new();
    loop {
        writeln!(
            std::io::stdout(),
            "\niter {done} of {sim_iters}, after {:?}",
            t0.elapsed()
        )?;
        for (i, (play_index, _obj, equity_mean, win_rate)) in
            (1..).zip(driver.leaderboard_in(10, &mut leaders))
        {
            writeln!(
                std::io::stdout(),
                "{:3} {:6.2} {:6.2} {}",
                i,
                equity_mean,
                100.0 * win_rate,
                move_generator.plays[play_index].play.fmt(board_snapshot)?
            )?;
        }
        if done >= sim_iters {
            break;
        }
        driver.resume(&move_generator.plays, chunk)?;
        done += chunk;
    }

    Ok(())
}
