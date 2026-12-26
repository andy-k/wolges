// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};
use wolges::{
    alphabet, bag, bites, build, display, equity, error, fash, game_config, game_state,
    game_timers, infer, klv, kwg, move_filter, move_picker, movegen, play_scorer, racks, stats,
    streams::Streams, text,
};

// its counting allocator and --max-memory; its endgame watching goes unused
#[allow(dead_code)]
use wolges::endgame_watch;

#[global_allocator]
static ALLOCATOR: endgame_watch::Counting = endgame_watch::Counting;
use wolges::game_args;

type HarvestWriter = Arc<Mutex<BufWriter<File>>>;
type GameRng = rand_xoshiro::Xoshiro256PlusPlus;
type AutoSeed = wolges::streams::Seed<GameRng>;

#[derive(clap::Parser)]
#[command(version = wolges::VERSION)]
#[command(arg(wolges::twin!(kbwg, "no-kbwg")))]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(arg(wolges::twin!(racks_build, "no-krt-build")))]
#[command(arg(wolges::twin!(quiet, "no-quiet")))]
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
    #[arg(
        long,
        value_name = "FILE",
        help = "write each bag-empty position the games reach to FILE, as endgame --batch reads"
    )]
    harvest: Option<String>,
    #[arg(long, value_name = "N", help = "stop after N games [default: never]")]
    games: Option<u64>,
    #[arg(
        long,
        value_name = "N",
        help = "number the first game N, so that runs splitting one run's games play the same games [default: 0]"
    )]
    first_game: Option<u64>,
    #[arg(long, help = AutoSeed::help("the games' seed; prints the one it picks if omitted"))]
    seed: Option<AutoSeed>,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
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
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[command(flatten)]
    game: game_args::GameArgs,
}

fn main() -> error::MainReturns {
    let cli: Cli = clap::Parser::parse();
    if false {
        let mut rng = rand::rngs::ChaCha20Rng::from_seed(*b"the seed is an array of 32 bytes");
        writeln!(std::io::stdout(), "{:?}", rng.get_seed())?;
        let alphabet = alphabet::make_english_alphabet();
        let mut bag;
        let mut v = Vec::new();
        for _ in 0..5 {
            v.push((rng.get_seed(), rng.get_stream(), rng.get_word_pos()));
            bag = bag::Bag::new(&alphabet);
            bag.shuffle(&mut rng);
            writeln!(
                std::io::stdout(),
                "Pool {}: {}",
                bag.len(),
                alphabet.fmt_rack(bag.as_slice())
            )?;
        }
        writeln!(std::io::stdout(), "{v:?}")?;
        for _ in 0..40 {
            write!(std::io::stdout(), " {}", rng.random_range(0..10))?;
        }
        writeln!(std::io::stdout())?;
        for _ in 0..5 {
            let (seed, stream, word_pos) = v.pop().ok_or("no seed left to replay")?;
            bag = bag::Bag::new(&alphabet);
            rng = rand::rngs::ChaCha20Rng::from_seed(seed);
            rng.set_stream(stream);
            rng.set_word_pos(word_pos);
            bag.shuffle(&mut rng);
            writeln!(
                std::io::stdout(),
                "Pool {}: {}",
                bag.len(),
                alphabet.fmt_rack(bag.as_slice())
            )?;
        }
        return Ok(());
    }

    let game_config = std::sync::Arc::new(cli.game.make_game_config()?);
    if cli.harvest.is_some() {
        game_config.supports(game_config::Op::Endgame)?;
    }
    // the harvest, a log written as the games run, which run without end with
    // no --games: so written in place a line at a time, not whole
    // (whole_file), its lines there as they are found
    let harvest: Option<HarvestWriter> = match cli.harvest {
        Some(path) => Some(Arc::new(Mutex::new(BufWriter::new(File::create(path)?)))),
        None => None,
    };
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
    let seed = AutoSeed::or_random(cli.seed.as_ref())?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    Ok(do_it(
        &kwg,
        &klv,
        &game_config,
        harvest,
        (cli.games, cli.first_game.unwrap_or(0), &seed),
        (
            cli.lean,
            cli.quiet,
            endgame_watch::memory_limit(cli.max_memory)?,
        ),
        &mut std::io::stdout(),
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
fn do_it(
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    harvest: Option<HarvestWriter>,
    (games, first_game, seed): (Option<u64>, u64, &AutoSeed),
    (lean, quiet, memory): (bool, bool, Option<wolges::endgame::MemoryLimit>),
    out: &mut impl Write,
) -> error::Returns<()> {
    let mut fen_parser =
        display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut ps = play_scorer::PlayScorer::new();
    let vocab = movegen::Vocab::new(
        game_config,
        kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    let mut filtered_movegen_0 = move_filter::GenMoves::Tilt {
        tilt: move_filter::Tilt::new(game_config, kwg, move_filter::Tilt::length_importances()),
        bot_level: 1,
    };
    let mut filtered_movegen_1 = move_filter::GenMoves::Unfiltered;
    if true {
        filtered_movegen_0 = move_filter::GenMoves::Unfiltered;
    }

    let mut move_picker_0 = move_picker::MovePicker::Hasty;
    let mut move_picker_1 = move_picker::MovePicker::Simmer(Box::new(move_picker::Simmer::new(
        game_config,
        &vocab,
        klv,
        move_picker::SimmerParams {
            num_sim_iters: move_picker::DEFAULT_NUM_SIM_ITERS,
            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
            sim_threads: 1,
            win_pct_table: None,
            quiet,
            memory,
            positional: None,
            dynamic_root: None,
            turn_time: None,
            endgame_search: None,
            emptying_search: None,
            exact_emptying: false,
            exact_split: 0,
            to_win: false,
            infer_leaves: None,
            fresh: None,
        },
    )?));
    if true {
        move_picker_1 = move_picker::MovePicker::Hasty;
    }

    let mut score_stats = (0..game_config.num_players())
        .map(|_| stats::Stats::new())
        .collect::<Vec<_>>();
    let mut spread_stats_0 = stats::Stats::new();
    let mut win_stats_0 = stats::Stats::new();
    let mut loss_draw_win = [0u64; 3];
    let mut games_played = 0u64;
    let mut players = String::new();
    let spread_label = match game_config.num_players() {
        2 => "p1-p2".to_string(),
        n => format!("p1-max(p2..p{n})"),
    };

    let mut game_state = game_state::GameState::new(game_config);
    // each game drawn from its own stream of the seed
    let mut rng;
    let mut timers = game_timers::GameTimers::new(game_config.num_players());
    if false {
        // https://discord.com/channels/741321677828522035/1157118170398724176/1193946371129094154
        let fen_str = "ZONULE1B2APAID/1KY2RHANJA4/GAM4R2HUI2/7G6D/6FECIT3O/6AE1TOWIES/6I7E/1EnGUARD6D/NAOI2W8/6AT7/5PYE7/5L1L7/2COVE1L7/5X1E7/7N7";
        let parsed_fen = fen_parser.parse(fen_str)?;
        game_state.board_tiles.copy_from_slice(parsed_fen);
        let alphabet = game_config.alphabet();
        let mut available_tally = (0..alphabet.len())
            .map(|x| alphabet.freq(x))
            .collect::<Vec<u8>>();
        // should check underflow.
        for i in game_state.board_tiles.iter() {
            if *i != 0 {
                if i & 0x80 == 0 {
                    available_tally[*i as usize] -= 1;
                } else {
                    available_tally[0] -= 1;
                }
            }
        }
        // put the bag
        game_state.bag.set_from_iter(
            (0u8..)
                .zip(available_tally.iter())
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        //game_state.bag.shuffle(&mut rng);
        display::print_game_state(game_config, &game_state, Some(&timers))?;
        let board_snapshot =
            &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, &vocab, klv);
        let mut set_of_words = fash::MyHashSet::<bites::Bites>::default();
        move_generator.gen_remaining_words(board_snapshot, |word: &[u8]| {
            set_of_words.insert(word.into());
            //println!("{:?}", word);
            //println!("{}", alphabet.fmt_rack(&word))
        })?;
        writeln!(
            &mut *out,
            "word_prune: {} {}",
            set_of_words.len(),
            text::plural(&set_of_words.len(), "word", "words")
        )?;
        let mut vec_of_words = set_of_words.into_iter().collect::<Vec<_>>();
        vec_of_words.sort_unstable();
        //println!("{:?}", vec_of_words);
        let smaller_kwg_bytes = build::build_big(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &vec_of_words.into_boxed_slice(),
        )?;
        writeln!(
            &mut *out,
            "word_prune: {} {} kwg",
            smaller_kwg_bytes.len(),
            text::plural(&smaller_kwg_bytes.len(), "byte", "bytes")
        )?;
        //std::fs::write("_word_62702.kwg", smaller_kwg_bytes)?;
        let smaller_kwg = std::sync::Arc::new(kwg::Kwg::<kwg::Node24>::from_bytes_alloc(
            &smaller_kwg_bytes,
        )?);
        let smaller_vocab = movegen::Vocab::new(
            game_config,
            &smaller_kwg,
            if lean {
                movegen::Tables::RackLengths
            } else {
                movegen::Tables::Anagrams
            },
        )?;
        let test_rack = &[13, 15, 15, 15, 18, 18, 20]; // MOOORRT
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot,
            rack: test_rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let plays1 = move_generator.plays.clone();
        move_generator.reset_for_another_kwg();
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::new(
                board_snapshot.board_tiles,
                board_snapshot.game_config,
                &smaller_vocab,
                board_snapshot.klv,
            ),
            rack: test_rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let plays2 = move_generator.plays.clone();
        move_generator.reset_for_another_kwg();
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot,
            rack: test_rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let plays3 = move_generator.plays.clone();
        if plays1 != plays3 {
            return Err("movegen was confused".into());
        }
        if plays1 != plays2 {
            return Err("movegen cannot work with smaller kwg".into());
        }
        let plays = plays2;
        writeln!(
            &mut *out,
            "{} {} found...",
            plays.len(),
            text::plural(&plays.len(), "move", "moves")
        )?;
        for play in plays.iter() {
            writeln!(
                &mut *out,
                "{:>8} {}",
                play.equity,
                play.play.fmt(board_snapshot)?
            )?;
        }
        return Ok(());
    }
    let mut final_scores = vec![0i32; game_state.players.len()];
    let mut display_scores = vec![0i32; game_state.players.len()];
    let t0 = std::time::Instant::now();
    // the last move and the board before it, for a sim to infer from: kept
    // from game to game, the move there from the second turn of a game on
    let mut last_board = game_state.board_tiles.to_vec();
    let mut last_play: Option<movegen::Play> = None;
    // each player's inference of its opponent, carried to its next, and the
    // tiles it has put back since, with the next carry's buffer: kept from
    // game to game, emptied at the start of each
    let mut carried = vec![infer::Carried::default(); game_state.players.len()];
    let mut put_back = vec![Vec::new(); game_state.players.len()];
    let mut next_carried = infer::Carried::default();
    let graphs = &vocab;
    loop {
        rng = GameRng::from_stream(
            seed,
            first_game
                .checked_add(games_played)
                .ok_or("too many games played")?,
        );
        game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
        // who goes first, drawn from the game's own stream, as autoplay draws
        // it
        game_state.turn = rng.random_range(0..game_config.num_players());
        final_scores.iter_mut().for_each(|s| *s = 0);
        carried.iter_mut().for_each(infer::Carried::clear);
        put_back.iter_mut().for_each(Vec::clear);

        timers.reset_to(15 * 1000);
        let mut has_last = false;

        loop {
            timers.set_turn(i8::try_from(game_state.turn)?)?;
            display::print_game_state(game_config, &game_state, Some(&timers))?;

            if false {
                let fen_str = format!(
                    "{}",
                    display::BoardFenner::new(
                        game_config.alphabet(),
                        game_config.board_layout(),
                        &game_state.board_tiles,
                    )
                );
                writeln!(&mut *out, "{fen_str}")?;
                let parsed_fen = fen_parser.parse(&fen_str)?;
                if parsed_fen != &game_state.board_tiles[..] {
                    writeln!(
                        &mut *out,
                        "{} parses into {:?} (expecting {:?})",
                        fen_str, parsed_fen, game_state.board_tiles
                    )?;
                }
            }

            let filtered_movegen = if game_state.turn == 0 {
                &mut filtered_movegen_0
            } else {
                &mut filtered_movegen_1
            };
            if let move_filter::GenMoves::Tilt { tilt, bot_level } = filtered_movegen {
                tilt.tilt_by_rng(&mut rng, *bot_level);
                writeln!(
                    &mut *out,
                    "Effective tilt: tilt factor = {}/{}, leave scale = {}/{}",
                    tilt.tilt_factor,
                    move_filter::TILT_DENOM,
                    tilt.leave_scale,
                    move_filter::LEAVE_SCALE_DENOM
                )?;
            }

            let move_picker = if game_state.turn == 0 {
                &mut move_picker_0
            } else {
                &mut move_picker_1
            };

            let board_snapshot =
                &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);

            if false {
                move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot,
                    rack: &game_state.current_player().rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                })?;

                let plays2;
                let plays = if match &board_snapshot.game_config.game_rules() {
                    game_config::GameRules::Classic => true,
                    game_config::GameRules::Jumbled
                    | game_config::GameRules::JumbledWoadwage
                    | game_config::GameRules::Woadwage => false,
                } {
                    let plays1 = move_generator.plays.clone();

                    let mut set_of_words = fash::MyHashSet::<bites::Bites>::default();
                    move_generator.gen_remaining_words(board_snapshot, |word: &[u8]| {
                        set_of_words.insert(word.into());
                    })?;
                    writeln!(
                        &mut *out,
                        "word_prune: {} {}",
                        set_of_words.len(),
                        text::plural(&set_of_words.len(), "word", "words")
                    )?;
                    let mut vec_of_words = set_of_words.into_iter().collect::<Vec<_>>();
                    vec_of_words.sort_unstable();
                    let smaller_kwg_bytes = build::build_big(
                        build::BuildContent::Gaddawg,
                        build::BuildLayout::Wolges,
                        build::BuildOrder::Sorted,
                        &vec_of_words.into_boxed_slice(),
                    )?;
                    writeln!(
                        &mut *out,
                        "word_prune: {} {} kwg",
                        smaller_kwg_bytes.len(),
                        text::plural(&smaller_kwg_bytes.len(), "byte", "bytes")
                    )?;
                    let smaller_kwg = std::sync::Arc::new(
                        kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&smaller_kwg_bytes)?,
                    );
                    let smaller_vocab = movegen::Vocab::new(
                        game_config,
                        &smaller_kwg,
                        if lean {
                            movegen::Tables::RackLengths
                        } else {
                            movegen::Tables::Anagrams
                        },
                    )?;
                    move_generator.reset_for_another_kwg();
                    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &movegen::BoardSnapshot::new(
                            board_snapshot.board_tiles,
                            board_snapshot.game_config,
                            &smaller_vocab,
                            board_snapshot.klv,
                        ),
                        rack: &game_state.current_player().rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    })?;
                    plays2 = move_generator.plays.clone();
                    move_generator.reset_for_another_kwg();
                    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot,
                        rack: &game_state.current_player().rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    })?;
                    if plays1 != move_generator.plays {
                        return Err("movegen was confused".into());
                    }
                    if plays1 != plays2 {
                        return Err("movegen cannot work with smaller kwg".into());
                    }
                    &plays2
                } else {
                    &move_generator.plays
                };
                writeln!(
                    &mut *out,
                    "{} {} found...",
                    plays.len(),
                    text::plural(&plays.len(), "move", "moves")
                )?;
                for play in plays.iter() {
                    writeln!(
                        &mut *out,
                        "{:>8} {}",
                        play.equity,
                        play.play.fmt(board_snapshot)?
                    )?;
                }
            }

            if match &board_snapshot.game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => false,
            } {
                let leave_scale = if let move_filter::GenMoves::Tilt { tilt, .. } = filtered_movegen
                {
                    tilt.leave_scale
                } else {
                    move_filter::LEAVE_SCALE_DENOM
                };
                move_generator.gen_moves_filtered(
                    &movegen::GenMovesParams {
                        board_snapshot,
                        rack: &game_state.current_player().rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::AsACandidate,
                        dynamic_leaves: None,
                    },
                    movegen::PlacePredicate::AcceptAll,
                    klv::AdjustLeave::Scaled {
                        scale: leave_scale,
                        denom: move_filter::LEAVE_SCALE_DENOM,
                    },
                    movegen::EquityPredicate::AcceptAll,
                )?;
                let plays = &mut move_generator.plays;
                writeln!(
                    &mut *out,
                    "{} {} found...",
                    plays.len(),
                    text::plural(&plays.len(), "move", "moves")
                )?;
                let mut issues = 0;
                for play in plays.iter() {
                    match ps.validate_play(board_snapshot, &game_state, &play.play) {
                        Err(err) => {
                            issues += 1;
                            writeln!(
                                &mut *out,
                                "{} is not valid, {}!",
                                play.play.fmt(board_snapshot)?,
                                err
                            )?;
                        }
                        Ok(adjusted_play) => {
                            if let Some(canonical_play) = adjusted_play {
                                issues += 1;
                                writeln!(
                                    &mut *out,
                                    "{} is valid, but reformats into {}!",
                                    play.play.fmt(board_snapshot)?,
                                    canonical_play.fmt(board_snapshot)?
                                )?;
                            }
                            let movegen_score = match &play.play {
                                movegen::Play::Exchange { .. } => 0,
                                movegen::Play::Place { score, .. } => score.raw(),
                            };
                            let recounted_score = ps.compute_score(board_snapshot, &play.play);
                            if movegen_score != recounted_score {
                                issues += 1;
                                writeln!(
                                    &mut *out,
                                    "{} should score {} instead of {}!",
                                    play.play.fmt(board_snapshot)?,
                                    recounted_score,
                                    movegen_score
                                )?;
                            } else {
                                let recounted_equity = ps.compute_equity(
                                    board_snapshot,
                                    &game_state,
                                    &play.play,
                                    leave_scale,
                                    recounted_score,
                                )?;
                                if play.equity.raw() != recounted_equity {
                                    issues += 1;
                                    writeln!(
                                        &mut *out,
                                        "{} should have equity {} instead of {}!",
                                        play.play.fmt(board_snapshot)?,
                                        equity::Equity::new(recounted_equity),
                                        play.equity
                                    )?;
                                }
                            }
                            if !ps.words_are_valid(board_snapshot, &play.play) {
                                issues += 1;
                                writeln!(
                                    &mut *out,
                                    "{} forms invalid words!",
                                    play.play.fmt(board_snapshot)?
                                )?;
                            }
                        }
                    }
                }
                assert_eq!(issues, 0);
            }

            if false {
                move_generator.reset_for_another_kwg();
            }
            let player = game_state.turn as usize;
            move_picker.pick_a_move_after(
                filtered_movegen,
                &mut move_generator,
                board_snapshot,
                &game_state,
                &game_state.current_player().rack,
                (
                    last_play
                        .as_ref()
                        .filter(|_| has_last)
                        .map(|play| move_picker::LastMove {
                            board_before: &last_board,
                            play,
                            held: infer::Held::Kept(&carried[player], &put_back[player]),
                        }),
                    &mut next_carried,
                ),
            )?;
            std::mem::swap(&mut carried[player], &mut next_carried);
            let plays = &mut move_generator.plays;
            let play = &plays[0].play; // assume at least there's always Pass
            writeln!(&mut *out, "Playing: {}", play.fmt(board_snapshot)?)?;

            put_back[player].clear();
            if let movegen::Play::Exchange { tiles } = play {
                put_back[player].extend_from_slice(tiles);
            }
            last_board.copy_from_slice(&game_state.board_tiles);
            match &mut last_play {
                Some(last_play) => last_play.clone_from(play),
                None => last_play = Some(play.clone()),
            }
            has_last = true;
            game_state.play(game_config, &mut rng, play)?;

            match game_state.check_game_ended(game_config, &mut final_scores)? {
                game_state::CheckGameEnded::PlayedOut => {
                    writeln!(&mut *out, "Player {} went out", game_state.turn + 1)?;
                    break;
                }
                game_state::CheckGameEnded::ZeroScores => {
                    writeln!(
                        &mut *out,
                        "Player {} ended game by making yet another zero score",
                        game_state.turn + 1
                    )?;
                    break;
                }
                game_state::CheckGameEnded::NotEnded => {}
            }
            game_state.next_turn()?;

            if let Some(harvest) = &harvest
                && game_state.bag.is_empty()
            {
                let alphabet = game_config.alphabet();
                let mut writer =
                    (harvest.lock()).map_err(|_| "the harvest file's lock is poisoned")?;
                write!(
                    writer,
                    "{}",
                    display::BoardFenner::new(
                        alphabet,
                        game_config.board_layout(),
                        &game_state.board_tiles,
                    ),
                )?;
                for player in game_state.players.iter() {
                    write!(writer, "\t{}", alphabet.fmt_rack(&player.rack))?;
                }
                writeln!(
                    writer,
                    "\t{}\t{}\t{}",
                    game_state.turn + 1,
                    game_state.pass_turns,
                    game_state.zero_turns,
                )?;
                // whole lines on the disk, as a run plays until it is stopped
                writer.flush()?;
            }
        }
        timers.set_turn(-1)?;

        display::print_game_state(game_config, &game_state, Some(&timers))?;
        for (d, &f) in display_scores.iter_mut().zip(final_scores.iter()) {
            *d = equity::Equity::new(f).descaled().raw();
        }
        writeln!(&mut *out, "Final scores: {display_scores:?}")?;
        let mut has_time_adjustment = false;
        for (i, &clock_ms) in timers.clocks_ms.iter().enumerate() {
            let adjustment = game_config.time_adjustment(clock_ms);
            if adjustment != 0 {
                writeln!(&mut *out, "Player {} adjustment {}", i + 1, adjustment)?;
                final_scores[i] = i32::try_from(adjustment * i64::from(equity::SCALE))
                    .ok()
                    .and_then(|scaled| final_scores[i].checked_add(scaled))
                    .ok_or("the time adjustment overflows the final score")?;
                has_time_adjustment = true;
            }
        }
        if has_time_adjustment {
            for (d, &f) in display_scores.iter_mut().zip(final_scores.iter()) {
                *d = equity::Equity::new(f).descaled().raw();
            }
            writeln!(&mut *out, "Really final scores: {display_scores:?}")?;
        }

        let spr = i32::try_from(game_state::lead_over_best_opponent(
            0,
            display_scores.iter().map(|&s| i64::from(s)),
        ))?;
        let p0dw = spr.signum() + 1; // double win
        for (s, &d) in score_stats.iter_mut().zip(display_scores.iter()) {
            s.update(f64::from(d));
        }
        spread_stats_0.update(f64::from(spr));
        win_stats_0.update(f64::from(p0dw) * 50.0);
        games_played = games_played.checked_add(1).ok_or("too many games played")?;
        loss_draw_win[p0dw as usize] += 1;

        players.clear();
        for (i, s) in score_stats.iter().enumerate() {
            std::fmt::Write::write_fmt(
                &mut players,
                format_args!(
                    " p{}={:.3} (sd={:.3})",
                    i + 1,
                    s.mean(),
                    s.standard_deviation()
                ),
            )?;
        }
        writeln!(
            &mut *out,
            "Stats: {display_scores:?} n={} ({}-{}-{}){players} {}={:.3} (sd={:.3}) p1w={:.3} (sd={:.3}) after {:?}",
            games_played,
            loss_draw_win[2],
            loss_draw_win[0],
            loss_draw_win[1],
            spread_label,
            spread_stats_0.mean(),
            spread_stats_0.standard_deviation(),
            win_stats_0.mean(),
            win_stats_0.standard_deviation(),
            t0.elapsed(),
        )?;
        if games.is_some_and(|games| games_played >= games) {
            return Ok(());
        }
    } // loop

    //Ok(())
}

#[cfg(test)]
mod tests {
    // one seed plays the same games twice: the positions harvested once the
    // bag is empty the same, line for line
    #[test]
    fn one_seed_plays_the_same_games_twice() {
        use super::*;
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let mut words = [
            "AA", "AB", "AD", "AE", "AG", "AH", "AI", "AL", "AM", "AN", "AR", "AS", "AT", "AW",
            "AX", "AY", "BA", "BE", "BI", "BO", "BY", "DA", "DE", "DO", "ED", "EF", "EH", "EL",
            "EM", "EN", "ER", "ES", "EX", "FA", "FE", "GO", "HA", "HE", "HI", "HM", "HO", "ID",
            "IF", "IN", "IS", "IT", "JO", "KA", "KI", "LA", "LI", "LO", "MA", "ME", "MI", "MO",
            "MU", "MY", "NA", "NE", "NO", "NU", "OD", "OE", "OF", "OH", "OI", "OM", "ON", "OP",
            "OR", "OS", "OW", "OX", "OY", "PA", "PE", "PI", "QI", "RE", "SH", "SI", "SO", "TA",
            "TI", "TO", "UH", "UM", "UN", "UP", "US", "UT", "WE", "WO", "XI", "XU", "YA", "YE",
            "YO", "ZA",
        ]
        .iter()
        .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap());
        let kwg = movegen::graph_for_rules(&game_config, &kwg).unwrap();
        let klv = std::sync::Arc::new(klv::Klv::<kwg::Node24>::empty().unwrap());
        let seed = "7".parse::<AutoSeed>().unwrap();
        let played = || {
            let mut out = Vec::new();
            let games = (Some(3), 0, &seed);
            do_it(
                &kwg,
                &klv,
                &game_config,
                None,
                games,
                (false, false, None),
                &mut out,
            )
            .unwrap();
            // the moves and the bags, apart from the clocks and the times
            let text = String::from_utf8(out).unwrap();
            (text.lines())
                .filter(|line| line.starts_with("Playing") || line.starts_with("Pool"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let first = played();
        assert!(first.contains("Playing"));
        assert_eq!(played(), first);
    }
}
