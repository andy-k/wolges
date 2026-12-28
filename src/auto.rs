// Copyright (C) 2020-2026 Andy Kurnia.

use super::game_kind::{Arms, GameKind, ScorerOf, Words};
use super::leave::LeaveKind;
use super::leave_shared::Endless;
use super::movegen::BestMove;
use super::players::{
    KlvPair, LastMoves, PlayerArgs, PlayerBot, PlayerLimits, PlayerTables, checked_bots, turn_seed,
};
use super::{
    alphabet, bag, bites, build, display, endgame, endgame_watch, equity, error, fash, flags,
    game_args, game_config, game_state, game_timers, klv, kwg, move_filter, movegen, play_scorer,
    stats,
    streams::{self, Streams},
    text,
};
use rand::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};

type HarvestWriter = Arc<Mutex<BufWriter<File>>>;
type GameRng = rand_xoshiro::Xoshiro256PlusPlus;
type AutoSeed = streams::Seed<GameRng>;

#[derive(clap::Parser)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = flags::TWINS_HELP)]
struct Cli<K: LeaveKind> {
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
    #[command(flatten)]
    format: K::Format,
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
    #[command(flatten)]
    arm: K::Arm,
    #[command(flatten)]
    graph: K::NamedGraph,
    #[arg(
        long,
        required_unless_present_all = ["klv0", "klv1"],
        help = "the leaves (- for none): both players', each but where --p1-klv or --p2-klv names its own"
    )]
    klv: Option<String>,
    #[arg(
        long = "p1-klv",
        value_name = "KLV",
        help = "player 1's leaves (- for none)"
    )]
    klv0: Option<String>,
    #[arg(
        long = "p2-klv",
        value_name = "KLV",
        help = "player 2's leaves (- for none)"
    )]
    klv1: Option<String>,
    #[command(flatten)]
    players: PlayerArgs<K::Tilts>,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[command(flatten)]
    game: game_args::GameArgs,
}

// the auto program of words, compiled here with what the library shares
pub fn main_of_words() -> error::MainReturns {
    main::<Words, false>()
}

// the auto program of a game; LEAN_ONLY as leave's
pub fn main<K: LeaveKind, const LEAN_ONLY: bool>() -> error::MainReturns
where
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    let commands = <Cli<K> as clap::CommandFactory>::command()
        .name(K::PROGRAM)
        .version(K::VERSION);
    let cli = <Cli<K> as clap::FromArgMatches>::from_arg_matches(&commands.get_matches())
        .unwrap_or_else(|e| e.exit());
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

    let game_config = std::sync::Arc::new(K::game_config(&cli.game)?);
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
    let bots = checked_bots(&game_config, cli.players.bots(K::tilts(&cli.players.tilts)))?;
    let klvs = [&cli.klv0, &cli.klv1].map(|own| own.as_deref().or(cli.klv.as_deref()));
    let [Some(klv0), Some(klv1)] = klvs else {
        return Err("each player needs its leaves (- for none)".into());
    };
    let klvs = cli.players.read_leaves(&game_config, [klv0, klv1], 1)?;
    let kwg = std::sync::Arc::new(K::read_named_graph(&game_config, &cli.graph, &cli.format)?);
    let seed = AutoSeed::or_random(cli.seed.as_ref())?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let games = (cli.games, cli.first_game.unwrap_or(0), &seed);
    let limits = PlayerLimits {
        sim_threads: cli.players.sim_threads.get(),
        quiet: cli.quiet,
        memory: endgame_watch::memory_limit(cli.max_memory)?,
    };
    let out = &mut std::io::stdout();
    let players = (&bots, &klvs, &limits);
    if K::lean(&cli.arm) {
        do_it::<K, true, LEAN_ONLY>(&kwg, &game_config, players, harvest, games, out)?;
    } else {
        do_it::<K, false, LEAN_ONLY>(&kwg, &game_config, players, harvest, games, out)?;
    }
    Ok(())
}

type BestOf<K> = <<K as GameKind>::Moves as movegen::Moves>::Best;

fn do_it<K: LeaveKind, const LEAN: bool, const LEAN_ONLY: bool>(
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    (bots, (klv0, klv1), limits): (&[PlayerBot; 2], &KlvPair, &PlayerLimits),
    harvest: Option<HarvestWriter>,
    (games, first_game, seed): (Option<u64>, u64, &AutoSeed),
    out: &mut impl Write,
) -> error::Returns<()>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    let klv = klv0;
    let mut fen_parser = display::BoardFenParser::new(
        game_config.alphabet().recorded(),
        game_config.board_layout(),
    );
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut ps = play_scorer::PlayScorer::new();
    let vocab = movegen::Vocab::new(
        game_config,
        kwg,
        if LEAN {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    let tables = PlayerTables::new::<K::Moves>(game_config, [klv0, klv1], bots, 1)?;
    let mut bots = tables.players::<K, _, LEAN, LEAN_ONLY>(
        bots,
        (game_config, &vocab, kwg),
        [klv0, klv1],
        limits,
    )?;
    let mut generator = BestOf::<K>::new(game_config, LEAN);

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
            if LEAN {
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
    let mut last = LastMoves::new(&game_state);
    let graphs = &vocab;
    let endless = Endless::none();
    let mut left_out = 0u64;
    'games: loop {
        let number = games_played
            .checked_add(left_out)
            .and_then(|at| first_game.checked_add(at))
            .ok_or("too many games played")?;
        rng = GameRng::from_stream(seed, number);
        game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
        // who goes first, drawn from the game's own stream, as autoplay draws
        // it
        game_state.turn = rng.random_range(0..game_config.num_players());
        final_scores.iter_mut().for_each(|s| *s = 0);
        last.clear();

        timers.reset_to(15 * 1000);
        let mut num_turns = 0u64;

        loop {
            timers.set_turn(i8::try_from(game_state.turn)?)?;
            display::print_game_state(game_config, &game_state, Some(&timers))?;

            if false {
                let fen_str = format!(
                    "{}",
                    display::BoardFenner::new(
                        game_config.alphabet().recorded(),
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

            let at = usize::from(game_state.turn != 0);
            let player = &mut bots[at];
            let tilt = player.draw_tilt(&mut rng);
            if let Some(tilt) = tilt {
                writeln!(
                    &mut *out,
                    "Effective tilt: tilt factor = {}/{}, leave scale = {}/{}",
                    tilt.tilt_factor,
                    move_filter::TILT_DENOM,
                    tilt.leave_scale,
                    move_filter::LEAVE_SCALE_DENOM
                )?;
            }
            let leave_scale = tilt.map_or(move_filter::LEAVE_SCALE_DENOM, |tilt| tilt.leave_scale);

            let klv = [klv0, klv1][at];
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
                        if LEAN {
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
            let play = player.pick(
                &mut generator,
                board_snapshot,
                &game_state,
                &mut last,
                &turn_seed(seed, number, num_turns),
            )?;
            num_turns += 1;
            writeln!(&mut *out, "Playing: {}", play.fmt(board_snapshot)?)?;

            last.set(&game_state, play);
            let played = game_state.play_of::<ScorerOf<K>, _>(game_config, &mut rng, play);
            if endless.unless("game", number, played)?.is_none() {
                left_out += 1;
                if games.is_some_and(|games| games_played + left_out >= games) {
                    endless.report("game", "games")?;
                    return Ok(());
                }
                continue 'games;
            }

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
                        alphabet.recorded(),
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
        if games.is_some_and(|games| games_played + left_out >= games) {
            endless.report("game", "games")?;
            return Ok(());
        }
    } // loop

    //Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[inline]
    fn the_command_line_is_sound() {
        <super::Cli<super::Words> as clap::CommandFactory>::command().debug_assert();
    }

    // one seed plays the same games twice: the positions harvested once the
    // bag is empty the same, line for line
    #[test]
    fn one_seed_plays_the_same_games_twice() {
        use super::*;
        use crate::{game_kind::Words, move_picker};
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
            let bots = [move_picker::BotArgs::hasty(), move_picker::BotArgs::hasty()];
            let bots = checked_bots(&game_config, bots).unwrap();
            let klvs = (klv.clone(), klv.clone());
            let limits = PlayerLimits {
                sim_threads: 1,
                quiet: false,
                memory: None,
            };
            do_it::<Words, false, false>(
                &kwg,
                &game_config,
                (&bots, &klvs, &limits),
                None,
                games,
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
