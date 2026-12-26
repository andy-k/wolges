// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    alphabet, bites, build, display, endgame, equity, error, fash, game_config,
    game_kind::{Arms, GameKind, ScorerOf, Words},
    game_state, kibitzer, klv, kwg, move_picker,
    movegen::{self, Moves as _},
    simmer, streams, text,
};
use std::io::Write;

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
        let alphabet = game_config.alphabet().recorded();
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
                (row.iter())
                    .map(|&x| kibitzer::signed_tile(x))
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

// the board, the rack of the player to move, and the scores in millipoints
pub struct Position<'a> {
    pub fen: &'a str,
    pub rack: &'a str,
    pub scores: &'a [i32],
}

#[derive(clap::Args)]
pub struct SearchArgs {
    #[arg(
        long,
        value_name = "PLIES",
        help = "a rollout whose bag is empty after its candidate searches the rest of its game \
                PLIES deep, counting the spread at the end the search finds (else it plays it \
                out by equity)"
    )]
    pub endgame_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        value_name = "TILES",
        requires = "endgame_plies",
        help = "search a rollout's endgame only where the bag holds at most TILES tiles at the \
                decision"
    )]
    pub endgame_bag: Option<usize>,
    #[arg(
        long,
        value_name = "MOVES",
        requires = "emptying_plies",
        help = "the player on turn in a rollout with at most a rack's worth of tiles in the bag \
                picks, of its MOVES best moves by equity, the one worth the most: a move that \
                empties the bag by what follows it searched, on a draw of the tiles it cannot \
                see, and any other by its equity (else the best by equity)"
    )]
    pub emptying_moves: Option<std::num::NonZeroUsize>,
    #[arg(
        long,
        value_name = "PLIES",
        requires = "emptying_moves",
        help = "how deep --emptying-moves searches what follows each move that empties the bag"
    )]
    pub emptying_plies: Option<std::num::NonZeroU8>,
    #[arg(
        long,
        help = streams::Seed::<simmer::DefaultRng>::help(
            "the simulation's seed, printed; random if omitted"
        )
    )]
    pub seed: Option<streams::Seed<simmer::DefaultRng>>,
}

pub fn run_words(
    game_config: &std::sync::Arc<game_config::GameConfig>,
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    position: &Position<'_>,
    lean: bool,
    memory: Option<endgame::MemoryLimit>,
    args: &SearchArgs,
) -> error::Returns<()> {
    run::<Words, false>(game_config, kwg, klv, position, lean, memory, args)
}

// the position's best moves simmed, their leaderboard printed as they are
pub fn run<K: GameKind, const LEAN: bool>(
    game_config: &std::sync::Arc<game_config::GameConfig>,
    kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    position: &Position<'_>,
    lean: bool,
    memory: Option<endgame::MemoryLimit>,
    args: &SearchArgs,
) -> error::Returns<()>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    let scores = position.scores;
    let question = Question::from_fen(game_config, position.fen, position.rack)?;
    let mut kibitzer = kibitzer::Kibitzer::new();
    kibitzer.prepare_of::<ScorerOf<K>>(game_config, &question.rack, &question.board_tiles)?;

    // rebuild game state
    let mut game_state = game_state::GameState::new(game_config);
    if game_state.players.len() < scores.len() {
        return_error!(format!(
            "the question scores {} {}",
            scores.len(),
            text::plural(&scores.len(), "player", "players")
        ));
    }
    for (i, &score) in scores.iter().enumerate() {
        game_state.players[i].score = equity::Equity::new(score);
    }
    game_state.board_tiles[..].clone_from_slice(&kibitzer.board_tiles);
    game_state.set_current_rack(&question.rack);
    game_state.bag.set_from_iter(
        (0u8..)
            .zip(kibitzer.available_tally.iter())
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
    );
    for (i, player) in game_state.players.iter_mut().enumerate() {
        game_state
            .bag
            .replenish(&mut player.rack, game_config.rack_size() as usize, i);
    }
    display::print_game_state(game_config, &game_state, None)?;

    let mut move_generator = K::Moves::new_in(game_config);
    let vocab = if K::TAKES_GRAPH {
        // perform word prune.

        // these always allocate for now.
        let mut set_of_words = fash::MyHashSet::<bites::Bites>::default();
        move_generator.gen_remaining_words_within(
            &movegen::BoardSnapshot::new(
                &game_state.board_tiles,
                game_config,
                &movegen::Vocab::bare(kwg),
                klv,
            ),
            None,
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
        move_generator.reset_for_another_kwg();
        movegen::Vocab::new(
            game_config,
            &smaller_kwg,
            if lean {
                movegen::Tables::RackLengths
            } else {
                movegen::Tables::Anagrams
            },
        )?
    } else {
        movegen::Vocab::bare(kwg)
    };

    // ok, let's sim...

    let board_snapshot =
        &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, &vocab, klv);
    move_generator.gen_best::<false, _, _>(
        &movegen::GenMovesParams {
            board_snapshot,
            rack: &game_state.current_player().rack,
            max_gen: 5,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        },
        None,
    )?;

    let sim_iters = 10000u64;
    let seed = streams::Seed::or_random(args.seed.as_ref())?;
    let mut driver = move_picker::Simmer::<_, _, true, _, K::Moves, LEAN>::with_rng(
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
            endgame_search: (args.endgame_plies).map(|plies| simmer::EndgameSearch {
                plies,
                most_in_bag: args.endgame_bag,
            }),
            emptying_search: (args.emptying_moves.zip(args.emptying_plies))
                .map(|(moves, plies)| simmer::EmptyingSearch { moves, plies }),
            exact_emptying: false,
            exact_split: 0,
            to_win: false,
            infer_leaves: None,
            fresh: None,
        },
        seed.rng(),
    );
    writeln!(std::io::stdout(), "seed: {seed}")?;
    driver.reseed_by(&seed);

    let chunk = 50u64;
    let mut done = 0u64;
    let t0 = std::time::Instant::now();
    driver.begin_decision(move_generator.plays(), &game_state, chunk, &[])?;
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
                move_generator.plays()[play_index]
                    .play
                    .fmt(board_snapshot)?
            )?;
        }
        if done >= sim_iters {
            break;
        }
        driver.resume(move_generator.plays(), chunk)?;
        done += chunk;
    }

    Ok(())
}
