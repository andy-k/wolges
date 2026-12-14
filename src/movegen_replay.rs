// Copyright (C) 2020-2026 Andy Kurnia.

use crate::{game_args, parse_rack, run_line};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use wolges::{
    display, equity, error, game_config, game_state, klv, kwg, movegen, racks, return_error,
};

#[derive(clap::Args)]
#[command(arg(wolges::twin!(lean, "no-lean")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
struct EngineArgs {
    #[arg(help = "the word graph")]
    kwg: String,
    #[arg(help = "the leaves")]
    klv: String,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "read the rack table built for these leaves"
    )]
    racks: Option<std::path::PathBuf>,
}

#[derive(clap::Args)]
#[command(about = "time static move generation on a frozen chronological trace")]
#[command(arg(wolges::twin!(cold, "no-cold")))]
#[command(after_help = wolges::flags::TWINS_HELP)]
pub(crate) struct ReplayArgs {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(help = "the trace as JSON lines")]
    trace: String,
    #[arg(
        long = "repeats",
        value_name = "N",
        help = "how many timed passes over the trace, after its untimed one"
    )]
    passes: std::num::NonZeroUsize,
    #[arg(long, help = "start each position with a fresh generator")]
    #[arg(overrides_with = "cold_twin")]
    cold: bool,
    #[arg(long, help = "maximum static moves retained per position")]
    top: std::num::NonZeroUsize,
    #[arg(
        long,
        value_name = "FILE",
        help = "write the untimed move lists as JSON lines"
    )]
    moves: Option<std::path::PathBuf>,
}

// a trace's line: a position, the move the reference generation made there,
// and its equity in points
#[derive(serde::Deserialize, serde::Serialize)]
struct Position {
    game: u64,
    ply: u32,
    fen: String,
    racks: Vec<String>,
    turn: u8,
    bag: usize,
    exchanges: i16,
    reference: String,
    equity: f64,
}

struct Engine {
    game: game_config::GameConfig,
    kwg: std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    klv: klv::Klv<kwg::Node24>,
    lean: bool,
}

impl Engine {
    fn load(options: &game_args::GameArgs, kbwg: bool, args: &EngineArgs) -> error::Returns<Self> {
        let game = options.make_game_config()?;
        game.supports(game_config::Op::Generation)?;
        let load = || -> error::Returns<_> {
            let kwg = kwg::kbwg_from_bytes_alloc(run_line::read_input(&args.kwg)?, kbwg)?;
            let alphabet_len = game.alphabet().len();
            if !kwg.fits_alphabet(alphabet_len) {
                return_error!(format!(
                    "{} has tiles past this game's {alphabet_len}",
                    args.kwg
                ));
            }
            // the graph these rules generate on, made of it if it is of
            // another kind
            let kwg = movegen::into_graph_for_rules(&game, kwg)?;
            let klv = klv::kbwg_from_bytes_alloc(run_line::read_input(&args.klv)?)?;
            game.check_klv(&klv)?;
            Ok((std::sync::Arc::new(kwg), klv))
        };
        let (kwg, klv) = if let Some(path) = &args.racks {
            std::thread::scope(|scope| -> error::Returns<_> {
                let krt = std::thread::Builder::new()
                    .spawn_scoped(scope, || run_line::read_input(path))?;
                let loaded = load();
                let krt = krt.join().map_err(|_| "rack table reader panicked");
                let (kwg, klv) = loaded?;
                let table = racks::RackTable::from_krt(&klv, &krt??);
                Ok((kwg, klv.with_racks(table)))
            })?
        } else {
            load()?
        };
        Ok(Self {
            game,
            kwg,
            klv,
            lean: args.lean,
        })
    }

    fn graphs(&self) -> error::Returns<movegen::Vocab<kwg::Node24>> {
        movegen::Vocab::new(
            &self.game,
            &self.kwg,
            if self.lean {
                movegen::Tables::RackLengths
            } else {
                movegen::Tables::Anagrams
            },
        )
    }

    fn snapshot<'a>(
        &'a self,
        graphs: &'a movegen::Vocab<kwg::Node24>,
        board: &'a [u8],
    ) -> movegen::BoardSnapshot<'a, kwg::Node24, kwg::Node24> {
        movegen::BoardSnapshot::new(board, &self.game, graphs, &self.klv)
    }
}

// the run line, once the inputs are read
fn this_run_line() -> String {
    run_line::run_line(&std::env::args_os().collect::<Vec<_>>())
}

// a replay's seed, as typed, or drawn whole from the system
type ReplaySeed = wolges::streams::Seed<rand_xoshiro::Xoshiro256PlusPlus>;

// the given seed, else one drawn from the system
fn seed_or_random(seed: Option<&ReplaySeed>) -> error::Returns<ReplaySeed> {
    Ok(ReplaySeed::or_random(seed)?)
}

type Generator<S> = movegen::KurniaMoveGenerator<u128, true, true, false, S>;

fn generate<S: movegen::BoardStore>(
    generator: &mut Generator<S>,
    snapshot: &movegen::BoardSnapshot<'_, kwg::Node24, kwg::Node24>,
    rack: &[u8],
    exchanges: i16,
    max_gen: usize,
) -> error::Returns<()> {
    generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot: snapshot,
        rack,
        max_gen,
        num_exchanges_by_this_player: exchanges,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    })
}

struct Prepared<'a> {
    position: Position,
    snapshot: movegen::BoardSnapshot<'a, kwg::Node24, kwg::Node24>,
    rack: Vec<u8>,
}

pub(crate) fn replay(
    options: &game_args::GameArgs,
    kbwg: bool,
    args: &ReplayArgs,
) -> error::Returns<()> {
    let started = Instant::now();
    let engine = Engine::load(options, kbwg, &args.engine)?;
    writeln!(std::io::stdout(), "{}", this_run_line())?;
    let graphs = engine.graphs()?;
    let setup = started.elapsed();
    let dim = engine.game.board_layout().dim();
    match (dim.rows, dim.cols) {
        (15, 15) => replay_using::<movegen::InlineStore<225>>(&engine, &graphs, args, setup),
        (21, 21) => replay_using::<movegen::InlineStore<441>>(&engine, &graphs, args, setup),
        _ => replay_using::<movegen::BoxStore>(&engine, &graphs, args, setup),
    }
}

fn replay_using<S: movegen::BoardStore>(
    engine: &Engine,
    graphs: &movegen::Vocab<kwg::Node24>,
    args: &ReplayArgs,
    setup: std::time::Duration,
) -> error::Returns<()> {
    let alphabet = engine.game.alphabet();
    let mut parser = display::BoardFenParser::new(alphabet, engine.game.board_layout());
    let mut positions = Vec::new();
    let mut boards = Vec::new();
    for line in std::io::BufReader::new(std::fs::File::open(&args.trace)?).lines() {
        let line = line?;
        let position: Position = serde_json::from_str(&line)?;
        boards.push(parser.parse(&position.fen)?.to_vec());
        positions.push(position);
    }
    if positions.is_empty() {
        return_error!("the trace has no positions".to_string());
    }
    let mut prepared = Vec::with_capacity(positions.len());
    for (position, board) in positions.into_iter().zip(boards.iter()) {
        let mut pool = engine.game.tiles_off_board(board)?;
        if position.racks.len() != engine.game.num_players() as usize {
            return_error!(format!(
                "rack count differs in game {} ply {}",
                position.game, position.ply
            ));
        }
        let mut racks = (position.racks.iter())
            .map(|rack| parse_rack(alphabet, rack))
            .collect::<Vec<_>>();
        for rack in &racks {
            let Ok(rack) = rack else {
                return_error!(format!(
                    "invalid rack in game {} ply {}",
                    position.game, position.ply
                ));
            };
            if rack.len() > engine.game.rack_size() as usize {
                return_error!(format!(
                    "oversized rack in game {} ply {}",
                    position.game, position.ply
                ));
            }
            for &tile in rack {
                pool[tile as usize] = pool[tile as usize]
                    .checked_sub(1)
                    .ok_or("rack uses a tile outside the pool")?;
            }
        }
        if position.bag != pool.iter().map(|&count| count as usize).sum::<usize>() {
            return_error!(format!(
                "bag count differs in game {} ply {}",
                position.game, position.ply
            ));
        }
        let rack = std::mem::replace(
            racks
                .get_mut(position.turn as usize)
                .ok_or("invalid turn in trace")?,
            Ok(Vec::new()),
        )?;
        prepared.push(Prepared {
            position,
            snapshot: engine.snapshot(graphs, board),
            rack,
        });
    }

    let mut generator = Generator::<S>::try_new(&engine.game)?;
    // the moves listed, written whole once every position is generated, a file
    // there already refused at once, before any is
    let mut moves = match &args.moves {
        Some(path) if std::fs::symlink_metadata(path).is_ok() => {
            return_error!(format!("{} already exists", path.display()));
        }
        Some(_) => Some(Vec::new()),
        None => None,
    };
    let mut ties = 0;
    let mut elapsed = Vec::with_capacity(args.passes.get());
    for pass in 0..=args.passes.get() {
        let mut search_time = std::time::Duration::ZERO;
        for entry in &prepared {
            if args.cold {
                generator = Generator::try_new(&engine.game)?;
            }
            let started = Instant::now();
            generate(
                &mut generator,
                &entry.snapshot,
                &entry.rack,
                entry.position.exchanges,
                args.top.get(),
            )?;
            search_time += started.elapsed();
            if pass == 0 {
                let best = &generator.plays[0];
                // the trace's points, back in the generator's millipoints
                let expected = equity::Equity::new(
                    (entry.position.equity * f64::from(equity::SCALE)).round() as i32,
                );
                if best.equity != expected {
                    return_error!(format!(
                        "game {} ply {}: {} has equity {}, expected {} for {}",
                        entry.position.game,
                        entry.position.ply,
                        best.play.fmt(&entry.snapshot)?,
                        best.equity,
                        expected,
                        entry.position.reference,
                    ));
                }
                ties += usize::from(
                    best.play.fmt(&entry.snapshot)?.to_string() != entry.position.reference,
                );
                if let Some(moves) = &mut moves {
                    let list = generator
                        .plays
                        .iter()
                        .map(|item| {
                            Ok((
                                item.equity.as_f64(),
                                item.play.fmt(&entry.snapshot)?.to_string(),
                            ))
                        })
                        .collect::<error::Returns<Vec<_>>>()?;
                    serde_json::to_writer(&mut *moves, &list)?;
                    writeln!(moves)?;
                }
            }
        }
        if pass != 0 {
            elapsed.push(search_time.as_nanos());
        }
    }
    if let (Some(path), Some(moves)) = (&args.moves, &moves) {
        wolges::whole_file::write_whole(path, false, |file| Ok(file.write_all(moves)?))?;
    }
    writeln!(
        std::io::stdout().lock(),
        "{}",
        serde_json::json!({
            "positions": prepared.len(),
            "equal_equity_different_move": ties,
            "setup_ns": setup.as_nanos(),
            "search_ns": elapsed,
            "cold": args.cold,
            "lean": args.engine.lean,
            "rack_table": args.engine.racks.is_some(),
            "top": args.top.get(),
        }),
    )?;
    Ok(())
}

#[derive(clap::Args)]
#[command(about = "write the positions and best static moves of seeded games as JSON lines")]
pub(crate) struct CaptureArgs {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, help = "the games to play")]
    games: std::num::NonZeroU64,
    #[arg(long, help = ReplaySeed::help("prints the one it picks if omitted"))]
    seed: Option<ReplaySeed>,
}

fn play_game<S: movegen::BoardStore>(
    engine: &Engine,
    graphs: &movegen::Vocab<kwg::Node24>,
    generator: &mut Generator<S>,
    (state, scores): (&mut game_state::GameState, &mut Vec<i32>),
    rng: &mut rand_xoshiro::Xoshiro256PlusPlus,
    mut on_turn: impl FnMut(
        u32,
        &game_state::GameState,
        &movegen::BoardSnapshot<'_, kwg::Node24, kwg::Node24>,
        &movegen::ValuedMove,
    ) -> error::Returns<()>,
) -> error::Returns<u32> {
    let gc = &engine.game;
    state.reset_and_draw_tiles(gc, rng);
    scores.clear();
    scores.resize(gc.num_players() as usize, 0);
    for ply in 0.. {
        let mover = state.current_player();
        let snapshot = engine.snapshot(graphs, &state.board_tiles);
        generate(generator, &snapshot, &mover.rack, mover.num_exchanges, 1)?;
        let chosen = &generator.plays[0];
        on_turn(ply, state, &snapshot, chosen)?;
        state.play(gc, rng, &chosen.play)?;
        match state.check_game_ended(gc, scores)? {
            game_state::CheckGameEnded::NotEnded => state.next_turn()?,
            _ => return Ok(ply + 1),
        }
    }
    unreachable!()
}

fn check_game_ends(game: &game_config::GameConfig) -> error::Returns<()> {
    if game.num_passes_to_end() == 0 && game.num_zeros_to_end() == 0 {
        return_error!("self-play needs a scoreless-turn rule that ends each game".to_string());
    }
    Ok(())
}

pub(crate) fn capture(
    options: &game_args::GameArgs,
    kbwg: bool,
    args: &CaptureArgs,
) -> error::Returns<()> {
    let engine = Engine::load(options, kbwg, &args.engine)?;
    // the trace is stdout, so the run line goes to stderr
    writeln!(std::io::stderr(), "{}", this_run_line())?;
    let graphs = engine.graphs()?;
    let dim = engine.game.board_layout().dim();
    match (dim.rows, dim.cols) {
        (15, 15) => capture_using::<movegen::InlineStore<225>>(&engine, &graphs, args),
        (21, 21) => capture_using::<movegen::InlineStore<441>>(&engine, &graphs, args),
        _ => capture_using::<movegen::BoxStore>(&engine, &graphs, args),
    }
}

fn capture_using<S: movegen::BoardStore>(
    engine: &Engine,
    graphs: &movegen::Vocab<kwg::Node24>,
    args: &CaptureArgs,
) -> error::Returns<()> {
    let gc = &engine.game;
    check_game_ends(gc)?;
    let alphabet = gc.alphabet();
    let mut state = game_state::GameState::new(gc);
    let mut scores = Vec::new();
    let mut generator = Generator::<S>::try_new(gc)?;
    let seed = seed_or_random(args.seed.as_ref())?;
    // the trace is stdout, so the seed goes to stderr
    writeln!(std::io::stderr(), "seed: {seed}")?;
    let mut rng = seed.rng();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    // each turn's position, written over the last one's
    let mut position = Position {
        game: 0,
        ply: 0,
        fen: String::new(),
        racks: Vec::new(),
        turn: 0,
        bag: 0,
        exchanges: 0,
        reference: String::new(),
        equity: 0.0,
    };
    for game in 0..args.games.get() {
        play_game(
            engine,
            graphs,
            &mut generator,
            (&mut state, &mut scores),
            &mut rng,
            |ply, state, snapshot, chosen| {
                use std::fmt::Write as _;
                let at = &mut position;
                (at.game, at.ply) = (game, ply);
                at.fen.clear();
                let fen =
                    display::BoardFenner::new(alphabet, gc.board_layout(), &state.board_tiles);
                write!(at.fen, "{fen}")?;
                at.racks.resize_with(state.players.len(), String::new);
                for (rack, player) in at.racks.iter_mut().zip(state.players.iter()) {
                    rack.clear();
                    write!(rack, "{}", alphabet.fmt_rack(&player.rack))?;
                }
                at.turn = state.turn;
                at.bag = state.bag.len();
                at.exchanges = state.current_player().num_exchanges;
                at.reference.clear();
                write!(at.reference, "{}", chosen.play.fmt(snapshot)?)?;
                at.equity = chosen.equity.as_f64();
                serde_json::to_writer(&mut out, at)?;
                writeln!(out)?;
                Ok(())
            },
        )?;
    }
    out.flush()?;
    Ok(())
}

#[derive(clap::Args)]
#[command(about = "time independent games played with top-one static move generation")]
pub(crate) struct ThroughputArgs {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, help = "the games to play")]
    games: std::num::NonZeroUsize,
    #[arg(long, help = ReplaySeed::help("prints the one it picks if omitted"))]
    seed: Option<ReplaySeed>,
    #[arg(long, help = "worker threads [default: every core]")]
    threads: Option<std::num::NonZeroUsize>,
}

pub(crate) fn throughput(
    options: &game_args::GameArgs,
    kbwg: bool,
    args: &ThroughputArgs,
) -> error::Returns<()> {
    let started = Instant::now();
    let engine = Engine::load(options, kbwg, &args.engine)?;
    writeln!(std::io::stdout(), "{}", this_run_line())?;
    let graphs = engine.graphs()?;
    let setup = started.elapsed();
    let dim = engine.game.board_layout().dim();
    match (dim.rows, dim.cols) {
        (15, 15) => throughput_using::<movegen::InlineStore<225>>(&engine, &graphs, args, setup),
        (21, 21) => throughput_using::<movegen::InlineStore<441>>(&engine, &graphs, args, setup),
        _ => throughput_using::<movegen::BoxStore>(&engine, &graphs, args, setup),
    }
}

fn throughput_using<S: movegen::BoardStore>(
    engine: &Engine,
    graphs: &movegen::Vocab<kwg::Node24>,
    args: &ThroughputArgs,
    setup: std::time::Duration,
) -> error::Returns<()> {
    check_game_ends(&engine.game)?;
    let seed = seed_or_random(args.seed.as_ref())?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let begun = Instant::now();
    let games = args.games.get();
    let threads = (args.threads)
        .map_or_else(wolges::parallelism::available, std::num::NonZeroUsize::get)
        .min(games);
    let next_game = AtomicUsize::new(0);
    let turns = std::thread::scope(|scope| -> error::Returns<u64> {
        let workers = (0..threads)
            .map(|_| {
                let next_game = &next_game;
                scope.spawn({
                    let value = seed.clone();
                    move || -> error::Returns<u64> {
                        let mut state = game_state::GameState::new(&engine.game);
                        let mut scores = Vec::new();
                        let mut generator = Generator::<S>::try_new(&engine.game)?;
                        let mut turns = 0;
                        while let Ok(game) =
                            next_game.try_update(Ordering::Relaxed, Ordering::Relaxed, |game| {
                                (game < games).then(|| game + 1)
                            })
                        {
                            let mut rng = value.wrapping_add(game as u64).rng();
                            turns += u64::from(play_game(
                                engine,
                                graphs,
                                &mut generator,
                                (&mut state, &mut scores),
                                &mut rng,
                                |_, _, _, _| Ok(()),
                            )?);
                        }
                        Ok(turns)
                    }
                })
            })
            .collect::<Vec<_>>();
        workers.into_iter().try_fold(0, |turns, worker| {
            Ok(turns + worker.join().map_err(|_| "a self-play worker panicked")??)
        })
    })?;
    writeln!(
        std::io::stdout().lock(),
        "{}",
        serde_json::json!({
            "games": games,
            "turns": turns,
            "threads": threads,
            "lean": args.engine.lean,
            "rack_table": args.engine.racks.is_some(),
            "setup_ns": setup.as_nanos(),
            "play_ns": begun.elapsed().as_nanos(),
        }),
    )?;
    Ok(())
}
