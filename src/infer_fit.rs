// Copyright (C) 2020-2027 Andy Kurnia.

use super::game_kind::{Arms, ScorerOf};
use super::infer::{
    Held, InferSheet, InferTables, LnBinom, MoveTiles, SpellTables, WeighScratch,
    count_tallies_of_size, each_weighed_rack, fuzz_ln_weight, infer_sheet_for,
    move_tiles_and_value, weigh_racks,
};
use super::leave::LeaveKind;
use super::leave_shared::{Endless, GameRng, RunSeed, boxed_stdout_or_stderr, seed_or_random};
use super::move_picker::{PlayerParams, PlayerPicker, picker_name, player_picker};
use super::movegen::{BestMove, Moves};
use super::play_scorer::Scores;
use super::streams::{Streams, census_mix64};
use super::{
    census, endgame, equity, error, flags, game_config, game_state, klv, kwg, move_filter,
    move_picker, movegen, parallelism, text,
};
use rand::prelude::*;
use std::io::Write;

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = flags::TWINS_HELP)]
pub struct InferFit<K: LeaveKind> {
    #[command(flatten)]
    pub graph: K::Graph,
    #[arg(help = "the leaves both players use (- for none)")]
    pub klv: String,
    #[arg(help = "the games to play")]
    pub games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    pub seed: Option<RunSeed>,
    #[arg(
        long,
        value_enum,
        default_value_t = PlayerPicker::Hasty,
        help = "how the mover picks its moves"
    )]
    pub mover: PlayerPicker,
    #[arg(
        long,
        required_if_eq_any([("mover", "simmer"), ("mover", "simmer-dynamic-root")]),
        help = "rollouts a move, of a mover that sims"
    )]
    pub iters: Option<u64>,
    #[command(flatten)]
    pub arm: K::Arm,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    pub quiet: bool,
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

// whether a game that infers by rack reads its racks' best plays from one
// sheet of every rack: a sheet costs as many racks as the unseen tiles deal,
// each a tenth or less of a rack generated alone, and something however few
// they are. Never where a play could draw the bag empty: it is worth no leave,
// which a sheet cannot tell
fn a_sheet_pays(pool: &[u8], placed: &[u8], rack_size: usize) -> bool {
    let count = |tally: &[u8]| tally.iter().map(|&count| usize::from(count)).sum::<usize>();
    let Some(num_kept) = rack_size.checked_sub(count(placed)) else {
        return false;
    };
    if count(pool) <= 2 * rack_size {
        return false;
    }
    let left = (pool.iter().zip(placed))
        .map(|(&unseen, &placed)| unseen.saturating_sub(placed))
        .collect::<Vec<_>>();
    let num_racks = count_tallies_of_size(&left, num_kept);
    num_racks >= 1 << 10 && num_racks.saturating_mul(8) >= count_tallies_of_size(pool, rack_size)
}

type DenseLeaves = std::sync::Arc<Vec<i32>>;

// every leave's value by its rank, made for the first that asks and kept; none
// where there is no room for them
fn dense_leaves<L: kwg::Node>(
    made: &std::sync::Mutex<Option<DenseLeaves>>,
    lat: &census::MultisetLattice,
    klv: &klv::Klv<L>,
) -> error::Returns<Option<DenseLeaves>> {
    let mut made = made.lock().map_err(|_| "a fit thread panicked")?;
    if made.is_none()
        && let Ok(mut leaves) = lat.dense(0i32)
    {
        census::fill_lattice_klv_leaves(lat, &mut leaves, klv);
        *made = Some(std::sync::Arc::new(leaves));
    }
    Ok(made.clone())
}

// what infer_fit takes beyond the game; the rollouts a move are given for a
// mover that sims, which alone reads them
pub struct InferFitParams {
    pub num_games: u64,
    pub seed: Option<RunSeed>,
    pub threads: usize,
    pub num_sim_iters: Option<u64>,
    pub mover: PlayerPicker,
    pub lean: bool,
    pub quiet: bool,
}

// play games, the mover against a hasty watcher, and at every move the mover
// makes that leaves tiles in the bag after its own draw (the moves an
// inference serves: one that draws the bag empty leaves the mover every unseen
// tile, whatever they kept) weigh every rack the watcher cannot rule out, as
// infer does; then the fuzz under which the true racks were likeliest
#[inline]
pub fn infer_fit<
    K: LeaveKind,
    N: kwg::Node + Sync + Send + 'static,
    L: kwg::Node + Sync + Send + 'static,
    const LEAN_ONLY: bool,
>(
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
) -> error::Returns<()>
where
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let by_rack = K::Moves::infers_by_rack();
    let mut leave = Vec::new();
    if !by_rack {
        leave = lat.dense(0i32)?;
        census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    }
    let ln_binom = LnBinom::new(game_config.alphabet().num_tiles() as usize);
    let (game_config, kwg, klv) = (
        std::sync::Arc::new(game_config),
        std::sync::Arc::new(kwg),
        std::sync::Arc::new(klv),
    );
    let vocab = &if lean {
        movegen::Vocab::bare(&kwg)
    } else {
        movegen::Vocab::new(&game_config, &kwg, movegen::Tables::None)?
    };

    let dyn_ctx = if matches!(
        mover,
        PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot
    ) {
        Some((
            census::AddTable::new_with_threads(&lat, threads, false)?,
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
    let endless = Endless::none();
    let dense_leaves_made = std::sync::Mutex::new(None);
    let (mut moves, buckets) = std::thread::scope(|s| -> error::Returns<FitMoves> {
        let thread_handles = parallelism::start(threads, || {
            let game_config = &game_config;
            let klv = &klv;
            let claimed_games = &claimed_games;
            let endless = &endless;
            let (finished_games, tick, weighed) = (&finished_games, &tick, &weighed);
            let dense_leaves_made = &dense_leaves_made;
            let is = InferSheet {
                lat: &lat,
                sheet: &[],
                leave: &leave,
                ln_binom: &ln_binom,
            };
            let dyn_ref = dyn_ref.clone();
            let mover = mover.clone();
            let seed = seed.clone();
            std::thread::Builder::new().spawn_scoped(s, move || -> error::Returns<FitMoves> {
                let claims = parallelism::Claims { next: claimed_games, end: num_games };
                let mut move_generator = K::Moves::new_in(game_config);
                // the watcher's and the hasty mover's moves, only their top
                // plays
                let mut top_generator = <K::Moves as Moves>::Best::new(game_config, lean);
                let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
                let mut driver = player_picker::<_, _, K::Moves, LEAN_ONLY>(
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
                            exact_split: 0,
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
                let mut scorer = ScorerOf::<K>::new();
                let mut tables = by_rack
                    .then(|| InferTables::of::<K::Moves, _>(game_config, klv, None))
                    .transpose()?;
                let mut true_tally = vec![0u8; num_letters];
                let mut racks = Vec::new();
                let mut out = Vec::new();
                let mut buckets: Vec<(i32, f64)> = Vec::new();
                let mut weigh = WeighScratch::new();
                let mut pool = Vec::new();
                let mut play = None::<movegen::Play>;
                let graphs = vocab;
                'games: while let Some(game_idx) = claims.next() {
                    let before = (out.len(), buckets.len());
                    let mut rng = GameRng::from_stream(&seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
                    let mut num_turns = 0u32;
                    loop {
                        let is_mover = game_state.turn == 0;
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        let best = if !is_mover || matches!(driver, move_picker::MovePicker::Hasty) {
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
                            top_generator.best(&gen_params)?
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
                            &move_generator.plays()[0]
                        };
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(&best.play);
                                &*play
                            }
                            None => &*play.insert(best.play.clone()),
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
                            game_config.tiles_off_board_of::<ScorerOf<K>>(&game_state.board_tiles, &mut pool)?;
                            game_config.take_rack(&mut pool, &game_state.players[1].rack)?;
                            let (exchanged, move_value) =
                                move_tiles_and_value(&mut scorer, &board_snapshot, play, &mut placed)?;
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
                            let mut weighed_one = |rank: u32, prior: f64, gap: i32| {
                                if rank == true_rank {
                                    seen = Some((prior, gap));
                                }
                                num_short += usize::from(gap < 0);
                                racks.push((gap, prior));
                            };
                            let dense = match by_rack && a_sheet_pays(&pool, &placed, rack_size) {
                                true => dense_leaves(dense_leaves_made, is.lat, klv)?
                                    .filter(|_| sheet.try_reserve(is.lat.len() - sheet.len()).is_ok()),
                                false => None,
                            };
                            let leave = match &dense {
                                Some(dense) => dense,
                                None => is.leave,
                            };
                            if let Some(tables) = &mut tables && dense.is_none() {
                                each_weighed_rack(
                                    tables,
                                    &mut move_generator,
                                    &board_snapshot,
                                    &game_state.players[1].rack,
                                    (play, Held::Any),
                                    (true, false, None),
                                    &mut |weighed| {
                                        let rank = is.lat.rank(weighed.rack)?;
                                        weighed_one(rank, weighed.chance, weighed.gap);
                                        Ok(true)
                                    },
                                )?;
                            } else {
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
                                weigh_racks(
                                    &InferSheet {
                                        lat: is.lat,
                                        sheet: &sheet,
                                        leave,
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
                                    &mut |rank, ln_prior, gap, _| weighed_one(rank, ln_prior.exp(), gap),
                                )?;
                            }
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
                        let played = game_state.play_of::<ScorerOf<K>, _>(game_config, &mut rng, play);
                        if endless.unless("game", game_idx, played)?.is_none() {
                            out.truncate(before.0);
                            buckets.truncate(before.1);
                            continue 'games;
                        }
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
            })
        })?;
        let mut moves = Vec::new();
        let mut all_buckets = Vec::new();
        for (theirs, buckets) in parallelism::joined(thread_handles)? {
            let base = all_buckets.len();
            moves.extend(theirs.into_iter().map(|m| FitMove {
                buckets: (base + m.buckets.0, base + m.buckets.1),
                ..m
            }));
            all_buckets.extend(buckets);
        }
        Ok((moves, all_buckets))
    })?;
    endless.report("game", "games")?;
    // in game and turn order, whichever thread played them, so the sums are
    // the same at any thread count
    moves.sort_unstable_by_key(|m| m.at);
    let n = moves.len();
    if n == 0 {
        crate::return_error!("no move leaving tiles in the bag: play more games".to_string());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[inline]
    fn a_sheet_pays_for_many_racks_and_a_bag_no_play_empties() {
        let pool = [2u8; 26];
        assert!(a_sheet_pays(&pool, &[0; 26], 7));
        let mut placed = [0u8; 26];
        placed[..5].fill(1);
        assert!(!a_sheet_pays(&pool, &placed, 7));
        // the rack of the mover and 7 or 8 more in the bag
        let few = |tiles: usize| {
            let mut pool = [0u8; 26];
            pool[..tiles].fill(1);
            pool
        };
        assert!(!a_sheet_pays(&few(14), &[0; 26], 7));
        assert!(a_sheet_pays(&few(15), &[0; 26], 7));
        // too few racks to fill a sheet for
        assert!(!a_sheet_pays(&[15, 1], &[0; 2], 7));
        assert!(!a_sheet_pays(&pool, &[1; 26], 7));
    }

    #[test]
    #[inline]
    fn fit_log_likelihood_reads_the_true_rack_against_the_rest() {
        let buckets = [(0, 0.5), (1000, 0.5)];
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
        let buckets = [(-300, 0.25), (0, 0.25), (1000, 0.5)];
        let fit_move = |true_gap| FitMove {
            at: (0, 0),
            buckets: (0, 3),
            true_prior: 0.25,
            true_gap,
            num_short: 1,
            kind: MoveKind::Placed,
        };
        assert_eq!(
            fit_at(&[fit_move(1000)], &buckets, 0.0).log_likelihood,
            f64::NEG_INFINITY
        );
        assert_eq!(
            fit_at(&[fit_move(0), fit_move(1000)], &buckets, 0.0).log_likelihood,
            f64::NEG_INFINITY
        );
        // at the smallest gap, the true rack's share of the racks there
        assert!((fit_at(&[fit_move(0)], &buckets, 0.0).log_likelihood - 0.5f64.ln()).abs() < 1e-12);
    }
}
