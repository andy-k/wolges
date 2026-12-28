// Copyright (C) 2020-2026 Andy Kurnia.

use super::zone::{Footprint, Squares, footprint_on_board, zone_lanes_on_board};
use super::{
    anagrams, bites, build, endgame, equity, error, fash, game_config, game_state, glance, infer,
    klv, kwg, matrix, move_filter, movegen, play_scorer, sim, simmer, stats, text, win_pct,
};
use rand::SeedableRng;
use std::io::Write;

struct Candidate {
    play_index: usize,
    stats: stats::Stats,
    stream_id: u64,
    equity_stats: stats::Stats,
    win_rate_stats: stats::Stats,
    first_iter: u64,
    objectives: Vec<f64>,       // from first_iter on, NaN while retired
    pinned: bool,               // never retired for its results, only dropped
    challenged_off: bool,       // rolled out as taken back off the board
    wins: Vec<f64>,             // chances to win, as objectives holds them
    equities: Vec<f64>,         // equities, as objectives holds them
    spread_stats: stats::Stats, // the equity's part in points
    leaves_stats: stats::Stats, // the equity's part in leaves
    plies: Vec<sim::SimPly>,    // each ply's
    moves: Vec<sim::PlyMoves>,  // each ply's, if keeps_moves
    random_wins: Vec<f64>,      // as wins, the opponent's rack random
    random_equities: Vec<f64>,  // as equities, the opponent's rack random
    id: Option<u32>,            // the caller's for it
    lead_from: f64,             // its play's score, in millipoints
    paused: bool,               // held out by the caller, not retired
}

impl Candidate {
    // a candidate of the play with nothing rolled out yet
    #[inline(always)]
    fn fresh(play_index: usize, stream_id: u64, first_iter: u64, objectives: Vec<f64>) -> Self {
        Self {
            play_index,
            stats: stats::Stats::new(),
            stream_id,
            equity_stats: stats::Stats::new(),
            win_rate_stats: stats::Stats::new(),
            first_iter,
            objectives,
            pinned: false,
            challenged_off: false,
            wins: Vec::new(),
            equities: Vec::new(),
            spread_stats: stats::Stats::new(),
            leaves_stats: stats::Stats::new(),
            plies: Vec::new(),
            moves: Vec::new(),
            random_wins: Vec::new(),
            random_equities: Vec::new(),
            id: None,
            lead_from: 0.0,
            paused: false,
        }
    }

    #[inline(always)]
    fn standing(&self, running: bool) -> sim::SimState {
        match (running, self.paused) {
            (true, _) => sim::SimState::Running,
            (false, true) => sim::SimState::Paused,
            (false, false) => sim::SimState::Pruned,
        }
    }

    // adds a rollout's moves, one a ply
    #[inline(always)]
    fn take_moves(
        &mut self,
        moves: &[simmer::MovePlayed],
        rules: (&matrix::Dim, usize),
        memory: Option<&endgame::MemoryLimit>,
    ) {
        while self.moves.len() < moves.len() {
            self.moves.push(sim::PlyMoves::none(rules.0));
        }
        for (ply, (play, taken)) in moves.iter().zip(&mut self.moves).enumerate() {
            taken.take((play, ply), rules, memory);
        }
    }

    #[inline(always)]
    fn sit_out<const OBSERVE: bool>(&mut self, iters_done: u64, random: bool) {
        let len = (iters_done + 1).saturating_sub(self.first_iter) as usize;
        let len = len.max(self.objectives.len());
        self.objectives.resize(len, f64::NAN);
        if OBSERVE {
            self.wins.resize(len, f64::NAN);
            self.equities.resize(len, f64::NAN);
            if random {
                self.random_wins.resize(len, f64::NAN);
                self.random_equities.resize(len, f64::NAN);
            }
        }
    }

    #[inline(always)]
    fn take_plies(
        &mut self,
        (points, leaves): (f64, f64),
        played: &[simmer::PlyPlayed],
        rack_size: usize,
        (turn, num_players): (usize, usize),
    ) {
        self.spread_stats.update(points);
        self.leaves_stats.update(leaves);
        if self.plies.len() < played.len() {
            self.plies.resize_with(played.len(), sim::SimPly::unreached);
        }
        let mut lead = self.lead_from;
        for (i, (ply, played)) in self.plies.iter_mut().zip(played).enumerate() {
            ply.score.update(simmer::spread_points(played.score));
            ply.bingo
                .update(f64::from(u8::from(usize::from(played.tiles) == rack_size)));
            if sim::ply_player(turn, num_players, i) == turn {
                lead += f64::from(played.score);
            } else {
                lead -= f64::from(played.score);
            }
            ply.lead.update(lead / f64::from(equity::SCALE));
        }
    }
}

pub const DEFAULT_NUM_SIM_ITERS: u64 = 1000;
pub const DEFAULT_NUM_SIM_PLIES: usize = 4;
// one point
pub const DEFAULT_DEFT_WINDOW: i32 = equity::SCALE;
// six points: how far below its best deft takes a move that leaves exactly one
// tile in the bag, the best of a sweep of windows 0 to 10, 15, 20, and 30
const DEFT_ONE_WINDOW: i32 = 6 * equity::SCALE;

// the moves a sim's decision rolls out: the best by equity, as many as this
pub const SIMMER_FIELD: usize = 100;

#[inline(always)]
fn places_no_tiles(play: &movegen::Play) -> bool {
    match play {
        movegen::Play::Exchange { .. } => true,
        movegen::Play::Place { .. } => false,
    }
}

#[inline]
pub fn gen_simmer_candidates<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    filtered_movegen: &mut move_filter::GenMoves<'_>,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    rack: &[u8],
    num_exchanges_by_this_player: i16,
    max_gen: usize,
) -> error::Returns<()> {
    gen_simmer_field(
        filtered_movegen,
        move_generator,
        &movegen::GenMovesParams {
            board_snapshot,
            rack,
            num_exchanges_by_this_player,
            max_gen,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        },
        None,
    )
}

// the field: the best moves by equity, with the positional term if any added
// to each before they are ranked
#[inline]
fn gen_simmer_field<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    filtered_movegen: &mut move_filter::GenMoves<'_>,
    move_generator: &mut M,
    params: &movegen::GenMovesParams<'_, N, L>,
    positional: Option<(&PositionalTerm, TermBuffers<'_>)>,
) -> error::Returns<()> {
    let max_gen = params.max_gen;
    move_generator.gen_by(
        filtered_movegen,
        &movegen::GenMovesParams {
            board_snapshot: params.board_snapshot,
            rack: params.rack,
            max_gen: if positional.is_some() {
                usize::MAX
            } else {
                max_gen
            },
            num_exchanges_by_this_player: params.num_exchanges_by_this_player,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: params.dynamic_leaves.clone(),
        },
    )?;
    if let Some((term, buffers)) = positional {
        let board_snapshot = params.board_snapshot;
        term.add_to_plays(
            board_snapshot.game_config,
            board_snapshot.board_tiles,
            move_generator.plays_mut(),
            buffers,
        )?;
        move_generator.plays_mut().truncate(max_gen);
    }
    Ok(())
}

// https://doi.org/10.1145/2714064.2660195
// https://prng.di.unimi.it/splitmix64.c
// an iteration's draw depends only on (decision seed, iteration index), which
// is what makes the parallel result independent of the thread count.
#[inline(always)]
pub(crate) fn mix(decision_seed: u64, sim_iter: u64) -> u64 {
    let mut z = decision_seed.wrapping_add(sim_iter.wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// where in [0, 1) the iteration's stratum is picked: steps of the golden ratio
// from a start the decision seed sets, so any run of iterations meets each
// stratum about as often as its chance
#[inline(always)]
pub fn stratum_at(decision_seed: u64, sim_iter: u64) -> f64 {
    let bits = f64::MANTISSA_DIGITS;
    let start = (mix(decision_seed, 0) >> (u64::BITS - bits)) as f64 / (1u64 << bits) as f64;
    let step = (5f64.sqrt() - 1.0) / 2.0;
    (start + sim_iter as f64 * step).fract()
}

// how many iterations apart the looks that retire candidates come
pub const PRUNE_CADENCE: u64 = 16;

// the opponents' lexicon, and a generator for it alone: its cross checks are
// of that graph
pub struct Theirs<N: kwg::Node, M: movegen::Moves> {
    kwg: std::sync::Arc<kwg::Kwg<N>>,
    vocab: movegen::Vocab<N>,
    generator: M,
}

impl<N: kwg::Node, M: movegen::Moves> Theirs<N, M> {
    #[inline]
    fn keep(
        slot: &mut Option<Self>,
        game_config: &game_config::GameConfig,
        wanted: Option<&std::sync::Arc<kwg::Kwg<N>>>,
    ) -> error::Returns<()> {
        match (wanted, slot.as_ref()) {
            (None, _) => *slot = None,
            (Some(wanted), Some(held)) if std::sync::Arc::ptr_eq(wanted, &held.kwg) => {}
            (Some(wanted), _) => {
                *slot = Some(Self {
                    kwg: wanted.clone(),
                    vocab: movegen::Vocab::bare(wanted),
                    generator: M::new_within(game_config, None).ok_or_else(out_of_memory)?,
                });
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn rollout_objective<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    R: rand::Rng + SeedableRng + simmer::CopyState,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
>(
    simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
    game_config: &game_config::GameConfig,
    graphs: &'_ movegen::Vocab<N>,
    klv: &klv::Klv<L>,
    (play, challenged_off): (&movegen::Play, bool),
    (table, to_win): (Option<&win_pct::WinPctTable>, bool),
    theirs: Option<&mut Theirs<N, M>>,
) -> error::Returns<(f64, i32, f64)>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    let game_ended = match (theirs, LEAN, challenged_off) {
        (Some(theirs), ..) => simmer.simulate_lean_knowing(
            game_config,
            (graphs, &theirs.vocab),
            &mut theirs.generator,
            klv,
            play,
            challenged_off,
        )?,
        (None, true, true) => simmer.simulate_lean_challenged_off(game_config, graphs, klv)?,
        (None, true, false) => simmer.simulate_lean(game_config, graphs, klv, play)?,
        (None, false, true) => simmer.simulate_challenged_off(game_config, graphs, klv)?,
        (None, false, false) => simmer.simulate(game_config, graphs, klv, play)?,
    };
    // no results yet
    if simmer.paused() {
        return Ok((0.0, 0, 0.0));
    }
    let final_spread = simmer.final_equity_spread()?;
    let win_prob = if to_win || simmer.wants_win_prob() {
        simmer.compute_win_prob(game_ended, final_spread, table)?
    } else {
        0.0
    };
    let sim_spread = final_spread
        .checked_sub(simmer.initial_score_spread)
        .ok_or("score overflow")?;
    let objective = if to_win {
        win_prob
    } else {
        simmer::sim_objective(sim_spread, win_prob, simmer.win_prob_weightage())
    };

    Ok((objective, sim_spread, win_prob))
}

// the standard normal distribution's quantile at p, for p in (0, 1), by
// Acklam's rational approximation, whose relative error is under 1.2e-9
#[inline]
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    const P_LOW: f64 = 0.02425;
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

// the one-sided z that keeps the chance of retiring the best candidate in a
// whole decision to one in twenty, split evenly over its looks (one every
// PRUNE_CADENCE iterations)
#[inline]
pub fn paired_z_among(budget: u64, candidates: usize) -> f64 {
    let looks = (budget / PRUNE_CADENCE).max(1) as f64;
    let others = candidates.saturating_sub(1).max(1) as f64;
    -normal_quantile(BEST_RETIRED / (looks * others))
}

// the chance a decision may retire its best candidate: one in twenty
const BEST_RETIRED: f64 = 0.05;

#[inline]
pub fn z_among(z: f64, candidates: usize) -> f64 {
    let others = candidates.saturating_sub(1).max(1) as f64;
    let (mut lo, mut hi) = (0.0f64, 0.5f64);
    loop {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if -normal_quantile(mid) > z {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    -normal_quantile(hi / others)
}

#[inline]
pub fn paired_z(budget: u64) -> f64 {
    paired_z_among(budget, 2)
}

// the one-sided z at a sim's iterations so far of the stitched boundary of
// Howard, Ramdas, McAuliffe, and Sekhon, "Time-uniform, nonparametric,
// nonasymptotic confidence sequences", Ann. Statist. 49(2) 2021, eq. (2) (its
// two-sided 10.4 / alpha made one-sided, 5.2 / alpha): it holds at every look
// at once, so however long a sim with no iteration budget runs, the chance it
// ever retires its best candidate behind a given other one is at most alpha.
// Iterations at least 1, alpha above 0 and below 1
#[inline]
pub fn stitched_z(iterations: u64, alpha: f64) -> f64 {
    1.7 * ((2.0 * iterations as f64).ln().ln() + 0.72 * (10.4 / 2.0 / alpha).ln()).sqrt()
}

// a candidate's objective minus the leader's on each iteration both were
// rolled out. Each list holds a candidate's objectives from its first
// iteration on, NaN where it sat one out.
#[inline]
pub fn paired_difference(
    objectives: &[f64],
    first_iter: u64,
    lead_objectives: &[f64],
    lead_first_iter: u64,
) -> stats::Stats {
    paired_difference_of(
        (|i| objectives[i], objectives.len(), first_iter),
        (
            |i| lead_objectives[i],
            lead_objectives.len(),
            lead_first_iter,
        ),
    )
}

// the same of objectives read one at a time, each list as its objective at
// each place, its length, and its first iteration, so that a caller whose
// objectives are made of other lists need not list them
#[inline]
pub fn paired_difference_of(
    (objective, len, first_iter): (impl Fn(usize) -> f64, usize, u64),
    (lead_objective, lead_len, lead_first_iter): (impl Fn(usize) -> f64, usize, u64),
) -> stats::Stats {
    let from = first_iter.max(lead_first_iter);
    let to = (first_iter + len as u64).min(lead_first_iter + lead_len as u64);
    let mut diff = stats::Stats::new();
    for iter in from..to {
        let mine = objective((iter - first_iter) as usize);
        let leads = lead_objective((iter - lead_first_iter) as usize);
        if !mine.is_nan() && !leads.is_nan() {
            diff.update(mine - leads);
        }
    }
    diff
}

// a statistic of one sim less the same of another sim, whose samples are drawn
// apart (not paired by iteration): the difference of the means, its standard
// error (the root of the sum of each mean's variance, a sample variance over
// its count), and their quotient, the z (none where that error is 0, as under
// two samples a side)
#[inline]
pub fn unpaired_difference(mine: &stats::Stats, others: &stats::Stats) -> (f64, f64, Option<f64>) {
    let change = mine.mean() - others.mean();
    let error_of = |stats: &stats::Stats| {
        let n = stats.count();
        if n > 0.0 { stats.variance() / n } else { 0.0 }
    };
    let error = (error_of(mine) + error_of(others)).sqrt();
    (change, error, (error > 0.0).then_some(change / error))
}

// whether a candidate is behind the leader on the iterations both were rolled
// out: its objective minus the leader's is below 0 even at the top of its
// interval
#[inline]
pub fn student_t_of_normal_by_abramowitz_stegun_26_7_5(z: f64, degrees_of_freedom: f64) -> f64 {
    let x2 = z * z;
    let g1 = (x2 + 1.0) * z / 4.0;
    let g2 = ((5.0 * x2 + 16.0) * x2 + 3.0) * z / 96.0;
    let g3 = (((3.0 * x2 + 19.0) * x2 + 17.0) * x2 - 15.0) * z / 384.0;
    let g4 = ((((79.0 * x2 + 776.0) * x2 + 1482.0) * x2 - 1920.0) * x2 - 945.0) * z / 92160.0;
    let v = degrees_of_freedom;
    z + (g1 + (g2 + (g3 + g4 / v) / v) / v) / v
}

#[inline]
pub fn behind_paired(
    objectives: &[f64],
    first_iter: u64,
    lead_objectives: &[f64],
    lead_first_iter: u64,
    z: f64,
) -> bool {
    let diff = paired_difference(objectives, first_iter, lead_objectives, lead_first_iter);
    let n = diff.count();
    n >= 2.0 && diff.ci_max(student_t_of_normal_by_abramowitz_stegun_26_7_5(z, n - 1.0)) < 0.0
}

// compare each candidate with the leader (the highest mean) on the iterations
// both were rolled out: a candidate retires when its objective minus the
// leader's is below 0 even at the top of its interval, unless it is pinned
#[inline(always)]
fn retire_paired(candidates: &mut Vec<Candidate>, retired: &mut Vec<Candidate>, z: f64) {
    let mut lead = leading(candidates);
    let mut write = 0;
    for read in 0..candidates.len() {
        let (candidate, leader) = (&candidates[read], &candidates[lead]);
        if candidate.pinned
            || !behind_paired(
                &candidate.objectives,
                candidate.first_iter,
                &leader.objectives,
                leader.first_iter,
                z,
            )
        {
            candidates.swap(write, read);
            if lead == write {
                lead = read;
            } else if lead == read {
                lead = write;
            }
            write += 1;
        }
    }
    retired.extend(candidates.drain(write..));
}

#[inline(always)]
fn limit_surviving_candidates(
    candidates: &mut Vec<Candidate>,
    retired: &mut Vec<Candidate>,
    z: f64,
    max_candidates_allowed: usize,
) {
    while candidates.len() > max_candidates_allowed {
        let Some((idx, _)) = (candidates.iter().enumerate())
            .filter(|(_, candidate)| !candidate.pinned)
            .map(|(i, candidate)| (i, candidate.stats.ci_max(-z)))
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
        else {
            break;
        };
        retired.push(candidates.swap_remove(idx));
    }
}

// the cut of a sim playing to win, whose retirement by the chance to win
// leaves those it cannot tell apart: the lowest bound of the mean spread first
#[inline(always)]
fn limit_surviving_to_win(
    candidates: &mut Vec<Candidate>,
    retired: &mut Vec<Candidate>,
    z: f64,
    max_candidates_allowed: usize,
) {
    while candidates.len() > max_candidates_allowed {
        let Some((idx, _)) = (candidates.iter().enumerate())
            .filter(|(_, candidate)| !candidate.pinned)
            .map(|(i, candidate)| (i, candidate.equity_stats.ci_max(-z)))
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
        else {
            break;
        };
        retired.push(candidates.swap_remove(idx));
    }
}

// whether a decision builds its late graph, the graph of the words the board
// can still take. The build costs in proportion to the words it keeps (they
// grow fast with the bag, more so with a blank to place) while the graph saves
// in proportion to the rollouts the budget runs. On one thread the two meet
// where the bag holds 25 - 3000 / (budget + 200) tiles, the budget in
// iterations, or seven fewer while a blank is off the board. That is where
// they met over classic games in ten lexicons on both boards with racks of
// seven to nine tiles, jumbled games too. Over threads the build runs alone
// while the threads share the saving, so each thread's share of the budget
// counts: 28 - 5250 / (share + 200), six fewer with a blank off, fit by the
// clock on two to eight threads with budgets of 100 to 3000
#[inline]
pub fn late_graph_pays(bag: usize, blank_off_board: bool, budget: u64, threads: usize) -> bool {
    late_graph_pays_within(bag, blank_off_board, Some(budget), threads)
}

// the same, for a budget or none, a run of any length: where the bag holds
// what a budget without end makes those bounds
#[inline]
fn late_graph_pays_within(
    bag: usize,
    blank_off_board: bool,
    budget: Option<u64>,
    threads: usize,
) -> bool {
    if threads <= 1 {
        let blank_shift = if blank_off_board { 7.0 } else { 0.0 };
        let cost = budget.map_or(0.0, |budget| 3000.0 / (budget as f64 + 200.0));
        return bag as f64 <= 25.0 - cost - blank_shift;
    }
    let blank_shift = if blank_off_board { 6.0 } else { 0.0 };
    let cost = budget.map_or(0.0, |budget| {
        5250.0 / (budget as f64 / threads as f64 + 200.0)
    });
    bag as f64 <= 28.0 - cost - blank_shift
}

// the rollouts a stopped iteration was at, each candidate with a row of it
// done
enum Midway {
    Rollouts,
    Random,
}

// rolls the candidates out again on the same draws, nothing told of what the
// opponent holds
struct RandomArm<R, M: movegen::Moves, const LEAN_ONLY: bool>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    simmer: simmer::Simmer<R, M, LEAN_ONLY>,
    pristine: game_state::GameState,
}

impl<R: rand::Rng + SeedableRng + simmer::CopyState, M: movegen::Moves, const LEAN_ONLY: bool>
    RandomArm<R, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    #[inline]
    fn of(
        simmer: &simmer::Simmer<R, M, LEAN_ONLY>,
        game_config: &game_config::GameConfig,
    ) -> error::Returns<Self> {
        let simmer = simmer.prepared_clone(game_config)?;
        let pristine = simmer.prepared_state().clone();
        Ok(Self { simmer, pristine })
    }

    #[cfg(not(target_family = "wasm"))]
    #[inline]
    fn keep(
        slot: &mut Option<Self>,
        game_config: &game_config::GameConfig,
        other: Option<&Self>,
    ) -> error::Returns<()> {
        match (other, slot.as_mut()) {
            (None, _) => *slot = None,
            (Some(other), Some(held)) => {
                held.simmer.prepare_as(game_config, &other.simmer)?;
                held.pristine.clone_from(held.simmer.prepared_state());
            }
            (Some(other), None) => *slot = Some(Self::of(&other.simmer, game_config)?),
        }
        Ok(())
    }
}

// Simmer can only be reused for the same game_config and kwg.
// (Refer to note at simmer::Simmer.)
// This is not enforced.
pub struct Simmer<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const OBSERVE: bool = false,
    R = simmer::DefaultRng,
    M: movegen::Moves = movegen::KurniaMoveGenerator,
    const LEAN_ONLY: bool = false,
> where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    game_config: std::sync::Arc<game_config::GameConfig>,
    #[cfg(not(target_family = "wasm"))]
    kwg: std::sync::Arc<kwg::Kwg<N>>, // a share of the graph
    graphs: movegen::Vocab<N>,        // a share of the graph and its tables
    klv: std::sync::Arc<klv::Klv<L>>, // a share of the leaves
    candidates: Vec<Candidate>,
    simmer: simmer::Simmer<R, M, LEAN_ONLY>,
    num_sim_iters: Option<u64>,   // none: a sim begun by its caller
    num_sim_plies: Option<usize>, // none: to the game's end
    retired: Vec<Candidate>,
    spare_objectives: Vec<Vec<f64>>, // emptied, for the next candidates
    iters_done: u64,
    next_stream_id: u64,
    win_pct_table: Option<std::sync::Arc<win_pct::WinPctTable>>,
    #[cfg(not(target_family = "wasm"))]
    sim_threads: usize,
    decision_seed: u64,
    dynamic_root: Option<klv::DynamicLeavesRef<'a>>,
    positional: Option<PositionalTerm>,
    positional_buffers: (Vec<u8>, Vec<u8>),
    turn_time: Option<std::time::Duration>,
    turn_clock: Option<(std::time::Instant, std::time::Duration)>,
    first_stats: Vec<[stats::Stats; 3]>, // the candidates' before the fresh ones
    timed_decisions: u64,
    decisions_without_rollouts: u64,
    prepared_pristine: game_state::GameState,
    quiet: bool,
    decision_t0: Option<std::time::Instant>, // set only when not quiet
    ticked: u64,
    infer: Option<(infer::InferTables, M)>,
    infer_leaves: Option<&'a infer::InferLeaves>, // what infer's tables share
    fresh: Option<u64>,                           // the pick's rollouts
    inferred: std::sync::Arc<infer::PackedLeaves>, // opponent's kept leaves
    exchanged: Option<std::sync::Arc<infer::ExchangeRacks>>,
    rollout_klv: std::sync::Arc<klv::Klv<L>>,
    late_graph: Option<LateGraph>,
    late_board: Box<[u8]>,    // the board the late graph was pruned for
    late_prune: LatePrune<M>, // what each late graph is pruned with
    memory: Option<endgame::MemoryLimit>, // what the program stays within
    pause: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    #[cfg(not(target_family = "wasm"))]
    thread_kept: Vec<SimWorker<N, R, M, LEAN_ONLY>>, // the sim's threads, kept for its life
    spare_plays: Vec<usize>, // the last block's plays, for the next
    serial_rows: SimRows,    // an iteration's rows, run on no thread
    ply_offsets: Vec<usize>, // where each row's plies start
    part: u64,               // a sim begin_open began: its part
    parts: u64,              // of how many parts
    open: bool,              // whether begin_open began it
    stratified: bool,        // blanks drawn by stratum
    their_kwg: Option<std::sync::Arc<kwg::Kwg<N>>>, // none: the sim's own
    theirs: Option<Theirs<N, M>>,
    random: Option<RandomArm<R, M, LEAN_ONLY>>,
    midway: Option<Midway>, // an iteration run on no thread, stopped
    lean: bool,             // whether its rollouts take the lean arm
    behind: Vec<bool>,      // scratch its looks and changes use
    spare_state: game_state::GameState,
    spare_packed: Vec<simmer::KeptLeaves>,
    to_win: bool,                 // wins first, then the spread
    reply_tiles: Vec<(u64, u64)>, // Sim::reply_racks's counts
    reply_racks: u64,
}

// what a sim's late graph is pruned with, kept from one decision to the next:
// the generator (made at its first use), the words, the builder, the graph of
// no late graph, whose nodes the next one is made in, and the tables of no
// late graph and the scratch, in whose memory the next one's are built
struct LatePrune<M: movegen::Moves> {
    generator: Option<M>,
    words: Vec<bites::Bites>,
    builder: build::Builder,
    spare: Option<std::sync::Arc<kwg::Kwg<kwg::Node24>>>,
    spare_tables: Option<std::sync::Arc<anagrams::ArmTables>>,
    spare_kad: Option<std::sync::Arc<kwg::Kwg<kwg::Node24>>>,
    arm_scratch: anagrams::ArmScratch,
}

// the opponent's last move, the board before it, and what the watcher knew of
// their rack before it, from which a sim infers what they kept
#[derive(Clone)]
pub struct LastMove<'a> {
    pub board_before: &'a [u8],
    pub play: &'a movegen::Play,
    pub held: infer::Held<'a>,
}

// what a sim deals the opponents from: its own inference of their last move,
// if given (carried is left holding what it carries to the watcher's next), or
// leaves its caller inferred (kept listed, packed shared), with a look at the
// sim each time it pauses as it runs
pub enum Opponents<'h, 'l> {
    Infer(Option<LastMove<'h>>, &'h mut infer::Carried),
    Given(
        &'h [(Vec<u8>, f64)],
        &'h [simmer::KeptLeaves],
        &'h mut Look<'l>,
    ),
}

// a block of iterations, those after lo up to hi, rolled out for the plays
// still in (indices into the move generator's plays), in the order the rows
// give them
pub struct SimBlock {
    pub lo: u64,
    pub hi: u64,
    pub plays: Vec<usize>,
}

// a late graph and its tables
type LateGraph = (
    std::sync::Arc<kwg::Kwg<kwg::Node24>>,
    std::sync::Arc<anagrams::ArmTables>,
    Option<std::sync::Arc<kwg::Kwg<kwg::Node24>>>,
);

// a sim thread's job: the iterations after lo up to hi, the decision's seed,
// which part of how many the sim is, whether its rollouts take the lean arm,
// the most plies a row lists, the memory limit, and the pause
#[cfg(not(target_family = "wasm"))]
struct Job {
    lo: u64,
    hi: u64,
    decision_seed: u64,
    part: (u64, u64),
    stratified: bool,
    lean: bool,
    plies: usize,
    memory: Option<endgame::MemoryLimit>,
    to_win: bool,
    pause: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

// a sim thread: where its jobs go, where it says each is done, and what it
// works in: its simmer, its rows, and the state each iteration is restored to;
// and what all the threads share: the plays of the block they roll out (each
// with whether it is challenged off), and the late graph they roll out on
// while a run lends it to them
#[cfg(not(target_family = "wasm"))]
type SimWorker<N, R, M, const LEAN_ONLY: bool> = (
    std::sync::mpsc::SyncSender<Job>,
    std::sync::mpsc::Receiver<error::Returns<()>>,
    std::sync::Arc<
        std::sync::Mutex<(
            simmer::Simmer<R, M, LEAN_ONLY>,
            SimRows,
            game_state::GameState,
            Option<Theirs<N, M>>,
            Option<RandomArm<R, M, LEAN_ONLY>>,
        )>,
    >,
    std::sync::Arc<std::sync::RwLock<Vec<(movegen::Play, bool)>>>,
    std::sync::Arc<std::sync::RwLock<Option<LateGraph>>>,
);

// a separate worker's room for a sim's block_rows, kept from block to block: a
// simmer prepared as the sim's, its state as prepared, the block's plays, and
// its rows
pub struct BlockWorker<N: kwg::Node, R, M: movegen::Moves, const LEAN_ONLY: bool>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    simmer: simmer::Simmer<R, M, LEAN_ONLY>,
    pristine: game_state::GameState,
    plays: Vec<(movegen::Play, bool)>,
    rows: SimRows,
    theirs: Option<Theirs<N, M>>,
}

// a block's rows, by iteration and then by play: the objectives, and when
// observing, the equities and win rates, the equities' parts in points and in
// leaves, and the plies each rollout played (as many as num_plies says); and
// the random arm's, if any
pub struct SimRows {
    pub objective: Vec<f64>,
    pub equity: Vec<f64>,
    pub win_rate: Vec<f64>,
    pub points: Vec<f64>,
    pub leaves: Vec<f64>,
    pub num_plies: Vec<usize>,
    pub plies: Vec<simmer::PlyPlayed>,
    pub random_win_rate: Vec<f64>,
    pub random_equity: Vec<f64>,
    // if keeps_moves: each rollout's moves, and Sim::reply_racks's counts
    pub(crate) moves: Vec<simmer::MovePlayed>,
    pub(crate) reply_tiles: Vec<(u64, u64)>,
    pub(crate) reply_racks: u64,
}

impl SimRows {
    // the rows emptied, their memory kept
    #[inline(always)]
    fn clear(&mut self) {
        self.objective.clear();
        self.equity.clear();
        self.win_rate.clear();
        self.points.clear();
        self.leaves.clear();
        self.num_plies.clear();
        self.plies.clear();
        self.random_win_rate.clear();
        self.random_equity.clear();
        self.moves.clear();
        self.reply_tiles.clear();
        self.reply_racks = 0;
    }

    // none, to be filled
    #[inline(always)]
    fn new() -> Self {
        Self {
            objective: Vec::new(),
            equity: Vec::new(),
            win_rate: Vec::new(),
            points: Vec::new(),
            leaves: Vec::new(),
            num_plies: Vec::new(),
            plies: Vec::new(),
            random_win_rate: Vec::new(),
            random_equity: Vec::new(),
            moves: Vec::new(),
            reply_tiles: Vec::new(),
            reply_racks: 0,
        }
    }

    #[inline(always)]
    fn room_for<const OBSERVE: bool>(
        &mut self,
        memory: Option<&endgame::MemoryLimit>,
        size: usize,
        (to_win, random): (bool, bool),
    ) -> bool {
        let room = |list: &mut Vec<f64>| {
            endgame::room_in(memory, list, size.saturating_sub(list.len())).is_ok()
        };
        let num_plies = size.saturating_sub(self.num_plies.len());
        room(&mut self.objective)
            && (!(OBSERVE || to_win) || room(&mut self.equity))
            && (!random || (room(&mut self.random_win_rate) && room(&mut self.random_equity)))
            && (!OBSERVE
                || (room(&mut self.win_rate)
                    && room(&mut self.points)
                    && room(&mut self.leaves)
                    && endgame::room_in(memory, &mut self.num_plies, num_plies).is_ok()))
    }

    fn take_reply_rack(&mut self, rack: &[u8], alphabet_len: u8) {
        self.reply_tiles.resize(usize::from(alphabet_len), (0, 0));
        for (tile, (racks, tiles)) in (0u8..).zip(&mut self.reply_tiles) {
            let held = rack.iter().filter(|&&held| held == tile).count() as u64;
            *racks += u64::from(held > 0);
            *tiles += held;
        }
        self.reply_racks += 1;
    }

    // append a copy of the rows of the iterations that follow these
    #[inline(always)]
    fn extend_from(&mut self, later: &SimRows) {
        self.objective.extend_from_slice(&later.objective);
        self.equity.extend_from_slice(&later.equity);
        self.win_rate.extend_from_slice(&later.win_rate);
        self.points.extend_from_slice(&later.points);
        self.leaves.extend_from_slice(&later.leaves);
        self.num_plies.extend_from_slice(&later.num_plies);
        self.plies.extend_from_slice(&later.plies);
        self.random_win_rate
            .extend_from_slice(&later.random_win_rate);
        self.random_equity.extend_from_slice(&later.random_equity);
        self.moves.extend_from_slice(&later.moves);
        add_reply_tiles(&mut self.reply_tiles, &later.reply_tiles);
        self.reply_racks += later.reply_racks;
    }

    // append the rows of the iterations that follow these
    #[inline]
    pub fn extend(&mut self, later: SimRows) {
        self.extend_from(&later);
    }
}

fn add_reply_tiles(sums: &mut Vec<(u64, u64)>, more: &[(u64, u64)]) {
    if sums.len() < more.len() {
        sums.resize(more.len(), (0, 0));
    }
    for (sum, more) in sums.iter_mut().zip(more) {
        *sum = (sum.0 + more.0, sum.1 + more.1);
    }
}

// what a sim's block rows are rolled out by, apart from the simmer: the
// tables, the decision's seed, and the late graph, if any, borrowed apart from
// the sim so that its threads can read them while it takes rows in
struct RowsOf<'a, 'g, N: kwg::Node, L: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    graphs: &'a movegen::Vocab<N>,
    klv: &'a klv::Klv<L>,
    win_pct_table: Option<&'a win_pct::WinPctTable>,
    decision_seed: u64,
    late_graph: Option<&'g LateGraph>,
    memory: Option<endgame::MemoryLimit>, // what the program stays within
    pause: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    plies: usize,     // the most plies a row lists
    part: (u64, u64), // which part of how many the sim is
    stratified: bool, // blanks drawn by stratum
    to_win: bool,     // its objective the chance to win
}

impl<N: kwg::Node, L: kwg::Node> RowsOf<'_, '_, N, L> {
    // the play's value over every deal (simmer::Simmer::value_every_deal),
    // each rolled out once as an iteration rolls it out
    fn value_every_deal<
        const LEAN: bool,
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
        pristine: &game_state::GameState,
        play: (&movegen::Play, bool),
        late: Option<&movegen::Vocab<kwg::Node24>>,
        mut theirs: Option<&mut Theirs<N, M>>,
    ) -> error::Returns<()>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        // a rollout on the late graph would ignore theirs
        let late = if theirs.is_some() { None } else { late };
        simmer.value_every_deal(self.game_config, pristine, play, |simmer| {
            self.roll::<LEAN, R, M, LEAN_ONLY>(simmer, play, late, theirs.as_deref_mut())
        })
    }

    // a play valued over every deal once takes that value each iteration;
    // false where stopped, stop not asked before the run's first rollout
    // (rolled_any)
    #[inline(always)]
    fn value_plays<
        'p,
        const LEAN: bool,
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
        pristine: &game_state::GameState,
        plays: impl Iterator<Item = (&'p movegen::Play, bool)>,
        (late, mut theirs): (
            Option<&movegen::Vocab<kwg::Node24>>,
            Option<&mut Theirs<N, M>>,
        ),
        (rolled_any, stop): (&mut bool, &mut impl FnMut() -> bool),
    ) -> error::Returns<bool>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        for (play, challenged_off) in plays {
            let play = (play, challenged_off);
            if simmer.is_valued(self.game_config, pristine, play)
                && simmer.exact_row(play).is_none()
            {
                if *rolled_any && stop() {
                    return Ok(false);
                }
                *rolled_any = true;
                self.value_every_deal::<LEAN, R, M, LEAN_ONLY>(
                    simmer,
                    pristine,
                    play,
                    late,
                    theirs.as_deref_mut(),
                )?;
                if simmer.paused() {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    // the simmer is prepared as pristine is; seeded by the index alone
    #[inline(always)]
    fn draw_iteration<
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
        pristine: &game_state::GameState,
        sim_iter: u64,
    ) -> error::Returns<()>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        // a part's iterations are part + 1, part + 1 + parts, and so on of one
        // sim's
        let (part, parts) = self.part;
        let sim_iter = (part + 1).wrapping_add(parts.wrapping_mul(sim_iter - 1));
        simmer.restore_prepared(pristine);
        simmer.reseed(mix(self.decision_seed, sim_iter));
        simmer.prepare_iteration(
            self.stratified
                .then(|| stratum_at(self.decision_seed, sim_iter)),
        )
    }

    #[inline]
    fn roll<
        const LEAN: bool,
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
        play: (&movegen::Play, bool),
        late: Option<&movegen::Vocab<kwg::Node24>>,
        theirs: Option<&mut Theirs<N, M>>,
    ) -> error::Returns<(f64, i32, f64)>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        let to_win = (self.win_pct_table, self.to_win);
        match late.filter(|_| !LEAN_ONLY) {
            Some(late) => rollout_objective::<LEAN, _, _, _, _, _>(
                simmer,
                self.game_config,
                late,
                self.klv,
                play,
                to_win,
                None,
            ),
            None => rollout_objective::<LEAN, _, _, _, _, _>(
                simmer,
                self.game_config,
                self.graphs,
                self.klv,
                play,
                to_win,
                theirs,
            ),
        }
    }

    // one iteration's rows for plays (each with whether it is rolled out
    // challenged off), appended to rows, on a simmer prepared as pristine is,
    // which the iteration is restored to, and then on the random arm, if any,
    // on the late graph if given; the iteration seeded by its index alone.
    // False where it stopped, midway saying where: the next call goes on from
    // there with the same rows and simmers. Stop is not asked before this
    // call's first rollout
    #[inline(always)]
    fn push_iteration<
        'p,
        const OBSERVE: bool,
        const LEAN: bool,
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        (simmer, pristine, mut random): (
            &mut simmer::Simmer<R, M, LEAN_ONLY>,
            &game_state::GameState,
            Option<&mut RandomArm<R, M, LEAN_ONLY>>,
        ),
        sim_iter: u64,
        plays: impl Iterator<Item = (&'p movegen::Play, bool)> + Clone,
        late: Option<&movegen::Vocab<kwg::Node24>>,
        (rows, mut theirs): (&mut SimRows, Option<&mut Theirs<N, M>>),
        (midway, stop): (&mut Option<Midway>, &mut impl FnMut() -> bool),
    ) -> error::Returns<bool>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        let mut rolled_any = false;
        let late = if theirs.is_some() { None } else { late };
        let exact = simmer.values_deals();
        if exact {
            if !self.value_plays::<LEAN, R, M, LEAN_ONLY>(
                simmer,
                pristine,
                plays.clone(),
                (late, theirs.as_deref_mut()),
                (&mut rolled_any, stop),
            )? {
                return Ok(false);
            }
            if let Some(arm) = random.as_deref_mut()
                && !self.value_plays::<LEAN, R, M, LEAN_ONLY>(
                    &mut arm.simmer,
                    &arm.pristine,
                    plays.clone(),
                    (late, theirs.as_deref_mut()),
                    (&mut rolled_any, stop),
                )?
            {
                return Ok(false);
            }
        }
        let from = midway.take();
        let (rolled, random_rolled) = match from {
            None => (0, 0),
            Some(Midway::Rollouts) => (rows.objective.len(), 0),
            Some(Midway::Random) => (rows.objective.len(), rows.random_equity.len()),
        };
        if from.is_none() {
            self.draw_iteration(simmer, pristine, sim_iter)?;
        }
        let mut racked = rolled > 0 && rows.reply_racks > 0;
        for (play, challenged_off) in plays.clone().skip(rolled) {
            if exact && let Some(Some(row)) = simmer.exact_row((play, challenged_off)) {
                rows.objective.push(row.objective);
                if OBSERVE || self.to_win {
                    rows.equity.push(row.equity);
                }
                if OBSERVE {
                    rows.win_rate.push(row.win_rate);
                    rows.points.push(row.points);
                    rows.leaves.push(row.leaves);
                    rows.num_plies.push(0);
                }
                continue;
            }
            if rolled_any && stop() {
                *midway = Some(Midway::Rollouts);
                return Ok(false);
            }
            rolled_any = true;
            let (value, sim_spread, win_prob) = self.roll::<LEAN, R, M, LEAN_ONLY>(
                simmer,
                (play, challenged_off),
                late,
                theirs.as_deref_mut(),
            )?;
            if simmer.paused() {
                *midway = Some(Midway::Rollouts);
                return Ok(false);
            }
            rows.objective.push(value);
            if OBSERVE || self.to_win {
                rows.equity.push(simmer::spread_points(sim_spread));
            }
            if OBSERVE {
                rows.win_rate.push(win_prob);
                let (points, leaves) = simmer.final_spread_and_leaves()?;
                let points =
                    (points.checked_sub(simmer.initial_score_spread)).ok_or("score overflow")?;
                rows.points.push(simmer::spread_points(points));
                rows.leaves.push(simmer::spread_points(leaves));
                let played = simmer.plies_played();
                let num_plies = played.len().min(self.plies);
                if endgame::room_in(self.memory.as_ref(), &mut rows.plies, num_plies).is_err() {
                    return Err(out_of_memory());
                }
                rows.plies.extend_from_slice(&played[..num_plies]);
                rows.num_plies.push(num_plies);
                let (moves, reply_rack) = simmer.moves_played();
                if !moves.is_empty() {
                    if endgame::room_in(self.memory.as_ref(), &mut rows.moves, num_plies).is_err() {
                        return Err(out_of_memory());
                    }
                    rows.moves.extend_from_slice(&moves[..num_plies]);
                    if !racked {
                        racked = true;
                        rows.take_reply_rack(reply_rack, self.game_config.alphabet().len());
                    }
                }
            }
        }
        if simmer.out_of_memory() {
            return Err(out_of_memory());
        }
        let Some(arm) = random else {
            return Ok(true);
        };
        let simmer = &mut arm.simmer;
        if !matches!(from, Some(Midway::Random)) {
            self.draw_iteration(simmer, &arm.pristine, sim_iter)?;
        }
        for (play, challenged_off) in plays.skip(random_rolled) {
            let (win_rate, equity) =
                if exact && let Some(Some(row)) = simmer.exact_row((play, challenged_off)) {
                    (row.win_rate, row.equity)
                } else {
                    if rolled_any && stop() {
                        *midway = Some(Midway::Random);
                        return Ok(false);
                    }
                    rolled_any = true;
                    let (_, sim_spread, win_prob) = self.roll::<LEAN, R, M, LEAN_ONLY>(
                        simmer,
                        (play, challenged_off),
                        late,
                        theirs.as_deref_mut(),
                    )?;
                    if simmer.paused() {
                        *midway = Some(Midway::Random);
                        return Ok(false);
                    }
                    (win_prob, simmer::spread_points(sim_spread))
                };
            rows.random_win_rate.push(win_rate);
            rows.random_equity.push(equity);
        }
        if simmer.out_of_memory() {
            return Err(out_of_memory());
        }
        Ok(true)
    }

    // the rows of the iterations after lo up to hi for plays (each with
    // whether it is rolled out challenged off), in place of those held, on a
    // simmer prepared as pristine is, which each iteration is restored to, and
    // on the random arm, if any; the rows and the rollouts within the memory
    // limit, the block refused out of memory where it has no room for them
    #[inline]
    fn push_rows<
        const OBSERVE: bool,
        const LEAN: bool,
        R: rand::Rng + SeedableRng + simmer::CopyState,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        (simmer, pristine, mut random): (
            &mut simmer::Simmer<R, M, LEAN_ONLY>,
            &game_state::GameState,
            Option<&mut RandomArm<R, M, LEAN_ONLY>>,
        ),
        lo: u64,
        hi: u64,
        plays: &[(movegen::Play, bool)],
        (rows, mut theirs): (&mut SimRows, Option<&mut Theirs<N, M>>),
    ) -> error::Returns<()>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        rows.clear();
        let size = (hi - lo) as usize * plays.len();
        if !rows.room_for::<OBSERVE>(self.memory.as_ref(), size, (self.to_win, random.is_some())) {
            return Err(out_of_memory());
        }
        simmer.begin_within(self.memory.clone(), self.pause.clone());
        if let Some(arm) = random.as_deref_mut() {
            (arm.simmer).begin_within(self.memory.clone(), self.pause.clone());
        }
        let late = self.late_graph.map(|(late, tables, kad)| {
            movegen::Vocab::with_parts(late, kad.clone(), Some(tables.clone()))
        });
        for sim_iter in lo + 1..=hi {
            let plays = plays.iter().map(|(play, off)| (play, *off));
            self.push_iteration::<OBSERVE, LEAN, R, M, LEAN_ONLY>(
                (&mut *simmer, pristine, random.as_deref_mut()),
                sim_iter,
                plays,
                late.as_ref(),
                (&mut *rows, theirs.as_deref_mut()),
                (&mut None, &mut || false),
            )?;
        }
        Ok(())
    }
}

pub(crate) fn out_of_memory() -> error::BoxAnyError {
    error::new("out_of_memory".into()).into()
}

// a candidate of a sim as its caller reads it: its stream, the caller's id for
// it, its play, whether it was challenged off, its static equity, where it
// stands, whether it is pinned, the iteration it joined at, its rollouts'
// chances to win and equities from then on (NaN where it sat one out), and the
// statistics of its rollouts: their objective, equity, that equity's parts in
// points and in leaves, chance to win, and each ply's; and the random arm's
// chances to win and equities, if any; and its value over every rack the
// opponent can hold, if valued so
pub struct OpenCandidate<'c> {
    pub stream_id: u64,
    pub id: Option<u32>,
    pub play: &'c movegen::Play,
    pub challenged_off: bool,
    pub static_equity: f64,
    pub state: sim::SimState,
    pub pinned: bool,
    pub first_iter: u64,
    pub wins: &'c [f64],
    pub equities: &'c [f64],
    pub objective: &'c stats::Stats,
    pub equity: &'c stats::Stats,
    pub spread: &'c stats::Stats,
    pub leaves: &'c stats::Stats,
    pub win: &'c stats::Stats,
    pub plies: &'c [sim::SimPly],
    pub(crate) moves: &'c [sim::PlyMoves],
    pub random_wins: &'c [f64],
    pub random_equities: &'c [f64],
    pub exact: Option<&'c simmer::ExactRow>,
}

// whether an error is a sim's running out of memory
#[inline]
pub fn is_out_of_memory(e: &error::BoxAnyError) -> bool {
    e.is::<endgame::Refused>() || e.to_string() == "out_of_memory"
}

// take in rows of iterations for the candidates, by iteration and then by
// candidate, each candidate's in iteration order (combining variances is not
// associative in floating point), within the memory limit; when observing,
// offsets is where each row's plies start
#[inline(always)]
fn take_rows<const OBSERVE: bool>(
    candidates: &mut [Candidate],
    rows: &SimRows,
    (iterations, dim, rack_size, to_win): (usize, &matrix::Dim, usize, bool),
    (turn, num_players): (usize, usize),
    memory: Option<&endgame::MemoryLimit>,
    offsets: &mut Vec<usize>,
) -> error::Returns<()> {
    let num_candidates = candidates.len();
    let size = iterations * num_candidates;
    let random = !rows.random_equity.is_empty();
    if !candidates.iter_mut().all(|candidate| {
        endgame::room_in(memory, &mut candidate.objectives, iterations).is_ok()
            && (!OBSERVE
                || (endgame::room_in(memory, &mut candidate.wins, iterations).is_ok()
                    && endgame::room_in(memory, &mut candidate.equities, iterations).is_ok()))
            && (!random
                || (endgame::room_in(memory, &mut candidate.random_wins, iterations).is_ok()
                    && endgame::room_in(memory, &mut candidate.random_equities, iterations)
                        .is_ok()))
    }) {
        return Err(out_of_memory());
    }
    if OBSERVE {
        offsets.clear();
        if endgame::room_in(memory, offsets, size).is_err() {
            return Err(out_of_memory());
        }
        let mut at = 0;
        for &num_plies in &rows.num_plies[..size] {
            offsets.push(at);
            at += num_plies;
        }
        let most = rows.num_plies[..size].iter().copied().max().unwrap_or(0);
        if !(candidates.iter_mut()).all(|candidate| {
            let more = most.saturating_sub(candidate.plies.len());
            endgame::room_in(memory, &mut candidate.plies, more).is_ok()
        }) {
            return Err(out_of_memory());
        }
    }
    for (candidate_index, candidate) in candidates.iter_mut().enumerate() {
        for k in (candidate_index..size).step_by(num_candidates) {
            candidate.stats.update(rows.objective[k]);
            candidate.objectives.push(rows.objective[k]);
            if OBSERVE || to_win {
                candidate.equity_stats.update(rows.equity[k]);
            }
            if OBSERVE {
                candidate.win_rate_stats.update(rows.win_rate[k]);
                candidate.wins.push(rows.win_rate[k]);
                candidate.equities.push(rows.equity[k]);
                if random {
                    candidate.random_wins.push(rows.random_win_rate[k]);
                    candidate.random_equities.push(rows.random_equity[k]);
                }
                candidate.take_plies(
                    (rows.points[k], rows.leaves[k]),
                    &rows.plies[offsets[k]..offsets[k] + rows.num_plies[k]],
                    rack_size,
                    (turn, num_players),
                );
                if !rows.moves.is_empty() {
                    let moves = &rows.moves[offsets[k]..offsets[k] + rows.num_plies[k]];
                    candidate.take_moves(moves, (dim, rack_size), memory);
                }
            }
        }
    }
    Ok(())
}

// how a chance to win has its game
enum Outcome {
    Won,
    Lost,
    Open,
}

// a chance to win within decided of 1 has its game won, within it of 0 lost
#[inline(always)]
fn outcome(win: f64, decided: f64) -> Outcome {
    if win >= 1.0 - decided {
        Outcome::Won
    } else if win <= decided {
        Outcome::Lost
    } else {
        Outcome::Open
    }
}

// the candidate a page sorting by the chance to win lists first, of those
// rolled out: if any game is won, the won one of the highest equity; if every
// game is lost, the one of the highest equity; else the one of the highest
// chance to win; none if none was rolled out
#[inline(always)]
fn leader(candidates: &[Candidate], decided: f64) -> Option<usize> {
    let all = || (candidates.iter().enumerate()).filter(|(_, c)| rolled_out(c));
    let by_equity = |(_, a): &(usize, &Candidate), (_, b): &(usize, &Candidate)| {
        a.equity_stats.mean().total_cmp(&b.equity_stats.mean())
    };
    let won = |(_, c): &(usize, &Candidate)| {
        matches!(outcome(c.win_rate_stats.mean(), decided), Outcome::Won)
    };
    let led = if all().any(|c| won(&c)) {
        all().filter(won).max_by(by_equity)
    } else if all().all(|(_, c)| matches!(outcome(c.win_rate_stats.mean(), decided), Outcome::Lost))
    {
        all().max_by(by_equity)
    } else {
        all().max_by(|(_, a), (_, b)| (a.win_rate_stats.mean()).total_cmp(&b.win_rate_stats.mean()))
    };
    led.map(|(at, _)| at)
}

// whether a candidate is compared with the leader by equity: when both games
// are won, or both lost, the chance to win cannot tell them apart
#[inline(always)]
fn by_equity(win: f64, lead_win: f64, decided: f64) -> bool {
    matches!(
        (outcome(win, decided), outcome(lead_win, decided)),
        (Outcome::Won, Outcome::Won) | (Outcome::Lost, Outcome::Lost)
    )
}

// at a look, the caller's pruning: each candidate behind the leader on the
// iterations both ran retired, behind by the chance to win, or, where the
// chance to win cannot tell them apart, by equity, by z standard errors split
// over the candidates; the rest kept in their order; behind, the scratch
#[inline(always)]
fn pruning_look(
    candidates: &mut Vec<Candidate>,
    retired: &mut Vec<Candidate>,
    pruning: &sim::Pruning,
    behind: &mut Vec<bool>,
) {
    let decided = pruning.decided;
    let Some(lead) = leader(candidates, decided) else {
        return;
    };
    let z = z_among(pruning.z, candidates.len());
    let lead = &candidates[lead];
    behind.clear();
    behind.extend(candidates.iter().map(|c| {
        let (mine, leads) =
            if by_equity(c.win_rate_stats.mean(), lead.win_rate_stats.mean(), decided) {
                (&c.equities, &lead.equities)
            } else {
                (&c.wins, &lead.wins)
            };
        !c.pinned && behind_paired(mine, c.first_iter, leads, lead.first_iter, z)
    }));
    let mut flags = behind.iter();
    retired.extend(candidates.extract_if(.., |_| flags.next().is_some_and(|&b| b)));
}

// how a run prunes at its looks: as a decision's budget says, as the caller's
// pruning says, or not at all
pub enum Prune<'p> {
    Budget,
    Every(&'p sim::Pruning),
    Certain(f64), // the chance taken of retiring the best candidate
    Off,
}

// how a run looks at its candidates: every cadence iterations, pruning as it
// says, running on while at least least of them are in
struct Looks<'p> {
    prune: Prune<'p>,
    cadence: u64,
    least: usize,
}

// a decision's looks: every PRUNE_CADENCE iterations by its budget, until one
// candidate is left
const BUDGET_LOOKS: Looks<'static> = Looks {
    prune: Prune::Budget,
    cadence: PRUNE_CADENCE,
    least: 2,
};

// at a look with no budget, at iterations: each candidate behind the leader
// retired where the stitched boundary holds at every look at once, the chance
// of ever retiring the best behind another split over the others
#[inline(always)]
fn stitched_look(
    candidates: &mut Vec<Candidate>,
    retired: &mut Vec<Candidate>,
    (at, best_retired): (u64, f64),
) {
    let others = candidates.len().saturating_sub(1).max(1) as f64;
    retire_paired(candidates, retired, stitched_z(at, best_retired / others));
}

// at a look at iterations, as looks says, by the budget if any, to win if
// asked
#[inline(always)]
fn look_at(
    looks: &Looks<'_>,
    (candidates, retired, behind): (&mut Vec<Candidate>, &mut Vec<Candidate>, &mut Vec<bool>),
    (budget, to_win): (Option<u64>, bool),
    at: u64,
) {
    if !at.is_multiple_of(looks.cadence) {
        return;
    }
    match looks.prune {
        Prune::Budget => match budget {
            Some(budget) => budget_look((candidates, retired), (budget, to_win), at),
            None => stitched_look(candidates, retired, (at, BEST_RETIRED)),
        },
        Prune::Certain(doubt) => stitched_look(candidates, retired, (at, doubt)),
        Prune::Every(pruning) => pruning_look(candidates, retired, pruning, behind),
        Prune::Off => {}
    }
}

// a sim its caller begins: the plies each rollout plays after its candidate
// (none: every ply to the game's end), whether every player but the mover's
// passes in them, the leaves the opponent may hold (listed with their weights,
// and packed, each in place of any listed for its player), and which part of
// how many the sim is (its iterations part + 1, part + 1 + parts, and so on of
// one sim's)
pub struct Opening<'o, N: kwg::Node> {
    pub plies: Option<usize>,
    pub opponents_pass: bool,
    pub kept_leaves: &'o [(Vec<u8>, f64)],
    pub packed: &'o [simmer::KeptLeaves],
    pub part: u64,
    pub parts: std::num::NonZeroU64,
    pub stratified: bool,
    pub theirs: Option<&'o std::sync::Arc<kwg::Kwg<N>>>,
    pub pruned: bool,
    pub random: bool,
}

// at a look, budget the decision's, at iterations: each candidate behind the
// leader beyond the budget's doubt retired, then the field cut to what the
// looks left can tell apart
#[inline(always)]
fn budget_look(
    (candidates, retired): (&mut Vec<Candidate>, &mut Vec<Candidate>),
    (budget, to_win): (u64, bool),
    at: u64,
) {
    const Z: f64 = 1.96; // 95% confidence interval
    let z = paired_z_among(budget, candidates.len());
    retire_paired(candidates, retired, z);
    let prune_periods_remaining = budget.saturating_sub(at) / PRUNE_CADENCE;
    let allowed = 1 + 2 * prune_periods_remaining as usize;
    if to_win {
        limit_surviving_to_win(candidates, retired, Z, allowed);
    } else {
        limit_surviving_candidates(candidates, retired, Z, allowed);
    }
}

// what a sim's caller does at a look (Simmer::resume_looking): given the
// iterations done so far of those asked for and the candidates still in, the
// time it held the run, which a turn's clock does not count
pub type Look<'l> = dyn FnMut(u64, usize) -> error::Returns<std::time::Duration> + 'l;

// how a sim runs but for its budget and plies, as SimmerParams says
pub struct OpenRun<'a> {
    pub sim_threads: usize,
    pub win_pct_table: Option<std::sync::Arc<win_pct::WinPctTable>>,
    pub quiet: bool,
    pub memory: Option<endgame::MemoryLimit>,
    pub positional: Option<PositionalTerm>,
    pub dynamic_root: Option<klv::DynamicLeavesRef<'a>>,
    pub turn_time: Option<std::time::Duration>,
    pub endgame_search: Option<simmer::EndgameSearch>,
    pub emptying_search: Option<simmer::EmptyingSearch>,
    pub exact_emptying: bool,
    pub exact_split: usize,
    pub to_win: bool,
    pub infer_leaves: Option<&'a infer::InferLeaves>, // none: its own
    pub fresh: Option<u64>,
    pub keeps_moves: bool, // counts what the rollouts play
}

pub struct SimmerParams<'a> {
    pub num_sim_iters: u64,
    pub num_sim_plies: usize,
    pub sim_threads: usize,
    pub win_pct_table: Option<&'a std::sync::Arc<win_pct::WinPctTable>>,
    pub quiet: bool,                          // no progress lines
    pub memory: Option<endgame::MemoryLimit>, // what the program stays within
    pub positional: Option<PositionalTerm>,   // weighs the field and rollouts
    pub dynamic_root: Option<klv::DynamicLeavesRef<'a>>,
    pub turn_time: Option<std::time::Duration>,
    pub endgame_search: Option<simmer::EndgameSearch>,
    pub emptying_search: Option<simmer::EmptyingSearch>,
    pub exact_emptying: bool, // simmer::RolloutPolicy's
    pub exact_split: usize,   // the same's
    pub to_win: bool,         // wins first, then the spread
    pub infer_leaves: Option<&'a infer::InferLeaves>, // none: its own
    pub fresh: Option<u64>,   // none: every iteration decides the pick
}

impl<'a, N: kwg::Node, L: kwg::Node, const OBSERVE: bool> Simmer<'a, N, L, OBSERVE> {
    pub fn new(
        game_config: &std::sync::Arc<game_config::GameConfig>,
        vocab: &movegen::Vocab<N>,
        klv: &std::sync::Arc<klv::Klv<L>>,
        params: SimmerParams<'a>,
    ) -> error::Returns<Self> {
        Ok(Self::with_rng(
            game_config,
            vocab,
            klv,
            params,
            simmer::DefaultRng::try_from_rng(&mut rand::rngs::SysRng)?,
        ))
    }
}

impl<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const OBSERVE: bool,
    R: rand::Rng + SeedableRng + simmer::CopyState,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
> Simmer<'a, N, L, OBSERVE, R, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    pub fn with_rng(
        game_config: &std::sync::Arc<game_config::GameConfig>,
        vocab: &movegen::Vocab<N>,
        klv: &std::sync::Arc<klv::Klv<L>>,
        params: SimmerParams<'a>,
        rng: R,
    ) -> Self {
        let SimmerParams {
            num_sim_iters,
            num_sim_plies,
            sim_threads,
            win_pct_table,
            quiet,
            memory,
            positional,
            dynamic_root,
            turn_time,
            endgame_search,
            emptying_search,
            exact_emptying,
            exact_split,
            to_win,
            infer_leaves,
            fresh,
        } = params;
        let run = OpenRun {
            sim_threads,
            win_pct_table: win_pct_table.cloned(),
            quiet,
            memory,
            positional,
            dynamic_root,
            turn_time,
            endgame_search,
            emptying_search,
            exact_emptying,
            exact_split,
            to_win,
            infer_leaves,
            fresh,
            keeps_moves: false,
        };
        Self::made(
            (game_config, vocab, klv),
            (Some(num_sim_iters), Some(num_sim_plies)),
            run,
            rng,
            M::new_in(game_config),
        )
    }

    // a sim its caller begins (begin_open) and runs (run_open), with no
    // budget, run as given
    pub fn open(
        game_config: &std::sync::Arc<game_config::GameConfig>,
        vocab: &movegen::Vocab<N>,
        klv: &std::sync::Arc<klv::Klv<L>>,
        run: OpenRun<'a>,
        rng: R,
        generator: M,
    ) -> Self {
        Self::made((game_config, vocab, klv), (None, None), run, rng, generator)
    }

    #[inline]
    fn made(
        (game_config, vocab, klv): (
            &std::sync::Arc<game_config::GameConfig>,
            &movegen::Vocab<N>,
            &std::sync::Arc<klv::Klv<L>>,
        ),
        (num_sim_iters, num_sim_plies): (Option<u64>, Option<usize>),
        params: OpenRun<'a>,
        mut rng: R,
        generator: M,
    ) -> Self {
        let decision_seed = rng.next_u64();
        let mut made = Self {
            game_config: game_config.clone(),
            #[cfg(not(target_family = "wasm"))]
            kwg: vocab.shared_words().clone(),
            graphs: vocab.clone(),
            klv: klv.clone(),
            candidates: Vec::new(),
            simmer: simmer::Simmer::with_rng_and_generator(
                game_config,
                rng,
                generator,
                simmer::RolloutPolicy {
                    positional: params.positional.as_ref().map(PositionalTerm::copied),
                    endgame_search: params.endgame_search,
                    emptying_search: params.emptying_search,
                    exact_emptying: params.exact_emptying,
                    exact_split: params.exact_split,
                },
            ),
            num_sim_iters,
            num_sim_plies,
            retired: Vec::new(),
            spare_objectives: Vec::new(),
            iters_done: 0,
            next_stream_id: 0,
            win_pct_table: params.win_pct_table,
            #[cfg(not(target_family = "wasm"))]
            sim_threads: params.sim_threads,
            decision_seed,
            dynamic_root: params.dynamic_root,
            positional: params.positional,
            positional_buffers: (Vec::new(), Vec::new()),
            turn_time: params.turn_time,
            turn_clock: None,
            first_stats: Vec::new(),
            timed_decisions: 0,
            decisions_without_rollouts: 0,
            prepared_pristine: game_state::GameState::new(game_config),
            quiet: params.quiet,
            decision_t0: None,
            ticked: 0,
            infer: None,
            infer_leaves: params.infer_leaves,
            fresh: params.fresh,
            inferred: std::sync::Arc::default(),
            exchanged: None,
            rollout_klv: std::sync::Arc::clone(klv),
            late_graph: None,
            late_board: Box::default(),
            memory: params.memory,
            pause: None,
            late_prune: LatePrune {
                generator: None,
                words: Vec::new(),
                builder: Default::default(),
                spare: None,
                spare_tables: None,
                spare_kad: None,
                arm_scratch: Default::default(),
            },
            #[cfg(not(target_family = "wasm"))]
            thread_kept: Vec::new(),
            spare_plays: Vec::new(),
            serial_rows: SimRows::new(),
            ply_offsets: Vec::new(),
            part: 0,
            parts: 1,
            open: false,
            stratified: true,
            their_kwg: None,
            theirs: None,
            random: None,
            midway: None,
            lean: false,
            behind: Vec::new(),
            spare_state: game_state::GameState::new(game_config),
            spare_packed: Vec::new(),
            to_win: params.to_win,
            reply_tiles: Vec::new(),
            reply_racks: 0,
        };
        if params.keeps_moves {
            made.simmer.keep_moves();
        }
        made
    }

    // the players its simmer deals leaves to
    #[cfg(test)]
    pub(crate) fn holders(&self) -> Vec<u8> {
        (self.simmer.kept_leaves().iter())
            .map(|kept| kept.player)
            .collect()
    }

    #[inline]
    pub fn set_rollout_klv(&mut self, klv: std::sync::Arc<klv::Klv<L>>) {
        self.rollout_klv = klv;
        // each thread rolls out on the leaves it began with, so the threads
        // begin again, on these
        #[cfg(not(target_family = "wasm"))]
        self.thread_kept.clear();
    }

    #[inline(always)]
    fn turn_time_up(&self) -> bool {
        self.turn_clock
            .is_some_and(|(began, time)| began.elapsed() >= time)
    }

    // the decisions it took under a time budget, and how many of them it took
    // with no rollout done: its best root move, played for want of time
    pub fn timed_decisions(&self) -> (u64, u64) {
        (self.timed_decisions, self.decisions_without_rollouts)
    }

    #[inline(always)]
    pub fn reseed(&mut self, seed: u64) {
        self.simmer.reseed(seed);

        self.decision_seed = seed;
    }

    // the threads its next parallel step runs on
    #[cfg(not(target_family = "wasm"))]
    pub fn use_threads(&mut self, threads: usize) {
        self.sim_threads = threads;
    }

    // reseeded as a seed typed says: a Short one as reseed does; a Long one
    // seeds the generator whole, and the decisions (each rollout's draws
    // reseeded from 64 bits) by its words mixed (Seed::mix64)
    pub fn reseed_by(&mut self, seed: &crate::streams::Seed<R>) {
        match seed {
            crate::streams::Seed::Short(seed) => self.reseed(*seed),
            crate::streams::Seed::Long(_) => {
                self.simmer.reseed_rng(seed.rng());
                self.decision_seed = seed.mix64();
            }
        }
    }

    // the last decision's candidates, those in, and those retired, gone; one a
    // play in their place, each with the memory of a gone one's objectives
    #[inline(always)]
    fn take_candidates(&mut self, num_plays: usize) -> Vec<Candidate> {
        let mut candidates = std::mem::take(&mut self.candidates);
        for candidate in candidates.drain(..).chain(self.retired.drain(..)) {
            let mut objectives = candidate.objectives;
            objectives.clear();
            self.spare_objectives.push(objectives);
        }
        candidates.reserve(num_plays);
        for idx in 0..num_plays {
            candidates.push(Candidate::fresh(
                idx,
                idx as u64,
                1,
                self.spare_objectives.pop().unwrap_or_default(),
            ));
        }
        candidates
    }

    #[inline]
    pub fn leader_summary(&self) -> Option<(usize, f64, f64)> {
        let leader = self.candidates.get(leading(&self.candidates))?;
        Some((leader.play_index, leader.stats.mean(), leader.stats.count()))
    }

    #[inline]
    pub fn leaderboard(&self, top_n: usize) -> Vec<(usize, f64, f64, f64)> {
        self.leaderboard_in(top_n, &mut Vec::new()).collect()
    }

    // leaderboard's rows, ranked in order, whose memory a caller asking again
    // keeps
    #[inline]
    pub fn leaderboard_in<'b>(
        &'b self,
        top_n: usize,
        order: &'b mut Vec<usize>,
    ) -> impl Iterator<Item = (usize, f64, f64, f64)> + 'b {
        let candidate = |i: usize| match self.candidates.get(i) {
            Some(candidate) => candidate,
            None => &self.retired[i - self.candidates.len()],
        };
        order.clear();
        order.extend(0..self.candidates.len() + self.retired.len());
        order.sort_unstable_by(|&a, &b| best_first((a, candidate(a)), (b, candidate(b))));
        order.iter().take(top_n).map(move |&i| {
            let c = candidate(i);
            (
                c.play_index,
                c.stats.mean(),
                c.equity_stats.mean(),
                c.win_rate_stats.mean(),
            )
        })
    }

    #[inline]
    pub(crate) fn room_for_plays(&mut self, more: usize) -> bool {
        self.candidates.try_reserve(more).is_ok()
    }

    #[inline]
    pub fn add_play(&mut self, play_index: usize) -> u64 {
        let stream_id = self.next_stream_id;
        self.next_stream_id += 1;
        self.candidates.push(Candidate::fresh(
            play_index,
            stream_id,
            self.iters_done + 1,
            self.spare_objectives.pop().unwrap_or_default(),
        ));
        stream_id
    }

    // add_play's for a play challenged off the board: rolled out as one, it
    // scores nothing and its tiles go back on the rack
    // (simmer::Simmer::simulate_challenged_off)
    #[inline]
    pub fn add_challenged_off_play(&mut self, play_index: usize) -> u64 {
        let stream_id = self.add_play(play_index);
        if let Some(candidate) = self.candidates.last_mut() {
            candidate.challenged_off = true;
        }
        stream_id
    }

    // the candidate of a stream, in or out, and whether it is in
    #[inline(always)]
    fn stream_mut(&mut self, stream_id: u64) -> Option<(&mut Candidate, bool)> {
        let at = self
            .candidates
            .iter()
            .position(|c| c.stream_id == stream_id);
        match at {
            Some(at) => Some((&mut self.candidates[at], true)),
            None => (self.retired.iter_mut())
                .find(|c| c.stream_id == stream_id)
                .map(|c| (c, false)),
        }
    }

    // keep the candidate in this stream in the sim whatever its results, until
    // it is dropped; false for a stream not in the sim, in or out
    #[inline]
    pub fn pin_stream(&mut self, stream_id: u64) -> bool {
        match self.stream_mut(stream_id) {
            Some((candidate, _)) => {
                candidate.pinned = true;
                true
            }
            None => false,
        }
    }

    // for each candidate, best mean first, its play index with its objective
    // less the one's in this stream on the iterations both were rolled out;
    // none for a stream not in the sim
    #[inline]
    pub fn against(&self, stream_id: u64) -> Option<Vec<(usize, stats::Stats)>> {
        let other = (self.candidates.iter().chain(&self.retired))
            .find(|candidate| candidate.stream_id == stream_id)?;
        let mut all = (self.candidates.iter().chain(&self.retired))
            .enumerate()
            .collect::<Vec<_>>();
        all.sort_unstable_by(|&a, &b| best_first(a, b));
        Some(
            (all.into_iter())
                .map(|(_, candidate)| {
                    (
                        candidate.play_index,
                        paired_difference(
                            &candidate.objectives,
                            candidate.first_iter,
                            &other.objectives,
                            other.first_iter,
                        ),
                    )
                })
                .collect(),
        )
    }

    #[inline]
    pub fn retire_stream(&mut self, stream_id: u64) -> bool {
        if let Some(pos) = self
            .candidates
            .iter()
            .position(|candidate| candidate.stream_id == stream_id)
        {
            let mut candidate = self.candidates.remove(pos);
            candidate.pinned = false;
            self.retired.push(candidate);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn readmit_with_history(&mut self, stream_id: u64) -> bool {
        if let Some(pos) = self.retired.iter().position(|c| c.stream_id == stream_id) {
            let mut candidate = self.retired.swap_remove(pos);
            candidate.sit_out::<OBSERVE>(self.iters_done, self.random.is_some());
            self.candidates.push(candidate);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn retired_stream_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.retired.iter().map(|c| c.stream_id)
    }

    // the candidates the decision began with, in play or out
    #[inline(always)]
    pub fn num_begun(&self) -> usize {
        self.next_stream_id as usize
    }

    #[inline(always)]
    pub fn active_stream_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.candidates.iter().map(|c| c.stream_id)
    }

    #[inline]
    pub fn stream_count(&self, stream_id: u64) -> Option<f64> {
        self.candidates
            .iter()
            .chain(self.retired.iter())
            .find(|c| c.stream_id == stream_id)
            .map(|c| c.stats.count())
    }

    #[inline(always)]
    pub fn best_so_far(&self) -> Option<usize> {
        top_candidate_play_index_by_mean(&self.candidates)
    }

    // how many iterations to run up to the next look, so that running in such
    // steps gives the threads whole blocks
    #[inline(always)]
    pub fn iters_to_next_look(&self) -> u64 {
        PRUNE_CADENCE - self.iters_done % PRUNE_CADENCE
    }

    // for a decision bounded by time, plan the budget again from the rollouts
    // left: the candidates still in are rolled out to the next look, and after
    // it the survivor cap (one more than twice the looks left) shrinks the
    // field, so the budget is as many looks as the rollouts left can pay for
    // with each look's field at its cap. Planned again before each step, a
    // decision with slow rollouts prunes harder at its next look, and a fast
    // one runs on for its time.
    #[inline]
    pub fn plan_rollouts(&mut self, rollouts_left: f64) -> error::Returns<()> {
        let in_play = self.candidates.len() as f64;
        if in_play < 2.0 {
            return Ok(());
        }
        let next_look = (self.iters_done / PRUNE_CADENCE + 1) * PRUNE_CADENCE;
        let mut left = rollouts_left.max(0.0) - (next_look - self.iters_done) as f64 * in_play;
        let mut looks = 0u64;
        loop {
            // the field after one more look: its cap, or all the candidates
            // still in
            let field = in_play.min((3 + 2 * looks) as f64);
            let cost = PRUNE_CADENCE as f64 * field;
            if field == in_play {
                let complete_looks = left.max(0.0) / cost;
                if !(0.0..2.0f64.powi(u64::BITS as i32)).contains(&complete_looks) {
                    crate::return_error!(format!(
                        "rollout budget is out of range: {rollouts_left}"
                    ));
                }
                looks = looks.saturating_add(complete_looks as u64);
                break;
            }
            if cost > left {
                break;
            }
            left -= cost;
            looks += 1;
        }
        self.num_sim_iters = Some(next_look.saturating_add(PRUNE_CADENCE.saturating_mul(looks)));
        Ok(())
    }
}

// a line a second while a decision runs, when it began with a clock: its
// seconds, its iteration of the budget, and the candidates still in it
#[inline(always)]
fn tick(
    decision_t0: Option<std::time::Instant>,
    ticked: &mut u64,
    sim_iter: u64,
    budget: Option<u64>,
    num_candidates: usize,
) {
    if let Some(t0) = decision_t0 {
        let secs = t0.elapsed().as_secs();
        if secs > *ticked {
            *ticked = secs;
            let mut out = std::io::stdout();
            match budget {
                Some(budget) => writeln!(
                    out,
                    "After {secs} {}, doing iteration {sim_iter} of {budget} with {num_candidates} {}",
                    crate::text::plural(&secs, "second", "seconds"),
                    crate::text::plural(&num_candidates, "candidate", "candidates")
                ),
                None => writeln!(
                    out,
                    "After {secs} {}, doing iteration {sim_iter} with {num_candidates} {}",
                    crate::text::plural(&secs, "second", "seconds"),
                    crate::text::plural(&num_candidates, "candidate", "candidates")
                ),
            }
            .ok();
        }
    }
}

// whether a candidate was rolled out at all: one that was not has no mean, so
// it is never ranked against one that was
#[inline(always)]
fn rolled_out(candidate: &Candidate) -> bool {
    candidate.stats.count() > 0.0
}

// the place of the candidate with the highest mean of those rolled out, or of
// the first if none was
#[inline(always)]
fn leading(candidates: &[Candidate]) -> usize {
    (candidates.iter().enumerate())
        .filter(|(_, candidate)| rolled_out(candidate))
        .max_by(|(_, a), (_, b)| a.stats.mean().total_cmp(&b.stats.mean()))
        .map_or(0, |(at, _)| at)
}

// two candidates, each with its place, best mean first: one not rolled out
// after every one that was, those in the order of their places
#[inline(always)]
fn best_first(
    (a_at, a): (usize, &Candidate),
    (b_at, b): (usize, &Candidate),
) -> std::cmp::Ordering {
    match (rolled_out(a), rolled_out(b)) {
        (true, true) => b.stats.mean().total_cmp(&a.stats.mean()),
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (false, false) => a_at.cmp(&b_at),
    }
}

#[inline(always)]
fn top_candidate_play_index_by_mean(candidates: &[Candidate]) -> Option<usize> {
    (candidates.get(leading(candidates))).map(|candidate| candidate.play_index)
}

// the play of the best mean spread, then the first, of those rolled out and
// not retired by the chance to win; else the first's
#[inline(always)]
fn top_candidate_play_index_to_win(candidates: &[Candidate]) -> Option<usize> {
    let ahead = |a: &Candidate, b: &Candidate| {
        (a.equity_stats.mean().total_cmp(&b.equity_stats.mean())).is_gt()
    };
    (candidates.iter().filter(|c| rolled_out(c)))
        .reduce(|top, c| if ahead(c, top) { c } else { top })
        .or(candidates.first())
        .map(|candidate| candidate.play_index)
}

#[inline(always)]
fn tiles_placed(play: &movegen::Play) -> usize {
    match play {
        movegen::Play::Exchange { .. } => 0,
        movegen::Play::Place { word, .. } => word.iter().filter(|&&tile| tile != 0).count(),
    }
}

#[inline(always)]
fn play_score(play: &movegen::Play) -> i64 {
    match play {
        movegen::Play::Exchange { .. } => 0,
        movegen::Play::Place { score, .. } => i64::from(score.raw()),
    }
}

// twice a rack's tile scores, as equity: what the other side gains when the
// side holding the rack is gone out on
#[inline(always)]
fn twice(game_config: &game_config::GameConfig, rack: &[u8]) -> i64 {
    2 * i64::from(equity::SCALE) * i64::from(game_config.alphabet().rack_score(rack).raw())
}

// what a player loses, as equity, by keeping to the end a rack that is worth
// left_twice (twice's)
#[inline(always)]
fn stuck_with<S: play_scorer::Scores>(left_twice: i64) -> i64 {
    let scale = i64::from(equity::SCALE);
    scale * i64::from(S::kept_penalty((left_twice / (2 * scale)) as i32))
}

// the tiles a play takes from its rack, a blank as 0, sorted
#[inline(always)]
fn used_tiles<S: play_scorer::Scores>(play: &movegen::Play, out: &mut Vec<u8>) {
    out.clear();
    match play {
        movegen::Play::Exchange { tiles } => out.extend_from_slice(tiles),
        movegen::Play::Place { word, .. } => out.extend(
            word.iter()
                .filter_map(|&tile| (tile != 0).then_some(S::held_tile(tile))),
        ),
    }
    out.sort_unstable();
}

// a sorted rack less the sorted tiles used from it, sorted
#[inline(always)]
fn rack_less(rack: &[u8], used: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut j = 0;
    for &tile in rack {
        if j < used.len() && used[j] == tile {
            j += 1;
        } else {
            out.push(tile);
        }
    }
}

// every move at least as good as the lesser of window below the best and the
// least-th best (with no window, or fewer moves than least, every move), best
// first by equity with the positional term when there is one: the best least
// plus one, and two at the fewest, then twice as many each time, until fewer
// come than were asked for or the last of them, with the most the term can
// add, falls below that
#[inline]
fn gen_within<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    filtered_movegen: &mut move_filter::GenMoves<'_>,
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (rack, num_exchanges): (&[u8], i16),
    (window, least): (Option<i32>, usize),
    mut positional: Option<(&PositionalTerm, TermBuffers<'_>)>,
) -> error::Returns<()> {
    let game_config = board_snapshot.game_config;
    let board_tiles = board_snapshot.board_tiles;
    let mut asked = window.map_or(usize::MAX, |_| least.saturating_add(1).max(2));
    // the most the term adds to a move's equity: each premium square at its
    // best value, less the board's own
    let mut gain = None;
    loop {
        move_generator.gen_by(
            filtered_movegen,
            &movegen::GenMovesParams {
                board_snapshot,
                rack,
                max_gen: asked,
                num_exchanges_by_this_player: num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            },
        )?;
        let plays = move_generator.plays();
        let got = plays.len();
        let last = plays.last().map_or(0, |m| i64::from(m.equity.raw()));
        if let Some((term, (after, reach))) = &mut positional {
            term.add_to_plays(
                game_config,
                board_tiles,
                move_generator.plays_mut(),
                (&mut **after, &mut **reach),
            )?;
        }
        let Some(window) = window.filter(|_| got == asked) else {
            return Ok(());
        };
        let gain = *gain.get_or_insert_with(|| {
            positional.as_mut().map_or(0, |(term, (_, reach))| {
                term.most(game_config) - term.value_of(game_config, board_tiles, reach)
            })
        });
        let plays = move_generator.plays();
        let best = i64::from(plays[0].equity.raw());
        let floor = least
            .checked_sub(1)
            .map_or(i64::MAX, |at| i64::from(plays[at].equity.raw()))
            .min(best - i64::from(window));
        if last + gain < floor {
            return Ok(());
        }
        asked = asked.saturating_mul(2);
    }
}

// every move within window of the best and at least the best least moves, with
// every move tied with the last of them, best first, unfiltered and with no
// positional term (with least 0, the moves deft's lane pick weighs)
#[inline]
pub fn gen_deft_window<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    move_generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    (rack, num_exchanges): (&[u8], i16),
    (window, least): (i32, usize),
) -> error::Returns<()> {
    gen_within(
        &mut move_filter::GenMoves::Unfiltered,
        move_generator,
        board_snapshot,
        (rack, num_exchanges),
        (Some(window), least),
        None,
    )?;
    let plays = move_generator.plays_mut();
    let lowest = i64::from(plays[0].equity.raw()) - i64::from(window);
    let floor = match least.checked_sub(1) {
        None => lowest,
        Some(at) => (plays.get(at)).map_or(i64::MIN, |m| i64::from(m.equity.raw()).min(lowest)),
    };
    let kept = (plays.iter())
        .take_while(|m| i64::from(m.equity.raw()) >= floor)
        .count();
    plays.truncate(kept);
    Ok(())
}

// of plays, best first, every one within window of the best: the one leaving
// the board the fewest bingo lanes, the earlier on a tie; each board after one
// made in after
#[inline]
fn lane_pick(
    game_config: &game_config::GameConfig,
    board_tiles: &[u8],
    plays: &[movegen::ValuedMove],
    window: i32,
    after: &mut Vec<u8>,
) -> usize {
    let best = plays[0].equity.raw();
    let mut pick = (0, u32::MAX);
    for (i, m) in plays.iter().enumerate() {
        if best - m.equity.raw() > window {
            break;
        }
        glance::board_after(game_config, board_tiles, &m.play, after);
        let lanes = glance::glance_at(game_config, after).bingo_lanes;
        if lanes < pick.1 {
            pick = (i, lanes);
        }
    }
    pick.0
}

// with the bag empty and two players, the first of plays that goes out and
// wins
#[inline]
fn winning_out(
    game_config: &game_config::GameConfig,
    game_state: &game_state::GameState,
    plays: &[movegen::ValuedMove],
) -> Option<usize> {
    if !game_state.bag.is_empty() || game_state.players.len() != 2 {
        return None;
    }
    let mover = game_state.turn as usize;
    let rack_len = game_state.players[mover].rack.len();
    let other = &game_state.players[1 - mover];
    let ending = i64::from(game_state.players[mover].score.raw()) + twice(game_config, &other.rack);
    plays.iter().position(|m| {
        matches!(m.play, movegen::Play::Place { .. })
            && tiles_placed(&m.play) == rack_len
            && ending + play_score(&m.play) > i64::from(other.score.raw())
    })
}

// with two to a rack's worth of tiles in the bag, when the play at fewest does
// not leave exactly one tile in the bag, the first of plays within
// DEFT_ONE_WINDOW of the best that does
#[inline]
fn one_in_the_bag(
    game_config: &game_config::GameConfig,
    game_state: &game_state::GameState,
    plays: &[movegen::ValuedMove],
    fewest: usize,
) -> Option<usize> {
    let bag = game_state.bag.len();
    if !(2..=game_config.rack_size() as usize).contains(&bag) {
        return None;
    }
    let leaves_one = |m: &movegen::ValuedMove| tiles_placed(&m.play) + 1 == bag;
    if leaves_one(&plays[fewest]) {
        return None;
    }
    let best = plays[0].equity.raw();
    plays
        .iter()
        .take_while(|m| best - m.equity.raw() <= DEFT_ONE_WINDOW)
        .position(leaves_one)
}

// the board after a play, and the rack the play leaves; false when the rack
// cannot make the play
#[inline]
fn after_play<S: play_scorer::Scores>(
    game_config: &game_config::GameConfig,
    board_tiles: &[u8],
    rack: &[u8],
    play: &movegen::Play,
    after: &mut Vec<u8>,
    kept: &mut Vec<u8>,
) -> bool {
    kept.clear();
    kept.extend_from_slice(rack);
    match play {
        movegen::Play::Exchange { tiles } => {
            after.clear();
            after.extend_from_slice(board_tiles);
            game_state::use_tiles(kept, tiles.iter().copied()).is_ok()
        }
        movegen::Play::Place { word, .. } => {
            glance::board_after(game_config, board_tiles, play, after);
            game_state::use_tiles(
                kept,
                word.iter()
                    .filter_map(|&tile| (tile != 0).then_some(S::held_tile(tile))),
            )
            .is_ok()
        }
    }
}

struct FootprintScratch<'a> {
    acc: &'a mut PlaySet,
    t: &'a mut PlaySet,
}

// a set of the other side's moves by their index, as bits
#[derive(Default)]
struct PlaySet(Vec<u64>);

impl PlaySet {
    // emptied, for n moves, its memory kept
    #[inline(always)]
    fn reset(&mut self, n: usize) {
        self.0.clear();
        self.0.resize(n.div_ceil(64), 0);
    }

    #[inline(always)]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }

    #[inline(always)]
    fn has(&self, i: usize) -> bool {
        (self.0[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline(always)]
    fn first(&self) -> Option<usize> {
        self.0
            .iter()
            .enumerate()
            .find(|&(_, &b)| b != 0)
            .map(|(w, &b)| w * 64 + b.trailing_zeros() as usize)
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.0.iter().all(|&b| b == 0)
    }
}

// the plays of rack on board_tiles, raw and unsorted, on the rows and columns
// in the masks only
#[inline]
fn gen_plays<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    generator: &mut M,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    board_tiles: &[u8],
    rack: &[u8],
    rows: u128,
    cols: u128,
) -> error::Returns<()> {
    let refused = generator.gen_raw_lanes::<false, N, L>(
        None,
        &movegen::BoardSnapshot::new(
            board_tiles,
            board_snapshot.game_config,
            board_snapshot.vocab,
            board_snapshot.klv,
        ),
        rack,
        (rows, cols),
        None,
    )?;
    if refused {
        return Err(endgame::Refused.into());
    }
    Ok(())
}

// the generator out in two runs, the buffers it fills, the first pass's lists
// (lent to each OutInTwo and given back), and the sets and lists its
// valuations work in, all kept from one decision to the next
pub struct Scratch<M: movegen::Moves = movegen::KurniaMoveGenerator> {
    generator: M,
    after: Vec<u8>,
    kept: Vec<u8>,
    used: Vec<u8>,
    lists: Lists,
    temps: Temps,
    reach: Vec<u8>, // the positional term's reach map
}

impl<M: movegen::Moves> Scratch<M> {
    #[inline]
    fn new(game_config: &game_config::GameConfig) -> Self {
        Self {
            generator: M::new_in(game_config),
            after: Vec::new(),
            kept: Vec::new(),
            used: Vec::new(),
            lists: Lists::default(),
            temps: Temps::default(),
            reach: Vec::new(),
        }
    }
}

// an OutInTwo's lists while none holds them, and the sorted rack its choices
// are taken from
#[derive(Default)]
struct Lists {
    replies: Vec<Reply>,
    by_score: Vec<usize>,
    fills_at: Vec<u64>,
    zone_at: Vec<u64>,
    going_out: PlaySet,
    not_out: PlaySet,
    choices: Vec<Choice>,
    tiles: Vec<u8>,
    outs: Vec<usize>,
    sorted_rack: Vec<u8>,
}

// the sets and lists a valuation works in: the replies a move changes, two
// sets of replies it walks, the sets of replies that block an out (num_sets of
// them, one after another as a set's words), each choice's own in sets once
// made, a choice's outs standing, the outs with their blocking sets, the
// values and hopes, an order, the real outs of an opener, and the outs after a
// choice by score and zone
#[derive(Default)]
struct Temps {
    changed: PlaySet,
    acc: PlaySet,
    t: PlaySet,
    sets: Vec<u64>,
    num_sets: usize,
    blocker_at: Vec<Option<usize>>,
    standing: Vec<usize>,
    outs: Vec<(i64, usize)>,
    values: Vec<i64>,
    hopes: Vec<i64>,
    order: Vec<usize>,
    real: Vec<(i64, usize)>,
    after_outs: Vec<(i64, Squares)>,
}

// a new set after the others in sets, empty, of so many words, and its place
// there
#[inline(always)]
fn next_set(sets: &mut Vec<u64>, num_sets: &mut usize, words: usize) -> usize {
    sets.resize(sets.len() + words, 0);
    *num_sets += 1;
    *num_sets - 1
}

// one of the other side's moves on the board as it is: its place among them as
// generated, its weight (its score and twice the tiles it plays), its score,
// whether it goes out, and its footprint
struct Reply {
    at: usize,
    weight: i64,
    score: i64,
    out: bool,
    footprint: Footprint,
}

// one of the mover's moves on the board as it is: the play, its score, the
// tiles it takes from the rack and the rack it keeps (each sorted, where each
// begins and ends in the OutInTwo's tiles), and its footprint
struct Choice {
    play: movegen::Play,
    score: i64,
    used: (usize, usize),
    left: (usize, usize),
    footprint: Footprint,
}

// out in two's first pass, with the bag empty and two players: every move of
// each side on the board as it is, from one generation of each rack
struct OutInTwo<'a, N: kwg::Node, L: kwg::Node> {
    board_snapshot: &'a movegen::BoardSnapshot<'a, N, L>,
    game_state: &'a game_state::GameState,
    lead: i64,
    other_twice: i64,
    replies: Vec<Reply>,  // by weight
    by_score: Vec<usize>, // the replies by score
    words: usize,         // a square's replies' words, square by square
    fills_at: Vec<u64>,
    zone_at: Vec<u64>,
    going_out: PlaySet,
    not_out: PlaySet,
    choices: Vec<Choice>,
    tiles: Vec<u8>,   // the choices' tiles taken and kept
    outs: Vec<usize>, // the choices by the tiles taken, then best first
}

impl<'a, N: kwg::Node, L: kwg::Node> OutInTwo<'a, N, L> {
    #[inline]
    fn new<M: movegen::Moves>(
        board_snapshot: &'a movegen::BoardSnapshot<'a, N, L>,
        game_state: &'a game_state::GameState,
        scratch: &mut Scratch<M>,
    ) -> error::Returns<Option<Self>> {
        if !game_state.bag.is_empty() || game_state.players.len() != 2 {
            return Ok(None);
        }
        let game_config = board_snapshot.game_config;
        let dim = game_config.board_layout().dim();
        let area = dim.rows as usize * dim.cols as usize;
        let mover = game_state.turn as usize;
        let rack = &game_state.players[mover].rack;
        let other_rack = &game_state.players[1 - mover].rack;
        let board_tiles = &game_state.board_tiles[..];
        let Scratch {
            generator,
            used,
            kept,
            lists,
            ..
        } = scratch;

        gen_plays(generator, board_snapshot, board_tiles, other_rack, !0, !0)?;
        let mut replies = std::mem::take(&mut lists.replies);
        replies.clear();
        for m in generator.plays() {
            if !matches!(m.play, movegen::Play::Place { .. }) {
                continue;
            }
            used_tiles::<M::Scorer>(&m.play, used);
            let score = play_score(&m.play);
            replies.push(Reply {
                at: replies.len(),
                weight: score + twice(game_config, used),
                score,
                out: used.len() == other_rack.len(),
                footprint: footprint_on_board(dim, board_tiles, &m.play),
            });
        }
        // by weight, highest first, ties as generated
        replies.sort_unstable_by_key(|reply| (std::cmp::Reverse(reply.weight), reply.at));
        let n = replies.len();
        let mut by_score = std::mem::take(&mut lists.by_score);
        by_score.clear();
        by_score.extend(0..n);
        by_score.sort_unstable_by(|&a, &b| replies[b].score.cmp(&replies[a].score).then(a.cmp(&b)));
        let words = n.div_ceil(64);
        let mut fills_at = std::mem::take(&mut lists.fills_at);
        let mut zone_at = std::mem::take(&mut lists.zone_at);
        for sets in [&mut fills_at, &mut zone_at] {
            sets.clear();
            sets.resize(area * words, 0);
        }
        let mut going_out = std::mem::take(&mut lists.going_out);
        let mut not_out = std::mem::take(&mut lists.not_out);
        going_out.reset(n);
        not_out.reset(n);
        for (i, reply) in replies.iter().enumerate() {
            let (word, bit) = (i >> 6, 1 << (i & 63));
            reply
                .footprint
                .fills
                .each(|square| fills_at[square * words + word] |= bit);
            reply
                .footprint
                .zone
                .each(|square| zone_at[square * words + word] |= bit);
            if reply.out {
                going_out.set(i);
            } else {
                not_out.set(i);
            }
        }

        let sorted_rack = &mut lists.sorted_rack;
        sorted_rack.clone_from(rack);
        sorted_rack.sort_unstable();
        gen_plays(generator, board_snapshot, board_tiles, rack, !0, !0)?;
        let mut choices = std::mem::take(&mut lists.choices);
        let mut tiles = std::mem::take(&mut lists.tiles);
        choices.clear();
        tiles.clear();
        for m in generator.plays() {
            if !matches!(m.play, movegen::Play::Place { .. }) {
                continue;
            }
            used_tiles::<M::Scorer>(&m.play, used);
            rack_less(sorted_rack, used, kept);
            let start = tiles.len();
            tiles.extend_from_slice(used);
            let mid = tiles.len();
            tiles.extend_from_slice(kept);
            choices.push(Choice {
                play: m.play.clone(),
                score: play_score(&m.play),
                used: (start, mid),
                left: (mid, tiles.len()),
                footprint: footprint_on_board(dim, board_tiles, &m.play),
            });
        }
        // each choice by the tiles it takes, and those taking the same best
        // first (on a tie, as generated): a rack's outs are a run of them
        let mut outs = std::mem::take(&mut lists.outs);
        outs.clear();
        outs.extend(0..choices.len());
        let used_of = |c: &Choice| &tiles[c.used.0..c.used.1];
        outs.sort_unstable_by(|&a, &b| {
            (used_of(&choices[a]).cmp(used_of(&choices[b])))
                .then(choices[b].score.cmp(&choices[a].score))
                .then(a.cmp(&b))
        });
        Ok(Some(Self {
            board_snapshot,
            game_state,
            lead: i64::from(game_state.players[mover].score.raw())
                - i64::from(game_state.players[1 - mover].score.raw()),
            other_twice: twice(game_config, other_rack),
            replies,
            by_score,
            words,
            fills_at,
            zone_at,
            going_out,
            not_out,
            choices,
            tiles,
            outs,
        }))
    }

    // the tiles a choice takes from the rack, sorted
    #[inline(always)]
    fn used(&self, choice: &Choice) -> &[u8] {
        &self.tiles[choice.used.0..choice.used.1]
    }

    // the rack a choice keeps, sorted
    #[inline(always)]
    fn left(&self, choice: &Choice) -> &[u8] {
        &self.tiles[choice.left.0..choice.left.1]
    }

    // the lists given back to the scratch they were taken from
    #[inline]
    fn release<M: movegen::Moves>(self, scratch: &mut Scratch<M>) {
        let lists = &mut scratch.lists;
        lists.replies = self.replies;
        lists.by_score = self.by_score;
        lists.fills_at = self.fills_at;
        lists.zone_at = self.zone_at;
        lists.going_out = self.going_out;
        lists.not_out = self.not_out;
        lists.choices = self.choices;
        lists.tiles = self.tiles;
        lists.outs = self.outs;
    }

    // the choices that take these tiles (sorted) from the rack, best first:
    // the outs of a rack that keeps them
    #[inline]
    fn outs_of(&self, tiles: &[u8]) -> &[usize] {
        let outs = &self.outs;
        let lo = outs.partition_point(|&u| self.used(&self.choices[u]) < tiles);
        let len = outs[lo..].partition_point(|&u| self.used(&self.choices[u]) == tiles);
        &outs[lo..lo + len]
    }

    // into blocks, the other side's moves that fill a square of zone: those
    // that block a play with that zone
    #[inline]
    fn blocking(&self, zone: &Squares, blocks: &mut [u64]) {
        blocks.fill(0);
        zone.each(|square| {
            let w = self.words;
            for (x, y) in blocks
                .iter_mut()
                .zip(&self.fills_at[square * w..(square + 1) * w])
            {
                *x |= y;
            }
        });
    }

    // into changed, the other side's moves whose zones a move filling fills
    // meets: those the move changes
    #[inline]
    fn changed_by(&self, fills: &Squares, changed: &mut PlaySet) {
        changed.0.fill(0);
        fills.each(|square| {
            let w = self.words;
            for (x, y) in changed
                .0
                .iter_mut()
                .zip(&self.zone_at[square * w..(square + 1) * w])
            {
                *x |= y;
            }
        });
    }

    // of the mover's moves on the board as it is that go out from the rack
    // choice keeps, those choice leaves standing and that lie off the rows and
    // columns in the masks, by score and footprint
    #[inline]
    fn standing_outs<'s>(
        &'s self,
        choice: &'s Choice,
        rows: u128,
        cols: u128,
    ) -> impl Iterator<Item = (i64, &'s Footprint)> + 's {
        (self.outs_of(self.left(choice)).iter())
            .map(|&u| &self.choices[u])
            .filter(move |out| {
                !choice.footprint.fills.meets(&out.footprint.zone) && !out.footprint.on(rows, cols)
            })
            .map(|out| (out.score, &out.footprint))
    }

    // a move's value against the other side's best reply on footprints alone:
    // going out; passing; or a move that blocks the mover's best outs, weighed
    // by its score and the tiles it plays. changed holds the replies the move
    // changes, and outs the mover's outs next turn, best first, each by its
    // score and the replies that block it (their set's place in sets). Also
    // whether those outs hold the value down: none stands, or one reply blocks
    // them all
    #[inline]
    fn value_on_footprints<S: play_scorer::Scores>(
        &self,
        changed: &PlaySet,
        score: i64,
        left_twice: i64,
        outs: &[(i64, usize)],
        sets: &[u64],
        FootprintScratch { acc, t }: FootprintScratch<'_>,
    ) -> (i64, bool) {
        let c = score + self.other_twice;
        let stuck = -stuck_with::<S>(left_twice);
        let mut v = i64::MAX;
        for ((x, &o), &k) in t.0.iter_mut().zip(&self.going_out.0).zip(&changed.0) {
            *x = o & !k;
        }
        if let Some(p) = t.first() {
            v = v.min(score - self.replies[p].score - left_twice);
        }
        for ((x, &o), &k) in acc.0.iter_mut().zip(&self.not_out.0).zip(&changed.0) {
            *x = o & !k;
        }
        if outs.is_empty() {
            let best = self
                .by_score
                .iter()
                .find(|&&x| acc.has(x))
                .map_or(0, |&x| self.replies[x].score.max(0));
            return (v.min(score - best + stuck), true);
        }
        v = v.min(c + outs[0].0);
        for &(s_u, blocks) in outs {
            let w = self.words;
            let blocks = &sets[blocks * w..(blocks + 1) * w];
            for ((x, a), &b) in t.0.iter_mut().zip(acc.0.iter_mut()).zip(blocks) {
                *x = *a & !b;
                *a &= b;
            }
            if let Some(x) = t.first() {
                v = v.min(c - self.replies[x].weight + s_u);
            }
            if acc.is_empty() {
                return (v, false);
            }
        }
        match self.by_score.iter().find(|&&x| acc.has(x)) {
            Some(&x) => (v.min(score - self.replies[x].score + stuck), true),
            None => (v, false),
        }
    }

    // what a choice is worth to the mover: its score, less the other side's
    // best reply on the board after it -- going out; passing; or a move that
    // blocks the mover's outs (filling their zones), weighed by its score and
    // the tiles it leaves the other side, against the mover's best out it
    // leaves standing, or the mover stuck if it leaves none (the movegen's
    // penalty and twice the mover's rack). The plays on the board after it are
    // those of the board as it is that it leaves standing off its zone's
    // lanes, and those a generation of those lanes alone finds. None when the
    // rack cannot make it, or as soon as a reply holds it to floor or below:
    // the other side's best out it leaves standing is weighed first, before
    // either generation
    #[inline]
    fn value_after<M: movegen::Moves>(
        &self,
        scratch: &mut Scratch<M>,
        i: usize,
        floor: i64,
    ) -> error::Returns<Option<i64>> {
        let choice = &self.choices[i];
        let game_config = self.board_snapshot.game_config;
        let dim = game_config.board_layout().dim();
        let mover = self.game_state.turn as usize;
        let rack = &self.game_state.players[mover].rack;
        let other_rack = &self.game_state.players[1 - mover].rack;
        let Scratch {
            generator,
            after,
            kept,
            used,
            temps,
            ..
        } = scratch;
        if !after_play::<M::Scorer>(
            game_config,
            &self.game_state.board_tiles,
            rack,
            &choice.play,
            after,
            kept,
        ) {
            return Ok(None);
        }
        let s_m = choice.score;
        let c = s_m + self.other_twice;
        if kept.is_empty() {
            return Ok((c > floor).then_some(c));
        }
        let kept_twice = twice(game_config, kept);
        let Temps {
            changed,
            t,
            after_outs: outs,
            ..
        } = temps;
        if self
            .standing_out_cap(choice, kept_twice, changed, t)
            .is_some_and(|cap| cap <= floor)
        {
            return Ok(None);
        }
        let stuck = -stuck_with::<M::Scorer>(kept_twice);
        let (rows, cols) = zone_lanes_on_board(dim, &choice.footprint.zone);
        // the mover's outs after it, best first, by score and zone
        outs.clear();
        outs.extend(
            self.standing_outs(choice, rows, cols)
                .map(|(s, fp)| (s, fp.zone.clone())),
        );
        gen_plays(generator, self.board_snapshot, after, kept, rows, cols)?;
        outs.extend(
            (generator.plays().iter())
                .filter(|m| tiles_placed(&m.play) == kept.len())
                .map(|m| {
                    (
                        play_score(&m.play),
                        footprint_on_board(dim, after, &m.play).zone,
                    )
                }),
        );
        // ties in any order: of an out, only the score is read
        outs.sort_unstable_by_key(|&(s, _)| std::cmp::Reverse(s));
        let mut v = match outs.first() {
            Some(&(best, _)) => c + best,
            None => s_m + stuck,
        };
        if v <= floor {
            return Ok(None);
        }
        let reply = |s_x: i64, w_x: i64, out: bool, fills: &Squares| {
            if out {
                return s_m - s_x - kept_twice;
            }
            match outs.iter().find(|(_, zone)| !fills.meets(zone)) {
                Some(&(s_u, _)) => c - w_x + s_u,
                None => s_m - s_x + stuck,
            }
        };
        for r in &self.replies {
            if !choice.footprint.fills.meets(&r.footprint.zone) && !r.footprint.on(rows, cols) {
                v = v.min(reply(r.score, r.weight, r.out, &r.footprint.fills));
                if v <= floor {
                    return Ok(None);
                }
            }
        }
        gen_plays(
            generator,
            self.board_snapshot,
            after,
            other_rack,
            rows,
            cols,
        )?;
        for m in generator.plays() {
            if !matches!(m.play, movegen::Play::Place { .. }) {
                continue;
            }
            used_tiles::<M::Scorer>(&m.play, used);
            let s_x = play_score(&m.play);
            v = v.min(reply(
                s_x,
                s_x + twice(game_config, used),
                used.len() == other_rack.len(),
                &footprint_on_board(dim, after, &m.play).fills,
            ));
            if v <= floor {
                return Ok(None);
            }
        }
        Ok(Some(v))
    }

    // what a choice is worth at most while the other side has an out it leaves
    // standing on the board as it is: its score, less the best such out's,
    // less twice the rack it leaves (left_twice); none when it leaves none.
    // Worked out in changed and t
    #[inline]
    fn standing_out_cap(
        &self,
        choice: &Choice,
        left_twice: i64,
        changed: &mut PlaySet,
        t: &mut PlaySet,
    ) -> Option<i64> {
        let n = self.replies.len();
        changed.reset(n);
        t.reset(n);
        self.changed_by(&choice.footprint.fills, changed);
        for ((x, &o), &k) in t.0.iter_mut().zip(&self.going_out.0).zip(&changed.0) {
            *x = o & !k;
        }
        t.first()
            .map(|p| choice.score - self.replies[p].score - left_twice)
    }

    // the move to play instead of the play at fewest, if any: of every move
    // valued again on the board after it, the best (on a tie, the higher
    // valued on footprints -- raised, when it may open a second place -- then
    // the first generated), when it beats the play at fewest. Taken most
    // hopeful first, each is valued only so far as it can still beat the best
    // before it: one that may open a second place first against the other
    // side's out it leaves standing, then against its raised value, which its
    // value after never passes
    #[inline]
    fn pick<M: movegen::Moves>(
        &self,
        scratch: &mut Scratch<M>,
        plays: &[movegen::ValuedMove],
        fewest: usize,
    ) -> error::Returns<Option<movegen::Play>> {
        let game_config = self.board_snapshot.game_config;
        let fewest_play = &plays[fewest].play;
        let Some(fewest_at) = self.choices.iter().position(|c| c.play == *fewest_play) else {
            return Ok(None);
        };
        let Some(fewest_value) = self.value_after(scratch, fewest_at, i64::MIN)? else {
            return Ok(None);
        };
        if self.lead + fewest_value > 0 {
            return Ok(None);
        }
        self.values_and_hopes_in::<M::Scorer>(&mut scratch.temps);
        let mut values = std::mem::take(&mut scratch.temps.values);
        let hopes = std::mem::take(&mut scratch.temps.hopes);
        let mut order = std::mem::take(&mut scratch.temps.order);
        order.clear();
        order.extend(0..self.choices.len());
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(values[i].max(hopes[i])), i));
        // the best so far: its value after, its value, and its place
        let mut best: Option<(i64, i64, usize)> = None;
        for &i in order.iter() {
            let choice = &self.choices[i];
            if choice.play == *fewest_play {
                continue;
            }
            // whether a move worth v after and value on footprints takes the
            // best's place
            let beats = |v: i64, value: i64| match best {
                None => v > fewest_value,
                Some((b, b_value, at)) => {
                    (v, value, std::cmp::Reverse(i)) > (b, b_value, std::cmp::Reverse(at))
                }
            };
            if hopes[i] > values[i] {
                let Temps { changed, t, .. } = &mut scratch.temps;
                let left_twice = twice(game_config, self.left(choice));
                if self
                    .standing_out_cap(choice, left_twice, changed, t)
                    .is_some_and(|cap| !beats(cap, i64::MAX))
                {
                    continue;
                }
                values[i] = values[i].max(self.value_with_real_outs(scratch, i)?);
                if !beats(values[i], values[i]) {
                    continue;
                }
            }
            let floor = match best {
                Some((b, ..)) if beats(b, values[i]) => b - 1,
                Some((b, ..)) => b,
                None => fewest_value,
            };
            if let Some(v) = self.value_after(scratch, i, floor)?
                && beats(v, values[i])
            {
                best = Some((v, values[i], i));
            }
        }
        scratch.temps.values = values;
        scratch.temps.hopes = hopes;
        scratch.temps.order = order;
        Ok(best.map(|(_, _, i)| self.choices[i].play.clone()))
    }

    // every choice's value on footprints alone, with the outs standing now;
    // and, for a choice whose value the lack of a standing unblockable out
    // holds down, its hope, its value with one more such out, worth its
    // leftover's best out anywhere on the board now (the others' hope is
    // i64::MIN): the choices that may open a second place. Into temps's values
    // and hopes, worked out in temps
    #[inline]
    fn values_and_hopes_in<S: play_scorer::Scores>(&self, temps: &mut Temps) {
        let game_config = self.board_snapshot.game_config;
        let n = self.replies.len();
        let Temps {
            changed,
            acc,
            t,
            sets,
            num_sets,
            blocker_at,
            standing,
            outs,
            values,
            hopes,
            ..
        } = temps;
        changed.reset(n);
        acc.reset(n);
        t.reset(n);
        let w = self.words;
        sets.clear();
        *num_sets = 0;
        let unblockable = next_set(sets, num_sets, w);
        blocker_at.clear();
        blocker_at.resize(self.choices.len(), None);
        values.clear();
        hopes.clear();
        for choice in &self.choices {
            let left = self.left(choice);
            if left.is_empty() {
                values.push(choice.score + self.other_twice);
                hopes.push(i64::MIN);
                continue;
            }
            self.changed_by(&choice.footprint.fills, changed);
            let list = self.outs_of(left);
            standing.clear();
            standing.extend(list.iter().copied().filter(|&u| {
                !choice
                    .footprint
                    .fills
                    .meets(&self.choices[u].footprint.zone)
            }));
            outs.clear();
            for &u in standing.iter() {
                let blocks = match blocker_at[u] {
                    Some(at) => at,
                    None => {
                        let at = next_set(sets, num_sets, w);
                        self.blocking(
                            &self.choices[u].footprint.zone,
                            &mut sets[at * w..(at + 1) * w],
                        );
                        blocker_at[u] = Some(at);
                        at
                    }
                };
                outs.push((self.choices[u].score, blocks));
            }
            let left_twice = twice(game_config, left);
            let (value, held) = self.value_on_footprints::<S>(
                changed,
                choice.score,
                left_twice,
                outs,
                sets,
                FootprintScratch { acc, t },
            );
            values.push(value);
            if held {
                let phantom = list.first().map_or(0, |&u| self.choices[u].score);
                let at = outs.partition_point(|&(s, _)| s >= phantom);
                outs.insert(at, (phantom, unblockable));
                let (hope, _) = self.value_on_footprints::<S>(
                    changed,
                    choice.score,
                    left_twice,
                    outs,
                    sets,
                    FootprintScratch { acc, t },
                );
                hopes.push(hope);
            } else {
                hopes.push(i64::MIN);
            }
        }
    }

    // a choice's value with its leftover's real outs on the board after it,
    // the other side's replies still those standing: what one that may open a
    // second place is raised to, and never below its value after
    #[inline]
    fn value_with_real_outs<M: movegen::Moves>(
        &self,
        scratch: &mut Scratch<M>,
        i: usize,
    ) -> error::Returns<i64> {
        let choice = &self.choices[i];
        let left = self.left(choice);
        let game_config = self.board_snapshot.game_config;
        let dim = game_config.board_layout().dim();
        let n = self.replies.len();
        let Scratch {
            generator,
            after,
            temps,
            ..
        } = scratch;
        let Temps {
            changed,
            acc,
            t,
            sets,
            num_sets,
            real,
            ..
        } = temps;
        changed.reset(n);
        acc.reset(n);
        t.reset(n);
        glance::board_after(
            game_config,
            &self.game_state.board_tiles,
            &choice.play,
            after,
        );
        let (rows, cols) = zone_lanes_on_board(dim, &choice.footprint.zone);
        // each real out's blocking set, from the first of sets on
        let w = self.words;
        sets.clear();
        *num_sets = 0;
        real.clear();
        for (s, fp) in self.standing_outs(choice, rows, cols) {
            let at = next_set(sets, num_sets, w);
            self.blocking(&fp.zone, &mut sets[at * w..(at + 1) * w]);
            real.push((s, at));
        }
        gen_plays(generator, self.board_snapshot, after, left, rows, cols)?;
        for p in (generator.plays().iter()).filter(|p| tiles_placed(&p.play) == left.len()) {
            let at = next_set(sets, num_sets, w);
            self.blocking(
                &footprint_on_board(dim, after, &p.play).zone,
                &mut sets[at * w..(at + 1) * w],
            );
            real.push((play_score(&p.play), at));
        }
        // by score, highest first, ties as found (each set after the last)
        real.sort_unstable_by_key(|&(s, at)| (std::cmp::Reverse(s), at));
        self.changed_by(&choice.footprint.fills, changed);
        let (value, _) = self.value_on_footprints::<M::Scorer>(
            changed,
            choice.score,
            twice(game_config, left),
            real,
            sets,
            FootprintScratch { acc, t },
        );
        Ok(value)
    }
}

// out in two, with the bag empty and two players: each of the mover's moves
// valued against the other side's best reply, on footprints from one
// generation of each rack on the board as it is; the moves that may open a
// second place valued again with their leftover's real outs; and every move
// valued again on the board after it -- each only so far as a bound leaves it
// a chance to beat the best found before it. Their best, when the play at
// fewest does not win by its own value and that best beats it
#[inline]
fn out_in_two<N: kwg::Node, L: kwg::Node, M: movegen::Moves>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    game_state: &game_state::GameState,
    plays: &[movegen::ValuedMove],
    fewest: usize,
    scratch: &mut Scratch<M>,
) -> error::Returns<Option<movegen::Play>> {
    let Some(first) = OutInTwo::new(board_snapshot, game_state, scratch)? else {
        return Ok(None);
    };
    let found = first.pick(scratch, plays, fewest);
    first.release(scratch);
    found
}

#[inline]
fn field_of<T: std::str::FromStr>(field: &str, line: &str) -> error::Returns<T>
where
    T::Err: std::fmt::Display,
{
    field.parse().map_err(|e| {
        error::new(format!(
            "{field} in {line}: {e}",
            field = error::Quoted(&field),
            line = error::Quoted(&line)
        ))
        .into()
    })
}

pub(crate) type TermBuffers<'b> = (&'b mut Vec<u8>, &'b mut Vec<u8>);

// a premium square's word and letter multipliers and its reach, with a value
// in millipoints
pub type SquareValue = ((i8, i8, u8), i32);

pub struct PositionalTerm {
    values: Box<[SquareValue]>, // by (word, letter, reach)
}

impl PositionalTerm {
    #[inline(always)]
    pub fn copied(&self) -> Self {
        Self {
            values: self.values.clone(),
        }
    }

    // a kind of square given twice takes the later value, as a later setting
    // does
    pub fn new(values: Vec<SquareValue>) -> error::Returns<Self> {
        let later: fash::MyHashMap<(i8, i8, u8), i32> = values.into_iter().collect();
        let mut values: Vec<SquareValue> = later.into_iter().collect();
        values.sort_unstable_by_key(|&(key, _)| key);
        Ok(Self {
            values: values.into_boxed_slice(),
        })
    }

    // "word letter reach value" lines, a premium square's, value in points
    // (blank lines and # comments skipped)
    pub fn parse(text: &str) -> error::Returns<Self> {
        let mut values = Vec::new();
        for line in text::lines(text) {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let (Some(word), Some(letter), Some(reach), Some(value), None) =
                (it.next(), it.next(), it.next(), it.next(), it.next())
            else {
                return_error!(format!(
                    "a positional line is \"word letter reach value\", not {line}",
                    line = error::Quoted(&line)
                ));
            };
            let key: (i8, i8, u8) = (
                field_of(word, line)?,
                field_of(letter, line)?,
                field_of(reach, line)?,
            );
            let millipoints = (field_of::<f64>(value, line)? * equity::SCALE as f64).round();
            if !(i32::MIN as f64..=i32::MAX as f64).contains(&millipoints) {
                return_error!(format!(
                    "the positional value in {line} is out of range",
                    line = error::Quoted(&line)
                ));
            }
            if matches!((key.0, key.1), (1, 1) | (0, 0)) || key.2 == 0 {
                continue;
            }
            values.push((key, millipoints as i32));
        }
        Self::new(values)
    }

    #[inline]
    pub fn most(&self, game_config: &game_config::GameConfig) -> i64 {
        let premiums = game_config.board_layout().premiums();
        (premiums.iter())
            .map(|premium| {
                let kind = (premium.word_multiplier, premium.tile_multiplier);
                (self.values.iter())
                    .filter(|&&((word, letter, _), _)| (word, letter) == kind)
                    .map(|&(_, value)| value as i64)
                    .fold(0, i64::max)
            })
            .sum()
    }

    #[inline]
    pub fn value_of(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        reach: &mut Vec<u8>,
    ) -> i64 {
        glance::reach_into(game_config, board_tiles, reach);
        glance::premium_reaches(game_config, reach)
            .map(|key| {
                self.values
                    .binary_search_by_key(&key, |&(k, _)| k)
                    .map_or(0, |i| self.values[i].1 as i64)
            })
            .sum()
    }

    #[inline]
    fn add_to<M: movegen::Moves>(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        plays: &mut [movegen::ValuedMove],
        scratch: &mut Scratch<M>,
    ) -> error::Returns<()> {
        self.add_to_plays(
            game_config,
            board_tiles,
            plays,
            (&mut scratch.after, &mut scratch.reach),
        )
    }

    #[inline]
    pub(crate) fn add_to_plays(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        plays: &mut [movegen::ValuedMove],
        (board_after, reach): TermBuffers<'_>,
    ) -> error::Returns<()> {
        let before = self.value_of(game_config, board_tiles, reach);
        for m in plays.iter_mut() {
            if places_no_tiles(&m.play) {
                continue;
            }
            glance::board_after(game_config, board_tiles, &m.play, board_after);
            let after = self.value_of(game_config, board_after, reach);
            let Some(sum) = i32::try_from(m.equity.raw() as i64 + after - before)
                .ok()
                .map(equity::Equity::new)
                .filter(|sum| sum.is_finite())
            else {
                return_error!("a move's equity with its positional term is out of range".into());
            };
            m.equity = sum;
        }
        plays.sort_unstable();
        Ok(())
    }
}

pub struct Deft<M: movegen::Moves = movegen::KurniaMoveGenerator> {
    window: i32,
    positional: Option<PositionalTerm>,
    scratch: ScratchSlot<M>,
}

impl<M: movegen::Moves> Deft<M> {
    #[inline(always)]
    pub fn new(window: i32, positional: Option<PositionalTerm>) -> Self {
        Self {
            window,
            positional,
            scratch: None,
        }
    }

    #[inline(always)]
    pub fn window(&self) -> i32 {
        self.window
    }

    #[inline]
    fn term_and_scratch(
        &mut self,
        game_config: &game_config::GameConfig,
    ) -> (Option<&PositionalTerm>, &mut Scratch<M>) {
        (
            self.positional.as_ref(),
            scratch_of(&mut self.scratch, game_config),
        )
    }
}

type ScratchSlot<M> = Option<((i8, i8, u8), Box<Scratch<M>>)>;

#[inline]
fn scratch_of<'s, M: movegen::Moves>(
    slot: &'s mut ScratchSlot<M>,
    game_config: &game_config::GameConfig,
) -> &'s mut Scratch<M> {
    let dim = game_config.board_layout().dim();
    let made_for = (dim.rows, dim.cols, game_config.alphabet().len());
    if slot.as_ref().is_some_and(|(was, _)| *was != made_for) {
        *slot = None;
    }
    let (_, scratch) = slot.get_or_insert_with(|| (made_for, Box::new(Scratch::new(game_config))));
    scratch
}

pub struct Positional<'a, M: movegen::Moves = movegen::KurniaMoveGenerator> {
    dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>,
    term: PositionalTerm,
    scratch: ScratchSlot<M>,
}

impl<'a, M: movegen::Moves> Positional<'a, M> {
    #[inline(always)]
    pub fn new(dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>, term: PositionalTerm) -> Self {
        Self {
            dynamic_leaves,
            term,
            scratch: None,
        }
    }
}

pub struct Periods(pub u64);

impl Periods {
    #[inline(always)]
    pub fn update(&mut self, new_periods: u64) -> bool {
        if new_periods != self.0 {
            self.0 = new_periods;
            true
        } else {
            false
        }
    }
}

pub enum PreemptyMode {
    Off,
    Static,
    WithSimmerRoot,
}

pub enum MovePicker<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    M: movegen::Moves = movegen::KurniaMoveGenerator,
    const LEAN_ONLY: bool = false,
> where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    Hasty,
    Dynamic(klv::DynamicLeavesRef<'a>),
    Simmer(Box<Simmer<'a, N, L, false, simmer::DefaultRng, M, LEAN_ONLY>>),
    Deft(Deft<M>),
    Positional(Box<Positional<'a, M>>),
}

impl<
    'a,
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
    const OBSERVE: bool,
    R: rand::Rng + SeedableRng + simmer::CopyState + Send + Sync + 'static,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
> Simmer<'a, N, L, OBSERVE, R, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    <endgame::Arm<LEAN_ONLY> as simmer::DefaultSlot<M>>::Slot: Send + 'static,
{
    // false where stopped; on no thread, stop is asked before each rollout but
    // the first
    #[inline]
    fn run_iterations(
        &mut self,
        valued: &[movegen::ValuedMove],
        (budget, count): (Option<u64>, u64),
        looks: &Looks<'_>,
        look: &mut Look<'_>,
        stop: &mut impl FnMut() -> bool,
    ) -> error::Returns<bool> {
        if self.candidates.len() < looks.least || self.turn_time_up() {
            return Ok(true);
        }

        #[cfg(not(target_family = "wasm"))]
        if self.sim_threads > 1 {
            self.drop_midway();
            self.run_iterations_parallel(valued, count, looks, look)?;
            return Ok(true);
        }
        if LEAN_ONLY || self.lean {
            self.run_serial::<true>(valued, (budget, count), looks, look, stop)
        } else {
            self.run_serial::<false>(valued, (budget, count), looks, look, stop)
        }
    }

    // run_iterations's on no thread, by the lean arm or the other; its
    // candidates are put back whatever comes of it
    #[inline(always)]
    fn run_serial<const LEAN: bool>(
        &mut self,
        valued: &[movegen::ValuedMove],
        (budget, count): (Option<u64>, u64),
        looks: &Looks<'_>,
        look: &mut Look<'_>,
        stop: &mut impl FnMut() -> bool,
    ) -> error::Returns<bool> {
        let mut candidates = std::mem::take(&mut self.candidates);
        let mut retired = std::mem::take(&mut self.retired);
        let mut rows = std::mem::replace(&mut self.serial_rows, SimRows::new());
        let start = self.iters_done;
        let end = start.saturating_add(count);
        let memory = self.memory.clone();
        self.simmer.begin_within(memory.clone(), self.pause.clone());
        if let Some(arm) = &mut self.random {
            (arm.simmer).begin_within(memory.clone(), self.pause.clone());
        }
        let late = self.late_graph.as_ref().map(|(late, tables, kad)| {
            movegen::Vocab::with_parts(late, kad.clone(), Some(tables.clone()))
        });
        let rows_of = RowsOf {
            game_config: &self.game_config,
            graphs: &self.graphs,
            klv: &self.rollout_klv,
            win_pct_table: self.win_pct_table.as_deref(),
            decision_seed: self.decision_seed,
            late_graph: None,
            memory: memory.clone(),
            pause: self.pause.clone(),
            plies: self.num_sim_plies.unwrap_or(usize::MAX),
            part: (self.part, self.parts),
            stratified: self.stratified,
            to_win: self.to_win,
        };
        let rack_size = usize::from(self.game_config.rack_size());
        let (turn, num_players) = (
            usize::from(self.prepared_pristine.turn),
            usize::from(self.game_config.num_players()),
        );
        let mut their_lexicon = self.theirs.take();
        Theirs::keep(
            &mut their_lexicon,
            &self.game_config,
            self.their_kwg.as_ref(),
        )?;
        let mut midway = self.midway.take();
        let result = (|| -> error::Returns<bool> {
            for sim_iter in (start + 1)..=end {
                if sim_iter > start + 1 && stop() {
                    return Ok(false);
                }
                if midway.is_none() {
                    rows.clear();
                    let lists = (self.to_win, self.random.is_some());
                    if !rows.room_for::<OBSERVE>(memory.as_ref(), candidates.len(), lists) {
                        return Err(out_of_memory());
                    }
                }
                let plays =
                    (candidates.iter()).map(|c| (&valued[c.play_index].play, c.challenged_off));
                if !rows_of.push_iteration::<OBSERVE, LEAN, R, M, LEAN_ONLY>(
                    (
                        &mut self.simmer,
                        &self.prepared_pristine,
                        self.random.as_mut(),
                    ),
                    sim_iter,
                    plays,
                    late.as_ref(),
                    (&mut rows, their_lexicon.as_mut()),
                    (&mut midway, stop),
                )? {
                    return Ok(false);
                }
                take_rows::<OBSERVE>(
                    &mut candidates,
                    &rows,
                    (
                        1,
                        self.game_config.board_layout().dim(),
                        rack_size,
                        self.to_win,
                    ),
                    (turn, num_players),
                    memory.as_ref(),
                    &mut self.ply_offsets,
                )?;
                add_reply_tiles(&mut self.reply_tiles, &rows.reply_tiles);
                self.reply_racks += rows.reply_racks;
                self.iters_done = sim_iter;
                tick(
                    self.decision_t0,
                    &mut self.ticked,
                    sim_iter,
                    budget,
                    candidates.len(),
                );
                let held = (&mut candidates, &mut retired, &mut self.behind);
                look_at(looks, held, (budget, self.to_win), sim_iter);
                let out_of_time =
                    (self.turn_clock).is_some_and(|(began, time)| began.elapsed() >= time);
                if sim_iter.is_multiple_of(looks.cadence) || sim_iter == end || out_of_time {
                    let held = look(sim_iter - start, candidates.len())?;
                    if let Some((began, _)) = &mut self.turn_clock {
                        *began += held;
                    }
                    if candidates.len() < looks.least || out_of_time {
                        break;
                    }
                }
            }
            Ok(true)
        })();
        let result = match result {
            Ok(false) => look(self.iters_done - start, candidates.len()).map(|_| false),
            result => result,
        };
        // an iteration midway goes on from the draws it holds
        if midway.is_none() {
            self.simmer.restore_prepared(&self.prepared_pristine);
        }
        self.midway = midway;
        self.theirs = their_lexicon;
        self.candidates = candidates;
        self.retired = retired;
        self.serial_rows = rows;
        result
    }

    // the next block to roll out: from the iterations done up to the next look
    // or end, whichever is first, for the candidates still in; none once end
    // is reached or fewer than two candidates are left. Its list of plays is
    // made in the memory of the spare one, which a run puts back
    #[inline]
    pub fn next_block(&mut self, end: u64) -> Option<SimBlock> {
        self.next_block_by(end, &BUDGET_LOOKS)
    }

    // the same, by looks
    #[inline]
    fn next_block_by(&mut self, end: u64, looks: &Looks<'_>) -> Option<SimBlock> {
        if self.candidates.len() < looks.least || self.iters_done >= end {
            return None;
        }
        let lo = self.iters_done;
        let mut plays = std::mem::take(&mut self.spare_plays);
        plays.clear();
        plays.extend(self.candidates.iter().map(|candidate| candidate.play_index));
        Some(SimBlock {
            lo,
            hi: end.min((lo / looks.cadence + 1) * looks.cadence),
            plays,
        })
    }

    // the plays a block's indices name, each rolled out as the candidate of
    // its play is: challenged off or not (each candidate its own play)
    #[inline]
    fn block_plays(
        &self,
        valued: &[movegen::ValuedMove],
        plays: &[usize],
    ) -> impl Iterator<Item = (movegen::Play, bool)> {
        plays.iter().map(|&play_index| {
            let challenged_off = (self.candidates.iter().chain(&self.retired))
                .find(|candidate| candidate.play_index == play_index)
                .is_some_and(|candidate| candidate.challenged_off);
            (valued[play_index].play.clone(), challenged_off)
        })
    }

    // a separate worker's room for block_rows, kept from block to block
    #[inline]
    pub fn block_worker(&self) -> error::Returns<BlockWorker<N, R, M, LEAN_ONLY>> {
        let simmer = self.simmer.prepared_clone(&self.game_config)?;
        let pristine = simmer.prepared_state().clone();
        Ok(BlockWorker {
            simmer,
            pristine,
            plays: Vec::new(),
            rows: SimRows::new(),
            theirs: None,
        })
    }

    // compute the rows of the iterations after lo up to hi for plays, on a
    // thread or a separate worker, in the worker's room: each iteration is
    // seeded by its index alone, so the rows are the same however a block is
    // split. Each play is rolled out as its candidate is, so a separate
    // worker's simmer, prepared as the sim's for each block, holds the
    // candidates too
    #[inline]
    pub fn block_rows<'w>(
        &self,
        worker: &'w mut BlockWorker<N, R, M, LEAN_ONLY>,
        valued: &[movegen::ValuedMove],
        lo: u64,
        hi: u64,
        plays: &[usize],
    ) -> error::Returns<&'w SimRows> {
        let BlockWorker {
            simmer,
            pristine,
            plays: block_plays,
            rows,
            theirs,
        } = worker;
        Theirs::keep(theirs, &self.game_config, self.their_kwg.as_ref())?;
        simmer.prepare_as(&self.game_config, &self.simmer)?;
        pristine.clone_from(simmer.prepared_state());
        block_plays.clear();
        block_plays.extend(self.block_plays(valued, plays));
        (self.rows_of(self.late_graph.as_ref())).push_rows::<OBSERVE, false, R, M, LEAN_ONLY>(
            (simmer, pristine, None),
            lo,
            hi,
            block_plays,
            (&mut *rows, theirs.as_mut()),
        )?;
        Ok(rows)
    }

    // what a block's rows are rolled out by, apart from the simmer, on the
    // late graph given (the sim's own, or one taken out of it)
    #[inline(always)]
    fn rows_of<'s, 'g>(&'s self, late_graph: Option<&'g LateGraph>) -> RowsOf<'s, 'g, N, L> {
        RowsOf {
            game_config: &self.game_config,
            graphs: &self.graphs,
            klv: &self.rollout_klv,
            win_pct_table: self.win_pct_table.as_deref(),
            decision_seed: self.decision_seed,
            late_graph,
            memory: self.memory.clone(),
            pause: self.pause.clone(),
            plies: self.num_sim_plies.unwrap_or(usize::MAX),
            part: (self.part, self.parts),
            stratified: self.stratified,
            to_win: self.to_win,
        }
    }

    // take in a whole block's rows, each candidate's in iteration order
    // (combining variances is not associative in floating point), then the
    // look at the block's end if it ends on one
    #[inline]
    pub fn absorb_block(&mut self, block: &SimBlock, rows: &SimRows) -> error::Returns<()> {
        self.absorb_block_by(block, rows, &BUDGET_LOOKS)
    }

    // the same, by looks
    #[inline]
    fn absorb_block_by(
        &mut self,
        block: &SimBlock,
        rows: &SimRows,
        looks: &Looks<'_>,
    ) -> error::Returns<()> {
        let num_candidates = block.plays.len();
        let iterations = block.hi.checked_sub(block.lo).ok_or("reversed sim block")?;
        let size = usize::try_from(iterations)?
            .checked_mul(num_candidates)
            .ok_or("too many sim rows")?;
        if block.lo != self.iters_done
            || !self
                .candidates
                .iter()
                .map(|candidate| candidate.play_index)
                .eq(block.plays.iter().copied())
            || rows.objective.len() != size
            || ((OBSERVE || self.to_win) && rows.equity.len() != size)
            || (OBSERVE
                && (rows.equity.len() != size
                    || rows.win_rate.len() != size
                    || rows.points.len() != size
                    || rows.leaves.len() != size
                    || rows.num_plies.len() != size
                    || rows.random_win_rate.len() != self.random.as_ref().map_or(0, |_| size)
                    || rows.random_equity.len() != self.random.as_ref().map_or(0, |_| size)
                    || rows.plies.len() != rows.num_plies.iter().sum::<usize>()))
        {
            return Err("the rows are not the block's the simmer is at".into());
        }
        let more = (block.hi - block.lo) as usize;
        let rack_size = usize::from(self.game_config.rack_size());
        take_rows::<OBSERVE>(
            &mut self.candidates,
            rows,
            (
                more,
                self.game_config.board_layout().dim(),
                rack_size,
                self.to_win,
            ),
            (
                usize::from(self.prepared_pristine.turn),
                usize::from(self.game_config.num_players()),
            ),
            self.memory.as_ref(),
            &mut self.ply_offsets,
        )?;
        add_reply_tiles(&mut self.reply_tiles, &rows.reply_tiles);
        self.reply_racks += rows.reply_racks;
        self.iters_done = block.hi;
        let budget = self.num_sim_iters;
        tick(
            self.decision_t0,
            &mut self.ticked,
            block.hi,
            budget,
            self.candidates.len(),
        );
        let held = (&mut self.candidates, &mut self.retired, &mut self.behind);
        look_at(looks, held, (budget, self.to_win), block.hi);
        Ok(())
    }

    // split each block into contiguous ranges, one per thread, and put the
    // rows back together in iteration order
    #[cfg(not(target_family = "wasm"))]
    #[inline]
    fn run_iterations_parallel(
        &mut self,
        valued: &[movegen::ValuedMove],
        count: u64,
        looks: &Looks<'_>,
        look: &mut Look<'_>,
    ) -> error::Returns<()> {
        let stopped = || "a sim thread stopped";
        let num_threads = self.sim_threads;
        let mut workers = std::mem::take(&mut self.thread_kept);
        workers.truncate(num_threads);
        while workers.len() < num_threads {
            let worker = self.start_worker(workers.first())?;
            workers.push(worker);
        }
        let mut their_lexicon = self.theirs.take();
        Theirs::keep(
            &mut their_lexicon,
            &self.game_config,
            self.their_kwg.as_ref(),
        )?;
        // the candidates' plays that empty the bag valued over every deal here
        // once, which the threads' simmers, prepared as this one, share
        if self.simmer.values_deals() {
            let rows_of = RowsOf {
                game_config: &self.game_config,
                graphs: &self.graphs,
                klv: &self.rollout_klv,
                win_pct_table: self.win_pct_table.as_deref(),
                decision_seed: self.decision_seed,
                late_graph: None,
                memory: self.memory.clone(),
                pause: self.pause.clone(),
                plies: self.num_sim_plies.unwrap_or(usize::MAX),
                part: (self.part, self.parts),
                stratified: self.stratified,
                to_win: self.to_win,
            };
            let plays =
                (self.candidates.iter()).map(|c| (&valued[c.play_index].play, c.challenged_off));
            let arms = std::iter::once((&mut self.simmer, &self.prepared_pristine))
                .chain((self.random.as_mut()).map(|arm| (&mut arm.simmer, &arm.pristine)));
            for (simmer, pristine) in arms {
                simmer.begin_within(self.memory.clone(), self.pause.clone());
                if LEAN_ONLY || self.lean {
                    rows_of.value_plays::<true, R, M, LEAN_ONLY>(
                        simmer,
                        pristine,
                        plays.clone(),
                        (None, their_lexicon.as_mut()),
                        (&mut false, &mut || false),
                    )?;
                } else {
                    rows_of.value_plays::<false, R, M, LEAN_ONLY>(
                        simmer,
                        pristine,
                        plays.clone(),
                        (None, their_lexicon.as_mut()),
                        (&mut false, &mut || false),
                    )?;
                }
                if simmer.out_of_memory() {
                    return Err(out_of_memory());
                }
            }
        }
        for (_, _, kept, ..) in &workers {
            let mut kept = kept.lock().map_err(|_| stopped())?;
            let (simmer, _, pristine, held, random) = &mut *kept;
            simmer.prepare_as(&self.game_config, &self.simmer)?;
            pristine.clone_from(simmer.prepared_state());
            Theirs::keep(held, &self.game_config, self.their_kwg.as_ref())?;
            RandomArm::keep(random, &self.game_config, self.random.as_ref())?;
        }
        let plays = std::sync::Arc::clone(&workers[0].3);
        let late = std::sync::Arc::clone(&workers[0].4);
        std::mem::swap(
            &mut *late.write().map_err(|_| stopped())?,
            &mut self.late_graph,
        );
        let start = self.iters_done;
        let end = start.saturating_add(count);
        let mut broken = false;
        let result = (|| -> error::Returns<()> {
            while !self.turn_time_up() {
                let Some(block) = self.next_block_by(end, looks) else {
                    break;
                };
                {
                    let mut plays = plays.write().map_err(|_| stopped())?;
                    plays.clear();
                    plays.extend(self.block_plays(valued, &block.plays));
                }
                let block_len = (block.hi - block.lo) as usize;
                let base = block_len / num_threads;
                let extra = block_len % num_threads;
                let mut sent = 0;
                for (thread_index, (job_tx, ..)) in workers.iter().enumerate() {
                    let lo = thread_index * base + thread_index.min(extra);
                    let hi = lo + base + if thread_index < extra { 1 } else { 0 };
                    let job = Job {
                        lo: block.lo + lo as u64,
                        hi: block.lo + hi as u64,
                        decision_seed: self.decision_seed,
                        part: (self.part, self.parts),
                        stratified: self.stratified,
                        lean: self.lean,
                        plies: self.num_sim_plies.unwrap_or(usize::MAX),
                        memory: self.memory.clone(),
                        to_win: self.to_win,
                        pause: self.pause.clone(),
                    };
                    if job_tx.send(job).is_err() {
                        broken = true;
                        break;
                    }
                    sent += 1;
                }
                // every job sent is waited for, so that none is left running
                let mut made = Ok(());
                for (_, done_rx, ..) in &workers[..sent] {
                    match done_rx.recv() {
                        Ok(done) => made = made.and(done),
                        Err(_) => broken = true,
                    }
                }
                if broken {
                    return Err(stopped().into());
                }
                made?;
                // the first thread's rows, the others' appended in order (the
                // first's next rows replace them all), within the memory limit
                let mut first = workers[0].2.lock().map_err(|_| stopped())?;
                let size = (block.hi - block.lo) as usize * block.plays.len();
                let lists = (self.to_win, self.random.is_some());
                if !(first.1).room_for::<OBSERVE>(self.memory.as_ref(), size, lists) {
                    return Err(out_of_memory());
                }
                for (_, _, later, ..) in &workers[1..] {
                    let later = later.lock().map_err(|_| stopped())?;
                    let more = later.1.plies.len();
                    if endgame::room_in(self.memory.as_ref(), &mut first.1.plies, more).is_err() {
                        return Err(out_of_memory());
                    }
                    first.1.extend_from(&later.1);
                }
                self.absorb_block_by(&block, &first.1, looks)?;
                drop(first);
                self.spare_plays = block.plays;
                let held = look(block.hi - start, self.candidates.len())?;
                if let Some((began, _)) = &mut self.turn_clock {
                    *began += held;
                }
            }
            Ok(())
        })();
        std::mem::swap(
            &mut *late.write().map_err(|_| stopped())?,
            &mut self.late_graph,
        );
        if !broken {
            self.thread_kept = workers;
        }
        result
    }

    // start a sim thread, with its share of the tables, a simmer prepared as
    // the sim's, and its rows; it rolls out each job it is sent until the sim
    // lets go of it
    #[cfg(not(target_family = "wasm"))]
    #[inline]
    fn start_worker(
        &self,
        shared: Option<&SimWorker<N, R, M, LEAN_ONLY>>,
    ) -> error::Returns<SimWorker<N, R, M, LEAN_ONLY>> {
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<Job>(1);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let kept = std::sync::Arc::new(std::sync::Mutex::new((
            self.simmer.prepared_clone(&self.game_config)?,
            SimRows::new(),
            self.prepared_pristine.clone(),
            None,
            None,
        )));
        let theirs = std::sync::Arc::clone(&kept);
        let game_config = std::sync::Arc::clone(&self.game_config);
        let kwg = std::sync::Arc::clone(&self.kwg);
        let kad = self.graphs.shared_kad().cloned();
        let tables = self.graphs.shared_tables().cloned();
        let klv = std::sync::Arc::clone(&self.rollout_klv);
        let win_pct_table = self.win_pct_table.clone();
        let (plays, late) = match shared {
            Some((.., plays, late)) => (std::sync::Arc::clone(plays), std::sync::Arc::clone(late)),
            None => Default::default(),
        };
        let (ours, our_late) = (std::sync::Arc::clone(&plays), std::sync::Arc::clone(&late));
        std::thread::Builder::new().spawn(move || {
            let graphs = &movegen::Vocab::with_parts(&kwg, kad, tables);
            for job in job_rx {
                let made = (|| -> error::Returns<()> {
                    let stopped = || "a sim thread's share was dropped";
                    let plays = plays.read().map_err(|_| stopped())?;
                    let late = late.read().map_err(|_| stopped())?;
                    let mut kept = theirs.lock().map_err(|_| stopped())?;
                    let (simmer, rows, pristine, held, random) = &mut *kept;
                    let rows_of = RowsOf {
                        game_config: &game_config,
                        graphs,
                        klv: &klv,
                        win_pct_table: win_pct_table.as_deref(),
                        decision_seed: job.decision_seed,
                        late_graph: late.as_ref(),
                        memory: job.memory,
                        pause: job.pause,
                        plies: job.plies,
                        part: job.part,
                        stratified: job.stratified,
                        to_win: job.to_win,
                    };
                    let (lo, hi) = (job.lo, job.hi);
                    if LEAN_ONLY || job.lean {
                        rows_of.push_rows::<OBSERVE, true, R, M, LEAN_ONLY>(
                            (simmer, pristine, random.as_mut()),
                            lo,
                            hi,
                            &plays,
                            (&mut *rows, held.as_mut()),
                        )
                    } else {
                        rows_of.push_rows::<OBSERVE, false, R, M, LEAN_ONLY>(
                            (simmer, pristine, random.as_mut()),
                            lo,
                            hi,
                            &plays,
                            (&mut *rows, held.as_mut()),
                        )
                    }
                })();
                if done_tx.send(made).is_err() {
                    break;
                }
            }
        })?;
        Ok((job_tx, done_rx, kept, ours, our_late))
    }

    // the leaves the opponent's last move says they kept, each with its
    // weight, as the shell infers them, for a sim to draw their rack from
    // (after an exchange, the whole racks its mover may hold now): the watcher
    // is the side to move, holding this rack
    #[inline]
    pub fn kept_leaves(
        &mut self,
        watcher_rack: &[u8],
        last: LastMove<'_>,
    ) -> error::Returns<Vec<(Vec<u8>, f64)>> {
        // only an exchange's carry is read here: its whole racks
        let exchange = matches!(last.play, movegen::Play::Exchange { .. });
        let mut carried = infer::Carried::default();
        self.infer_kept(watcher_rack, last, exchange.then_some(&mut carried))?;
        let mut racks = infer::PackedLeaves::new();
        let leaves = match &mut self.infer {
            Some((tables, _)) if self.exchanged.is_some() => {
                infer::exchange_racks_into(tables, &carried, &mut racks)?;
                &racks
            }
            _ => &*self.inferred,
        };
        Ok((0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect())
    }

    // the same leaves, into the driver's packed list, in place: the simmer
    // lets go of the last decision's first, so that the list is the driver's
    // alone and its memory is kept; and into carried, where given, what the
    // inference carries to the watcher's next. After an exchange, where
    // carried is given, exchanged holds the whole racks its mover may hold
    // now, drawn in place from that carry (the draw came before the tiles
    // thrown back went in), so that a sim deals no tile thrown back
    #[inline]
    fn infer_kept(
        &mut self,
        watcher_rack: &[u8],
        last: LastMove<'_>,
        mut carried: Option<&mut infer::Carried>,
    ) -> error::Returns<()> {
        #[cfg(not(target_family = "wasm"))]
        let threads = self.sim_threads;
        #[cfg(target_family = "wasm")]
        let threads = 1;
        let (tables, infer_generator) = match &mut self.infer {
            Some(infer) => infer,
            infer @ None => {
                self.game_config.supports(game_config::Op::Inference)?;
                infer.insert((
                    match self.infer_leaves {
                        Some(leaves) => infer::InferTables::sharing(&self.game_config, leaves),
                        None => infer::InferTables::new(&self.game_config, &self.klv)?,
                    },
                    M::new_within(&self.game_config, None).ok_or_else(out_of_memory)?,
                ))
            }
        };
        self.simmer.release_kept();
        self.exchanged = None;
        if std::sync::Arc::get_mut(&mut self.inferred).is_none() {
            self.inferred = std::sync::Arc::default();
        }
        infer::kept_leaves_carried_into(
            tables,
            infer_generator,
            &movegen::BoardSnapshot::new(
                last.board_before,
                &self.game_config,
                &self.graphs.with_tables(None),
                &self.klv,
            ),
            watcher_rack,
            (last.play, last.held),
            infer::InferOptions {
                fuzz: infer::FUZZ,
                threads,
                weigh_passes: false,
            },
            (
                std::sync::Arc::make_mut(&mut self.inferred),
                carried.as_deref_mut(),
            ),
        )?;
        self.exchanged = (carried.and_then(|carried| infer::ExchangeRacks::of(tables, carried)))
            .map(std::sync::Arc::new);
        Ok(())
    }

    // the simmer prepared on the position, the leaves the opponent may hold
    // listed and packed, every player but the mover's passing in the rollouts
    // if so, and the late graph built where it pays, unless the lexicon is
    // pruned for the board already, or LEAN_ONLY, whose caller prunes it
    #[inline]
    fn prepare_decision(
        &mut self,
        game_state: &game_state::GameState,
        (kept_leaves, packed): (&[(Vec<u8>, f64)], &[simmer::KeptLeaves]),
        (opponents_pass, pruned): (bool, bool),
    ) -> error::Returns<()> {
        self.drop_midway();
        self.simmer.prepare(
            &self.game_config,
            game_state,
            &simmer::SimChoices {
                num_sim_plies: self.num_sim_plies.unwrap_or(usize::MAX),
                report_win_prob: OBSERVE,
                kept_leaves,
                packed,
                opponents_pass,
            },
        )?;
        self.prepared_pristine
            .clone_from(self.simmer.prepared_state());
        // late in the game, when it pays, the rollouts walk a graph of the
        // words the board can still take, whatever comes to the racks; the
        // generator keeps nothing of a graph it walked before
        #[cfg(not(target_family = "wasm"))]
        let threads = self.sim_threads;
        #[cfg(target_family = "wasm")]
        let threads = 1;
        let blanks_on_board = (game_state.board_tiles.iter())
            .filter(|&&tile| tile & 0x80 != 0)
            .count();
        // a decision with no room left under the memory limit is refused
        if self
            .memory
            .as_ref()
            .is_some_and(|memory| !memory.has_room(1))
        {
            return Err(out_of_memory());
        }
        // under a memory limit the late graph and its arm tables are built
        // within it
        let late = !LEAN_ONLY
            && !pruned
            && late_graph_pays_within(
                game_state.bag.len(),
                blanks_on_board < self.game_config.alphabet().freq(0) as usize,
                self.num_sim_iters,
                threads,
            );
        #[cfg(not(target_family = "wasm"))]
        let late = late && !self.simmer.preempty_enabled();
        if LEAN_ONLY {
            return Ok(());
        }
        // only the very board the graph was pruned for keeps it: tiles added
        // since may be a phony left standing, beside which a valid move makes
        // a word that prune dropped
        let keep =
            late && self.late_graph.is_some() && self.late_board[..] == game_state.board_tiles[..];
        if !keep && (late || self.late_graph.is_some()) {
            self.simmer.reset_for_another_kwg();
            #[cfg(not(target_family = "wasm"))]
            for (_, _, kept, ..) in &self.thread_kept {
                if let Ok(mut kept) = kept.lock() {
                    kept.0.reset_for_another_kwg();
                    if let Some(arm) = &mut kept.4 {
                        arm.simmer.reset_for_another_kwg();
                    }
                }
            }
            if let Some(arm) = &mut self.random {
                arm.simmer.reset_for_another_kwg();
            }
        }
        let LatePrune {
            generator,
            words,
            builder,
            spare,
            spare_tables,
            spare_kad,
            arm_scratch,
        } = &mut self.late_prune;
        self.late_graph = if keep {
            self.late_graph.take()
        } else if late {
            'late: {
                self.late_board.clone_from(&game_state.board_tiles);
                words.clear();
                let memory = self.memory.as_ref();
                // a word too long to be held in its Bites takes its tiles'
                // bytes
                let mut refused = false;
                if generator.is_none() {
                    *generator = M::new_within(&self.game_config, None);
                }
                let pruned = match generator {
                    None => Err(endgame::Refused.into()),
                    Some(generator) => generator.gen_remaining_words_within(
                        &movegen::BoardSnapshot::new(
                            &game_state.board_tiles,
                            &self.game_config,
                            &self.graphs.with_tables(None),
                            &self.klv,
                        ),
                        memory,
                        |word: &[u8]| {
                            if refused {
                                return;
                            }
                            let tiles = if word.len() >= std::mem::size_of::<bites::Bites>() {
                                word.len()
                            } else {
                                0
                            };
                            let copy = (endgame::room_in(memory, words, 1).is_ok())
                                .then(|| endgame::reserve_in(memory, tiles))
                                .flatten();
                            match copy {
                                Some(_copy) => words.push(word.into()),
                                None => refused = true,
                            }
                        },
                    ),
                };
                let refused = match pruned {
                    Ok(()) => refused,
                    Err(e) if e.is::<endgame::Refused>() => true,
                    Err(e) => return Err(e),
                };
                let (mut kwg, mut arm_tables, mut kad) = match self.late_graph.take() {
                    Some(late) => late,
                    None => (
                        (spare.take()).unwrap_or_else(|| std::sync::Arc::new(kwg::Kwg(Vec::new()))),
                        (spare_tables.take())
                            .unwrap_or_else(|| std::sync::Arc::new(anagrams::ArmTables::None)),
                        spare_kad.take(),
                    ),
                };
                // where the limit has no room for the prune or the graph, the
                // sim goes on with the lexicon's own graph: the late one is
                // for speed alone
                let built = if refused {
                    None
                } else {
                    match builder.build_for_game_within(&self.game_config, words, memory) {
                        Ok(bytes) => Some(bytes),
                        Err(e) if e.is::<endgame::Refused>() => None,
                        Err(e) => return Err(e),
                    }
                };
                let refilled = match (built, std::sync::Arc::get_mut(&mut kwg)) {
                    (Some(bytes), Some(nodes)) => {
                        endgame::room_in(memory, &mut nodes.0, (bytes.len() / 4).max(2)).is_ok()
                            && {
                                nodes.refill_from_bytes(bytes)?;
                                true
                            }
                    }
                    _ => false,
                };
                if !refilled {
                    *spare = Some(kwg);
                    *spare_tables = Some(arm_tables);
                    *spare_kad = kad;
                    break 'late None;
                }
                let lean = match self.graphs.shared_tables().map(|tables| &**tables) {
                    Some(anagrams::ArmTables::Anagrams(_)) => Some(false),
                    Some(anagrams::ArmTables::RackLengths(_)) => Some(true),
                    Some(anagrams::ArmTables::None) | None => None,
                };
                // tables the limit has no room for are none, the lean arm's
                // walk; like the late graph, they are for speed alone
                let max_bytes = memory.map_or(usize::MAX, endgame::MemoryLimit::room);
                match (lean, std::sync::Arc::get_mut(&mut arm_tables)) {
                    (Some(lean), Some(tables)) => {
                        tables.rebuild(&kwg, &self.game_config, lean, arm_scratch, max_bytes)?
                    }
                    (Some(lean), None) => {
                        arm_tables = std::sync::Arc::new(
                            anagrams::ArmTables::build_within(
                                &kwg,
                                &self.game_config,
                                lean,
                                max_bytes,
                            )?
                            .unwrap_or(anagrams::ArmTables::None),
                        )
                    }
                    (None, Some(tables)) => *tables = anagrams::ArmTables::None,
                    (None, None) => arm_tables = std::sync::Arc::new(anagrams::ArmTables::None),
                }
                let joined = self.graphs.kad().is_some()
                    && match builder.build_alphagrams_within(words, memory) {
                        Ok(bytes) => {
                            let kad = kad
                                .get_or_insert_with(|| std::sync::Arc::new(kwg::Kwg(Vec::new())));
                            match std::sync::Arc::get_mut(kad) {
                                Some(kad) => {
                                    endgame::room_in(memory, &mut kad.0, (bytes.len() / 4).max(2))
                                        .is_ok()
                                        && {
                                            kad.refill_from_bytes(bytes)?;
                                            true
                                        }
                                }
                                None => false,
                            }
                        }
                        Err(e) if e.is::<endgame::Refused>() => false,
                        Err(e) => return Err(e),
                    };
                if !joined {
                    *spare_kad = kad.take();
                }
                Some((kwg, arm_tables, kad))
            }
        } else {
            if let Some((kwg, arm_tables, kad)) = self.late_graph.take() {
                *spare = Some(kwg);
                *spare_tables = Some(arm_tables);
                *spare_kad = kad;
            }
            None
        };
        Ok(())
    }

    #[inline]
    pub fn begin_decision(
        &mut self,
        valued: &[movegen::ValuedMove],
        game_state: &game_state::GameState,
        iters: u64,
        kept_leaves: &[(Vec<u8>, f64)], // leaves the opponent may have kept
    ) -> error::Returns<()> {
        self.begin_decision_of(valued, game_state, iters, kept_leaves, &[])
    }

    // as begin_decision, a player's leaves also given packed, each in place of
    // any listed for its player
    #[inline]
    pub fn begin_decision_of(
        &mut self,
        valued: &[movegen::ValuedMove],
        game_state: &game_state::GameState,
        iters: u64,
        kept_leaves: &[(Vec<u8>, f64)],
        packed: &[simmer::KeptLeaves],
    ) -> error::Returns<()> {
        self.prepare_decision(game_state, (kept_leaves, packed), (false, false))?;
        (self.part, self.parts, self.open, self.stratified, self.lean) = (0, 1, false, true, false);
        self.their_kwg = None;
        self.random = None;
        self.candidates = self.take_candidates(valued.len());
        self.next_stream_id = self.candidates.len() as u64;
        self.retired.clear();
        self.iters_done = 0;
        self.decision_t0 = (!self.quiet).then(std::time::Instant::now);
        self.ticked = 0;
        let budget = self.num_sim_iters;
        let looks = &BUDGET_LOOKS;
        let look = &mut |_, _| Ok(std::time::Duration::ZERO);
        self.run_iterations(valued, (budget, iters), looks, look, &mut || false)?;
        Ok(())
    }

    #[inline]
    pub fn drop_midway(&mut self) {
        self.midway = None;
        self.simmer.drop_paused();
        if let Some(arm) = &mut self.random {
            arm.simmer.drop_paused();
        }
    }

    // another graph of the same words, taken before anything is run
    pub fn use_words(&mut self, vocab: &movegen::Vocab<N>) {
        self.graphs = vocab.clone();
        #[cfg(not(target_family = "wasm"))]
        {
            self.kwg = vocab.shared_words().clone();
        }
        self.simmer.reset_for_another_kwg();
        if let Some(arm) = &mut self.random {
            arm.simmer.reset_for_another_kwg();
        }
    }

    pub fn use_their_words(&mut self, kwg: std::sync::Arc<kwg::Kwg<N>>) {
        self.their_kwg = Some(kwg);
    }

    // no candidates, in or out, and nothing run
    #[inline]
    pub fn clear_candidates(&mut self) {
        self.candidates = self.take_candidates(0);
        self.next_stream_id = 0;
        self.retired.clear();
        self.iters_done = 0;
        self.reply_tiles.clear();
        self.reply_racks = 0;
    }

    pub(crate) fn reply_racks(&self) -> (&[(u64, u64)], u64) {
        (&self.reply_tiles, self.reply_racks)
    }

    // a sim its caller begins on the position, as opening says, with no
    // candidates (add_play adds them) and nothing run
    #[inline]
    pub fn begin_open(
        &mut self,
        game_state: &game_state::GameState,
        opening: &Opening<'_, N>,
    ) -> error::Returns<()> {
        let parts = opening.parts.get();
        if opening.part >= parts {
            return Err(format!(
                "part: must be >= 0 and < parts={parts}, found {}",
                opening.part
            )
            .into());
        }
        self.num_sim_plies = opening.plies;
        let held = (opening.kept_leaves, opening.packed);
        self.prepare_decision(game_state, held, (opening.opponents_pass, opening.pruned))?;
        self.clear_candidates();
        self.decision_t0 = None;
        self.ticked = 0;
        (self.part, self.parts, self.open, self.stratified, self.lean) =
            (opening.part, parts, true, opening.stratified, false);
        self.their_kwg = opening.theirs.cloned();
        if opening.random {
            let mut arm = match self.random.take() {
                Some(arm) => arm,
                None => RandomArm::of(&self.simmer, &self.game_config)?,
            };
            // only what is known of the mover's own rack
            self.spare_packed.clear();
            let mover = game_state.turn;
            (self.spare_packed).extend(
                (opening.packed.iter())
                    .filter(|kept| kept.player == mover)
                    .cloned(),
            );
            arm.simmer.prepare(
                &self.game_config,
                game_state,
                &simmer::SimChoices {
                    num_sim_plies: self.num_sim_plies.unwrap_or(usize::MAX),
                    report_win_prob: OBSERVE,
                    kept_leaves: &[],
                    packed: &self.spare_packed,
                    opponents_pass: opening.opponents_pass,
                },
            )?;
            arm.pristine.clone_from(arm.simmer.prepared_state());
            self.random = Some(arm);
        } else {
            self.random = None;
        }
        Ok(())
    }

    #[inline]
    fn prepare_again(
        game_config: &game_config::GameConfig,
        simmer: &mut simmer::Simmer<R, M, LEAN_ONLY>,
        (pristine, spare): (&mut game_state::GameState, &mut game_state::GameState),
        packed: &[simmer::KeptLeaves],
        num_sim_plies: usize,
    ) -> error::Returns<()> {
        let opponents_pass = simmer.opponents_pass();
        spare.clone_from(pristine);
        simmer.prepare(
            game_config,
            spare,
            &simmer::SimChoices {
                num_sim_plies,
                report_win_prob: OBSERVE,
                kept_leaves: &[],
                packed,
                opponents_pass,
            },
        )?;
        pristine.clone_from(simmer.prepared_state());
        Ok(())
    }

    // the caller's sim prepared again from its start as it was, but for the
    // plies a rollout plays, if given (none: every ply to the game's end), and
    // the leaves a player may hold, if given, in place of any it held (none of
    // them told to the random arm); the results so far kept, the change
    // counting from the next iteration on
    #[inline]
    pub fn reopen(
        &mut self,
        plies: Option<Option<usize>>,
        kept: Option<simmer::KeptLeaves>,
    ) -> error::Returns<()> {
        self.drop_midway();
        if let Some(plies) = plies {
            self.num_sim_plies = plies;
        }
        self.spare_packed.clear();
        self.spare_packed
            .extend_from_slice(self.simmer.kept_leaves());
        self.spare_packed.extend(kept);
        let num_sim_plies = self.num_sim_plies.unwrap_or(usize::MAX);
        Self::prepare_again(
            &self.game_config,
            &mut self.simmer,
            (&mut self.prepared_pristine, &mut self.spare_state),
            &self.spare_packed,
            num_sim_plies,
        )?;
        if let Some(arm) = &mut self.random {
            self.spare_packed.clear();
            self.spare_packed
                .extend_from_slice(arm.simmer.kept_leaves());
            Self::prepare_again(
                &self.game_config,
                &mut arm.simmer,
                (&mut arm.pristine, &mut self.spare_state),
                &self.spare_packed,
                num_sim_plies,
            )?;
        }
        Ok(())
    }

    // the sim run up to count more iterations, until stop says so before a
    // look (on no thread, before a rollout) or the pause given is raised in a
    // search, or, on no thread, a search's clock reads until, if given; an
    // iteration stop or until leaves midway goes on in the next run. Within
    // the memory given (none: no limit), its rollouts by the lean arm or the
    // other, pruning as prune says: by the budget, until one candidate is
    // left; else while a candidate runs; look called as resume_looking calls
    // it. The iterations run, and whether it ran out of memory (it then stops
    // where it was)
    #[inline]
    pub fn run_open(
        &mut self,
        valued: &[movegen::ValuedMove],
        (count, prune, memory, lean): (u64, Prune<'_>, Option<endgame::MemoryLimit>, bool),
        (pause, until): (
            Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
            Option<(endgame::Clock, std::time::Duration)>,
        ),
        mut stop: impl FnMut() -> bool,
        look: &mut Look<'_>,
    ) -> error::Returns<(u64, bool)> {
        let looks = match prune {
            Prune::Every(pruning) => Looks {
                prune: Prune::Every(pruning),
                cadence: pruning.every.get(),
                least: 1,
            },
            Prune::Off => Looks {
                prune: Prune::Off,
                cadence: PRUNE_CADENCE,
                least: 1,
            },
            Prune::Certain(doubt) => Looks {
                prune: Prune::Certain(doubt),
                cadence: PRUNE_CADENCE,
                least: 1,
            },
            Prune::Budget => BUDGET_LOOKS,
        };
        self.memory = memory;
        self.pause = pause.cloned();
        if lean != self.lean {
            self.drop_midway();
        }
        self.lean = lean;
        let search_until = |this: &mut Self, until| {
            this.simmer.search_until(until);
            if let Some(arm) = &mut this.random {
                arm.simmer.search_until(until);
            }
        };
        search_until(self, until);
        let start = self.iters_done;
        let end = start.saturating_add(count);
        let mut ran = Ok(false);
        while self.iters_done < end && self.candidates.len() >= looks.least && !stop() {
            if (self.memory.as_ref()).is_some_and(|memory| !memory.has_room(1)) {
                ran = Ok(true);
                break;
            }
            // a step at a time up to the next look or the next of every
            // PRUNE_CADENCE iterations, so that stop is asked that often
            let done = self.iters_done;
            let next = |cadence: u64| (done / cadence + 1) * cadence;
            let step = end.min(next(looks.cadence)).min(next(PRUNE_CADENCE)) - done;
            let budget = self.num_sim_iters;
            let before = done - start;
            let look = &mut |done, left| look(before + done, left);
            match self.run_iterations(valued, (budget, step), &looks, look, &mut stop) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) if is_out_of_memory(&e) => ran = Ok(true),
                Err(e) if simmer::is_paused(&e) => {}
                Err(e) => ran = Err(e),
            }
            break;
        }
        search_until(self, None);
        Ok((self.iters_done - start, ran?))
    }

    // whether the leader is the best, but for this chance of an error
    pub(crate) fn leader_is_certain(&self, doubt: f64) -> bool {
        let lead = leading(&self.candidates);
        let others = self.candidates.len().saturating_sub(1).max(1) as f64;
        let z = stitched_z(self.iters_done, doubt / others);
        (self.candidates.iter().enumerate()).all(|(at, candidate)| {
            let leader = &self.candidates[lead];
            at == lead
                || behind_paired(
                    &candidate.objectives,
                    candidate.first_iter,
                    &leader.objectives,
                    leader.first_iter,
                    z,
                )
        })
    }

    // the iterations run so far
    #[inline(always)]
    pub fn iterations(&self) -> u64 {
        self.iters_done
    }

    // what the chance to win weighs in a rollout's objective
    #[inline(always)]
    pub fn win_prob_weightage(&self) -> f64 {
        self.simmer.win_prob_weightage()
    }

    #[inline(always)]
    pub fn has_random(&self) -> bool {
        self.random.is_some()
    }

    pub fn sim_progress(&self, plays: &[movegen::ValuedMove]) -> sim::SimProgress {
        let running = self.candidates.len() as u64;
        let (exact_deals_done, exact_deals_total) = self.simmer.exact_progress().unwrap_or((0, 0));
        let mut progress = sim::SimProgress {
            exact_candidates_done: 0,
            exact_candidates_total: 0,
            exact_deals_done: exact_deals_done as u64,
            exact_deals_total: exact_deals_total as u64,
            rollouts_done: match self.midway {
                Some(Midway::Rollouts) => self.serial_rows.objective.len() as u64,
                Some(Midway::Random) => running,
                None => 0,
            },
            rollouts_total: running,
        };
        if self.simmer.values_deals() {
            for c in &self.candidates {
                let play = (&plays[c.play_index].play, c.challenged_off);
                if (self.simmer).is_valued(&self.game_config, &self.prepared_pristine, play) {
                    progress.exact_candidates_total += 1;
                    progress.exact_candidates_done +=
                        u64::from(self.simmer.exact_row(play).is_some());
                }
            }
        }
        progress
    }

    // lead_from is in millipoints
    #[inline]
    pub fn give_lead(&mut self, stream_id: u64, lead_from: f64) {
        if let Some((candidate, _)) = self.stream_mut(stream_id) {
            candidate.lead_from = lead_from;
        }
    }

    // the caller's id for the candidate of a stream
    #[inline]
    pub fn give_id(&mut self, stream_id: u64, id: Option<u32>) {
        if let Some((candidate, _)) = self.stream_mut(stream_id) {
            candidate.id = id;
        }
    }

    // sorts streams; one not in the sim is left out; in a caller's sim, one
    // resumed takes its place by when it joined
    #[inline]
    pub fn change_streams(&mut self, change: &sim::SimChange, streams: &mut [u64]) {
        streams.sort_unstable();
        let is_given = |c: &Candidate| streams.binary_search(&c.stream_id).is_ok();
        match change {
            sim::SimChange::Add => {}
            sim::SimChange::Remove => {
                let gone = (self.candidates.extract_if(.., |c| is_given(c)))
                    .chain(self.retired.extract_if(.., |c| is_given(c)));
                for candidate in gone {
                    let mut objectives = candidate.objectives;
                    objectives.clear();
                    self.spare_objectives.push(objectives);
                }
            }
            sim::SimChange::Pause => {
                (self.retired).extend(self.candidates.extract_if(.., |c| is_given(c)));
                for candidate in self.retired.iter_mut().filter(|c| is_given(c)) {
                    candidate.paused = true;
                }
            }
            sim::SimChange::Resume | sim::SimChange::Pin => {
                let pin = matches!(change, sim::SimChange::Pin);
                let from = self.candidates.len();
                (self.candidates)
                    .extend((self.retired).extract_if(.., |c| is_given(c) && !(pin && c.paused)));
                let random = self.random.is_some();
                for candidate in &mut self.candidates[from..] {
                    candidate.sit_out::<OBSERVE>(self.iters_done, random);
                    candidate.paused = false;
                }
                if self.open {
                    self.candidates.sort_unstable_by_key(|c| c.stream_id);
                }
                if pin {
                    let all = self.candidates.iter_mut().chain(&mut self.retired);
                    for candidate in all.filter(|c| is_given(c)) {
                        candidate.pinned = true;
                    }
                }
            }
            sim::SimChange::Unpin => {
                let all = self.candidates.iter_mut().chain(&mut self.retired);
                for candidate in all.filter(|c| is_given(c)) {
                    candidate.pinned = false;
                }
            }
        }
    }

    // none for a stream not in the sim
    #[inline(always)]
    fn is_in(&self, stream_id: u64) -> Option<bool> {
        if self.active_stream_ids().any(|id| id == stream_id) {
            Some(true)
        } else {
            (self.retired_stream_ids())
                .any(|id| id == stream_id)
                .then_some(false)
        }
    }

    // the candidate of a stream held out by the caller, its rollouts kept;
    // false for one already out or none
    #[inline]
    pub fn pause_stream(&mut self, stream_id: u64) -> bool {
        let was_in = self.is_in(stream_id);
        self.change_streams(&sim::SimChange::Pause, &mut [stream_id]);
        was_in == Some(true)
    }

    // the candidate of a stream rolled out again from the next iteration on,
    // its rollouts kept; in a caller's sim, in its place among the candidates
    // by when it joined; false for one in already or none
    #[inline]
    pub fn resume_stream(&mut self, stream_id: u64) -> bool {
        let was_in = self.is_in(stream_id);
        self.change_streams(&sim::SimChange::Resume, &mut [stream_id]);
        was_in == Some(false)
    }

    // the candidate of a stream gone, its rollouts forgotten
    #[inline]
    pub fn remove_stream(&mut self, stream_id: u64) -> bool {
        let was_in = self.is_in(stream_id);
        self.change_streams(&sim::SimChange::Remove, &mut [stream_id]);
        was_in.is_some()
    }

    // the candidate of a stream retired again for its results; false for a
    // stream not in the sim
    #[inline]
    pub fn unpin_stream(&mut self, stream_id: u64) -> bool {
        match self.stream_mut(stream_id) {
            Some((candidate, _)) => {
                candidate.pinned = false;
                true
            }
            None => false,
        }
    }

    // the first to join if there are more
    #[inline]
    pub fn find_candidate(
        &self,
        plays: &[movegen::ValuedMove],
        (play, challenged_off): (&movegen::Play, bool),
    ) -> Option<(u64, sim::SimState)> {
        let running = self.candidates.iter().map(|c| (c, true));
        (running.chain(self.retired.iter().map(|c| (c, false))))
            .filter(|(c, _)| {
                c.challenged_off == challenged_off && plays[c.play_index].play == *play
            })
            .min_by_key(|(c, _)| c.stream_id)
            .map(|(c, running)| (c.stream_id, c.standing(running)))
    }

    // the candidates of a caller's sim in the order they joined, each with its
    // play and static equity as plays (the move generator's) holds it; order,
    // the memory a caller asking again keeps
    #[inline]
    pub fn sim_candidates<'b>(
        &'b self,
        plays: &'b [movegen::ValuedMove],
        order: &'b mut Vec<(u64, usize, bool)>,
    ) -> impl Iterator<Item = OpenCandidate<'b>> + 'b {
        order.clear();
        order.extend((self.candidates.iter().enumerate()).map(|(at, c)| (c.stream_id, at, true)));
        order.extend((self.retired.iter().enumerate()).map(|(at, c)| (c.stream_id, at, false)));
        order.sort_unstable_by_key(|&(stream_id, ..)| stream_id);
        order.iter().map(move |&(_, at, running)| {
            let c = if running {
                &self.candidates[at]
            } else {
                &self.retired[at]
            };
            let valued = &plays[c.play_index];
            OpenCandidate {
                stream_id: c.stream_id,
                id: c.id,
                play: &valued.play,
                challenged_off: c.challenged_off,
                static_equity: f64::from(valued.equity.raw()) / f64::from(equity::SCALE),
                state: c.standing(running),
                pinned: c.pinned,
                first_iter: c.first_iter,
                wins: &c.wins,
                equities: &c.equities,
                objective: &c.stats,
                equity: &c.equity_stats,
                spread: &c.spread_stats,
                leaves: &c.leaves_stats,
                win: &c.win_rate_stats,
                plies: &c.plies,
                moves: &c.moves,
                random_wins: &c.random_wins,
                random_equities: &c.random_equities,
                exact: (self.simmer.exact_row((&valued.play, c.challenged_off))).flatten(),
            }
        })
    }

    #[inline]
    pub fn resume(
        &mut self,
        valued: &[movegen::ValuedMove],
        extra_iters: u64,
    ) -> error::Returns<()> {
        self.resume_looking(valued, extra_iters, &mut |_, _| {
            Ok(std::time::Duration::ZERO)
        })
    }

    // as resume, calling look at each look and at the end with the iterations
    // done so far of these and the candidates still in, so that a caller
    // watching the sim need not resume it a look at a time (a run on threads
    // starts them once for all its looks)
    // the candidates still in, their results forgotten, run count more
    // iterations unpruned, so that the pick is of those iterations alone; as
    // many as the turn's time allows, and where it allows none, their results
    // stand
    #[inline]
    pub fn fresh_stage(
        &mut self,
        valued: &[movegen::ValuedMove],
        count: u64,
    ) -> error::Returns<()> {
        if self.candidates.len() < 2 {
            return Ok(());
        }
        let none = stats::Stats::new;
        self.first_stats.clear();
        for c in &mut self.candidates {
            self.first_stats.push([
                std::mem::replace(&mut c.stats, none()),
                std::mem::replace(&mut c.equity_stats, none()),
                std::mem::replace(&mut c.win_rate_stats, none()),
            ]);
        }
        let start = self.iters_done;
        let looks = Looks {
            prune: Prune::Off,
            cadence: PRUNE_CADENCE,
            least: 2,
        };
        let budget = self.num_sim_iters;
        let look = &mut |_, _| Ok(std::time::Duration::ZERO);
        self.run_iterations(valued, (budget, count), &looks, look, &mut || false)?;
        if self.iters_done == start && self.turn_time_up() {
            for (c, first) in self.candidates.iter_mut().zip(self.first_stats.drain(..)) {
                [c.stats, c.equity_stats, c.win_rate_stats] = first;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn resume_looking(
        &mut self,
        valued: &[movegen::ValuedMove],
        extra_iters: u64,
        look: &mut Look<'_>,
    ) -> error::Returns<()> {
        let budget = self.num_sim_iters;
        let looks = &BUDGET_LOOKS;
        self.run_iterations(valued, (budget, extra_iters), looks, look, &mut || false)?;
        Ok(())
    }
}

impl<
    'a,
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
    R: rand::Rng + SeedableRng + simmer::CopyState + Send + Sync + 'static,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
> Simmer<'a, N, L, true, R, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    <endgame::Arm<LEAN_ONLY> as simmer::DefaultSlot<M>>::Slot: Send + 'static,
{
    // the candidate of a stream rolled out on the iterations the sim ran that
    // it did not (those before it joined, and those it sat out), each on the
    // draws the iteration's index alone gives, so that its rollouts are those
    // of a candidate that was in the sim from the first; its rollouts then
    // begin at iteration 1, aligned with every other candidate's. At most max,
    // until stop says so: how many it was rolled out on, and what stopped it
    // short (none: none is left); none for a stream not in the sim
    #[inline]
    pub fn top_up_stream(
        &mut self,
        valued: &[movegen::ValuedMove],
        stream_id: u64,
        max: u64,
        stop: impl FnMut() -> bool,
    ) -> error::Returns<Option<(u64, Option<sim::SimStop>)>> {
        self.drop_midway();
        // put back below, whatever comes of its rollouts
        let Some((slot, _)) = self.stream_mut(stream_id) else {
            return Ok(None);
        };
        let apart = Candidate::fresh(slot.play_index, stream_id, 1, Vec::new());
        let mut candidate = std::mem::replace(slot, apart);
        let play = &valued[candidate.play_index].play;
        let (rolled, result) = if LEAN_ONLY || self.lean {
            self.top_up_candidate::<true>(play, &mut candidate, max, stop)
        } else {
            self.top_up_candidate::<false>(play, &mut candidate, max, stop)
        };
        self.simmer.restore_prepared(&self.prepared_pristine);
        candidate.stats = stats::Stats::new();
        candidate.equity_stats = stats::Stats::new();
        candidate.win_rate_stats = stats::Stats::new();
        for ((&objective, &equity), &win) in (candidate.objectives.iter())
            .zip(&candidate.equities)
            .zip(&candidate.wins)
        {
            if !objective.is_nan() {
                candidate.stats.update(objective);
                candidate.equity_stats.update(equity);
                candidate.win_rate_stats.update(win);
            }
        }
        if let Some((slot, _)) = self.stream_mut(stream_id) {
            *slot = candidate;
        }
        match result {
            Ok(stop) => Ok(Some((rolled, stop))),
            Err(e) if is_out_of_memory(&e) => Ok(Some((rolled, Some(sim::SimStop::Memory)))),
            Err(e) => Err(e),
        }
    }

    #[inline(always)]
    fn top_up_candidate<const LEAN: bool>(
        &mut self,
        play: &movegen::Play,
        candidate: &mut Candidate,
        max: u64,
        mut stop: impl FnMut() -> bool,
    ) -> (u64, error::Returns<Option<sim::SimStop>>) {
        let end = self.iters_done as usize;
        let memory = self.memory.as_ref();
        let shift = (candidate.first_iter - 1) as usize;
        let want = (candidate.objectives.len() + shift).max(end);
        let random = self.random.is_some();
        let mut lists = [
            &mut candidate.objectives,
            &mut candidate.wins,
            &mut candidate.equities,
            &mut candidate.random_wins,
            &mut candidate.random_equities,
        ];
        let lists = if random {
            &mut lists[..]
        } else {
            &mut lists[..3]
        };
        if !(lists.iter_mut()).all(|list| {
            let more = want.saturating_sub(list.len());
            endgame::room_in(memory, list, more).is_ok()
        }) || Theirs::keep(&mut self.theirs, &self.game_config, self.their_kwg.as_ref()).is_err()
        {
            return (0, Err(out_of_memory()));
        }
        for list in lists {
            list.resize(want, f64::NAN);
            list.rotate_right(shift);
        }
        candidate.first_iter = 1;
        self.simmer.begin_within(self.memory.clone(), None);
        if let Some(arm) = &mut self.random {
            arm.simmer.begin_within(self.memory.clone(), None);
        }
        let late = self.late_graph.as_ref().map(|(late, tables, kad)| {
            movegen::Vocab::with_parts(late, kad.clone(), Some(tables.clone()))
        });
        let rows_of = RowsOf {
            game_config: &self.game_config,
            graphs: &self.graphs,
            klv: &self.rollout_klv,
            win_pct_table: self.win_pct_table.as_deref(),
            decision_seed: self.decision_seed,
            late_graph: None,
            memory: self.memory.clone(),
            pause: None,
            plies: self.num_sim_plies.unwrap_or(usize::MAX),
            part: (self.part, self.parts),
            stratified: self.stratified,
            to_win: self.to_win,
        };
        let rack_size = usize::from(self.game_config.rack_size());
        let of_players = (
            usize::from(self.prepared_pristine.turn),
            usize::from(self.game_config.num_players()),
        );
        let rows = &mut self.serial_rows;
        let mut rolled = 0;
        let result = (|| {
            for at in 0..end {
                if !candidate.objectives[at].is_nan() {
                    continue;
                }
                if rolled >= max {
                    return Ok(Some(sim::SimStop::Iterations));
                }
                if stop() {
                    return Ok(Some(sim::SimStop::Time));
                }
                rows.clear();
                if !rows.room_for::<true>(memory, 1, (self.to_win, random)) {
                    return Err(out_of_memory());
                }
                rows_of.push_iteration::<true, LEAN, R, M, LEAN_ONLY>(
                    (
                        &mut self.simmer,
                        &self.prepared_pristine,
                        self.random.as_mut(),
                    ),
                    at as u64 + 1,
                    std::iter::once((play, candidate.challenged_off)),
                    late.as_ref(),
                    (&mut *rows, self.theirs.as_mut()),
                    (&mut None, &mut || false),
                )?;
                let more = rows.num_plies[0].saturating_sub(candidate.plies.len());
                if endgame::room_in(memory, &mut candidate.plies, more).is_err() {
                    return Err(out_of_memory());
                }
                candidate.objectives[at] = rows.objective[0];
                candidate.equities[at] = rows.equity[0];
                candidate.wins[at] = rows.win_rate[0];
                if random {
                    candidate.random_wins[at] = rows.random_win_rate[0];
                    candidate.random_equities[at] = rows.random_equity[0];
                }
                candidate.take_plies(
                    (rows.points[0], rows.leaves[0]),
                    &rows.plies,
                    rack_size,
                    of_players,
                );
                let dim = self.game_config.board_layout().dim();
                candidate.take_moves(&rows.moves, (dim, rack_size), memory);
                rolled += 1;
            }
            Ok(None)
        })();
        (rolled, result)
    }
}

impl<
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
> MovePicker<'_, N, L, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    <endgame::Arm<LEAN_ONLY> as simmer::DefaultSlot<M>>::Slot: Send + 'static,
{
    #[inline(always)]
    pub fn pick_a_move(
        &mut self,
        filtered_movegen: &mut move_filter::GenMoves<'_>,
        move_generator: &mut M,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        rack: &[u8],
    ) -> error::Returns<()>
    where
        N: Sync,
        L: Sync,
    {
        self.pick_a_move_after(
            filtered_movegen,
            move_generator,
            board_snapshot,
            game_state,
            rack,
            (None, &mut infer::Carried::default()),
        )
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn pick_a_move_after_with_preempty(
        &mut self,
        filtered_movegen: &mut move_filter::GenMoves<'_>,
        move_generator: &mut M,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        rack: &[u8],
        (last, carried, mode): (Option<LastMove<'_>>, &mut infer::Carried, &PreemptyMode),
    ) -> error::Returns<()> {
        self.pick_a_move_with_preempty(
            filtered_movegen,
            move_generator,
            board_snapshot,
            game_state,
            rack,
            (Opponents::Infer(last, carried), mode),
        )
    }

    // as pick_a_move_after_with_preempty, a sim dealing the opponents as
    // opponents says
    #[cfg(not(target_family = "wasm"))]
    pub fn pick_a_move_with_preempty(
        &mut self,
        filtered_movegen: &mut move_filter::GenMoves<'_>,
        move_generator: &mut M,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        rack: &[u8],
        (mut opponents, mode): (Opponents<'_, '_>, &PreemptyMode),
    ) -> error::Returns<()> {
        let enabled = !matches!(mode, PreemptyMode::Off);
        let bag = game_state.bag.len();
        let game_config = board_snapshot.game_config;
        if enabled
            && crate::preempty::applies(game_config, bag)
            && (!matches!(self, MovePicker::Simmer(_))
                || matches!(mode, PreemptyMode::WithSimmerRoot))
        {
            if let Opponents::Infer(_, carried) = &mut opponents {
                carried.clear();
            }
            let dynamic = match self {
                MovePicker::Dynamic(leaves) => Some(leaves.clone()),
                MovePicker::Simmer(simmer) => simmer.dynamic_root.clone(),
                MovePicker::Positional(positional) => positional.dynamic_leaves.clone(),
                _ => None,
            };
            move_generator.gen_by(
                filtered_movegen,
                &movegen::GenMovesParams {
                    board_snapshot,
                    rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: dynamic,
                },
            )?;
            if let MovePicker::Deft(deft) = self {
                let (term, scratch) = deft.term_and_scratch(game_config);
                if let Some(term) = term {
                    term.add_to(
                        game_config,
                        &game_state.board_tiles,
                        move_generator.plays_mut(),
                        scratch,
                    )?;
                }
            }
            if let MovePicker::Simmer(simmer) = self
                && let Some(term) = &simmer.positional
            {
                let (board_after, reach) = &mut simmer.positional_buffers;
                term.add_to_plays(
                    game_config,
                    &game_state.board_tiles,
                    move_generator.plays_mut(),
                    (board_after, reach),
                )?;
            }
            if let MovePicker::Positional(positional) = self {
                let Positional { term, scratch, .. } = &mut **positional;
                term.add_to(
                    game_config,
                    &game_state.board_tiles,
                    move_generator.plays_mut(),
                    scratch_of(scratch, game_config),
                )?;
            }
            return crate::preempty::pick_generated::<N, L, M>(
                move_generator.plays_mut(),
                board_snapshot,
                rack,
                bag,
            );
        }
        if enabled && let MovePicker::Simmer(simmer) = self {
            simmer.simmer.set_preempty(Some(filtered_movegen));
        }
        let picked = self.pick_a_move_for(
            filtered_movegen,
            move_generator,
            board_snapshot,
            game_state,
            rack,
            opponents,
        );
        if enabled && let MovePicker::Simmer(simmer) = self {
            simmer.simmer.set_preempty(None);
        }
        picked
    }

    // as pick_a_move, given the opponent's last move: a sim then draws their
    // rack from what that move says they kept, as the shell's sims do (with
    // two players; the other pickers do not read it, nor does any in a game
    // that infers rack by rack); carried is left holding what that inference
    // carries to the watcher's next (nothing, if it made none)
    #[inline(always)]
    pub fn pick_a_move_after(
        &mut self,
        filtered_movegen: &mut move_filter::GenMoves<'_>,
        move_generator: &mut M,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        rack: &[u8],
        (last, carried): (Option<LastMove<'_>>, &mut infer::Carried),
    ) -> error::Returns<()>
    where
        N: Sync,
        L: Sync,
    {
        self.pick_a_move_for(
            filtered_movegen,
            move_generator,
            board_snapshot,
            game_state,
            rack,
            Opponents::Infer(last, carried),
        )
    }

    // as pick_a_move, a sim dealing the opponents as opponents says
    pub fn pick_a_move_for(
        &mut self,
        filtered_movegen: &mut move_filter::GenMoves<'_>,
        move_generator: &mut M,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        rack: &[u8],
        mut opponents: Opponents<'_, '_>,
    ) -> error::Returns<()>
    where
        N: Sync,
        L: Sync,
    {
        if let Opponents::Infer(_, carried) = &mut opponents {
            carried.clear();
        }
        match self {
            MovePicker::Hasty => {
                move_generator.gen_by(
                    filtered_movegen,
                    &movegen::GenMovesParams {
                        board_snapshot,
                        rack,
                        max_gen: 1,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    },
                )?;
            }
            MovePicker::Dynamic(dynamic_leaves) => {
                move_generator.gen_by(
                    filtered_movegen,
                    &movegen::GenMovesParams {
                        board_snapshot,
                        rack,
                        max_gen: 1,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: Some(dynamic_leaves.clone()),
                    },
                )?;
            }
            MovePicker::Simmer(simmer) => {
                let t0 =
                    (!simmer.quiet || simmer.turn_time.is_some()).then(std::time::Instant::now);
                gen_simmer_field(
                    filtered_movegen,
                    move_generator,
                    &movegen::GenMovesParams {
                        board_snapshot,
                        rack,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        max_gen: SIMMER_FIELD,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: simmer.dynamic_root.clone(),
                    },
                    simmer.positional.as_ref().map(|term| {
                        let (board_after, reach) = &mut simmer.positional_buffers;
                        (term, (board_after, reach))
                    }),
                )?;
                let budget =
                    (simmer.num_sim_iters).ok_or("a sim begun by its caller picks no move")?;
                let result = match opponents {
                    Opponents::Infer(last, carried) => {
                        // the leaves inferred from the last move, of the
                        // player before the mover, packed and shared with the
                        // simmer, not copied; none for a player alone, whose
                        // last move was its own
                        let players = game_state.players.len();
                        let turn = usize::from(game_state.turn);
                        let before = (turn + players - 1) % players;
                        let infers = before != turn && !M::infers_by_rack();
                        let inferred = match last.filter(|_| infers) {
                            Some(last) => {
                                simmer.infer_kept(rack, last, Some(carried))?;
                                Some(simmer::KeptLeaves {
                                    player: before as u8,
                                    leaves: simmer.inferred.clone(),
                                    racks: simmer.exchanged.clone(),
                                })
                            }
                            None => None,
                        };
                        simmer.turn_clock = t0.zip(simmer.turn_time);
                        simmer.begin_decision_of(
                            move_generator.plays(),
                            game_state,
                            budget,
                            &[],
                            inferred.as_slice(),
                        )
                    }
                    // begun with no iterations, then run as many as the budget
                    // with the caller's look, as begin_decision_of runs them
                    // unlooked
                    Opponents::Given(kept, packed, look) => {
                        simmer.turn_clock = t0.zip(simmer.turn_time);
                        simmer
                            .begin_decision_of(move_generator.plays(), game_state, 0, kept, packed)
                            .and_then(|()| {
                                simmer.resume_looking(move_generator.plays(), budget, look)
                            })
                    }
                };
                let result = result.and_then(|()| match simmer.fresh {
                    Some(count) => simmer.fresh_stage(move_generator.plays(), count),
                    None => Ok(()),
                });
                simmer.turn_clock = None;
                result?;
                if !simmer.quiet
                    && let Some(t0) = t0
                    && let Some(top) = simmer.candidates.get(leading(&simmer.candidates))
                {
                    const Z: f64 = 1.96; // 95% confidence interval
                    writeln!(
                        std::io::stdout(),
                        "top candidate mean = {} (sd={} count={} range {}..{}) took {:?}",
                        top.stats.mean(),
                        top.stats.standard_deviation(),
                        top.stats.count(),
                        top.stats.ci_max(-Z),
                        top.stats.ci_max(Z),
                        t0.elapsed(),
                    )
                    .ok();
                }
                if simmer.turn_time.is_some() {
                    simmer.timed_decisions += 1;
                    if simmer.iters_done == 0 && simmer.candidates.len() > 1 {
                        simmer.decisions_without_rollouts += 1;
                    }
                }
                let winner_play_index = if simmer.turn_time.is_some() && simmer.iters_done == 0 {
                    Some(0)
                } else if simmer.to_win {
                    top_candidate_play_index_to_win(&simmer.candidates)
                } else {
                    top_candidate_play_index_by_mean(&simmer.candidates)
                }
                .ok_or("no move to pick from")?;
                move_generator.plays_mut().swap(0, winner_play_index);
                move_generator.plays_mut().truncate(1);
            }
            MovePicker::Deft(deft) => {
                let game_config = board_snapshot.game_config;
                let window = deft.window;
                let (positional, scratch) = deft.term_and_scratch(game_config);
                // every move once the bag holds a rack or less
                let late = game_state.bag.len() <= game_config.rack_size() as usize;
                gen_within(
                    filtered_movegen,
                    move_generator,
                    board_snapshot,
                    (rack, game_state.current_player().num_exchanges),
                    ((!late).then_some(window), 0),
                    positional.map(|term| (term, (&mut scratch.after, &mut scratch.reach))),
                )?;
                let plays = move_generator.plays();
                let fewest = lane_pick(
                    game_config,
                    &game_state.board_tiles,
                    plays,
                    window,
                    &mut scratch.after,
                );
                let pick = winning_out(game_config, game_state, plays)
                    .or_else(|| one_in_the_bag(game_config, game_state, plays, fewest));
                let found = match pick {
                    Some(_) => None,
                    None => out_in_two(board_snapshot, game_state, plays, fewest, scratch)?,
                };
                match found {
                    // out in two's move need not be among those generated; its
                    // equity here is its score
                    Some(play) => {
                        let equity = equity::Equity::new(play_score(&play) as i32);
                        move_generator.plays_mut().clear();
                        move_generator
                            .plays_mut()
                            .push(movegen::ValuedMove { equity, play });
                    }
                    None => {
                        move_generator.plays_mut().swap(0, pick.unwrap_or(fewest));
                        move_generator.plays_mut().truncate(1);
                    }
                }
            }
            MovePicker::Positional(positional) => {
                let game_config = board_snapshot.game_config;
                let Positional {
                    dynamic_leaves,
                    term,
                    scratch,
                } = &mut **positional;
                move_generator.gen_by(
                    filtered_movegen,
                    &movegen::GenMovesParams {
                        board_snapshot,
                        rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: dynamic_leaves.clone(),
                    },
                )?;
                term.add_to(
                    game_config,
                    &game_state.board_tiles,
                    move_generator.plays_mut(),
                    scratch_of(scratch, game_config),
                )?;
                move_generator.plays_mut().truncate(1);
            }
        }
        Ok(())
    }
}

#[inline(always)]
pub fn checked_rounded_millipoints(value: f64) -> error::Returns<i32> {
    let value = value.round();
    if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value) {
        Ok(value as i32)
    } else {
        Err(format!(
            "{value} {} does not fit in i32",
            crate::text::plural(&value, "millipoint", "millipoints")
        )
        .into())
    }
}

#[derive(Clone, clap::ValueEnum)]
pub enum PlayerPicker {
    Hasty,
    Dynamic,
    Simmer,
    SimmerDynamicRoot, // a simmer whose field is ranked by dynamic leaves
    Deft,
}

#[inline]
pub fn picker_name(picker: PlayerPicker) -> &'static str {
    match picker {
        PlayerPicker::Hasty => "hasty",
        PlayerPicker::Dynamic => "dynamic",
        PlayerPicker::Simmer => "simmer",
        PlayerPicker::SimmerDynamicRoot => "simmer-dynamic-root",
        PlayerPicker::Deft => "deft",
    }
}

#[derive(Clone, PartialEq, clap::ValueEnum)]
pub enum BotChallenge {
    Always,
    Never,
    Advantage,
}

// how a player picks its moves once the bag is empty, when not as its own
// picker: solve solves the position (solved_move), which its caller does
#[derive(Clone, clap::ValueEnum)]
pub enum EndPicker {
    Hasty,
    Deft,
    Solve,
}

// the picker a player hands over to once the bag is empty, deft within window;
// none for a solve, which is its caller's
#[inline]
pub fn end_picker<'a, N: kwg::Node, L: kwg::Node, M: movegen::Moves, const LEAN_ONLY: bool>(
    endgame: EndPicker,
    window: i32,
) -> Option<MovePicker<'a, N, L, M, LEAN_ONLY>>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    match endgame {
        EndPicker::Hasty => Some(MovePicker::Hasty),
        EndPicker::Deft => Some(MovePicker::Deft(Deft::new(window, None))),
        EndPicker::Solve => None,
    }
}

pub struct PlayerParams<'a> {
    pub dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>,
    pub simmer_params: SimmerParams<'a>,
    pub deft_window: i32,
}

#[inline]
pub fn player_picker<
    'a,
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
>(
    picker: PlayerPicker,
    game_config: &'a std::sync::Arc<game_config::GameConfig>,
    vocab: &'a movegen::Vocab<N>,
    klv: &'a std::sync::Arc<klv::Klv<L>>,
    PlayerParams {
        dynamic_leaves,
        simmer_params,
        deft_window,
    }: PlayerParams<'a>,
) -> MovePicker<'a, N, L, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    // the player's positional term, which every picker takes
    let SimmerParams {
        num_sim_iters,
        num_sim_plies,
        sim_threads,
        win_pct_table,
        quiet,
        memory,
        positional,
        dynamic_root: _,
        turn_time,
        endgame_search,
        emptying_search,
        exact_emptying,
        exact_split,
        to_win,
        infer_leaves,
        fresh,
    } = simmer_params;
    match (picker.clone(), positional) {
        (PlayerPicker::Hasty, None) => MovePicker::Hasty,
        (PlayerPicker::Hasty, Some(term)) => {
            MovePicker::Positional(Box::new(Positional::new(None, term)))
        }
        (PlayerPicker::Deft, positional) => MovePicker::Deft(Deft::new(deft_window, positional)),
        (PlayerPicker::Dynamic, None) => MovePicker::Dynamic(dynamic_leaves.unwrap()),
        (PlayerPicker::Dynamic, Some(term)) => MovePicker::Positional(Box::new(Positional::new(
            Some(dynamic_leaves.unwrap()),
            term,
        ))),
        // reseeded before each of its turns, so its first generator is fixed
        // rather than drawn from the system
        (PlayerPicker::Simmer | PlayerPicker::SimmerDynamicRoot, positional) => {
            let simmer = Simmer::with_rng(
                game_config,
                vocab,
                klv,
                SimmerParams {
                    num_sim_iters,
                    num_sim_plies,
                    sim_threads,
                    win_pct_table,
                    quiet,
                    memory,
                    positional,
                    dynamic_root: match picker {
                        PlayerPicker::SimmerDynamicRoot => Some(dynamic_leaves.unwrap()),
                        _ => None,
                    },
                    turn_time,
                    endgame_search,
                    emptying_search,
                    exact_emptying,
                    exact_split,
                    to_win,
                    infer_leaves,
                    fresh,
                },
                simmer::DefaultRng::seed_from_u64(0),
            );
            MovePicker::Simmer(Box::new(simmer))
        }
    }
}

// a bot: how one player picks its moves, and its settings, each as the leave
// program's compare task takes it for a player (there with a p1- or p2-
// prefix)
#[derive(Clone, clap::Parser)]
#[command(name = "bot")]
#[command(arg(crate::twin!(rollout_pool, "no-rollout-pool")))]
#[command(arg(crate::twin!(preempty, "no-preempty")))]
#[command(arg(crate::twin!(preempty_final, "no-preempty-final")))]
#[command(arg(crate::twin!(to_win, "no-to-win")))]
#[command(after_help = crate::flags::TWINS_HELP)]
pub struct BotArgs {
    #[arg(value_enum, default_value_t = PlayerPicker::Hasty, help = "how the player picks its moves")]
    pub picker: PlayerPicker,
    #[arg(
        long = "winpct",
        value_name = "TABLE",
        value_hint = clap::ValueHint::FilePath,
        help = "the player reads unfinished games' win chances from this win% table"
    )]
    pub win_pct: Option<std::path::PathBuf>,
    #[arg(
        long,
        default_value_t = DEFAULT_NUM_SIM_PLIES as u8,
        help = "the moves the player's simmer plays out after each candidate"
    )]
    pub plies: u8,
    #[arg(
        long,
        default_value_t = DEFAULT_NUM_SIM_ITERS,
        help = "the rollouts the player's simmer makes for each move it picks"
    )]
    pub iters: u64,
    #[arg(
        long,
        help = "the time the player's simmer may take for each move it picks, and its solve once the bag is empty, in ms"
    )]
    pub time_ms: Option<std::num::NonZeroU64>,
    #[arg(
        long,
        help = "the player's simmer values its rollouts' leaves by drawing from the tiles unseen at its decision (needs a --full table)"
    )]
    #[arg(overrides_with = "rollout_pool_twin")]
    pub rollout_pool: bool,
    #[arg(
        long,
        help = "the player values each move that empties the bag over every draw, less the opponent's best out play then"
    )]
    #[arg(overrides_with = "preempty_twin")]
    pub preempty: bool,
    #[arg(
        long,
        help = "use the pre-empty pick for the player's final simmer pick too"
    )]
    #[arg(overrides_with = "preempty_final_twin")]
    pub preempty_final: bool,
    #[arg(
        long,
        help = "the player's simmer plays for the most wins, then the best mean spread"
    )]
    #[arg(overrides_with = "to_win_twin")]
    pub to_win: bool,
    #[arg(
        long,
        value_name = "POINTS",
        help = "the player, when deft, takes among its moves within POINTS of its best the one leaving the fewest bingo lanes [default: 1]"
    )]
    pub window: Option<f64>,
    #[arg(
        long,
        value_name = "FILE",
        value_hint = clap::ValueHint::FilePath,
        help = "the player adds to each of its moves' equity the positional term of this values file"
    )]
    pub positional: Option<std::path::PathBuf>,
    #[arg(
        long,
        value_enum,
        value_name = "PICKER",
        help = "the player picks its moves as this picker would once the bag is empty (solve: the solved position's move, within --time-ms if given; stopped, the best move it found, else its own picker's) [default: as its own]"
    )]
    pub endgame: Option<EndPicker>,
    // the lowest level move_filter::Tilt::tilt_by_rng draws a tilt for: below
    // it, the range it draws from, TILT_DENOM / 2 less 102 a level up to
    // TILT_DENOM, is empty
    #[arg(
        long,
        value_name = "LEVEL",
        allow_negative_numbers = true,
        value_parser = clap::value_parser!(i8).range(-5..),
        help = "the player's own move generation finds only the words a tilt at this level lets it (move_filter::Tilt), drawn again each turn"
    )]
    pub tilt: Option<i8>,
    #[arg(
        long,
        value_name = "N",
        help = "the player's simmer, after its rollouts, runs the candidates left N more rollouts and picks by those alone"
    )]
    pub fresh: Option<u64>,
    #[arg(
        long,
        value_enum,
        default_value_t = BotChallenge::Always,
        help = "the player challenges the last move of a player that is not a bot: always, never, or only when the move has a word its lexicon lacks and, counting the points, its own best move, and the other player's likely reply, taking the move back is no worse for the player than letting it stand"
    )]
    pub challenge: BotChallenge,
}

impl BotArgs {
    // the hasty bot's settings, as leave takes them with no flag
    pub fn hasty() -> Self {
        Self {
            picker: PlayerPicker::Hasty,
            win_pct: None,
            plies: DEFAULT_NUM_SIM_PLIES as u8,
            iters: DEFAULT_NUM_SIM_ITERS,
            time_ms: None,
            rollout_pool: false,
            preempty: false,
            preempty_final: false,
            to_win: false,
            window: None,
            positional: None,
            endgame: None,
            tilt: None,
            fresh: None,
            challenge: BotChallenge::Never,
        }
    }
}

impl BotArgs {
    // whether the player is deft at some point, and so takes a window
    #[inline(always)]
    pub fn ever_deft(&self) -> bool {
        matches!(self.picker, PlayerPicker::Deft) || matches!(self.endgame, Some(EndPicker::Deft))
    }

    // whether the player is hasty throughout
    #[inline(always)]
    pub fn hasty_throughout(&self) -> bool {
        matches!(self.picker, PlayerPicker::Hasty)
            && matches!(self.endgame, None | Some(EndPicker::Hasty))
    }

    #[inline(always)]
    pub fn simmer(&self) -> bool {
        matches!(
            self.picker,
            PlayerPicker::Simmer | PlayerPicker::SimmerDynamicRoot
        )
    }

    // a deft player's window, in points to milli-points: 1 point unless given,
    // and given for no player that is never deft
    pub fn deft_window(&self) -> error::Returns<i32> {
        if self.window.is_some() && !self.ever_deft() {
            return Err("a window is for a player that is deft at some point".into());
        }
        match self.window {
            None => Ok(DEFAULT_DEFT_WINDOW),
            Some(w) if w.is_finite() && w >= 0.0 => {
                checked_rounded_millipoints(w * f64::from(equity::SCALE))
            }
            Some(_) => Err("a deft player's window is points, 0 or more".into()),
        }
    }

    pub fn preempty_mode(&self) -> error::Returns<PreemptyMode> {
        let mode = if self.preempty_final {
            PreemptyMode::WithSimmerRoot
        } else if self.preempty {
            PreemptyMode::Static
        } else {
            PreemptyMode::Off
        };
        if cfg!(target_family = "wasm") && !matches!(mode, PreemptyMode::Off) {
            return Err("the pre-empty pick requires a native build".into());
        }
        Ok(mode)
    }

    // the time the player's simmer, and its solve, may take for each move
    pub fn turn_time(&self) -> error::Returns<Option<std::time::Duration>> {
        if self.time_ms.is_some() && !self.simmer() && !self.solves() {
            return Err("a decision time budget requires a simmer picker or a solve".into());
        }
        Ok(self
            .time_ms
            .map(|ms| std::time::Duration::from_millis(ms.get())))
    }

    // what only a simmer takes
    pub fn check_simmer_settings(&self) -> error::Returns<()> {
        if self.rollout_pool && !self.simmer() {
            return Err("a rollout pool requires a simmer picker".into());
        }
        Ok(())
    }

    // whether the player values its leaves dynamically, at its root or
    // throughout, and so needs the full racks' values
    #[inline(always)]
    pub fn dynamic(&self) -> bool {
        matches!(
            self.picker,
            PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot
        )
    }

    // the picker the player moves with, made by player_picker of its settings
    // and of the tables its caller read for them
    pub fn move_picker<
        'a,
        N: kwg::Node + Send + Sync + 'static,
        L: kwg::Node + Send + Sync + 'static,
        M: movegen::Moves,
        const LEAN_ONLY: bool,
    >(
        &self,
        game_config: &'a std::sync::Arc<game_config::GameConfig>,
        vocab: &'a movegen::Vocab<N>,
        klv: &'a std::sync::Arc<klv::Klv<L>>,
        tables: BotTables<'a>,
    ) -> error::Returns<MovePicker<'a, N, L, M, LEAN_ONLY>>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        Ok(player_picker(
            self.picker.clone(),
            game_config,
            vocab,
            klv,
            PlayerParams {
                dynamic_leaves: tables.dynamic_leaves,
                simmer_params: SimmerParams {
                    num_sim_iters: self.iters,
                    num_sim_plies: self.plies.into(),
                    sim_threads: tables.sim_threads,
                    win_pct_table: tables.win_pct_table,
                    quiet: tables.quiet,
                    memory: tables.memory,
                    positional: tables.positional,
                    dynamic_root: None,
                    turn_time: self.turn_time()?,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                    to_win: self.to_win,
                    infer_leaves: tables.infer_leaves,
                    fresh: self.fresh,
                },
                deft_window: self.deft_window()?,
            },
        ))
    }

    // how the player's own moves are generated: through a tilt at its level,
    // which tilt_by_rng draws again each turn, else unfiltered
    pub fn gen_moves<N: kwg::Node>(
        &self,
        game_config: &game_config::GameConfig,
        kwg: &kwg::Kwg<N>,
    ) -> move_filter::GenMoves<'static> {
        match self.tilt {
            None => move_filter::GenMoves::Unfiltered,
            Some(bot_level) => move_filter::GenMoves::Tilt {
                tilt: move_filter::Tilt::new(
                    game_config,
                    kwg,
                    move_filter::Tilt::length_importances(),
                ),
                bot_level,
            },
        }
    }

    // the picker the player hands over to once the bag is empty, if any
    pub fn end_picker<'a, N: kwg::Node, L: kwg::Node, M: movegen::Moves, const LEAN_ONLY: bool>(
        &self,
    ) -> error::Returns<Option<MovePicker<'a, N, L, M, LEAN_ONLY>>>
    where
        endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    {
        let window = self.deft_window()?;
        Ok(self
            .endgame
            .clone()
            .and_then(|endgame| end_picker(endgame, window)))
    }

    // whether the player solves the position once the bag is empty
    #[inline(always)]
    pub fn solves(&self) -> bool {
        matches!(self.endgame, Some(EndPicker::Solve))
    }

    // the bot as words its parse takes again: its picker, then each setting
    // not at its default, a file's name as a word the shell's line splitting
    // reads back whole (error::ShellWord)
    pub fn words(&self) -> String {
        let mut words = picker_name(self.picker.clone()).to_string();
        let default = Self::hasty();
        let mut add = |flag: &str, value: Option<String>| {
            words.push_str(" --");
            words.push_str(flag);
            if let Some(value) = value {
                words.push(' ');
                words.push_str(&value);
            }
        };
        if let Some(path) = &self.win_pct {
            add("winpct", Some(error::ShellWord(path).to_string()));
        }
        if self.plies != default.plies {
            add("plies", Some(self.plies.to_string()));
        }
        if self.iters != default.iters {
            add("iters", Some(self.iters.to_string()));
        }
        if let Some(ms) = self.time_ms {
            add("time-ms", Some(ms.to_string()));
        }
        if self.rollout_pool {
            add("rollout-pool", None);
        }
        if self.preempty {
            add("preempty", None);
        }
        if self.preempty_final {
            add("preempty-final", None);
        }
        if self.to_win {
            add("to-win", None);
        }
        if let Some(window) = self.window {
            add("window", Some(window.to_string()));
        }
        if let Some(path) = &self.positional {
            add("positional", Some(error::ShellWord(path).to_string()));
        }
        if let Some(endgame) = &self.endgame {
            add(
                "endgame",
                Some(
                    match endgame {
                        EndPicker::Hasty => "hasty",
                        EndPicker::Deft => "deft",
                        EndPicker::Solve => "solve",
                    }
                    .to_string(),
                ),
            );
        }
        if let Some(level) = self.tilt {
            add("tilt", Some(level.to_string()));
        }
        if let Some(count) = self.fresh {
            add("fresh", Some(count.to_string()));
        }
        if self.challenge != BotChallenge::Always {
            add(
                "challenge",
                Some(
                    match self.challenge {
                        BotChallenge::Always => "always",
                        BotChallenge::Never => "never",
                        BotChallenge::Advantage => "advantage",
                    }
                    .to_string(),
                ),
            );
        }
        words
    }
}

// what a bot's picker reads that its settings only name: the tables read from
// their files, and what the program running it decides
pub struct BotTables<'a> {
    pub dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>,
    pub win_pct_table: Option<&'a std::sync::Arc<win_pct::WinPctTable>>,
    pub positional: Option<PositionalTerm>,
    pub sim_threads: usize,
    pub quiet: bool,
    pub memory: Option<endgame::MemoryLimit>,
    pub infer_leaves: Option<&'a infer::InferLeaves>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{alphabet, bites, build, display};
    use crate::{
        matrix,
        zone::{footprint, zone_lanes},
    };

    // two sims' means apart: the change, the root of the sum of the means'
    // variances, and their quotient; none where neither sim has two samples
    #[test]
    fn two_sims_differ_by_their_means_over_their_joint_error() {
        let of = |values: &[f64]| {
            let mut stats = stats::Stats::new();
            values.iter().for_each(|&value| stats.update(value));
            stats
        };
        // means 2 and 1; sample variances 1 and 4, over 3 and 4 samples
        let (change, error, z) =
            unpaired_difference(&of(&[1.0, 2.0, 3.0]), &of(&[-1.0, -1.0, 3.0, 3.0]));
        let want = (1.0f64 / 3.0 + 16.0 / 3.0 / 4.0).sqrt();
        assert_eq!(change, 1.0);
        assert!((error - want).abs() < 1e-12);
        assert!((z.unwrap() - 1.0 / want).abs() < 1e-12);
        // under two samples a side, no error, so no z
        assert_eq!(
            unpaired_difference(&of(&[5.0]), &of(&[2.0])),
            (3.0, 0.0, None)
        );
    }

    #[test]
    fn a_bot_takes_a_picker_and_the_leave_programs_settings_for_a_player() {
        use clap::Parser as _;
        let bot = |words: &[&str]| {
            BotArgs::try_parse_from(std::iter::once("bot").chain(words.iter().copied()))
        };
        // no words, the default: hasty, with the compare task's defaults
        let plain = bot(&[]).unwrap();
        let default = BotArgs::hasty();
        for b in [&plain, &default] {
            assert_eq!(picker_name(b.picker.clone()), "hasty");
            assert_eq!(b.plies, DEFAULT_NUM_SIM_PLIES as u8);
            assert_eq!(b.iters, DEFAULT_NUM_SIM_ITERS);
            assert!(b.win_pct.is_none() && b.time_ms.is_none() && b.window.is_none());
            assert!(!b.rollout_pool && !b.preempty && !b.preempty_final);
            assert!(b.positional.is_none() && b.endgame.is_none());
            assert!(b.hasty_throughout() && !b.ever_deft());
            assert_eq!(b.deft_window().unwrap(), DEFAULT_DEFT_WINDOW);
        }
        let simmer = bot(&[
            "simmer",
            "--iters",
            "1000",
            "--plies",
            "2",
            "--time-ms",
            "5",
        ])
        .unwrap();
        assert_eq!(
            simmer.turn_time().unwrap(),
            Some(std::time::Duration::from_millis(5))
        );
        let deft = bot(&["hasty", "--endgame", "deft", "--window", "2.5"]).unwrap();
        assert!(deft.ever_deft() && !deft.hasty_throughout());
        assert_eq!(deft.deft_window().unwrap(), 5 * equity::SCALE / 2);
        for name in ["hasty", "dynamic", "simmer", "simmer-dynamic-root", "deft"] {
            assert_eq!(picker_name(bot(&[name]).unwrap().picker), name);
        }
        // what leave refuses for a player, the bot refuses
        assert!(
            bot(&["hasty", "--window", "2"])
                .unwrap()
                .deft_window()
                .is_err()
        );
        assert!(
            bot(&["deft", "--window=-1"])
                .unwrap()
                .deft_window()
                .is_err()
        );
        assert!(
            bot(&["deft", "--time-ms", "5"])
                .unwrap()
                .turn_time()
                .is_err()
        );
        assert_eq!(
            bot(&["deft", "--endgame", "solve", "--time-ms", "5"])
                .unwrap()
                .turn_time()
                .unwrap(),
            Some(std::time::Duration::from_millis(5))
        );
        assert!(
            bot(&["dynamic", "--rollout-pool"])
                .unwrap()
                .check_simmer_settings()
                .is_err()
        );
        // any picker solves once the bag is empty when told to, and hands over
        // to no picker for it
        let solving = bot(&["simmer", "--endgame", "solve"]).unwrap();
        assert!(solving.solves() && !solving.ever_deft() && !solving.hasty_throughout());
        assert!(
            solving
                .end_picker::<kwg::Node24, kwg::Node24, movegen::KurniaMoveGenerator, false>()
                .unwrap()
                .is_none()
        );
        assert!(!bot(&["hasty", "--endgame", "deft"]).unwrap().solves());
        // a bot's words parse back to it
        for words in [
            "hasty",
            "deft --window 2.5",
            "simmer --iters 500 --endgame solve",
            concat!(
                "simmer-dynamic-root --winpct \"w.csv\" --plies 2 --iters 9 --time-ms 5",
                " --rollout-pool --preempty --preempty-final",
                " --positional \"v.txt\" --endgame hasty --tilt -5",
            ),
        ] {
            let split = |line: &str| shell_words::split(line).unwrap();
            let parsed = bot(&split(words).iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
            assert_eq!(parsed.words(), words);
            let again = split(&parsed.words());
            assert_eq!(
                bot(&again.iter().map(String::as_str).collect::<Vec<_>>())
                    .unwrap()
                    .words(),
                parsed.words()
            );
        }
        assert_eq!(
            bot(&["simmer", "--iters", "1000"]).unwrap().words(),
            "simmer"
        );
        // a file's name with a space, a backslash, or a quote in it is written
        // in double quotes, a backslash before each backslash and quote
        let spaced = bot(&["hasty", "--positional", "player values's \\ \"x\".txt"]).unwrap();
        assert_eq!(
            spaced.words(),
            r#"hasty --positional "player values's \\ \"x\".txt""#
        );
    }

    #[test]
    fn a_tilted_bot_draws_its_tilt_again_each_turn_and_an_untilted_one_draws_nothing() {
        use clap::Parser as _;
        use rand::Rng as _;
        let bot = |words: &[&str]| {
            BotArgs::try_parse_from(std::iter::once("bot").chain(words.iter().copied()))
        };
        let game_config = game_config::make_english_game_config();
        let mut words = ["AE", "AT", "EAT", "TEA", "RATE", "TEAR", "STARE"]
            .iter()
            .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg = kwg::kbwg_from_bytes_alloc(
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
            .unwrap()
            .to_vec(),
            false,
        )
        .unwrap();
        let (mut rng, mut twin) = (
            simmer::DefaultRng::seed_from_u64(7),
            simmer::DefaultRng::seed_from_u64(7),
        );
        let mut untilted = BotArgs::hasty().gen_moves(&game_config, &kwg);
        assert!(matches!(untilted, move_filter::GenMoves::Unfiltered));
        untilted.tilt_by_rng(&mut rng);
        assert_eq!(rng.next_u64(), twin.next_u64());
        for level in [-5i8, 2] {
            let mut tilted = bot(&["hasty", "--tilt", &level.to_string()])
                .unwrap()
                .gen_moves(&game_config, &kwg);
            let mut drawn = Vec::new();
            for _ in 0..8 {
                tilted.tilt_by_rng(&mut rng);
                let move_filter::GenMoves::Tilt { tilt, bot_level } = &tilted else {
                    panic!("not tilted");
                };
                assert_eq!(*bot_level, level);
                // tilt_by_rng's range for the level
                let lo =
                    move_filter::TILT_DENOM / 2 - i32::from(level) * (move_filter::TILT_DENOM / 10);
                assert!((lo..move_filter::TILT_DENOM).contains(&tilt.tilt_factor));
                drawn.push(tilt.tilt_factor);
            }
            assert!(drawn.iter().any(|&factor| factor != drawn[0]), "{level}");
        }
    }

    impl<N: kwg::Node, L: kwg::Node> OutInTwo<'_, N, L> {
        fn values_and_hopes(&self) -> (Vec<i64>, Vec<i64>) {
            let mut temps = Temps::default();
            self.values_and_hopes_in::<play_scorer::PlayScorer>(&mut temps);
            (temps.values, temps.hopes)
        }

        // every choice whose hope is above its value, its value raised to that
        // with its leftover's real outs
        fn raise_openers(&self, scratch: &mut Scratch, values: &mut [i64], hopes: &[i64]) {
            for i in 0..self.choices.len() {
                if hopes[i] > values[i] {
                    values[i] = values[i].max(self.value_with_real_outs(scratch, i).unwrap());
                }
            }
        }
    }

    #[test]
    #[inline]
    fn stitched_z_reads_as_its_formula_and_grows_slowly() {
        // values of 1.7 sqrt(ln ln 2n + 0.72 ln(5.2 / alpha)) worked out apart
        // from this code
        for (iterations, alpha, z) in [
            (16, 0.05, 3.6408929961462624),
            (1000, 0.05, 3.940271585734935),
            (87057, 0.05, 4.106291666114815),
            (1000, 0.01, 4.344497505758632),
        ] {
            assert!(
                (stitched_z(iterations, alpha) - z).abs() < 1e-12,
                "{iterations} {alpha}"
            );
        }
        // more looks and a smaller alpha each ask for more
        assert!(stitched_z(2000, 0.05) > stitched_z(1000, 0.05));
        assert!(stitched_z(1000, 0.01) > stitched_z(1000, 0.05));
    }

    #[inline]
    fn tiny_lexicon() -> Vec<u8> {
        const LETTERS: [u8; 3] = [1, 5, 20]; // A, E, T
        let mut words = Vec::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap()
        .to_vec()
    }

    #[inline]
    fn field_for(
        game_config: &game_config::GameConfig,
        kwg_bytes: &[u8],
        klv_bytes: &[u8],
        board_tiles: &[u8],
        rack: &[u8],
        max_gen: usize,
    ) -> Vec<movegen::ValuedMove> {
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv_bytes.to_vec()).unwrap();
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(board_tiles, game_config, &vocab_view, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
        let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
        gen_simmer_candidates(
            &mut filtered_movegen,
            &mut move_generator,
            &board_snapshot,
            rack,
            0,
            max_gen,
        )
        .unwrap();
        move_generator.plays
    }

    #[inline]
    fn board_with(
        game_config: &game_config::GameConfig,
        island_row: usize,
        num_dead: usize,
    ) -> Vec<u8> {
        let dim = game_config.board_layout().dim();
        let cols = dim.cols as usize;
        let mut board_tiles = vec![0u8; dim.rows as usize * cols];
        for slot in board_tiles.iter_mut().take(num_dead) {
            *slot = 26; // Z
        }
        board_tiles[island_row * cols + 5] = 1; // A
        board_tiles[island_row * cols + 6] = 20; // T
        board_tiles
    }

    // the field is the best moves by equity and nothing else: no move that
    // places no tiles is held in it past its equity
    #[test]
    #[inline]
    fn the_field_is_the_best_moves_by_equity() {
        let game_config = game_config::make_english_game_config();
        let kwg_bytes = tiny_lexicon();
        let klv_bytes = klv::make_klv2(&[(&[1, 5], 0.5)]);
        let board_tiles = board_with(&game_config, 7, 0);
        let rack = [1u8, 1, 5, 5, 20, 20, 20]; // AAEETTT
        let every = field_for(
            &game_config,
            &kwg_bytes,
            &klv_bytes,
            &board_tiles,
            &rack,
            usize::MAX,
        );
        let field = field_for(&game_config, &kwg_bytes, &klv_bytes, &board_tiles, &rack, 8);
        assert!(every.len() > 8);
        assert_eq!(field.len(), 8);
        for (a, b) in field.iter().zip(every.iter()) {
            assert!(a.play == b.play);
        }
    }

    #[inline]
    fn stats_from(values: &[f64]) -> stats::Stats {
        let mut s = stats::Stats::new();
        for &v in values {
            s.update(v);
        }
        s
    }

    #[inline]
    fn candidate_from(play_index: usize, values: &[f64]) -> Candidate {
        candidate_from_iter(play_index, 1, values)
    }

    #[test]
    #[inline]
    fn a_short_movers_rack_is_filled_from_the_unseen_on_each_iteration() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(simmer::tests::kwg_of_common_tiles());
        let vocab = movegen::Vocab::bare(&kwg);
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let board = vec![
            0u8;
            game_config.board_layout().dim().rows as usize
                * game_config.board_layout().dim().cols as usize
        ];
        let sim: sim::Sim<'_, kwg::Node24, kwg::Node24> = sim::Sim::new(
            sim::SimRun {
                game_config: &game_config,
                vocab: &vocab,
                klv: &klv,
                threads: 1,
                policy: simmer::RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
                win_pct_table: None,
                keeps_moves: false,
            },
            sim::SimParams {
                board_tiles: &board,
                rack: &[1, 5],
                rack_whole: false,
                scores: &[equity::Equity::ZERO, equity::Equity::ZERO],
                turn: 0,
                zero_turns: 0,
                pass_turns: 0,
                opponent: crate::opponent::OpponentRack {
                    known: Vec::new(),
                    kept: Vec::new(),
                    inferred: None,
                },
                plies: Some(2),
                opponents_pass: false,
                seed: crate::streams::Seed::Short(3),
                part: 0,
                parts: std::num::NonZeroU64::MIN,
                stratified: true,
                theirs: None,
                pruned: false,
                random: false,
            },
        )
        .unwrap();
        assert_eq!(sim.game_state.players[0].rack, [1, 5]);
        let rack = &sim.engine.prepared_pristine.players[0].rack;
        assert_eq!(rack.len(), usize::from(game_config.rack_size()));
        assert!(rack.contains(&1) && rack.contains(&5));
    }

    #[inline]
    fn candidate_from_iter(play_index: usize, first_iter: u64, values: &[f64]) -> Candidate {
        let mut candidate =
            Candidate::fresh(play_index, play_index as u64, first_iter, values.to_vec());
        candidate.stats = stats_from(values);
        candidate
    }

    #[test]
    #[inline]
    fn to_win_takes_the_best_spread_then_the_first() {
        let candidates = [(1.0, 5.0), (1.0, 9.0), (0.5, 1.0), (1.0, 9.0)]
            .iter()
            .enumerate()
            .map(|(i, &(wins, spread))| {
                let mut candidate = candidate_from(i, &[wins, wins]);
                candidate.equity_stats = stats_from(&[spread, spread]);
                candidate
            })
            .chain([candidate_from(4, &[])])
            .collect::<Vec<_>>();
        assert_eq!(top_candidate_play_index_to_win(&candidates), Some(1));
    }

    #[inline]
    fn to_win_candidates(of: &[(&[f64], f64)]) -> Vec<Candidate> {
        (of.iter().enumerate())
            .map(|(i, &(wins, spread))| {
                let mut candidate = candidate_from(i, wins);
                candidate.equity_stats = stats_from(&[spread, spread]);
                candidate
            })
            .collect()
    }

    #[test]
    #[inline]
    fn to_win_cuts_equal_wins_by_the_spread() {
        let mut candidates =
            to_win_candidates(&[(&[1.0, 1.0], 9.0), (&[1.0, 1.0], 1.0), (&[1.0, 1.0], 5.0)]);
        let mut retired = Vec::new();
        limit_surviving_to_win(&mut candidates, &mut retired, 1.96, 1);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].play_index, 0);
    }

    #[inline]
    fn best_retired_share_among(
        k: usize,
        gap: f64,
        budget: u64,
        decisions: u64,
        z_of: impl Fn(usize) -> f64,
    ) -> f64 {
        let mut rng = simmer::DefaultRng::seed_from_u64(k as u64);
        let mut normal = || {
            let u: f64 = 1.0 - rand::RngExt::random::<f64>(&mut rng);
            let v: f64 = rand::RngExt::random::<f64>(&mut rng);
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        let mut best_retired = 0u64;
        for _ in 0..decisions {
            let mut candidates = (0..k).map(|i| candidate_from(i, &[])).collect::<Vec<_>>();
            let mut retired = Vec::new();
            for iter in 1..=budget {
                let shared = normal();
                for candidate in candidates.iter_mut() {
                    let mean = if candidate.play_index == 0 { gap } else { 0.0 };
                    let value = mean + shared + normal();
                    candidate.stats.update(value);
                    candidate.objectives.push(value);
                }
                if iter % PRUNE_CADENCE == 0 && candidates.len() > 1 {
                    let z = z_of(candidates.len());
                    retire_paired(&mut candidates, &mut retired, z);
                }
            }
            if retired.iter().any(|candidate| candidate.play_index == 0) {
                best_retired += 1;
            }
        }
        best_retired as f64 / decisions as f64
    }

    #[test]
    #[inline]
    fn retire_paired_retires_the_first_of_k_tied_at_most_one_time_in_twenty() {
        let budget = 256;
        let decisions = 400;
        let bound = 0.05 + 3.0 * (0.05 * 0.95 / decisions as f64).sqrt();
        for k in [2, 4, 8, 16] {
            let share = best_retired_share_among(k, 0.0, budget, decisions, |candidates| {
                paired_z_among(budget, candidates)
            });
            assert!(share <= bound, "{k}: {share}");
        }
    }

    #[test]
    #[inline]
    fn student_t_matches_known_values() {
        for (p, df, t) in [
            (0.975, 15.0, 2.131449545559),
            (0.9995, 15.0, 4.072765195915),
            (0.975, 63.0, 1.998340542520),
            (0.9999, 255.0, 3.773802433763),
        ] {
            let found = student_t_of_normal_by_abramowitz_stegun_26_7_5(normal_quantile(p), df);
            assert!((found - t).abs() / t < 1e-3, "{p} {df}: {found}");
        }
    }

    #[test]
    #[inline]
    fn retire_paired_keeps_survivors_in_order() {
        let mut candidates = vec![
            candidate_from(0, &[20.0, 20.0].repeat(50)),
            candidate_from(1, &[1.0, 1.0].repeat(50)),
            candidate_from(2, &[19.0, 21.0].repeat(50)),
        ];
        let mut retired = Vec::new();
        retire_paired(&mut candidates, &mut retired, 1.96);
        assert_eq!(
            candidates.iter().map(|c| c.play_index).collect::<Vec<_>>(),
            vec![0, 2]
        );
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].play_index, 1);
    }

    #[test]
    #[inline]
    fn a_pinned_candidate_is_never_retired_for_its_results() {
        let candidates = || {
            let mut candidates = vec![
                candidate_from(0, &[20.0, 20.0].repeat(50)),
                candidate_from(1, &[1.0, 1.0].repeat(50)),
                candidate_from(2, &[2.0, 2.0].repeat(50)),
            ];
            candidates[1].pinned = true;
            candidates
        };
        let mut kept = candidates();
        let mut retired = Vec::new();
        retire_paired(&mut kept, &mut retired, 1.96);
        assert_eq!(
            kept.iter().map(|c| c.play_index).collect::<Vec<_>>(),
            [0, 1]
        );
        let mut kept = candidates();
        limit_surviving_candidates(&mut kept, &mut retired, 1.96, 1);
        assert_eq!(kept.iter().map(|c| c.play_index).collect::<Vec<_>>(), [1]);
    }

    #[test]
    #[inline]
    fn retire_paired_sees_a_steady_gap_that_shared_noise_hides() {
        // both swing 50 either way on the same draws, and the second is always
        // half a point behind: apart, their intervals overlap widely; paired,
        // only the gap is left
        let swings = [50.0, -50.0].repeat(50);
        let leader = swings.iter().map(|s| 100.0 + s).collect::<Vec<_>>();
        let behind = swings.iter().map(|s| 99.5 + s).collect::<Vec<_>>();
        let mut candidates = vec![candidate_from(0, &leader), candidate_from(1, &behind)];
        assert!(candidates[1].stats.ci_max(1.96) > candidates[0].stats.ci_max(-1.96));
        let mut retired = Vec::new();
        retire_paired(&mut candidates, &mut retired, 3.0);
        assert_eq!(candidates.len(), 1);
        assert_eq!(retired[0].play_index, 1);
    }

    #[test]
    #[inline]
    fn retire_paired_pairs_by_iteration() {
        // the second joined at iteration 51 and was a point behind on each
        // iteration since; paired by position in its list instead, it would be
        // compared with the first's iterations 1 to 50 and look level
        let leader = (1..=100)
            .map(|i| 100.0 + 10.0 * f64::from(i % 3))
            .collect::<Vec<_>>();
        let joined = leader[50..].iter().map(|v| v - 1.0).collect::<Vec<_>>();
        let mut candidates = vec![
            candidate_from(0, &leader),
            candidate_from_iter(1, 51, &joined),
        ];
        let mut retired = Vec::new();
        retire_paired(&mut candidates, &mut retired, 3.0);
        assert_eq!(candidates.len(), 1);
        assert_eq!(retired[0].play_index, 1);
    }

    #[test]
    #[inline]
    fn behind_paired_skips_the_iterations_either_sat_out() {
        // from iteration 5 the candidate is a point behind wherever both were
        // rolled out; where only it was, it scored 100, which compared with
        // nothing must not count
        let lead = (1..=40u64)
            .map(|i| if i % 4 == 3 { f64::NAN } else { 10.0 })
            .collect::<Vec<_>>();
        let mine = (5..=40u64)
            .map(|i| match i % 4 {
                1 => f64::NAN,
                3 => 100.0,
                _ => 9.0,
            })
            .collect::<Vec<_>>();
        assert!(behind_paired(&mine, 5, &lead, 1, 3.0));
        // both were rolled out on iterations 6, 8, 10, ... 40
        let diff = paired_difference(&mine, 5, &lead, 1);
        assert_eq!(
            (diff.count(), diff.mean(), diff.variance()),
            (18.0, -1.0, 0.0)
        );
        // ahead where both were rolled out: not behind
        let ahead = mine.iter().map(|v| v + 2.0).collect::<Vec<_>>();
        assert!(!behind_paired(&ahead, 5, &lead, 1, 3.0));
        // one shared iteration is too few to judge
        assert!(!behind_paired(&mine[..2], 5, &lead, 1, 3.0));
    }

    #[test]
    #[inline]
    fn normal_quantile_matches_known_values() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959963984540054),
            (0.99, 2.326347874040841),
            (0.001, -3.090232306167813),
            (0.0001, -3.719016485455709),
        ] {
            assert!(
                (normal_quantile(p) - z).abs() < 1e-8,
                "{p}: {}",
                normal_quantile(p)
            );
        }
        // a decision of 1000 iterations looks 62 times
        let z = paired_z(1000);
        assert!((z + normal_quantile(0.05 / 62.0)).abs() < 1e-12);
        assert!(3.1 < z && z < 3.2, "{z}");
        assert!((z_among(z, 2) - z).abs() < 1e-8, "{}", z_among(z, 2));
        assert!((z_among(z, 16) - paired_z_among(1000, 16)).abs() < 1e-8);
        assert!((z_among(1.959963984540054, 1) - 1.959963984540054).abs() < 1e-8);
        let z = paired_z_among(1000, 16);
        assert!((z + normal_quantile(0.05 / (62.0 * 15.0))).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn blocks_however_split_give_the_sequential_numbers() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &board_snapshot,
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        assert!(move_generator.plays.len() > 2);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let new_simmer = |sim_threads| {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 64,
                    num_sim_plies: 2,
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
                    exact_split: 0,
                    to_win: false,
                    infer_leaves: None,
                    fresh: None,
                },
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };

        let mut sequential = new_simmer(1);
        sequential
            .begin_decision(&move_generator.plays, &game_state, 64, &[])
            .unwrap();
        assert!(sequential.retired_stream_ids().count() > 0);

        let mut threaded = new_simmer(3);
        threaded
            .begin_decision(&move_generator.plays, &game_state, 64, &[])
            .unwrap();
        assert_eq!(
            sequential.leaderboard(usize::MAX),
            threaded.leaderboard(usize::MAX)
        );

        // the same decision a block at a time, each split in three uneven
        // parts as three workers would roll them out
        let mut blocked = new_simmer(1);
        blocked
            .begin_decision(&move_generator.plays, &game_state, 0, &[])
            .unwrap();
        let mut stale = None;
        let mut worker = blocked.block_worker().unwrap();
        while let Some(block) = blocked.next_block(64) {
            let a = block.lo + (block.hi - block.lo) / 3;
            let b = a + (block.hi - a) / 2;
            let mut rows = SimRows::new();
            for (lo, hi) in [(block.lo, a), (a, b), (b, block.hi)] {
                rows.extend_from(
                    blocked
                        .block_rows(&mut worker, &move_generator.plays, lo, hi, &block.plays)
                        .unwrap(),
                );
            }
            blocked.absorb_block(&block, &rows).unwrap();
            stale.get_or_insert((block, rows));
        }
        assert_eq!(
            sequential.leaderboard(usize::MAX),
            blocked.leaderboard(usize::MAX)
        );
        assert_eq!(sequential.best_so_far(), blocked.best_so_far());

        // the same decision run in steps up to each look, the first step short
        let mut stepped = new_simmer(3);
        stepped
            .begin_decision(&move_generator.plays, &game_state, 5, &[])
            .unwrap();
        assert_eq!(stepped.iters_to_next_look(), 11);
        let mut done = 5;
        while done < 64 {
            let step = stepped.iters_to_next_look().min(64 - done);
            stepped.resume(&move_generator.plays, step).unwrap();
            done += step;
        }
        assert_eq!(
            sequential.leaderboard(usize::MAX),
            stepped.leaderboard(usize::MAX)
        );

        // a block taken in out of its turn is refused
        let (block, rows) = stale.unwrap();
        assert!(blocked.absorb_block(&block, &rows).is_err());
    }

    // a decision begun for half its iterations and resumed for the rest, on
    // one thread, ends as the same decision run in one call
    #[test]
    #[inline]
    fn a_decision_resumed_halfway_matches_the_same_run_in_one_call() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &tabled, &klv),
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        // its half, 36, falls between two looks
        let iters = 72;
        let new_simmer = || {
            let mut simmer = Simmer::<_, _, false>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: iters,
                    num_sim_plies: 2,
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
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };
        let mut whole = new_simmer();
        whole
            .begin_decision(&move_generator.plays, &game_state, iters, &[])
            .unwrap();
        let mut halved = new_simmer();
        halved
            .begin_decision(&move_generator.plays, &game_state, iters / 2, &[])
            .unwrap();
        // the looks so far have retired candidates, and more than one is left
        // to roll out
        assert!(halved.retired_stream_ids().count() > 0);
        assert!(halved.active_stream_ids().count() > 1);
        halved
            .resume(&move_generator.plays, iters - iters / 2)
            .unwrap();
        assert_eq!(halved.leader_summary(), whole.leader_summary());
        assert_eq!(
            halved.leaderboard(usize::MAX),
            whole.leaderboard(usize::MAX)
        );
    }

    // a decision begun for a chunk of its iterations and resumed for the rest
    // in chunks of random sizes, on one thread, ends as the same decision run
    // in one call, each candidate's equity and win rate too
    #[test]
    #[inline]
    fn a_decision_resumed_in_chunks_of_random_sizes_matches_the_same_run_in_one_call() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &tabled, &klv),
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        let iters = 128;
        let new_simmer = || {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: iters,
                    num_sim_plies: 2,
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
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };
        let mut whole = new_simmer();
        whole
            .begin_decision(&move_generator.plays, &game_state, iters, &[])
            .unwrap();
        // it rolls out to its end, so each chunk has iterations to run
        assert_eq!(whole.iters_done, iters);
        let mut chunk_rng = simmer::DefaultRng::seed_from_u64(5);
        for trial in 0..8 {
            let mut chunks = Vec::new();
            let mut left = iters;
            while left > 0 {
                let take = rand::RngExt::random_range(&mut chunk_rng, 1..=left);
                chunks.push(take);
                left -= take;
            }
            let mut chunked = new_simmer();
            chunked
                .begin_decision(&move_generator.plays, &game_state, chunks[0], &[])
                .unwrap();
            for &chunk in &chunks[1..] {
                chunked.resume(&move_generator.plays, chunk).unwrap();
            }
            assert_eq!(
                chunked.leaderboard(usize::MAX),
                whole.leaderboard(usize::MAX),
                "trial {trial}: {chunks:?}"
            );
        }
    }

    // a candidate retired by hand or by the pruner sits out, and readmitted
    // with its history comes back with the statistics it had and goes on from
    // them
    #[test]
    #[inline]
    fn a_retired_candidate_keeps_its_statistics_through_a_readmit() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &tabled, &klv),
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        let mut simmer = Simmer::<_, _, false>::new(
            &game_config,
            &tabled,
            &klv,
            SimmerParams {
                num_sim_iters: 96,
                num_sim_plies: 2,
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
        )
        .unwrap();
        simmer.reseed(11);
        simmer
            .begin_decision(&move_generator.plays, &game_state, 32, &[])
            .unwrap();
        let stats_of = |simmer: &Simmer<'_, _, _, false>, stream_id: u64| {
            let candidate = (simmer.candidates.iter().chain(&simmer.retired))
                .find(|candidate| candidate.stream_id == stream_id)
                .unwrap();
            (candidate.stats.count(), candidate.stats.mean())
        };
        // the first the pruner retired, at the first look, and one still in,
        // retired by hand, with more than one left in to roll out
        let pruned = simmer.retired_stream_ids().next().unwrap();
        let by_hand = simmer.active_stream_ids().next().unwrap();
        assert!(simmer.retire_stream(by_hand));
        assert!(simmer.active_stream_ids().count() > 1);
        let streams = [pruned, by_hand];
        let kept = streams.map(|stream_id| stats_of(&simmer, stream_id));
        assert_eq!(kept.map(|(count, _)| count), [16.0, 32.0]);
        // retired, each sits out
        simmer.resume(&move_generator.plays, 8).unwrap();
        assert_eq!(simmer.iters_done, 40);
        assert_eq!(streams.map(|stream_id| stats_of(&simmer, stream_id)), kept);
        // readmitted, each comes back with what it had
        for stream_id in streams {
            assert!(simmer.readmit_with_history(stream_id));
        }
        let active = simmer.active_stream_ids().collect::<Vec<_>>();
        assert!(streams.iter().all(|stream_id| active.contains(stream_id)));
        assert!(
            !simmer
                .retired_stream_ids()
                .any(|stream_id| streams.contains(&stream_id))
        );
        assert_eq!(streams.map(|stream_id| stats_of(&simmer, stream_id)), kept);
        // and goes on from it
        simmer.resume(&move_generator.plays, 8).unwrap();
        assert_eq!(
            streams.map(|stream_id| simmer.stream_count(stream_id)),
            [Some(24.0), Some(40.0)]
        );
    }

    // a play challenged off rolls out as one on threads and a block at a time
    // as in the sequential loop: as a pass does, on every iteration
    #[test]
    #[inline]
    fn a_play_challenged_off_rolls_out_so_on_threads_and_in_blocks() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &tabled, &klv),
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        // run sequentially, on three threads, and a block at a time
        let mut sims = [1, 3, 1].map(|sim_threads| {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 16,
                    num_sim_plies: 2,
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
                    exact_split: 0,
                    to_win: false,
                    infer_leaves: None,
                    fresh: None,
                },
            )
            .unwrap();
            simmer.reseed(11);
            simmer
                .begin_decision(&move_generator.plays, &game_state, 0, &[])
                .unwrap();
            simmer
        });
        // the field's first placement once more, to be withdrawn, and a pass,
        // each kept in the sim
        let placed = (move_generator.plays.iter())
            .find(|valued_move| !places_no_tiles(&valued_move.play))
            .unwrap()
            .play
            .clone();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let withdrawn = move_generator.plays.len();
        for play in [placed, pass] {
            move_generator.plays.push(movegen::ValuedMove {
                equity: equity::Equity::ZERO,
                play,
            });
        }
        let streams = sims.each_mut().map(|simmer| {
            let off = simmer.add_challenged_off_play(withdrawn);
            let pass = simmer.add_play(withdrawn + 1);
            assert!(simmer.pin_stream(off) && simmer.pin_stream(pass));
            off
        });
        let [sequential, threaded, blocked] = &mut sims;
        sequential.resume(&move_generator.plays, 16).unwrap();
        threaded.resume(&move_generator.plays, 16).unwrap();
        // each block split in two, as two workers would roll it out
        let mut worker = blocked.block_worker().unwrap();
        while let Some(block) = blocked.next_block(16) {
            let mid = block.lo + (block.hi - block.lo) / 2;
            let mut rows = SimRows::new();
            for (lo, hi) in [(block.lo, mid), (mid, block.hi)] {
                let half =
                    blocked.block_rows(&mut worker, &move_generator.plays, lo, hi, &block.plays);
                rows.extend_from(half.unwrap());
            }
            blocked.absorb_block(&block, &rows).unwrap();
        }
        for (run, (simmer, off)) in sims.iter().zip(streams).enumerate() {
            let rows = simmer.against(off).unwrap();
            let (_, pass_less) = (rows.iter())
                .find(|&&(index, _)| index == withdrawn + 1)
                .unwrap();
            assert_eq!(
                (pass_less.mean(), pass_less.count()),
                (0.0, 16.0),
                "run {run}"
            );
        }
        assert_eq!(
            sims[0].leaderboard(usize::MAX),
            sims[1].leaderboard(usize::MAX)
        );
        assert_eq!(
            sims[0].leaderboard(usize::MAX),
            sims[2].leaderboard(usize::MAX)
        );
    }

    #[test]
    #[inline]
    fn a_sims_rollout_searches_roll_out_so_on_threads_and_in_blocks() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(simmer::tests::kwg_of_common_tiles());
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let game_state = simmer::tests::near_the_end(&game_config, 3, ([7, 7], 2));
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &tabled, &klv),
            &game_state.current_player().rack,
            0,
            8,
        )
        .unwrap();
        let plies = std::num::NonZeroU8::new(2).unwrap();
        let new_simmer = |sim_threads, searching: bool| {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 8,
                    num_sim_plies: 2,
                    sim_threads,
                    win_pct_table: None,
                    quiet: true,
                    memory: None,
                    positional: None,
                    dynamic_root: None,
                    turn_time: None,
                    endgame_search: searching.then_some(simmer::EndgameSearch {
                        plies,
                        most_in_bag: None,
                    }),
                    emptying_search: searching.then_some(simmer::EmptyingSearch {
                        moves: std::num::NonZeroUsize::new(4).unwrap(),
                        plies,
                    }),
                    exact_emptying: false,
                    exact_split: 0,
                    to_win: false,
                    infer_leaves: None,
                    fresh: None,
                },
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };
        let mut sequential = new_simmer(1, true);
        sequential
            .begin_decision(&move_generator.plays, &game_state, 8, &[])
            .unwrap();
        let mut threaded = new_simmer(3, true);
        threaded
            .begin_decision(&move_generator.plays, &game_state, 8, &[])
            .unwrap();
        assert_eq!(
            sequential.leaderboard(usize::MAX),
            threaded.leaderboard(usize::MAX)
        );
        let mut blocked = new_simmer(1, true);
        blocked
            .begin_decision(&move_generator.plays, &game_state, 0, &[])
            .unwrap();
        let mut worker = blocked.block_worker().unwrap();
        while let Some(block) = blocked.next_block(8) {
            let mid = block.lo + (block.hi - block.lo) / 2;
            let mut rows = SimRows::new();
            for (lo, hi) in [(block.lo, mid), (mid, block.hi)] {
                let half =
                    blocked.block_rows(&mut worker, &move_generator.plays, lo, hi, &block.plays);
                rows.extend_from(half.unwrap());
            }
            blocked.absorb_block(&block, &rows).unwrap();
        }
        assert_eq!(
            sequential.leaderboard(usize::MAX),
            blocked.leaderboard(usize::MAX)
        );
        let mut plain = new_simmer(1, false);
        plain
            .begin_decision(&move_generator.plays, &game_state, 8, &[])
            .unwrap();
        assert_ne!(
            sequential.leaderboard(usize::MAX),
            plain.leaderboard(usize::MAX)
        );
    }

    #[test]
    #[inline]
    fn a_late_graph_pays_by_the_budget_and_the_blanks_and_over_threads_by_the_share() {
        for (budget, most) in [(16, 11), (100, 15), (1000, 22), (1000000, 24)] {
            assert!(late_graph_pays(most, false, budget, 1), "{budget}");
            assert!(!late_graph_pays(most + 1, false, budget, 1), "{budget}");
            assert!(late_graph_pays(most - 7, true, budget, 1), "{budget}");
            assert!(!late_graph_pays(most - 6, true, budget, 1), "{budget}");
        }
        for (budget, threads, most) in [
            (1000, 2, 20),
            (1000, 4, 16),
            (1000, 8, 11),
            (3000, 8, 18),
            (1000000, 8, 27),
        ] {
            let at = |bag, blank| late_graph_pays(bag, blank, budget, threads);
            assert!(at(most, false), "{budget} {threads}");
            assert!(!at(most + 1, false), "{budget} {threads}");
            assert!(at(most - 6, true), "{budget} {threads}");
            assert!(!at(most - 5, true), "{budget} {threads}");
        }
        // a share of a few iterations pays at no bag with a blank off the
        // board
        assert!(!late_graph_pays(0, true, 100, 8));
    }

    #[test]
    #[inline]
    fn a_decision_past_a_racks_worth_rolls_out_on_the_late_graph_as_on_the_whole() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        // twelve tiles in the bag: past a rack's worth, at a bag where a
        // decision of 1000 iterations builds its graph on one thread, not on
        // eight (a blank is off the board)
        let bag = game_state.bag.as_slice()[..12].to_vec();
        game_state.bag.set_from_iter(bag);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &board_snapshot,
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        assert!(move_generator.plays.len() > 2);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let decide = |sim_threads| {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 1000,
                    num_sim_plies: 2,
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
                    exact_split: 0,
                    to_win: false,
                    infer_leaves: None,
                    fresh: None,
                },
            )
            .unwrap();
            simmer.reseed(11);
            simmer
                .begin_decision(&move_generator.plays, &game_state, 32, &[])
                .unwrap();
            simmer
        };
        let alone = decide(1);
        let shared = decide(8);
        assert!(alone.late_graph.is_some());
        assert!(shared.late_graph.is_none());
        // the rows do not depend on the threads, so the late graph's are the
        // whole graph's
        assert_eq!(
            alone.leaderboard(usize::MAX),
            shared.leaderboard(usize::MAX)
        );
    }

    #[test]
    #[inline]
    fn a_decision_whose_late_prune_has_no_room_rolls_out_on_the_whole_alike() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        // twelve tiles in the bag: past a rack's worth, at a bag where a
        // decision of 1000 iterations builds its graph on one thread, not on
        // eight (a blank is off the board)
        let bag = game_state.bag.as_slice()[..12].to_vec();
        game_state.bag.set_from_iter(bag);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &board_snapshot,
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        assert!(move_generator.plays.len() > 2);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let made = |memory: Option<endgame::MemoryLimit>| {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 1000,
                    num_sim_plies: 2,
                    sim_threads: 1,
                    win_pct_table: None,
                    quiet: true,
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
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };
        let decide = |memory: Option<endgame::MemoryLimit>| {
            let mut simmer = made(memory);
            let decided = simmer.begin_decision(&move_generator.plays, &game_state, 32, &[]);
            (simmer, decided.is_ok())
        };
        let limit = |bytes| {
            Some(endgame::MemoryLimit {
                bytes,
                held: || 0,
                reserved: None,
            })
        };
        let (free, _) = decide(None);
        let (roomy, roomy_ok) = decide(limit(usize::MAX));
        let (small, small_ok) = decide(limit(64));
        let (_, none_ok) = decide(limit(0));
        assert!(free.late_graph.is_some() && roomy.late_graph.is_some());
        assert!(small.late_graph.is_none());
        assert!(roomy_ok && !small_ok && !none_ok);
        // the reserve the limit reads, this test's own, so leaking nothing
        static RESERVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let reserved = &RESERVED;
        let mut tight = made(Some(endgame::MemoryLimit {
            bytes: 1 << 20,
            held: || 0,
            reserved: Some(reserved),
        }));
        reserved.store((1 << 20) - 64, std::sync::atomic::Ordering::Relaxed);
        let pruned = tight.begin_decision(&move_generator.plays, &game_state, 0, &[]);
        reserved.store(0, std::sync::atomic::Ordering::Relaxed);
        let rolled = tight.resume(&move_generator.plays, 32);
        assert!(pruned.is_ok() && rolled.is_ok() && tight.late_graph.is_none());
        let board = |simmer: &Simmer<'_, _, _, true>| simmer.leaderboard(usize::MAX);
        assert_eq!(board(&roomy), board(&free));
        assert_eq!(board(&tight), board(&free));
    }

    #[test]
    #[inline]
    fn a_decision_on_a_board_with_tiles_added_prunes_its_late_graph_anew() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let bag = game_state.bag.as_slice()[..12].to_vec();
        game_state.bag.set_from_iter(bag);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let gen_candidates = |move_generator: &mut movegen::KurniaMoveGenerator,
                              game_state: &game_state::GameState| {
            gen_simmer_candidates(
                &mut move_filter::GenMoves::Unfiltered,
                move_generator,
                &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                    &klv,
                ),
                &game_state.current_player().rack,
                0,
                SIMMER_FIELD,
            )
            .unwrap();
        };
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let new_simmer = || {
            let mut simmer = Simmer::<_, _, true>::new(
                &game_config,
                &tabled,
                &klv,
                SimmerParams {
                    num_sim_iters: 1000,
                    num_sim_plies: 2,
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
            )
            .unwrap();
            simmer.reseed(11);
            simmer
        };
        gen_candidates(&mut move_generator, &game_state);
        let mut kept = new_simmer();
        kept.begin_decision(&move_generator.plays, &game_state, 2, &[])
            .unwrap();
        let first_board = game_state.board_tiles.clone();
        let play = move_generator.plays[kept.best_so_far().unwrap()]
            .play
            .clone();
        game_state.play(&game_config, &mut deal_rng, &play).unwrap();
        game_state.next_turn().unwrap();
        assert_ne!(game_state.board_tiles, first_board);
        gen_candidates(&mut move_generator, &game_state);
        assert!(move_generator.plays.len() > 2);
        kept.reseed(13);
        kept.begin_decision(&move_generator.plays, &game_state, 2, &[])
            .unwrap();
        let mut anew = new_simmer();
        anew.reseed(13);
        anew.begin_decision(&move_generator.plays, &game_state, 2, &[])
            .unwrap();
        assert_ne!(kept.late_board, first_board);
        assert_eq!(kept.late_board, game_state.board_tiles);
        assert_eq!(anew.late_board, game_state.board_tiles);
        assert_eq!(kept.leaderboard(usize::MAX), anew.leaderboard(usize::MAX));
    }

    #[test]
    #[inline]
    fn a_decision_planned_for_its_rollouts_spends_no_more_and_ends_with_one() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 1, 5, 5, 20, 20, 0]);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &board_snapshot,
            &game_state.current_player().rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        let num_plays = move_generator.plays.len();
        assert!(num_plays > 2);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut simmer = Simmer::<_, _, false>::new(
            &game_config,
            &tabled,
            &klv,
            SimmerParams {
                num_sim_iters: 16,
                num_sim_plies: 2,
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
        )
        .unwrap();
        simmer.reseed(11);
        simmer
            .begin_decision(&move_generator.plays, &game_state, 0, &[])
            .unwrap();

        // check the plan against a plain count of looks, each look's field the
        // smaller of its cap and the candidates still in
        let by_hand = |rollouts_left: f64| {
            let mut left = rollouts_left - (PRUNE_CADENCE * num_plays as u64) as f64;
            let mut looks = 0;
            loop {
                let cost = (PRUNE_CADENCE * num_plays.min(3 + 2 * looks) as u64) as f64;
                if cost > left {
                    break;
                }
                left -= cost;
                looks += 1;
            }
            PRUNE_CADENCE * (1 + looks as u64)
        };
        assert!(simmer.plan_rollouts(f64::MAX).is_err());
        for rollouts_left in (0..40 * PRUNE_CADENCE * num_plays as u64).step_by(7) {
            simmer.plan_rollouts(rollouts_left as f64).unwrap();
            assert_eq!(
                simmer.num_sim_iters,
                Some(by_hand(rollouts_left as f64)),
                "{rollouts_left}"
            );
        }

        // planned again before each iteration from what is left, the decision
        // rolls out no more than it was given, and ends when its cap reaches
        // one
        let given = (PRUNE_CADENCE * num_plays as u64 + 300) as f64;
        let mut spent = 0.0;
        while simmer.active_stream_ids().count() >= 2 {
            assert!(simmer.iters_done < 1000, "the plan never ended it");
            simmer.plan_rollouts(given - spent).unwrap();
            spent += simmer.active_stream_ids().count() as f64;
            simmer.resume(&move_generator.plays, 1).unwrap();
        }
        assert!(spent <= given, "{spent} of {given}");
        assert!(simmer.iters_done > PRUNE_CADENCE);
    }

    #[inline]
    fn place(
        equity: i32,
        down: bool,
        lane: i8,
        idx: i8,
        word: &[u8],
        score: i32,
    ) -> movegen::ValuedMove {
        movegen::ValuedMove {
            equity: equity::Equity::new(equity),
            play: movegen::Play::Place {
                down,
                lane,
                idx,
                word: word.into(),
                score: equity::Points::new(score).scaled(),
            },
        }
    }

    #[test]
    #[inline]
    fn a_tie_after_the_positional_term_goes_to_the_order_of_plays() {
        // a term that values nothing leaves AT down and AT across tied, listed
        // down first as a generator would list them after a term had lifted
        // the down one; the tie goes to the order of plays, across first
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let mut plays = vec![
            place(5000, true, 7, 7, &[1, 20], 4),
            place(5000, false, 7, 7, &[1, 20], 4),
        ];
        PositionalTerm::new(Vec::new())
            .unwrap()
            .add_to_plays(
                &game_config,
                &board_tiles,
                &mut plays,
                (&mut Vec::new(), &mut Vec::new()),
            )
            .unwrap();
        assert!(matches!(
            plays[0].play,
            movegen::Play::Place { down: false, .. }
        ));
    }

    // six moves on the empty board, best first, each scoring eighteen: within
    // a point of the best, 1 and 2 leave the fewest bingo lanes; within two,
    // still them
    #[inline]
    fn lanes_field(game_config: &game_config::GameConfig) -> (Vec<u8>, Vec<movegen::ValuedMove>) {
        let dim = game_config.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let plays = [
            (20000, false, 6, &[1, 20, 5][..]),
            (19800, false, 7, &[1, 20][..]),
            (19600, true, 7, &[1, 20][..]),
            (19400, false, 3, &[1, 20, 5, 1, 20][..]),
            (18500, false, 1, &[1, 20, 5, 1, 20, 5, 1][..]),
            (18000, true, 1, &[1, 20, 5, 1, 20, 5, 1][..]),
        ]
        .into_iter()
        .map(|(equity, down, idx, word)| place(equity, down, 7, idx, word, 18))
        .collect::<Vec<_>>();
        let mut after = Vec::new();
        let lanes = plays
            .iter()
            .map(|valued_move| {
                glance::board_after(game_config, &board_tiles, &valued_move.play, &mut after);
                glance::glance_at(game_config, &after).bingo_lanes
            })
            .collect::<Vec<_>>();
        assert_eq!(lanes, [8, 7, 7, 10, 12, 12]);
        (board_tiles, plays)
    }

    #[test]
    #[inline]
    fn the_leaves_listed_after_an_exchange_are_the_racks_its_mover_may_hold() {
        // the opponent exchanged three on a board of the first 70 tiles in
        // alphabet order, seen by the watcher holding the Z: the leaves listed
        // for a sim are the whole racks the exchange's carry weighs, as the
        // shell lists them, not the keeps
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let alphabet = game_config.alphabet();
        let mut board_before = vec![0u8; 15 * 15];
        let tiles = (0..alphabet.len()).flat_map(|tile| {
            std::iter::repeat_n(
                if tile == 0 { 0x81 } else { tile },
                alphabet.freq(tile) as usize,
            )
        });
        for (square, tile) in board_before.iter_mut().zip(tiles.take(70)) {
            *square = tile;
        }
        let exchange = movegen::Play::Exchange {
            tiles: [0u8; 3][..].into(),
        };
        let last = LastMove {
            board_before: &board_before,
            play: &exchange,
            held: infer::Held::Any,
        };
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let mut simmer = Simmer::<_, _, false>::new(
            &game_config,
            &vocab,
            &klv,
            SimmerParams {
                num_sim_iters: 8,
                num_sim_plies: 2,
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
        )
        .unwrap();
        let listed = simmer.kept_leaves(&[26], last).unwrap();
        let mut tables = infer::InferTables::new(&game_config, &klv).unwrap();
        let mut leaves = infer::PackedLeaves::new();
        let mut carried = infer::Carried::default();
        infer::kept_leaves_carried_into(
            &mut tables,
            &mut movegen::KurniaMoveGenerator::new(&game_config),
            &movegen::BoardSnapshot::new(
                &board_before,
                &game_config,
                &vocab.with_tables(None),
                &klv,
            ),
            &[26],
            (&exchange, infer::Held::Any),
            infer::InferOptions {
                fuzz: infer::FUZZ,
                threads: 1,
                weigh_passes: false,
            },
            (&mut leaves, Some(&mut carried)),
        )
        .unwrap();
        let list = |leaves: &infer::PackedLeaves| {
            (0..leaves.len())
                .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
                .collect::<Vec<_>>()
        };
        let keeps = list(&leaves);
        infer::exchange_racks_into(&mut tables, &carried, &mut leaves).unwrap();
        let racks = list(&leaves);
        let rack_size = game_config.rack_size() as usize;
        assert!(!racks.is_empty() && racks.iter().all(|(rack, _)| rack.len() == rack_size));
        assert!(keeps.iter().all(|(keep, _)| keep.len() == rack_size - 3));
        assert_eq!(listed, racks);
    }

    // the leaves inferred from the last move are its mover's; a player alone,
    // which made it itself, picks as if given no last move
    #[test]
    #[inline]
    fn a_sim_infers_nothing_of_a_player_alone() {
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        for players in 1..=4u8 {
            let mut game_config = game_config::make_english_game_config();
            let game_config::GameConfig::Static(rules) = &mut game_config;
            rules.num_players = players;
            let game_config = std::sync::Arc::new(game_config);
            let tables = anagrams::ArmTables::build(&kwg, &game_config, false).unwrap();
            let vocab =
                crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::new(tables)));
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            game_state.set_current_rack(&[1, 20, 5, 5, 0, 1, 20]);
            let board_before = game_state.board_tiles.to_vec();
            let opening = movegen::Play::Place {
                down: false,
                lane: 7,
                idx: 7,
                word: [1, 20, 5][..].into(),
                score: equity::Equity::new(6),
            };
            game_state
                .play(&game_config, &mut deal_rng, &opening)
                .unwrap();
            game_state.next_turn().unwrap();
            let rack = game_state.current_player().rack.clone();
            let snapshot =
                movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab, &klv);
            let picked = |last: Option<LastMove<'_>>| {
                let mut simmer = Simmer::<_, _, false>::new(
                    &game_config,
                    &vocab,
                    &klv,
                    SimmerParams {
                        num_sim_iters: 4,
                        num_sim_plies: 2,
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
                )
                .unwrap();
                simmer.reseed(3);
                let mut picker = MovePicker::Simmer(Box::new(simmer));
                picker
                    .pick_a_move_after(
                        &mut move_filter::GenMoves::Unfiltered,
                        &mut movegen::KurniaMoveGenerator::new(&game_config),
                        &snapshot,
                        &game_state,
                        &rack,
                        (last, &mut infer::Carried::default()),
                    )
                    .unwrap();
                let MovePicker::Simmer(simmer) = picker else {
                    unreachable!()
                };
                let means = (simmer.candidates.iter())
                    .map(|candidate| candidate.stats.mean().to_bits())
                    .collect::<Vec<_>>();
                (simmer.holders(), means)
            };
            let after = picked(Some(LastMove {
                board_before: &board_before,
                play: &opening,
                held: infer::Held::Any,
            }));
            if players == 1 {
                assert!(after.0.is_empty());
                assert_eq!(after, picked(None));
            } else {
                assert_eq!(after.0, [0]);
            }
        }
    }

    #[test]
    #[inline]
    fn a_sim_given_the_last_move_draws_from_what_the_shell_infers() {
        // the opponent opened ATE across the center (three tiles, so that the
        // leaves inferred are few); the side to move, holding what it was
        // dealt, picks with that move given
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 20, 5, 5, 0, 1, 20]);
        let board_before = game_state.board_tiles.to_vec();
        let opening = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 7,
            word: [1, 20, 5][..].into(),
            score: equity::Equity::new(6),
        };
        game_state
            .play(&game_config, &mut deal_rng, &opening)
            .unwrap();
        game_state.next_turn().unwrap();
        let last = LastMove {
            board_before: &board_before,
            play: &opening,
            held: infer::Held::Any,
        };
        let rack = game_state.current_player().rack.clone();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let params = || SimmerParams {
            num_sim_iters: 2,
            num_sim_plies: 2,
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
        };

        // the leaves are the inference's own, as the shell asks for them
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut simmer = Simmer::<_, _, false>::new(&game_config, &tabled, &klv, params()).unwrap();
        let leaves = simmer.kept_leaves(&rack, last.clone()).unwrap();
        assert!(!leaves.is_empty());
        let shell_leaves = infer::kept_leaves(
            &mut infer::InferTables::new(&game_config, &klv).unwrap(),
            &mut movegen::KurniaMoveGenerator::new(&game_config),
            &movegen::BoardSnapshot::new(
                &board_before,
                &game_config,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &rack,
            &opening,
            infer::FUZZ,
            1,
        )
        .unwrap();
        assert_eq!(leaves, shell_leaves);

        // and the move picked with the last move given is the one a decision
        // handed those leaves picks
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut by_hand =
            Simmer::<_, _, false>::new(&game_config, &tabled, &klv, params()).unwrap();
        by_hand.reseed(3);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        gen_simmer_candidates(
            &mut move_filter::GenMoves::Unfiltered,
            &mut move_generator,
            &board_snapshot,
            &rack,
            0,
            SIMMER_FIELD,
        )
        .unwrap();
        by_hand
            .begin_decision(&move_generator.plays, &game_state, 2, &shell_leaves)
            .unwrap();
        let want = move_generator.plays
            [top_candidate_play_index_by_mean(&by_hand.candidates).unwrap()]
        .play
        .clone();
        simmer.reseed(3);
        let mut picker = MovePicker::Simmer(Box::new(simmer));
        let mut picked = movegen::KurniaMoveGenerator::new(&game_config);
        picker
            .pick_a_move_after(
                &mut move_filter::GenMoves::Unfiltered,
                &mut picked,
                &board_snapshot,
                &game_state,
                &rack,
                (Some(last), &mut infer::Carried::default()),
            )
            .unwrap();
        assert!(picked.plays[0].play == want);
        // its sim drew the opponent's racks as that decision did, so every
        // candidate's mean is the same to the bit
        let MovePicker::Simmer(picked_simmer) = &picker else {
            unreachable!()
        };
        let means = |candidates: &[Candidate]| {
            candidates
                .iter()
                .map(|candidate| candidate.stats.mean())
                .collect::<Vec<_>>()
        };
        assert_eq!(means(&picked_simmer.candidates), means(&by_hand.candidates));
    }

    #[test]
    #[inline]
    fn a_sim_infers_each_opponent_move_from_what_it_inferred_at_the_last() {
        // late in a game, 70 tiles down in the bag's order: two sims play it
        // out, each player starting its inference of the opponent's move from
        // what its last one carried and the tiles it has put back since, as a
        // chain of inferences by hand does, and the carry changes what some
        // inference weighs
        let game_config = game_config::make_english_game_config();
        let kwg = kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap();
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(tile);
            }
        }
        let mut game_state = game_state::GameState::new(&game_config);
        for (square, &tile) in tiles[..70].iter().enumerate() {
            game_state.board_tiles[square] = if tile == 0 { 0x81 } else { tile };
        }
        game_state.players[0].rack = tiles[70..77].to_vec();
        game_state.players[1].rack = tiles[77..84].to_vec();
        game_state.bag.set_from_iter(tiles[84..].iter().copied());
        let (game_config, kwg, arm_tables, klv) = (
            std::sync::Arc::new(game_config),
            std::sync::Arc::new(kwg),
            std::sync::Arc::new(arm_tables),
            std::sync::Arc::new(klv),
        );
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let params = || SimmerParams {
            num_sim_iters: 2,
            num_sim_plies: 1,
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
        };
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut pickers = [0, 1].map(|_| {
            MovePicker::Simmer(Box::new(
                Simmer::<_, _, false>::new(&game_config, &tabled, &klv, params()).unwrap(),
            ))
        });
        let mut rng = simmer::DefaultRng::seed_from_u64(7);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mut tables = infer::InferTables::new(&game_config, &klv).unwrap();
        let mut infer_generator = movegen::KurniaMoveGenerator::new(&game_config);
        // each player's carry (the pickers' and the hand's) and the tiles it
        // has put back since
        let mut carried = [(); 2].map(|_| infer::Carried::default());
        let mut by_hand = [(); 2].map(|_| infer::Carried::default());
        let mut put_back = [Vec::new(), Vec::new()];
        let mut next = infer::Carried::default();
        let mut last: Option<(Vec<u8>, movegen::Play)> = None;
        let (mut weighed, mut changed, mut exchanges) = (0, 0, 0);
        let mut final_scores = vec![0; 2];
        loop {
            let player = game_state.turn as usize;
            let vocab_view = crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let board_snapshot = movegen::BoardSnapshot::new(
                &game_state.board_tiles,
                &game_config,
                &vocab_view,
                &klv,
            );
            let rack = game_state.current_player().rack.clone();
            pickers[player]
                .pick_a_move_after(
                    &mut move_filter::GenMoves::Unfiltered,
                    &mut move_generator,
                    &board_snapshot,
                    &game_state,
                    &rack,
                    (
                        last.as_ref().map(|(board_before, play)| LastMove {
                            board_before,
                            play,
                            held: infer::Held::Kept(&carried[player], &put_back[player]),
                        }),
                        &mut next,
                    ),
                )
                .unwrap();
            if let Some((board_before, play)) = &last {
                let mut infer_by_hand = |held, carried: &mut infer::Carried| {
                    let mut leaves = infer::PackedLeaves::new();
                    infer::kept_leaves_carried_into(
                        &mut tables,
                        &mut infer_generator,
                        &movegen::BoardSnapshot::new(
                            board_before,
                            &game_config,
                            &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                            &klv,
                        ),
                        &rack,
                        (play, held),
                        infer::InferOptions {
                            fuzz: infer::FUZZ,
                            threads: 1,
                            weigh_passes: false,
                        },
                        (&mut leaves, Some(&mut *carried)),
                    )
                    .unwrap();
                    // after an exchange, the whole racks the sim deals
                    infer::exchange_racks_into(&mut tables, carried, &mut leaves).unwrap();
                    (0..leaves.len())
                        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                        .collect::<Vec<_>>()
                };
                let mut hand_next = infer::Carried::default();
                let want = infer_by_hand(
                    infer::Held::Kept(&by_hand[player], &put_back[player]),
                    &mut hand_next,
                );
                let any = infer_by_hand(infer::Held::Any, &mut infer::Carried::default());
                let MovePicker::Simmer(simmer) = &pickers[player] else {
                    unreachable!()
                };
                let got = match &simmer.exchanged {
                    // after an exchange, its racks drawn in place: each listed
                    // rack is the one drawn at the middle of its share
                    Some(racks) => {
                        let total = want
                            .iter()
                            .map(|&(_, bits)| f64::from_bits(bits))
                            .sum::<f64>();
                        assert!((racks.total() - total).abs() <= 1e-9 * total);
                        let mut run = 0.0;
                        let mut counts = vec![0u8; racks.num_letters()];
                        (want.iter())
                            .map(|(_, bits)| {
                                let weight = f64::from_bits(*bits);
                                racks.pick_into(run + weight / 2.0, &mut counts);
                                run += weight;
                                let tiles = (0u8..)
                                    .zip(counts.iter())
                                    .flat_map(|(tile, &count)| {
                                        std::iter::repeat_n(tile, count as usize)
                                    })
                                    .collect::<Vec<_>>();
                                (tiles, *bits)
                            })
                            .collect::<Vec<_>>()
                    }
                    None => {
                        let leaves = &simmer.inferred;
                        (0..leaves.len())
                            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i).to_bits()))
                            .collect::<Vec<_>>()
                    }
                };
                exchanges += usize::from(simmer.exchanged.is_some());
                assert_eq!(got, want);
                weighed += usize::from(!want.is_empty());
                changed += usize::from(want != any);
                by_hand[player] = hand_next;
            }
            std::mem::swap(&mut carried[player], &mut next);
            let play = move_generator.plays[0].play.clone();
            put_back[player].clear();
            if let movegen::Play::Exchange { tiles } = &play {
                put_back[player].extend_from_slice(tiles);
            }
            let board_before = game_state.board_tiles.to_vec();
            game_state.play(&game_config, &mut rng, &play).unwrap();
            last = Some((board_before, play));
            match game_state
                .check_game_ended(&game_config, &mut final_scores)
                .unwrap()
            {
                game_state::CheckGameEnded::NotEnded => game_state.next_turn().unwrap(),
                _ => break,
            }
        }
        assert!(weighed > 1 && changed > 0 && exchanges > 0, "{exchanges}");
    }

    #[test]
    #[inline]
    fn the_lane_pick_weighs_every_move_in_its_window_and_keeps_the_earlier_on_a_tie() {
        let game_config = game_config::make_english_game_config();
        let (board_tiles, plays) = lanes_field(&game_config);
        for (window, want) in [(0, 0), (equity::SCALE, 1), (2 * equity::SCALE, 1)] {
            assert_eq!(
                lane_pick(&game_config, &board_tiles, &plays, window, &mut Vec::new()),
                want,
                "window {window}",
            );
        }
        // however far down the window it lies, the move leaving the fewest
        // lanes is weighed; one past the window is not
        let mut field = vec![plays[0].clone(); 1000];
        field.push(plays[1].clone());
        assert_eq!(
            lane_pick(
                &game_config,
                &board_tiles,
                &field,
                equity::SCALE,
                &mut Vec::new()
            ),
            1000
        );
        assert_eq!(
            lane_pick(&game_config, &board_tiles, &field, 0, &mut Vec::new()),
            0
        );
    }

    #[test]
    #[inline]
    fn deft_goes_out_only_to_win() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.bag.set_from_iter(std::iter::empty());
        let mover = game_state.turn as usize;
        game_state.players[mover].rack = vec![1, 20]; // AT
        game_state.players[1 - mover].rack = vec![5]; // E
        // the best keeps the T; the next goes out for 8, and twice the E's 1
        let plays = [
            place(30000, false, 7, 7, &[1], 20),
            place(20000, false, 7, 7, &[1, 20], 8),
        ];
        for (behind, want) in [(9, Some(1)), (10, None), (11, None)] {
            game_state.players[mover].score = equity::Equity::new(100 * equity::SCALE);
            game_state.players[1 - mover].score =
                equity::Equity::new((100 + behind) * equity::SCALE);
            assert_eq!(
                winning_out(&game_config, &game_state, &plays),
                want,
                "{behind} behind",
            );
        }
        game_state.players[1 - mover].score = equity::Equity::ZERO;
        game_state.bag.set_from_iter([5u8]);
        assert_eq!(
            winning_out(&game_config, &game_state, &plays),
            None,
            "not with a tile in the bag",
        );
    }

    #[test]
    #[inline]
    fn deft_leaves_one_in_the_bag_within_its_window() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        // plays[i] places 7 - i tiles and is 2i points below the best
        let plays = (0..7)
            .map(|i| movegen::ValuedMove {
                equity: equity::Equity::new(-2 * i * equity::SCALE),
                play: movegen::Play::Place {
                    down: false,
                    lane: 7,
                    idx: 0,
                    word: vec![1u8; 7 - i as usize][..].into(),
                    score: equity::Equity::new(0),
                },
            })
            .collect::<Vec<_>>();
        assert_eq!(DEFT_ONE_WINDOW, 6 * equity::SCALE);
        for (bag, fewest, want) in [
            (7, 0, Some(1)),
            (7, 1, None),
            (5, 0, Some(3)),
            (4, 0, None),
            (8, 1, None),
        ] {
            game_state.bag.set_from_iter(std::iter::repeat_n(5u8, bag));
            assert_eq!(
                one_in_the_bag(&game_config, &game_state, &plays, fewest),
                want,
                "bag {bag}, the move at {fewest}",
            );
        }
        // with one tile in the bag, a pass leaves one there, but that is no
        // rule
        let pass = movegen::ValuedMove {
            equity: equity::Equity::new(-equity::SCALE),
            play: movegen::Play::Exchange {
                tiles: [0u8; 0][..].into(),
            },
        };
        game_state.bag.set_from_iter([5u8]);
        assert_eq!(
            one_in_the_bag(&game_config, &game_state, &[plays[0].clone(), pass], 0),
            None,
        );
    }

    #[test]
    #[inline]
    fn a_footprint_holds_its_fills_and_the_first_empty_square_past_each_word() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        // the squares of a list, in order, as a set lists them
        let squares = |list: &[(i8, i8)]| {
            let mut s = (list.iter())
                .map(|&(row, col)| dim.at_on_board(row, col))
                .collect::<Vec<_>>();
            s.sort_unstable();
            s
        };
        let listed = |s: &Squares| {
            let mut v = Vec::new();
            s.each(|square| v.push(square));
            v
        };
        // AT on row 7 from column 5; an E and an A down column 4 from row 6,
        // the A making AAT along row 7
        let board_tiles = board_with(&game_config, 7, 0);
        let play = place(0, true, 4, 6, &[5, 1], 0).play;
        let fp = footprint(dim, &board_tiles, &play).unwrap();
        let malformed = matrix::Dim { rows: 15, cols: -1 };
        assert!(zone_lanes(&malformed, &fp.zone).is_err());
        assert_eq!(listed(&fp.fills), squares(&[(6, 4), (7, 4)]));
        assert_eq!(
            listed(&fp.zone),
            squares(&[
                (6, 4),
                (7, 4),
                (5, 4),
                (8, 4),
                (6, 3),
                (6, 5),
                (7, 3),
                (7, 7)
            ])
        );
        let (rows, cols) = zone_lanes(dim, &fp.zone).unwrap();
        assert_eq!((rows, cols), (0b111100000, 0b10111000));
        assert!(fp.on(0, 1 << 4) && !fp.on(!0, !(1 << 4)));
        // AT along row 0 from its corner, on the empty board: nothing past the
        // edges
        let empty = vec![0u8; dim.rows as usize * dim.cols as usize];
        let fp = footprint(dim, &empty, &place(0, false, 0, 0, &[1, 20], 0).play).unwrap();
        assert_eq!(listed(&fp.fills), squares(&[(0, 0), (0, 1)]));
        assert_eq!(
            listed(&fp.zone),
            squares(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)])
        );
        assert!(fp.on(1, 0) && !fp.on(!1, !0));
        // AT along row 0 from column 1, and along row 14 to column 13: the
        // squares just inside the edges are in the zone
        let fp = footprint(dim, &empty, &place(0, false, 0, 1, &[1, 20], 0).play).unwrap();
        assert_eq!(
            listed(&fp.zone),
            squares(&[(0, 1), (0, 2), (0, 0), (0, 3), (1, 1), (1, 2)])
        );
        let fp = footprint(dim, &empty, &place(0, false, 14, 12, &[1, 20], 0).play).unwrap();
        assert_eq!(
            listed(&fp.zone),
            squares(&[(14, 12), (14, 13), (14, 11), (14, 14), (13, 12), (13, 13)])
        );
        // a move placing no tiles has none
        let pass = movegen::Play::Exchange {
            tiles: [0u8; 0][..].into(),
        };
        let fp = footprint(dim, &board_tiles, &pass).unwrap();
        assert!(listed(&fp.zone).is_empty());
        assert!(!fp.on(!0, !0));
    }

    // a set of squares holds a board of any size: squares past the words it
    // keeps in place too, and a board of 30 by 30 has lanes for its zones
    #[test]
    #[inline]
    fn squares_hold_a_board_of_any_size() {
        let mut far = Squares::NONE;
        for square in [5, 600, 899] {
            far.set(square);
        }
        let mut each = Vec::new();
        far.each(|square| each.push(square));
        assert_eq!(each, [5, 600, 899]);
        let mut near = Squares::NONE;
        near.set(899);
        assert!(far.meets(&near) && near.meets(&far));
        let mut other = Squares::NONE;
        other.set(898);
        other.set(6);
        assert!(!far.meets(&other) && !other.meets(&far));
        let dim = matrix::Dim { rows: 30, cols: 30 };
        let (rows, cols) = zone_lanes(&dim, &far).unwrap();
        assert_eq!((rows, cols), (1 | 1 << 20 | 1 << 29, 1 | 1 << 5 | 1 << 29));
    }

    // the words AT, ATE, and ATT, with ATTT as well when wanted
    #[inline]
    fn at_lexicon(with_attt: bool) -> Vec<u8> {
        let mut words = vec![
            [1, 20][..].into(),
            [1, 20, 5][..].into(),
            [1, 20, 20][..].into(),
        ];
        if with_attt {
            words.push([1, 20, 20, 20][..].into());
        }
        words.sort_unstable();
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap()
        .to_vec()
    }

    // AT on row 7 from column 5, the bag empty, TT to move, the mover lead
    // points ahead, and the other side holding an E
    #[inline]
    fn at_endgame(game_config: &game_config::GameConfig, lead: i32) -> game_state::GameState {
        at_endgame_on(game_config, 7, lead)
    }

    // the same with AT on the row given
    #[inline]
    fn at_endgame_on(
        game_config: &game_config::GameConfig,
        row: usize,
        lead: i32,
    ) -> game_state::GameState {
        let mut game_state = game_state::GameState::new(game_config);
        game_state.bag.set_from_iter(std::iter::empty());
        let mover = game_state.turn as usize;
        game_state.players[mover].rack = vec![20, 20]; // TT
        game_state.players[1 - mover].rack = vec![5]; // E
        game_state.players[mover].score = equity::Equity::new((100 + lead) * equity::SCALE);
        game_state.players[1 - mover].score = equity::Equity::new(100 * equity::SCALE);
        game_state
            .board_tiles
            .copy_from_slice(&board_with(game_config, row, 0));
        game_state
    }

    // a choice's value on footprints alone, reckoned reply by reply as
    // value_after reckons it: the other side's moves the choice leaves
    // standing against the mover's outs it leaves standing, all on the board
    // as it is
    #[inline]
    fn value_on_footprints_by_hand<N: kwg::Node, L: kwg::Node>(
        first: &OutInTwo<'_, N, L>,
        i: usize,
    ) -> i64 {
        let outs = first
            .standing_outs(&first.choices[i], 0, 0)
            .map(|(s, fp)| (s, fp.zone.clone()))
            .collect::<Vec<_>>();
        value_on_footprints_against(first, i, &outs)
    }

    // a choice's value on footprints as value_on_footprints_by_hand reckons
    // it, but against its leftover's outs on the board after it, from a whole
    // generation there
    #[inline]
    fn value_with_outs_after_by_hand<N: kwg::Node, L: kwg::Node>(
        first: &OutInTwo<'_, N, L>,
        i: usize,
        scratch: &mut Scratch,
    ) -> i64 {
        let choice = &first.choices[i];
        let game_config = first.board_snapshot.game_config;
        let dim = game_config.board_layout().dim();
        let left = first.left(choice);
        glance::board_after(
            game_config,
            &first.game_state.board_tiles,
            &choice.play,
            &mut scratch.after,
        );
        gen_plays(
            &mut scratch.generator,
            first.board_snapshot,
            &scratch.after,
            left,
            !0,
            !0,
        )
        .unwrap();
        let mut outs = (scratch.generator.plays.iter())
            .filter(|m| tiles_placed(&m.play) == left.len())
            .map(|m| {
                (
                    play_score(&m.play),
                    footprint(dim, &scratch.after, &m.play).unwrap().zone,
                )
            })
            .collect::<Vec<_>>();
        outs.sort_unstable_by_key(|&(s, _)| std::cmp::Reverse(s));
        value_on_footprints_against(first, i, &outs)
    }

    // a choice's value against the other side's moves it leaves standing on
    // the board as it is and these outs of the mover, best first
    #[inline]
    fn value_on_footprints_against<N: kwg::Node, L: kwg::Node>(
        first: &OutInTwo<'_, N, L>,
        i: usize,
        outs: &[(i64, Squares)],
    ) -> i64 {
        let choice = &first.choices[i];
        let s_m = choice.score;
        let c = s_m + first.other_twice;
        if first.left(choice).is_empty() {
            return c;
        }
        let left_twice = twice(first.board_snapshot.game_config, first.left(choice));
        let stuck = -i64::from(10 * equity::SCALE) - left_twice;
        let mut v = match outs.first() {
            Some(&(best, _)) => c + best,
            None => s_m + stuck,
        };
        for r in &first.replies {
            if choice.footprint.fills.meets(&r.footprint.zone) {
                continue;
            }
            if r.out {
                v = v.min(s_m - r.score - left_twice);
                continue;
            }
            match outs.iter().find(|(_, zone)| !r.footprint.fills.meets(zone)) {
                Some(&(s_u, _)) => v = v.min(c - r.weight + s_u),
                None => v = v.min(s_m - r.score + stuck),
            }
        }
        v
    }

    #[test]
    #[inline]
    fn out_in_two_raises_a_choice_whose_move_opens_its_out() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(at_lexicon(true).to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 14, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        // on the bottom row, ATT (9, its T on a triple word) leaves the E no
        // move, and the T it keeps no out on the board as it is but ATTT,
        // which ATT itself opens (4): stuck there, 9 less the penalty and
        // twice the T; hoping for an out as good as ATT, 9, twice the E, and 9
        // again; and with ATTT, 9, twice the E, and 4. ATTT at once (12) goes
        // out
        let att = place(0, false, 14, 5, &[0, 0, 20], 9);
        let attt = place(0, false, 14, 5, &[0, 0, 20, 20], 12);
        let game_state = at_endgame_on(&game_config, 14, -15);
        let mut scratch = <Scratch>::new(&game_config);
        let first = OutInTwo::new(&board_snapshot, &game_state, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(first.choices.len(), 2);
        let at = |play: &movegen::Play| first.choices.iter().position(|c| c.play == *play).unwrap();
        let (i, j) = (at(&att.play), at(&attt.play));
        let (mut values, hopes) = first.values_and_hopes();
        let scale = i64::from(equity::SCALE);
        assert_eq!((values[i], hopes[i]), (-3 * scale, 20 * scale));
        assert_eq!((values[j], hopes[j]), (14 * scale, i64::MIN));
        first.raise_openers(&mut scratch, &mut values, &hopes);
        assert_eq!((values[i], values[j]), (15 * scale, 14 * scale));
        // ATT and ATTT next beat ATTT at once unless that already wins
        for (lead, wins) in [(-15, false), (-14, false), (-13, true)] {
            let game_state = at_endgame_on(&game_config, 14, lead);
            let found = out_in_two(
                &board_snapshot,
                &game_state,
                std::slice::from_ref(&attt),
                0,
                &mut <Scratch>::new(&game_config),
            )
            .unwrap();
            assert_eq!(found.is_none(), wins, "{lead} ahead");
            assert!(found.is_none_or(|play| play == att.play), "{lead} ahead");
        }
    }

    // a choice's value as OutInTwo::value_after reckons it, but from whole
    // generations of both racks on the board after it
    #[inline]
    fn value_after_in_full<N: kwg::Node, L: kwg::Node>(
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        play: &movegen::Play,
        scratch: &mut Scratch,
    ) -> Option<i64> {
        let game_config = board_snapshot.game_config;
        let dim = game_config.board_layout().dim();
        let mover = game_state.turn as usize;
        let rack = &game_state.players[mover].rack;
        let other_rack = &game_state.players[1 - mover].rack;
        if !after_play::<play_scorer::PlayScorer>(
            game_config,
            &game_state.board_tiles,
            rack,
            play,
            &mut scratch.after,
            &mut scratch.kept,
        ) {
            return None;
        }
        let s_m = play_score(play);
        let c = s_m + twice(game_config, other_rack);
        if scratch.kept.is_empty() {
            return Some(c);
        }
        let kept_twice = twice(game_config, &scratch.kept);
        let stuck = -i64::from(10 * equity::SCALE) - kept_twice;
        gen_plays(
            &mut scratch.generator,
            board_snapshot,
            &scratch.after,
            &scratch.kept,
            !0,
            !0,
        )
        .unwrap();
        let mut outs = scratch
            .generator
            .plays
            .iter()
            .filter(|m| tiles_placed(&m.play) == scratch.kept.len())
            .map(|m| {
                (
                    play_score(&m.play),
                    footprint(dim, &scratch.after, &m.play).unwrap().zone,
                )
            })
            .collect::<Vec<_>>();
        outs.sort_unstable_by_key(|&(s, _)| std::cmp::Reverse(s));
        let mut v = match outs.first() {
            Some(&(best, _)) => c + best,
            None => s_m + stuck,
        };
        gen_plays(
            &mut scratch.generator,
            board_snapshot,
            &scratch.after,
            other_rack,
            !0,
            !0,
        )
        .unwrap();
        for m in scratch.generator.plays.iter() {
            if !matches!(m.play, movegen::Play::Place { .. }) {
                continue;
            }
            let s_x = play_score(&m.play);
            if tiles_placed(&m.play) == other_rack.len() {
                v = v.min(s_m - s_x - kept_twice);
                continue;
            }
            used_tiles::<play_scorer::PlayScorer>(&m.play, &mut scratch.used);
            let w_x = s_x + twice(game_config, &scratch.used);
            let fills = footprint(dim, &scratch.after, &m.play).unwrap().fills;
            match outs.iter().find(|(_, zone)| !fills.meets(zone)) {
                Some(&(s_u, _)) => v = v.min(c - w_x + s_u),
                None => v = v.min(s_m - s_x + stuck),
            }
        }
        Some(v)
    }

    #[test]
    #[inline]
    fn out_in_two_blocks_an_out_and_keeps_a_move_that_wins() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(at_lexicon(false).to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 7, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        // AT down column 5 (2) leaves the E its ATE along row 7 (6, on the
        // center's double word) and down column 5: 2 less 6 less twice the T
        // kept. ATT along row 7 (6) leaves the E no move and the T its AT
        // down: 6, twice the E, and 2
        let at_down = place(0, true, 5, 7, &[0, 20], 2);
        let att_along = place(0, false, 7, 5, &[0, 0, 20], 6).play;
        let game_state = at_endgame(&game_config, 0);
        let mut scratch = <Scratch>::new(&game_config);
        let first = OutInTwo::new(&board_snapshot, &game_state, &mut scratch)
            .unwrap()
            .unwrap();
        let value_of = |play: &movegen::Play, scratch: &mut Scratch| {
            let i = first.choices.iter().position(|c| c.play == *play).unwrap();
            first.value_after(scratch, i, i64::MIN).unwrap()
        };
        assert_eq!(
            value_of(&at_down.play, &mut scratch),
            Some(-6 * i64::from(equity::SCALE))
        );
        assert_eq!(
            value_of(&att_along, &mut scratch),
            Some(10 * i64::from(equity::SCALE))
        );
        for (lead, blocks) in [(-20, true), (6, true), (7, false)] {
            let game_state = at_endgame(&game_config, lead);
            let found = out_in_two(
                &board_snapshot,
                &game_state,
                std::slice::from_ref(&at_down),
                0,
                &mut <Scratch>::new(&game_config),
            )
            .unwrap();
            assert_eq!(found.is_some(), blocks, "{lead} ahead");
            assert!(
                found.is_none_or(|play| play == att_along),
                "{lead} ahead: not ATT along row 7"
            );
        }
    }

    #[test]
    #[inline]
    fn out_in_two_keeps_the_play_at_fewest_on_a_tie() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let words: Vec<bites::Bites> = vec![[1u8, 20][..].into()]; // AT alone
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        board_tiles[dim.at_on_board(7, 7)] = 1; // A
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let mut game_state = at_endgame(&game_config, -10);
        game_state.board_tiles.copy_from_slice(&board_tiles);
        // AT along row 7 and AT down column 7 (2 each) mirror each other: each
        // leaves the E no move and the T kept the other, and is worth 2, twice
        // the E, and 2 again
        let along = place(0, false, 7, 7, &[0, 20], 2);
        let down = place(0, true, 7, 7, &[0, 20], 2);
        let mut scratch = <Scratch>::new(&game_config);
        let first = OutInTwo::new(&board_snapshot, &game_state, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(first.choices.len(), 2);
        for play in [&along.play, &down.play] {
            let i = first.choices.iter().position(|c| c.play == *play).unwrap();
            assert_eq!(
                first.value_after(&mut scratch, i, i64::MIN).unwrap(),
                Some(6 * i64::from(equity::SCALE))
            );
        }
        let found = out_in_two(
            &board_snapshot,
            &game_state,
            std::slice::from_ref(&along),
            0,
            &mut <Scratch>::new(&game_config),
        )
        .unwrap();
        assert!(
            found.is_none(),
            "a move only as good replaced the play at fewest"
        );
    }

    #[test]
    #[inline]
    fn out_in_two_sees_an_out_its_move_opens() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(at_lexicon(true).to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 7, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        // ATT along row 7 (6) opens ATTT (4) for the T it keeps, beside its AT
        // down (2): 6, twice the E, and 4; ATTT at once goes out for 8 and
        // twice the E
        let at_down = place(0, true, 5, 7, &[0, 20], 2);
        let att_along = place(0, false, 7, 5, &[0, 0, 20], 6).play;
        let attt_along = place(0, false, 7, 5, &[0, 0, 20, 20], 8).play;
        let game_state = at_endgame(&game_config, 0);
        let mut scratch = <Scratch>::new(&game_config);
        let first = OutInTwo::new(&board_snapshot, &game_state, &mut scratch)
            .unwrap()
            .unwrap();
        let value_of = |play: &movegen::Play, scratch: &mut Scratch| {
            let i = first.choices.iter().position(|c| c.play == *play).unwrap();
            first.value_after(scratch, i, i64::MIN).unwrap()
        };
        assert_eq!(
            value_of(&att_along, &mut scratch),
            Some(12 * i64::from(equity::SCALE))
        );
        assert_eq!(
            value_of(&attt_along, &mut scratch),
            Some(10 * i64::from(equity::SCALE))
        );
        let found = out_in_two(
            &board_snapshot,
            &game_state,
            &[at_down],
            0,
            &mut <Scratch>::new(&game_config),
        )
        .unwrap();
        assert!(found.is_some_and(|play| play == att_along));
    }

    // deft with the bag empty: going out when that wins, else out in two's
    // move
    #[test]
    #[inline]
    fn deft_plays_out_in_two_when_going_out_would_lose() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(at_lexicon(false).to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 7, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        // ATT down column 5 goes out for 5 (its last T on a triple letter) and
        // twice the E; ATT along row 7 is worth 10 by out in two
        let att_down = place(0, true, 5, 7, &[0, 20, 20], 5).play;
        let att_along = place(0, false, 7, 5, &[0, 0, 20], 6).play;
        for (lead, want) in [(-6, &att_down), (-7, &att_along), (-9, &att_along)] {
            let game_state = at_endgame(&game_config, lead);
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
            let mut deft =
                MovePicker::<kwg::Node24, kwg::Node24>::Deft(Deft::new(DEFAULT_DEFT_WINDOW, None));
            deft.pick_a_move(
                &mut filtered_movegen,
                &mut move_generator,
                &board_snapshot,
                &game_state,
                &game_state.players[game_state.turn as usize].rack,
            )
            .unwrap();
            assert_eq!(move_generator.plays.len(), 1);
            assert!(move_generator.plays[0].play == *want, "{lead} ahead");
        }
    }

    // deft with two to a rack's worth of tiles in the bag: ATT along row 7 (6)
    // is its best and keeps a T, ATT down column 5 (5) plays both
    #[test]
    #[inline]
    fn deft_leaves_one_in_the_bag_when_a_move_near_its_best_can() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(at_lexicon(false).to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 7, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let att_down = place(0, true, 5, 7, &[0, 20, 20], 5).play;
        let att_along = place(0, false, 7, 5, &[0, 0, 20], 6).play;
        for (bag, want) in [(3, &att_down), (4, &att_along)] {
            let mut game_state = at_endgame(&game_config, 0);
            game_state.bag.set_from_iter(std::iter::repeat_n(5u8, bag));
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
            let mut deft = MovePicker::<kwg::Node24, kwg::Node24>::Deft(Deft::new(0, None));
            deft.pick_a_move(
                &mut filtered_movegen,
                &mut move_generator,
                &board_snapshot,
                &game_state,
                &game_state.players[game_state.turn as usize].rack,
            )
            .unwrap();
            assert!(move_generator.plays[0].play == *want, "bag {bag}");
        }
    }

    // words of the letters A, C, E, N, R, S, and T
    static END_WORDS: &[&str] = &[
        "AE", "AN", "AR", "AS", "AT", "EA", "EN", "ER", "ES", "ET", "NA", "NE", "RE", "ST", "TA",
        "TE", "ANT", "ANTS", "ARE", "ART", "ARTS", "ATE", "CAN", "CANE", "CANES", "CANS", "CAR",
        "CARE", "CARES", "CARS", "CART", "CARTS", "CASE", "CAST", "CASTE", "CAT", "CATS", "CENT",
        "CENTS", "CRATE", "CRATES", "EAR", "EARN", "EARNS", "EARS", "EAST", "EAT", "EATS", "ERA",
        "ERAS", "NEAR", "NEARS", "NEAT", "NEST", "NET", "NETS", "RACE", "RACES", "RAN", "RANT",
        "RANTS", "RAT", "RATE", "RATES", "RATS", "REACT", "REACTS", "SAT", "SCAN", "SCANT", "SCAR",
        "SCARE", "SEA", "SEAT", "SEATS", "SENT", "SET", "STAR", "STARE", "START", "STERN", "TAN",
        "TANS", "TAR", "TARE", "TARS", "TART", "TARTS", "TEA", "TEAR", "TEARS", "TEAS", "TEN",
        "TENS", "TENT", "TENTS", "TRACE", "TRACES", "TRANCE", "TRANCES", "TREAT", "TREATS",
    ];

    #[inline]
    fn end_words_kwg(game_config: &game_config::GameConfig) -> kwg::Kwg<kwg::Node24> {
        let reader = alphabet::AlphabetReader::new_for_words(game_config.alphabet());
        let mut word_buf = Vec::new();
        let mut words = Vec::<bites::Bites>::new();
        for w in END_WORDS {
            reader.set_word(w, &mut word_buf).unwrap();
            words.push(word_buf[..].into());
        }
        words.sort_unstable();
        kwg::kbwg_from_bytes_alloc(
            build::build(
                build::BuildContent::Gaddawg,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                &words,
            )
            .unwrap()
            .to_vec(),
            false,
        )
        .unwrap()
    }

    // deft's picks on a board and racks, its move as the movegen prints it
    #[inline]
    fn deft_picks<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
    ) -> String {
        picks_of(
            Deft::new(DEFAULT_DEFT_WINDOW, None),
            board_snapshot,
            game_state,
        )
    }

    #[inline]
    fn picks_of<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
        deft: Deft,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
    ) -> String {
        let mut move_generator = movegen::KurniaMoveGenerator::new(board_snapshot.game_config);
        let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
        let mut deft = MovePicker::<N, L>::Deft(deft);
        deft.pick_a_move(
            &mut filtered_movegen,
            &mut move_generator,
            board_snapshot,
            game_state,
            &game_state.players[game_state.turn as usize].rack,
        )
        .unwrap();
        assert_eq!(move_generator.plays.len(), 1);
        move_generator.plays[0]
            .play
            .fmt(board_snapshot)
            .unwrap()
            .to_string()
    }

    // with the bag empty, deft goes out when that wins even where out in two
    // would keep another move that it also values as a win: holding ACERST
    // against an A, CRATES along row 12 (23) goes out, while CASTE (28), the
    // move at fewest, keeps the R
    #[test]
    #[inline]
    fn deft_takes_a_winning_out_over_a_richer_move_that_also_wins() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut fen_parser =
            display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
        let board_tiles = fen_parser
            .parse("15/15/15/15/15/15/15/6CARE5/6A8/6N8/6EATS5/15/15/15/15")
            .unwrap()
            .to_vec();
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.board_tiles.copy_from_slice(&board_tiles);
        game_state.bag.set_from_iter(std::iter::empty());
        let mover = game_state.turn as usize;
        rack_reader
            .set_word("ACERST", &mut game_state.players[mover].rack)
            .unwrap();
        rack_reader
            .set_word("A", &mut game_state.players[1 - mover].rack)
            .unwrap();
        assert_eq!(deft_picks(&board_snapshot, &game_state), "12B CRATES 23");
        // without its winning out, deft would keep CASTE
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
        filtered_movegen
            .gen_moves(
                &mut move_generator,
                &board_snapshot,
                &game_state.players[mover].rack,
                0,
                usize::MAX,
                None,
            )
            .unwrap();
        let plays = &move_generator.plays;
        let fewest = lane_pick(
            &game_config,
            &board_tiles,
            plays,
            DEFAULT_DEFT_WINDOW,
            &mut Vec::new(),
        );
        assert_eq!(
            plays[fewest].play.fmt(&board_snapshot).unwrap().to_string(),
            "F6 CASTE 28"
        );
        assert!(
            out_in_two(
                &board_snapshot,
                &game_state,
                plays,
                fewest,
                &mut <Scratch>::new(&game_config),
            )
            .unwrap()
            .is_none()
        );
    }

    // with the bag empty and no out that wins, deft plays out in two's move:
    // holding ERS against AT 30 behind, E(A)RS (7) goes out, where the play at
    // fewest is ES (13), which keeps the R
    #[test]
    #[inline]
    fn deft_plays_out_in_two_over_the_play_at_fewest() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut fen_parser =
            display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
        let board_tiles = fen_parser
            .parse("15/15/15/15/15/15/15/6CARE5/6A8/6N8/6EATS5/15/15/15/15")
            .unwrap()
            .to_vec();
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.board_tiles.copy_from_slice(&board_tiles);
        game_state.bag.set_from_iter(std::iter::empty());
        let mover = game_state.turn as usize;
        rack_reader
            .set_word("ERS", &mut game_state.players[mover].rack)
            .unwrap();
        rack_reader
            .set_word("AT", &mut game_state.players[1 - mover].rack)
            .unwrap();
        game_state.players[mover].score = equity::Equity::new(170 * equity::SCALE);
        game_state.players[1 - mover].score = equity::Equity::new(200 * equity::SCALE);
        assert_eq!(deft_picks(&board_snapshot, &game_state), "H10 E(A)RS 7");
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
        filtered_movegen
            .gen_moves(
                &mut move_generator,
                &board_snapshot,
                &game_state.players[mover].rack,
                0,
                usize::MAX,
                None,
            )
            .unwrap();
        let plays = &move_generator.plays;
        let fewest = lane_pick(
            &game_config,
            &board_tiles,
            plays,
            DEFAULT_DEFT_WINDOW,
            &mut Vec::new(),
        );
        assert_eq!(
            plays[fewest].play.fmt(&board_snapshot).unwrap().to_string(),
            "F10 ES 13"
        );
        assert_eq!(winning_out(&game_config, &game_state, plays), None);
    }

    // near the end of the bag, deft weighs every move: holding ETT with three
    // tiles in the bag, the first move near its best that leaves exactly one
    // there ranks past the eight moves a field once held
    #[test]
    #[inline]
    fn deft_weighs_every_move_near_the_end_of_the_bag() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let board_tiles = board_with(&game_config, 7, 0);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.board_tiles.copy_from_slice(&board_tiles);
        game_state.bag.set_from_iter(std::iter::repeat_n(5u8, 3));
        let mover = game_state.turn as usize;
        game_state.players[mover].rack = vec![5, 20, 20]; // ETT
        assert_eq!(deft_picks(&board_snapshot, &game_state), "H7 ET 10");
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
        filtered_movegen
            .gen_moves(
                &mut move_generator,
                &board_snapshot,
                &game_state.players[mover].rack,
                0,
                usize::MAX,
                None,
            )
            .unwrap();
        let at = move_generator
            .plays
            .iter()
            .position(|m| m.play.fmt(&board_snapshot).unwrap().to_string() == "H7 ET 10")
            .unwrap();
        assert!(at >= 8, "it ranks {at}");
    }

    // every choice valued on its zone's lanes alone is valued as on the whole
    // board after it, and on footprints as reckoned reply by reply
    #[test]
    #[inline]
    fn out_in_two_values_each_choice_as_the_slow_ways_do() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let mut word_buf = Vec::new();
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
        let mut fen_parser =
            display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
        let (mut valued, mut most_raised) = (0, 0);
        for fen in [
            "15/15/15/15/15/15/15/6CARE5/6A8/6N8/6EATS5/15/15/15/15",
            "15/15/15/15/15/15/15/4TRANCE5/15/6NEST5/15/15/15/15/15",
        ] {
            let board_tiles = fen_parser.parse(fen).unwrap().to_vec();
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let board_snapshot =
                movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
            // the last four give the other side more tiles than it can go out
            // with, so its blocks set many values
            for (mine, theirs) in [
                ("ERS", "AT"),
                ("ACT", "NE"),
                ("ARTS", "EN"),
                ("E", "ST"),
                ("NRT", "AES"),
                ("CENT", "RA"),
                ("ERS", "CENS"),
                ("ACT", "ARRT"),
                ("ARTS", "CCNR"),
                ("NRT", "EENRT"),
            ] {
                let mut game_state = game_state::GameState::new(&game_config);
                game_state.bag.set_from_iter(std::iter::empty());
                game_state.board_tiles.copy_from_slice(&board_tiles);
                let mover = game_state.turn as usize;
                rack_reader.set_word(mine, &mut word_buf).unwrap();
                game_state.players[mover].rack = word_buf.clone();
                rack_reader.set_word(theirs, &mut word_buf).unwrap();
                game_state.players[1 - mover].rack = word_buf.clone();
                let mut scratch = <Scratch>::new(&game_config);
                let mut whole = <Scratch>::new(&game_config);
                let first = OutInTwo::new(&board_snapshot, &game_state, &mut scratch)
                    .unwrap()
                    .unwrap();
                let (values, hopes) = first.values_and_hopes();
                let mut raised_values = values.clone();
                first.raise_openers(&mut scratch, &mut raised_values, &hopes);
                let mut raised = 0;
                for (i, choice) in first.choices.iter().enumerate() {
                    let value_after = first.value_after(&mut scratch, i, i64::MIN).unwrap();
                    assert_eq!(
                        value_after,
                        value_after_in_full(&board_snapshot, &game_state, &choice.play, &mut whole),
                        "{fen} {mine} against {theirs}: {}",
                        choice.play.fmt(&board_snapshot).unwrap(),
                    );
                    // with a floor, the value when above it, else none
                    let v = value_after.unwrap();
                    for (floor, want) in [(v - 1, Some(v)), (v, None), (v + 1, None)] {
                        assert_eq!(
                            first.value_after(&mut scratch, i, floor).unwrap(),
                            want,
                            "{fen} {mine} against {theirs}, floor {floor}: {}",
                            choice.play.fmt(&board_snapshot).unwrap(),
                        );
                    }
                    assert_eq!(
                        values[i],
                        value_on_footprints_by_hand(&first, i),
                        "{fen} {mine} against {theirs}, on footprints: {}",
                        choice.play.fmt(&board_snapshot).unwrap(),
                    );
                    // a choice that may open an out is raised to its value
                    // with its leftover's outs on the board after it, every
                    // one of them
                    let want = if hopes[i] > values[i] {
                        raised += 1;
                        values[i].max(value_with_outs_after_by_hand(&first, i, &mut whole))
                    } else {
                        values[i]
                    };
                    assert_eq!(
                        raised_values[i],
                        want,
                        "{fen} {mine} against {theirs}, raised: {}",
                        choice.play.fmt(&board_snapshot).unwrap(),
                    );
                    // a raised value bounds the value after from above
                    assert!(
                        hopes[i] <= values[i] || raised_values[i] >= v,
                        "{fen} {mine} against {theirs}, bound: {}",
                        choice.play.fmt(&board_snapshot).unwrap(),
                    );
                    valued += 1;
                }
                most_raised = most_raised.max(raised);
            }
        }
        assert!(valued > 100, "only {valued} choices valued");
        assert!(most_raised > 16, "at most {most_raised} raised at once");
    }

    // out in two's move by brute force, and its place in the order of the
    // raised values: every move valued in full on the board after it, in that
    // order; the first of the best, when it beats the play at fewest
    #[inline]
    fn out_in_two_by_brute_force<N: kwg::Node, L: kwg::Node>(
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
        fewest_play: &movegen::Play,
    ) -> Option<(movegen::Play, usize)> {
        let game_config = board_snapshot.game_config;
        let mut scratch = <Scratch>::new(game_config);
        let mut whole = <Scratch>::new(game_config);
        let first = OutInTwo::new(board_snapshot, game_state, &mut scratch)
            .unwrap()
            .unwrap();
        first.choices.iter().position(|c| c.play == *fewest_play)?;
        let fewest_value =
            value_after_in_full(board_snapshot, game_state, fewest_play, &mut whole)?;
        if first.lead + fewest_value > 0 {
            return None;
        }
        let (mut values, hopes) = first.values_and_hopes();
        first.raise_openers(&mut scratch, &mut values, &hopes);
        let mut order = (0..first.choices.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(values[i]), i));
        let mut best: Option<(i64, usize)> = None;
        for (rank, &i) in order.iter().enumerate() {
            let play = &first.choices[i].play;
            if play == fewest_play {
                continue;
            }
            let Some(v) = value_after_in_full(board_snapshot, game_state, play, &mut whole) else {
                continue;
            };
            if best.is_none_or(|(b, _)| v > b) {
                best = Some((v, rank));
            }
        }
        best.filter(|&(v, _)| v > fewest_value)
            .map(|(_, rank)| (first.choices[order[rank]].play.clone(), rank))
    }

    // out in two's move is, of every move valued again in full on the board
    // after it, the best, the first by raised value on a tie, when it beats
    // the play at fewest: no bound passes over a move that could be it.
    // Holding AAN against RTT, or AAE against NR, on the first board, that
    // move ranks past the best three by value
    #[test]
    #[inline]
    fn out_in_two_takes_the_best_of_every_move_valued_again() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let mut word_buf = Vec::new();
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
        let mut fen_parser =
            display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
        let (mut found_any, mut deep) = (0, 0);
        for fen in [
            "15/15/15/15/15/15/15/6CARE5/6A8/6N8/6EATS5/15/15/15/15",
            "15/15/15/15/15/15/15/4TRANCE5/15/6NEST5/15/15/15/15/15",
        ] {
            let board_tiles = fen_parser.parse(fen).unwrap().to_vec();
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let board_snapshot =
                movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
            for (mine, theirs) in [
                ("ERS", "AT"),
                ("ACT", "NE"),
                ("ARTS", "EN"),
                ("E", "ST"),
                ("NRT", "AES"),
                ("CENT", "RA"),
                ("ERS", "CENS"),
                ("ACT", "ARRT"),
                ("ARTS", "CCNR"),
                ("NRT", "EENRT"),
                ("AAN", "RTT"),
                ("AAE", "NR"),
            ] {
                for lead in [-60, -30, -15, -5, 0, 5] {
                    let mut game_state = game_state::GameState::new(&game_config);
                    game_state.bag.set_from_iter(std::iter::empty());
                    game_state.board_tiles.copy_from_slice(&board_tiles);
                    let mover = game_state.turn as usize;
                    rack_reader.set_word(mine, &mut word_buf).unwrap();
                    game_state.players[mover].rack = word_buf.clone();
                    rack_reader.set_word(theirs, &mut word_buf).unwrap();
                    game_state.players[1 - mover].rack = word_buf.clone();
                    game_state.players[mover].score =
                        equity::Equity::new((100 + lead) * equity::SCALE);
                    game_state.players[1 - mover].score = equity::Equity::new(100 * equity::SCALE);
                    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
                    move_filter::GenMoves::Unfiltered
                        .gen_moves(
                            &mut move_generator,
                            &board_snapshot,
                            &game_state.players[mover].rack,
                            0,
                            usize::MAX,
                            None,
                        )
                        .unwrap();
                    let plays = &move_generator.plays;
                    let fewest = lane_pick(
                        &game_config,
                        &board_tiles,
                        plays,
                        DEFAULT_DEFT_WINDOW,
                        &mut Vec::new(),
                    );
                    let found = out_in_two(
                        &board_snapshot,
                        &game_state,
                        plays,
                        fewest,
                        &mut <Scratch>::new(&game_config),
                    )
                    .unwrap();
                    let want = out_in_two_by_brute_force(
                        &board_snapshot,
                        &game_state,
                        &plays[fewest].play,
                    );
                    let shown =
                        |play: &movegen::Play| play.fmt(&board_snapshot).unwrap().to_string();
                    assert_eq!(
                        found.as_ref().map(shown),
                        want.as_ref().map(|(play, _)| shown(play)),
                        "{fen} {mine} against {theirs}, {lead} ahead",
                    );
                    found_any += usize::from(want.is_some());
                    deep += usize::from(want.is_some_and(|(_, rank)| rank >= 3));
                }
            }
        }
        assert!(found_any > 0 && deep > 0, "{found_any} found, {deep} deep");
    }

    #[test]
    #[inline]
    fn a_positional_term_parses_its_values_file() {
        let term =
            PositionalTerm::parse("# by square\n3 1 7 -2\n\n2 1 1 -1.5 # the star\n1 2 5 0.0004\n")
                .unwrap();
        let want = vec![((1, 2, 5), 0), ((2, 1, 1), -1500), ((3, 1, 7), -2000)];
        assert_eq!(term.values, PositionalTerm::new(want).unwrap().values);
        for empty in ["", "# none\n"] {
            assert_eq!(
                PositionalTerm::parse(empty).unwrap().values,
                PositionalTerm::new(Vec::new()).unwrap().values
            );
        }
        assert_eq!(
            PositionalTerm::parse("1 1 1 2\n0 0 1 2\n3 1 0 2\n2 1 1 -1\n")
                .unwrap()
                .values,
            PositionalTerm::new(vec![((2, 1, 1), -1000)])
                .unwrap()
                .values
        );
        assert_eq!(
            PositionalTerm::parse("1 1 1 2\n").unwrap().values,
            PositionalTerm::new(Vec::new()).unwrap().values
        );
        for ending in ["\r\n", "\r"] {
            let read = PositionalTerm::parse(
                &"3 1 7 -2\n2 1 1 -1.5\n1 2 5 0.0004\n".replace('\n', ending),
            );
            assert_eq!(read.unwrap().values, term.values, "{ending:?}");
        }
        for refused in [
            "3 1 1\n",
            "3 1 1 2 5\n",
            "3 1 1 inf\n",
            "3 1 1 NaN\n",
            "3 1 1 3e9\n",
        ] {
            assert!(PositionalTerm::parse(refused).is_err(), "{refused:?}");
        }
        // a kind of square given again takes its last value
        let again = PositionalTerm::parse("3 1 1 2\n2 1 1 -1\n3 1 1 4\n3 1 1 -3\n").unwrap();
        let want = vec![((2, 1, 1), -1000), ((3, 1, 1), -3000)];
        assert_eq!(again.values, PositionalTerm::new(want).unwrap().values);
    }

    #[test]
    #[inline]
    fn a_positional_term_values_the_premium_squares_a_board_leaves_in_reach() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let term = PositionalTerm::parse("3 1 7 -2\n2 1 1 -1.5\n").unwrap();
        let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let mut reach = Vec::new();
        assert_eq!(term.value_of(&game_config, &board_tiles, &mut reach), -1500);
        board_tiles[dim.at_on_board(7, 7)] = 1;
        assert_eq!(term.value_of(&game_config, &board_tiles, &mut reach), -8000);
    }

    #[test]
    #[inline]
    fn a_positional_term_adds_to_each_moves_equity_and_orders_them_by_it() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let term = PositionalTerm::parse("2 1 1 -5\n").unwrap();
        let exchange = movegen::ValuedMove {
            equity: equity::Equity::new(12000),
            play: movegen::Play::Exchange {
                tiles: [5u8][..].into(),
            },
        };
        let mut plays = vec![
            exchange.clone(),
            place(10000, false, 7, 7, &[1, 20], 4),
            place(10000, false, 7, 6, &[1, 20], 4),
        ];
        term.add_to(
            &game_config,
            &board_tiles,
            &mut plays,
            &mut <Scratch>::new(&game_config),
        )
        .unwrap();
        assert!(plays[0] == place(15000, false, 7, 6, &[1, 20], 4));
        assert!(plays[1] == place(15000, false, 7, 7, &[1, 20], 4));
        assert!(plays[2] == exchange);
        let huge = PositionalTerm::new(vec![((2, 1, 1), i32::MIN)]).unwrap();
        assert!(
            huge.add_to(
                &game_config,
                &board_tiles,
                &mut plays,
                &mut <Scratch>::new(&game_config),
            )
            .is_err()
        );
    }

    #[inline]
    fn care_positions(
        game_config: &game_config::GameConfig,
    ) -> (Vec<u8>, Vec<game_state::GameState>) {
        let mut fen_parser =
            display::BoardFenParser::new(game_config.alphabet(), game_config.board_layout());
        let board_tiles = fen_parser
            .parse("15/15/15/15/15/15/15/6CARE5/6A8/6N8/6EATS5/15/15/15/15")
            .unwrap()
            .to_vec();
        let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
        let mut positions = Vec::new();
        for rack in ["ACERST", "AENRST", "CENT", "EATS", "RACE", "STAR"] {
            for bag in [0, 3, 20] {
                let mut game_state = game_state::GameState::new(game_config);
                game_state.board_tiles.copy_from_slice(&board_tiles);
                game_state.bag.set_from_iter(std::iter::repeat_n(5u8, bag));
                let mover = game_state.turn as usize;
                rack_reader
                    .set_word(rack, &mut game_state.players[mover].rack)
                    .unwrap();
                rack_reader
                    .set_word("ET", &mut game_state.players[1 - mover].rack)
                    .unwrap();
                positions.push(game_state);
            }
        }
        (board_tiles, positions)
    }

    #[test]
    #[inline]
    fn deft_with_a_zero_positional_term_plays_as_deft() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let (board_tiles, positions) = care_positions(&game_config);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        for text in ["3 1 1 0\n2 1 1 0\n1 3 1 0\n1 2 1 0\n", ""] {
            let zero = PositionalTerm::parse(text).unwrap();
            for game_state in &positions {
                for window in [0, DEFAULT_DEFT_WINDOW] {
                    assert_eq!(
                        picks_of(
                            Deft::new(window, Some(zero.copied())),
                            &board_snapshot,
                            game_state
                        ),
                        picks_of(Deft::new(window, None), &board_snapshot, game_state),
                    );
                }
            }
        }
    }

    #[test]
    #[inline]
    fn deft_takes_a_move_its_positional_term_values_most() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let (board_tiles, positions) = care_positions(&game_config);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let term =
            PositionalTerm::parse("3 1 1 -100\n2 1 1 -100\n1 3 1 -100\n1 2 1 -100\n").unwrap();
        let (mut reach, mut after) = (Vec::new(), Vec::new());
        let before = term.value_of(&game_config, &board_tiles, &mut reach);
        let mut changed = 0;
        for game_state in positions
            .iter()
            .filter(|game_state| game_state.bag.len() > game_config.rack_size() as usize)
        {
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            move_filter::GenMoves::Unfiltered
                .gen_moves(
                    &mut move_generator,
                    &board_snapshot,
                    &game_state.players[game_state.turn as usize].rack,
                    0,
                    usize::MAX,
                    None,
                )
                .unwrap();
            let sums = move_generator
                .plays
                .iter()
                .map(|m| {
                    glance::board_after(&game_config, &board_tiles, &m.play, &mut after);
                    let added = term.value_of(&game_config, &after, &mut reach) - before;
                    (
                        m.equity.raw() as i64 + added,
                        m.play.fmt(&board_snapshot).unwrap().to_string(),
                    )
                })
                .collect::<Vec<_>>();
            let most = sums.iter().map(|&(sum, _)| sum).max().unwrap();
            let picked = picks_of(
                Deft::new(0, Some(term.copied())),
                &board_snapshot,
                game_state,
            );
            assert!(
                sums.iter()
                    .any(|(sum, play)| *sum == most && *play == picked),
                "{picked} of {sums:?}"
            );
            changed += (picked != sums[0].1) as usize;
        }
        assert!(changed > 0, "the term changed no pick");
    }

    // while the bag holds more than a rack, deft picks as a lane pick over
    // every move does, with its positional term or without, however far down
    // its window reaches
    #[test]
    #[inline]
    fn deft_weighs_every_move_within_its_window_while_the_bag_holds_more_than_a_rack() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let (board_tiles, positions) = care_positions(&game_config);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let term = PositionalTerm::parse("3 1 1 -3\n2 1 1 -2\n1 3 1 1\n1 2 2 -0.5\n").unwrap();
        let mut deepest = 0;
        for game_state in positions
            .iter()
            .filter(|game_state| game_state.bag.len() > game_config.rack_size() as usize)
        {
            for window in [
                0,
                DEFAULT_DEFT_WINDOW,
                5 * equity::SCALE,
                20 * equity::SCALE,
            ] {
                for positional in [None, Some(&term)] {
                    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
                    move_filter::GenMoves::Unfiltered
                        .gen_moves(
                            &mut move_generator,
                            &board_snapshot,
                            &game_state.players[game_state.turn as usize].rack,
                            0,
                            usize::MAX,
                            None,
                        )
                        .unwrap();
                    if let Some(term) = positional {
                        term.add_to(
                            &game_config,
                            &board_tiles,
                            &mut move_generator.plays,
                            &mut <Scratch>::new(&game_config),
                        )
                        .unwrap();
                    }
                    let plays = &move_generator.plays;
                    if positional.is_none() {
                        // the moves the lane pick weighs and at least the best
                        // few with their ties, those alone
                        let best = plays[0].equity.raw();
                        let mut alone = movegen::KurniaMoveGenerator::new(&game_config);
                        let rack = &game_state.players[game_state.turn as usize].rack;
                        for least in [0, 1, 2, 5, 13, plays.len() + 1] {
                            let want = match least.checked_sub(1) {
                                Some(at) if at >= plays.len() => plays.len(),
                                at => {
                                    let floor = at.map_or(best - window, |at| {
                                        plays[at].equity.raw().min(best - window)
                                    });
                                    (plays.iter())
                                        .take_while(|m| m.equity.raw() >= floor)
                                        .count()
                                }
                            };
                            gen_deft_window(
                                &mut alone,
                                &board_snapshot,
                                (rack, 0),
                                (window, least),
                            )
                            .unwrap();
                            assert!(alone.plays[..] == plays[..want], "{window} {least}");
                        }
                    }
                    let at = lane_pick(&game_config, &board_tiles, plays, window, &mut Vec::new());
                    let want = plays[at].play.fmt(&board_snapshot).unwrap().to_string();
                    let deft = Deft::new(window, positional.map(PositionalTerm::copied));
                    assert_eq!(
                        picks_of(deft, &board_snapshot, game_state),
                        want,
                        "window {window}, term {}",
                        positional.is_some()
                    );
                    deepest = deepest.max(at);
                }
            }
        }
        assert!(deepest >= 8, "the deepest pick ranks {deepest}");
    }

    #[test]
    #[inline]
    fn a_sims_rollouts_value_leaves_with_the_klv_it_is_given() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv = std::sync::Arc::new(
            klv::kbwg_from_bytes_alloc(klv::make_klv2(&[
                (&[1], 3.5),
                (&[1, 5], 4.0),
                (&[5], 1.25),
                (&[20], -2.0),
            ]))
            .unwrap(),
        );
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 20, 5, 5, 0, 1, 20]);
        let rack = game_state.current_player().rack.clone();
        let params = || SimmerParams {
            num_sim_iters: 8,
            num_sim_plies: 2,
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
        };
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let decide = |rollout_klv: Option<std::sync::Arc<klv::Klv<_>>>| {
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut simmer =
                Simmer::<_, _, false>::new(&game_config, &tabled, &klv, params()).unwrap();
            if let Some(rollout_klv) = rollout_klv {
                simmer.set_rollout_klv(rollout_klv);
            }
            simmer.reseed(3);
            let mut picker = MovePicker::Simmer(Box::new(simmer));
            let mut picked = movegen::KurniaMoveGenerator::new(&game_config);
            picker
                .pick_a_move_after(
                    &mut move_filter::GenMoves::Unfiltered,
                    &mut picked,
                    &board_snapshot,
                    &game_state,
                    &rack,
                    (None, &mut infer::Carried::default()),
                )
                .unwrap();
            let MovePicker::Simmer(simmer) = &picker else {
                unreachable!()
            };
            (simmer.candidates.iter())
                .map(|candidate| candidate.stats.mean())
                .collect::<Vec<_>>()
        };
        let untold = decide(None);
        assert!(untold.len() >= 2);
        assert_eq!(decide(Some(std::sync::Arc::clone(&klv))), untold);
        let num_letters = game_config.alphabet().len() as usize;
        let other = klv.revalued(num_letters, |tally, leave| leave + 1000 * tally[1] as i32);
        assert_ne!(decide(Some(std::sync::Arc::new(other))), untold);
    }

    #[test]
    #[inline]
    fn a_sim_with_a_positional_term_ranks_its_field_and_rollouts_by_it() {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_lexicon().to_vec(), false).unwrap(),
        );
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.set_current_rack(&[1, 20, 5, 5, 0, 1, 20]);
        let rack = game_state.current_player().rack.clone();
        let vocab_view =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, &vocab_view, &klv);
        let decide = |term: Option<PositionalTerm>| {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let params = SimmerParams {
                num_sim_iters: 1,
                num_sim_plies: 2,
                sim_threads: 1,
                win_pct_table: None,
                quiet: true,
                memory: None,
                positional: term,
                dynamic_root: None,
                turn_time: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
                to_win: false,
                infer_leaves: None,
                fresh: None,
            };
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut simmer =
                Simmer::<_, _, false>::new(&game_config, &tabled, &klv, params).unwrap();
            simmer.reseed(3);
            let mut picker = MovePicker::Simmer(Box::new(simmer));
            let mut picked = movegen::KurniaMoveGenerator::new(&game_config);
            picker
                .pick_a_move_after(
                    &mut move_filter::GenMoves::Unfiltered,
                    &mut picked,
                    &board_snapshot,
                    &game_state,
                    &rack,
                    (None, &mut infer::Carried::default()),
                )
                .unwrap();
            let MovePicker::Simmer(simmer) = &picker else {
                unreachable!()
            };
            (simmer.candidates.iter())
                .map(|candidate| (candidate.play_index, candidate.stats.mean()))
                .collect::<Vec<_>>()
        };
        let untold = decide(None);
        assert!(untold.len() >= 2);
        let zero = PositionalTerm::parse("3 1 1 0\n2 1 1 0\n1 3 1 0\n1 2 1 0\n").unwrap();
        assert_eq!(decide(Some(zero)), untold);
        let term =
            PositionalTerm::parse("3 1 1 -100\n2 1 1 -100\n1 3 1 -100\n1 2 1 -100\n").unwrap();
        assert_ne!(decide(Some(term)), untold);
    }

    fn picks_by<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
        mut picker: MovePicker<'_, N, L>,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        game_state: &game_state::GameState,
    ) -> String {
        let mut move_generator = movegen::KurniaMoveGenerator::new(board_snapshot.game_config);
        picker
            .pick_a_move(
                &mut move_filter::GenMoves::Unfiltered,
                &mut move_generator,
                board_snapshot,
                game_state,
                &game_state.players[game_state.turn as usize].rack,
            )
            .unwrap();
        assert_eq!(move_generator.plays.len(), 1);
        move_generator.plays[0]
            .play
            .fmt(board_snapshot)
            .unwrap()
            .to_string()
    }

    #[test]
    #[inline]
    fn hasty_with_a_zero_positional_term_plays_as_hasty() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let (board_tiles, positions) = care_positions(&game_config);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let zero = PositionalTerm::parse("3 1 1 0\n2 1 1 0\n1 3 1 0\n1 2 1 0\n").unwrap();
        for game_state in &positions {
            assert_eq!(
                picks_by(
                    MovePicker::Positional(Box::new(Positional::new(None, zero.copied()))),
                    &board_snapshot,
                    game_state
                ),
                picks_by(MovePicker::Hasty, &board_snapshot, game_state),
            );
        }
    }

    #[test]
    #[inline]
    fn hasty_takes_the_move_its_positional_term_values_most_of_all_its_moves() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(end_words_kwg(&game_config));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let (board_tiles, positions) = care_positions(&game_config);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let term =
            PositionalTerm::parse("3 1 1 -100\n2 1 1 -100\n1 3 1 -100\n1 2 1 -100\n").unwrap();
        let (mut reach, mut after) = (Vec::new(), Vec::new());
        let before = term.value_of(&game_config, &board_tiles, &mut reach);
        let mut changed = 0;
        for game_state in &positions {
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            move_filter::GenMoves::Unfiltered
                .gen_moves(
                    &mut move_generator,
                    &board_snapshot,
                    &game_state.players[game_state.turn as usize].rack,
                    0,
                    usize::MAX,
                    None,
                )
                .unwrap();
            let sums = move_generator
                .plays
                .iter()
                .map(|m| {
                    let added = if places_no_tiles(&m.play) {
                        0
                    } else {
                        glance::board_after(&game_config, &board_tiles, &m.play, &mut after);
                        term.value_of(&game_config, &after, &mut reach) - before
                    };
                    (
                        m.equity.raw() as i64 + added,
                        m.play.fmt(&board_snapshot).unwrap().to_string(),
                    )
                })
                .collect::<Vec<_>>();
            let most = sums.iter().map(|&(sum, _)| sum).max().unwrap();
            let picked = picks_by(
                MovePicker::Positional(Box::new(Positional::new(None, term.copied()))),
                &board_snapshot,
                game_state,
            );
            assert!(
                sums.iter()
                    .any(|(sum, play)| *sum == most && *play == picked),
                "{picked} of {sums:?}"
            );
            changed +=
                (picked != picks_by(MovePicker::Hasty, &board_snapshot, game_state)) as usize;
        }
        assert!(changed > 0, "the term changed no pick");
    }

    // every rack of size tiles that can be drawn from tally (a count a
    // letter), as a count a letter, with its chance when every draw of size
    // tiles is alike, in the order of the counts
    #[inline]
    fn every_rack(tally: &[u8], size: u8) -> Vec<(Vec<u8>, f64)> {
        let ways = |n: u8, k: u8| (0..k).fold(1.0, |a, i| a * f64::from(n - i) / f64::from(i + 1));
        let mut racks = vec![(Vec::new(), 1.0)];
        for &copies in tally {
            racks = (racks.into_iter())
                .flat_map(|(rack, chance): (Vec<u8>, f64)| {
                    let held = rack.iter().sum::<u8>();
                    (0..=copies.min(size - held)).map(move |k| {
                        let mut rack = rack.clone();
                        rack.push(k);
                        (rack, chance * ways(copies, k))
                    })
                })
                .collect();
        }
        racks.retain(|(rack, _)| rack.iter().sum::<u8>() == size);
        let all = ways(tally.iter().sum(), size);
        racks.iter_mut().for_each(|(_, chance)| *chance /= all);
        racks.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        racks
    }

    #[test]
    #[inline]
    fn a_bag_emptying_candidate_is_worth_its_rollouts_over_every_rack() {
        // with one tile in the bag, then two, and the mover's rack known: a
        // candidate emptying the bag, valued over every deal, is worth the
        // mean of one rollout on each rack the opponent can hold, weighed by
        // its chance, each rack dealt here as a leave of the whole rack kept
        // for the opponent, apart from the deals the exact path makes
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let dim = game_config.board_layout().dim();
        let cols = dim.cols as usize;
        // every word of two or three letters, so that a play fits between two
        // full rows, across or down
        let mut words = Vec::new();
        for a in 1..=26u8 {
            for b in 1..=26u8 {
                words.push([a, b][..].into());
                for c in 1..=26u8 {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let graphs = movegen::Vocab::bare(&kwg).with_tables(Some(arm_tables));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let rows_of = RowsOf {
            game_config: &game_config,
            graphs: &graphs,
            klv: &klv,
            win_pct_table: None,
            decision_seed: 0,
            late_graph: None,
            memory: None,
            pause: None,
            plies: usize::MAX,
            part: (0, 1),
            stratified: true,
            to_win: false,
        };
        let policy = |exact_emptying| simmer::RolloutPolicy {
            positional: None,
            endgame_search: None,
            emptying_search: None,
            exact_emptying,
            exact_split: 0,
        };
        fn choices(kept_leaves: &[(Vec<u8>, f64)]) -> simmer::SimChoices<'_> {
            simmer::SimChoices {
                num_sim_plies: 2,
                report_win_prob: true,
                kept_leaves,
                packed: &[],
                opponents_pass: false,
            }
        }
        // the mover holds A E I O R S T; C D E E G L N N U are unseen, the
        // last eight of them where the bag holds one tile
        let mover = [1u8, 5, 9, 15, 18, 19, 20];
        let all_unseen = [3u8, 4, 5, 5, 7, 12, 14, 14, 21];
        let mut varied = 0;
        for bag_len in 1..=2 {
            let unseen = &all_unseen[all_unseen.len() - 7 - bag_len..];
            let mut game_state = game_state::GameState::new(&game_config);
            game_state.players[0].rack.extend_from_slice(&mover);
            game_state.players[1].rack.extend_from_slice(&unseen[..7]);
            game_state.bag.set_from_iter(unseen[7..].iter().copied());
            // the mover 10 points behind, so that neither side's chance to win
            // is near certain
            game_state.players[0].score = equity::Equity::new(300 * equity::SCALE);
            game_state.players[1].score = equity::Equity::new(310 * equity::SCALE);
            let mut tally = (0..alphabet.len())
                .map(|tile| alphabet.freq(tile))
                .collect::<Vec<_>>();
            let mut unseen_tally = vec![0u8; tally.len()];
            for &tile in unseen {
                unseen_tally[usize::from(tile)] += 1;
            }
            for &tile in mover.iter().chain(unseen) {
                tally[usize::from(tile)] -= 1;
            }
            // every other tile on every other row, the blanks as A
            let mut squares = (0..dim.rows as usize)
                .step_by(2)
                .flat_map(|row| row * cols..(row + 1) * cols);
            for (tile, &count) in (0u8..).zip(tally.iter()) {
                for _ in 0..count {
                    game_state.board_tiles[squares.next().unwrap()] =
                        if tile == 0 { 0x81 } else { tile };
                }
            }
            assert_eq!(
                infer::bag_size(&game_state.board_tiles, &game_config),
                bag_len as i64
            );
            let mut generator = movegen::KurniaMoveGenerator::new(&game_config);
            generator
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &graphs,
                        &klv,
                    ),
                    rack: &mover,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: 0,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                })
                .unwrap();
            let candidates = (generator.plays.iter())
                .map(|valued| valued.play.clone())
                .filter(|play| simmer::may_empty(&game_state, play))
                .take(3)
                .collect::<Vec<_>>();
            assert_eq!(candidates.len(), 3, "{bag_len}");
            let racks = every_rack(&unseen_tally, 7);
            let mut exact = simmer::Simmer::with_rng(
                &game_config,
                simmer::DefaultRng::seed_from_u64(1),
                policy(true),
            );
            exact
                .prepare(&game_config, &game_state, &choices(&[]))
                .unwrap();
            let pristine = exact.prepared_state().clone();
            for play in &candidates {
                // the deals are those racks, by those chances (to within the
                // rounding of sums of a few dozen terms, far under 1e-12)
                let deals = exact.emptying_deals(&game_config, play).unwrap();
                assert_eq!(deals, racks.len(), "{bag_len}");
                for (i, (want, want_chance)) in racks.iter().enumerate() {
                    let (rack, chance) = exact.listed_deal(i);
                    assert_eq!(rack, &want[..], "{bag_len}");
                    assert!((chance - want_chance).abs() < 1e-12, "{bag_len}");
                }
                let total = (0..deals).map(|i| exact.listed_deal(i).1).sum::<f64>();
                assert!((total - 1.0).abs() < 1e-12, "{bag_len} {total}");
                (rows_of.value_every_deal::<false, _, _, _>(
                    &mut exact,
                    &pristine,
                    (play, false),
                    None,
                    None,
                ))
                .unwrap();
                let row = exact.exact_row((play, false)).unwrap().unwrap();
                let mut want = [0.0f64; 5];
                let mut objectives = Vec::new();
                let (mut lost, mut tied) = (0, 0);
                for (counts, chance) in &racks {
                    let rack = (0u8..)
                        .zip(counts)
                        .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize))
                        .collect::<Vec<_>>();
                    let mut dealt = game_state.clone();
                    dealt.bag.return_tiles(&dealt.players[1].rack);
                    for &tile in &rack {
                        dealt.bag.remove_tile(tile).unwrap();
                    }
                    dealt.players[1].rack.clone_from(&rack);
                    let mut one = simmer::Simmer::with_rng(
                        &game_config,
                        simmer::DefaultRng::seed_from_u64(2),
                        policy(false),
                    );
                    let kept = [(rack.clone(), 1.0)];
                    one.prepare(&game_config, &dealt, &choices(&kept)).unwrap();
                    one.prepare_iteration(None).unwrap();
                    let mut held = one.prepared_state().players[1].rack.clone();
                    held.sort_unstable();
                    assert_eq!(held, rack, "{bag_len}");
                    let (value, sim_spread, win_prob) = rollout_objective::<false, _, _, _, _, _>(
                        &mut one,
                        &game_config,
                        &graphs,
                        &klv,
                        (play, false),
                        (None, false),
                        None,
                    )
                    .unwrap();
                    match one.final_equity_spread().unwrap().signum() {
                        -1 => lost += 1,
                        0 => tied += 1,
                        _ => {}
                    }
                    let (points, leaves) = one.final_spread_and_leaves().unwrap();
                    let points = points - one.initial_score_spread;
                    for (sum, part) in want.iter_mut().zip([
                        value,
                        simmer::spread_points(sim_spread),
                        win_prob,
                        simmer::spread_points(points),
                        simmer::spread_points(leaves),
                    ]) {
                        *sum += chance * part;
                    }
                    objectives.push(value);
                }
                let got = [
                    row.objective,
                    row.equity,
                    row.win_rate,
                    row.points,
                    row.leaves,
                ];
                // the same terms summed in another order, so equal but for
                // rounding, far under a billionth of the value
                for (got, want) in got.into_iter().zip(want) {
                    assert!(
                        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                        "{bag_len}: {got} against {want}"
                    );
                }
                // each rack counted once, lost and tied as its game ended
                assert_eq!(
                    (row.deals, row.lost, row.tied),
                    (racks.len(), lost, tied),
                    "{bag_len}"
                );
                varied += objectives.iter().any(|&value| value != objectives[0]) as usize;
            }
        }
        assert!(varied > 0, "no candidate's value varied by the rack");
    }
}
