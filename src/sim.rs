// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    endgame, equity, error, game_config, game_state, infer, klv, kwg, move_filter, move_picker,
    movegen, play_scorer, simmer, stats,
};

// where a sim's candidate stands
pub enum SimState {
    Running, // rolled out every iteration
    Paused,  // held out by the caller
    Pruned,  // held out by the sim as behind the leader
}

impl SimState {
    #[inline(always)]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Pruned => "pruned",
        }
    }
}

// a ply of a candidate's rollouts, over the rollouts that reached it: the
// score made on it, in points, and whether that play took a whole rack
pub struct SimPly {
    pub score: stats::Stats,
    pub bingo: stats::Stats,
}

impl SimPly {
    #[inline(always)]
    pub fn unreached() -> Self {
        Self {
            score: stats::Stats::new(),
            bingo: stats::Stats::new(),
        }
    }
}

// a sim's candidate: the caller's id for it, if any, its play as the scorer
// checked it, its score recounted, whether it was challenged off, its static
// equity, where it stands, its rollout's chance to win and equity on each of
// the sim's iterations from the one it joined at (NaN where it sat one out),
// and the statistics of its rollouts: their objective, their change in spread
// with the leaves left counted (the sim's equity, in points) and its two parts
// (the change in spread in points alone, and the leaves left: the mover's less
// the opponent's), the chance to win, and each ply's
pub struct SimCandidate {
    pub id: Option<u32>,
    pub play: movegen::Play,
    pub challenged_off: bool,
    pub static_equity: f64,
    pub state: SimState,
    pub pinned: bool, // never pruned
    pub first_iter: u64,
    pub wins: Vec<f64>,
    pub equities: Vec<f64>,
    pub objective: stats::Stats,
    pub equity: stats::Stats,
    pub spread: stats::Stats,
    pub leaves: stats::Stats,
    pub win: stats::Stats,
    pub plies: Vec<SimPly>,
}

// a play as a sim holds it: checked and scored, its static equity, and whether
// it was challenged off the board, which makes it a candidate of its own
pub struct HeldPlay {
    pub play: movegen::Play,
    pub static_equity: f64,
    pub challenged_off: bool,
}

impl HeldPlay {
    #[inline(always)]
    pub fn is(&self, candidate: &SimCandidate) -> bool {
        candidate.play == self.play && candidate.challenged_off == self.challenged_off
    }
}

// what a change does to a candidate
pub enum SimChange {
    Add,    // a play made one, rolled out from the next iteration on
    Remove, // taken out, its rollouts forgotten
    Pause,  // held out, its rollouts kept
    Resume, // rolled out again from the next iteration on
    Pin,    // never pruned, made one if absent, resumed if pruned
    Unpin,  // pruned again as its results say
}

// a sim's position and rollouts: the board, the rack of the seat to move, each
// seat's score, the seat to move, and the scoreless turns and the passes in a
// row so far; the plies each rollout plays after its candidate (none: every
// ply to the game's end; past them, while the bag is empty, it plays on to the
// game's end), whether every seat but the mover's passes in them, the seed
// their draws come from, which part of how many the sim is (its iterations
// part + 1, part + 1 + parts, and so on of one sim's), and how they play
pub struct SimParams<'a> {
    pub board_tiles: &'a [u8],
    pub rack: &'a [u8],
    pub scores: &'a [equity::Equity],
    pub turn: u8,
    pub zero_turns: u16,
    pub pass_turns: u16,
    pub opponent: OpponentTiles<'a>,
    pub plies: Option<usize>,
    pub opponents_pass: bool,
    pub seed: u64,
    pub part: u64,
    pub parts: std::num::NonZeroU64,
    pub policy: simmer::RolloutPolicy,
}

// what the opponent may hold, as the caller gives it: tiles known to be on its
// rack, leaves it may hold weighted as the caller weighs them (those holding
// the known tiles), or an inference's leaves and, after an exchange, the racks
// its mover may hold (those holding the known tiles), never the leaves and an
// inference both; with none, its whole rack is drawn from the tiles unseen
pub struct OpponentTiles<'a> {
    pub known: &'a [u8],
    pub kept: Vec<(Vec<u8>, f64)>,
    pub inferred: Option<(
        std::sync::Arc<infer::PackedLeaves>,
        Option<std::sync::Arc<infer::ExchangeRacks>>,
    )>,
}

// what the opponent may hold, as a rollout draws it: listed leaves with their
// weights, or an inference's leaves and racks, shared with it
enum OpponentLeaves {
    Listed(Vec<(Vec<u8>, f64)>),
    Inferred(
        std::sync::Arc<infer::PackedLeaves>,
        Option<std::sync::Arc<infer::ExchangeRacks>>,
    ),
}

// tiles a field of the caller's says are on the opponent's rack, what giving
// the field for an error: no more than that rack holds, all among the tiles
// unseen (a tally), counted down in left
#[inline(always)]
fn check_known(
    what: impl Fn() -> String,
    known: &[u8],
    (opponent_rack, unseen): (usize, &[u8]),
    left: &mut Vec<u8>,
) -> error::Returns<()> {
    if known.len() > opponent_rack {
        return Err(format!(
            "{}: {} tiles, but the opponent's rack holds {opponent_rack}",
            what(),
            known.len(),
        )
        .into());
    }
    left.clear();
    left.extend_from_slice(unseen);
    for &tile in known {
        match left.get_mut(tile as usize) {
            Some(count) if *count > 0 => *count -= 1,
            _ => {
                return Err(
                    format!("{}: {known:?} are not all among the tiles unseen", what()).into(),
                );
            }
        }
    }
    Ok(())
}

// whether a leave holds the known tiles, left holding the rest of it
#[inline(always)]
fn holds_known(leave: &[u8], known: &[u8], left: &mut Vec<u8>) -> bool {
    left.clear();
    left.extend_from_slice(leave);
    known
        .iter()
        .all(|tile| match left.iter().position(|t| t == tile) {
            Some(at) => {
                left.swap_remove(at);
                true
            }
            None => false,
        })
}

// the leaves the opponent may hold, weighted, from the known tiles (one leave,
// certain), the leaves the caller weighs, or both (those leaves holding the
// known tiles); each leave checked as known tiles are, each weight 0 or more,
// and the weights summing to a number above 0 (a rollout draws a leave from 0
// up to their sum)
fn kept_leaves_of(
    known: &[u8],
    kept: Vec<(Vec<u8>, f64)>,
    (opponent_rack, unseen): (usize, &[u8]),
) -> error::Returns<Vec<(Vec<u8>, f64)>> {
    let mut left = Vec::new();
    if !known.is_empty() {
        check_known(|| "known".into(), known, (opponent_rack, unseen), &mut left)?;
        if kept.is_empty() {
            return Ok(vec![(known.to_vec(), 1.0)]);
        }
    }
    let mut leaves = Vec::with_capacity(kept.len());
    let mut rest = Vec::new();
    for (i, (tiles, weight)) in kept.into_iter().enumerate() {
        if weight < 0.0 {
            return Err(format!("kept[{i}]: weight must be 0 or more").into());
        }
        check_known(
            || format!("kept[{i}]"),
            &tiles,
            (opponent_rack, unseen),
            &mut left,
        )?;
        if holds_known(&tiles, known, &mut rest) {
            leaves.push((tiles, weight));
        }
    }
    if !known.is_empty() && leaves.iter().all(|(_, weight)| *weight == 0.0) {
        return Ok(vec![(known.to_vec(), 1.0)]);
    }
    let total = leaves.iter().map(|(_, weight)| weight).sum::<f64>();
    if !leaves.is_empty() && !(total > 0.0 && total.is_finite()) {
        return Err("kept: weights must sum to a finite number above 0".into());
    }
    Ok(leaves)
}

// what the opponent may hold from the caller's known tiles, its kept leaves,
// or an inference, never the leaves and an inference both; an inference's
// leaves checked as known tiles are, none of them copied, and its racks
// checked as drawn from these tiles unseen (with known tiles, those racks that
// hold them, a copy of the weights with the rest weighing 0)
fn opponent_leaves(
    opponent: OpponentTiles<'_>,
    (opponent_rack, unseen): (usize, &[u8]),
) -> error::Returns<OpponentLeaves> {
    let OpponentTiles {
        known,
        kept,
        inferred,
    } = opponent;
    let Some((leaves, racks)) = inferred else {
        return Ok(OpponentLeaves::Listed(kept_leaves_of(
            known,
            kept,
            (opponent_rack, unseen),
        )?));
    };
    if !kept.is_empty() {
        return Err("kept, inferred: give one or the other".into());
    }
    if let Some(racks) = &racks
        && (racks.pool() != unseen || racks.rack_size() != opponent_rack)
    {
        return Err("inferred: its racks are of other tiles unseen or another rack's size".into());
    }
    let mut left = vec![0u8; unseen.len()];
    for i in 0..leaves.len() {
        let leave = leaves.leave(i);
        if leave.len() > opponent_rack {
            return Err(format!(
                "inferred: leave {i} has {} tiles, but the opponent's rack holds {opponent_rack}",
                leave.len()
            )
            .into());
        }
        left.copy_from_slice(unseen);
        for &tile in leave {
            match left.get_mut(tile as usize) {
                Some(count) if *count > 0 => *count -= 1,
                _ => {
                    return Err(format!(
                        "inferred: leave {i}, {leave:?}, is not all among the tiles unseen"
                    )
                    .into());
                }
            }
        }
    }
    if known.is_empty() {
        return Ok(OpponentLeaves::Inferred(leaves, racks));
    }
    check_known(|| "known".into(), known, (opponent_rack, unseen), &mut left)?;
    if let Some(racks) = &racks {
        let mut want = vec![0u8; unseen.len()];
        for &tile in known {
            want[tile as usize] += 1;
        }
        let mut weights = Vec::new();
        (weights.try_reserve_exact(racks.weights().len())).map_err(|_| "out_of_memory")?;
        weights.extend_from_slice(racks.weights());
        let mut any = false;
        racks.each_rack(|i, counts, _| {
            if counts.iter().zip(&want).all(|(&have, &need)| have >= need) {
                any = true;
            } else {
                weights[i] = 0.0;
            }
        });
        if !any {
            return Ok(OpponentLeaves::Listed(vec![(known.to_vec(), 1.0)]));
        }
        let held =
            infer::ExchangeRacks::from_weights(racks.pool().to_vec(), racks.rack_size(), weights)
                .map_err(|e| format!("inferred: {e}"))?;
        return Ok(OpponentLeaves::Inferred(
            leaves,
            Some(std::sync::Arc::new(held)),
        ));
    }
    let mut rest = Vec::new();
    let held = (0..leaves.len())
        .filter(|&i| leaves.weight(i) > 0.0 && holds_known(leaves.leave(i), known, &mut rest))
        .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
        .collect::<Vec<_>>();
    if held.is_empty() {
        return Ok(OpponentLeaves::Listed(vec![(known.to_vec(), 1.0)]));
    }
    Ok(OpponentLeaves::Listed(held))
}

// how a step prunes: every so many of the sim's iterations, each running
// candidate behind the leader by z standard errors split over the candidates
// still running, on the iterations both ran, is pruned, a chance to win within
// decided (0 to 1) of 0 or 1 having its game decided
pub struct Pruning {
    pub every: std::num::NonZeroU64,
    pub z: f64,
    pub decided: f64,
}

// a candidate less another, on the iterations both ran: in the chance to win,
// in equity, and in objective
pub struct SimAgainst {
    pub win: stats::Stats,
    pub equity: stats::Stats,
    pub objective: stats::Stats,
}

// a candidate's objective on each iteration from its first, as its rollout
// made it: its equity plus its chance to win at the sim's weight (NaN where it
// sat one out), read one at a time as move_picker::paired_difference_of reads
// it
#[inline(always)]
fn objectives(candidate: &SimCandidate, weight: f64) -> (impl Fn(usize) -> f64 + '_, usize, u64) {
    (
        move |i| candidate.equities[i] + candidate.wins[i] * weight,
        candidate.equities.len().min(candidate.wins.len()),
        candidate.first_iter,
    )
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

// the running candidate a page sorting by the chance to win lists first: if
// any game is won, the won one of the highest equity; if every game is lost,
// the one of the highest equity; else the one of the highest chance to win
#[inline(always)]
fn leader(candidates: &[SimCandidate], decided: f64) -> Option<usize> {
    let running =
        || (candidates.iter().enumerate()).filter(|(_, c)| matches!(c.state, SimState::Running));
    let by_equity = |(_, a): &(usize, &SimCandidate), (_, b): &(usize, &SimCandidate)| {
        a.equity.mean().total_cmp(&b.equity.mean())
    };
    let won =
        |(_, c): &(usize, &SimCandidate)| matches!(outcome(c.win.mean(), decided), Outcome::Won);
    let led = if running().any(|c| won(&c)) {
        running().filter(won).max_by(by_equity)
    } else if running().all(|(_, c)| matches!(outcome(c.win.mean(), decided), Outcome::Lost)) {
        running().max_by(by_equity)
    } else {
        running().max_by(|(_, a), (_, b)| a.win.mean().total_cmp(&b.win.mean()))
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

// a sim a caller steps, stops, resumes, and changes: the position, each seat
// but the mover's holding a full rack while the tiles unseen allow, drawn in
// turn from them in tile order (a rollout draws it again from the tiles
// unseen); the simmer prepared on it, and the state each iteration starts
// from; the plies a rollout plays, the seed, the iterations so far, the
// candidates in the order they joined, whether a step ran out of memory, a
// step's rollouts and their plies, and the scorer plays are held by
pub struct Sim<G: movegen::LaneBits = u128, const JUMPS: bool = true, const ANY_SIDE: bool = true> {
    game_state: game_state::GameState,
    simmer: simmer::Simmer<simmer::DefaultRng, G, JUMPS, ANY_SIDE>,
    pristine: game_state::GameState,
    plies: Option<usize>,
    seed: u64,
    part: u64,
    parts: u64,
    iterations: u64,
    pub candidates: Vec<SimCandidate>,
    out_of_memory: bool,
    rows: Vec<(f64, i32, f64, i32, i32, usize)>,
    played: Vec<simmer::PlyPlayed>,
    play_scorer: play_scorer::PlayScorer,
    behind: Vec<bool>,               // which candidates a prune found behind
    unseen: Vec<u8>,                 // the tiles unseen, a count of each
    packed: Vec<simmer::KeptLeaves>, // the leaves set prepares with
}

// one rollout of a play, as move_picker rolls one out, by the lean arm or the
// other as the call says: its objective (the change in spread in points, plus
// the chance to win weighted as the simmer weighs it), the change in spread,
// and the chance to win, then that change in spread in its two parts (in
// points alone, and the leaves left); its plies are the simmer's to read until
// the next
#[inline(always)]
fn rollout<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    simmer: &mut simmer::Simmer<simmer::DefaultRng, G, JUMPS, ANY_SIDE>,
    game_config: &game_config::GameConfig,
    graphs: &movegen::Vocab<N>,
    klv: &klv::Klv<L>,
    (play, challenged_off): (&movegen::Play, bool),
) -> error::Returns<(f64, i32, f64, i32, i32)> {
    let game_ended = match (LEAN, challenged_off) {
        (true, true) => simmer.simulate_lean_challenged_off(game_config, graphs, klv)?,
        (true, false) => simmer.simulate_lean(game_config, graphs, klv, play)?,
        (false, true) => simmer.simulate_challenged_off(game_config, graphs, klv)?,
        (false, false) => simmer.simulate(game_config, graphs, klv, play)?,
    };
    let final_spread = simmer.final_equity_spread()?;
    let win = simmer.compute_win_prob(game_ended, final_spread, None)?;
    let spread = (final_spread.checked_sub(simmer.initial_score_spread)).ok_or("score overflow")?;
    let (points, leaves) = simmer.final_spread_and_leaves()?;
    let points = (points.checked_sub(simmer.initial_score_spread)).ok_or("score overflow")?;
    Ok((
        simmer::sim_objective(spread, win, simmer.win_prob_weightage()),
        spread,
        win,
        points,
        leaves,
    ))
}

impl<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool> Sim<G, JUMPS, ANY_SIDE> {
    // a sim of the position, rolled out by the move generator given, with no
    // candidates
    pub fn new(
        game_config: &game_config::GameConfig,
        move_generator: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        params: SimParams<'_>,
    ) -> error::Returns<Self> {
        let SimParams {
            board_tiles,
            rack,
            scores,
            turn,
            zero_turns,
            pass_turns,
            opponent,
            plies,
            opponents_pass,
            seed,
            part,
            parts,
            policy,
        } = params;
        let parts = parts.get();
        if part >= parts {
            return Err(format!("part: must be >= 0 and < parts={parts}, found {part}").into());
        }
        let num_players = game_config.num_players() as usize;
        let rack_size = game_config.rack_size() as usize;
        if rack.len() > rack_size {
            return Err(format!("rack: max {rack_size} tiles, found {} tiles", rack.len()).into());
        }
        if usize::from(turn) >= num_players {
            return Err(format!("turn: must be >= 0 and < {num_players}, found {turn}").into());
        }
        if scores.len() != num_players {
            return Err(format!(
                "scores: length must be {num_players}, found {}",
                scores.len()
            )
            .into());
        }
        let mut game_state = game_state::GameState::new(game_config);
        if board_tiles.len() != game_state.board_tiles.len() {
            return Err(format!(
                "board: {} squares, found {}",
                game_state.board_tiles.len(),
                board_tiles.len()
            )
            .into());
        }
        let mut unseen = Vec::new();
        game_config.tiles_off_board_into(board_tiles, &mut unseen)?;
        game_config.take_rack(&mut unseen, rack)?;
        game_state.turn = turn;
        game_state.zero_turns = zero_turns;
        game_state.pass_turns = pass_turns;
        game_state.board_tiles.copy_from_slice(board_tiles);
        let turn = usize::from(turn);
        game_state.players[turn].rack.extend_from_slice(rack);
        let mut left = unseen
            .iter()
            .map(|&count| usize::from(count))
            .sum::<usize>();
        game_state.bag.set_from_iter(
            (0u8..)
                .zip(unseen.iter())
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, usize::from(count))),
        );
        for (i, &score) in scores.iter().enumerate() {
            game_state.players[i].score = score;
            if i != turn {
                let drawn = rack_size.min(left);
                left -= drawn;
                (game_state.bag).replenish(&mut game_state.players[i].rack, drawn, i);
            }
        }
        // a mover short of a full rack while the tiles unseen allow holds the
        // rack given, the rest of it drawn on each iteration; its plays are
        // still of the rack given
        let short = rack.len() < rack_size && left > 0;
        if short {
            (game_state.bag).replenish(&mut game_state.players[turn].rack, rack_size, turn);
        }
        // the tiles known to be on the opponent's rack, or the leaves it may
        // hold: each iteration puts them there first (a leave chosen by its
        // weight) and draws the rest of it from the tiles unseen
        let next = (turn + 1) % num_players;
        let (listed, packed) =
            match opponent_leaves(opponent, (game_state.players[next].rack.len(), &unseen))? {
                OpponentLeaves::Listed(listed) => (listed, None),
                OpponentLeaves::Inferred(leaves, racks) => (
                    Vec::new(),
                    Some(simmer::KeptLeaves {
                        seat: next as u8,
                        leaves,
                        racks,
                    }),
                ),
            };
        let packed = (packed.into_iter())
            .chain(short.then(|| simmer::KeptLeaves::listed(turn as u8, &[(rack.to_vec(), 1.0)])))
            .collect::<Vec<_>>();
        let mut simmer = simmer::Simmer::with_generator(game_config, move_generator, policy)?;
        simmer.prepare(
            game_config,
            &game_state,
            &simmer::SimChoices {
                num_sim_plies: plies.unwrap_or(usize::MAX),
                report_win_prob: true,
                kept_leaves: &listed,
                packed: &packed,
                opponents_pass,
            },
        )?;
        let pristine = simmer.prepared_state().clone();
        let mover = &mut game_state.players[turn].rack;
        game_state.bag.return_tiles(&mover[rack.len()..]);
        mover.truncate(rack.len());
        Ok(Self {
            game_state,
            simmer,
            pristine,
            plies,
            seed,
            part,
            parts,
            iterations: 0,
            candidates: Vec::new(),
            out_of_memory: false,
            rows: Vec::new(),
            played: Vec::new(),
            play_scorer: play_scorer::PlayScorer::new(),
            behind: Vec::new(),
            unseen,
            packed: Vec::new(),
        })
    }

    // a play as the sim holds it, checked and scored as a scorer checks and
    // scores it, with its static equity: refused only if it is no play on this
    // position. A word the lexicon lacks stands, as a phony no one challenged
    // would. Its bonus, in points, adds to its score. Challenged off, it
    // scores nothing; the rack then stays whole, so its static equity is a
    // pass's
    pub fn held<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        (play, bonus, challenged_off): (&movegen::Play, i32, bool),
    ) -> error::Returns<HeldPlay> {
        if challenged_off && bonus != 0 {
            return Err("a play challenged off scores nothing, so takes no bonus".into());
        }
        let board_snapshot =
            &movegen::BoardSnapshot::new(&self.game_state.board_tiles, game_config, graphs, klv);
        let scorer = &mut self.play_scorer;
        let mut play = (scorer.validate_play(board_snapshot, &self.game_state, play)?)
            .unwrap_or_else(|| play.clone());
        let score = if challenged_off {
            0
        } else {
            (bonus.checked_mul(equity::SCALE))
                .and_then(|bonus| {
                    scorer
                        .compute_score(board_snapshot, &play)
                        .checked_add(bonus)
                })
                .ok_or_else(|| format!("bonus: {bonus} points overflow the score"))?
        };
        if let movegen::Play::Place { score: scored, .. } = &mut play {
            *scored = equity::Equity::new(score);
        }
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let equity = scorer.compute_equity(
            board_snapshot,
            &self.game_state,
            if challenged_off { &pass } else { &play },
            move_filter::LEAVE_SCALE_DENOM,
            score,
        )?;
        Ok(HeldPlay {
            play,
            static_equity: equity as f64 / equity::SCALE as f64,
            challenged_off,
        })
    }

    // the change to the candidate of the play held, if it is one (one added
    // already in stays as it stands); where it stood before, "absent" if it
    // was none
    pub fn change(&mut self, change: SimChange, held: &HeldPlay) -> &'static str {
        let at = self.candidates.iter().position(|c| held.is(c));
        let was = at.map_or("absent", |at| self.candidates[at].state.name());
        self.change_at(
            change,
            at,
            None,
            (&held.play, held.challenged_off, held.static_equity),
        );
        was
    }

    // the change to the candidate at, if any, or else to a play not yet one,
    // with its id
    pub fn change_at(
        &mut self,
        change: SimChange,
        at: Option<usize>,
        id: Option<u32>,
        (play, challenged_off, static_equity): (&movegen::Play, bool, f64),
    ) {
        match (change, at) {
            (change @ (SimChange::Add | SimChange::Pin), None) => {
                self.candidates.push(SimCandidate {
                    id,
                    play: play.clone(),
                    challenged_off,
                    static_equity,
                    state: SimState::Running,
                    pinned: matches!(change, SimChange::Pin),
                    first_iter: self.iterations + 1,
                    wins: Vec::new(),
                    equities: Vec::new(),
                    objective: stats::Stats::new(),
                    equity: stats::Stats::new(),
                    spread: stats::Stats::new(),
                    leaves: stats::Stats::new(),
                    win: stats::Stats::new(),
                    plies: Vec::new(),
                })
            }
            (SimChange::Remove, Some(at)) => {
                self.candidates.remove(at);
            }
            (SimChange::Pause, Some(at)) => self.candidates[at].state = SimState::Paused,
            (SimChange::Resume, Some(at)) => self.candidates[at].state = SimState::Running,
            (SimChange::Pin, Some(at)) => {
                let candidate = &mut self.candidates[at];
                candidate.pinned = true;
                if matches!(candidate.state, SimState::Pruned) {
                    candidate.state = SimState::Running;
                }
            }
            (SimChange::Unpin, Some(at)) => self.candidates[at].pinned = false,
            _ => {}
        }
    }

    // up to max iterations, until stop says so before one, while a candidate
    // runs, within the memory given; each rolls out every running candidate on
    // the same draws, by the lean arm or the other as the call says, and with
    // pruning, those behind the leader are pruned as it says. The iterations
    // stepped
    pub fn step<const LEAN: bool, N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        (max, pruning, memory): (u64, Option<&Pruning>, Option<endgame::MemoryLimit>),
        mut stop: impl FnMut() -> bool,
    ) -> error::Returns<u64> {
        let rack_size = game_config.rack_size();
        let mut stepped = 0;
        self.simmer.begin_within(memory.clone());
        while stepped < max
            && !self.out_of_memory
            && (self.candidates.iter()).any(|c| matches!(c.state, SimState::Running))
            && !stop()
        {
            if memory.as_ref().is_some_and(|memory| !memory.has_room(1)) {
                self.out_of_memory = true;
                break;
            }
            let iteration = self.iterations + 1;
            let room = |held: &mut Vec<f64>, first_iter: u64| {
                let more = ((iteration - first_iter) as usize + 1).saturating_sub(held.len());
                if memory.is_some() {
                    endgame::room_in(memory.as_ref(), held, more).is_ok()
                } else {
                    held.try_reserve(more).is_ok()
                }
            };
            if !(self.candidates.iter_mut())
                .filter(|c| matches!(c.state, SimState::Running))
                .all(|c| room(&mut c.wins, c.first_iter) && room(&mut c.equities, c.first_iter))
            {
                self.out_of_memory = true;
                break;
            }
            self.simmer.restore_prepared(&self.pristine);
            let sim_iter = (self.part + 1).wrapping_add(self.parts.wrapping_mul(iteration - 1));
            self.simmer.reseed(move_picker::mix(self.seed, sim_iter));
            (self.simmer).prepare_iteration(Some(move_picker::stratum_at(self.seed, sim_iter)))?;
            self.rows.clear();
            self.played.clear();
            let mut refused = false;
            for candidate in &self.candidates {
                if !matches!(candidate.state, SimState::Running) {
                    continue;
                }
                let (objective, spread, win, points, leaves) = rollout::<LEAN, _, _, _, _, _>(
                    &mut self.simmer,
                    game_config,
                    graphs,
                    klv,
                    (&candidate.play, candidate.challenged_off),
                )?;
                let played = self.simmer.plies_played();
                let num_plies = self.plies.map_or(played.len(), |p| played.len().min(p));
                if self.simmer.out_of_memory()
                    || endgame::room_in(memory.as_ref(), &mut self.played, num_plies).is_err()
                    || endgame::room_in(memory.as_ref(), &mut self.rows, 1).is_err()
                {
                    refused = true;
                    break;
                }
                self.played.extend_from_slice(&played[..num_plies]);
                (self.rows).push((objective, spread, win, points, leaves, num_plies));
            }
            if refused
                || !(self.candidates.iter_mut())
                    .filter(|c| matches!(c.state, SimState::Running))
                    .zip(&self.rows)
                    .all(|(c, row)| {
                        let more = row.5.saturating_sub(c.plies.len());
                        endgame::room_in(memory.as_ref(), &mut c.plies, more).is_ok()
                    })
            {
                self.out_of_memory = true;
                break;
            }
            let mut row = self.rows.iter();
            let mut at = 0;
            for candidate in &mut self.candidates {
                if !matches!(candidate.state, SimState::Running) {
                    continue;
                }
                let Some(&(objective, spread, win, points, leaves, num_plies)) = row.next() else {
                    break;
                };
                let equity = simmer::spread_points(spread);
                let len = (iteration - candidate.first_iter) as usize;
                candidate.wins.resize(len, f64::NAN);
                candidate.wins.push(win);
                candidate.equities.resize(len, f64::NAN);
                candidate.equities.push(equity);
                candidate.objective.update(objective);
                candidate.equity.update(equity);
                candidate.spread.update(simmer::spread_points(points));
                candidate.leaves.update(simmer::spread_points(leaves));
                candidate.win.update(win);
                if candidate.plies.len() < num_plies {
                    candidate.plies.resize_with(num_plies, SimPly::unreached);
                }
                for (ply, played) in
                    (candidate.plies.iter_mut()).zip(&self.played[at..at + num_plies])
                {
                    ply.score.update(simmer::spread_points(played.score));
                    ply.bingo
                        .update(f64::from(u8::from(played.tiles == rack_size)));
                }
                at += num_plies;
            }
            self.iterations = iteration;
            stepped += 1;
            if let Some(pruning) = pruning
                && iteration.is_multiple_of(pruning.every.get())
            {
                self.prune_behind(pruning.z, pruning.decided);
            }
        }
        Ok(stepped)
    }

    // the running candidates behind the leader on the iterations both ran,
    // pruned: behind by the chance to win, or, where the chance to win cannot
    // tell them apart, by equity, each as move_picker tells a candidate behind
    #[inline(always)]
    fn prune_behind(&mut self, z: f64, decided: f64) {
        let Some(lead) = leader(&self.candidates, decided) else {
            return;
        };
        let candidates = &self.candidates;
        let running = (candidates.iter())
            .filter(|c| matches!(c.state, SimState::Running))
            .count();
        let z = move_picker::z_among(z, running);
        let lead = &candidates[lead];
        self.behind.clear();
        self.behind.extend(candidates.iter().map(|c| {
            let (mine, leads) = if by_equity(c.win.mean(), lead.win.mean(), decided) {
                (&c.equities, &lead.equities)
            } else {
                (&c.wins, &lead.wins)
            };
            matches!(c.state, SimState::Running)
                && !c.pinned
                && move_picker::behind_paired(mine, c.first_iter, leads, lead.first_iter, z)
        }));
        for (candidate, &behind) in self.candidates.iter_mut().zip(&self.behind) {
            if behind {
                candidate.state = SimState::Pruned;
            }
        }
    }

    // the plies each rollout plays (none: every ply to the game's end), or
    // what the opponent holds, each as new takes it, changed if given: the
    // results so far kept, the change counting from the next iteration on
    pub fn set(
        &mut self,
        game_config: &game_config::GameConfig,
        plies: Option<Option<usize>>,
        opponent: Option<OpponentTiles<'_>>,
    ) -> error::Returns<()> {
        let num_players = game_config.num_players() as usize;
        let turn = usize::from(self.game_state.turn);
        let next = (turn + 1) % num_players;
        // checked before anything changes
        let held = match opponent {
            Some(opponent) => Some(opponent_leaves(
                opponent,
                (self.game_state.players[next].rack.len(), &self.unseen),
            )?),
            None => None,
        };
        if let Some(plies) = plies {
            self.plies = plies;
        }
        if plies.is_some() || held.is_some() {
            // prepared again from its start, as it was but for the change
            self.packed.clear();
            self.packed.extend_from_slice(self.simmer.kept_leaves());
            match held {
                Some(OpponentLeaves::Listed(listed)) => {
                    (self.packed).push(simmer::KeptLeaves::listed(next as u8, &listed))
                }
                Some(OpponentLeaves::Inferred(leaves, racks)) => {
                    self.packed.push(simmer::KeptLeaves {
                        seat: next as u8,
                        leaves,
                        racks,
                    })
                }
                None => {}
            }
            let opponents_pass = self.simmer.opponents_pass();
            self.simmer.prepare(
                game_config,
                &self.pristine,
                &simmer::SimChoices {
                    num_sim_plies: self.plies.unwrap_or(usize::MAX),
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &self.packed,
                    opponents_pass,
                },
            )?;
        }
        Ok(())
    }

    #[inline(always)]
    pub fn iterations(&self) -> u64 {
        self.iterations
    }

    #[inline(always)]
    pub fn out_of_memory(&self) -> bool {
        self.out_of_memory
    }

    // the candidate at less the one at other, on the iterations both ran; none
    // if either is not a candidate
    pub fn against(&self, at: usize, other: usize) -> Option<SimAgainst> {
        let (c, other) = (self.candidates.get(at)?, self.candidates.get(other)?);
        let weight = self.simmer.win_prob_weightage();
        Some(SimAgainst {
            win: move_picker::paired_difference(
                &c.wins,
                c.first_iter,
                &other.wins,
                other.first_iter,
            ),
            equity: move_picker::paired_difference(
                &c.equities,
                c.first_iter,
                &other.equities,
                other.first_iter,
            ),
            objective: move_picker::paired_difference_of(
                objectives(c, weight),
                objectives(other, weight),
            ),
        })
    }

    // what the chance to win weighs in a rollout's objective
    #[inline(always)]
    pub fn win_prob_weightage(&self) -> f64 {
        self.simmer.win_prob_weightage()
    }

    // the plies a report lists: every ply of the sim's, one no rollout has
    // reached yet as SimPly::unreached; a sim to the game's end, every ply a
    // rollout reached
    #[inline(always)]
    pub fn listed_plies(&self) -> usize {
        self.plies.unwrap_or_else(|| {
            (self.candidates.iter())
                .map(|c| c.plies.len())
                .max()
                .unwrap_or(0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anagrams;
    use crate::simmer::tests::{kwg_of_common_tiles, near_the_end};

    // a sim of the position, rolled out plies deep from the seed's draws
    #[inline]
    fn sim_of(
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        (plies, seed): (Option<usize>, u64),
    ) -> Sim {
        sim_holding(
            game_config,
            game_state,
            OpponentTiles {
                known: &[],
                kept: Vec::new(),
                inferred: None,
            },
            (plies, seed),
        )
        .unwrap()
    }

    // the same, the opponent holding what is given
    #[inline]
    fn sim_holding(
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        opponent: OpponentTiles<'_>,
        (plies, seed): (Option<usize>, u64),
    ) -> error::Returns<Sim> {
        sim_passing(game_config, game_state, opponent, (plies, false, seed))
    }

    // the same, the opponents passing in the rollouts if so
    #[inline]
    fn sim_passing(
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        opponent: OpponentTiles<'_>,
        (plies, opponents_pass, seed): (Option<usize>, bool, u64),
    ) -> error::Returns<Sim> {
        sim_part(
            game_config,
            game_state,
            opponent,
            (plies, opponents_pass, seed),
            (0, 1),
        )
    }

    // the same, a part of so many
    #[inline]
    fn sim_part(
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        opponent: OpponentTiles<'_>,
        (plies, opponents_pass, seed): (Option<usize>, bool, u64),
        (part, parts): (u64, u64),
    ) -> error::Returns<Sim> {
        let scores = [game_state.players[0].score, game_state.players[1].score];
        Sim::new(
            game_config,
            movegen::KurniaMoveGenerator::new(game_config),
            SimParams {
                board_tiles: &game_state.board_tiles,
                rack: &game_state.current_player().rack,
                scores: &scores,
                turn: game_state.turn,
                zero_turns: game_state.zero_turns,
                pass_turns: game_state.pass_turns,
                opponent,
                plies,
                opponents_pass,
                seed,
                part,
                parts: std::num::NonZeroU64::new(parts).ok_or("parts: 0")?,
                policy: simmer::RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                },
            },
        )
    }

    // the plays added as candidates
    #[inline]
    fn add_all<N: kwg::Node, L: kwg::Node>(
        sim: &mut Sim,
        (game_config, graphs, klv): (&game_config::GameConfig, &movegen::Vocab<N>, &klv::Klv<L>),
        plays: &[movegen::ValuedMove],
    ) {
        for valued in plays {
            let held = sim
                .held(game_config, graphs, klv, (&valued.play, 0, false))
                .unwrap();
            assert_eq!(sim.change(SimChange::Add, &held), "absent");
        }
    }

    // each candidate's rollouts, as the sim holds them
    #[inline]
    fn rows_of(sim: &Sim) -> impl Iterator<Item = (u64, f64, f64, f64, f64, f64, usize)> + '_ {
        sim.candidates.iter().map(|c| {
            (
                c.first_iter,
                c.objective.mean(),
                c.objective.variance(),
                c.equity.mean(),
                c.win.mean(),
                c.spread.mean() + c.leaves.mean(),
                c.plies.len(),
            )
        })
    }

    #[test]
    #[inline]
    fn a_sim_rolls_out_the_plays_it_is_given_alone_on_its_seeds_draws() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let tabled = movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::new(
            anagrams::ArmTables::build(&kwg, &game_config, false).unwrap(),
        )));
        let untabled = movegen::Vocab::bare(&kwg)
            .with_tables(Some(std::sync::Arc::new(anagrams::ArmTables::None)));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 5, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &tabled,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 3,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        assert_eq!(field.plays.len(), 3);
        let tables = (&game_config, &tabled, &klv);
        let mut whole = sim_of(&game_config, &game_state, (Some(2), 7));
        assert!(whole.candidates.is_empty());
        let step = |sim: &mut Sim, lean: bool, max: u64| {
            if lean {
                sim.step::<true, _, _>(&game_config, &untabled, &klv, (max, None, None), || false)
            } else {
                sim.step::<false, _, _>(&game_config, &tabled, &klv, (max, None, None), || false)
            }
            .unwrap()
        };
        assert_eq!(step(&mut whole, false, 8), 0);
        add_all(&mut whole, tables, &field.plays);
        assert_eq!(step(&mut whole, false, 8), 8);
        assert_eq!(whole.iterations(), 8);
        assert_eq!(whole.listed_plies(), 2);
        for c in &whole.candidates {
            assert_eq!(
                (c.objective.count(), c.wins.len(), c.equities.len()),
                (8.0, 8, 8)
            );
            assert_eq!(c.plies.len(), 2);
            assert_eq!(c.plies[0].score.count(), 8.0);
        }
        for lean in [false, true] {
            let mut split = sim_of(&game_config, &game_state, (Some(2), 7));
            add_all(&mut split, tables, &field.plays);
            assert_eq!(step(&mut split, lean, 3) + step(&mut split, lean, 5), 8);
            assert!(rows_of(&split).eq(rows_of(&whole)), "lean {lean}");
        }
        let mut other = sim_of(&game_config, &game_state, (Some(2), 8));
        add_all(&mut other, tables, &field.plays);
        step(&mut other, false, 8);
        assert!(!rows_of(&other).eq(rows_of(&whole)));
        let mut calls = 0;
        let stepped = whole
            .step::<false, _, _>(&game_config, &tabled, &klv, (u64::MAX, None, None), || {
                calls += 1;
                calls > 5
            })
            .unwrap();
        assert_eq!((stepped, whole.iterations()), (5, 13));
    }

    #[test]
    #[inline]
    fn a_paused_candidate_sits_out_with_its_rollouts_kept() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let tabled = movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::new(
            anagrams::ArmTables::build(&kwg, &game_config, false).unwrap(),
        )));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 2, ([7, 7], 3));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &tabled,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 2,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let mut sim = sim_of(&game_config, &game_state, (None, 3));
        add_all(&mut sim, (&game_config, &tabled, &klv), &field.plays);
        let step = |sim: &mut Sim, max: u64| {
            sim.step::<false, _, _>(&game_config, &tabled, &klv, (max, None, None), || false)
                .unwrap()
        };
        step(&mut sim, 4);
        let first = sim
            .held(
                &game_config,
                &tabled,
                &klv,
                (&field.plays[0].play, 0, false),
            )
            .unwrap();
        assert_eq!(sim.change(SimChange::Pause, &first), "running");
        step(&mut sim, 4);
        assert_eq!(sim.candidates[0].objective.count(), 4.0);
        assert_eq!(sim.candidates[1].objective.count(), 8.0);
        assert_eq!(sim.change(SimChange::Resume, &first), "paused");
        assert_eq!(sim.change(SimChange::Add, &first), "running");
        assert_eq!(sim.candidates.len(), 2);
        step(&mut sim, 2);
        let wins = &sim.candidates[0].wins;
        assert_eq!(wins.len(), 10);
        assert!(
            wins.iter()
                .enumerate()
                .all(|(i, w)| w.is_nan() == (4..8).contains(&i))
        );
        assert_eq!(sim.change(SimChange::Pause, &first), "running");
        let second = sim
            .held(
                &game_config,
                &tabled,
                &klv,
                (&field.plays[1].play, 0, false),
            )
            .unwrap();
        assert_eq!(sim.change(SimChange::Pause, &second), "running");
        assert_eq!(step(&mut sim, 4), 0);
        let longest = sim.candidates.iter().map(|c| c.plies.len()).max().unwrap();
        assert_eq!(sim.listed_plies(), longest);
        assert!(longest > 2, "{longest} plies to the game's end");
    }

    #[test]
    #[inline]
    fn a_play_held_by_a_sim_scores_its_bonus_or_nothing_challenged_off() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 2, ([7, 7], 3));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 1,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let valued = &field.plays[0];
        let movegen::Play::Place { score, .. } = &valued.play else {
            unreachable!()
        };
        let mut sim = sim_of(&game_config, &game_state, (Some(2), 1));
        let held = sim
            .held(&game_config, &graphs, &klv, (&valued.play, 0, false))
            .unwrap();
        assert!(held.play == valued.play && !held.challenged_off);
        let with_bonus = sim
            .held(&game_config, &graphs, &klv, (&valued.play, 5, false))
            .unwrap();
        let movegen::Play::Place { score: bonused, .. } = &with_bonus.play else {
            unreachable!()
        };
        assert_eq!(bonused.raw(), score.raw() + 5 * equity::SCALE);
        let off = sim
            .held(&game_config, &graphs, &klv, (&valued.play, 0, true))
            .unwrap();
        let movegen::Play::Place { score: none, .. } = &off.play else {
            unreachable!()
        };
        assert_eq!(none.raw(), 0);
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let passed = sim
            .held(&game_config, &graphs, &klv, (&pass, 0, false))
            .unwrap();
        assert!(off.challenged_off && off.static_equity == passed.static_equity);
        assert!(
            sim.held(&game_config, &graphs, &klv, (&valued.play, 5, true))
                .is_err()
        );
    }

    #[test]
    #[inline]
    fn a_removed_candidate_forgets_its_rollouts() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 2, ([7, 7], 3));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 2,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let mut sim = sim_of(&game_config, &game_state, (Some(2), 4));
        add_all(&mut sim, (&game_config, &graphs, &klv), &field.plays);
        let step = |sim: &mut Sim, max: u64| {
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (max, None, None), || false)
                .unwrap()
        };
        step(&mut sim, 4);
        let first = sim
            .held(
                &game_config,
                &graphs,
                &klv,
                (&field.plays[0].play, 0, false),
            )
            .unwrap();
        assert_eq!(sim.change(SimChange::Remove, &first), "running");
        assert_eq!(sim.candidates.len(), 1);
        assert_eq!(sim.change(SimChange::Remove, &first), "absent");
        assert_eq!(sim.change(SimChange::Add, &first), "absent");
        assert_eq!(
            (sim.candidates[1].first_iter, sim.candidates[1].wins.len()),
            (5, 0)
        );
        step(&mut sim, 2);
        assert_eq!(sim.candidates[0].objective.count(), 6.0);
        assert_eq!(sim.candidates[1].objective.count(), 2.0);
    }

    #[test]
    #[inline]
    fn a_step_prunes_the_candidates_behind_the_leader_as_its_pruning_says() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 4, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 3,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let pruning = Pruning {
            every: std::num::NonZeroU64::new(4).unwrap(),
            z: 1.0,
            decided: 0.0,
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut pruned = sim_of(&game_config, &game_state, (Some(2), 6));
        let mut kept = sim_of(&game_config, &game_state, (Some(2), 6));
        for sim in [&mut pruned, &mut kept] {
            add_all(sim, (&game_config, &graphs, &klv), &field.plays);
            let held = sim
                .held(&game_config, &graphs, &klv, (&pass, 0, false))
                .unwrap();
            sim.change(SimChange::Add, &held);
        }
        let step = |sim: &mut Sim, pruning: Option<&Pruning>| {
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (40, pruning, None), || false)
                .unwrap()
        };
        assert_eq!(step(&mut kept, None), 40);
        step(&mut pruned, Some(&pruning));
        assert!(
            kept.candidates
                .iter()
                .all(|c| matches!(c.state, SimState::Running))
        );
        assert!(matches!(pruned.candidates[3].state, SimState::Pruned));
        let out = (pruned.candidates.iter())
            .filter(|c| matches!(c.state, SimState::Pruned))
            .count();
        assert!(out < 4, "{out} pruned");
        for (p, k) in pruned.candidates.iter().zip(&kept.candidates) {
            let n = p.objective.count() as usize;
            assert_eq!(n % 4, 0);
            assert!(
                p.wins
                    .iter()
                    .zip(&k.wins)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let lead = leader(&pruned.candidates, pruning.decided).unwrap();
        assert!(matches!(pruned.candidates[lead].state, SimState::Running));
    }

    #[test]
    #[inline]
    fn a_short_movers_rack_is_filled_from_the_unseen_on_each_iteration() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.players[0].rack.extend_from_slice(&[1, 5]);
        let mut sim = sim_of(&game_config, &game_state, (Some(2), 3));
        for _ in 0..4 {
            sim.simmer.restore_prepared(&sim.pristine);
            sim.simmer.prepare_iteration(None).unwrap();
            let rack = &sim.simmer.prepared_state().players[0].rack;
            assert_eq!(rack.len(), usize::from(game_config.rack_size()));
            assert!(rack.contains(&1));
            assert!(rack.contains(&5));
        }
    }

    #[test]
    #[inline]
    fn a_pinned_candidate_is_never_pruned_until_unpinned() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 4, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 3,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let pruning = Pruning {
            every: std::num::NonZeroU64::new(4).unwrap(),
            z: 1.0,
            decided: 0.0,
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut sim = sim_of(&game_config, &game_state, (Some(2), 6));
        add_all(&mut sim, (&game_config, &graphs, &klv), &field.plays);
        let held = sim
            .held(&game_config, &graphs, &klv, (&pass, 0, false))
            .unwrap();
        assert_eq!(sim.change(SimChange::Pin, &held), "absent");
        assert!(sim.candidates[3].pinned);
        let step = |sim: &mut Sim| {
            sim.step::<false, _, _>(
                &game_config,
                &graphs,
                &klv,
                (40, Some(&pruning), None),
                || false,
            )
            .unwrap()
        };
        assert_eq!(step(&mut sim), 40);
        assert!(matches!(sim.candidates[3].state, SimState::Running));
        assert_eq!(sim.candidates[3].objective.count(), 40.0);
        assert_eq!(sim.change(SimChange::Unpin, &held), "running");
        assert!(!sim.candidates[3].pinned);
        step(&mut sim);
        assert!(matches!(sim.candidates[3].state, SimState::Pruned));
        assert_eq!(sim.change(SimChange::Pin, &held), "pruned");
        assert!(matches!(sim.candidates[3].state, SimState::Running));
        assert!(sim.candidates[3].pinned);
    }

    #[test]
    #[inline]
    fn a_candidate_less_another_counts_the_iterations_both_ran() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 3, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 3,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let mut sim = sim_of(&game_config, &game_state, (Some(2), 9));
        let tables = (&game_config, &graphs, &klv);
        add_all(&mut sim, tables, &field.plays[..2]);
        let step = |sim: &mut Sim, max: u64| {
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (max, None, None), || false)
                .unwrap()
        };
        step(&mut sim, 6);
        add_all(&mut sim, tables, &field.plays[2..]);
        step(&mut sim, 4);
        let itself = sim.against(0, 0).unwrap();
        for part in [&itself.win, &itself.equity, &itself.objective] {
            assert_eq!(
                (part.count(), part.mean(), part.variance()),
                (10.0, 0.0, 0.0)
            );
        }
        let both = sim.against(0, 1).unwrap();
        assert!(
            [&both.win, &both.equity, &both.objective]
                .iter()
                .all(|part| part.count() == 10.0)
        );
        let later = sim.against(0, 2).unwrap();
        assert_eq!(later.equity.count(), 4.0);
        assert_eq!(
            sim.against(2, 0).unwrap().equity.mean(),
            -later.equity.mean()
        );
        assert!(sim.against(0, 3).is_none() && sim.against(3, 0).is_none());
    }

    #[test]
    #[inline]
    fn a_sims_opponent_holds_what_it_is_given() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 6, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 3,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let other = &game_state.players[1 - game_state.turn as usize].rack;
        let known = &other[..2];
        let run = |opponent: OpponentTiles<'_>| {
            let mut sim = sim_holding(&game_config, &game_state, opponent, (Some(2), 5)).unwrap();
            add_all(&mut sim, (&game_config, &graphs, &klv), &field.plays);
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (12, None, None), || false)
                .unwrap();
            (sim.candidates.iter())
                .map(|c| (c.equity.mean(), c.win.mean()))
                .collect::<Vec<_>>()
        };
        let none = run(OpponentTiles {
            known: &[],
            kept: Vec::new(),
            inferred: None,
        });
        let held = run(OpponentTiles {
            known,
            kept: Vec::new(),
            inferred: None,
        });
        assert_ne!(held, none);
        let one = run(OpponentTiles {
            known: &[],
            kept: vec![(known.to_vec(), 1.0)],
            inferred: None,
        });
        assert_eq!(one, held);
        let holding = run(OpponentTiles {
            known,
            kept: vec![(other[..3].to_vec(), 2.0), (other[2..5].to_vec(), 1.0)],
            inferred: None,
        });
        assert_ne!(holding, held);
        let mut packed = infer::PackedLeaves::new();
        packed.push(known, 1.0).unwrap();
        let inferred = run(OpponentTiles {
            known: &[],
            kept: Vec::new(),
            inferred: Some((std::sync::Arc::new(packed), None)),
        });
        assert_eq!(inferred, held);
        let refused = |opponent: OpponentTiles<'_>| {
            sim_holding(&game_config, &game_state, opponent, (Some(2), 5)).is_err()
        };
        assert!(refused(OpponentTiles {
            known: &[1; 8],
            kept: Vec::new(),
            inferred: None,
        }));
        assert!(refused(OpponentTiles {
            known: &[],
            kept: vec![(known.to_vec(), -1.0)],
            inferred: None,
        }));
        assert!(refused(OpponentTiles {
            known: &[],
            kept: vec![(known.to_vec(), 0.0)],
            inferred: None,
        }));
        assert!(refused(OpponentTiles {
            known: &[],
            kept: vec![(known.to_vec(), 1.0)],
            inferred: Some((std::sync::Arc::new(infer::PackedLeaves::new()), None)),
        }));
    }

    #[test]
    #[inline]
    fn a_sims_opponents_pass_in_its_rollouts_where_it_says_so() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 7, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 2,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        for opponents_pass in [false, true] {
            let mut sim = sim_passing(
                &game_config,
                &game_state,
                OpponentTiles {
                    known: &[],
                    kept: Vec::new(),
                    inferred: None,
                },
                (Some(2), opponents_pass, 3),
            )
            .unwrap();
            add_all(&mut sim, (&game_config, &graphs, &klv), &field.plays);
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (6, None, None), || false)
                .unwrap();
            for c in &sim.candidates {
                let reply = &c.plies[0].score;
                assert_eq!(reply.count(), 6.0);
                assert_eq!(
                    reply.mean() == 0.0 && reply.variance() == 0.0,
                    opponents_pass
                );
            }
        }
    }

    #[test]
    #[inline]
    fn a_sims_parts_roll_out_its_iterations_between_them() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 8, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 2,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let none = || OpponentTiles {
            known: &[],
            kept: Vec::new(),
            inferred: None,
        };
        let stepped = |part: u64, parts: u64, max: u64| {
            let mut sim = sim_part(
                &game_config,
                &game_state,
                none(),
                (Some(2), false, 4),
                (part, parts),
            )
            .unwrap();
            add_all(&mut sim, (&game_config, &graphs, &klv), &field.plays);
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (max, None, None), || false)
                .unwrap();
            sim
        };
        let whole = stepped(0, 1, 9);
        let parts = [stepped(0, 3, 3), stepped(1, 3, 3), stepped(2, 3, 3)];
        for (at, c) in whole.candidates.iter().enumerate() {
            for (i, win) in c.wins.iter().enumerate() {
                let part = &parts[i % 3].candidates[at];
                assert_eq!(win.to_bits(), part.wins[i / 3].to_bits());
                assert_eq!(c.equities[i].to_bits(), part.equities[i / 3].to_bits());
            }
        }
        assert!(
            sim_part(
                &game_config,
                &game_state,
                none(),
                (Some(2), false, 4),
                (3, 3)
            )
            .is_err()
        );
    }

    #[test]
    #[inline]
    fn a_sims_plies_and_opponent_change_from_the_next_iteration_on() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let graphs = movegen::Vocab::bare(&kwg);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let game_state = near_the_end(&game_config, 9, ([7, 7], 9));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &graphs,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 2,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        let other = &game_state.players[1 - game_state.turn as usize].rack;
        let tables = (&game_config, &graphs, &klv);
        let step = |sim: &mut Sim, max: u64| {
            sim.step::<false, _, _>(&game_config, &graphs, &klv, (max, None, None), || false)
                .unwrap()
        };
        let mut changed = sim_of(&game_config, &game_state, (Some(2), 2));
        add_all(&mut changed, tables, &field.plays);
        step(&mut changed, 4);
        let before = (changed.candidates.iter())
            .map(|c| c.wins.clone())
            .collect::<Vec<_>>();
        changed.set(&game_config, Some(None), None).unwrap();
        assert!(changed.listed_plies() == 2);
        step(&mut changed, 4);
        assert!(changed.listed_plies() > 2);
        for (c, wins) in changed.candidates.iter().zip(&before) {
            assert_eq!(&c.wins[..4], &wins[..]);
            assert_eq!(c.objective.count(), 8.0);
        }
        let known = &other[..2];
        let mut given = sim_of(&game_config, &game_state, (None, 2));
        add_all(&mut given, tables, &field.plays);
        given
            .set(
                &game_config,
                None,
                Some(OpponentTiles {
                    known,
                    kept: Vec::new(),
                    inferred: None,
                }),
            )
            .unwrap();
        step(&mut given, 4);
        let mut held = sim_holding(
            &game_config,
            &game_state,
            OpponentTiles {
                known,
                kept: Vec::new(),
                inferred: None,
            },
            (None, 2),
        )
        .unwrap();
        add_all(&mut held, tables, &field.plays);
        step(&mut held, 4);
        assert!(rows_of(&given).eq(rows_of(&held)));
        assert!(
            given
                .set(
                    &game_config,
                    None,
                    Some(OpponentTiles {
                        known: &[1; 8],
                        kept: Vec::new(),
                        inferred: None,
                    }),
                )
                .is_err()
        );
    }
}
