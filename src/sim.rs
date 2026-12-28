// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    endgame, equity, error, fash, game_config, game_state, klv, kwg, matrix, move_filter,
    move_picker, movegen, opponent, play_scorer, simmer, stats, win_pct,
};
use play_scorer::Scores as _;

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

// ply 0 is the first after the candidate's
#[inline(always)]
pub fn ply_player(turn: usize, num_players: usize, i: usize) -> usize {
    (turn + 1 + i) % num_players
}

pub enum SimStop {
    Iterations,
    Time,
    Memory,
    NoneRunning,
}

impl SimStop {
    #[inline(always)]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Iterations => "iterations",
            Self::Time => "time",
            Self::Memory => "memory",
            Self::NoneRunning => "none running",
        }
    }
}

// the deals are of the candidate in the middle of them, the rollouts of the
// iteration the step stopped in
pub struct SimProgress {
    pub exact_candidates_done: u64,
    pub exact_candidates_total: u64,
    pub exact_deals_done: u64,
    pub exact_deals_total: u64,
    pub rollouts_done: u64,
    pub rollouts_total: u64,
}

// a ply of a candidate's rollouts, over the rollouts that reached it: the
// score made on it, in points, whether that play took a whole rack, and the
// mover's lead from the candidate on, through this ply (the candidate's score
// and the mover's later scores less the other players'), in points
pub struct SimPly {
    pub score: stats::Stats,
    pub bingo: stats::Stats,
    pub lead: stats::Stats,
}

impl SimPly {
    #[inline(always)]
    pub fn unreached() -> Self {
        Self {
            score: stats::Stats::new(),
            bingo: stats::Stats::new(),
            lead: stats::Stats::new(),
        }
    }
}

// at how many plies each move is kept
pub(crate) const PLIES_KEPT: usize = 2;

// what a candidate's rollouts played at one ply
pub(crate) struct PlyMoves {
    pub(crate) total: u64,
    pub(crate) squares: Vec<u64>,
    pub(crate) scores: fash::MyHashMap<i32, u64>,
    pub(crate) lanes: Vec<LaneMoves>,
    pub(crate) single: u64,
    pub(crate) scoreless: u64,
    pub(crate) moves: fash::MyHashMap<simmer::MovePlayed, MovesAlike>,
    pub(crate) other: u64,
}

pub(crate) struct LaneMoves {
    pub(crate) count: u64,
    pub(crate) score: i64,
    pub(crate) bingos: u64,
    pub(crate) best: Option<simmer::MovePlayed>, // the first of the best score
}

// the moves alike but for their score: how many, the first one's score, and
// when it came
pub(crate) struct MovesAlike {
    pub(crate) count: u64,
    pub(crate) score: i32,
    pub(crate) first: u64,
}

impl PlyMoves {
    pub(crate) fn none(dim: &matrix::Dim) -> Self {
        let (rows, cols) = (dim.rows as usize, dim.cols as usize);
        Self {
            total: 0,
            squares: vec![0; rows * cols],
            scores: fash::MyHashMap::default(),
            lanes: (0..rows + cols)
                .map(|_| LaneMoves {
                    count: 0,
                    score: 0,
                    bingos: 0,
                    best: None,
                })
                .collect(),
            single: 0,
            scoreless: 0,
            moves: fash::MyHashMap::default(),
            other: 0,
        }
    }

    // adds a move of simmer::Simmer::moves_played, at a ply from 0
    pub(crate) fn take(
        &mut self,
        (made_by, ply): (&simmer::MovePlayed, usize),
        (dim, rack_size): (&matrix::Dim, usize),
        memory: Option<&endgame::MemoryLimit>,
    ) {
        self.total += 1;
        let mut made = 0;
        let mut alike = made_by.clone();
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = &made_by.play
        {
            made = score.raw();
            let strider = dim.lane(*down, *lane);
            let mut placed = 0;
            for (_, i) in word.iter().zip(*idx..).filter(|&(&tile, _)| tile != 0) {
                self.squares[strider.at_in_lane(i)] += 1;
                placed += 1;
            }
            if placed > 1 {
                let from = if *down { dim.rows as usize } else { 0 };
                let lane = &mut self.lanes[from + *lane as usize];
                lane.count += 1;
                lane.score += i64::from(made);
                lane.bingos += u64::from(placed == rack_size);
                let best = lane.best.as_ref().map(|best| match &best.play {
                    movegen::Play::Place { score, .. } => score.raw(),
                    movegen::Play::Exchange { .. } => 0,
                });
                if best.is_none_or(|best| made > best) {
                    lane.best = Some(made_by.clone());
                }
            } else {
                self.single += 1;
            }
            if let movegen::Play::Place { score, .. } = &mut alike.play {
                *score = equity::Equity::ZERO;
            }
        } else {
            self.scoreless += 1;
        }
        *self.scores.entry(made).or_insert(0) += 1;
        if ply < PLIES_KEPT {
            if let Some(seen) = self.moves.get_mut(&alike) {
                seen.count += 1;
            } else if memory.is_none_or(|memory| memory.has_room(self.growth())) {
                let first = self.total;
                let seen = MovesAlike {
                    count: 1,
                    score: made,
                    first,
                };
                self.moves.insert(alike, seen);
            } else {
                self.other += 1;
            }
        }
    }

    // the moves kept, the most made first, each with whether it placed as many
    // tiles as a whole rack holds
    pub(crate) fn listed(&self, rack_size: usize) -> Vec<(&simmer::MovePlayed, &MovesAlike, bool)> {
        let mut listed = (self.moves.iter())
            .map(|(play, seen)| {
                let placed = match &play.play {
                    movegen::Play::Place { word, .. } => {
                        word.iter().filter(|&&tile| tile != 0).count()
                    }
                    movegen::Play::Exchange { .. } => 0,
                };
                (play, seen, placed == rack_size)
            })
            .collect::<Vec<_>>();
        listed.sort_unstable_by_key(|(_, seen, _)| (std::cmp::Reverse(seen.count), seen.first));
        listed
    }

    // the most bytes one more move takes
    fn growth(&self) -> usize {
        let one = std::mem::size_of::<(simmer::MovePlayed, MovesAlike)>() + 1;
        match self.moves.len() < self.moves.capacity() {
            true => 0,
            false => 4 * one * (self.moves.len() + 4),
        }
    }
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
    pub fn is(&self, candidate: &move_picker::OpenCandidate<'_>) -> bool {
        *candidate.play == self.play && candidate.challenged_off == self.challenged_off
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

// a sim's position and rollouts: the board, the rack of the player to move
// (all it holds, or what is known of it: short of a full rack while the tiles
// unseen allow, the rest of it drawn on each iteration), each player's score,
// the player to move, and the scoreless turns and the passes in a row so far;
// the plies each rollout plays after its candidate (none: every ply to the
// game's end; past them, while the bag is empty, it plays on to the game's
// end), whether every player but the mover's passes in them, the seed their
// draws come from, which part of how many the sim is (its iterations part + 1,
// part + 1 + parts, and so on of one sim's), whether its iterations draw the
// blanks by stratum, and the lexicon its opponents know (none: the sim's own)
pub struct SimParams<'a, N: kwg::Node> {
    pub board_tiles: &'a [u8],
    pub rack: &'a [u8],
    pub rack_whole: bool,
    pub scores: &'a [equity::Equity],
    pub turn: u8,
    pub zero_turns: u16,
    pub pass_turns: u16,
    pub opponent: opponent::OpponentRack<'a>,
    pub plies: Option<usize>,
    pub opponents_pass: bool,
    pub seed: crate::streams::Seed<simmer::DefaultRng>,
    pub part: u64,
    pub parts: std::num::NonZeroU64,
    pub stratified: bool,
    pub theirs: Option<&'a std::sync::Arc<kwg::Kwg<N>>>,
    pub pruned: bool, // the lexicon is pruned for this board
    pub random: bool, // each rolled out again with the opponent's rack random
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

// a candidate's results less the random arm's, on the n iterations both rolled
// it out: means of paired differences and their standard errors; z is win's (0
// where its error is 0)
pub struct SimFromRandom {
    pub n: f64,
    pub equity: f64,
    pub equity_se: f64,
    pub win: f64,
    pub win_se: f64,
    pub z: f64,
    pub beyond: bool,
}

impl SimFromRandom {
    // noise_z none: never beyond
    pub fn of(c: &move_picker::OpenCandidate<'_>, noise_z: Option<f64>) -> Self {
        let paired = |mine: &[f64], random: &[f64]| {
            let diff = move_picker::paired_difference(mine, c.first_iter, random, c.first_iter);
            let n = diff.count();
            let error = if n > 0.0 {
                (diff.variance() / n).sqrt()
            } else {
                0.0
            };
            (n, diff.mean(), error)
        };
        let (n, equity, equity_se) = paired(c.equities, c.random_equities);
        let (_, win, win_se) = paired(c.wins, c.random_wins);
        let z = if win_se > 0.0 { win / win_se } else { 0.0 };
        Self {
            n,
            equity,
            equity_se,
            win,
            win_se,
            z,
            beyond: win_se > 0.0 && noise_z.is_some_and(|noise_z| z.abs() > noise_z),
        }
    }

    // z split over the candidates both arms rolled out
    pub fn noise_z(candidates: &[move_picker::OpenCandidate<'_>], z: f64) -> f64 {
        let changed = (candidates.iter())
            .filter(|c| {
                let first_iter = c.first_iter;
                move_picker::paired_difference(c.wins, first_iter, c.random_wins, first_iter)
                    .count()
                    > 0.0
            })
            .count();
        move_picker::z_among(z, changed)
    }
}

// a statistic's mean in one sim less another's, their samples unpaired; error
// is its standard error, z none where that is 0
pub struct SimDiff {
    pub change: f64,
    pub error: f64,
    pub z: Option<f64>,
    pub beyond: bool,
}

impl SimDiff {
    #[inline]
    pub fn of(mine: &stats::Stats, others: &stats::Stats, noise_z: f64) -> Self {
        let (change, error, z) = move_picker::unpaired_difference(mine, others);
        Self {
            change,
            error,
            z,
            beyond: z.is_some_and(|z| z.abs() > noise_z),
        }
    }
}

// in the order of ours
pub fn shared<'a, 'c>(
    ours: &'a [move_picker::OpenCandidate<'c>],
    theirs: &'a [move_picker::OpenCandidate<'c>],
) -> impl Iterator<
    Item = (
        &'a move_picker::OpenCandidate<'c>,
        &'a move_picker::OpenCandidate<'c>,
    ),
> {
    ours.iter().filter_map(move |c| {
        (theirs.iter())
            .find(|o| o.play == c.play && o.challenged_off == c.challenged_off)
            .map(|o| (c, o))
    })
}

// a candidate's results over some of its iterations alone
pub struct SimFresh {
    pub win: stats::Stats,       // chance to win
    pub equity: stats::Stats,    // equity
    pub objective: stats::Stats, // objective
}

impl SimAgainst {
    // weight is Sim::win_prob_weightage's
    pub fn of(
        c: &move_picker::OpenCandidate<'_>,
        other: &move_picker::OpenCandidate<'_>,
        weight: f64,
    ) -> Self {
        Self {
            win: move_picker::paired_difference(c.wins, c.first_iter, other.wins, other.first_iter),
            equity: move_picker::paired_difference(
                c.equities,
                c.first_iter,
                other.equities,
                other.first_iter,
            ),
            objective: move_picker::paired_difference_of(
                objectives(c, weight),
                objectives(other, weight),
            ),
        }
    }
}

// a candidate's objective on each iteration from its first, as its rollout
// made it: its equity plus its chance to win at the sim's weight (NaN where it
// sat one out), read one at a time as move_picker::paired_difference_of reads
// it
#[inline(always)]
fn objectives<'c>(
    c: &move_picker::OpenCandidate<'c>,
    weight: f64,
) -> (impl Fn(usize) -> f64 + use<'c>, usize, u64) {
    let (wins, equities) = (c.wins, c.equities);
    (
        move |i| equities[i] + wins[i] * weight,
        equities.len().min(wins.len()),
        c.first_iter,
    )
}

// a sim a caller steps, stops, resumes, and changes, run by the move picker's
// sim: the position, each player but the mover's holding a full rack while the
// tiles unseen allow, drawn in turn from them in tile order (a rollout draws
// it again from the tiles unseen); the plays its candidates are of, with their
// static equities; the plies a rollout plays, whether a step ran out of
// memory, the scorer plays are held by, the tiles unseen (a count of each),
// and the order the candidates are read in
pub struct Sim<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    M: movegen::Moves = movegen::KurniaMoveGenerator,
    const LEAN_ONLY: bool = false,
> where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    pub(crate) game_state: game_state::GameState,
    pub(crate) engine: move_picker::Simmer<'a, N, L, true, simmer::DefaultRng, M, LEAN_ONLY>,
    plays: Vec<movegen::ValuedMove>,
    plies: Option<usize>,
    out_of_memory: bool,
    play_scorer: M::Scorer,
    unseen: Vec<u8>,
    order: Vec<(u64, usize, bool)>,
}

// how a sim is run: its rules, its graphs and leaves, the threads its rollouts
// run on, and how they play
pub struct SimRun<'a, 'v, N: kwg::Node, L: kwg::Node> {
    pub game_config: &'a std::sync::Arc<game_config::GameConfig>,
    pub vocab: &'v movegen::Vocab<N>,
    pub klv: &'v std::sync::Arc<klv::Klv<L>>,
    pub threads: usize,
    pub policy: simmer::RolloutPolicy,
    pub win_pct_table: Option<&'v std::sync::Arc<win_pct::WinPctTable>>,
    pub keeps_moves: bool, // counts what each candidate's rollouts play
}

impl<
    'a,
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
    M: movegen::Moves,
    const LEAN_ONLY: bool,
> Sim<'a, N, L, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
    <endgame::Arm<LEAN_ONLY> as simmer::DefaultSlot<M>>::Slot: Send + 'static,
{
    // a sim of the position, run as given, with no candidates
    pub fn new(run: SimRun<'_, '_, N, L>, params: SimParams<'_, N>) -> error::Returns<Self> {
        let SimRun {
            game_config,
            vocab,
            klv,
            threads,
            policy,
            win_pct_table,
            keeps_moves,
        } = run;
        let generator = M::new_within(game_config, None).ok_or_else(move_picker::out_of_memory)?;
        let engine = move_picker::Simmer::open(
            game_config,
            vocab,
            klv,
            move_picker::OpenRun {
                sim_threads: threads,
                win_pct_table: win_pct_table.cloned(),
                keeps_moves,
                quiet: true,
                memory: None,
                positional: policy.positional,
                dynamic_root: None,
                turn_time: None,
                endgame_search: policy.endgame_search,
                emptying_search: policy.emptying_search,
                exact_emptying: policy.exact_emptying,
                exact_split: policy.exact_split,
                to_win: false,
                infer_leaves: None,
                fresh: None,
            },
            params.seed.rng(),
            generator,
        );
        let mut sim = Self {
            game_state: game_state::GameState::new(game_config),
            engine,
            plays: Vec::new(),
            plies: params.plies,
            out_of_memory: false,
            play_scorer: M::Scorer::new(),
            unseen: Vec::new(),
            order: Vec::new(),
        };
        sim.again(game_config, params)?;
        Ok(sim)
    }

    // another graph of the same words for its rollouts, before any is run
    pub fn use_words(&mut self, vocab: &movegen::Vocab<N>) {
        self.engine.use_words(vocab);
    }

    // the words the opponent knows, before any rollout is run
    pub fn use_their_words(&mut self, kwg: std::sync::Arc<kwg::Kwg<N>>) {
        self.engine.use_their_words(kwg);
    }

    // the threads its rollouts run on from its next step
    #[cfg(not(target_family = "wasm"))]
    pub fn use_threads(&mut self, threads: usize) {
        self.engine.use_threads(threads);
    }

    // the sim begun again as new begins one, on its rules, graphs, leaves,
    // threads, and rollouts' play, with no candidates; refused, the sim is
    // left with none
    pub fn again(
        &mut self,
        game_config: &game_config::GameConfig,
        params: SimParams<'_, N>,
    ) -> error::Returns<()> {
        let SimParams {
            board_tiles,
            rack,
            rack_whole,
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
            stratified,
            theirs,
            pruned,
            random,
        } = params;
        self.plays.clear();
        self.engine.clear_candidates();
        let num_players = game_config.num_players() as usize;
        let rack_size = game_config.rack_size() as usize;
        if rack.len() > rack_size {
            return Err(format!(
                "rack: max {rack_size} {}, found {} {}",
                crate::text::plural(&rack_size, "tile", "tiles"),
                rack.len(),
                crate::text::plural(&rack.len(), "tile", "tiles")
            )
            .into());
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
        let game_state = &mut self.game_state;
        game_state.reset();
        if board_tiles.len() != game_state.board_tiles.len() {
            return Err(format!(
                "board: {} {}, found {}",
                game_state.board_tiles.len(),
                crate::text::plural(&game_state.board_tiles.len(), "square", "squares"),
                board_tiles.len()
            )
            .into());
        }
        let unseen = &mut self.unseen;
        game_config.tiles_off_board_of::<M::Scorer>(board_tiles, unseen)?;
        game_config.take_rack(unseen, rack)?;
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
        // a mover known to hold the rack given, short of a full rack while the
        // tiles unseen allow, holds it, the rest of it drawn on each
        // iteration; its plays are still of the rack given
        let short = !rack_whole && rack.len() < rack_size && left > 0;
        if short {
            (game_state.bag).replenish(&mut game_state.players[turn].rack, rack_size, turn);
        }
        // the tiles known to be on the opponent's rack, or the leaves it may
        // hold: each iteration puts them there first (a leave chosen by its
        // weight) and draws the rest of it from the tiles unseen
        let next = (turn + 1) % num_players;
        let (listed, packed) =
            match opponent::opponent_leaves(opponent, game_state.players[next].rack.len(), unseen)?
            {
                opponent::OpponentLeaves::Listed(listed) => (listed, None),
                opponent::OpponentLeaves::Inferred(inferred) => (
                    Vec::new(),
                    Some(simmer::KeptLeaves {
                        player: next as u8,
                        leaves: inferred.leaves,
                        racks: inferred.racks,
                    }),
                ),
            };
        // alone, the mover has no opponent to hold them
        let packed = (packed.into_iter().filter(|_| next != turn))
            .chain(short.then(|| simmer::KeptLeaves::listed(turn as u8, &[(rack.to_vec(), 1.0)])))
            .collect::<Vec<_>>();
        self.engine.reseed_by(&seed);
        self.engine.begin_open(
            game_state,
            &move_picker::Opening {
                plies,
                opponents_pass,
                kept_leaves: &listed,
                packed: &packed,
                part,
                parts,
                stratified,
                theirs,
                pruned,
                random,
            },
        )?;
        let mover = &mut game_state.players[turn].rack;
        game_state.bag.return_tiles(&mover[rack.len()..]);
        mover.truncate(rack.len());
        self.plies = plies;
        self.out_of_memory = false;
        Ok(())
    }

    // a play as the sim holds it, checked and scored as a scorer checks and
    // scores it, with its static equity: refused only if it is no play on this
    // position. A word the lexicon lacks stands, as a phony no one challenged
    // would. Its bonus, in points, adds to its score. Challenged off, it
    // scores nothing; the rack then stays whole, so its static equity is a
    // pass's
    pub fn held(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        (play, bonus, challenged_off): (&movegen::Play, i32, bool),
    ) -> error::Returns<HeldPlay> {
        if challenged_off && bonus != 0 {
            return Err("a play withdrawn scores nothing, so takes no bonus".into());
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
                .ok_or_else(|| {
                    format!(
                        "bonus: {bonus} {} the score",
                        crate::text::plural(&bonus, "point overflows", "points overflow")
                    )
                })?
        };
        if let movegen::Play::Place { score: scored, .. } = &mut play {
            *scored = equity::Equity::new(score);
        }
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let static_equity = self.static_equity(
            game_config,
            graphs,
            klv,
            (if challenged_off { &pass } else { &play }, score),
        )?;
        Ok(HeldPlay {
            play,
            static_equity,
            challenged_off,
        })
    }

    // in points, score in millipoints
    pub fn static_equity(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        (play, score): (&movegen::Play, i32),
    ) -> error::Returns<f64> {
        let equity = self.play_scorer.compute_equity(
            &movegen::BoardSnapshot::new(&self.game_state.board_tiles, game_config, graphs, klv),
            &self.game_state,
            play,
            move_filter::LEAVE_SCALE_DENOM,
            score,
        )?;
        Ok(equity as f64 / equity::SCALE as f64)
    }

    // the candidates in the order they joined
    #[inline]
    pub fn candidates(&mut self) -> impl Iterator<Item = move_picker::OpenCandidate<'_>> {
        (self.engine).sim_candidates(&self.plays, &mut self.order)
    }

    // order is scratch
    #[inline]
    pub fn candidates_in<'b>(
        &'b self,
        order: &'b mut Vec<(u64, usize, bool)>,
    ) -> impl Iterator<Item = move_picker::OpenCandidate<'b>> {
        self.engine.sim_candidates(&self.plays, order)
    }

    #[inline]
    pub fn find(&self, held: &HeldPlay) -> Option<(u64, SimState)> {
        (self.engine).find_candidate(&self.plays, (&held.play, held.challenged_off))
    }

    // the change to the candidate of the play held, if it is one (one added
    // already in stays as it stands); where it stood before, "absent" if it
    // was none
    pub fn change(&mut self, change: SimChange, held: &HeldPlay) -> &'static str {
        let (stream, was) = match self.find(held) {
            Some((stream, state)) => (Some(stream), state.name()),
            None => (None, "absent"),
        };
        let play = (&held.play, held.challenged_off, held.static_equity);
        self.change_at(&change, stream, None, play);
        was
    }

    // the change to the candidate of a stream, if any, or else to a play not
    // yet one, with its id
    pub fn change_at(
        &mut self,
        change: &SimChange,
        stream: Option<u64>,
        id: Option<u32>,
        play: (&movegen::Play, bool, f64),
    ) {
        match (stream, change) {
            (Some(stream), _) => self.change_all(change, &mut [stream]),
            (None, SimChange::Add) => {
                self.add(id, play, false);
            }
            (None, SimChange::Pin) => {
                self.add(id, play, true);
            }
            (None, _) => self.engine.drop_midway(),
        }
    }

    // sorts streams
    pub fn change_all(&mut self, change: &SimChange, streams: &mut [u64]) {
        self.engine.drop_midway();
        self.engine.change_streams(change, streams);
    }

    #[inline]
    pub fn give_id(&mut self, stream: u64, id: u32) {
        self.engine.give_id(stream, Some(id));
    }

    // whether more plays can be added
    pub(crate) fn room_for_plays(&mut self, more: usize) -> bool {
        self.plays.try_reserve(more).is_ok() && self.engine.room_for_plays(more)
    }

    // its stream, rolled out from the next iteration on
    pub fn add(
        &mut self,
        id: Option<u32>,
        (play, challenged_off, static_equity): (&movegen::Play, bool, f64),
        pinned: bool,
    ) -> u64 {
        let engine = &mut self.engine;
        engine.drop_midway();
        let index = self.plays.len();
        let equity = (static_equity * equity::SCALE as f64).round() as i32;
        self.plays.push(movegen::ValuedMove {
            equity: equity::Equity::new(equity),
            play: play.clone(),
        });
        let stream = if challenged_off {
            engine.add_challenged_off_play(index)
        } else {
            engine.add_play(index)
        };
        engine.give_id(stream, id);
        engine.give_lead(
            stream,
            match play {
                movegen::Play::Place { score, .. } if !challenged_off => f64::from(score.raw()),
                _ => 0.0,
            },
        );
        if pinned {
            engine.pin_stream(stream);
        }
        stream
    }

    // up to max iterations, until stop says so before a look (on one thread,
    // before a rollout) or the pause given is raised in a search, or, on one
    // thread, a search's clock reads until, if given (an iteration stop or
    // until leaves midway goes on in the next step), while a candidate runs
    // (pruned by the budget: while two do), within the memory given, by the
    // lean arm or the other as the call says, pruned as prune says, look
    // called at each look with the iterations done of these and the candidates
    // running. The iterations stepped, and what stopped it
    pub fn step<const LEAN: bool>(
        &mut self,
        (max, prune, memory): (u64, move_picker::Prune<'_>, Option<endgame::MemoryLimit>),
        (pause, until): (
            Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
            Option<(endgame::Clock, std::time::Duration)>,
        ),
        stop: impl FnMut() -> bool,
        look: &mut move_picker::Look<'_>,
    ) -> error::Returns<(u64, SimStop)> {
        let mut stepped = 0;
        if !self.out_of_memory {
            (stepped, self.out_of_memory) = self.engine.run_open(
                &self.plays,
                (max, prune, memory, LEAN),
                (pause, until),
                stop,
                look,
            )?;
        }
        let stop = if stepped >= max {
            SimStop::Iterations
        } else if self.out_of_memory {
            SimStop::Memory
        } else if self.engine.active_stream_ids().next().is_none() {
            SimStop::NoneRunning
        } else {
            SimStop::Time
        };
        Ok((stepped, stop))
    }

    #[inline]
    pub fn progress(&self) -> SimProgress {
        self.engine.sim_progress(&self.plays)
    }

    #[inline(always)]
    pub fn has_random(&self) -> bool {
        self.engine.has_random()
    }

    // the candidate of a stream rolled out on the iterations the sim ran that
    // it did not, on the same draws as any candidate of the sim's: at most
    // max, until stop says so. How many it was rolled out on, how many are
    // left, and what stopped it short (none: none is left); none if no
    // candidate is of the stream
    pub fn top_up(
        &mut self,
        stream: u64,
        max: u64,
        stop: impl FnMut() -> bool,
    ) -> error::Returns<Option<(u64, u64, Option<SimStop>)>> {
        let Some((rolled, stop)) = (self.engine).top_up_stream(&self.plays, stream, max, stop)?
        else {
            return Ok(None);
        };
        self.out_of_memory |= matches!(stop, Some(SimStop::Memory));
        let held = (self.engine.stream_count(stream)).map_or(0, |count| count as u64);
        Ok(Some((rolled, self.iterations().saturating_sub(held), stop)))
    }

    // the plies each rollout plays (none: every ply to the game's end), or
    // what the opponent holds, each as new takes it, changed if given: the
    // results so far kept, the change counting from the next iteration on
    pub fn set(
        &mut self,
        game_config: &game_config::GameConfig,
        plies: Option<Option<usize>>,
        opponent: Option<opponent::OpponentRack<'_>>,
    ) -> error::Returns<()> {
        let num_players = game_config.num_players() as usize;
        let turn = usize::from(self.game_state.turn);
        let next = (turn + 1) % num_players;
        // checked before anything changes
        let held = match opponent {
            Some(opponent) => Some(opponent::opponent_leaves(
                opponent,
                self.game_state.players[next].rack.len(),
                &self.unseen,
            )?),
            None => None,
        };
        if let Some(plies) = plies {
            self.plies = plies;
        }
        if plies.is_some() || held.is_some() {
            // alone, the mover has no opponent to hold them
            let kept = held.filter(|_| next != turn).map(|held| match held {
                opponent::OpponentLeaves::Listed(listed) => {
                    simmer::KeptLeaves::listed(next as u8, &listed)
                }
                opponent::OpponentLeaves::Inferred(inferred) => simmer::KeptLeaves {
                    player: next as u8,
                    leaves: inferred.leaves,
                    racks: inferred.racks,
                },
            });
            self.engine.reopen(plies, kept)?;
        }
        Ok(())
    }

    // whether the leader is the best, but for this chance of an error
    pub(crate) fn leader_is_certain(&self, doubt: f64) -> bool {
        self.engine.leader_is_certain(doubt)
    }

    // with keeps_moves, the opponent's racks when they replied, one for each
    // iteration: for each tile, how many racks held it and how many there were
    // in all of them; then how many racks
    pub(crate) fn reply_racks(&self) -> (&[(u64, u64)], u64) {
        self.engine.reply_racks()
    }

    // the iterations left before it may next retire a candidate
    pub(crate) fn iters_to_next_look(&self) -> u64 {
        self.engine.iters_to_next_look()
    }

    #[inline(always)]
    pub fn iterations(&self) -> u64 {
        self.engine.iterations()
    }

    #[inline(always)]
    pub fn out_of_memory(&self) -> bool {
        self.out_of_memory
    }

    // the candidate at less the one at other (in the order they joined), on
    // the iterations both ran; none if either is not a candidate
    pub fn against(&mut self, at: usize, other: usize) -> Option<SimAgainst> {
        let weight = self.engine.win_prob_weightage();
        let (mut mine, mut theirs) = (None, None);
        for (i, c) in self.candidates().enumerate() {
            match (i == at, i == other) {
                (true, true) => return Some(SimAgainst::of(&c, &c, weight)),
                (true, false) => mine = Some(c),
                (false, true) => theirs = Some(c),
                (false, false) => {}
            }
        }
        Some(SimAgainst::of(&mine?, &theirs?, weight))
    }

    // each candidate with its results over the iterations past the first after
    // of the sim's alone, those with none left out
    pub fn fresh(
        &mut self,
        after: u64,
    ) -> impl Iterator<Item = (move_picker::OpenCandidate<'_>, SimFresh)> {
        let weight = self.engine.win_prob_weightage();
        self.candidates().filter_map(move |c| {
            let start = (after + 1).saturating_sub(c.first_iter) as usize;
            let (wins, equities) = (c.wins.get(start..)?, c.equities.get(start..)?);
            let mut fresh = SimFresh {
                win: stats::Stats::new(),
                equity: stats::Stats::new(),
                objective: stats::Stats::new(),
            };
            for (&win, &equity) in wins.iter().zip(equities) {
                let objective = equity + win * weight;
                if !objective.is_nan() {
                    fresh.win.update(win);
                    fresh.equity.update(equity);
                    fresh.objective.update(objective);
                }
            }
            (fresh.objective.count() > 0.0).then_some((c, fresh))
        })
    }

    // what the chance to win weighs in a rollout's objective
    #[inline(always)]
    pub fn win_prob_weightage(&self) -> f64 {
        self.engine.win_prob_weightage()
    }

    // the plies a report lists: every ply of the sim's, one no rollout has
    // reached yet as SimPly::unreached; a sim to the game's end, every ply a
    // rollout reached
    #[inline]
    pub fn listed_plies(&mut self) -> usize {
        match self.plies {
            Some(plies) => plies,
            None => self.candidates().map(|c| c.plies.len()).max().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simmer::tests::{kwg_of_common_tiles, near_the_end};
    use crate::{anagrams, infer, inferred};
    use rand::SeedableRng;

    type TestSim<'a> = Sim<'a, kwg::Node24, kwg::Node24>;

    // the tables a test sims with: the rules, the graph with and without its
    // anagram tables, and empty leaves
    struct Tables {
        game_config: std::sync::Arc<game_config::GameConfig>,
        tabled: movegen::Vocab<kwg::Node24>,
        untabled: movegen::Vocab<kwg::Node24>,
        klv: std::sync::Arc<klv::Klv<kwg::Node24>>,
    }

    #[inline]
    fn tables() -> Tables {
        let game_config = std::sync::Arc::new(game_config::make_english_game_config());
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let tabled = movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::new(
            anagrams::ArmTables::build(&kwg, &game_config, false).unwrap(),
        )));
        let untabled = movegen::Vocab::bare(&kwg)
            .with_tables(Some(std::sync::Arc::new(anagrams::ArmTables::None)));
        let klv =
            std::sync::Arc::new(klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap());
        Tables {
            game_config,
            tabled,
            untabled,
            klv,
        }
    }

    // the best max plays of the position, unfiltered
    #[inline]
    fn field_of(
        tables: &Tables,
        game_state: &game_state::GameState,
        max: usize,
    ) -> movegen::KurniaMoveGenerator {
        let mut field = movegen::KurniaMoveGenerator::new(&tables.game_config);
        field
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &tables.game_config,
                    &tables.tabled,
                    &tables.klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: max,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
        field
    }

    #[inline]
    fn nobody() -> opponent::OpponentRack<'static> {
        opponent::OpponentRack {
            known: Vec::new(),
            kept: Vec::new(),
            inferred: None,
        }
    }

    // a sim of the position on the graph given and threads, the opponent
    // holding what is given, rolled out plies deep from the seed's draws, the
    // opponents passing in them if so, a part of so many
    #[inline]
    fn sim_part<'a>(
        tables: &'a Tables,
        (vocab, threads): (&'a movegen::Vocab<kwg::Node24>, usize),
        game_state: &game_state::GameState,
        opponent: opponent::OpponentRack<'_>,
        (plies, opponents_pass, seed): (Option<usize>, bool, u64),
        (part, parts): (u64, u64),
    ) -> error::Returns<TestSim<'a>> {
        let scores = (game_state.players.iter())
            .map(|player| player.score)
            .collect::<Vec<_>>();
        Sim::new(
            SimRun {
                game_config: &tables.game_config,
                vocab,
                klv: &tables.klv,
                threads,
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
            SimParams {
                board_tiles: &game_state.board_tiles,
                rack: &game_state.current_player().rack,
                rack_whole: true,
                scores: &scores,
                turn: game_state.turn,
                zero_turns: game_state.zero_turns,
                pass_turns: game_state.pass_turns,
                opponent,
                plies,
                opponents_pass,
                seed: crate::streams::Seed::Short(seed),
                part,
                parts: std::num::NonZeroU64::new(parts).ok_or("parts: 0")?,
                stratified: true,
                theirs: None,
                pruned: false,
                random: false,
            },
        )
    }

    // the same, the opponent holding what is given, the whole sim on one
    // thread
    #[inline]
    fn sim_holding<'a>(
        tables: &'a Tables,
        game_state: &game_state::GameState,
        opponent: opponent::OpponentRack<'_>,
        (plies, seed): (Option<usize>, u64),
    ) -> error::Returns<TestSim<'a>> {
        let on = (&tables.tabled, 1);
        sim_part(
            tables,
            on,
            game_state,
            opponent,
            (plies, false, seed),
            (0, 1),
        )
    }

    // the same, the opponent drawn from the tiles unseen
    #[inline]
    fn sim_of<'a>(
        tables: &'a Tables,
        game_state: &game_state::GameState,
        (plies, seed): (Option<usize>, u64),
    ) -> TestSim<'a> {
        sim_holding(tables, game_state, nobody(), (plies, seed)).unwrap()
    }

    // the plays added as candidates
    #[inline]
    fn add_all(sim: &mut TestSim<'_>, tables: &Tables, plays: &[movegen::ValuedMove]) {
        for valued in plays {
            let held = held(sim, tables, &valued.play);
            assert_eq!(sim.change(SimChange::Add, &held), "absent");
        }
    }

    // a play as the sim holds it, no bonus, standing
    #[inline]
    fn held(sim: &mut TestSim<'_>, tables: &Tables, play: &movegen::Play) -> HeldPlay {
        sim.held(
            &tables.game_config,
            &tables.tabled,
            &tables.klv,
            (play, 0, false),
        )
        .unwrap()
    }

    // up to max iterations, pruned as prune says, stopping where stop says
    #[inline]
    fn step_by<const LEAN: bool>(
        sim: &mut TestSim<'_>,
        max: u64,
        prune: move_picker::Prune<'_>,
        stop: impl FnMut() -> bool,
    ) -> u64 {
        sim.step::<LEAN>((max, prune, None), (None, None), stop, &mut |_, _| {
            Ok(std::time::Duration::ZERO)
        })
        .unwrap()
        .0
    }

    // up to max iterations, pruning none
    #[inline]
    fn step(sim: &mut TestSim<'_>, max: u64) -> u64 {
        step_by::<false>(sim, max, move_picker::Prune::Off, || false)
    }

    // what a test reads of a candidate: the iteration it joined at, where it
    // stands, whether it is pinned, its rollouts' chances to win and equities,
    // the count, mean, and variance of its objective, the means of its equity,
    // chance to win, and equity's parts summed, and each ply's score's count,
    // mean, and variance
    struct Seen {
        first_iter: u64,
        state: &'static str,
        pinned: bool,
        wins: Vec<f64>,
        equities: Vec<f64>,
        objective: (f64, f64, f64),
        means: (f64, f64, f64),
        plies: Vec<(f64, f64, f64)>,
    }

    #[inline]
    fn seen(sim: &mut TestSim<'_>) -> Vec<Seen> {
        let stat = |s: &stats::Stats| (s.count(), s.mean(), s.variance());
        (sim.candidates())
            .map(|c| Seen {
                first_iter: c.first_iter,
                state: c.state.name(),
                pinned: c.pinned,
                wins: c.wins.to_vec(),
                equities: c.equities.to_vec(),
                objective: stat(c.objective),
                means: (
                    c.equity.mean(),
                    c.win.mean(),
                    c.spread.mean() + c.leaves.mean(),
                ),
                plies: c.plies.iter().map(|ply| stat(&ply.score)).collect(),
            })
            .collect()
    }

    // each candidate's rollouts, as the sim holds them
    #[inline]
    fn rows_of(sim: &mut TestSim<'_>) -> Vec<(u64, f64, f64, f64, f64, f64, usize)> {
        (seen(sim).iter())
            .map(|c| {
                (
                    c.first_iter,
                    c.objective.1,
                    c.objective.2,
                    c.means.0,
                    c.means.1,
                    c.means.2,
                    c.plies.len(),
                )
            })
            .collect()
    }

    #[test]
    #[inline]
    fn a_sim_rolls_out_the_plays_it_is_given_alone_on_its_seeds_draws() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 5, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 3);
        assert_eq!(field.plays.len(), 3);
        let mut whole = sim_of(&tables, &game_state, (Some(2), 7));
        assert!(seen(&mut whole).is_empty());
        assert_eq!(step(&mut whole, 8), 0);
        add_all(&mut whole, &tables, &field.plays);
        assert_eq!(step(&mut whole, 8), 8);
        assert_eq!(whole.iterations(), 8);
        assert_eq!(whole.listed_plies(), 2);
        for c in seen(&mut whole) {
            assert_eq!((c.objective.0, c.wins.len(), c.equities.len()), (8.0, 8, 8));
            assert_eq!(c.plies.len(), 2);
            assert_eq!(c.plies[0].0, 8.0);
        }
        let rows = rows_of(&mut whole);
        for (lean, threads) in [(false, 1), (true, 1), (false, 3)] {
            let vocab = if lean {
                &tables.untabled
            } else {
                &tables.tabled
            };
            let on = (vocab, threads);
            let mut split = sim_part(
                &tables,
                on,
                &game_state,
                nobody(),
                (Some(2), false, 7),
                (0, 1),
            )
            .unwrap();
            add_all(&mut split, &tables, &field.plays);
            let mut part = |max: u64| {
                if lean {
                    step_by::<true>(&mut split, max, move_picker::Prune::Off, || false)
                } else {
                    step_by::<false>(&mut split, max, move_picker::Prune::Off, || false)
                }
            };
            assert_eq!(part(3) + part(5), 8);
            assert_eq!(rows_of(&mut split), rows, "lean {lean}, threads {threads}");
        }
        let mut other = sim_of(&tables, &game_state, (Some(2), 8));
        add_all(&mut other, &tables, &field.plays);
        step(&mut other, 8);
        assert_ne!(rows_of(&mut other), rows);
        let mut threaded = sim_part(
            &tables,
            (&tables.tabled, 3),
            &game_state,
            nobody(),
            (Some(2), false, 7),
            (0, 1),
        )
        .unwrap();
        add_all(&mut threaded, &tables, &field.plays);
        step(&mut threaded, 8);
        let cadence = move_picker::PRUNE_CADENCE;
        for (sim, stepped) in [(&mut whole, 0), (&mut threaded, cadence - 8)] {
            let mut calls = 0;
            let stop = || {
                calls += 1;
                calls > 1
            };
            assert_eq!(
                step_by::<false>(sim, 64, move_picker::Prune::Off, stop),
                stepped
            );
            assert_eq!(step(sim, cadence - 8 - stepped), cadence - 8 - stepped);
            assert_eq!(sim.iterations(), cadence);
        }
        assert_eq!(rows_of(&mut whole), rows_of(&mut threaded));
    }

    // what an opponent holds, listed or packed, given to a sim as it begins or
    // between its steps, is dealt to the player after the mover, and to no one
    // where the mover is alone: such a sim goes as one told of nobody
    #[test]
    #[inline]
    fn a_sim_of_a_player_alone_deals_no_opponents_tiles() {
        for players in 1..=4u8 {
            let mut game_config = game_config::make_english_game_config();
            let game_config::GameConfig::Static(rules) = &mut game_config;
            rules.num_players = players;
            let tables = Tables {
                game_config: std::sync::Arc::new(game_config),
                ..tables()
            };
            let mut game_state = game_state::GameState::new(&tables.game_config);
            let mut deal_rng = simmer::DefaultRng::seed_from_u64(7);
            game_state.reset_and_draw_tiles(&tables.game_config, &mut deal_rng);
            let field = field_of(&tables, &game_state, 3);
            // a leave of tiles unseen, none of them the mover's
            let rack = &game_state.players[0].rack;
            let tile = |&&tile: &&u8| tile != 0 && !rack.contains(&tile);
            let known = *game_state.bag.as_slice().iter().find(tile).unwrap();
            let mut leaves = infer::PackedLeaves::new();
            leaves.push(&[known], 1.0).unwrap();
            let made = inferred::Inferred {
                leaves: std::sync::Arc::new(leaves),
                racks: None,
            };
            let held = |which: usize| match which {
                0 => nobody(),
                1 => opponent::OpponentRack {
                    known: vec![known],
                    ..nobody()
                },
                2 => opponent::OpponentRack {
                    kept: vec![(vec![known], 1.0)],
                    ..nobody()
                },
                _ => opponent::OpponentRack {
                    inferred: Some((None, &made)),
                    ..nobody()
                },
            };
            let rows = |begun: usize, set: usize| {
                let mut sim = sim_holding(&tables, &game_state, held(begun), (Some(3), 7)).unwrap();
                add_all(&mut sim, &tables, &field.plays);
                assert_eq!(step(&mut sim, 4), 4);
                sim.set(&tables.game_config, None, Some(held(set))).unwrap();
                assert_eq!(step(&mut sim, 1) + step(&mut sim, 3), 4);
                (sim.engine.holders(), rows_of(&mut sim))
            };
            let told_of_nobody = rows(0, 0);
            for which in 1..=3 {
                let (begun, set) = (rows(which, 0), rows(0, which));
                if players == 1 {
                    assert_eq!(begun, told_of_nobody, "begun with {which}");
                    assert_eq!(set, told_of_nobody, "set to {which}");
                } else {
                    assert_eq!(set.0, [1], "{players} players, set to {which}");
                }
            }
        }
    }

    #[test]
    #[inline]
    fn a_paused_candidate_sits_out_with_its_rollouts_kept() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 2, ([7, 7], 3));
        let field = field_of(&tables, &game_state, 2);
        let mut sim = sim_of(&tables, &game_state, (None, 3));
        add_all(&mut sim, &tables, &field.plays);
        step(&mut sim, 4);
        let first = held(&mut sim, &tables, &field.plays[0].play);
        assert_eq!(sim.change(SimChange::Pause, &first), "running");
        step(&mut sim, 4);
        let counts = |sim: &mut TestSim<'_>| {
            (seen(sim).iter())
                .map(|c| c.objective.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(counts(&mut sim), [4.0, 8.0]);
        assert_eq!(sim.change(SimChange::Resume, &first), "paused");
        assert_eq!(sim.change(SimChange::Add, &first), "running");
        assert_eq!(seen(&mut sim).len(), 2);
        step(&mut sim, 2);
        let wins = seen(&mut sim).swap_remove(0).wins;
        assert_eq!(wins.len(), 10);
        assert!(
            wins.iter()
                .enumerate()
                .all(|(i, w)| w.is_nan() == (4..8).contains(&i))
        );
        assert_eq!(sim.change(SimChange::Pause, &first), "running");
        let second = held(&mut sim, &tables, &field.plays[1].play);
        assert_eq!(sim.change(SimChange::Pause, &second), "running");
        assert_eq!(step(&mut sim, 4), 0);
        let longest = seen(&mut sim).iter().map(|c| c.plies.len()).max().unwrap();
        assert_eq!(sim.listed_plies(), longest);
        assert!(longest > 2, "{longest} plies to the game's end");
    }

    #[test]
    #[inline]
    fn a_play_held_by_a_sim_scores_its_bonus_or_nothing_challenged_off() {
        let tables = tables();
        let (game_config, graphs, klv) = (&tables.game_config, &tables.tabled, &tables.klv);
        let game_state = near_the_end(game_config, 2, ([7, 7], 3));
        let field = field_of(&tables, &game_state, 1);
        let valued = &field.plays[0];
        let movegen::Play::Place { score, .. } = &valued.play else {
            unreachable!()
        };
        let mut sim = sim_of(&tables, &game_state, (Some(2), 1));
        let held = sim
            .held(game_config, graphs, klv, (&valued.play, 0, false))
            .unwrap();
        assert!(held.play == valued.play && !held.challenged_off);
        let with_bonus = sim
            .held(game_config, graphs, klv, (&valued.play, 5, false))
            .unwrap();
        let movegen::Play::Place { score: bonused, .. } = &with_bonus.play else {
            unreachable!()
        };
        assert_eq!(bonused.raw(), score.raw() + 5 * equity::SCALE);
        let off = sim
            .held(game_config, graphs, klv, (&valued.play, 0, true))
            .unwrap();
        let movegen::Play::Place { score: none, .. } = &off.play else {
            unreachable!()
        };
        assert_eq!(none.raw(), 0);
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let passed = sim
            .held(game_config, graphs, klv, (&pass, 0, false))
            .unwrap();
        assert!(off.challenged_off && off.static_equity == passed.static_equity);
        assert!(
            sim.held(game_config, graphs, klv, (&valued.play, 5, true))
                .is_err()
        );
    }

    #[test]
    #[inline]
    fn a_removed_candidate_forgets_its_rollouts() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 2, ([7, 7], 3));
        let field = field_of(&tables, &game_state, 2);
        let mut sim = sim_of(&tables, &game_state, (Some(2), 4));
        add_all(&mut sim, &tables, &field.plays);
        step(&mut sim, 4);
        let first = held(&mut sim, &tables, &field.plays[0].play);
        assert_eq!(sim.change(SimChange::Remove, &first), "running");
        assert_eq!(seen(&mut sim).len(), 1);
        assert_eq!(sim.change(SimChange::Remove, &first), "absent");
        assert_eq!(sim.change(SimChange::Add, &first), "absent");
        let later = seen(&mut sim).swap_remove(1);
        assert_eq!((later.first_iter, later.wins.len()), (5, 0));
        step(&mut sim, 2);
        let counts = (seen(&mut sim).iter())
            .map(|c| c.objective.0)
            .collect::<Vec<_>>();
        assert_eq!(counts, [6.0, 2.0]);
    }

    #[test]
    #[inline]
    fn a_step_prunes_the_candidates_behind_the_leader_as_its_pruning_says() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 4, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 3);
        let pruning = Pruning {
            every: std::num::NonZeroU64::new(4).unwrap(),
            z: 1.0,
            decided: 0.0,
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut pruned = sim_of(&tables, &game_state, (Some(2), 6));
        let mut kept = sim_of(&tables, &game_state, (Some(2), 6));
        for sim in [&mut pruned, &mut kept] {
            add_all(sim, &tables, &field.plays);
            let held = held(sim, &tables, &pass);
            sim.change(SimChange::Add, &held);
        }
        assert_eq!(step(&mut kept, 40), 40);
        step_by::<false>(&mut pruned, 40, move_picker::Prune::Every(&pruning), || {
            false
        });
        let (pruned, kept) = (seen(&mut pruned), seen(&mut kept));
        assert!(kept.iter().all(|c| c.state == "running"));
        assert_eq!(pruned[3].state, "pruned");
        let out = pruned.iter().filter(|c| c.state == "pruned").count();
        assert!(out < 4, "{out} pruned");
        for (p, k) in pruned.iter().zip(&kept) {
            let n = p.objective.0 as usize;
            assert_eq!(n % 4, 0);
            assert!(
                p.wins
                    .iter()
                    .zip(&k.wins)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    #[inline]
    fn a_pinned_candidate_is_never_pruned_until_unpinned() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 4, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 3);
        let pruning = Pruning {
            every: std::num::NonZeroU64::new(4).unwrap(),
            z: 1.0,
            decided: 0.0,
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut sim = sim_of(&tables, &game_state, (Some(2), 6));
        add_all(&mut sim, &tables, &field.plays);
        let held = held(&mut sim, &tables, &pass);
        assert_eq!(sim.change(SimChange::Pin, &held), "absent");
        assert!(seen(&mut sim)[3].pinned);
        let every = || move_picker::Prune::Every(&pruning);
        assert_eq!(step_by::<false>(&mut sim, 40, every(), || false), 40);
        let pinned = seen(&mut sim).swap_remove(3);
        assert_eq!((pinned.state, pinned.objective.0), ("running", 40.0));
        assert_eq!(sim.change(SimChange::Unpin, &held), "running");
        assert!(!seen(&mut sim)[3].pinned);
        step_by::<false>(&mut sim, 40, every(), || false);
        assert_eq!(seen(&mut sim)[3].state, "pruned");
        assert_eq!(sim.change(SimChange::Pin, &held), "pruned");
        let pinned = seen(&mut sim).swap_remove(3);
        assert!(pinned.state == "running" && pinned.pinned);
    }

    #[test]
    #[inline]
    fn a_candidate_less_another_counts_the_iterations_both_ran() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 3, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 3);
        let mut sim = sim_of(&tables, &game_state, (Some(2), 9));
        add_all(&mut sim, &tables, &field.plays[..2]);
        step(&mut sim, 6);
        add_all(&mut sim, &tables, &field.plays[2..]);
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
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 6, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 3);
        let other = &game_state.players[1 - game_state.turn as usize].rack;
        let known = &other[..2];
        let run = |opponent: opponent::OpponentRack<'_>| {
            let mut sim = sim_holding(&tables, &game_state, opponent, (Some(2), 5)).unwrap();
            add_all(&mut sim, &tables, &field.plays);
            step(&mut sim, 12);
            (seen(&mut sim).iter())
                .map(|c| (c.means.0, c.means.1))
                .collect::<Vec<_>>()
        };
        let none = run(nobody());
        let held = run(opponent::OpponentRack {
            known: known.to_vec(),
            kept: Vec::new(),
            inferred: None,
        });
        assert_ne!(held, none);
        let one = run(opponent::OpponentRack {
            known: Vec::new(),
            kept: vec![(known.to_vec(), 1.0)],
            inferred: None,
        });
        assert_eq!(one, held);
        let holding = run(opponent::OpponentRack {
            known: known.to_vec(),
            kept: vec![(other[..3].to_vec(), 2.0), (other[2..5].to_vec(), 1.0)],
            inferred: None,
        });
        assert_ne!(holding, held);
        let mut packed = infer::PackedLeaves::new();
        packed.push(known, 1.0).unwrap();
        let made = inferred::Inferred {
            leaves: std::sync::Arc::new(packed),
            racks: None,
        };
        let inferred = run(opponent::OpponentRack {
            known: Vec::new(),
            kept: Vec::new(),
            inferred: Some((None, &made)),
        });
        assert_eq!(inferred, held);
        let refused = |opponent: opponent::OpponentRack<'_>| {
            sim_holding(&tables, &game_state, opponent, (Some(2), 5)).is_err()
        };
        assert!(refused(opponent::OpponentRack {
            known: vec![1; 8],
            kept: Vec::new(),
            inferred: None,
        }));
        assert!(refused(opponent::OpponentRack {
            known: Vec::new(),
            kept: vec![(known.to_vec(), -1.0)],
            inferred: None,
        }));
        assert!(refused(opponent::OpponentRack {
            known: Vec::new(),
            kept: vec![(known.to_vec(), 0.0)],
            inferred: None,
        }));
        let none = inferred::Inferred {
            leaves: std::sync::Arc::new(infer::PackedLeaves::new()),
            racks: None,
        };
        assert!(refused(opponent::OpponentRack {
            known: Vec::new(),
            kept: vec![(known.to_vec(), 1.0)],
            inferred: Some((None, &none)),
        }));
    }

    #[test]
    #[inline]
    fn a_sims_opponents_pass_in_its_rollouts_where_it_says_so() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 7, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 2);
        for opponents_pass in [false, true] {
            let on = (&tables.tabled, 1);
            let rolled = (Some(2), opponents_pass, 3);
            let mut sim = sim_part(&tables, on, &game_state, nobody(), rolled, (0, 1)).unwrap();
            add_all(&mut sim, &tables, &field.plays);
            step(&mut sim, 6);
            for c in seen(&mut sim) {
                let (count, mean, variance) = c.plies[0];
                assert_eq!(count, 6.0);
                assert_eq!(mean == 0.0 && variance == 0.0, opponents_pass);
            }
        }
    }

    #[test]
    #[inline]
    fn a_sims_parts_roll_out_its_iterations_between_them() {
        let tables = tables();
        let game_state = near_the_end(&tables.game_config, 8, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 2);
        let stepped = |part: u64, parts: u64, max: u64| {
            let on = (&tables.tabled, 1);
            let rolled = (Some(2), false, 4);
            let mut sim =
                sim_part(&tables, on, &game_state, nobody(), rolled, (part, parts)).unwrap();
            add_all(&mut sim, &tables, &field.plays);
            step(&mut sim, max);
            seen(&mut sim)
        };
        let whole = stepped(0, 1, 9);
        let parts = [stepped(0, 3, 3), stepped(1, 3, 3), stepped(2, 3, 3)];
        for (at, c) in whole.iter().enumerate() {
            for (i, win) in c.wins.iter().enumerate() {
                let part = &parts[i % 3][at];
                assert_eq!(win.to_bits(), part.wins[i / 3].to_bits());
                assert_eq!(c.equities[i].to_bits(), part.equities[i / 3].to_bits());
            }
        }
        let on = (&tables.tabled, 1);
        assert!(
            sim_part(
                &tables,
                on,
                &game_state,
                nobody(),
                (Some(2), false, 4),
                (3, 3)
            )
            .is_err()
        );
    }

    #[test]
    #[inline]
    fn a_sims_plies_and_opponent_change_from_the_next_iteration_on() {
        let tables = tables();
        let game_config = &tables.game_config;
        let game_state = near_the_end(game_config, 9, ([7, 7], 9));
        let field = field_of(&tables, &game_state, 2);
        let other = &game_state.players[1 - game_state.turn as usize].rack;
        let mut changed = sim_of(&tables, &game_state, (Some(2), 2));
        add_all(&mut changed, &tables, &field.plays);
        step(&mut changed, 4);
        let before = (seen(&mut changed).into_iter())
            .map(|c| c.wins)
            .collect::<Vec<_>>();
        changed.set(game_config, Some(None), None).unwrap();
        assert!(changed.listed_plies() == 2);
        step(&mut changed, 4);
        assert!(changed.listed_plies() > 2);
        for (c, wins) in seen(&mut changed).iter().zip(&before) {
            assert_eq!(&c.wins[..4], &wins[..]);
            assert_eq!(c.objective.0, 8.0);
        }
        let known = &other[..2];
        let mut given = sim_of(&tables, &game_state, (None, 2));
        add_all(&mut given, &tables, &field.plays);
        given
            .set(
                game_config,
                None,
                Some(opponent::OpponentRack {
                    known: known.to_vec(),
                    kept: Vec::new(),
                    inferred: None,
                }),
            )
            .unwrap();
        step(&mut given, 4);
        let mut held = sim_holding(
            &tables,
            &game_state,
            opponent::OpponentRack {
                known: known.to_vec(),
                kept: Vec::new(),
                inferred: None,
            },
            (None, 2),
        )
        .unwrap();
        add_all(&mut held, &tables, &field.plays);
        step(&mut held, 4);
        assert_eq!(rows_of(&mut given), rows_of(&mut held));
        assert!(
            given
                .set(
                    game_config,
                    None,
                    Some(opponent::OpponentRack {
                        known: vec![1; 8],
                        kept: Vec::new(),
                        inferred: None,
                    }),
                )
                .is_err()
        );
    }
}
