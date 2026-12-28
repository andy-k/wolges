// Copyright (C) 2020-2027 Andy Kurnia.

use super::{
    bites, endgame, equity, error, game_config, game_state, infer, klv, kwg, movegen, play_scorer,
    win_pct, zone,
};
use crate::move_picker::{PositionalTerm, TermBuffers};
use endgame::Grow;
use play_scorer::Scores as _;
use rand::prelude::*;

// scores and leave values are millipoints; the sigmoid and its weightage are
// in whole points, so a spread passes through here before either reads it.
#[inline(always)]
pub fn spread_points(millipoints: i32) -> f64 {
    f64::from(millipoints) / f64::from(equity::SCALE)
}

#[inline(always)]
pub fn win_prob_unfinished(final_spread: i32, num_unseen_tiles: usize) -> f64 {
    // handwavily: assume spread of +/- (30 + num_unseen_tiles) should be 90%/10% (-Andy Kurnia)
    // (to adjust these, adjust the 30.0 and 0.9 consts below)
    let exp_width = -(30.0 + num_unseen_tiles as f64) / (1.0 / 0.9 - 1.0f64).ln();
    1.0 / (1.0 + (-spread_points(final_spread) / exp_width).exp())
}

// the per-candidate objective: the sim spread in points, plus the win
// probability times its weightage.
#[inline(always)]
pub fn sim_objective(sim_spread: i32, win_prob: f64, weightage: f64) -> f64 {
    spread_points(sim_spread) + win_prob * weightage
}

// n choose k, exact, or none where it passes a u128: each step's product split
// as a = q (i + 1) + r, so that only q (n - i), never more than the step's
// choice, can overflow (r (n - i) is below 2^30, and divides by i + 1 as the
// whole does)
#[inline(always)]
fn choose_checked(n: u16, k: u16) -> Option<u128> {
    let k = k.min(n.saturating_sub(k));
    let mut a = 1u128;
    for i in 0..u128::from(k) {
        let (q, r, left) = (a / (i + 1), a % (i + 1), u128::from(n) - i);
        a = q.checked_mul(left)?.checked_add(r * left / (i + 1))?;
    }
    Some(a)
}

// the natural log of n choose k, summed a factor at a time
fn ln_choose(n: u16, k: u16) -> f64 {
    let k = k.min(n.saturating_sub(k));
    (0..k)
        .map(|i| f64::from(n - i).ln() - f64::from(i + 1).ln())
        .sum()
}

// the ways to draw some tiles: exact where they fit a u128, else their natural
// log (a custom bag of hundreds of tiles, a rack of hundreds drawn)
#[derive(Clone)]
pub enum Ways {
    Exact(u128),
    Ln(f64),
}

impl Ways {
    #[inline(always)]
    fn ln(self) -> f64 {
        match self {
            Ways::Exact(ways) => (ways as f64).ln(),
            Ways::Ln(ln) => ln,
        }
    }

    // these ways times n choose k: exact while the product fits, else its log,
    // which never overflows (n is at most every tile a game has)
    #[inline(always)]
    fn times_choose(self, n: u16, k: u16) -> Self {
        if let Ways::Exact(ways) = self
            && let Some(product) = choose_checked(n, k).and_then(|c| ways.checked_mul(c))
        {
            return Ways::Exact(product);
        }
        Ways::Ln(self.ln() + ln_choose(n, k))
    }

    // x times these ways over all: in f64 as the exact ways always were where
    // both fit, else the exp of the logs' difference (at most 0, as no draw
    // has more ways than all, so it never overflows)
    #[inline(always)]
    fn of(self, x: f64, all: Ways) -> f64 {
        match (self.clone(), all.clone()) {
            (Ways::Exact(ways), Ways::Exact(all)) => x * (ways as f64) / (all as f64),
            _ => x * (self.ln() - all.ln()).exp(),
        }
    }

    // as a count, in f64 (past f64's range, infinite)
    pub fn count(self) -> f64 {
        match self {
            Ways::Exact(ways) => ways as f64,
            Ways::Ln(ln) => ln.exp(),
        }
    }
}

// what a draw's ways are kept as: a BigInt for a pre-endgame (exact, as its
// values are), Ways for the rest
pub(crate) trait DrawWays: Clone {
    fn times_choose(self, n: u8, k: u8) -> Self;
}

impl DrawWays for Ways {
    #[inline(always)]
    fn times_choose(self, n: u8, k: u8) -> Self {
        Ways::times_choose(self, u16::from(n), u16::from(k))
    }
}

// each draw of k tiles from tally (a count a letter, from letter at on), after
// the tiles in cur, with its ways (w times the ways of each letter's count),
// handed to f
pub(crate) fn each_draw_with<W: DrawWays>(
    tally: &[u8],
    k: u8,
    at: usize,
    cur: &mut Vec<u8>,
    w: W,
    f: &mut impl FnMut(&[u8], W),
) {
    if k == 0 {
        f(cur, w);
        return;
    }
    if at >= tally.len() {
        return;
    }
    // as few of this letter as the letters after it leave to draw: fewer reach
    // no draw, and their ways may not fit a u128
    let rest = tally[at + 1..].iter().map(|&n| u16::from(n)).sum::<u16>();
    let least = u16::from(k).saturating_sub(rest) as u8;
    for j in least..=k.min(tally[at]) {
        for _ in 0..j {
            cur.push(at as u8);
        }
        each_draw_with(
            tally,
            k - j,
            at + 1,
            cur,
            w.clone().times_choose(tally[at], j),
            f,
        );
        cur.truncate(cur.len() - j as usize);
    }
}

// a draw's value: the value of the rack a player holds once it drew these
// tiles to the leave it kept, that value less the mean, and, over every draw
// of as many tiles the bag allowed, each a multiset of tiles weighed by its
// ways to be drawn, the share of the ways worth less than the drawn rack and
// the share worth the same, the mean of the value, its standard deviation, the
// count of draws, and of their ways. Values are as the valuation gives them
pub struct DrawValue {
    pub value: f64,
    pub vs_average: f64,
    pub below: f64,
    pub equal: f64,
    pub mean: f64,
    pub deviation: f64,
    pub draws: u64,
    pub ways: Ways,
}

// each draw of k tiles from a tally, as the tally drawn (added to drawn from
// at on) and its ways, the product of each letter's choice; no draw is held.
// f says whether to go on, and the first error it gives stops the walk; given
// the draw it stopped after, the walk goes on from the next one. Whether every
// draw is given
fn each_draw_tally(
    tally: &[u8],
    k: u8,
    (at, after): (usize, Option<&[u8]>),
    drawn: &mut [u8],
    ways: Ways,
    f: &mut impl FnMut(&[u8], Ways) -> error::Returns<bool>,
) -> error::Returns<bool> {
    // held: the tiles of the letters from at on
    fn from(
        tally: &[u8],
        k: u8,
        (at, held, after): (usize, u16, Option<&[u8]>),
        drawn: &mut [u8],
        ways: Ways,
        f: &mut impl FnMut(&[u8], Ways) -> error::Returns<bool>,
    ) -> error::Returns<bool> {
        if k == 0 {
            return match after {
                Some(_) => Ok(true),
                None => f(drawn, ways),
            };
        }
        let Some(&most) = tally.get(at) else {
            return Ok(true);
        };
        // as few of this letter as the letters after it leave to draw (as
        // each_draw_with)
        let rest = held - u16::from(most);
        let least = u16::from(k).saturating_sub(rest) as u8;
        let first = after.map_or(least, |after| after[at]);
        for j in first..=k.min(most) {
            drawn[at] = j;
            let these = ways.clone().times_choose(u16::from(most), u16::from(j));
            let at = (at + 1, rest, after.filter(|_| j == first));
            if !from(tally, k - j, at, drawn, these, f)? {
                return Ok(false);
            }
        }
        drawn[at] = 0;
        Ok(true)
    }
    let held = tally.iter().skip(at).map(|&n| u16::from(n)).sum::<u16>();
    from(tally, k, (at, held, after), drawn, ways, f)
}

// every draw the bag allows a leave, prepared once and asked of many times:
// each draw's tally (a count a letter, one after another), its value, and its
// weight (its share of all the ways); the mean and the standard deviation of
// the value over them, and all the ways; with the rack and the draw prepare
// fills. Its buffers are kept for the next prepare, and only grown
pub struct DrawValueRoom {
    rack: Vec<u8>,
    draw: Vec<u8>,
    draws: Vec<u8>,
    values: Vec<f64>,
    weights: Vec<f64>,
    letters: usize,
    mean: f64,
    deviation: f64,
    ways: Option<Ways>, // none until a prepare ends
}

// how far a prepare of a DrawValueRoom is: the draws valued, all of them or
// not yet, and of those the ones added up; and the next draw's plays, where
// they are made in parts
pub struct Drawing {
    pub(crate) generating: movegen::GenPart,
    ways: u128, // of the draws valued
    drawn: bool,
    added: usize,
    mean: f64,
    square: f64,
}

impl Drawing {
    pub fn begin() -> Self {
        // as a sum of floats begins
        let none = std::iter::empty::<f64>().sum();
        Self {
            generating: movegen::GenPart::default(),
            ways: 0,
            drawn: false,
            added: 0,
            mean: none,
            square: none,
        }
    }
}

impl DrawValueRoom {
    // empty, as a static holds one
    #[inline]
    pub const fn empty() -> Self {
        Self {
            rack: Vec::new(),
            draw: Vec::new(),
            draws: Vec::new(),
            values: Vec::new(),
            weights: Vec::new(),
            letters: 0,
            mean: 0.0,
            deviation: 0.0,
            ways: None,
        }
    }

    // every draw of k tiles from bag to leave, each a tally (a count a
    // letter), taken as given (tallies of one alphabet), each rack (a tally,
    // the leave and a draw) valued by value_of; the room keeps them for of to
    // read, and the mean and the standard deviation over them
    pub fn prepare_by(
        &mut self,
        leave: &[u8],
        bag: &[u8],
        k: u8,
        mut value_of: impl FnMut(&[u8]) -> error::Returns<f64>,
    ) -> error::Returns<()> {
        let value_of = |rack: &[u8]| value_of(rack).map(Some);
        self.prepare_on((leave, bag, k), &mut Drawing::begin(), value_of, &|_| false)?;
        Ok(())
    }

    // prepare_by, going on from where drawing is until paused, given how many
    // draws are done, says to pause, or a rack has no value yet: whether it is
    // done
    pub fn prepare_on(
        &mut self,
        (leave, bag, k): (&[u8], &[u8], u8),
        drawing: &mut Drawing,
        mut value_of: impl FnMut(&[u8]) -> error::Returns<Option<f64>>,
        paused: &impl Fn(usize) -> bool,
    ) -> error::Returns<bool> {
        self.ways = None;
        let Self {
            rack,
            draw,
            draws,
            values,
            weights,
            ..
        } = self;
        // every draw's ways: where they fit a u128, each draw's do, and each
        // weight is its ways over their sum; past it, its share of all
        let unseen = bag.iter().map(|&n| u16::from(n)).sum::<u16>();
        let all = Ways::Exact(1).times_choose(unseen, u16::from(k));
        let first = !drawing.drawn && drawing.ways == 0 && drawing.added == 0;
        if first {
            draws.clear();
            values.clear();
            weights.clear();
        }
        if !drawing.drawn {
            rack.clear();
            rack.extend_from_slice(leave);
            let after = (!values.is_empty()).then(|| draws[draws.len() - bag.len()..].to_vec());
            draw.clear();
            draw.resize(bag.len(), 0);
            let all = all.clone();
            let ways = &mut drawing.ways;
            let done = each_draw_tally(
                bag,
                k,
                (0, after.as_deref()),
                draw,
                Ways::Exact(1),
                &mut |draw, w| {
                    for ((held, &kept), &drawn) in rack.iter_mut().zip(leave).zip(draw) {
                        *held = kept + drawn;
                    }
                    let Some(value) = value_of(rack)? else {
                        return Ok(false);
                    };
                    values.try_reserve(1)?;
                    draws.try_reserve(draw.len())?;
                    weights.try_reserve(1)?;
                    values.push(value);
                    draws.extend_from_slice(draw);
                    weights.push(match (w.clone(), all.clone()) {
                        // a draw's ways are part of all's, so their sum fits
                        // as all does
                        (Ways::Exact(w), Ways::Exact(_)) => {
                            *ways += w;
                            w as f64
                        }
                        _ => w.of(1.0, all.clone()),
                    });
                    Ok(!paused(values.len()))
                },
            )?;
            if !done {
                return Ok(false);
            }
            drawing.drawn = true;
        }
        let total = match all {
            Ways::Exact(_) => Some(drawing.ways as f64),
            _ => None,
        };
        while let (Some(&value), Some(weight)) =
            (values.get(drawing.added), weights.get_mut(drawing.added))
        {
            if let Some(total) = total {
                *weight /= total;
            }
            drawing.mean += *weight * value;
            drawing.square += *weight * value * value;
            drawing.added += 1;
            if paused(drawing.added) {
                return Ok(false);
            }
        }
        let (mean, square) = (drawing.mean, drawing.square);
        self.letters = bag.len();
        self.mean = mean;
        self.deviation = (square - mean * mean).max(0.0).sqrt();
        self.ways = Some(all);
        Ok(true)
    }

    // nothing prepared, its memory kept
    pub fn forget(&mut self) {
        self.ways = None;
        self.draws.clear();
        self.values.clear();
        self.weights.clear();
    }

    // the draws valued so far
    #[inline(always)]
    pub fn valued(&self) -> usize {
        self.values.len()
    }

    // the mean and the standard deviation of the value over every draw
    // prepared, and their ways; none before a prepare ends
    #[inline(always)]
    pub fn prepared(&self) -> Option<(f64, f64, Ways)> {
        Some((self.mean, self.deviation, self.ways.clone()?))
    }

    // the letters of a draw prepared: the tallies of takes
    #[inline(always)]
    pub fn letters(&self) -> usize {
        self.letters
    }

    // the value of drawing drawn (a tally, one of the draws prepared) and
    // where it stands among every draw prepared, read from the room alone
    pub fn of(&self, drawn: &[u8]) -> error::Returns<DrawValue> {
        let ways = self.ways.clone().ok_or("no draws prepared")?;
        let at = (drawn.len() == self.letters)
            .then(|| (self.draws.chunks_exact(self.letters.max(1))).position(|draw| draw == drawn))
            .flatten()
            .ok_or("drawn: no draw of the bag prepared")?;
        let value = self.values[at];
        let (mut below, mut equal) = (0.0, 0.0);
        for (&other, &weight) in self.values.iter().zip(&self.weights) {
            if other < value {
                below += weight;
            } else if other == value {
                equal += weight;
            }
        }
        Ok(DrawValue {
            value,
            vs_average: value - self.mean,
            below,
            equal,
            mean: self.mean,
            deviation: self.deviation,
            draws: self.values.len() as u64,
            ways,
        })
    }
}

// whether a play may empty the bag of a state: a placement of at least as many
// tiles as the bag holds, one or more
#[inline(always)]
pub fn may_empty(state: &game_state::GameState, play: &movegen::Play) -> bool {
    let bag = state.bag.len();
    bag > 0
        && matches!(play, movegen::Play::Place { word, .. }
            if word.iter().filter(|&&tile| tile != 0).count() >= bag)
}

// how many tiles a candidate, challenged off or not, draws, and those it puts
// back in the bag
#[inline(always)]
fn draw_of<'a>(
    game_config: &game_config::GameConfig,
    state: &game_state::GameState,
    (play, challenged_off): (&'a movegen::Play, bool),
) -> (u8, &'a [u8]) {
    let (used, put_back) = match play {
        _ if challenged_off => return (0, &[]),
        movegen::Play::Exchange { tiles } if tiles.is_empty() => return (0, &[]),
        movegen::Play::Exchange { tiles } => (tiles.len(), &tiles[..]),
        movegen::Play::Place { word, .. } => {
            (word.iter().filter(|&&tile| tile != 0).count(), &[][..])
        }
    };
    let held = state.current_player().rack.len().saturating_sub(used);
    let room = usize::from(game_config.rack_size()).saturating_sub(held);
    // at most a rack's worth, a u8
    (room.min(state.bag.len()) as u8, put_back)
}

// the next order of these tiles, from the sorted one on; false at the last,
// the tiles then sorted again
#[inline(always)]
fn next_order(tiles: &mut [u8]) -> bool {
    let Some(at) = tiles.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        tiles.reverse();
        return false;
    };
    let with = tiles.iter().rposition(|&tile| tile > tiles[at]).unwrap();
    tiles.swap(at, with);
    tiles[at + 1..].reverse();
    true
}

#[inline(always)]
fn copy_within(room: &endgame::Room, to: &mut movegen::Play, from: &movegen::Play) {
    if let Some(_copy) = room.take(endgame::play_bytes(from)) {
        to.clone_from(from);
    } else {
        *to = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
    }
}

#[inline(always)]
fn set_rack_tally_from_leave<S: play_scorer::Scores>(
    rack_tally: &mut [u8],
    rack: &[u8],
    play: &movegen::Play,
) {
    rack_tally.iter_mut().for_each(|m| *m = 0);
    rack.iter().for_each(|&tile| rack_tally[tile as usize] += 1);
    match &play {
        movegen::Play::Exchange { tiles } => {
            tiles
                .iter()
                .for_each(|&tile| rack_tally[tile as usize] -= 1);
        }
        movegen::Play::Place { word, .. } => {
            word.iter().for_each(|&tile| {
                if tile != 0 {
                    rack_tally[S::held_tile(tile) as usize] -= 1;
                }
            });
        }
    };
}

// a generator whose state can be copied, so each candidate's rollout draws
// what the shared generator would have drawn. chacha's generator is not Clone.
pub trait CopyState {
    fn copy_state(&self) -> Self;
}

impl CopyState for rand::rngs::ChaCha20Rng {
    #[inline(always)]
    fn copy_state(&self) -> Self {
        Self::deserialize_state(&self.serialize_state())
    }
}

impl CopyState for rand_xoshiro::Xoshiro256PlusPlus {
    #[inline(always)]
    fn copy_state(&self) -> Self {
        self.clone()
    }
}

// the other players' lexicon in a rollout, where it is not the mover's, and
// the move generator kept for it (Simmer::simulate_lean_knowing)
type Theirs<'v, 'g, N, M> = Option<(&'v movegen::Vocab<N>, &'g mut M)>;

// the lexicons an endgame search in a rollout plays by: the mover's, and the
// player and lexicon of the other where it is its own
type Searched<'v, N> = (&'v movegen::Vocab<N>, Option<(u8, &'v movegen::Vocab<N>)>);

// the generator a simmer draws with unless it is given another.
pub type DefaultRng = rand_xoshiro::Xoshiro256PlusPlus;

// a move a rollout played; through: the board's tiles it plays through, a tile
// a square of its word, 0 where it places one
#[derive(Clone, Eq, Hash, PartialEq)]
pub(crate) struct MovePlayed {
    pub(crate) play: movegen::Play,
    pub(crate) through: bites::Bites,
}

// a ply a rollout played after its candidate: the play's score, in
// millipoints, and how many tiles it placed (none for an exchange or a pass)
#[derive(Clone)]
pub struct PlyPlayed {
    pub score: i32,
    pub tiles: u8,
}

// the leaves a player may have kept, packed with their weights and shared (as
// an inference's are by every sim given them), so that a weighted draw is a
// binary search
#[derive(Clone)]
pub struct KeptLeaves {
    pub player: u8,
    pub leaves: std::sync::Arc<infer::PackedLeaves>,
    pub racks: Option<std::sync::Arc<infer::ExchangeRacks>>, // if it exchanged
}

impl KeptLeaves {
    // a leave of weight 0 is never dealt
    #[inline]
    pub fn listed(player: u8, kept_leaves: &[(Vec<u8>, f64)]) -> Self {
        let mut leaves = infer::PackedLeaves::new();
        for (leave, weight) in kept_leaves {
            if *weight > 0.0 {
                // an infinite weight would leave no total to draw against
                (leaves.push(leave, *weight)).expect("a kept leave's weight is finite");
            }
        }
        Self {
            player,
            leaves: std::sync::Arc::new(leaves),
            racks: None,
        }
    }
}

// num_sim_plies: the plies each rollout plays past its candidate (then on
// while the bag is empty). kept_leaves: the leaves the next player may have
// kept, with weights, one dealt to it first each iteration. packed: the leaves
// another player may have kept, shared not copied, each in place of any given
// before it for its player; one for the mover deals the mover's rack too, that
// leave first. opponents_pass: every player but the mover's passes on each of
// its turns in a rollout
pub struct SimChoices<'a> {
    pub num_sim_plies: usize,
    pub report_win_prob: bool,
    pub kept_leaves: &'a [(Vec<u8>, f64)],
    pub packed: &'a [KeptLeaves],
    pub opponents_pass: bool,
}

// how a simmer's rollouts play, for its life: positional, a term added to each
// move's equity besides its score and leave (none: those alone); and
// endgame_search, how a rollout's endgame is searched once its bag is empty
// (none: played out by the generator's moves); and emptying_search, how the
// player on turn picks its move while the bag holds at most a rack's worth of
// tiles (none: the best by equity); and exact_emptying, whether a candidate
// emptying the bag is valued over every rack the opponent can hold, each
// weighed by its chance, in place of a rack drawn each iteration
// (emptying_deals); and exact_split, the most tiles in the bag for every
// candidate to be valued so (0: never), over each order the bag can be drawn
// in too, unless an exchange can follow it with 2 tiles or more in the bag
pub struct RolloutPolicy {
    pub positional: Option<PositionalTerm>,
    pub endgame_search: Option<EndgameSearch>,
    pub emptying_search: Option<EmptyingSearch>,
    pub exact_emptying: bool,
    pub exact_split: usize,
}

// a candidate's value over every deal, a rack the opponent can hold, the tiles
// the candidate draws, and the order of the bag after it, each weighed by its
// chance: the means of what its rollouts give (sim_objective's, the spread in
// points, the chance to win, and the spread's parts in points and in leaves),
// and how many deals it was rolled out on and on how many of them the game
// ended lost or tied for the mover (the rest won), each counted once whatever
// its chance
pub struct ExactRow {
    pub objective: f64,
    pub equity: f64,
    pub win_rate: f64,
    pub points: f64,
    pub leaves: f64,
    pub deals: usize,
    pub lost: usize,
    pub tied: usize,
}

// a rollout's endgame searched once its bag is empty after its candidate, in
// place of the generator's moves played out: plies deep, the spread at the end
// the search finds counted; only where the bag at the decision held at most
// most_in_bag tiles, if given
#[derive(PartialEq)]
pub struct EndgameSearch {
    pub plies: std::num::NonZeroU8,
    pub most_in_bag: Option<usize>,
}

impl EndgameSearch {
    #[inline(always)]
    fn copied(&self) -> Self {
        Self {
            plies: self.plies,
            most_in_bag: self.most_in_bag,
        }
    }
}

// the move of the player on turn while the bag holds at most a rack's worth of
// tiles, in a rollout: of its best moves by equity, as many as moves, the one
// worth the most, a move emptying the bag by what follows it searched plies
// deep, any other by its equity (pick_by_emptying_search)
#[derive(PartialEq)]
pub struct EmptyingSearch {
    pub moves: std::num::NonZeroUsize,
    pub plies: std::num::NonZeroU8,
}

impl EmptyingSearch {
    #[inline(always)]
    fn copied(&self) -> Self {
        Self {
            moves: self.moves,
            plies: self.plies,
        }
    }
}

// what a simmer's rollouts search endgames with: the solver of each arm kept
// between searches apart from the tables it borrows, with those tables (by
// address), the default arm's on a simmer not LEAN_ONLY alone (DefaultSlot);
// the run letters of the graph it last searched on, where its tables hold
// none; and whether a search was refused memory since the simmer began within
// its limit
struct Searcher<M: movegen::Moves, const LEAN_ONLY: bool>
where
    endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
{
    kept: <endgame::Arm<LEAN_ONLY> as DefaultSlot<M>>::Slot,
    kept_lean: Vec<KeptFor<M, true>>, // as kept, one at most
    run_bits: Option<kwg::RunBits>,
    out_of_memory: bool,
    until: Option<(endgame::Clock, std::time::Duration)>,
    part: Option<endgame::SolvePart>, // where a limit stopped the search
    found: Vec<equity::Equity>,       // the values its searches found
    read: usize,                      // how many it has gone over again
    paused: bool,                     // whether it stopped, in a search or before a ply
    // while there is a time to stop at: each ply's move picked by the
    // generator, and its equity where it is the reply, to be given again
    picked: Vec<(movegen::Play, Option<equity::Equity>)>,
    making: movegen::GenPart,         // the generation it stopped in
    listed: Vec<movegen::ValuedMove>, // the plays whose search it stopped in
}

// a solver kept apart from the tables it was made for (by address)
type KeptFor<M, const LEAN: bool> = ([usize; 3], endgame::KeptSolver<kwg::Node24, M, LEAN>);

// where a simmer keeps the default arm's solver, by whether it is LEAN_ONLY
// (endgame::Arm<LEAN_ONLY>): a slot, or none on a simmer that runs the lean
// arm alone (the wasm's), so that it holds none of that arm's solver; a search
// of the default arm there makes its own, as a first search does
pub trait DefaultSlot<M: movegen::Moves> {
    type Slot: Default;

    fn slot(slot: &mut Self::Slot) -> Option<&mut Vec<KeptFor<M, false>>>;
}

impl<M: movegen::Moves> DefaultSlot<M> for endgame::Arm<false> {
    type Slot = Vec<KeptFor<M, false>>;

    #[inline(always)]
    fn slot(slot: &mut Self::Slot) -> Option<&mut Vec<KeptFor<M, false>>> {
        Some(slot)
    }
}

impl<M: movegen::Moves> DefaultSlot<M> for endgame::Arm<true> {
    type Slot = ();

    #[inline(always)]
    fn slot(_: &mut ()) -> Option<&mut Vec<KeptFor<M, false>>> {
        None
    }
}

// the searcher's kept solver of an arm (endgame::Arm), if it keeps one
trait KeptSolverOf<M: movegen::Moves, const LEAN: bool>: endgame::ArmPool {
    fn kept<const LEAN_ONLY: bool>(
        searcher: &mut Searcher<M, LEAN_ONLY>,
    ) -> Option<&mut Vec<KeptFor<M, LEAN>>>
    where
        endgame::Arm<LEAN>: endgame::ArmPool,
        endgame::Arm<LEAN_ONLY>: DefaultSlot<M>;
}

impl<M: movegen::Moves> KeptSolverOf<M, false> for endgame::Arm<false> {
    #[inline(always)]
    fn kept<const LEAN_ONLY: bool>(
        searcher: &mut Searcher<M, LEAN_ONLY>,
    ) -> Option<&mut Vec<KeptFor<M, false>>>
    where
        endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
    {
        <endgame::Arm<LEAN_ONLY> as DefaultSlot<M>>::slot(&mut searcher.kept)
    }
}

impl<M: movegen::Moves> KeptSolverOf<M, true> for endgame::Arm<true> {
    #[inline(always)]
    fn kept<const LEAN_ONLY: bool>(
        searcher: &mut Searcher<M, LEAN_ONLY>,
    ) -> Option<&mut Vec<KeptFor<M, true>>>
    where
        endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
    {
        Some(&mut searcher.kept_lean)
    }
}

// the best of a generation, which finds a pass at the least: none found, it
// had no room
#[inline(always)]
fn best_of<M: movegen::Moves>(move_generator: &M) -> error::Returns<&movegen::ValuedMove> {
    (move_generator.plays().first()).ok_or_else(|| endgame::Refused.into())
}

impl<M: movegen::Moves, const LEAN_ONLY: bool> Searcher<M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
{
    // f's answer on the solver kept for these tables, or one made for them,
    // its table emptied first; the solver kept again after, where the searcher
    // keeps one of its arm
    #[inline(always)]
    fn with_solver<'a, const LEAN: bool, N: kwg::Node, T>(
        &mut self,
        (game_config, graphs): (&'a game_config::GameConfig, &'a movegen::Vocab<N>),
        stopped: Option<[u16; 2]>,
        f: impl FnOnce(&mut endgame::EndgameSolver<'a, N, kwg::Node24, LEAN, M>) -> T,
    ) -> error::Returns<T>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        let words = graphs.words();
        let run_letters = match graphs.rack_lengths() {
            Some(rack_lengths) => rack_lengths.run_letters().of(words)?,
            None => {
                let bits = match self.run_bits.take() {
                    Some(bits) if bits.of(words).is_ok() => bits,
                    _ => words.run_bits_if(|_| true),
                };
                let run_letters = bits.of(words)?;
                self.run_bits = Some(bits);
                run_letters
            }
        };
        let made_for = [
            std::ptr::from_ref(game_config).addr(),
            std::ptr::from_ref(words).addr(),
            graphs.tables_addr(),
        ];
        let kept = match endgame::Arm::<LEAN>::kept(self) {
            // with room to keep it again
            Some(kept) => {
                kept.try_reserve_exact(1).map_err(|_| endgame::Refused)?;
                kept.pop()
            }
            None => None,
        };
        let mut solver: endgame::EndgameSolver<'a, N, kwg::Node24, LEAN, M> = match (kept, stopped)
        {
            (Some((was_for, kept)), Some(scoreless)) if was_for == made_for => {
                endgame::EndgameSolver::with_kept_stopped(
                    game_config,
                    graphs,
                    run_letters,
                    kept,
                    scoreless,
                )?
            }
            (_, Some(_)) => return Err("a stopped search lost its solver".into()),
            (Some((was_for, kept)), None) if was_for == made_for => {
                endgame::EndgameSolver::with_kept(game_config, graphs, run_letters, kept)?
            }
            _ => endgame::EndgameSolver::with_generator(
                game_config,
                graphs,
                run_letters,
                M::new_within(game_config, None).ok_or(endgame::Refused)?,
            )?,
        };
        if stopped.is_none() {
            solver.renew_for_another_solve(None);
        }
        let answer = f(&mut solver);
        if let Some(kept) = endgame::Arm::<LEAN>::kept(self) {
            kept.push((made_for, solver.into_kept()));
        }
        Ok(answer)
    }

    // nothing is kept of the rollout before
    fn begin_rollout(&mut self) {
        self.found.clear();
        self.picked.clear();
        self.making.let_go();
        self.listed.clear();
    }

    // the generator's best on these lanes (none: every lane), of no less than
    // floor, if given. By the lean arm of a game whose racks may take long, it
    // stops where until says so (paused, and false), and goes on in the
    // rollout gone over again
    #[inline(always)]
    fn generate<const LEAN: bool, N: kwg::Node, L: kwg::Node>(
        &mut self,
        move_generator: &mut M,
        params: &movegen::GenMovesParams<'_, N, L>,
        (lanes, floor): (Option<(u128, u128)>, Option<equity::Equity>),
    ) -> error::Returns<bool> {
        if LEAN
            && let Some((clock, until)) = self.until
            && (M::infers_by_rack()
                || matches!(
                    params.board_snapshot.game_config.game_rules(),
                    game_config::GameRules::Jumbled
                ))
        {
            let from = (
                lanes.unwrap_or((!0, !0)),
                floor.unwrap_or(equity::Equity::NEG_INFINITY),
            );
            let late = || clock() >= until;
            self.paused = !move_generator.gen_best_part(params, from, (&mut self.making, &late))?;
            return Ok(!self.paused);
        }
        match floor {
            Some(floor) => move_generator.gen_best_from::<LEAN, _, _>(
                params,
                lanes.unwrap_or((!0, !0)),
                floor,
            )?,
            None => move_generator.gen_best::<LEAN, _, _>(params, lanes)?,
        }
        Ok(true)
    }

    // the value to the player numbered player, to move, of the endgame of this
    // board and these racks after so many passes and scoreless turns, searched
    // plies deep within the memory: their points less the other's from here to
    // the game's end, as the search finds them. Searched till until (in parts,
    // each part's search going on where the last stopped), none where it stops
    // it (paused); a rollout gone over again has its searches' values given in
    // the order they were found; refused as paused if the pause is raised
    fn value<const LEAN: bool, N: kwg::Node>(
        &mut self,
        (game_config, graphs, memory, pause): (
            &game_config::GameConfig,
            &movegen::Vocab<N>,
            Option<endgame::MemoryLimit>,
            Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
        ),
        (board_tiles, racks, player, [passes, zeros]): (&[u8], [&[u8]; 2], u8, [u16; 2]),
        (plies, their): (std::num::NonZeroU8, Option<(u8, &movegen::Vocab<N>)>),
    ) -> error::Returns<Option<equity::Equity>>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        if let Some(&value) = self.found.get(self.read) {
            self.read += 1;
            return Ok(Some(value));
        }
        let solved = match self.until {
            None if self.part.is_none() => {
                self.with_solver::<LEAN, N, _>((game_config, graphs), None, |solver| {
                    solver.set_their_words(their);
                    solver.init_after_scoreless_turns(board_tiles, racks, passes, zeros);
                    solver
                        .solve_within_to_depth(
                            player,
                            plies,
                            &endgame::Limits {
                                time: None,
                                states: None,
                                memory,
                                clock: None,
                                stop: None,
                            },
                            &mut None,
                        )
                        .map(Some)
                })??
            }
            until => {
                let mut part = self.part.take();
                let stopped = part.is_some().then_some([passes, zeros]);
                let limits = endgame::Limits {
                    time: until.map(|(clock, until)| until.saturating_sub(clock())),
                    states: None,
                    memory,
                    clock: until.map(|(clock, _)| clock),
                    stop: pause.cloned(),
                };
                let solved =
                    self.with_solver::<LEAN, N, _>((game_config, graphs), stopped, |solver| {
                        solver.set_their_words(their);
                        if stopped.is_none() {
                            solver.init_after_scoreless_turns(board_tiles, racks, passes, zeros);
                        }
                        solver.solve_to_depth_in_parts(player, plies, &limits, &mut part)
                    })??;
                self.part = part;
                solved
            }
        };
        if pause.is_some_and(|pause| pause.load(std::sync::atomic::Ordering::Relaxed)) {
            self.part = None;
            return Err(paused());
        }
        let Some(solved) = solved else {
            self.paused = true;
            return Ok(None);
        };
        self.out_of_memory |= solved.out_of_memory;
        let value = match solved.value {
            Some(value) => value,
            None if solved.out_of_memory => equity::Equity::ZERO,
            None => return Err("an endgame search in a rollout found no value".into()),
        };
        self.found.push(value);
        self.read += 1;
        Ok(Some(value))
    }
}

// a sim's search stopped by its pause
#[inline(never)]
pub(crate) fn paused() -> error::BoxAnyError {
    error::new("paused".into()).into()
}

// whether an error is a sim's search stopped by its pause
#[inline]
pub(crate) fn is_paused(e: &error::BoxAnyError) -> bool {
    e.to_string() == "paused"
}

pub(crate) trait RolloutTerm {
    const ANY: bool;

    fn add_to_plays(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        plays: &mut [movegen::ValuedMove],
        buffers: TermBuffers<'_>,
    ) -> error::Returns<()>;

    fn value_of(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        reach: &mut Vec<u8>,
    ) -> i64;
}

impl RolloutTerm for () {
    const ANY: bool = false;

    #[inline(always)]
    fn add_to_plays(
        &self,
        _: &game_config::GameConfig,
        _: &[u8],
        _: &mut [movegen::ValuedMove],
        _: TermBuffers<'_>,
    ) -> error::Returns<()> {
        Ok(())
    }

    #[inline(always)]
    fn value_of(&self, _: &game_config::GameConfig, _: &[u8], _: &mut Vec<u8>) -> i64 {
        0
    }
}

impl RolloutTerm for PositionalTerm {
    const ANY: bool = true;

    #[inline(always)]
    fn add_to_plays(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        plays: &mut [movegen::ValuedMove],
        buffers: TermBuffers<'_>,
    ) -> error::Returns<()> {
        PositionalTerm::add_to_plays(self, game_config, board_tiles, plays, buffers)
    }

    #[inline(always)]
    fn value_of(
        &self,
        game_config: &game_config::GameConfig,
        board_tiles: &[u8],
        reach: &mut Vec<u8>,
    ) -> i64 {
        PositionalTerm::value_of(self, game_config, board_tiles, reach)
    }
}

// Simmer can only be reused for the same game_config and kwg.
// (Refer to note at KurniaMoveGenerator.)
// This is not enforced.
// One LEAN_ONLY (the wasm's, which simulates by the lean arm alone) keeps no
// solver of the default arm's endgame searches (DefaultSlot).
pub struct Simmer<
    R = DefaultRng,
    M: movegen::Moves = movegen::KurniaMoveGenerator,
    const LEAN_ONLY: bool = false,
> where
    endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
{
    initial_game_state: game_state::GameState,
    pub initial_score_spread: i32,
    num_sim_plies: usize,
    num_tiles_that_matter: usize,
    win_prob_weightage: f64,
    wants_win_prob: bool,
    opponents_pass: bool,      // the other players pass in rollouts
    scoreless_end_start: bool, // scoreless turns end a game on the start board
    scoreless_end_tiled: bool, // zeros end one on a board with a tile
    opening: bool,             // the start board is empty
    idle_most: usize,          // scoreless replies in a row, if none ends it

    game_state: game_state::GameState,
    last_seen_leave_values: Box<[i32]>,
    final_scores: Box<[i32]>,
    plies_played: Vec<PlyPlayed>, // the last rollout's, after its candidate
    keeps_moves: bool,
    // with keeps_moves: the move of each of plies_played, with every tile of
    // its word, and the rack the first was played from
    moves_played: Vec<MovePlayed>,
    reply_rack: Vec<u8>,
    reply_equity: Option<equity::Equity>, // last rollout's ply-1 reply's value
    #[cfg(not(target_family = "wasm"))]
    preempty: Option<crate::move_filter::GenMoves<'static>>,
    positional: Option<PositionalTerm>,
    positional_most: i64,
    positional_buffers: (Vec<u8>, Vec<u8>),
    endgame_search: Option<EndgameSearch>,
    emptying_search: Option<EmptyingSearch>,
    exact_emptying: bool,
    exact_split: usize,
    exact_part: Option<(ExactRow, usize)>, // a paused valuation, its next deal
    // each play, whether challenged off, and its row, none where no deal lists
    // it
    exact_rows: Vec<(movegen::Play, bool, Option<std::sync::Arc<ExactRow>>)>,
    deals: DealList, // the last emptying_deals, and its room
    endgame_plies: Option<std::num::NonZeroU8>, // the decision's search plies
    searcher: Searcher<M, LEAN_ONLY>,
    search_scratch: (Vec<u8>, Vec<u8>), // a board and a rack after a move
    unseen: Vec<u8>,                    // the tiles a search draws from

    move_generator: M,
    start_board: movegen::BoardState, // the generator's state on that board
    rack_tally: Box<[u8]>,

    kept: Vec<KeptLeaves>, // a player's each, the mover's if it is dealt

    lane_bests: Vec<(movegen::ValuedMove, bool, i8)>, // each lane's best reply
    lane_rows_taken: u128,                            // lanes of those replies
    lane_cols_taken: u128,
    lanes_exhausted: bool, // whether the lanes left hold no play
    // where a game infers by rack: the most a play on each lane left is worth,
    // by row, then by column, and the place in lane_bests of the play no play
    // there is better than, if one is; the best exchange seen and its tiles;
    // and the reply on the start board
    lane_mosts: Vec<(i32, usize)>,
    best_exchange: Option<(i32, usize)>,
    start_reply: Option<movegen::ValuedMove>,

    census: std::sync::Arc<SharedCensus>, // the preparation's, its clones' too
    census_taken: Option<TakenCensus>,    // this simmer's, once taken
    spare_census: Option<TakenCensus>,    // one no other holds, for the next
    census_tiles: (Vec<u8>, Vec<u8>),     // tiles off the board, and the pool
    room: endgame::Room,                  // the request's limit, for its lists
    pause: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,

    rng: R,
}

// what emptying_deals lists, kept for the next list: each rack, a count a
// letter (letters to a rack, in one row), with its chance; and the room it
// lists them in: the tiles unseen, those left after a kept leave, the leave
// held, a draw, and each deal found (in found and found_chances) before deals
// of the same rack are summed, in the order of order. Then what list_draws
// lists for one rack: in one row, the tiles the candidate draws and those the
// bag holds after it, with the draw's chance and the orders of the latter; and
// the bag's order after a candidate that puts tiles back (else empty)
struct DealList {
    letters: usize,
    racks: Vec<u8>,
    chances: Vec<f64>,
    pool: Vec<u8>,
    left: Vec<u8>,
    held: Vec<u8>,
    drawn: Vec<u8>,
    found: Vec<u8>,
    found_chances: Vec<f64>,
    order: Vec<usize>,
    draws: Vec<u8>,
    draw_ways: Vec<(f64, usize)>,
    put_back: Vec<u8>,
}

impl DealList {
    // the DealList holding nothing
    fn empty() -> Self {
        Self {
            letters: 0,
            racks: Vec::new(),
            chances: Vec::new(),
            pool: Vec::new(),
            left: Vec::new(),
            held: Vec::new(),
            drawn: Vec::new(),
            found: Vec::new(),
            found_chances: Vec::new(),
            order: Vec::new(),
            draws: Vec::new(),
            draw_ways: Vec::new(),
            put_back: Vec::new(),
        }
    }
}

// the most tiles off the start board, blanks aside, a census is taken over
const CENSUS_MAX_POOL: usize = 32;

// the rollouts of a preparation that run before its census is taken: the
// census pays for itself only over more than about as many
const CENSUS_AFTER: u64 = 1024;

// a preparation's census (take_census), shared by the simmer and its clones,
// and the rollouts they have run of it while it is not taken; each keeps its
// own hold of it once it has it, so the lock is taken only to find it
#[derive(Default)]
struct SharedCensus {
    rollouts: std::sync::atomic::AtomicU64,
    taken: std::sync::Mutex<Option<TakenCensus>>,
}

// a taken census, or none where the start board has none
type TakenCensus = std::sync::Arc<Option<movegen::LaneCensus>>;

impl Simmer {
    // The other methods must be called with the same game_config.
    pub fn new(
        game_config: &game_config::GameConfig,
        policy: RolloutPolicy,
    ) -> error::Returns<Self> {
        Ok(Self::with_rng(
            game_config,
            DefaultRng::try_from_rng(&mut rand::rngs::SysRng)?,
            policy,
        ))
    }
}

impl<R: rand::Rng + SeedableRng + CopyState> Simmer<R> {
    pub fn with_rng(game_config: &game_config::GameConfig, rng: R, policy: RolloutPolicy) -> Self {
        let move_generator = movegen::KurniaMoveGenerator::new(game_config);
        Self::with_rng_and_generator(game_config, rng, move_generator, policy)
    }
}

impl<M: movegen::Moves, const LEAN_ONLY: bool> Simmer<DefaultRng, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
{
    // as new, generating by the caller's move generator (the wasm's, in u32)
    pub fn with_generator(
        game_config: &game_config::GameConfig,
        move_generator: M,
        policy: RolloutPolicy,
    ) -> error::Returns<Self> {
        Ok(Self::with_rng_and_generator(
            game_config,
            DefaultRng::try_from_rng(&mut rand::rngs::SysRng)?,
            move_generator,
            policy,
        ))
    }
}

impl<R: rand::Rng + SeedableRng + CopyState, M: movegen::Moves, const LEAN_ONLY: bool>
    Simmer<R, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: DefaultSlot<M>,
{
    pub fn with_rng_and_generator(
        game_config: &game_config::GameConfig,
        rng: R,
        move_generator: M,
        policy: RolloutPolicy,
    ) -> Self {
        let RolloutPolicy {
            positional,
            endgame_search,
            emptying_search,
            exact_emptying,
            exact_split,
        } = policy;
        Self {
            initial_game_state: game_state::GameState::new(game_config),
            initial_score_spread: 0,
            num_sim_plies: 0,
            num_tiles_that_matter: 0,
            win_prob_weightage: 0.0,
            wants_win_prob: false,
            opponents_pass: false,
            scoreless_end_start: false,
            scoreless_end_tiled: false,
            opening: false,
            idle_most: 0,

            game_state: game_state::GameState::new(game_config),
            last_seen_leave_values: vec![0i32; game_config.num_players() as usize]
                .into_boxed_slice(),
            final_scores: vec![0; game_config.num_players() as usize].into_boxed_slice(),
            plies_played: Vec::new(),
            keeps_moves: false,
            moves_played: Vec::new(),
            reply_rack: Vec::new(),
            reply_equity: None,
            #[cfg(not(target_family = "wasm"))]
            preempty: None,
            positional,
            positional_most: 0,
            positional_buffers: (Vec::new(), Vec::new()),
            endgame_search,
            emptying_search,
            exact_emptying,
            exact_split,
            exact_rows: Vec::new(),
            deals: DealList::empty(),
            endgame_plies: None,
            searcher: Searcher {
                kept: Default::default(),
                kept_lean: Vec::new(),
                run_bits: None,
                out_of_memory: false,
                until: None,
                part: None,
                found: Vec::new(),
                read: 0,
                paused: false,
                picked: Vec::new(),
                making: movegen::GenPart::default(),
                listed: Vec::new(),
            },
            exact_part: None,
            search_scratch: (Vec::new(), Vec::new()),
            unseen: Vec::new(),

            move_generator,
            start_board: movegen::BoardState::default(),
            rack_tally: vec![0u8; game_config.alphabet().len() as usize].into_boxed_slice(),

            kept: Vec::new(),

            lane_bests: Vec::new(),
            lane_rows_taken: 0,
            lane_cols_taken: 0,
            lanes_exhausted: false,
            lane_mosts: if M::infers_by_rack() {
                let dim = game_config.board_layout().dim();
                vec![(i32::MAX, usize::MAX); dim.rows as usize + dim.cols as usize]
            } else {
                Vec::new()
            },
            best_exchange: None,
            start_reply: None,

            census: Default::default(),
            census_taken: None,
            spare_census: None,
            census_tiles: (Vec::new(), Vec::new()),
            room: endgame::Room::of(None),
            pause: None,

            rng,
        }
    }

    #[inline(always)]
    pub fn begin_within(
        &mut self,
        memory: Option<endgame::MemoryLimit>,
        pause: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) {
        self.room = endgame::Room::of(memory.clone());
        self.pause = pause;
        self.move_generator.begin_within(memory);
        self.searcher.out_of_memory = false;
    }

    #[inline(always)]
    pub fn out_of_memory(&self) -> bool {
        self.room.refused() || self.move_generator.out_of_memory() || self.searcher.out_of_memory
    }

    // the rollouts' searches (endgame_search, emptying_search) from here on
    // stopped once clock reads until, if given, and value_every_deal between
    // its deals: a rollout one stops is paused, its results not to be read,
    // and the next rollout (or value_every_deal) asked of the simmer must be
    // the same, the simmer as it left it, to go on with it as if it was never
    // stopped, unless drop_paused lets it go. A rollout is stopped between its
    // plies too, each one the generator picked given again
    #[inline(always)]
    pub fn search_until(&mut self, until: Option<(endgame::Clock, std::time::Duration)>) {
        self.searcher.until = until;
    }

    // whether the last rollout is paused (search_until)
    #[inline(always)]
    pub fn paused(&self) -> bool {
        self.searcher.paused
    }

    // a paused rollout let go: the next starts afresh
    #[inline(always)]
    pub fn drop_paused(&mut self) {
        let searcher = &mut self.searcher;
        searcher.paused = false;
        searcher.part = None;
        searcher.found.clear();
        searcher.read = 0;
        self.exact_part = None;
    }

    #[inline(always)]
    pub fn reseed(&mut self, seed: u64) {
        self.rng = R::seed_from_u64(seed);
    }

    // reseeded with this generator
    #[inline(always)]
    pub(crate) fn reseed_rng(&mut self, rng: R) {
        self.rng = rng;
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn set_preempty(&mut self, filter: Option<&crate::move_filter::GenMoves<'_>>) {
        self.preempty = filter.map(crate::move_filter::GenMoves::owned);
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn preempty_enabled(&self) -> bool {
        self.preempty.is_some()
    }

    // before the rollouts walk a graph other than the one they last walked
    #[inline(always)]
    pub fn reset_for_another_kwg(&mut self) {
        self.move_generator.reset_for_another_kwg();
        self.searcher.kept = Default::default();
        self.searcher.kept_lean = Vec::new();
        self.searcher.run_bits = None;
    }

    // the clone's generator starts fixed: reseed it before it draws.
    #[inline(always)]
    pub fn prepared_clone(&self, game_config: &game_config::GameConfig) -> error::Returns<Self> {
        // its policy is this one's, which prepare_as copies
        let mut clone = Self::with_rng_and_generator(
            game_config,
            R::seed_from_u64(0),
            M::new_within(game_config, None).ok_or(endgame::Refused)?,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        );
        clone.prepare_as(game_config, self)?;
        Ok(clone)
    }

    // as prepared_clone, in place: this simmer prepared as the other is, its
    // generator and its buffers kept (reseed it before it draws)
    #[inline]
    pub fn prepare_as(
        &mut self,
        game_config: &game_config::GameConfig,
        other: &Self,
    ) -> error::Returns<()> {
        self.rng = R::seed_from_u64(0);
        #[cfg(not(target_family = "wasm"))]
        self.set_preempty(other.preempty.as_ref());
        self.positional = other.positional.as_ref().map(PositionalTerm::copied);
        self.endgame_search = other.endgame_search.as_ref().map(EndgameSearch::copied);
        self.emptying_search = other.emptying_search.as_ref().map(EmptyingSearch::copied);
        self.prepare_sharing(
            game_config,
            &other.initial_game_state,
            &SimChoices {
                num_sim_plies: other.num_sim_plies,
                report_win_prob: other.wants_win_prob,
                kept_leaves: &[],
                packed: &other.kept,
                opponents_pass: other.opponents_pass,
            },
            Some(&other.census),
        )?;
        self.rng = R::seed_from_u64(0);
        // one census a preparation, whichever of its clones takes it
        self.census = other.census.clone();
        self.census_taken.clone_from(&other.census_taken);
        // and the plays the other valued over every deal, shared
        self.exact_emptying = other.exact_emptying;
        self.exact_split = other.exact_split;
        self.exact_rows.clone_from(&other.exact_rows);
        self.keeps_moves = other.keeps_moves;
        Ok(())
    }

    #[inline(always)]
    pub fn kept_leaves(&self) -> &[KeptLeaves] {
        &self.kept
    }

    // lets go of the leaves kept for each player, so that whoever shares them
    // holds them alone; the next prepare keeps a player's again
    #[inline(always)]
    pub fn release_kept(&mut self) {
        self.kept.clear();
    }

    #[inline(always)]
    pub fn opponents_pass(&self) -> bool {
        self.opponents_pass
    }

    // in place of any kept for its player before
    #[inline]
    fn keep(&mut self, kept: KeptLeaves) {
        self.kept.retain(|other| other.player != kept.player);
        if kept.leaves.total() > 0.0 {
            self.kept.push(kept);
            self.kept.sort_unstable_by_key(|kept| kept.player);
        }
    }

    #[inline(always)]
    pub fn prepare(
        &mut self,
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        choices: &SimChoices<'_>,
    ) -> error::Returns<()> {
        self.prepare_sharing(game_config, game_state, choices, None)
    }

    // as prepare; a census held elsewhere is let go of for shared, the one
    // this preparation is to share, if given, or else for a new one
    #[inline(always)]
    fn prepare_sharing(
        &mut self,
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        choices: &SimChoices<'_>,
        shared: Option<&std::sync::Arc<SharedCensus>>,
    ) -> error::Returns<()> {
        let players = u8::try_from(game_state.players.len())?;
        if game_state.turn >= players || usize::from(players) != self.final_scores.len() {
            crate::return_error!("invalid simulation players or turn".to_string());
        }
        self.positional_most = (self.positional.as_ref()).map_or(0, |term| term.most(game_config));
        self.exact_rows.clear();
        self.kept.clear();
        let next_player = (game_state.turn + 1) % players;
        if !choices.kept_leaves.is_empty() && next_player != game_state.turn {
            self.keep(KeptLeaves::listed(next_player, choices.kept_leaves));
        }
        self.initial_game_state.clone_from(game_state);
        self.game_state.clone_from(game_state);
        let best_opponent = (game_state.players.iter().enumerate())
            .filter(|&(i, _)| i != usize::from(game_state.turn))
            .map(|(_, player)| player.score.raw())
            .max()
            .unwrap_or(0);
        self.initial_score_spread = (game_state.current_player().score.raw())
            .checked_sub(best_opponent)
            .ok_or("score overflow")?;
        self.wants_win_prob = choices.report_win_prob;
        self.weigh_num_sim_plies(game_config, choices.num_sim_plies);
        for kept in choices.packed {
            self.keep(kept.clone());
        }
        self.opponents_pass = choices.opponents_pass;
        let searching = self.endgame_search.is_some() || self.emptying_search.is_some();
        if searching && (players != 2 || choices.opponents_pass) {
            return Err("an endgame search in a rollout takes two players, both moving".into());
        }
        self.endgame_plies = (self.endgame_search.as_ref())
            .filter(|search| (search.most_in_bag).is_none_or(|most| game_state.bag.len() <= most))
            .map(|search| search.plies);
        let zeros_end = game_config.num_zeros_to_end() != 0;
        self.scoreless_end_tiled = zeros_end;
        self.opening = game_state.board_tiles.iter().all(|&tile| tile == 0);
        self.scoreless_end_start = game_config.num_passes_to_end() != 0
            || (zeros_end && (game_config.zeros_can_end_empty_board() || !self.opening));
        // the last preparation's census, kept for the next once no clone holds
        // it; a census held elsewhere is left to it
        let shared_taken = match std::sync::Arc::get_mut(&mut self.census) {
            Some(shared) => {
                *shared.rollouts.get_mut() = 0;
                (shared.taken.get_mut())
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            }
            None => {
                self.census = shared.cloned().unwrap_or_default();
                None
            }
        };
        self.census_taken = None;
        if let Some(mut taken) = shared_taken
            && std::sync::Arc::get_mut(&mut taken).is_some()
        {
            self.spare_census = Some(taken);
        }
        Ok(())
    }

    // the start board's census over its tiles off it but the blanks, taken
    // once a preparation by the default arm's rollout that comes after
    // CENSUS_AFTER of them (of this simmer or of any clone prepared_clone made
    // from it, which share it): in a classic game where they number at most
    // CENSUS_MAX_POOL, when the arm has its tables. The later rollouts' plies,
    // and their replies at ply 1 on the start board, read from it each lane's
    // best equity for the rack, and need not generate those that cannot win.
    fn take_census<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
    ) -> TakenCensus {
        let mut taken = match self.spare_census.take() {
            Some(taken) => taken,
            None => std::sync::Arc::new(None),
        };
        // the spare is held here alone
        if let Some(census) = std::sync::Arc::get_mut(&mut taken)
            && !self.take_census_into(game_config, graphs, klv, census)
        {
            *census = None;
        }
        taken
    }

    // the census, taken into census (in the memory of the one it holds, if
    // any); false where the start board has none
    fn take_census_into<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        census: &mut Option<movegen::LaneCensus>,
    ) -> bool {
        if graphs.anagrams().is_none() {
            return false;
        }
        match game_config.game_rules() {
            game_config::GameRules::Classic => {}
            game_config::GameRules::Jumbled
            | game_config::GameRules::JumbledWoadwage
            | game_config::GameRules::Woadwage => return false,
        }
        let alphabet = game_config.alphabet();
        let (off_board, pool) = &mut self.census_tiles;
        off_board.clear();
        off_board.extend((0..alphabet.len()).map(|tile| alphabet.freq(tile)));
        for &tile in self.initial_game_state.board_tiles.iter() {
            if tile != 0 {
                let tile = M::Scorer::held_tile(tile);
                off_board[tile as usize] = off_board[tile as usize].saturating_sub(1);
            }
        }
        let num_off_board = off_board[1..].iter().map(|&n| n as usize).sum::<usize>();
        if num_off_board == 0 || num_off_board > CENSUS_MAX_POOL {
            return false;
        }
        // no play places more of a tile than a rack holds
        let rack_size = game_config.rack_size();
        pool.clear();
        pool.extend((1..alphabet.len()).flat_map(|tile| {
            std::iter::repeat_n(tile, off_board[tile as usize].min(rack_size) as usize)
        }));
        let board_snapshot = movegen::BoardSnapshot::new(
            &self.initial_game_state.board_tiles,
            game_config,
            graphs,
            klv,
        );
        (self.move_generator).take_census(&board_snapshot, pool, census)
    }

    // the plies and the weight of the chance to win, which reads them
    #[inline(always)]
    fn weigh_num_sim_plies(&mut self, game_config: &game_config::GameConfig, num_sim_plies: usize) {
        self.num_sim_plies = num_sim_plies;
        self.idle_most = match (num_sim_plies, game_config.num_zeros_to_end()) {
            (usize::MAX, 0) => usize::from(game_config.alphabet().num_tiles()),
            (usize::MAX, zeros) => usize::from(zeros),
            // on a board that scoreless turns do not yet end, exchanges past
            // the plies could go on for ever
            (plies, _) if M::exchanges_past_plies() => {
                plies.saturating_add(usize::from(game_config.alphabet().num_tiles()))
            }
            _ => usize::MAX,
        };
        self.num_tiles_that_matter = num_sim_plies.saturating_mul(game_config.rack_size() as usize);
        let mut num_unseen_tiles = self.initial_game_state.bag.len();
        let initial_turn = self.initial_game_state.turn as usize;
        for (i, player) in self.initial_game_state.players.iter_mut().enumerate() {
            if i != initial_turn {
                num_unseen_tiles += player.rack.len();
            }
        }
        const W_NO_OUT: f64 = 10.0;
        const W_OUT: f64 = 10000.0;
        self.win_prob_weightage = if num_unseen_tiles <= self.num_tiles_that_matter {
            // possible to play out
            W_OUT
        } else if num_unseen_tiles < 2 * self.num_tiles_that_matter {
            W_OUT
                + ((num_unseen_tiles - self.num_tiles_that_matter) as f64
                    / self.num_tiles_that_matter as f64)
                    * (W_NO_OUT - W_OUT)
        } else {
            W_NO_OUT
        };
        self.wants_win_prob |= self.win_prob_weightage != 0.0;
    }

    #[inline(always)]
    pub fn prepared_state(&self) -> &game_state::GameState {
        &self.initial_game_state
    }

    #[inline(always)]
    pub fn restore_prepared(&mut self, pristine: &game_state::GameState) {
        self.initial_game_state.clone_from(pristine);
    }

    // at, in [0, 1), picks how many blanks the next player draws, each count
    // by its chance; none draws them plainly. Each player but the mover's is
    // dealt again, and the mover's too where a leave is kept for its player
    #[inline(always)]
    pub fn prepare_iteration(&mut self, at: Option<f64>) -> error::Returns<()> {
        let initial_turn = usize::from(self.initial_game_state.turn);
        let players = &self.initial_game_state.players;
        if initial_turn >= players.len() || players.len() != self.final_scores.len() {
            crate::return_error!("invalid simulation players or turn".to_string());
        }
        let mover_dealt = (self.kept.iter()).any(|kept| usize::from(kept.player) == initial_turn);
        let dealt = |player: usize| player != initial_turn || mover_dealt;
        for (i, player) in players.iter().enumerate() {
            if dealt(i) {
                self.final_scores[i] = i32::try_from(player.rack.len())?;
            }
        }
        self.lane_bests.clear();
        self.lane_rows_taken = 0;
        self.lane_cols_taken = 0;
        self.lanes_exhausted = false;
        self.lane_mosts.fill((i32::MAX, usize::MAX));
        self.best_exchange = None;
        self.start_reply = None;
        for (i, player) in self.initial_game_state.players.iter_mut().enumerate() {
            if dealt(i) {
                self.initial_game_state.bag.return_tiles(&player.rack);
                player.rack.clear();
            }
        }
        // put each player's kept leave back on its rack first, player by
        // player, taking it out of the bag before the shuffle: taking
        // particular copies out of a shuffled bag would change the odds of
        // what the rest deals
        for kept in &self.kept {
            let player = kept.player as usize;
            if !dealt(player) || player >= self.final_scores.len() {
                continue;
            }
            if let Some(racks) = &kept.racks {
                let total = racks.total();
                if total <= 0.0 {
                    continue;
                }
                let at = self.rng.random_range(0.0..total);
                let mut counts = [0u8; crate::census::MAX_LETTERS];
                let counts = &mut counts[..racks.num_letters()];
                racks.pick_into(at, counts);
                let rack_len = self.final_scores[player] as usize;
                let game_state = &mut self.initial_game_state;
                let tiles = (0u8..)
                    .zip(counts.iter())
                    .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize));
                for tile in tiles.take(rack_len) {
                    if game_state.bag.remove_tile(tile).is_some() {
                        game_state.players[player].rack.push(tile);
                    }
                }
                continue;
            }
            // no leave to put back from a list of none, or of weight 0 in all
            let total = kept.leaves.total();
            if total <= 0.0 {
                continue;
            }
            let at = self.rng.random_range(0.0..total);
            let rack_len = self.final_scores[player] as usize;
            let game_state = &mut self.initial_game_state;
            for &tile in kept.leaves.pick(at).iter().take(rack_len) {
                if game_state.bag.remove_tile(tile).is_some() {
                    game_state.players[player].rack.push(tile);
                }
            }
        }
        if let Some(at) = at {
            self.draw_blanks_by_stratum(at);
        }
        // a player at an odd index draws from the bag's front, at an even
        // index from its back, so the whole bag is shuffled, not only one end
        self.initial_game_state.bag.shuffle(&mut self.rng);
        for (i, player) in self.initial_game_state.players.iter_mut().enumerate() {
            if dealt(i) {
                self.initial_game_state.bag.replenish(
                    &mut player.rack,
                    self.final_scores[i] as usize,
                    i,
                );
            }
        }
        Ok(())
    }

    // whether any candidate is valued over every deal
    #[inline(always)]
    pub fn values_deals(&self) -> bool {
        self.exact_emptying || self.exact_split > 0
    }

    #[inline(always)]
    pub fn is_valued(
        &self,
        game_config: &game_config::GameConfig,
        state: &game_state::GameState,
        (play, challenged_off): (&movegen::Play, bool),
    ) -> bool {
        let bag = state.bag.len();
        let settled = || {
            let (draw, put_back) = draw_of(game_config, state, (play, challenged_off));
            let after = bag - usize::from(draw) + put_back.len();
            after <= 1 || !game_config.bag_allows_exchange(after)
        };
        ((1..=self.exact_split).contains(&bag) && settled())
            || (self.exact_emptying && !challenged_off && may_empty(state, play))
    }

    // whether the play, challenged off or not, was asked for its value over
    // every deal since the preparation, and that value, none where no deal
    // lists it
    #[inline(always)]
    pub fn exact_row(
        &self,
        (play, challenged_off): (&movegen::Play, bool),
    ) -> Option<Option<&ExactRow>> {
        (self.exact_rows.iter())
            .find(|(held, off, _)| *off == challenged_off && held == play)
            .map(|(.., row)| row.as_deref())
    }

    // keep the play's value over every deal (none: not valued so), until the
    // next preparation
    #[inline(always)]
    pub fn keep_exact_row(
        &mut self,
        (play, challenged_off): (&movegen::Play, bool),
        row: Option<ExactRow>,
    ) {
        let row = row.map(std::sync::Arc::new);
        self.exact_rows.push((play.clone(), challenged_off, row));
    }

    // a valuation over every deal that stopped: the deals valued so far, and
    // all of them
    #[inline]
    pub fn exact_progress(&self) -> Option<(usize, usize)> {
        (self.exact_part.as_ref()).map(|(row, from)| (*from, row.deals))
    }

    // the play's value over every deal (list_deals, list_draws), each rolled
    // out once by roll (giving the rollout's objective, its change in spread,
    // and its chance to win, as a sim's iteration rolls one out), kept on the
    // simmer, which is left prepared as pristine is; for a play no deal lists,
    // that it has none. A deal's game is lost or tied by the sign of the
    // spread it ends with (final_equity_spread), as compute_win_prob reads an
    // ended one. A deal's rollout paused (search_until) pauses it there,
    // nothing kept, as does until reached before a deal past this call's
    // first; its next call, for the same play, goes on from that deal
    pub fn value_every_deal(
        &mut self,
        game_config: &game_config::GameConfig,
        pristine: &game_state::GameState,
        play: (&movegen::Play, bool),
        mut roll: impl FnMut(&mut Self) -> error::Returns<(f64, i32, f64)>,
    ) -> error::Returns<()> {
        self.restore_prepared(pristine);
        let Some(racks) = self.list_deals(game_config) else {
            self.keep_exact_row(play, None);
            return Ok(());
        };
        let draw = draw_of(game_config, pristine, play);
        let put_back = !draw.1.is_empty();
        let (mut row, from) = match self.exact_part.take() {
            Some(part) if self.searcher.paused => part,
            _ => (
                ExactRow {
                    objective: 0.0,
                    equity: 0.0,
                    win_rate: 0.0,
                    points: 0.0,
                    leaves: 0.0,
                    deals: (0..racks).fold(0, |deals, rack| {
                        self.list_draws(rack, draw);
                        (self.deals.draw_ways.iter())
                            .fold(deals, |deals, (_, orders)| deals.saturating_add(*orders))
                    }),
                    lost: 0,
                    tied: 0,
                },
                0,
            ),
        };
        let until = self.searcher.until;
        let rolled = (|| -> error::Returns<Option<usize>> {
            let mut i = 0usize;
            for rack in 0..racks {
                self.restore_prepared(pristine);
                let rack_chance = self.deal_listed(rack)?;
                self.list_draws(rack, draw);
                for at in 0..self.deals.draw_ways.len() {
                    let (draw_chance, orders) = self.deals.draw_ways[at];
                    if from >= i.saturating_add(orders) {
                        i += orders;
                        continue;
                    }
                    let chance = rack_chance * draw_chance / orders as f64;
                    loop {
                        if i > from && until.is_some_and(|(clock, at)| clock() >= at) {
                            self.searcher.begin_rollout();
                            self.searcher.paused = true;
                            return Ok(Some(i));
                        }
                        if i >= from {
                            self.order_bag(at, draw.0, put_back);
                            let (value, sim_spread, win_prob) = roll(self)?;
                            if self.searcher.paused {
                                return Ok(Some(i));
                            }
                            match self.final_equity_spread()?.signum() {
                                -1 => row.lost += 1,
                                0 => row.tied += 1,
                                _ => {}
                            }
                            let (points, leaves) = self.final_spread_and_leaves()?;
                            let points = (points.checked_sub(self.initial_score_spread))
                                .ok_or("score overflow")?;
                            row.objective += chance * value;
                            row.equity += chance * spread_points(sim_spread);
                            row.win_rate += chance * win_prob;
                            row.points += chance * spread_points(points);
                            row.leaves += chance * spread_points(leaves);
                        }
                        i += 1;
                        if !next_order(self.bag_after(at, draw.0)) {
                            break;
                        }
                    }
                }
            }
            Ok(None)
        })();
        self.deals.put_back.clear();
        if let Ok(Some(i)) = rolled {
            self.exact_part = Some((row, i));
            return Ok(());
        }
        self.restore_prepared(pristine);
        rolled?;
        self.keep_exact_row(play, Some(row));
        Ok(())
    }

    // for a placement that empties the bag (placing at least as many tiles as
    // it holds, one or more), in a game of two where the mover's rack is not
    // dealt: each rack the opponent can hold, as a count a letter, with its
    // chance as prepare_iteration deals it (a leave or a rack kept for the
    // opponent picked by its weight, as many of its tiles as the rack holds
    // put back where the tiles unseen have them, the rest drawn from those
    // left, every draw alike; the blanks' strata keep each rack's chance), in
    // the order of the counts. The bag holds what the opponent does not, and
    // the mover draws it all: how many, each read by listed_deal and dealt by
    // deal_listed until the next call. None for any other play
    pub fn emptying_deals(
        &mut self,
        game_config: &game_config::GameConfig,
        play: &movegen::Play,
    ) -> Option<usize> {
        if !may_empty(&self.initial_game_state, play) {
            return None;
        }
        self.list_deals(game_config)
    }

    // emptying_deals's list, whatever the play
    fn list_deals(&mut self, game_config: &game_config::GameConfig) -> Option<usize> {
        let state = &self.initial_game_state;
        if state.players.len() != 2 {
            return None;
        }
        let mover = usize::from(state.turn);
        let player = 1 - mover;
        if (self.kept.iter()).any(|kept| usize::from(kept.player) == mover) {
            return None;
        }
        let rack_len = state.players[player].rack.len();
        let letters = game_config.alphabet().len() as usize;
        let DealList {
            letters: list_letters,
            racks,
            chances,
            pool,
            left,
            held,
            drawn,
            found,
            found_chances,
            order,
            ..
        } = &mut self.deals;
        *list_letters = letters;
        pool.clear();
        pool.resize(letters, 0);
        for &tile in (state.bag.as_slice().iter()).chain(&state.players[player].rack) {
            pool[usize::from(tile)] += 1;
        }
        found.clear();
        found_chances.clear();
        let mut add = |leave: &mut dyn Iterator<Item = u8>, chance: f64| {
            left.clear();
            left.extend_from_slice(pool);
            held.clear();
            held.resize(letters, 0);
            let mut kept = 0;
            for tile in leave.take(rack_len) {
                let tile = usize::from(tile);
                if tile < left.len() && left[tile] > 0 {
                    left[tile] -= 1;
                    held[tile] += 1;
                    kept += 1;
                }
            }
            // a rack holds at most 255 tiles; the tiles unseen may be more, up
            // to every tile a game has (a u16)
            let draw = (rack_len - kept) as u8;
            let unseen = left.iter().map(|&n| u16::from(n)).sum::<u16>();
            let all = Ways::Exact(1).times_choose(unseen, u16::from(draw));
            drawn.clear();
            each_draw_with(left, draw, 0, drawn, Ways::Exact(1), &mut |tiles, ways| {
                let at = found.len();
                found.extend_from_slice(held);
                for &tile in tiles {
                    found[at + usize::from(tile)] += 1;
                }
                found_chances.push(ways.of(chance, all.clone()));
            });
        };
        match (self.kept.iter()).find(|kept| usize::from(kept.player) == player) {
            Some(KeptLeaves {
                racks: Some(racks), ..
            }) if racks.total() > 0.0 => {
                let total = racks.total();
                racks.each_rack(|_, counts, weight| {
                    let mut tiles = (0u8..)
                        .zip(counts)
                        .flat_map(|(tile, &count)| std::iter::repeat_n(tile, usize::from(count)));
                    add(&mut tiles, weight / total);
                });
            }
            Some(kept) if kept.racks.is_none() && kept.leaves.total() > 0.0 => {
                let leaves = &kept.leaves;
                let total = leaves.total();
                for i in 0..leaves.len() {
                    let weight = leaves.weight(i);
                    if weight > 0.0 {
                        add(&mut leaves.leave(i).iter().copied(), weight / total);
                    }
                }
            }
            _ => add(&mut std::iter::empty(), 1.0),
        }
        // the deals of a rack summed in the order found, from zero, the racks
        // in order of their counts
        let rack = |i: usize| &found[i * letters..(i + 1) * letters];
        order.clear();
        order.extend(0..found_chances.len());
        order.sort_unstable_by(|&a, &b| rack(a).cmp(rack(b)).then(a.cmp(&b)));
        racks.clear();
        chances.clear();
        for &i in order.iter() {
            if chances.is_empty() || racks[racks.len() - letters..] != *rack(i) {
                racks.extend_from_slice(rack(i));
                chances.push(0.0);
            }
            *chances.last_mut().unwrap() += found_chances[i];
        }
        Some(chances.len())
    }

    // the deal emptying_deals lists at i: the opponent's rack, a count a
    // letter, and its chance
    pub fn listed_deal(&self, i: usize) -> (&[u8], f64) {
        let letters = self.deals.letters;
        let rack = &self.deals.racks[i * letters..(i + 1) * letters];
        (rack, self.deals.chances[i])
    }

    // the iteration's deal set as emptying_deals lists it at i: the opponent
    // of a game of two holds that rack (a count a letter), the bag the rest of
    // the tiles unseen; the mover's rack as prepared. Its chance
    pub fn deal_listed(&mut self, i: usize) -> error::Returns<f64> {
        let letters = self.deals.letters;
        let rack = &self.deals.racks[i * letters..(i + 1) * letters];
        let state = &mut self.initial_game_state;
        let dealt = 1 - usize::from(state.turn);
        self.lane_bests.clear();
        self.lane_rows_taken = 0;
        self.lane_cols_taken = 0;
        self.lanes_exhausted = false;
        self.lane_mosts.fill((i32::MAX, usize::MAX));
        self.best_exchange = None;
        self.start_reply = None;
        let (bag, player) = (&mut state.bag, &mut state.players[dealt]);
        bag.return_tiles(&player.rack);
        player.rack.clear();
        for (tile, &count) in (0u8..).zip(rack) {
            for _ in 0..count {
                bag.remove_tile(tile);
                player.rack.push(tile);
            }
        }
        self.final_scores[dealt] = i32::try_from(player.rack.len())?;
        Ok(self.deals.chances[i])
    }

    // each draw of so many tiles the bag can give the mover beside the listed
    // rack at i, and the bag after it, these tiles put back, with its chance
    // and that bag's orders, every order alike
    fn list_draws(&mut self, i: usize, (draw, put_back): (u8, &[u8])) {
        let DealList {
            letters,
            racks,
            pool,
            left,
            held,
            drawn,
            draws,
            draw_ways,
            ..
        } = &mut self.deals;
        let rack = &racks[i * *letters..(i + 1) * *letters];
        left.clear();
        left.extend(pool.iter().zip(rack).map(|(all, held)| all - held));
        let bag = left.iter().map(|&n| u16::from(n)).sum::<u16>();
        let all = Ways::Exact(1).times_choose(bag, u16::from(draw));
        draws.clear();
        draw_ways.clear();
        drawn.clear();
        each_draw_with(left, draw, 0, drawn, Ways::Exact(1), &mut |tiles, ways| {
            held.clone_from(left);
            for &tile in tiles {
                held[usize::from(tile)] -= 1;
            }
            for &tile in put_back {
                held[usize::from(tile)] += 1;
            }
            draws.extend_from_slice(tiles);
            let mut orders = Ways::Exact(1);
            let mut after = 0;
            for (tile, &count) in (0u8..).zip(held.iter()) {
                draws.extend(std::iter::repeat_n(tile, usize::from(count)));
                after += u16::from(count);
                orders = orders.times_choose(after, u16::from(count));
            }
            draw_ways.push((ways.of(1.0, all.clone()), orders.count() as usize));
        });
    }

    // the bag after the draw listed at i, in the order it is at
    #[inline(always)]
    fn bag_after(&mut self, i: usize, draw: u8) -> &mut [u8] {
        let DealList {
            draws, draw_ways, ..
        } = &mut self.deals;
        let row = draws.len() / draw_ways.len();
        &mut draws[i * row + usize::from(draw)..(i + 1) * row]
    }

    // the iteration's bag, so that the mover draws the draw listed at i and
    // the bag is then in the order that draw is at (put_back: set so once the
    // mover has put its tiles back)
    #[inline(always)]
    fn order_bag(&mut self, i: usize, draw: u8, put_back: bool) {
        let state = &mut self.initial_game_state;
        let DealList {
            draws,
            draw_ways,
            put_back: after_put_back,
            ..
        } = &mut self.deals;
        let row = draws.len() / draw_ways.len();
        let (drawn, after) = draws[i * row..(i + 1) * row].split_at(usize::from(draw));
        let kept = &after[..state.bag.len() - drawn.len()];
        let (front, back) = if state.turn.is_multiple_of(2) {
            (kept, drawn)
        } else {
            (drawn, kept)
        };
        (state.bag).set_from_iter(front.iter().chain(back).copied());
        after_put_back.clear();
        if put_back {
            after_put_back.extend_from_slice(after);
        }
    }

    // the next player draws the rest of its rack holding k blanks, k the count
    // at falls on, the counts weighed by their chance of being drawn from the
    // bag's blanks; the bag keeps its other blanks, to be shuffled in after
    #[inline]
    fn draw_blanks_by_stratum(&mut self, at: f64) {
        let game_state = &mut self.initial_game_state;
        let num_players = game_state.players.len();
        let player = (game_state.turn as usize + 1) % num_players;
        if player == game_state.turn as usize || player >= self.final_scores.len() {
            return;
        }
        let rack = &mut game_state.players[player].rack;
        let bag_len = game_state.bag.len();
        let draws = (self.final_scores[player] as usize)
            .saturating_sub(rack.len())
            .min(bag_len);
        let blanks = game_state
            .bag
            .as_slice()
            .iter()
            .filter(|&&tile| tile == 0)
            .count();
        if draws == 0 || blanks == 0 {
            return;
        }
        let others = bag_len - blanks;
        let lo = draws.saturating_sub(others);
        let hi = blanks.min(draws);
        let next = |k: usize, weight: f64| {
            weight * ((blanks - k) * (draws - k)) as f64
                / ((k + 1) * (others + k + 1 - draws)) as f64
        };
        let mut total = 0.0;
        let mut weight = 1.0;
        for k in lo..=hi {
            total += weight;
            if k < hi {
                weight = next(k, weight);
            }
        }
        let mut left = at * total;
        let mut weight = 1.0;
        let mut k = lo;
        while k < hi && left >= weight {
            left -= weight;
            weight = next(k, weight);
            k += 1;
        }
        for _ in 0..blanks {
            game_state.bag.remove_tile(0);
        }
        rack.extend(std::iter::repeat_n(0, k));
        game_state.bag.shuffle(&mut self.rng);
        let rack_len = rack.len() + draws - k;
        game_state.bag.replenish(rack, rack_len, player);
        for _ in k..blanks {
            game_state.bag.return_tile(0);
        }
    }

    // true iff played out
    #[inline(always)]
    pub fn simulate<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
    ) -> error::Returns<bool> {
        self.simulate_impl::<false, _, _>(game_config, (graphs, None), klv, candidate_play, false)
    }

    // as simulate, its moves found by the move generator's lean arm, so that a
    // build that runs only that arm (the wasm) need not carry the other
    #[inline(always)]
    pub fn simulate_lean<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
    ) -> error::Returns<bool> {
        self.simulate_impl::<true, _, _>(game_config, (graphs, None), klv, candidate_play, false)
    }

    // as simulate_lean (challenged off, if so), every player but the mover's
    // finding its moves on theirs, a lexicon of the words it knows (a graph
    // without the words it is taken not to know, so that no move of it forms
    // one, as its main word or across), by its own move generator (one kept
    // for that lexicon alone, as a generator's cross checks are its graph's),
    // the mover on graphs. A rollout's endgame and emptying searches play the
    // other players by theirs too, and a census is not taken
    #[inline(always)]
    pub fn simulate_lean_knowing<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        (graphs, theirs): (&'_ movegen::Vocab<N>, &'_ movegen::Vocab<N>),
        their_generator: &mut M,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
        challenged_off: bool,
    ) -> error::Returns<bool> {
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let play = if challenged_off {
            &pass
        } else {
            candidate_play
        };
        self.simulate_impl::<true, _, _>(
            game_config,
            (graphs, Some((theirs, their_generator))),
            klv,
            play,
            challenged_off,
        )
    }

    // as simulate, its candidate a play challenged off the board: the tiles go
    // back on the rack; it scores nothing; its turn counts as a scoreless one,
    // a pass as well where the config says (GameState::challenged_off). The
    // board stays as it was, so the rest of the rollout goes as a pass's does.
    #[inline(always)]
    pub fn simulate_challenged_off<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
    ) -> error::Returns<bool> {
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        self.simulate_impl::<false, _, _>(game_config, (graphs, None), klv, &pass, true)
    }

    // as simulate_challenged_off, by the move generator's lean arm
    #[inline(always)]
    pub fn simulate_lean_challenged_off<N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
    ) -> error::Returns<bool> {
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        self.simulate_impl::<true, _, _>(game_config, (graphs, None), klv, &pass, true)
    }

    #[inline(always)]
    fn simulate_impl<const LEAN: bool, N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        (graphs, mut theirs): (&'_ movegen::Vocab<N>, Theirs<'_, '_, N, M>),
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
        challenged_off: bool,
    ) -> error::Returns<bool>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        let positional = self.positional.take();
        // whether the other players' generator is the simmer's, to be given
        // back
        let mut swapped = false;
        let graphs = (
            graphs,
            theirs.as_mut().map(|(theirs, g)| (*theirs, &mut **g)),
            &mut swapped,
        );
        let rolled = match &positional {
            None => self.roll_out::<LEAN, _, _, _>(
                game_config,
                graphs,
                klv,
                (candidate_play, challenged_off),
                &(),
            ),
            Some(term) => self.roll_out::<LEAN, _, _, _>(
                game_config,
                graphs,
                klv,
                (candidate_play, challenged_off),
                term,
            ),
        };
        if swapped && let Some((_, their_generator)) = theirs {
            std::mem::swap(&mut self.move_generator, their_generator);
        }
        self.positional = positional;
        rolled
    }

    // graphs: the mover's lexicon, and the other players' where they know
    // other words (simulate_lean_knowing). Not inlined, for a page's first
    // call
    #[inline(never)]
    fn roll_out<const LEAN: bool, N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        game_config: &game_config::GameConfig,
        (graphs, mut theirs, swapped): (&'_ movegen::Vocab<N>, Theirs<'_, '_, N, M>, &mut bool),
        klv: &klv::Klv<L>,
        (candidate_play, challenged_off): (&movegen::Play, bool),
        term: &T,
    ) -> error::Returns<bool>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        self.game_state.clone_from(&self.initial_game_state);
        // a paused rollout gone over again, its searches' values given again
        let searcher = &mut self.searcher;
        if !std::mem::take(&mut searcher.paused) {
            searcher.begin_rollout();
        }
        searcher.read = 0;
        // the plies picked before, and whether this call picked one more
        let (mut picks_read, mut picked_more) = (0, false);
        // the generator starts from its state on the start board, kept the
        // first time it generated there, so it brings up only the lanes this
        // rollout changes rather than also undoing the last rollout's; not
        // where the other players have their own (a reply on the start board
        // is theirs, so the state kept there is their generator's)
        if theirs.is_none() && self.start_board.is_of(&self.initial_game_state.board_tiles) {
            self.move_generator.restore_board_state(&self.start_board);
        }
        // reset leave values from previous iteration
        self.last_seen_leave_values.iter_mut().for_each(|m| *m = 0);
        self.plies_played.clear();
        self.moves_played.clear();
        self.reply_rack.clear();
        self.reply_equity = None;
        // a rollout that needs randomness snapshots the rng into a local copy,
        // so the shared state stays put for the next candidate.
        let mut rollout_rng: Option<R> = None;
        let mut next_play = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        // once the bag is empty, keep playing past the horizon: with nothing
        // left to draw, the rollout plays out the endgame with the generator's
        // endgame moves until the game ends, where it does not search it
        // (endgame_search). Once each player the generator moves has had to
        // pass in a row since tiles last moved, nothing can change; where
        // passes can then never end the game under its rules, the rollout
        // stops there whatever its horizon.
        let players_moving = if self.opponents_pass {
            1
        } else {
            game_config.num_players() as usize
        };
        let mut forced_passes = 0;
        // whether scoreless turns can end the game on the board as it is: a
        // board only gains tiles in a rollout, so its first placement settles
        // what zeros need
        let mut scoreless_ends = self.scoreless_end_start;
        // with no horizon, exchanges could go on for ever
        let mut idle = 0;
        let mut zeros_end =
            self.scoreless_end_tiled && (game_config.zeros_can_end_empty_board() || !self.opening);
        let mut ply = 0;
        if !LEAN
            && theirs.is_none()
            && self.census_taken.is_none()
            && self
                .census
                .rollouts
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                >= CENSUS_AFTER
        {
            let shared = self.census.clone();
            let mut taken = shared
                .taken
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if taken.is_none() {
                *taken = Some(self.take_census(game_config, graphs, klv));
            }
            self.census_taken.clone_from(&taken);
        }
        // a census steers by the mover's lexicon alone, so not with theirs
        let held = self.census_taken.clone().filter(|_| theirs.is_none());
        let census = held.as_deref().and_then(Option::as_ref);
        // the lanes this rollout's plays have touched since the start board
        let mut touched = (0u128, 0u128);
        // the player whose lexicon is theirs, in the two-player searches, and
        // the mover's lexicon
        let other_player = self.initial_game_state.turn ^ 1;
        let mine = graphs;
        let emptying = (self.emptying_search.as_ref()).map(|search| (search.moves, search.plies));
        while (ply <= self.num_sim_plies
            || self.game_state.bag.is_empty()
            || (self.game_state.bag.len() <= game_config.rack_size() as usize
                && forced_passes < players_moving))
            && (forced_passes < players_moving || scoreless_ends)
            && (idle < self.idle_most || zeros_end)
        {
            if let Some(plies) = self.endgame_plies
                && ply > 0
                && self.game_state.bag.is_empty()
            {
                let their = theirs.as_ref().map(|(theirs, _)| (other_player, *theirs));
                return self.search_to_the_end::<LEAN, _>(game_config, (graphs, their), plies);
            }
            // the lexicon of the player on turn, and its generator
            let their_turn = self.game_state.turn != self.initial_game_state.turn;
            let graphs = match &mut theirs {
                Some((theirs, their_generator)) => {
                    if their_turn != *swapped {
                        std::mem::swap(&mut self.move_generator, *their_generator);
                        *swapped = their_turn;
                    }
                    if their_turn { *theirs } else { graphs }
                }
                None => graphs,
            };
            // whether the generator picks this ply's move: not the
            // candidate's, nor a pass the opponents make by choice
            let generated = ply > 0
                && !(self.opponents_pass && self.game_state.turn != self.initial_game_state.turn);
            let again = match generated {
                true => self.searcher.picked.get(picks_read),
                false => None,
            };
            picks_read += usize::from(generated);
            if generated
                && again.is_none()
                && picked_more
                && (self.searcher.until).is_some_and(|(clock, until)| clock() >= until)
            {
                self.searcher.paused = true;
                return Ok(false);
            }
            if ply == 0 {
                copy_within(&self.room, &mut next_play, candidate_play);
            } else if let Some((play, reply_equity)) = again {
                copy_within(&self.room, &mut next_play, play);
                if ply == 1 {
                    self.reply_equity = *reply_equity;
                }
            } else if self.opponents_pass && self.game_state.turn != self.initial_game_state.turn {
                next_play = movegen::Play::Exchange {
                    tiles: [][..].into(),
                };
            } else if self.pick_preempty(game_config, graphs, klv, (ply, term), &mut next_play)? {
            } else if let Some(search) = emptying
                && (1..=game_config.rack_size() as usize).contains(&self.game_state.bag.len())
            {
                let their = theirs.as_ref().map(|(theirs, _)| (other_player, *theirs));
                let Some(picked) = self.pick_by_emptying_search::<LEAN, _, _, _>(
                    game_config,
                    (graphs, (mine, their)),
                    klv,
                    (ply, term, search),
                    &mut next_play,
                )?
                else {
                    return Ok(false);
                };
                if ply == 1 {
                    self.reply_equity = Some(picked);
                }
            } else if ply == 1
                && self.game_state.turn != self.initial_game_state.turn
                && infer::bag_size(&self.game_state.board_tiles, game_config) > 0
            {
                let Some(reply) = self.reply_at_ply_one::<LEAN, _, _, _>(
                    game_config,
                    graphs,
                    klv,
                    candidate_play,
                    (census, term),
                )?
                else {
                    return Ok(false);
                };
                self.reply_equity = Some(reply.equity);
                next_play = reply.play;
            } else {
                let params = &movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                        &self.game_state.board_tiles,
                        game_config,
                        graphs,
                        klv,
                    ),
                    rack: &self.game_state.current_player().rack,
                    max_gen: if T::ANY { usize::MAX } else { 1 },
                    num_exchanges_by_this_player: if ply > self.num_sim_plies
                        && !M::exchanges_past_plies()
                    {
                        game_config.exchanges_allowed_per_player()
                    } else {
                        self.game_state.current_player().num_exchanges
                    },
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                };
                match census.filter(|_| !T::ANY) {
                    Some(census) => self.move_generator.gen_best_steered(
                        params,
                        (!0, !0),
                        &movegen::Steer {
                            census,
                            touched_rows: touched.0,
                            touched_cols: touched.1,
                        },
                    )?,
                    None => {
                        if !self.searcher.generate::<LEAN, _, _>(
                            &mut self.move_generator,
                            params,
                            (None, None),
                        )? {
                            return Ok(false);
                        }
                    }
                }
                let (board_after, reach) = &mut self.positional_buffers;
                term.add_to_plays(
                    game_config,
                    &self.game_state.board_tiles,
                    self.move_generator.plays_mut(),
                    (board_after, reach),
                )?;
                copy_within(
                    &self.room,
                    &mut next_play,
                    &best_of(&self.move_generator)?.play,
                );
            }
            if generated && self.searcher.until.is_some() && picks_read > self.searcher.picked.len()
            {
                picked_more = true;
                let reply_equity = self.reply_equity.filter(|_| ply == 1);
                let mut held = movegen::Play::Exchange {
                    tiles: [][..].into(),
                };
                copy_within(&self.room, &mut held, &next_play);
                self.searcher.picked.push((held, reply_equity));
                // given again, this ply searches nothing: the values found for
                // it are not the next ply's
                self.searcher.found.clear();
                self.searcher.read = 0;
            }
            if census.is_some() {
                let dim = game_config.board_layout().dim();
                let footprint = zone::footprint(dim, &self.game_state.board_tiles, &next_play)?;
                let (rows, cols) = zone::zone_lanes(dim, &footprint.zone)?;
                touched.0 |= rows;
                touched.1 |= cols;
            }
            if ply > 0 {
                if self.keeps_moves {
                    self.keep_move(game_config, &next_play, ply);
                }
                self.plies_played.push_in(
                    &self.room,
                    match &next_play {
                        movegen::Play::Exchange { .. } => PlyPlayed { score: 0, tiles: 0 },
                        movegen::Play::Place { word, score, .. } => PlyPlayed {
                            score: score.raw(),
                            tiles: u8::try_from(word.iter().filter(|&&tile| tile != 0).count())
                                .unwrap(),
                        },
                    },
                );
            }
            set_rack_tally_from_leave::<M::Scorer>(
                &mut self.rack_tally,
                &self.game_state.current_player().rack,
                &next_play,
            );
            self.last_seen_leave_values[self.game_state.turn as usize] =
                klv.leave_value_from_tally(&self.rack_tally).raw();
            let rng = rollout_rng.get_or_insert_with(|| self.rng.copy_state());
            if ply == 0 && challenged_off {
                self.game_state.challenged_off(game_config);
            } else {
                (self.game_state).play_of::<M::Scorer, _>(game_config, rng, &next_play)?;
                if ply == 0 && !self.deals.put_back.is_empty() {
                    let after = self.deals.put_back.iter().copied();
                    self.game_state.bag.set_from_iter(after);
                }
                if matches!(next_play, movegen::Play::Place { .. }) {
                    scoreless_ends |= self.scoreless_end_tiled;
                    zeros_end = self.scoreless_end_tiled;
                }
            }
            match &next_play {
                movegen::Play::Exchange { tiles } => {
                    idle += usize::from(ply > 0);
                    if !tiles.is_empty() {
                        forced_passes = 0;
                    } else if generated {
                        forced_passes += 1;
                    }
                }
                movegen::Play::Place { .. } => (forced_passes, idle) = (0, 0),
            }
            match self
                .game_state
                .check_game_ended(game_config, &mut self.final_scores)?
            {
                game_state::CheckGameEnded::NotEnded => {}
                _ => {
                    // game has ended, move leave values to actual score
                    for (i, player) in self.game_state.players.iter_mut().enumerate() {
                        player.score = equity::Equity::new(self.final_scores[i]);
                    }
                    self.last_seen_leave_values.iter_mut().for_each(|m| *m = 0);
                    return Ok(true);
                }
            }
            self.game_state.next_turn()?;
            ply += 1;
        }
        // if the rollout stops before the game ends while the bag is empty,
        // each player keeps their rack to the end with nothing to draw: value
        // it as the generator values a rack it keeps, not by the leave table
        if self.game_state.bag.is_empty() {
            let alphabet = game_config.alphabet();
            for (value, player) in self
                .last_seen_leave_values
                .iter_mut()
                .zip(self.game_state.players.iter())
            {
                let points = alphabet.rack_score(&player.rack).raw();
                *value = -equity::SCALE * M::Scorer::kept_penalty(points);
            }
        }
        Ok(false)
    }

    // the end of a rollout whose bag is empty after its candidate: the endgame
    // searched for the player on turn, what the search finds it worth to them
    // added to their score, the spread then the one at the game's end it finds
    // (false where the search is paused)
    fn search_to_the_end<const LEAN: bool, N: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        (graphs, their): (&'_ movegen::Vocab<N>, Option<(u8, &'_ movegen::Vocab<N>)>),
        plies: std::num::NonZeroU8,
    ) -> error::Returns<bool>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        let state = &self.game_state;
        let Some(value) = self.searcher.value::<LEAN, N>(
            (
                game_config,
                graphs,
                self.room.memory.clone(),
                self.pause.as_ref(),
            ),
            (
                &state.board_tiles,
                [&state.players[0].rack[..], &state.players[1].rack[..]],
                state.turn,
                [state.pass_turns, state.zero_turns],
            ),
            (plies, their),
        )?
        else {
            return Ok(false);
        };
        let player = &mut self.game_state.players[usize::from(self.game_state.turn)];
        player.score = (player.score).checked_add(value).ok_or("score overflow")?;
        self.last_seen_leave_values.iter_mut().for_each(|m| *m = 0);
        Ok(true)
    }

    // of the moves best by equity of the player on turn, as many as moves:
    // each emptying the bag is worth its score less the endgame's worth to the
    // other, searched plies deep with the other's rack and then the player's
    // draw taken from the unseen tiles, sorted and shuffled by a copy of the
    // rollout's generator; any other, its equity. The first worth the most is
    // picked; its equity is returned graphs: the lexicon of the player on
    // turn; searched, the mover's and the other players' where it is their
    // own, which the search plays by. None where a search is paused
    fn pick_by_emptying_search<const LEAN: bool, N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        game_config: &game_config::GameConfig,
        (graphs, searched): (&'_ movegen::Vocab<N>, Searched<'_, N>),
        klv: &klv::Klv<L>,
        (ply, term, (moves, plies)): (usize, &T, (std::num::NonZeroUsize, std::num::NonZeroU8)),
        next_play: &mut movegen::Play,
    ) -> error::Returns<Option<equity::Equity>>
    where
        endgame::Arm<LEAN>: KeptSolverOf<M, LEAN>,
    {
        let moves = moves.get();
        let params = &movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                &self.game_state.board_tiles,
                game_config,
                graphs,
                klv,
            ),
            rack: &self.game_state.current_player().rack,
            max_gen: if T::ANY { usize::MAX } else { moves },
            num_exchanges_by_this_player: if ply > self.num_sim_plies && !M::exchanges_past_plies()
            {
                game_config.exchanges_allowed_per_player()
            } else {
                self.game_state.current_player().num_exchanges
            },
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        if !self.searcher.listed.is_empty() {
            std::mem::swap(self.move_generator.plays_mut(), &mut self.searcher.listed);
            self.searcher.listed.clear();
        } else {
            if !self.searcher.generate::<LEAN, _, _>(
                &mut self.move_generator,
                params,
                (None, None),
            )? {
                return Ok(None);
            }
            let (board_after, reach) = &mut self.positional_buffers;
            term.add_to_plays(
                game_config,
                &self.game_state.board_tiles,
                self.move_generator.plays_mut(),
                (board_after, reach),
            )?;
        }
        let plays = &self.move_generator.plays();
        let plays = &plays[..plays.len().min(moves)];
        let state = &self.game_state;
        let bag = state.bag.len();
        let empties = |valued: &movegen::ValuedMove| match &valued.play {
            movegen::Play::Place { word, .. } => {
                word.iter().filter(|&&tile| tile != 0).count() >= bag
            }
            movegen::Play::Exchange { .. } => false,
        };
        let mut picked = 0;
        if plays.len() > 1 && plays.iter().any(empties) {
            let (mover, other) = (usize::from(state.turn), state.turn ^ 1);
            let held = state.players[usize::from(other)].rack.len();
            let (board, rack) = &mut self.search_scratch;
            let unseen = &mut self.unseen;
            // sorted, so that the draw reads only which tiles they are
            unseen.clear();
            unseen.extend_from_slice(&state.players[usize::from(other)].rack);
            unseen.extend_from_slice(state.bag.as_slice());
            unseen.sort_unstable();
            unseen.shuffle(&mut self.rng.copy_state());
            let (theirs, drawn) = unseen.split_at(held);
            let mut most = None;
            for (at, valued) in plays.iter().enumerate() {
                let worth = match &valued.play {
                    movegen::Play::Place { word, score, .. } if empties(valued) => {
                        crate::glance::board_after(
                            game_config,
                            &state.board_tiles,
                            &valued.play,
                            board,
                        );
                        rack.clone_from(&state.players[mover].rack);
                        game_state::use_tiles(
                            rack,
                            (word.iter())
                                .filter(|&&tile| tile != 0)
                                .map(|&tile| M::Scorer::held_tile(tile)),
                        )?;
                        rack.extend_from_slice(drawn);
                        let mut after: [&[u8]; 2] = [&[], &[]];
                        after[mover] = &rack[..];
                        after[usize::from(other)] = theirs;
                        let Some(value) = self.searcher.value::<LEAN, N>(
                            (
                                game_config,
                                searched.0,
                                self.room.memory.clone(),
                                self.pause.as_ref(),
                            ),
                            (&board[..], after, other, [0, 0]),
                            (plies, searched.1),
                        )?
                        else {
                            std::mem::swap(
                                self.move_generator.plays_mut(),
                                &mut self.searcher.listed,
                            );
                            return Ok(None);
                        };
                        i64::from(score.raw()) - i64::from(value.raw())
                    }
                    _ => i64::from(valued.equity.raw()),
                };
                if most.is_none_or(|most| worth > most) {
                    most = Some(worth);
                    picked = at;
                }
            }
        }
        let picked = &plays[picked];
        copy_within(&self.room, next_play, &picked.play);
        Ok(Some(picked.equity))
    }

    #[cfg(target_family = "wasm")]
    #[inline(always)]
    fn pick_preempty<N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        _game_config: &game_config::GameConfig,
        _graphs: &movegen::Vocab<N>,
        _klv: &klv::Klv<L>,
        _ply_term: (usize, &T),
        _next_play: &mut movegen::Play,
    ) -> error::Returns<bool> {
        Ok(false)
    }

    #[cfg(not(target_family = "wasm"))]
    fn pick_preempty<N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        (ply, term): (usize, &T),
        next_play: &mut movegen::Play,
    ) -> error::Returns<bool> {
        let Some(filter) = &mut self.preempty else {
            return Ok(false);
        };
        if !crate::preempty::applies(game_config, self.game_state.bag.len()) {
            return Ok(false);
        }
        let snapshot =
            movegen::BoardSnapshot::new(&self.game_state.board_tiles, game_config, graphs, klv);
        let player = self.game_state.current_player();
        let exchanges = if ply > self.num_sim_plies && !M::exchanges_past_plies() {
            game_config.exchanges_allowed_per_player()
        } else {
            player.num_exchanges
        };
        let filter = if self.game_state.turn == self.initial_game_state.turn {
            filter
        } else {
            &mut crate::move_filter::GenMoves::Unfiltered
        };
        self.move_generator.gen_by(
            filter,
            &movegen::GenMovesParams {
                board_snapshot: &snapshot,
                rack: &player.rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            },
        )?;
        best_of(&self.move_generator)?;
        let (board_after, reach) = &mut self.positional_buffers;
        term.add_to_plays(
            game_config,
            &self.game_state.board_tiles,
            self.move_generator.plays_mut(),
            (board_after, reach),
        )?;
        crate::preempty::pick_generated::<N, L, M>(
            self.move_generator.plays_mut(),
            &snapshot,
            &player.rack,
            self.game_state.bag.len(),
        )?;
        let picked = best_of(&self.move_generator)?;
        if ply == 1 {
            self.reply_equity = Some(picked.equity);
        }
        copy_within(&self.room, next_play, &picked.play);
        Ok(true)
    }

    // the reply at ply 1, the opponent's move on the board after the
    // candidate, while the bag holds tiles. The candidate changes only the
    // lanes its zone touches: on every other lane the opponent's plays are
    // those on the start board, found once an iteration lane by lane, best
    // first, as far as a candidate needs them (exchanges apart, a forced pass
    // ending them); the lanes the zone touches are generated on the board as
    // it is, with the exchanges unless ply 1 is past the horizon, and a forced
    // pass when nothing else. The better of the two by equity, then by the
    // play's own order, is what a whole generation keeps, since of equal
    // equities it keeps the smaller play whichever it finds first; a forced
    // pass yields to any play.
    #[inline]
    fn reply_at_ply_one<const LEAN: bool, N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
        (census, term): (Option<&movegen::LaneCensus>, &T),
    ) -> error::Returns<Option<movegen::ValuedMove>> {
        if M::infers_by_rack() && !T::ANY {
            return self.reply_by_rack::<LEAN, _, _>(game_config, graphs, klv, candidate_play);
        }
        let dim = game_config.board_layout().dim();
        let (rows, cols) = zone::zone_lanes_on_board(
            dim,
            &zone::footprint_on_board(dim, &self.initial_game_state.board_tiles, candidate_play)
                .zone,
        );
        let on = |down: bool, lane: i8| ((if down { cols } else { rows }) >> lane) & 1 != 0;
        let mut off = self
            .lane_bests
            .iter()
            .position(|&(_, down, lane)| !on(down, lane));
        // every play on an empty board covers the star
        let layout = game_config.board_layout();
        let opened = self.opening && on(false, layout.star_row()) && on(true, layout.star_col());
        while !opened && off.is_none() && !self.lanes_exhausted {
            let params = &movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                    &self.initial_game_state.board_tiles,
                    game_config,
                    graphs,
                    klv,
                ),
                rack: &self.game_state.players[self.game_state.turn as usize].rack,
                max_gen: 1,
                num_exchanges_by_this_player: i16::MAX,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            };
            let (rows, cols) = (!self.lane_rows_taken, !self.lane_cols_taken);
            match census {
                Some(census) => self.move_generator.gen_best_steered(
                    params,
                    (rows, cols),
                    &movegen::Steer {
                        census,
                        touched_rows: 0,
                        touched_cols: 0,
                    },
                )?,
                None => {
                    if !self.searcher.generate::<LEAN, _, _>(
                        &mut self.move_generator,
                        params,
                        (Some((rows, cols)), None),
                    )? {
                        return Ok(None);
                    }
                }
            }
            // the next generation forgets this one's refusal
            self.searcher.out_of_memory |= self.move_generator.out_of_memory();
            if !self.start_board.is_of(&self.initial_game_state.board_tiles) {
                self.move_generator.save_board_state(&mut self.start_board);
            }
            let best = best_of(&self.move_generator)?;
            match best.play {
                movegen::Play::Place { down, lane, .. } => {
                    if down {
                        self.lane_cols_taken |= 1 << lane;
                    } else {
                        self.lane_rows_taken |= 1 << lane;
                    }
                    let copy = (self.lane_bests.room_for(&self.room, 1))
                        .then(|| self.room.take(endgame::play_bytes(&best.play)))
                        .flatten();
                    if copy.is_none() {
                        self.lanes_exhausted = true;
                        break;
                    }
                    self.lane_bests.push((best.clone(), down, lane));
                    drop(copy);
                    if !on(down, lane) {
                        off = Some(self.lane_bests.len() - 1);
                    }
                }
                movegen::Play::Exchange { .. } => self.lanes_exhausted = true,
            }
        }
        if T::ANY {
            return self.termed_reply_at_ply_one::<LEAN, _, _, _>(
                game_config,
                graphs,
                klv,
                off,
                term,
            );
        }
        let params = &movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                &self.game_state.board_tiles,
                game_config,
                graphs,
                klv,
            ),
            rack: &self.game_state.players[self.game_state.turn as usize].rack,
            max_gen: 1,
            num_exchanges_by_this_player: if self.num_sim_plies == 0 && !M::exchanges_past_plies() {
                game_config.exchanges_allowed_per_player()
            } else {
                self.game_state.players[self.game_state.turn as usize].num_exchanges
            },
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        let floor = off.map(|i| self.lane_bests[i].0.equity);
        if !self.searcher.generate::<LEAN, _, _>(
            &mut self.move_generator,
            params,
            (Some((rows, cols)), floor),
        )? {
            return Ok(None);
        }
        let masked = best_of(&self.move_generator)?;
        let forced_pass =
            matches!(masked.play, movegen::Play::Exchange { ref tiles } if tiles.is_empty());
        let chosen = match off {
            Some(i) if forced_pass || self.lane_bests[i].0 < *masked => &self.lane_bests[i].0,
            _ => masked,
        };
        let mut reply = movegen::ValuedMove {
            equity: chosen.equity,
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
        };
        copy_within(&self.room, &mut reply.play, &chosen.play);
        Ok(Some(reply))
    }

    // reply_at_ply_one where a game infers by rack. What is found on a lane
    // the zone leaves alone, or not found, holds for the iteration's other
    // candidates
    fn reply_by_rack<const LEAN: bool, N: kwg::Node, L: kwg::Node>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
    ) -> error::Returns<Option<movegen::ValuedMove>> {
        let copied = |room: &endgame::Room, from: &movegen::ValuedMove| {
            let mut to = movegen::ValuedMove {
                equity: from.equity,
                play: movegen::Play::Exchange {
                    tiles: [][..].into(),
                },
            };
            copy_within(room, &mut to.play, &from.play);
            to
        };
        let dim = game_config.board_layout().dim();
        let (rows, cols) = zone::zone_lanes_on_board(
            dim,
            &zone::footprint_on_board(dim, &self.initial_game_state.board_tiles, candidate_play)
                .zone,
        );
        let places = (rows, cols) != (0, 0);
        if !places && let Some(reply) = &self.start_reply {
            return Ok(Some(copied(&self.room, reply)));
        }
        let on = |down: bool, lane: i8| ((if down { cols } else { rows }) >> lane) & 1 != 0;
        let off = (self.lane_bests.iter().enumerate())
            .filter(|&(_, &(_, down, lane))| !on(down, lane))
            .min_by(|(_, (a, ..)), (_, (b, ..))| a.cmp(b))
            .map(|(i, _)| i);
        let state = &self.game_state;
        let (bag, player) = (state.bag.len(), &state.players[state.turn as usize]);
        let floor = off.map(|i| self.lane_bests[i].0.equity);
        let least = floor.map_or(i32::MIN, |floor| floor.raw()).max(
            self.best_exchange
                .filter(|&(_, tiles)| tiles <= bag && game_config.bag_allows_exchange(bag))
                .map_or(i32::MIN, |(equity, _)| equity),
        );
        // every play on an empty board covers the star
        let layout = game_config.board_layout();
        let opened = self.opening && on(false, layout.star_row()) && on(true, layout.star_col());
        let (of_rows, of_cols) = self.lane_mosts.split_at_mut(dim.rows as usize);
        let may_hold = |mosts: &[(i32, usize)], searched: u128| {
            (0u32..)
                .zip(mosts)
                .filter(|&(lane, _)| !opened && searched >> lane & 1 == 0)
                .filter(|&(_, &(most, by))| match (off, self.lane_bests.get(by)) {
                    (Some(i), Some((by, ..))) => *by < self.lane_bests[i].0,
                    _ => most != i32::MIN && most >= least,
                })
                .fold(0, |lanes, (lane, _)| lanes | 1u128 << lane)
        };
        let left = (
            may_hold(of_rows, rows | self.lane_rows_taken),
            may_hold(of_cols, cols | self.lane_cols_taken),
        );
        let params = &movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                &state.board_tiles,
                game_config,
                graphs,
                klv,
            ),
            rack: &player.rack,
            max_gen: 1,
            num_exchanges_by_this_player: if self.num_sim_plies == 0 && !M::exchanges_past_plies() {
                game_config.exchanges_allowed_per_player()
            } else {
                player.num_exchanges
            },
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        let lanes = (rows | left.0, cols | left.1);
        if !self.searcher.generate::<LEAN, _, _>(
            &mut self.move_generator,
            params,
            (Some(lanes), floor),
        )? {
            return Ok(None);
        }
        let found = best_of(&self.move_generator)?;
        let equity = found.equity.raw();
        let (most, by, forced_pass) = match &found.play {
            // one worth less than was asked for may not be the best
            movegen::Play::Place { .. } if equity < least => {
                (least.saturating_sub(1), usize::MAX, false)
            }
            &movegen::Play::Place { down, lane, .. } if !on(down, lane) => {
                let copy = (self.lane_bests.room_for(&self.room, 1))
                    .then(|| self.room.take(endgame::play_bytes(&found.play)))
                    .flatten();
                if copy.is_some() {
                    self.lane_bests.push((found.clone(), down, lane));
                    if down {
                        self.lane_cols_taken |= 1 << lane;
                    } else {
                        self.lane_rows_taken |= 1 << lane;
                    }
                    (equity, self.lane_bests.len() - 1, false)
                } else {
                    (equity, usize::MAX, false)
                }
            }
            movegen::Play::Place { .. } => (equity, usize::MAX, false),
            // of equal equities, a placement is first
            movegen::Play::Exchange { tiles } if !tiles.is_empty() => {
                self.best_exchange = Some((equity, tiles.len()));
                (equity.max(least).saturating_sub(1), usize::MAX, false)
            }
            movegen::Play::Exchange { .. } => (least.saturating_sub(1), usize::MAX, true),
        };
        for (mosts, lanes) in [(of_rows, left.0), (of_cols, left.1)] {
            for (lane, of_lane) in mosts.iter_mut().enumerate() {
                if lanes >> lane & 1 != 0 {
                    *of_lane = (most, by);
                }
            }
        }
        let reply = match off {
            Some(i) if forced_pass || self.lane_bests[i].0 < *found => &self.lane_bests[i].0,
            _ => found,
        };
        let reply = copied(&self.room, reply);
        if !places {
            self.start_reply = Some(copied(&self.room, &reply));
        }
        Ok(Some(reply))
    }

    #[inline]
    fn termed_reply_at_ply_one<const LEAN: bool, N: kwg::Node, L: kwg::Node, T: RolloutTerm>(
        &mut self,
        game_config: &game_config::GameConfig,
        graphs: &'_ movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        off: Option<usize>,
        term: &T,
    ) -> error::Returns<Option<movegen::ValuedMove>> {
        let (board_after, reach) = &mut self.positional_buffers;
        let before = term.value_of(game_config, &self.game_state.board_tiles, reach);
        let off_termed = match off {
            Some(i) => {
                let off = &self.lane_bests[i].0;
                crate::glance::board_after(
                    game_config,
                    &self.game_state.board_tiles,
                    &off.play,
                    board_after,
                );
                let added = term.value_of(game_config, board_after, reach) - before;
                Some(off.equity.raw() as i64 + added)
            }
            None => None,
        };
        let floor = match off_termed {
            Some(termed) => {
                i32::try_from(termed - (self.positional_most - before)).unwrap_or(i32::MIN)
            }
            None => i32::MIN,
        };
        let params = &movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::of_arm::<LEAN>(
                &self.game_state.board_tiles,
                game_config,
                graphs,
                klv,
            ),
            rack: &self.game_state.players[self.game_state.turn as usize].rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: if self.num_sim_plies == 0 && !M::exchanges_past_plies() {
                game_config.exchanges_allowed_per_player()
            } else {
                self.game_state.players[self.game_state.turn as usize].num_exchanges
            },
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        };
        if !self.searcher.generate::<LEAN, _, _>(
            &mut self.move_generator,
            params,
            (Some((!0, !0)), Some(equity::Equity::new(floor))),
        )? {
            return Ok(None);
        }
        let (board_after, reach) = &mut self.positional_buffers;
        term.add_to_plays(
            game_config,
            &self.game_state.board_tiles,
            self.move_generator.plays_mut(),
            (board_after, reach),
        )?;
        let best = best_of(&self.move_generator)?;
        let mut reply = movegen::ValuedMove {
            equity: best.equity,
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
        };
        copy_within(&self.room, &mut reply.play, &best.play);
        Ok(Some(reply))
    }

    // the plies the last rollout played after its candidate, in order: as many
    // as it was prepared to play, fewer if the game ended, and more if the bag
    // emptied and it played the endgame out (those before a search of it)
    #[inline(always)]
    pub fn plies_played(&self) -> &[PlyPlayed] {
        &self.plies_played
    }

    pub(crate) fn keep_moves(&mut self) {
        self.keeps_moves = true;
    }

    // the move of each of plies_played, and the rack the first was played from
    pub(crate) fn moves_played(&self) -> (&[MovePlayed], &[u8]) {
        (&self.moves_played, &self.reply_rack)
    }

    #[cold]
    fn keep_move(
        &mut self,
        game_config: &game_config::GameConfig,
        play: &movegen::Play,
        ply: usize,
    ) {
        if ply == 1 {
            let rack = &self.game_state.current_player().rack;
            self.reply_rack.extend_from_slice(rack);
        }
        let through = match play {
            movegen::Play::Exchange { .. } => [][..].into(),
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            } => {
                let strider = game_config.board_layout().dim().lane(*down, *lane);
                let board = &self.game_state.board_tiles;
                let tiles = word.iter().zip(*idx..).map(|(&tile, i)| match tile {
                    0 => board[strider.at_in_lane(i)],
                    _ => 0,
                });
                tiles.collect::<Vec<_>>()[..].into()
            }
        };
        let play = play.clone();
        self.moves_played
            .push_in(&self.room, MovePlayed { play, through });
    }

    // the equity of the opponent's reply at ply 1 in the last rollout, as the
    // generator valued it: the best move of the rack it drew (unless an
    // emptying search picked another), which infer::reply_to weighs over every
    // rack. None when the rollout had no such reply: the opponents passing, or
    // the bag empty after the candidate.
    #[inline(always)]
    pub fn reply_equity(&self) -> Option<equity::Equity> {
        self.reply_equity
    }

    // the mover's score and last leave's value less the best opponent's: in a
    // game of more than two, the margin over whichever opponent is ahead
    #[inline(always)]
    pub fn final_equity_spread(&self) -> error::Returns<i32> {
        let mut best_opponent_equity = i32::MIN;
        for (i, player) in self.game_state.players.iter().enumerate() {
            if i != usize::from(self.initial_game_state.turn) {
                let opponent_equity = player
                    .score
                    .raw()
                    .checked_add(self.last_seen_leave_values[i])
                    .ok_or("score overflow")?;
                if opponent_equity > best_opponent_equity {
                    best_opponent_equity = opponent_equity;
                }
            }
        }
        let mut this_equity = self.game_state.players[self.initial_game_state.turn as usize]
            .score
            .raw()
            .checked_add(self.last_seen_leave_values[self.initial_game_state.turn as usize])
            .ok_or("score overflow")?;
        if best_opponent_equity != i32::MIN {
            this_equity = this_equity
                .checked_sub(best_opponent_equity)
                .ok_or("score overflow")?;
        }
        Ok(this_equity)
    }

    // final_equity_spread in its two parts, against the same opponent: the
    // mover's score less that opponent's, and the value of the leave the mover
    // last kept less theirs; the two sum to final_equity_spread
    #[inline(always)]
    pub fn final_spread_and_leaves(&self) -> error::Returns<(i32, i32)> {
        let mover = self.initial_game_state.turn as usize;
        let mut best_opponent: Option<(i32, usize)> = None;
        for (i, player) in self.game_state.players.iter().enumerate() {
            if i != mover {
                let opponent_equity = player
                    .score
                    .raw()
                    .checked_add(self.last_seen_leave_values[i])
                    .ok_or("score overflow")?;
                if best_opponent.is_none_or(|(best, _)| opponent_equity > best) {
                    best_opponent = Some((opponent_equity, i));
                }
            }
        }
        let score = self.game_state.players[mover].score.raw();
        let leave = self.last_seen_leave_values[mover];
        Ok(match best_opponent {
            Some((_, opponent)) => (
                score
                    .checked_sub(self.game_state.players[opponent].score.raw())
                    .ok_or("score overflow")?,
                leave
                    .checked_sub(self.last_seen_leave_values[opponent])
                    .ok_or("score overflow")?,
            ),
            None => (score, leave),
        })
    }

    #[inline(always)]
    pub fn compute_win_prob(
        &self,
        game_ended: bool,
        final_spread: i32,
        table: Option<&win_pct::WinPctTable>,
    ) -> error::Returns<f64> {
        Ok(if game_ended {
            match final_spread.signum() {
                1 => 1.0,
                -1 => 0.0,
                _ => 0.5,
            }
        } else {
            let bag = self.game_state.bag.len();
            let racks_total = self
                .game_state
                .players
                .iter()
                .map(|player| player.rack.len())
                .sum::<usize>();

            let my = self.game_state.players[self.initial_game_state.turn as usize]
                .rack
                .len();
            win_pct::win_prob(table, final_spread, bag, my, racks_total - my)?.0
        })
    }

    #[inline(always)]
    pub fn wants_win_prob(&self) -> bool {
        self.wants_win_prob
    }

    #[inline(always)]
    pub fn win_prob_weightage(&self) -> f64 {
        self.win_prob_weightage
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // a deal of a rack of 255 from 260 tiles unseen (more than a u8 counts):
    // the mover holds 255 A, the opponent 255 of the 255 B and 5 C the bag
    // holds the rest of, and a play of 5 tiles empties the bag; each deal's
    // chance is its draws over every draw, and they sum to 1
    #[test]
    fn a_deal_counts_more_than_255_tiles_unseen() {
        let alphabet = crate::alphabet::Alphabet::new_static_from_text(
            "? ? 0 0 0 0 0\nA a 255 1 1 0 0\nB b 255 1 0 0 0\nC c 5 1 0 0 0\n",
        )
        .unwrap();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            game_rules: game_config::GameRules::Classic,
            alphabet,
            board_layout: crate::board_layout::make_standard_board_layout(),
            rack_size: 255,
            num_played_bonus: game_config::make_num_played_bonus(&[]),
            num_players: 2,
            num_passes_to_end: 0,
            challenges_are_passes: false,
            num_zeros_to_end: 6,
            zeros_can_end_empty_board: true,
            exchanges_are_zeros: true,
            exchanges_allowed_per_player: i16::MAX,
            exchange_tile_limit: 7,
            going_out_doubles: true,
        });
        let mut game_state = game_state::GameState::new(&game_config);
        for (player, tile, count) in [(0, 1, 255), (1, 2, 255)] {
            for _ in 0..count {
                game_state.bag.remove_tile(tile).unwrap();
                game_state.players[player].rack.push(tile);
            }
        }
        assert_eq!(game_state.bag.len(), 5);
        let mut simmer = Simmer::with_rng(
            &game_config,
            DefaultRng::seed_from_u64(1),
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: true,
                exact_split: 0,
            },
        );
        let choices = SimChoices {
            num_sim_plies: 2,
            report_win_prob: true,
            kept_leaves: &[],
            packed: &[],
            opponents_pass: false,
        };
        t_prepare(&mut simmer, &game_config, &game_state, &choices).unwrap();
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 5,
            word: [1u8; 5][..].into(),
            score: equity::Equity::ZERO,
        };
        let deals = simmer.emptying_deals(&game_config, &play).unwrap();
        assert_eq!(deals, 6);
        let all = 260.0 * 259.0 * 258.0 * 257.0 * 256.0 / 120.0;
        let mut total = 0.0;
        // in the order of the counts: 5 C first
        for i in 0..6u8 {
            let c = 5 - i;
            let (rack, chance) = simmer.listed_deal(usize::from(i));
            assert_eq!(rack, [0, 0, 255 - c, c]);
            // C(255, 255 - c) C(5, c), the bag's 5 - c C and c B unseen by it
            let ways = super::choose_checked(255, u16::from(c)).unwrap() as f64
                * super::choose_checked(5, u16::from(c)).unwrap() as f64;
            assert!((chance - ways / all).abs() < 1e-12, "{c} {chance}");
            total += chance;
        }
        assert!((total - 1.0).abs() < 1e-12, "{total}");
    }

    // a deal of a rack of 255 from 510 tiles unseen, its ways past a u128: the
    // mover holds 255 A, the opponent 255 of the 255 B and 255 C the bag holds
    // the rest of, and a play of 255 tiles empties the bag
    #[test]
    fn a_deal_whose_ways_pass_a_u128_is_weighed_by_their_logs() {
        let alphabet = crate::alphabet::Alphabet::new_static_from_text(
            "? ? 0 0 0 0 0\nA a 255 1 1 0 0\nB b 255 1 0 0 0\nC c 255 1 0 0 0\n",
        )
        .unwrap();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            game_rules: game_config::GameRules::Classic,
            alphabet,
            board_layout: crate::board_layout::make_standard_board_layout(),
            rack_size: 255,
            num_played_bonus: game_config::make_num_played_bonus(&[]),
            num_players: 2,
            num_passes_to_end: 0,
            challenges_are_passes: false,
            num_zeros_to_end: 6,
            zeros_can_end_empty_board: true,
            exchanges_are_zeros: true,
            exchanges_allowed_per_player: i16::MAX,
            exchange_tile_limit: 7,
            going_out_doubles: true,
        });
        let mut game_state = game_state::GameState::new(&game_config);
        for (player, tile, count) in [(0, 1, 255), (1, 2, 255)] {
            for _ in 0..count {
                game_state.bag.remove_tile(tile).unwrap();
                game_state.players[player].rack.push(tile);
            }
        }
        assert_eq!(game_state.bag.len(), 255);
        let mut simmer = Simmer::with_rng(
            &game_config,
            DefaultRng::seed_from_u64(1),
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: true,
                exact_split: 0,
            },
        );
        let choices = SimChoices {
            num_sim_plies: 2,
            report_win_prob: true,
            kept_leaves: &[],
            packed: &[],
            opponents_pass: false,
        };
        t_prepare(&mut simmer, &game_config, &game_state, &choices).unwrap();
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 5,
            word: [1u8; 255][..].into(),
            score: equity::Equity::ZERO,
        };
        let deals = simmer.emptying_deals(&game_config, &play).unwrap();
        assert_eq!(deals, 256);
        // C(255, 255 - c) C(255, c) over C(510, 255), about 1e152 ways in all:
        // each deal's chance from the logs, symmetric in B and C
        let ln = |n: u32, k: u32| -> f64 {
            (0..k)
                .map(|i| f64::from(n - i).ln() - f64::from(i + 1).ln())
                .sum()
        };
        let mut total = 0.0;
        for i in 0..256u32 {
            let c = 255 - i as u8;
            let (rack, chance) = simmer.listed_deal(i as usize);
            assert_eq!(rack, [0, 0, 255 - c, c]);
            let want = (2.0 * ln(255, u32::from(c)) - ln(510, 255)).exp();
            assert!((chance - want).abs() <= 1e-9 * want, "{c} {chance} {want}");
            let mirror = simmer.listed_deal(255 - i as usize).1;
            assert!((chance - mirror).abs() <= 1e-9 * chance, "{c}");
            total += chance;
        }
        assert!((total - 1.0).abs() < 1e-9, "{total}");
    }

    // the tests call Simmer's #[inline(always)] entry points through these,
    // built once each (not inlined into every test, whose codegen it was)
    fn t_prepare<R: rand::Rng + SeedableRng + CopyState>(
        simmer: &mut Simmer<R>,
        game_config: &game_config::GameConfig,
        game_state: &game_state::GameState,
        choices: &SimChoices<'_>,
    ) -> error::Returns<()> {
        simmer.prepare(game_config, game_state, choices)
    }

    fn t_prepare_iteration<R: rand::Rng + SeedableRng + CopyState>(
        simmer: &mut Simmer<R>,
        at: Option<f64>,
    ) -> error::Returns<()> {
        simmer.prepare_iteration(at)
    }

    fn t_simulate<R: rand::Rng + SeedableRng + CopyState, N: kwg::Node, L: kwg::Node>(
        simmer: &mut Simmer<R>,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
    ) -> error::Returns<bool> {
        simmer.simulate(game_config, graphs, klv, candidate_play)
    }

    fn t_simulate_lean<R: rand::Rng + SeedableRng + CopyState, N: kwg::Node, L: kwg::Node>(
        simmer: &mut Simmer<R>,
        game_config: &game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        klv: &klv::Klv<L>,
        candidate_play: &movegen::Play,
    ) -> error::Returns<bool> {
        simmer.simulate_lean(game_config, graphs, klv, candidate_play)
    }
    use crate::anagrams;

    #[test]
    #[inline]
    fn exchanging_rollout_leaves_shared_rng_untouched() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(3);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);

        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        simmer.reseed(99);
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 0,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        t_prepare_iteration(&mut simmer, None).unwrap();

        let exchanged =
            simmer.initial_game_state.players[simmer.initial_game_state.turn as usize].rack[0];
        let candidate = movegen::Play::Exchange {
            tiles: [exchanged][..].into(),
        };

        let shared_state = simmer.rng.clone();

        t_simulate(
            &mut simmer,
            &game_config,
            &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            &klv,
            &candidate,
        )
        .unwrap();
        let rack_after_first = simmer.game_state.players[simmer.initial_game_state.turn as usize]
            .rack
            .clone();

        assert_eq!(simmer.rng, shared_state);

        t_simulate(
            &mut simmer,
            &game_config,
            &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            &klv,
            &candidate,
        )
        .unwrap();
        let rack_after_second = simmer.game_state.players[simmer.initial_game_state.turn as usize]
            .rack
            .clone();
        assert_eq!(simmer.rng, shared_state);
        assert_eq!(rack_after_first, rack_after_second);
    }

    #[test]
    #[inline]
    fn win_prob_unfinished_hits_sigmoid_prob_at_the_crafted_lead() {
        let lead_points = 30.0 + 10.0;
        let lead_millipoints = (lead_points * f64::from(equity::SCALE)) as i32;
        assert!((win_prob_unfinished(lead_millipoints, 10) - 0.9).abs() < 1e-9);
        assert!((win_prob_unfinished(-lead_millipoints, 10) - (1.0 - 0.9)).abs() < 1e-9);
        assert_eq!(win_prob_unfinished(0, 10), 0.5);
    }

    // the next player's racks over iterations 1..=n of one decision, each
    // iteration seeded by its index; stratified tells how they are drawn
    #[inline]
    fn next_player_racks(n: u64, stratified: bool) -> (Vec<Vec<u8>>, Vec<u8>) {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(5);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        let pristine = simmer.prepared_state().clone();
        let player = (game_state.turn as usize + 1) % game_state.players.len();
        let unseen = game_state
            .bag
            .as_slice()
            .iter()
            .chain(game_state.players[player].rack.iter())
            .copied()
            .collect::<Vec<_>>();
        let racks = (1..=n)
            .map(|sim_iter| {
                simmer.restore_prepared(&pristine);
                simmer.reseed(sim_iter);
                t_prepare_iteration(
                    &mut simmer,
                    stratified.then(|| crate::move_picker::stratum_at(11, sim_iter)),
                )
                .unwrap();
                let state = &simmer.initial_game_state;
                let mut all = state.bag.as_slice().to_vec();
                for player in &state.players {
                    all.extend_from_slice(&player.rack);
                }
                all.sort_unstable();
                let mut canonical = (0..game_config.alphabet().len())
                    .flat_map(|tile| {
                        std::iter::repeat_n(tile, game_config.alphabet().freq(tile) as usize)
                    })
                    .collect::<Vec<_>>();
                for &tile in game_state.board_tiles.iter() {
                    if tile != 0 {
                        let tile = if tile & 0x80 != 0 { 0 } else { tile };
                        let at = canonical.iter().position(|&t| t == tile).unwrap();
                        canonical.remove(at);
                    }
                }
                assert_eq!(all, canonical, "{sim_iter}");
                state.players[player].rack.clone()
            })
            .collect();
        (racks, unseen)
    }

    #[inline]
    fn blanks_on(rack: &[u8]) -> usize {
        rack.iter().filter(|&&tile| tile == 0).count()
    }

    #[test]
    #[inline]
    fn stratified_racks_keep_every_tile_and_its_chance() {
        let n = 2048;
        let (racks, unseen) = next_player_racks(n, true);
        let draws = 7.0;
        assert!(racks.iter().all(|rack| rack.len() == 7));
        assert!(blanks_on(&unseen) > 0);
        for tile in 0..27u8 {
            let counts = racks
                .iter()
                .map(|rack| rack.iter().filter(|&&t| t == tile).count() as f64)
                .collect::<Vec<_>>();
            let mean = counts.iter().sum::<f64>() / n as f64;
            let copies = unseen.iter().filter(|&&t| t == tile).count() as f64;
            let p = copies / unseen.len() as f64;
            let expected = draws * p;
            let se = (draws * p * (1.0 - p) / n as f64).sqrt();
            assert!(
                (mean - expected).abs() <= 4.0 * se + 1e-9,
                "{tile} {mean} {expected} {se}"
            );
        }
    }

    #[test]
    #[inline]
    fn stratified_racks_meet_each_blank_count_by_its_chance() {
        let n = 512;
        let (racks, unseen) = next_player_racks(n, true);
        let (blanks, unseen) = (blanks_on(&unseen), unseen.len());
        let choose = |n: usize, k: usize| -> f64 {
            (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
        };
        let chance =
            |k: usize| choose(blanks, k) * choose(unseen - blanks, 7 - k) / choose(unseen, 7);
        let mut met = vec![0usize; blanks + 1];
        for (i, rack) in racks.iter().enumerate() {
            met[blanks_on(rack)] += 1;
            for (k, &count) in met.iter().enumerate() {
                let fair = (i + 1) as f64 * chance(k);
                assert!((count as f64 - fair).abs() <= 3.0, "{i} {k} {count} {fair}");
            }
        }
    }

    #[test]
    #[inline]
    fn stratified_racks_vary_less_by_their_blanks_than_plain_ones() {
        let spread = |stratified: bool| {
            let (racks, _) = next_player_racks(2048, stratified);
            let means = racks
                .chunks(64)
                .map(|window| {
                    window.iter().map(|rack| blanks_on(rack)).sum::<usize>() as f64 / 64.0
                })
                .collect::<Vec<_>>();
            let mean = means.iter().sum::<f64>() / means.len() as f64;
            means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / means.len() as f64
        };
        let (stratified, plain) = (spread(true), spread(false));
        assert!(stratified * 4.0 < plain, "{stratified} {plain}");
    }

    #[inline]
    fn prepared_simmer() -> (Simmer, usize, usize, usize) {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(1);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        let bag = simmer.game_state.bag.len();
        let turn = simmer.initial_game_state.turn as usize;
        let my = simmer.game_state.players[turn].rack.len();
        let total: usize = simmer
            .game_state
            .players
            .iter()
            .map(|player| player.rack.len())
            .sum();
        (simmer, bag, my, total - my)
    }

    #[test]
    #[inline]
    fn table_source_uses_table_where_sampled_else_sigmoid() {
        let (simmer, bag, my, opp) = prepared_simmer();

        let final_spread = 40 * equity::SCALE;
        let sigmoid = win_prob_unfinished(final_spread, bag + my + opp);
        assert!(sigmoid < 0.99, "sigmoid {sigmoid} unexpectedly saturated");

        let mut acc = win_pct::WinPctAccumulator::new();
        for &v in &[-5, 5] {
            acc.record(bag, my, opp, 0, v).unwrap();
        }
        let table = acc.finalize().unwrap();
        let got = simmer
            .compute_win_prob(false, final_spread, Some(&table))
            .unwrap();
        assert_eq!(got, 1.0, "table value should be used at the sampled key");

        let mut acc_other = win_pct::WinPctAccumulator::new();
        for &v in &[-5, 5] {
            acc_other.record(bag + 1, my, opp, 0, v).unwrap();
        }
        let table_other = acc_other.finalize().unwrap();
        let fell_back = simmer
            .compute_win_prob(false, final_spread, Some(&table_other))
            .unwrap();
        assert_eq!(
            fell_back, sigmoid,
            "absent key should fall back to the sigmoid"
        );
    }

    #[test]
    #[inline]
    fn in_a_game_of_three_the_spread_is_over_the_opponent_ahead_by_equity() {
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_players = 3;
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(1);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.players[0].score = equity::Equity::new(300 * equity::SCALE);
        game_state.players[1].score = equity::Equity::new(250 * equity::SCALE);
        game_state.players[2].score = equity::Equity::new(270 * equity::SCALE);
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        assert_eq!(simmer.initial_game_state.turn, 0);
        assert_eq!(simmer.initial_score_spread, 30 * equity::SCALE);
        simmer.last_seen_leave_values[0] = 5 * equity::SCALE;
        simmer.last_seen_leave_values[1] = 30 * equity::SCALE;
        simmer.last_seen_leave_values[2] = 0;
        assert_eq!(simmer.final_equity_spread().unwrap(), 25 * equity::SCALE);
        assert_eq!(
            simmer.final_spread_and_leaves().unwrap(),
            (50 * equity::SCALE, -25 * equity::SCALE)
        );
    }

    #[test]
    #[inline]
    fn final_spread_and_leaves_sum_to_final_equity_spread() {
        let (mut simmer, _, _, _) = prepared_simmer();
        let turn = simmer.initial_game_state.turn as usize;
        simmer.game_state.players[turn].score = equity::Equity::new(300 * equity::SCALE);
        simmer.game_state.players[1 - turn].score = equity::Equity::new(250 * equity::SCALE);
        simmer.last_seen_leave_values[turn] = 5 * equity::SCALE;
        simmer.last_seen_leave_values[1 - turn] = 12 * equity::SCALE;
        assert_eq!(
            simmer.final_spread_and_leaves().unwrap(),
            (50 * equity::SCALE, -7 * equity::SCALE)
        );
        assert_eq!(simmer.final_equity_spread().unwrap(), 43 * equity::SCALE);
    }

    // the bag emptied onto the board: the mover holds A and B (4 points) and
    // the opponent Q (10 points); every other tile, a blank as A among them,
    // is on the board, so the generator, which counts the bag from the board,
    // knows the bag is empty
    fn a_bag_emptied_onto_the_board(
        game_config: &game_config::GameConfig,
    ) -> game_state::GameState {
        let alphabet = game_config.alphabet();
        let mut game_state = game_state::GameState::new(game_config);
        game_state.players[0].rack.extend_from_slice(&[1, 2]);
        game_state.players[1].rack.push(17);
        let mut tally = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for player in game_state.players.iter() {
            for &tile in player.rack.iter() {
                tally[tile as usize] -= 1;
            }
        }
        let mut square = 0;
        for (tile, &count) in (0u8..).zip(tally.iter()) {
            for _ in 0..count {
                game_state.board_tiles[square] = if tile == 0 { 0x81 } else { tile };
                square += 1;
            }
        }
        game_state.bag.set_from_iter(std::iter::empty());
        game_state
    }

    #[test]
    #[inline]
    fn a_rollout_plays_the_endgame_out_once_the_bag_is_empty() {
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let game_state = a_bag_emptied_onto_the_board(&game_config);
        // the mover holds A and B (4 points), the opponent Q (10 points)
        assert_eq!(
            alphabet.rack_score(&game_state.players[0].rack),
            equity::Points::new(4)
        );
        assert_eq!(
            alphabet.rack_score(&game_state.players[1].rack),
            equity::Points::new(10)
        );

        // with no words, every ply passes, past the two-ply horizon, until the
        // sixth scoreless turn in a row ends the game
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        simmer.reseed(5);
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        t_prepare_iteration(&mut simmer, None).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let game_ended = t_simulate(
            &mut simmer,
            &game_config,
            &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            &klv,
            &pass,
        )
        .unwrap();
        assert!(game_ended);
        assert_eq!(simmer.game_state.zero_turns, 6);

        // a game that ends on scoreless turns takes each player's own tiles
        // off their score, so the mover is ahead by 6 points
        assert_eq!(simmer.final_equity_spread().unwrap(), 6 * equity::SCALE);
    }

    #[test]
    #[inline]
    fn a_rollout_past_its_horizon_with_a_small_bag_ends_once_each_player_passes() {
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_passes_to_end = 0;
        rules.num_zeros_to_end = 0;
        let rack_size = game_config.rack_size() as usize;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        for (bag_len, played) in [(rack_size, 2), (rack_size + 1, 0)] {
            let mut game_state = a_bag_emptied_onto_the_board(&game_config);
            let on_board = game_state.board_tiles.iter().filter(|&&t| t != 0).count();
            let bag = game_state.board_tiles[on_board - bag_len..on_board].to_vec();
            game_state.board_tiles[on_board - bag_len..on_board].fill(0);
            game_state.bag.set_from_iter(bag);
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            simmer.reseed(5);
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 0,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            t_prepare_iteration(&mut simmer, None).unwrap();
            let game_ended = t_simulate(
                &mut simmer,
                &game_config,
                &crate::movegen::Vocab::bare(&kwg)
                    .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                &klv,
                &pass,
            )
            .unwrap();
            assert!(!game_ended, "{bag_len}");
            assert_eq!(simmer.plies_played().len(), played, "{bag_len}");
            assert!(
                simmer.plies_played().iter().all(|ply| ply.tiles == 0),
                "{bag_len}"
            );
            assert_eq!(simmer.game_state.bag.len(), bag_len, "{bag_len}");
        }
    }

    #[test]
    #[inline]
    fn a_reply_past_its_horizon_with_a_small_bag_never_exchanges() {
        // with no words each player could only exchange or pass; full racks
        // let the generator count the bag from the board
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_passes_to_end = 0;
        rules.num_zeros_to_end = 0;
        let rack_size = game_config.rack_size() as usize;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut game_state = a_bag_emptied_onto_the_board(&game_config);
        let on_board = game_state.board_tiles.iter().filter(|&&t| t != 0).count();
        let taken = on_board + 3 - 3 * rack_size..on_board;
        let mut tiles = game_state.board_tiles[taken.clone()].to_vec();
        game_state.board_tiles[taken].fill(0);
        game_state
            .bag
            .set_from_iter(tiles.split_off(2 * rack_size - 3));
        let opponent_tiles = tiles.split_off(rack_size - 2);
        game_state.players[0].rack.extend_from_slice(&tiles);
        game_state.players[1]
            .rack
            .extend_from_slice(&opponent_tiles);
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        simmer.reseed(5);
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 0,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        t_prepare_iteration(&mut simmer, None).unwrap();
        t_simulate(
            &mut simmer,
            &game_config,
            &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            &klv,
            &pass,
        )
        .unwrap();
        assert!(simmer.reply_equity().is_some());
        assert!(
            simmer
                .game_state
                .players
                .iter()
                .all(|player| player.num_exchanges == 0)
        );
    }

    #[test]
    #[inline]
    fn a_rollout_past_its_horizon_with_a_small_bag_plays_to_the_game_end() {
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let dim = game_config.board_layout().dim();
        let rack_size = game_config.rack_size() as usize;
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.players[0].rack.extend_from_slice(&[1, 2]);
        game_state.players[1].rack.push(17);
        let mut unseen = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                unseen.push(tile);
            }
        }
        for player in game_state.players.iter() {
            for &tile in player.rack.iter() {
                let at = unseen.iter().position(|&t| t == tile).unwrap();
                unseen.remove(at);
            }
        }
        let bag = unseen.split_off(unseen.len() - rack_size);
        let mut squares = (0..dim.rows)
            .step_by(2)
            .flat_map(|row| (0..dim.cols).map(move |col| dim.at_on_board(row, col)));
        for tile in unseen {
            game_state.board_tiles[squares.next().unwrap()] = if tile == 0 { 0x81 } else { tile };
        }
        game_state.bag.set_from_iter(bag);
        let letters = (1..alphabet.len()).collect::<Vec<_>>();
        let kwg = std::sync::Arc::new(kwg_of(&letters));
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        simmer.reseed(5);
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 0,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        t_prepare_iteration(&mut simmer, None).unwrap();
        let game_ended = t_simulate(
            &mut simmer,
            &game_config,
            &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            &klv,
            &pass,
        )
        .unwrap();
        assert!(game_ended);
        assert!(simmer.game_state.bag.is_empty());
        assert!(simmer.plies_played().len() > 1);
    }

    #[test]
    #[inline]
    fn a_rollout_with_no_horizon_ends_where_the_game_does() {
        // plies past any horizon, as many as there can be: with no words every
        // ply passes. Under the english rules the sixth scoreless turn in a
        // row ends the game. Under rules where passes never end a game, the
        // rollout stops once each player the generator moves has had to pass,
        // whatever its horizon: two plies after the candidate whichever way
        // the opponent passes. Each rack is valued as kept to the end with the
        // game not over: our A and B against the opponent's Q.
        let english = game_config::make_english_game_config();
        let mut endless = english.clone();
        let game_config::GameConfig::Static(rules) = &mut endless;
        rules.num_passes_to_end = 0;
        rules.num_zeros_to_end = 0;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        for (game_config, plies, opponents_pass, ended, played, zero_turns, spread) in [
            (&english, usize::MAX, false, true, 5, 6, 6),
            (&english, usize::MAX, true, true, 5, 6, 6),
            (&endless, usize::MAX, false, false, 2, 3, 12),
            (&endless, usize::MAX, true, false, 2, 3, 12),
            (&endless, 5, false, false, 2, 3, 12),
            (&endless, 0, true, false, 2, 3, 12),
        ] {
            let case = (plies, opponents_pass, ended);
            let game_state = a_bag_emptied_onto_the_board(game_config);
            let arm_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, game_config, false).unwrap());
            let mut simmer = Simmer::new(
                game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            simmer.reseed(5);
            t_prepare(
                &mut simmer,
                game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: plies,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass,
                },
            )
            .unwrap();
            t_prepare_iteration(&mut simmer, None).unwrap();
            let game_ended = t_simulate(
                &mut simmer,
                game_config,
                &crate::movegen::Vocab::bare(&kwg)
                    .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                &klv,
                &pass,
            )
            .unwrap();
            assert_eq!(game_ended, ended, "{case:?}");
            assert_eq!(simmer.plies_played().len(), played, "{case:?}");
            assert_eq!(simmer.game_state.zero_turns, zero_turns, "{case:?}");
            assert_eq!(
                simmer.final_equity_spread().unwrap(),
                spread * equity::SCALE,
                "{case:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn the_opponent_holds_every_unseen_tile_whatever_they_kept_once_the_bag_is_empty() {
        // the opponent's move drew the bag empty, so every tile the mover
        // cannot see is on the opponent's rack: a kept leave put back first,
        // and the refill after it, give them those tiles again, whichever
        // leave is drawn
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(2);
        game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
        game_state.bag.set_from_iter(std::iter::empty());
        let opponent = 1 - game_state.turn as usize;
        let mut held = game_state.players[opponent].rack.clone();
        held.sort_unstable();
        let others = (0..game_config.alphabet().len())
            .filter(|tile| !held.contains(tile))
            .collect::<Vec<_>>();
        let kept_leaves = [
            (held[..2].to_vec(), 1.0),
            (vec![others[0], others[1]], 1.0),
            (Vec::new(), 1.0),
        ];
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &kept_leaves,
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        for seed in 0..20 {
            simmer.reseed(seed);
            t_prepare_iteration(&mut simmer, None).unwrap();
            let mut rack = simmer.initial_game_state.players[opponent].rack.clone();
            rack.sort_unstable();
            assert_eq!(rack, held, "seed {seed}");
            assert!(simmer.initial_game_state.bag.is_empty(), "seed {seed}");
        }
    }

    // C(n, k) as a float, 0 when k > n
    #[inline]
    fn choose(n: usize, k: usize) -> f64 {
        if k > n {
            return 0.0;
        }
        (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
    }

    #[test]
    #[inline]
    fn the_opponent_redraws_from_the_whole_bag_whichever_player_decides() {
        // a player at an odd index draws from the bag's front, at an even
        // index from its back, so shuffling only one end would give one
        // player's opponent back much of the rack it held
        let game_config = game_config::make_english_game_config();
        for decider in 0..2u8 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(11);
            game_state.reset_and_draw_tiles_double_ended(&game_config, &mut deal_rng);
            game_state.turn = decider;
            let opponent = 1 - decider as usize;
            let held = game_state.players[opponent].rack.clone();
            let rack_size = held.len();

            // the expected overlap of a random rack from the unseen tiles with
            // the held rack: for each letter it holds k of, the mean of
            // min(drawn, k) over the chances of drawing each count of that
            // letter
            let mut unseen = vec![0usize; game_config.alphabet().len() as usize];
            for &tile in game_state.bag.as_slice().iter().chain(held.iter()) {
                unseen[tile as usize] += 1;
            }
            let total = unseen.iter().sum::<usize>();
            let mut expected = 0.0;
            for (tile, &copies) in unseen.iter().enumerate() {
                let k = held.iter().filter(|&&t| t as usize == tile).count();
                for x in 1..=rack_size {
                    expected +=
                        x.min(k) as f64 * choose(copies, x) * choose(total - copies, rack_size - x)
                            / choose(total, rack_size);
                }
            }

            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 4,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            let pristine = simmer.prepared_state().clone();
            let draws = 1000;
            let mut shared = 0;
            for seed in 0..draws {
                simmer.restore_prepared(&pristine);
                simmer.reseed(seed);
                t_prepare_iteration(&mut simmer, None).unwrap();
                let mut left = held.clone();
                for &tile in &simmer.initial_game_state.players[opponent].rack {
                    if let Some(pos) = left.iter().position(|&t| t == tile) {
                        left.swap_remove(pos);
                        shared += 1;
                    }
                }
            }
            let mean = f64::from(shared) / draws as f64;
            assert!(
                (mean - expected).abs() < 0.2,
                "player {decider} decides: the opponent's draws share {mean} of the rack it held, {expected} expected"
            );
        }
    }

    #[test]
    #[inline]
    fn the_opponent_keeps_a_leave_drawn_by_weight() {
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(11);
        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut deal_rng);
        let opponent = 1 - game_state.turn as usize;

        // two leaves of six unseen tiles each, one of vowels and one of
        // consonants, so one tile more cannot make either look like the other
        let mut unseen = vec![0u8; alphabet.len() as usize];
        for &tile in game_state
            .bag
            .as_slice()
            .iter()
            .chain(game_state.players[opponent].rack.iter())
        {
            unseen[tile as usize] += 1;
        }
        let six_of = |vowels: bool| {
            let mut leave = Vec::new();
            for tile in 1..alphabet.len() {
                if alphabet.is_vowel(tile) == vowels {
                    for _ in 0..unseen[tile as usize] {
                        if leave.len() < 6 {
                            leave.push(tile);
                        }
                    }
                }
            }
            assert_eq!(leave.len(), 6);
            leave
        };
        let (vowels, consonants) = (six_of(true), six_of(false));
        let holds = |rack: &[u8], leave: &[u8]| {
            let mut left = rack.to_vec();
            leave.iter().all(|tile| {
                left.iter()
                    .position(|t| t == tile)
                    .map(|pos| left.swap_remove(pos))
                    .is_some()
            })
        };

        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 4,
                report_win_prob: false,
                kept_leaves: &[(vowels.clone(), 3.0), (consonants.clone(), 1.0)],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        let pristine = simmer.prepared_state().clone();
        let (mut drew_vowels, mut drew_consonants) = (0, 0);
        for seed in 0..1000 {
            simmer.restore_prepared(&pristine);
            simmer.reseed(seed);
            t_prepare_iteration(&mut simmer, None).unwrap();
            let rack = &simmer.initial_game_state.players[opponent].rack;
            assert_eq!(rack.len(), 7);
            if holds(rack, &vowels) {
                drew_vowels += 1;
            } else if holds(rack, &consonants) {
                drew_consonants += 1;
            }
        }
        assert_eq!(drew_vowels + drew_consonants, 1000);
        // weighted three to one: 750 expected, with a standard deviation of
        // about 14
        assert!(
            (700..=800).contains(&drew_vowels),
            "the leave weighing 3 of 4 was drawn {drew_vowels} times in 1000"
        );

        // a new prepare forgets them
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 4,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        assert!(simmer.kept.is_empty());
    }

    // leaves set packed and shared deal as the same leaves set as a list do,
    // the simmer holding the packed ones without a copy; one of weight 0 among
    // them changes no draw
    #[test]
    #[inline]
    fn packed_kept_leaves_deal_as_a_list_of_them_does() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(11);
        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut deal_rng);
        let opponent = 1 - game_state.turn;
        let rack = game_state.players[opponent as usize].rack.clone();
        let listed = [
            (rack[..3].to_vec(), 2.0),
            (rack[3..5].to_vec(), 0.0),
            (rack[..1].to_vec(), 1.0),
            (rack[1..6].to_vec(), 0.5),
        ];
        let mut packed = infer::PackedLeaves::new();
        for (leave, weight) in &listed {
            packed.push(leave, *weight).unwrap();
        }
        let packed = std::sync::Arc::new(packed);
        let mut from_list = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut from_list,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 4,
                report_win_prob: false,
                kept_leaves: &listed,
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        let mut from_packed = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut from_packed,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 4,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[KeptLeaves {
                    player: opponent,
                    leaves: packed.clone(),
                    racks: None,
                }],
                opponents_pass: false,
            },
        )
        .unwrap();
        assert_eq!(std::sync::Arc::strong_count(&packed), 2);
        let pristine = from_list.prepared_state().clone();
        for seed in 0..200 {
            for simmer in [&mut from_list, &mut from_packed] {
                simmer.restore_prepared(&pristine);
                simmer.reseed(seed);
                t_prepare_iteration(simmer, None).unwrap();
            }
            assert_eq!(
                from_packed.initial_game_state.players[opponent as usize].rack,
                from_list.initial_game_state.players[opponent as usize].rack,
                "{seed}"
            );
        }
        // leaves of no weight at all leave the player dealt from the bag alone
        let mut weightless = infer::PackedLeaves::new();
        weightless.push(&rack[..2], 0.0).unwrap();
        t_prepare(
            &mut from_packed,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 4,
                report_win_prob: false,
                kept_leaves: &[],
                packed: &[KeptLeaves {
                    player: opponent,
                    leaves: std::sync::Arc::new(weightless),
                    racks: None,
                }],
                opponents_pass: false,
            },
        )
        .unwrap();
        assert!(from_packed.kept.is_empty());
    }

    // in a game of one, the ply after a candidate is the mover's own, on the
    // rack its candidate left it: each candidate of an iteration rolls out as
    // it does in an iteration of its own
    #[test]
    fn a_player_alone_plays_on_from_the_rack_its_candidate_left() {
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_players = 1;
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let vocab = crate::movegen::Vocab::bare(&kwg)
            .with_tables(Some(std::sync::Arc::new(anagrams::ArmTables::None)));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.reset_and_draw_tiles(&game_config, &mut DefaultRng::seed_from_u64(1));
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        field
            .gen_moves_unfiltered_lean(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &vocab,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 20,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })
            .unwrap();
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        let begin = |simmer: &mut Simmer| {
            let choices = SimChoices {
                num_sim_plies: 3,
                report_win_prob: false,
                kept_leaves: &[(vec![1], 1.0)],
                packed: &[],
                opponents_pass: false,
            };
            t_prepare(simmer, &game_config, &game_state, &choices).unwrap();
            simmer.reseed(5);
            t_prepare_iteration(simmer, None).unwrap();
        };
        let rolled = |simmer: &mut Simmer, play| {
            t_simulate_lean(simmer, &game_config, &vocab, &klv, play).unwrap();
            (
                simmer.plies_played().to_vec(),
                simmer.final_equity_spread().unwrap(),
            )
        };
        let mut alone = Vec::new();
        for candidate in &field.plays {
            begin(&mut simmer);
            alone.push(rolled(&mut simmer, &candidate.play));
        }
        begin(&mut simmer);
        for (candidate, alone) in field.plays.iter().zip(&alone) {
            let (plies, spread) = rolled(&mut simmer, &candidate.play);
            assert_eq!(spread, alone.1);
            assert!(
                (plies.iter().zip(&alone.0)).all(|(a, b)| (a.score, a.tiles) == (b.score, b.tiles))
            );
        }
        assert!(alone.len() > 10);
    }

    #[test]
    #[inline]
    fn each_player_keeps_the_leave_set_for_it_in_a_game_of_three() {
        // in a game of three, prepare's leaves are the next player's; packed
        // gives the other one its own. Each is dealt its known tiles first,
        // every iteration, the mover's rack untouched
        let mut game_config = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut game_config;
        rules.num_players = 3;
        let alphabet = game_config.alphabet();
        // the mover holds A to G; every other tile is unseen, the other two
        // players dealt seven of them each
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.players[0].rack.extend(1..=7);
        let mut tally = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for &tile in &game_state.players[0].rack {
            tally[tile as usize] -= 1;
        }
        game_state.bag.set_from_iter(
            (0u8..)
                .zip(tally.iter())
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        for player in 1..3 {
            game_state
                .bag
                .replenish(&mut game_state.players[player].rack, 7, player);
        }
        let holds = |rack: &[u8], tiles: &[u8]| {
            let mut left = rack.to_vec();
            tiles.iter().all(|tile| {
                left.iter()
                    .position(|t| t == tile)
                    .map(|pos| left.swap_remove(pos))
                    .is_some()
            })
        };
        // the next player may have kept three Zs, of which the game has one;
        // the player after it a Q and a J, one each
        let (next, after) = (vec![26u8, 26, 26], vec![17u8, 10]);
        let mut simmer = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        t_prepare(
            &mut simmer,
            &game_config,
            &game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &[(next, 1.0)],
                packed: &[KeptLeaves::listed(2, &[(after.clone(), 1.0)])],
                opponents_pass: false,
            },
        )
        .unwrap();
        for seed in 0..50 {
            simmer.reseed(seed);
            t_prepare_iteration(&mut simmer, None).unwrap();
            let players = &simmer.initial_game_state.players;
            assert_eq!(players[0].rack, [1, 2, 3, 4, 5, 6, 7], "seed {seed}");
            assert_eq!(players[1].rack.len(), 7, "seed {seed}");
            assert_eq!(players[2].rack.len(), 7, "seed {seed}");
            assert!(holds(&players[1].rack, &[26]), "seed {seed}");
            assert!(holds(&players[2].rack, &after), "seed {seed}");
        }
    }

    // every word of two or three tiles over the letters given
    #[inline]
    fn kwg_of(letters: &[u8]) -> kwg::Kwg<kwg::Node24> {
        let mut words = Vec::new();
        for &a in letters {
            for &b in letters {
                words.push([a, b][..].into());
                for &c in letters {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let bytes = crate::build::build(
            crate::build::BuildContent::Gaddawg,
            crate::build::BuildLayout::Wolges,
            crate::build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap()
    }

    // the move a whole generation keeps for the side to move
    #[inline]
    fn whole_reply<M: movegen::Moves>(
        generator: &mut M,
        game_config: &game_config::GameConfig,
        kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>,
        arm_tables: &std::sync::Arc<anagrams::ArmTables>,
        klv: &klv::Klv<kwg::Node24>,
        game_state: &game_state::GameState,
    ) -> movegen::ValuedMove {
        generator
            .gen_best::<false, _, _>(
                &movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        game_config,
                        &crate::movegen::Vocab::bare(kwg)
                            .with_tables(Some(std::sync::Arc::clone(arm_tables))),
                        klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 1,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                },
                None,
            )
            .unwrap();
        generator.plays()[0].clone()
    }

    #[test]
    #[inline]
    fn the_reply_at_ply_one_is_the_whole_generations() {
        // on the board after each candidate of a wide field, the opponent's
        // reply found lane by lane is the one a whole generation keeps: from
        // the start of a game and from boards a few plies in, under racks with
        // blanks, exchanges and a pass among the candidates
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut whole = movegen::KurniaMoveGenerator::new(&game_config);
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut checked, mut reused, mut from_lanes) = (0usize, 0usize, 0usize);
        let term = PositionalTerm::parse("3 1 1 -40\n2 1 1 -25\n1 3 1 -10\n1 2 1 5\n").unwrap();
        let (mut board_after, mut reach, mut termed_differs) = (Vec::new(), Vec::new(), 0usize);
        for seed in 0..6u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            for _ in 0..(seed % 6) {
                let play = whole_reply(
                    &mut whole,
                    &game_config,
                    &kwg,
                    &arm_tables,
                    &klv,
                    &game_state,
                );
                game_state
                    .play(&game_config, &mut deal_rng, &play.play)
                    .unwrap();
                game_state.next_turn().unwrap();
            }
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            simmer.reseed(seed);
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 2,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            t_prepare_iteration(&mut simmer, None).unwrap();
            simmer.positional_most = term.most(&game_config);
            let initial = simmer.initial_game_state.clone();
            field
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &initial.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                        &klv,
                    ),
                    rack: &initial.current_player().rack,
                    max_gen: 30,
                    num_exchanges_by_this_player: initial.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let candidates = field
                .plays
                .iter()
                .map(|m| m.play.clone())
                .collect::<Vec<_>>();
            for candidate in &candidates {
                simmer.game_state.clone_from(&initial);
                let mut rng = simmer.rng.copy_state();
                simmer
                    .game_state
                    .play(&game_config, &mut rng, candidate)
                    .unwrap();
                if !matches!(
                    simmer
                        .game_state
                        .check_game_ended(&game_config, &mut simmer.final_scores)
                        .unwrap(),
                    game_state::CheckGameEnded::NotEnded
                ) {
                    continue;
                }
                simmer.game_state.next_turn().unwrap();
                if infer::bag_size(&simmer.game_state.board_tiles, &game_config) <= 0 {
                    continue;
                }
                let reply = simmer
                    .reply_at_ply_one::<false, _, _, _>(
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                        &klv,
                        candidate,
                        (None, &()),
                    )
                    .unwrap()
                    .unwrap();
                let want = whole_reply(
                    &mut whole,
                    &game_config,
                    &kwg,
                    &arm_tables,
                    &klv,
                    &simmer.game_state,
                );
                let termed = simmer
                    .reply_at_ply_one::<false, _, _, _>(
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                        &klv,
                        candidate,
                        (None, &term),
                    )
                    .unwrap()
                    .unwrap();
                whole
                    .gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &movegen::BoardSnapshot::new(
                            &simmer.game_state.board_tiles,
                            &game_config,
                            &crate::movegen::Vocab::bare(&kwg)
                                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                            &klv,
                        ),
                        rack: &simmer.game_state.current_player().rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: simmer
                            .game_state
                            .current_player()
                            .num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    })
                    .unwrap();
                term.add_to_plays(
                    &game_config,
                    &simmer.game_state.board_tiles,
                    &mut whole.plays,
                    (&mut board_after, &mut reach),
                )
                .unwrap();
                let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
                let snapshot = movegen::BoardSnapshot::new(
                    &simmer.game_state.board_tiles,
                    &game_config,
                    &vocab_view,
                    &klv,
                );
                assert!(
                    reply == want,
                    "seed {seed}: {} against {}",
                    reply.play.fmt(&snapshot).unwrap(),
                    want.play.fmt(&snapshot).unwrap()
                );
                assert!(
                    termed == whole.plays[0],
                    "seed {seed}: {} against {}",
                    termed.play.fmt(&snapshot).unwrap(),
                    whole.plays[0].play.fmt(&snapshot).unwrap()
                );
                termed_differs += (termed != reply) as usize;
                checked += 1;
                if simmer.lane_bests.iter().any(|(m, _, _)| *m == reply) {
                    reused += 1;
                }
            }
            from_lanes += simmer.lane_bests.len();
        }
        assert!(checked > 150, "{checked} checked");
        assert!(reused > 50, "{reused} replies came from the lanes");
        assert!(from_lanes > 6, "{from_lanes} lane-bests found");
        assert!(termed_differs > 0, "the term changed no reply");
    }

    #[test]
    #[inline]
    fn a_lean_rollout_moves_as_the_full_one() {
        // the same rollouts, move for move, from the start of a game and from
        // boards a few plies in, over a wide field and several draws: the full
        // arm with anagram tables, as the bins run it, and the lean arm with
        // none, as the wasm does
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut whole = movegen::KurniaMoveGenerator::new(&game_config);
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut checked = 0usize;
        for seed in 0..12u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            for _ in 0..(seed % 6) {
                let play = whole_reply(
                    &mut whole,
                    &game_config,
                    &kwg,
                    &arm_tables,
                    &klv,
                    &game_state,
                );
                game_state
                    .play(&game_config, &mut deal_rng, &play.play)
                    .unwrap();
                game_state.next_turn().unwrap();
            }
            field
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 30,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let mut full = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            let mut lean = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut full,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 2,
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            t_prepare(
                &mut lean,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 2,
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            let pristine = full.prepared_state().clone();
            for iteration in 0..4 {
                for simmer in [&mut full, &mut lean] {
                    simmer.restore_prepared(&pristine);
                    simmer.reseed(seed * 100 + iteration);
                    t_prepare_iteration(simmer, None).unwrap();
                }
                for candidate in field.plays.iter().map(|m| &m.play) {
                    let ended = t_simulate(
                        &mut full,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                        &klv,
                        candidate,
                    )
                    .unwrap();
                    let lean_ended = t_simulate_lean(
                        &mut lean,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                        &klv,
                        candidate,
                    )
                    .unwrap();
                    assert_eq!(ended, lean_ended, "seed {seed}");
                    assert_eq!(
                        full.final_equity_spread().unwrap(),
                        lean.final_equity_spread().unwrap(),
                        "seed {seed}"
                    );
                    assert_eq!(
                        full.game_state.board_tiles, lean.game_state.board_tiles,
                        "seed {seed}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "{checked} checked");
    }

    #[test]
    #[inline]
    fn a_rollout_keeps_each_ply_it_played() {
        // after a rollout that did not end the game, each player's score is
        // its score before, plus the candidate's for the mover, plus the plies
        // kept for that player, which take turns from the player after the
        // mover; with tiles left in the bag it played the plies it was
        // prepared to play
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut checked, mut placed) = (0usize, 0usize);
        for seed in 0..8u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            field
                .gen_moves_unfiltered_lean(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 20,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 3,
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            simmer.reseed(seed);
            t_prepare_iteration(&mut simmer, None).unwrap();
            let turn = game_state.turn as usize;
            for candidate in field.plays.iter().map(|m| &m.play) {
                let ended = t_simulate_lean(
                    &mut simmer,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                    &klv,
                    candidate,
                )
                .unwrap();
                if ended {
                    continue;
                }
                let plies = simmer.plies_played();
                if !simmer.game_state.bag.is_empty() {
                    assert_eq!(plies.len(), 3, "seed {seed}");
                }
                let mut gained = [0, 0];
                if let movegen::Play::Place { score, .. } = candidate {
                    gained[turn] = score.raw();
                }
                for (i, ply) in plies.iter().enumerate() {
                    gained[(turn + 1 + i) % 2] += ply.score;
                    assert!(ply.tiles <= game_config.rack_size(), "seed {seed}");
                    if ply.tiles > 0 {
                        placed += 1;
                    }
                }
                for (player, gained) in gained.iter().enumerate() {
                    assert_eq!(
                        (simmer.game_state.players[player].score
                            - game_state.players[player].score)
                            .raw(),
                        *gained,
                        "seed {seed}, player {player}"
                    );
                }
                checked += 1;
            }
        }
        assert!(checked > 50, "{checked} checked");
        assert!(placed > 50, "{placed} plies placed tiles");
    }

    #[test]
    #[inline]
    fn a_sim_given_its_plies_after_it_was_prepared_rolls_out_as_one_prepared_so() {
        // prepared for two plies and then set to four, a sim rolls out each
        // candidate on each seed as one prepared for four does, and weighs the
        // chance to win alike
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut checked = 0;
        for seed in 0..4u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            field
                .gen_moves_unfiltered_lean(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 5,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let mut set = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut set,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 2,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            t_prepare(
                &mut set,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 4,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            let mut made = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut made,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 4,
                    report_win_prob: false,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            assert_eq!(set.win_prob_weightage, made.win_prob_weightage);
            for candidate in field.plays.iter().map(|m| &m.play) {
                let mut rolled = Vec::new();
                for simmer in [&mut set, &mut made] {
                    simmer.reseed(seed);
                    t_prepare_iteration(simmer, None).unwrap();
                    t_simulate_lean(
                        simmer,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg)
                            .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                        &klv,
                        candidate,
                    )
                    .unwrap();
                    let plies = (simmer.plies_played().iter())
                        .map(|ply| (ply.score, ply.tiles))
                        .collect::<Vec<_>>();
                    rolled.push((plies, simmer.final_equity_spread().unwrap()));
                }
                assert_eq!(rolled[0], rolled[1], "seed {seed}");
                // a rollout of four plies, two of which a sim of two never
                // plays
                if rolled[0].0.len() == 4 {
                    checked += 1;
                }
            }
        }
        assert!(checked >= 4, "{checked} rollouts of four plies");
    }

    #[test]
    #[inline]
    fn a_rollout_whose_opponents_pass_plays_only_the_movers_plies() {
        // with the opponents passing, every ply of theirs is a pass; the
        // mover's are found as before, and some of them place tiles
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut theirs, mut ours_placed) = (0usize, 0usize);
        for seed in 0..8u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            field
                .gen_moves_unfiltered_lean(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 10,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 4,
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: true,
                },
            )
            .unwrap();
            simmer.reseed(seed);
            t_prepare_iteration(&mut simmer, None).unwrap();
            for candidate in field.plays.iter().map(|m| &m.play) {
                t_simulate_lean(
                    &mut simmer,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                    &klv,
                    candidate,
                )
                .unwrap();
                for (i, ply) in simmer.plies_played().iter().enumerate() {
                    if i % 2 == 0 {
                        assert_eq!((ply.score, ply.tiles), (0, 0), "seed {seed}");
                        theirs += 1;
                    } else if ply.tiles > 0 {
                        ours_placed += 1;
                    }
                }
            }
        }
        assert!(theirs > 50, "{theirs} of their plies");
        assert!(ours_placed > 20, "{ours_placed} of ours placed tiles");
    }

    #[test]
    #[inline]
    fn a_rollout_keeps_the_equity_of_its_reply_at_ply_one() {
        // with no leave values, the reply a rollout played at ply 1, on a
        // board its candidate placed tiles on, is worth its score; a rollout
        // whose opponents pass has no such reply, and keeps none from the one
        // before
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut checked, mut scored) = (0usize, 0usize);
        for seed in 0..8u64 {
            let mut game_state = game_state::GameState::new(&game_config);
            let mut deal_rng = DefaultRng::seed_from_u64(seed);
            game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
            field
                .gen_moves_unfiltered_lean(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 20,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            let prepare = |simmer: &mut Simmer, opponents_pass| {
                t_prepare(
                    simmer,
                    &game_config,
                    &game_state,
                    &SimChoices {
                        num_sim_plies: 3,
                        report_win_prob: true,
                        kept_leaves: &[],
                        packed: &[],
                        opponents_pass,
                    },
                )
                .unwrap();
                simmer.reseed(seed);
                t_prepare_iteration(simmer, None).unwrap();
            };
            for candidate in field.plays.iter().map(|m| &m.play) {
                if !matches!(candidate, movegen::Play::Place { .. }) {
                    continue;
                }
                prepare(&mut simmer, false);
                t_simulate_lean(
                    &mut simmer,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                    &klv,
                    candidate,
                )
                .unwrap();
                let reply = simmer.plies_played()[0].clone();
                assert_eq!(
                    simmer.reply_equity().map(|equity| equity.raw()),
                    Some(reply.score),
                    "seed {seed}"
                );
                if reply.score > 0 {
                    scored += 1;
                }
                prepare(&mut simmer, true);
                t_simulate_lean(
                    &mut simmer,
                    &game_config,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                    &klv,
                    candidate,
                )
                .unwrap();
                assert!(simmer.reply_equity().is_none(), "seed {seed}");
                checked += 1;
            }
        }
        assert!(checked > 50, "{checked} checked");
        assert!(scored > 50, "{scored} replies scored");
    }

    #[test]
    #[inline]
    fn a_play_challenged_off_rolls_out_as_a_pass_but_for_its_turns() {
        // on the same draws a play challenged off the board leaves the board
        // and the scores a pass leaves; its turn counts as scoreless, and as a
        // pass only where the config says challenges are passes
        let kwg = std::sync::Arc::new(kwg_of(&[1, 5, 9, 14, 18, 19, 20]));
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut checked = 0;
        for (game_config, passes) in [
            (game_config::make_english_game_config(), 0),
            (game_config::make_spanish_game_config(), 1),
        ] {
            assert_eq!(game_config.challenges_are_passes(), passes == 1);
            for seed in 0..6u64 {
                let mut game_state = game_state::GameState::new(&game_config);
                let mut deal_rng = DefaultRng::seed_from_u64(seed);
                game_state.reset_and_draw_tiles(&game_config, &mut deal_rng);
                for (plies, lean) in [(0, true), (2, true), (0, false), (2, false)] {
                    let mut simmer = Simmer::new(
                        &game_config,
                        RolloutPolicy {
                            positional: None,
                            endgame_search: None,
                            emptying_search: None,
                            exact_emptying: false,
                            exact_split: 0,
                        },
                    )
                    .unwrap();
                    t_prepare(
                        &mut simmer,
                        &game_config,
                        &game_state,
                        &SimChoices {
                            num_sim_plies: plies,
                            report_win_prob: true,
                            kept_leaves: &[],
                            packed: &[],
                            opponents_pass: false,
                        },
                    )
                    .unwrap();
                    let pristine = simmer.prepared_state().clone();
                    let graphs = crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&no_tables)));
                    let mut after = Vec::new();
                    for challenged_off in [false, true] {
                        simmer.restore_prepared(&pristine);
                        simmer.reseed(seed);
                        t_prepare_iteration(&mut simmer, None).unwrap();
                        match (challenged_off, lean) {
                            (true, true) => simmer
                                .simulate_lean_challenged_off(&game_config, &graphs, &klv)
                                .map(|_| ()),
                            (true, false) => simmer
                                .simulate_challenged_off(&game_config, &graphs, &klv)
                                .map(|_| ()),
                            (false, true) => {
                                t_simulate_lean(&mut simmer, &game_config, &graphs, &klv, &pass)
                                    .map(|_| ())
                            }
                            (false, false) => {
                                t_simulate(&mut simmer, &game_config, &graphs, &klv, &pass)
                                    .map(|_| ())
                            }
                        }
                        .unwrap();
                        let state = &simmer.game_state;
                        after.push((
                            state.board_tiles.clone(),
                            state.players.iter().map(|p| p.score).collect::<Vec<_>>(),
                            state.zero_turns,
                            state.pass_turns,
                        ));
                    }
                    assert_eq!(after[1].0, after[0].0, "seed {seed}");
                    assert_eq!(after[1].1, after[0].1, "seed {seed}");
                    if plies == 0 {
                        assert_eq!((after[0].2, after[0].3), (1, 1), "seed {seed}");
                        assert_eq!((after[1].2, after[1].3), (1, passes), "seed {seed}");
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 48);
    }

    #[test]
    #[inline]
    fn final_equity_spread_errs_when_a_sum_would_overflow() {
        let (mut simmer, _, _, _) = prepared_simmer();
        let turn = simmer.initial_game_state.turn as usize;
        simmer.game_state.players[turn].score = equity::Equity::new(i32::MAX - 5);
        simmer.last_seen_leave_values[turn] = 10;
        assert!(simmer.final_equity_spread().is_err());
    }

    #[test]
    #[inline]
    fn a_woadwage_sim_plays_only_legal_plays() {
        use crate::movegen::tests::{
            WoadwageToyRules, woadwage_rng, woadwage_toy_boards, woadwage_toy_rack,
            woadwage_toy_rules,
        };
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let mut seed = 405u64;
        let (mut rollouts, mut placed) = (0usize, 0usize);
        for jumbled in [false, true] {
            for side in [5i8, 7] {
                let n = side as usize;
                let WoadwageToyRules(gc, kwg, explicit) = woadwage_toy_rules(side, jumbled);
                let mut field = movegen::KurniaMoveGenerator::new(&gc);
                let legal = |board: &[u8]| {
                    for down in [false, true] {
                        for lane in 0..n {
                            let mut run = Vec::new();
                            for along in 0..=n {
                                let tile = if along < n {
                                    let (row, col) =
                                        if down { (along, lane) } else { (lane, along) };
                                    board[row * n + col]
                                } else {
                                    0
                                };
                                if tile != 0 {
                                    run.push(tile & 0x7f);
                                } else {
                                    if run.len() >= 2 && !explicit.contains(&run) {
                                        return false;
                                    }
                                    run.clear();
                                }
                            }
                        }
                    }
                    true
                };
                let on_board = |board: &[u8]| board.iter().filter(|&&t| t != 0).count();
                for board in woadwage_toy_boards(side, &explicit, &mut seed, 2, 4) {
                    let mut game_state = game_state::GameState::new(&gc);
                    game_state.board_tiles.copy_from_slice(&board);
                    for player in game_state.players.iter_mut() {
                        player.rack = woadwage_toy_rack(
                            &mut seed,
                            crate::movegen::tests::woadwage_toy_most_tiles(),
                        );
                    }
                    let bag = (0..woadwage_rng(&mut seed) % 6)
                        .map(|_| {
                            (woadwage_rng(&mut seed)
                                % (crate::movegen::tests::woadwage_toy_letters() as u64 + 1))
                                as u8
                        })
                        .collect::<Vec<_>>();
                    game_state.bag.set_from_iter(bag);
                    field
                        .gen_moves_unfiltered(&movegen::GenMovesParams {
                            board_snapshot: &movegen::BoardSnapshot::new(
                                &game_state.board_tiles,
                                &gc,
                                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                                &klv,
                            ),
                            rack: &game_state.current_player().rack,
                            max_gen: 4,
                            num_exchanges_by_this_player: 0,
                            pass_policy: movegen::PassPolicy::AsACandidate,
                            dynamic_leaves: None,
                        })
                        .unwrap();
                    for lean in [false, true] {
                        let mut simmer = Simmer::new(
                            &gc,
                            RolloutPolicy {
                                positional: None,
                                endgame_search: None,
                                emptying_search: None,
                                exact_emptying: false,
                                exact_split: 0,
                            },
                        )
                        .unwrap();
                        t_prepare(
                            &mut simmer,
                            &gc,
                            &game_state,
                            &SimChoices {
                                num_sim_plies: 3,
                                report_win_prob: false,
                                kept_leaves: &[],
                                packed: &[],
                                opponents_pass: false,
                            },
                        )
                        .unwrap();
                        simmer.reseed(seed);
                        for candidate in field.plays.iter().map(|m| &m.play) {
                            t_prepare_iteration(&mut simmer, None).unwrap();
                            if lean {
                                t_simulate_lean(
                                    &mut simmer,
                                    &gc,
                                    &crate::movegen::Vocab::bare(&kwg)
                                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                                    &klv,
                                    candidate,
                                )
                            } else {
                                t_simulate(
                                    &mut simmer,
                                    &gc,
                                    &crate::movegen::Vocab::bare(&kwg)
                                        .with_tables(Some(std::sync::Arc::clone(&no_tables))),
                                    &klv,
                                    candidate,
                                )
                            }
                            .unwrap();
                            let after = &simmer.game_state.board_tiles;
                            assert!(legal(after), "{jumbled} {side} {after:?}");
                            let mut tiles = match candidate {
                                movegen::Play::Place { word, .. } => {
                                    word.iter().filter(|&&t| t != 0).count()
                                }
                                movegen::Play::Exchange { .. } => 0,
                            };
                            for ply in simmer.plies_played() {
                                tiles += ply.tiles as usize;
                                placed += (ply.tiles > 0) as usize;
                            }
                            assert_eq!(on_board(after), on_board(&board) + tiles, "{jumbled}");
                            rollouts += 1;
                        }
                    }
                }
            }
        }
        assert!(rollouts > 0, "{rollouts}");
        assert!(placed > 0, "{placed}");
    }

    // a leave of A drawing one tile from a bag of A, B, B, C, prepared once:
    // the racks AA (one way, worth 3), AB (two ways, worth -2), and AC (one
    // way, listed nowhere, worth 0); B drawn is worth -2, more than none, the
    // same as half the ways; A drawn is the best of them; each answer the
    // room's mean and deviation, unchanged by the asking
    #[test]
    fn a_draws_value_is_weighed_over_every_draw_the_bag_allowed() {
        let klv = klv::kbwg_from_bytes_alloc(klv::make_klv2(&[
            (&[1], 1.0),
            (&[1, 1], 3.0),
            (&[1, 2], -2.0),
        ]))
        .unwrap();
        let (leave, bag) = ([0, 1, 0, 0], [0, 1, 2, 1]);
        let room = &mut DrawValueRoom::empty();
        assert!(room.of(&[0, 0, 1, 0]).is_err());
        // each rack valued by the leave table, a rack it lists no value of
        // worth 0
        room.prepare_by(&leave, &bag, 1, |rack| {
            Ok(f64::from(klv.leave_value_from_tally(rack).raw()) / f64::from(equity::SCALE))
        })
        .unwrap();
        let b = room.of(&[0, 0, 1, 0]).unwrap();
        let mean = (3.0 * 1.0 + -2.0 * 2.0 + 0.0 * 1.0) / 4.0;
        let square = (9.0 * 1.0 + 4.0 * 2.0 + 0.0 * 1.0) / 4.0;
        assert_eq!((b.value, b.draws), (-2.0, 3));
        assert!(matches!(b.ways, Ways::Exact(4)));
        assert!((b.mean - mean).abs() < 1e-12);
        assert!((b.vs_average - (-2.0 - mean)).abs() < 1e-12);
        let deviation = f64::sqrt(square - mean * mean);
        assert!((b.deviation - deviation).abs() < 1e-12);
        assert_eq!((b.below, b.equal), (0.0, 0.5));
        let best = room.of(&[0, 1, 0, 0]).unwrap();
        assert_eq!(best.value, 3.0);
        assert_eq!((best.below, best.equal), (0.75, 0.25));
        let none = room.of(&[0, 0, 0, 1]).unwrap();
        assert_eq!((none.value, none.below, none.equal), (0.0, 0.5, 0.25));
        for asked in [&b, &best, &none] {
            assert_eq!((asked.mean, asked.deviation), (b.mean, b.deviation));
        }
        // a draw the bag does not allow, or of other letters, is refused
        assert!(room.of(&[0, 0, 0, 2]).is_err());
        assert!(room.of(&[0, 0, 1]).is_err());
    }

    // an endgame searched in a rollout plays the other player by its own
    // lexicon: one of every word plays as the solver's own graph does, and one
    // of no word leaves it passing, so the mover gains at least as much
    #[test]
    fn a_rollouts_endgame_search_plays_the_other_player_by_its_lexicon() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_every_tile(&game_config));
        let nothing = std::sync::Arc::new(kwg_of(&[]));
        let graphs = crate::movegen::Vocab::bare(&kwg);
        let no_words = crate::movegen::Vocab::bare(&nothing);
        let plies = std::num::NonZeroU8::new(6).unwrap();
        for seed in 4..=4 {
            // racks of three tiles, so that each search is a small one
            let state = near_the_end(&game_config, seed, ([3, 3], 0));
            let racks = [&state.players[0].rack[..], &state.players[1].rack[..]];
            let position = (&state.board_tiles[..], racks, 0, [0, 0]);
            // a searcher a setting, as a table holds one setting's values
            let value = |their: Option<(u8, &crate::movegen::Vocab<kwg::Node24>)>| {
                let mut simmer = Simmer::new(
                    &game_config,
                    RolloutPolicy {
                        positional: None,
                        endgame_search: None,
                        emptying_search: None,
                        exact_emptying: false,
                        exact_split: 0,
                    },
                )
                .unwrap();
                simmer
                    .searcher
                    .value::<true, _>(
                        (&game_config, &graphs, None, None),
                        position,
                        (plies, their),
                    )
                    .unwrap()
            };
            let plain = value(None);
            assert_eq!(value(Some((1, &graphs))), plain, "{seed}");
            assert!(value(Some((1, &no_words))) >= plain, "{seed}");
        }
    }

    // a player that knows no word holding an A never makes one in a rollout:
    // the opponent's reply, the one ply rolled out after a pass, never puts an
    // A on the board (a blank as an A neither), as every tile placed is in a
    // word, while it does place tiles
    #[test]
    fn a_player_that_does_not_know_a_word_never_plays_it() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_every_tile(&game_config));
        let theirs = std::sync::Arc::new(kwg_of(
            &(2..game_config.alphabet().len()).collect::<Vec<_>>(),
        ));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let graphs = crate::movegen::Vocab::bare(&kwg);
        let their_graphs = crate::movegen::Vocab::bare(&theirs);
        let mut their_generator = movegen::KurniaMoveGenerator::new(&game_config);
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut placed = 0;
        for seed in 1..=6 {
            let game_state = near_the_end(&game_config, seed, ([7, 7], 20));
            let mut simmer = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            t_prepare(
                &mut simmer,
                &game_config,
                &game_state,
                &SimChoices {
                    num_sim_plies: 1,
                    report_win_prob: true,
                    kept_leaves: &[],
                    packed: &[],
                    opponents_pass: false,
                },
            )
            .unwrap();
            let pristine = simmer.prepared_state().clone();
            for iteration in 0..10 {
                simmer.restore_prepared(&pristine);
                simmer.reseed(seed * 100 + iteration);
                t_prepare_iteration(&mut simmer, None).unwrap();
                simmer
                    .simulate_lean_knowing(
                        &game_config,
                        (&graphs, &their_graphs),
                        &mut their_generator,
                        &klv,
                        &pass,
                        false,
                    )
                    .unwrap();
                assert_eq!(simmer.plies_played().len(), 1, "{seed}");
                for (after, before) in (simmer.game_state.board_tiles.iter())
                    .zip(pristine.board_tiles.iter())
                    .filter(|(after, before)| after != before)
                {
                    assert_eq!(*before, 0);
                    assert_ne!(after & 0x7f, 1, "{seed} {iteration}");
                    placed += 1;
                }
            }
        }
        assert!(placed > 0, "no reply placed a tile");
    }

    // every word of two or three tiles, so that every tile plays
    #[inline]
    fn kwg_of_every_tile(game_config: &game_config::GameConfig) -> kwg::Kwg<kwg::Node24> {
        kwg_of(&(1..game_config.alphabet().len()).collect::<Vec<_>>())
    }

    // a position near a game's end: the tiles shuffled by a deal of this seed,
    // each rack and the bag holding these many of them, every other tile
    // across the board's even rows from the top, a blank as an A. Under the
    // words of two or three tiles, a tile on an odd row between two full rows
    // makes a word of three down, so the odd rows take plays of up to three
    // tiles across
    #[inline]
    pub(crate) fn near_the_end(
        game_config: &game_config::GameConfig,
        seed: u64,
        (racks, bag): ([usize; 2], usize),
    ) -> game_state::GameState {
        let dim = game_config.board_layout().dim();
        let mut game_state = game_state::GameState::new(game_config);
        let mut deal_rng = DefaultRng::seed_from_u64(seed);
        game_state.reset_and_draw_tiles(game_config, &mut deal_rng);
        let mut rest = game_state.bag.as_slice().to_vec();
        for (player, &held) in game_state.players.iter_mut().zip(racks.iter()) {
            rest.extend(player.rack.drain(held..));
        }
        game_state.bag.set_from_iter(rest.drain(..bag));
        let mut squares = (0..dim.rows)
            .step_by(2)
            .flat_map(|row| (0..dim.cols).map(move |col| dim.at_on_board(row, col)));
        for tile in rest {
            game_state.board_tiles[squares.next().unwrap()] = if tile == 0 { 0x81 } else { tile };
        }
        game_state
    }

    // what rollouts come to, by the default arm and then by the lean one, from
    // positions near a game's end, of every tenth of the generator's forty
    // best moves over a few draws, on simmers set so first: the spread,
    // whether the game ended, and the plies after the candidate
    #[inline]
    fn rollouts_near_the_end(set: impl Fn(&mut Simmer)) -> [Vec<(i32, bool, usize)>; 2] {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_every_tile(&game_config));
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut rolled = [Vec::new(), Vec::new()];
        for (seed, bag) in [(1, 0), (2, 1), (3, 2), (4, 3), (5, 5), (6, 7)] {
            let game_state = near_the_end(&game_config, seed, ([7, 7], bag));
            field
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                        &klv,
                    ),
                    rack: &game_state.current_player().rack,
                    max_gen: 40,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            for (lean, rolled) in [false, true].into_iter().zip(rolled.iter_mut()) {
                let graphs = crate::movegen::Vocab::bare(&kwg).with_tables(Some(
                    std::sync::Arc::clone(if lean { &no_tables } else { &arm_tables }),
                ));
                let mut simmer = Simmer::new(
                    &game_config,
                    RolloutPolicy {
                        positional: None,
                        endgame_search: None,
                        emptying_search: None,
                        exact_emptying: false,
                        exact_split: 0,
                    },
                )
                .unwrap();
                set(&mut simmer);
                t_prepare(
                    &mut simmer,
                    &game_config,
                    &game_state,
                    &SimChoices {
                        num_sim_plies: 2,
                        report_win_prob: true,
                        kept_leaves: &[],
                        packed: &[],
                        opponents_pass: false,
                    },
                )
                .unwrap();
                let pristine = simmer.prepared_state().clone();
                for iteration in 0..2 {
                    simmer.restore_prepared(&pristine);
                    simmer.reseed(seed * 100 + iteration);
                    t_prepare_iteration(&mut simmer, None).unwrap();
                    for candidate in field.plays.iter().step_by(10).map(|m| &m.play) {
                        let ended = if lean {
                            t_simulate_lean(&mut simmer, &game_config, &graphs, &klv, candidate)
                        } else {
                            t_simulate(&mut simmer, &game_config, &graphs, &klv, candidate)
                        }
                        .unwrap();
                        rolled.push((
                            simmer.final_equity_spread().unwrap(),
                            ended,
                            simmer.plies_played().len(),
                        ));
                    }
                }
            }
        }
        rolled
    }

    #[test]
    #[inline]
    fn the_rollouts_near_the_end_come_to_what_they_came_to() {
        // what they came to as this was written, by either arm: a change to
        // how a rollout plays changes them
        const SPREADS: [i32; 48] = [
            55000, 55000, 35000, 35000, 55000, 55000, 35000, 35000, 85000, 89000, 75000, 73000,
            85000, 89000, 75000, 73000, 64000, 62000, 58000, 64000, 64000, 62000, 58000, 64000,
            86000, 86000, 86000, 51000, 64000, 62000, 62000, 47000, 62000, 58000, 56000, 54000,
            -25000, -27000, -29000, -29000, 23000, 21000, 19000, 15000, -7000, -5000, -7000,
            -11000,
        ];
        const PLIES: [usize; 48] = [
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6,
        ];
        // each game ended
        let came_to = (SPREADS.iter().zip(PLIES))
            .map(|(&spread, plies)| (spread, true, plies))
            .collect::<Vec<_>>();
        for rolled in rollouts_near_the_end(|_| {}) {
            assert_eq!(rolled, came_to);
        }
    }

    // every word of two or three tiles of A, E, I, N, O, R, S, and T
    #[inline]
    pub(crate) fn kwg_of_common_tiles() -> kwg::Kwg<kwg::Node24> {
        kwg_of(&[1, 5, 9, 14, 15, 18, 19, 20])
    }

    // the endgame's value to the player on turn, by a search of so many plies
    #[inline]
    fn searched_value(
        solver: &mut endgame::EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        game_state: &game_state::GameState,
        plies: std::num::NonZeroU8,
    ) -> i32 {
        solver.renew_for_another_solve(None);
        solver.init_after_scoreless_turns(
            &game_state.board_tiles,
            [
                &game_state.players[0].rack[..],
                &game_state.players[1].rack[..],
            ],
            game_state.pass_turns,
            game_state.zero_turns,
        );
        let solved = solver
            .solve_within_to_depth(game_state.turn, plies, &endgame::Limits::NONE, &mut None)
            .unwrap();
        solved.value.unwrap().raw()
    }

    #[test]
    #[inline]
    fn a_rollout_whose_bag_is_empty_counts_the_end_a_search_finds() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let plies = std::num::NonZeroU8::new(2).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut solver =
            endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(&game_config, &tabled).unwrap();
        let mut after = game_state::GameState::new(&game_config);
        let mut final_scores = [0; 2];
        let (mut checked, mut changed) = (0usize, 0usize);
        let choices = SimChoices {
            num_sim_plies: 2,
            report_win_prob: true,
            kept_leaves: &[],
            packed: &[],
            opponents_pass: false,
        };
        for lean in [false, true] {
            let graphs = crate::movegen::Vocab::bare(&kwg).with_tables(Some(
                std::sync::Arc::clone(if lean { &no_tables } else { &arm_tables }),
            ));
            let rolled = |simmer: &mut Simmer, candidate: &movegen::Play| {
                let ended = if lean {
                    t_simulate_lean(simmer, &game_config, &graphs, &klv, candidate)
                } else {
                    t_simulate(simmer, &game_config, &graphs, &klv, candidate)
                }
                .unwrap();
                (ended, simmer.final_equity_spread().unwrap())
            };
            let mut searching = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: Some(EndgameSearch {
                        plies,
                        most_in_bag: None,
                    }),
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            let mut clone = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            let mut playing = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            for seed in 0..6 {
                let game_state = near_the_end(&game_config, seed, ([7, 7], 0));
                field
                    .gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &movegen::BoardSnapshot::new(
                            &game_state.board_tiles,
                            &game_config,
                            &tabled,
                            &klv,
                        ),
                        rack: &game_state.current_player().rack,
                        max_gen: 8,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::AsACandidate,
                        dynamic_leaves: None,
                    })
                    .unwrap();
                let mover = game_state.turn as usize;
                t_prepare(&mut searching, &game_config, &game_state, &choices).unwrap();
                clone.prepare_as(&game_config, &searching).unwrap();
                t_prepare(&mut playing, &game_config, &game_state, &choices).unwrap();
                for simmer in [&mut searching, &mut clone, &mut playing] {
                    simmer.reseed(seed);
                    t_prepare_iteration(simmer, None).unwrap();
                }
                for candidate in field.plays.iter().map(|m| &m.play) {
                    after.clone_from(&searching.initial_game_state);
                    (after.play(&game_config, &mut DefaultRng::seed_from_u64(0), candidate))
                        .unwrap();
                    let want = match after
                        .check_game_ended(&game_config, &mut final_scores)
                        .unwrap()
                    {
                        game_state::CheckGameEnded::NotEnded => {
                            after.next_turn().unwrap();
                            let theirs = searched_value(&mut solver, &after, plies);
                            (after.players[mover].score - after.players[1 - mover].score).raw()
                                - theirs
                        }
                        _ => final_scores[mover] - final_scores[1 - mover],
                    };
                    let searched = rolled(&mut searching, candidate);
                    assert_eq!(searched, (true, want), "seed {seed}");
                    assert_eq!(rolled(&mut clone, candidate), searched, "seed {seed}");
                    changed += usize::from(rolled(&mut playing, candidate) != searched);
                    checked += 1;
                }
            }
        }
        assert!(checked > 50, "{checked} checked");
        assert!(changed > 0, "no rollout changed");
    }

    #[test]
    #[inline]
    fn a_rollout_searches_its_endgame_once_its_bag_empties() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let plies = std::num::NonZeroU8::new(2).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut solver =
            endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(&game_config, &tabled).unwrap();
        let (mut searched, mut changed) = (0usize, 0usize);
        let mut playing = Simmer::new(
            &game_config,
            RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        for seed in 0..1 {
            for bag in 1..=3 {
                let game_state = near_the_end(&game_config, seed, ([7, 7], bag));
                field
                    .gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &movegen::BoardSnapshot::new(
                            &game_state.board_tiles,
                            &game_config,
                            &tabled,
                            &klv,
                        ),
                        rack: &game_state.current_player().rack,
                        max_gen: 4,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::AsACandidate,
                        dynamic_leaves: None,
                    })
                    .unwrap();
                let mover = game_state.turn as usize;
                for most_in_bag in [Some(bag - 1), Some(bag), None] {
                    let choices = SimChoices {
                        num_sim_plies: 2,
                        report_win_prob: true,
                        kept_leaves: &[],
                        packed: &[],
                        opponents_pass: false,
                    };
                    let mut searching = Simmer::new(
                        &game_config,
                        RolloutPolicy {
                            positional: None,
                            endgame_search: Some(EndgameSearch { plies, most_in_bag }),
                            emptying_search: None,
                            exact_emptying: false,
                            exact_split: 0,
                        },
                    )
                    .unwrap();
                    for simmer in [&mut searching, &mut playing] {
                        t_prepare(simmer, &game_config, &game_state, &choices).unwrap();
                        simmer.reseed(seed * 10 + bag as u64);
                        t_prepare_iteration(simmer, None).unwrap();
                    }
                    fn plies_of(simmer: &Simmer) -> impl Iterator<Item = (i32, u8)> + '_ {
                        (simmer.plies_played().iter()).map(|ply| (ply.score, ply.tiles))
                    }
                    for candidate in field.plays.iter().map(|m| &m.play) {
                        let ended =
                            t_simulate(&mut searching, &game_config, &tabled, &klv, candidate)
                                .unwrap();
                        t_simulate(&mut playing, &game_config, &tabled, &klv, candidate).unwrap();
                        let spread = searching.final_equity_spread().unwrap();
                        let played = playing.final_equity_spread().unwrap();
                        if most_in_bag == Some(bag - 1) || !searching.game_state.bag.is_empty() {
                            assert!(
                                plies_of(&searching).eq(plies_of(&playing)) && spread == played,
                                "seed {seed}, bag {bag}, {most_in_bag:?}"
                            );
                            continue;
                        }
                        assert!(ended, "seed {seed}, bag {bag}, {most_in_bag:?}");
                        let on = searching.plies_played().len();
                        assert!(
                            playing.plies_played().len() >= on
                                && plies_of(&searching).eq(plies_of(&playing).take(on)),
                            "seed {seed}, bag {bag}, {most_in_bag:?}"
                        );
                        let initial = &searching.initial_game_state;
                        let mut scores = [0, 1].map(|player| initial.players[player].score.raw());
                        if let movegen::Play::Place { score, .. } = candidate {
                            scores[mover] += score.raw();
                        }
                        for (i, ply) in searching.plies_played().iter().enumerate() {
                            scores[(mover + 1 + i) % 2] += ply.score;
                        }
                        let at_the_search = &searching.game_state;
                        scores[at_the_search.turn as usize] +=
                            searched_value(&mut solver, at_the_search, plies);
                        assert_eq!(
                            spread,
                            scores[mover] - scores[1 - mover],
                            "seed {seed}, bag {bag}, {most_in_bag:?}"
                        );
                        searched += 1;
                        changed += usize::from(spread != played);
                    }
                }
            }
        }
        assert!(searched > 20, "{searched} searched");
        assert!(changed > 0, "no rollout changed");
    }

    // what the player on turn picks by the emptying search, and its equity
    #[inline]
    fn emptying_pick(
        simmer: &mut Simmer,
        (game_config, graphs, klv): (
            &game_config::GameConfig,
            &movegen::Vocab<kwg::Node24>,
            &klv::Klv<kwg::Node24>,
        ),
        game_state: &game_state::GameState,
        (search, seed, lean): ((std::num::NonZeroUsize, std::num::NonZeroU8), u64, bool),
        picked: &mut movegen::Play,
    ) -> equity::Equity {
        t_prepare(
            simmer,
            game_config,
            game_state,
            &SimChoices {
                num_sim_plies: 2,
                report_win_prob: true,
                kept_leaves: &[],
                packed: &[],
                opponents_pass: false,
            },
        )
        .unwrap();
        simmer.game_state.clone_from(game_state);
        simmer.reseed(seed);
        if lean {
            simmer.pick_by_emptying_search::<true, _, _, _>(
                game_config,
                (graphs, (graphs, None)),
                klv,
                (1, &(), search),
                picked,
            )
        } else {
            simmer.pick_by_emptying_search::<false, _, _, _>(
                game_config,
                (graphs, (graphs, None)),
                klv,
                (1, &(), search),
                picked,
            )
        }
        .unwrap()
        .unwrap()
    }

    #[test]
    #[inline]
    fn the_player_at_a_rack_or_less_in_the_bag_picks_the_move_worth_most() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let tabled = crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::new(
            anagrams::ArmTables::build(&kwg, &game_config, false).unwrap(),
        )));
        let untabled = crate::movegen::Vocab::bare(&kwg)
            .with_tables(Some(std::sync::Arc::new(anagrams::ArmTables::None)));
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let plies = std::num::NonZeroU8::new(2).unwrap();
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let mut solver =
            endgame::EndgameSolver::<kwg::Node24, kwg::Node24>::new(&game_config, &tabled).unwrap();
        let mut picked = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let (mut unseen, mut worth, mut in_bag) = (Vec::new(), Vec::new(), Vec::new());
        let mut drawn = game_state::GameState::new(&game_config);
        let mut after = game_state::GameState::new(&game_config);
        let mut swapped = game_state::GameState::new(&game_config);
        let (mut checked, mut resplit) = (0usize, 0usize);
        let (mut not_best, mut kept_equity) = (0usize, 0usize);
        for (bag, racks, moves) in [
            (1, [7, 7], std::num::NonZeroUsize::new(6).unwrap()),
            (2, [3, 3], std::num::NonZeroUsize::MAX),
        ] {
            let mut simmers = [false, true].map(|_| {
                Simmer::new(
                    &game_config,
                    RolloutPolicy {
                        positional: None,
                        endgame_search: None,
                        emptying_search: Some(EmptyingSearch { moves, plies }),
                        exact_emptying: false,
                        exact_split: 0,
                    },
                )
                .unwrap()
            });
            let empties = |play: &movegen::Play| match play {
                movegen::Play::Place { word, .. } => {
                    word.iter().filter(|&&tile| tile != 0).count() >= bag
                }
                movegen::Play::Exchange { .. } => false,
            };
            for seed in 3..5 {
                let game_state = near_the_end(&game_config, seed, (racks, bag));
                field
                    .gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &movegen::BoardSnapshot::new(
                            &game_state.board_tiles,
                            &game_config,
                            &tabled,
                            &klv,
                        ),
                        rack: &game_state.current_player().rack,
                        max_gen: moves.get(),
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    })
                    .unwrap();
                let other = 1 - game_state.turn as usize;
                unseen.clear();
                unseen.extend_from_slice(&game_state.players[other].rack);
                unseen.extend_from_slice(game_state.bag.as_slice());
                unseen.sort_unstable();
                unseen.shuffle(&mut DefaultRng::seed_from_u64(seed));
                let held = game_state.players[other].rack.len();
                drawn.clone_from(&game_state);
                drawn.players[other].rack.clear();
                drawn.players[other].rack.extend_from_slice(&unseen[..held]);
                drawn.bag.set_from_iter(unseen[held..].iter().copied());
                worth.clear();
                for valued in &field.plays {
                    worth.push(match &valued.play {
                        movegen::Play::Place { score, .. } if empties(&valued.play) => {
                            after.clone_from(&drawn);
                            (after.play(
                                &game_config,
                                &mut DefaultRng::seed_from_u64(0),
                                &valued.play,
                            ))
                            .unwrap();
                            assert!(after.bag.is_empty(), "bag {bag}, seed {seed}");
                            after.next_turn().unwrap();
                            score.raw() - searched_value(&mut solver, &after, plies)
                        }
                        _ => valued.equity.raw(),
                    });
                }
                let any_empties = field.plays.iter().any(|valued| empties(&valued.play));
                let want = if field.plays.len() > 1 && any_empties {
                    let most = *worth.iter().max().unwrap();
                    worth.iter().position(|&w| w == most).unwrap()
                } else {
                    0
                };
                let want = &field.plays[want];
                swapped.clone_from(&game_state);
                in_bag.clear();
                in_bag.extend_from_slice(swapped.bag.as_slice());
                if let Some(at) =
                    (swapped.players[other].rack.iter()).position(|&tile| tile != in_bag[0])
                {
                    std::mem::swap(&mut swapped.players[other].rack[at], &mut in_bag[0]);
                    swapped.bag.set_from_iter(in_bag.iter().copied());
                    resplit += 1;
                }
                for (lean, simmer) in [false, true].into_iter().zip(simmers.iter_mut()) {
                    let graphs = if lean { &untabled } else { &tabled };
                    for state in [&game_state, &swapped] {
                        let equity = emptying_pick(
                            simmer,
                            (&game_config, graphs, &klv),
                            state,
                            ((moves, plies), seed, lean),
                            &mut picked,
                        );
                        assert!(
                            picked == want.play && equity == want.equity,
                            "bag {bag}, seed {seed}, lean {lean}"
                        );
                    }
                    checked += 1;
                }
                not_best += usize::from(want.play != field.plays[0].play);
                kept_equity += usize::from(bag == 2 && any_empties && !empties(&want.play));
            }
        }
        assert_eq!(checked, 8);
        assert!(resplit > 0, "no split was swapped");
        assert!(not_best > 0, "every pick was the best by equity");
        assert!(
            kept_equity > 0,
            "no move leaving tiles in the bag was picked over one emptying it"
        );
    }

    #[test]
    #[inline]
    fn a_rollout_picks_by_a_search_where_a_ply_has_a_rack_or_less_in_the_bag() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(kwg_of_common_tiles());
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &game_config, false).unwrap());
        let no_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tabled =
            crate::movegen::Vocab::bare(&kwg).with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let (moves, plies) = (
            std::num::NonZeroUsize::new(12).unwrap(),
            std::num::NonZeroU8::new(2).unwrap(),
        );
        let rack_size = game_config.rack_size() as usize;
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let choices = SimChoices {
            num_sim_plies: 2,
            report_win_prob: true,
            kept_leaves: &[],
            packed: &[],
            opponents_pass: false,
        };
        fn plies_of(simmer: &Simmer) -> impl Iterator<Item = (i32, u8)> + '_ {
            (simmer.plies_played().iter()).map(|ply| (ply.score, ply.tiles))
        }
        let mut field = movegen::KurniaMoveGenerator::new(&game_config);
        let (mut searched_at, mut changed, mut same) = (0usize, 0usize, 0usize);
        for lean in [false, true] {
            let graphs = crate::movegen::Vocab::bare(&kwg).with_tables(Some(
                std::sync::Arc::clone(if lean { &no_tables } else { &arm_tables }),
            ));
            let rolled = |simmer: &mut Simmer, candidate: &movegen::Play| {
                let ended = if lean {
                    t_simulate_lean(simmer, &game_config, &graphs, &klv, candidate)
                } else {
                    t_simulate(simmer, &game_config, &graphs, &klv, candidate)
                }
                .unwrap();
                (ended, simmer.final_equity_spread().unwrap())
            };
            let mut searching = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: Some(EmptyingSearch { moves, plies }),
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            let mut playing = Simmer::new(
                &game_config,
                RolloutPolicy {
                    positional: None,
                    endgame_search: None,
                    emptying_search: None,
                    exact_emptying: false,
                    exact_split: 0,
                },
            )
            .unwrap();
            for seed in 2..7 {
                for bag in 0..=2 {
                    let game_state = near_the_end(&game_config, seed, ([7, 4], bag));
                    field
                        .gen_moves_unfiltered(&movegen::GenMovesParams {
                            board_snapshot: &movegen::BoardSnapshot::new(
                                &game_state.board_tiles,
                                &game_config,
                                &tabled,
                                &klv,
                            ),
                            rack: &game_state.current_player().rack,
                            max_gen: 4,
                            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                            pass_policy: movegen::PassPolicy::AsACandidate,
                            dynamic_leaves: None,
                        })
                        .unwrap();
                    for simmer in [&mut searching, &mut playing] {
                        t_prepare(simmer, &game_config, &game_state, &choices).unwrap();
                        simmer.reseed(seed * 10 + bag as u64);
                        t_prepare_iteration(simmer, None).unwrap();
                    }
                    for candidate in (field.plays.iter().map(|m| &m.play)).chain([&pass]) {
                        let played = rolled(&mut playing, candidate);
                        let searched = rolled(&mut searching, candidate);
                        let placed = match candidate {
                            movegen::Play::Place { word, .. } => {
                                word.iter().filter(|&&tile| tile != 0).count()
                            }
                            movegen::Play::Exchange { .. } => 0,
                        };
                        let mut left = bag.saturating_sub(placed);
                        let mut some = false;
                        for ply in playing.plies_played() {
                            some |= (1..=rack_size).contains(&left);
                            left = left.saturating_sub(usize::from(ply.tiles));
                        }
                        let alike =
                            searched == played && plies_of(&searching).eq(plies_of(&playing));
                        if some {
                            searched_at += 1;
                            changed += usize::from(!alike);
                        } else {
                            assert!(alike, "seed {seed}, bag {bag}, lean {lean}");
                            same += 1;
                        }
                    }
                }
            }
        }
        assert!(searched_at > 10, "{searched_at} rollouts had a search");
        assert!(changed > 0, "no rollout changed");
        assert!(same > 50, "{same} rollouts never had one");
    }
}
