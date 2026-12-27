// Copyright (C) 2020-2026 Andy Kurnia.

use super::{
    endgame, equity, error, game_config, infer, inferred, interned, klv, kwg, movegen, opponent,
    play_scorer,
};
use rand::RngExt;

// each way to deal more tiles from tally (a count each tile) from tile on,
// found with the ways to deal it, while found says go on: held, the tiles
// dealt so far, in tile order, and rest, the tiles in tally from each tile on.
// Path holds the count taken of each tile; resuming, of the deal to go on
// from, found again. True where found said stop, path then of that deal
fn deal<F: FnMut(&[u8], f64) -> bool>(
    (tally, rest): (&[u8], &[usize]),
    (tile, more, ways): (usize, usize, f64),
    held: &mut Vec<u8>,
    (path, resuming): (&mut [u8], &mut bool),
    found: &mut F,
) -> bool {
    if more == 0 {
        *resuming = false;
        return !found(held, ways);
    }
    if rest[tile] < more {
        return false;
    }
    let len = held.len();
    let first = if *resuming { path[tile] as usize } else { 0 };
    held.extend(std::iter::repeat_n(tile as u8, first));
    for take in first..=more.min(tally[tile] as usize) {
        if take > first {
            held.push(tile as u8);
        }
        path[tile] = take as u8;
        let ways = ways * inferred::choose(tally[tile] as usize, take);
        let next = (tile + 1, more - take, ways);
        if deal((tally, rest), next, held, (path, resuming), found) {
            return true;
        }
    }
    held.truncate(len);
    false
}

// the bytes that so many racks of so many tiles take: each its tiles, where
// they end, and at most four slots for its number; its chance; its number and
// its chance again; and the sum of the chances from it on
fn racks_bytes(racks: usize, tiles: usize) -> usize {
    let each = tiles
        + size_of::<usize>()
        + 4 * size_of::<u32>()
        + 2 * size_of::<f64>()
        + size_of::<(u32, f64)>();
    racks.saturating_mul(each)
}

// how many different sets of so many tiles these counts hold
fn num_draws(counts: &[u8], size: usize) -> usize {
    let mut sets = vec![0usize; size + 1];
    sets[0] = 1;
    for &count in counts {
        for of in (1..=size).rev() {
            sets[of] = (0..=of.min(usize::from(count)))
                .fold(0, |sum, taken| sets[of - taken].saturating_add(sum));
        }
    }
    sets[size]
}

// next: the leave, or the exchange's rack, dealt next; path and resuming: as
// deal takes them; sorting: whether the heap is still being built, and the
// place it is built down to, or else its end; summing: the racks yet to sum,
// the sum, and its compensation; size: how much is made between looks at the
// clock
struct ThreatMaking {
    next: usize,
    path: Vec<u8>,
    resuming: bool,
    sorting: Option<(bool, usize)>,
    summing: Option<(usize, f64, f64)>,
    size: u64,
}

// the next size of work, size having taken from before to at
fn paced(size: u64, (before, at, deadline): (f64, f64, f64)) -> u64 {
    let fits = (deadline - at).max(0.0) / 8.0 / (at - before).max(f64::MIN_POSITIVE);
    ((size as f64 * fits) as u64).clamp(1, size.saturating_mul(2))
}

// the likeliest racks first, so a time cut weighs the most of them
fn rack_order(
    rack_tiles: &interned::Interned,
    a: &(u32, f64),
    b: &(u32, f64),
) -> std::cmp::Ordering {
    (b.1.total_cmp(&a.1)).then_with(|| {
        rack_tiles
            .get(a.0 as usize)
            .cmp(rack_tiles.get(b.0 as usize))
    })
}

// racks[..end] is a heap, the last in rack_order at the root
fn sift_down(racks: &mut [(u32, f64)], rack_tiles: &interned::Interned, mut at: usize, end: usize) {
    loop {
        let mut child = 2 * at + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && rack_order(rack_tiles, &racks[child], &racks[child + 1]).is_lt() {
            child += 1;
        }
        if !rack_order(rack_tiles, &racks[at], &racks[child]).is_lt() {
            break;
        }
        racks.swap(at, child);
        at = child;
    }
}

// how far along its lane each square is that a play places a tile on
fn placed_along((idx, word): (i8, &[u8])) -> impl Iterator<Item = usize> + '_ {
    (word.iter())
        .zip(idx..)
        .filter(|&(&tile, _)| tile != 0)
        .map(|(_, i)| i as usize)
}

// those squares, each as row * cols + col
fn placed_squares(
    (down, lane, idx, word): (bool, i8, i8, &[u8]),
    cols: usize,
) -> impl Iterator<Item = usize> + '_ {
    placed_along((idx, word)).map(move |along| square_at(down, (lane as usize, along), cols))
}

fn square_at(down: bool, (lane, along): (usize, usize), cols: usize) -> usize {
    if down {
        along * cols + lane
    } else {
        lane * cols + along
    }
}

// a play the opponent may make, its tiles' multiset by its id
struct ThreatFound {
    down: bool,
    lane: i8,
    idx: i8,
    word: Vec<u8>,
    score: i32,
    id: u32,
}

type ThreatRank<'a> = (std::cmp::Reverse<i32>, bool, i8, i8, &'a [u8]);

impl ThreatFound {
    fn rank(&self) -> ThreatRank<'_> {
        (
            std::cmp::Reverse(self.score),
            self.down,
            self.lane,
            self.idx,
            &self.word,
        )
    }
}

impl PartialEq for ThreatFound {
    fn eq(&self, other: &Self) -> bool {
        self.rank() == other.rank()
    }
}

impl Eq for ThreatFound {}

impl PartialOrd for ThreatFound {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ThreatFound {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank().cmp(&other.rank())
    }
}

// the top most plays offered, and plays let go, whose words' room the next
// ones offered take over
struct ThreatTop {
    most: usize,
    heap: std::collections::BinaryHeap<ThreatFound>,
    spare: Vec<ThreatFound>,
    // the best of them, where an answer has listed fewer
    first: Option<Box<ThreatTop>>,
}

impl ThreatTop {
    fn new(most: usize) -> Self {
        Self {
            most,
            heap: std::collections::BinaryHeap::new(),
            spare: Vec::new(),
            first: None,
        }
    }

    fn offer(&mut self, place: (bool, i8, i8, &[u8]), score: i32, id: u32) -> bool {
        let (down, lane, idx, word) = place;
        if self.heap.len() >= self.most
            && (self.heap.peek()).is_none_or(|worst| {
                (std::cmp::Reverse(score), down, lane, idx, word) >= worst.rank()
            })
        {
            return true;
        }
        self.take(place, score, id)
            && (self.first.as_mut()).is_none_or(|first| first.take(place, score, id))
    }

    // its plays, or its best where most are fewer, in no order; none on a
    // refused growth
    fn best(&mut self, most: usize) -> Option<&[ThreatFound]> {
        if self.heap.len() <= most {
            return Some(self.heap.as_slice());
        }
        if self.first.as_ref().is_none_or(|first| first.most < most) {
            let found = self.heap.as_slice();
            let mut order = Vec::new();
            best_first(found, |_| true, most, &mut order)?;
            let mut first = Self::new(most);
            for play in order.iter().map(|&at| &found[at as usize]) {
                let place = (play.down, play.lane, play.idx, &play.word[..]);
                first.take(place, play.score, play.id).then_some(())?;
            }
            self.first = Some(Box::new(first));
        }
        self.first.as_ref().map(|first| first.heap.as_slice())
    }

    fn take(
        &mut self,
        (down, lane, idx, word): (bool, i8, i8, &[u8]),
        score: i32,
        id: u32,
    ) -> bool {
        if self.heap.len() < self.most {
            if self.heap.try_reserve(1).is_err() {
                return false;
            }
            let mut found = self.spare.pop().unwrap_or_else(|| ThreatFound {
                down,
                lane,
                idx,
                word: Vec::new(),
                score,
                id,
            });
            found.word.clear();
            if found.word.try_reserve(word.len()).is_err() {
                return false;
            }
            found.word.extend_from_slice(word);
            (found.down, found.lane, found.idx) = (down, lane, idx);
            (found.score, found.id) = (score, id);
            self.heap.push(found);
        } else if let Some(mut worst) = self.heap.peek_mut()
            && (std::cmp::Reverse(score), down, lane, idx, word) < worst.rank()
        {
            // the play it replaces gives up its word's room
            let more = word.len().saturating_sub(worst.word.len());
            if worst.word.try_reserve(more).is_err() {
                return false;
            }
            worst.word.clear();
            worst.word.extend_from_slice(word);
            (worst.down, worst.lane, worst.idx) = (down, lane, idx);
            (worst.score, worst.id) = (score, id);
        }
        true
    }
}

// the places in found of its best plays, the best first, no more than most;
// none on a refused growth
fn best_first(
    found: &[ThreatFound],
    wanted: impl Fn(&ThreatFound) -> bool,
    most: usize,
    order: &mut Vec<u32>,
) -> Option<()> {
    order.clear();
    order.try_reserve(found.len()).ok()?;
    order.extend(
        (0..)
            .zip(found)
            .filter(|(_, play)| wanted(play))
            .map(|(at, _)| at),
    );
    let rank = |&a: &u32, &b: &u32| found[a as usize].cmp(&found[b as usize]);
    if most < order.len() {
        order.select_nth_unstable_by(most, rank);
        order.truncate(most);
    }
    order.sort_unstable_by(rank);
    Some(())
}

// a play's multiset: the rack tiles it places, in tile order
fn threat_key<S: play_scorer::Scores>(word: &[u8], key: &mut Vec<u8>) {
    key.clear();
    key.extend((word.iter().filter(|&&tile| tile != 0)).map(|&tile| S::held_tile(tile)));
    key.sort_unstable();
}

// a lane's best score by multiset and place along it
struct ThreatLane {
    slot: Vec<u32>,
    ids: Vec<u32>,
    best: Vec<i32>,
}

impl ThreatLane {
    fn new() -> Self {
        Self {
            slot: Vec::new(),
            ids: Vec::new(),
            best: Vec::new(),
        }
    }

    // false on a refused growth
    fn reach(&mut self, id: u32, along: usize, stride: usize, score: i32) -> bool {
        let id = id as usize;
        if self.slot.len() <= id {
            if self.slot.try_reserve(id + 1 - self.slot.len()).is_err() {
                return false;
            }
            self.slot.resize(id + 1, u32::MAX);
        }
        if self.slot[id] == u32::MAX {
            if self.ids.try_reserve(1).is_err() || self.best.try_reserve(stride).is_err() {
                return false;
            }
            self.slot[id] = self.ids.len() as u32;
            self.ids.push(id as u32);
            self.best.resize(self.best.len() + stride, i32::MIN);
        }
        let best = &mut self.best[self.slot[id] as usize * stride + along];
        *best = (*best).max(score);
        true
    }

    fn clear(&mut self) {
        self.slot.clear();
        self.ids.clear();
        self.best.clear();
    }

    // as clear makes it, each list's room let go
    fn shrink(&mut self) {
        self.clear();
        self.slot.shrink_to_fit();
        self.ids.shrink_to_fit();
        self.best.shrink_to_fit();
    }

    // the lane's reach, a list of its own that placing lets go as it goes;
    // none on a refused growth
    fn drained(
        &mut self,
        at: impl Fn(usize) -> usize,
        stride: usize,
    ) -> Option<Vec<(u32, u16, i32)>> {
        let reached = self.best.iter().filter(|&&score| score != i32::MIN).count();
        let mut reach = Vec::new();
        reach.try_reserve_exact(reached).ok()?;
        for (&id, row) in self.ids.iter().zip(self.best.chunks(stride)) {
            for (along, &score) in row.iter().enumerate() {
                if score != i32::MIN {
                    reach.push((id, at(along) as u16, score));
                }
            }
            self.slot[id as usize] = u32::MAX;
        }
        self.ids.clear();
        self.best.clear();
        Some(reach)
    }
}

enum ThreatPass<'f> {
    Lanes(movegen::PoolWindow, &'f mut movegen::PoolPart),
    Top(
        movegen::PoolWindow,
        &'f mut movegen::PoolPart,
        &'f mut movegen::PoolFloor,
    ),
    Through(
        usize,
        movegen::PoolWindow,
        &'f mut movegen::PoolPart,
        &'f mut movegen::PoolFloor,
    ),
}

// twice: the lanes walked twice, every play then the top count
struct ThreatWalk {
    lane: usize,
    from: u64,
    size: u64,
    seen: u64,
    top: ThreatTop,
    floor: movegen::PoolFloor,
    part: movegen::PoolPart,
    left_out: bool, // whether the first may have met plays it did not give
}

impl ThreatWalk {
    fn new(top: ThreatTop, lane: usize) -> Self {
        Self {
            lane,
            from: 0,
            size: 1,
            seen: 0,
            top,
            floor: Default::default(),
            part: Default::default(),
            left_out: false,
        }
    }
}

// the top plays through a square, its row walked, then its column (lane 0,
// then 1); refused: it found no room for the rest
struct ThreatPage {
    square: usize,
    walk: ThreatWalk,
    lists: movegen::PoolLists,
    refused: bool,
}

impl ThreatPage {
    fn is_done(&self) -> bool {
        self.walk.lane == 2 || self.refused
    }
}

// the sums over racks of what the opponent may hold: each multiset's chance,
// each square's chance, expected best and reach, the best play's expected
// score and the chance of a bingo
struct ThreatSums {
    holds: Vec<f64>,
    square_chance: Vec<f64>,
    square_expected: Vec<f64>,
    square_reach: Vec<f64>,
    expected_best: f64,
    bingo: f64,
}

fn try_zeros(zeros: &mut Vec<f64>, len: usize) -> Option<()> {
    zeros.clear();
    zeros.try_reserve_exact(len).ok()?;
    zeros.resize(len, 0.0);
    Some(())
}

impl ThreatSums {
    fn new() -> Self {
        Self {
            holds: Vec::new(),
            square_chance: Vec::new(),
            square_expected: Vec::new(),
            square_reach: Vec::new(),
            expected_best: 0.0,
            bingo: 0.0,
        }
    }

    // the sums of nothing, of no multisets or squares, as new makes them
    fn empty(&mut self) {
        self.holds.clear();
        self.square_chance.clear();
        self.square_expected.clear();
        self.square_reach.clear();
        (self.expected_best, self.bingo) = (0.0, 0.0);
    }

    // as empty makes them, the room of the multisets' list let go, the
    // squares' kept
    fn shrink(&mut self) {
        self.empty();
        self.holds.shrink_to_fit();
    }

    // the sums of nothing, of these many multisets and squares, in the room
    // held; none on a refused growth
    fn refill(&mut self, multisets: usize, squares: usize) -> Option<()> {
        (self.expected_best, self.bingo) = (0.0, 0.0);
        try_zeros(&mut self.holds, multisets)?;
        try_zeros(&mut self.square_chance, squares)?;
        try_zeros(&mut self.square_expected, squares)?;
        try_zeros(&mut self.square_reach, squares)
    }
}

// a sum over the racks counted exactly plus each times one over the racks
// drawn, read an entry at a time so that no table of them is made; an entry
// past either's end adds nothing
pub struct ThreatTotal<'a> {
    exact: &'a [f64],
    drawn: &'a [f64],
    each: f64,
}

impl ThreatTotal<'_> {
    pub fn at(&self, i: usize) -> f64 {
        let entry = |sums: &[f64]| sums.get(i).copied().unwrap_or(0.0);
        entry(self.exact) + self.each * entry(self.drawn)
    }
}

// what weighing a rack reads: each multiset's id and best score, each
// multiset's squares with its best score through each, and each square's best
struct ThreatTables<'a> {
    keys: &'a interned::Interned,
    best: &'a [i32],
    reach: &'a [(u16, i32)],
    reach_from: &'a [usize],
    square_best: &'a [i32],
    rack_size: usize,
}

// a rack's weighing, its scratch kept from rack to rack: each square's best
// score through it for the rack stamped
struct ThreatWeigher {
    rack_square: Vec<(usize, i32)>,
    touched: Vec<usize>,
    sub: Vec<u8>,
    places: Vec<usize>, // of sub's tiles in the rack
    stamp: usize,
}

impl ThreatWeigher {
    fn new() -> Self {
        Self {
            rack_square: Vec::new(),
            touched: Vec::new(),
            sub: Vec::new(),
            places: Vec::new(),
            stamp: 0,
        }
    }

    // emptied, its lists (each a board's squares or a rack's tiles) kept
    fn shrink(&mut self) {
        self.rack_square.clear();
        self.touched.clear();
        self.sub.clear();
        self.places.clear();
        self.stamp = 0;
    }

    // the rack (its tiles in tile order) weighed by weight into sums
    fn weigh(
        &mut self,
        tables: &ThreatTables<'_>,
        rack: &[u8],
        weight: f64,
        sums: &mut ThreatSums,
    ) {
        self.stamp += 1;
        let stamp = self.stamp;
        self.touched.clear();
        let mut top = 0;
        let mut whole = false;
        // each set of the rack's tiles once, right after the set less its last
        self.sub.clear();
        self.places.clear();
        let mut next = 0;
        loop {
            let Some(&tile) = rack.get(next) else {
                let Some(place) = self.places.pop() else {
                    break;
                };
                self.sub.pop();
                next = place + 1;
                while rack.get(next) == Some(&rack[place]) {
                    next += 1;
                }
                continue;
            };
            self.sub.push(tile);
            self.places.push(next);
            next += 1;
            let Some(id) = tables.keys.find(&self.sub) else {
                continue;
            };
            let id = id as usize;
            sums.holds[id] += weight;
            top = top.max(tables.best[id]);
            whole |= self.sub.len() == tables.rack_size;
            let reach = &tables.reach[tables.reach_from[id]..tables.reach_from[id + 1]];
            for &(at, score) in reach {
                let at = at as usize;
                let (seen, square) = &mut self.rack_square[at];
                if *seen != stamp {
                    *seen = stamp;
                    *square = score;
                    self.touched.push(at);
                } else {
                    *square = (*square).max(score);
                }
            }
        }
        self.add((top, whole), weight, tables.square_best, sums);
    }

    // the rack stamped, its best score and whether a play takes all of it
    #[inline(always)]
    fn add(
        &self,
        (top, whole): (i32, bool),
        weight: f64,
        square_best: &[i32],
        sums: &mut ThreatSums,
    ) {
        for &at in &self.touched {
            let score = self.rack_square[at].1;
            sums.square_expected[at] += weight * score as f64;
            sums.square_reach[at] += weight;
            if score == square_best[at] {
                sums.square_chance[at] += weight;
            }
        }
        sums.expected_best += weight * top as f64;
        if whole {
            sums.bingo += weight;
        }
    }
}

// the racks drawn before every play is listed, each with its own plays walked:
// their sums and each square's best score, and the rack under way
struct ThreatEarly {
    sums: ThreatSums,
    best: Vec<i32>,
    racks: usize,
    weigher: ThreatWeigher,
    lists: Option<movegen::PoolLists>, // once a rack is drawn
    left: Vec<u8>,
    rack: Vec<u8>,
    walk: Option<ThreatEarlyWalk>,
    size: u64,               // how much is walked between looks at the clock
    told: Option<ThreatTop>, // the plays found where racks alone are asked for
}

struct ThreatEarlyWalk {
    from: u64,
    part: movegen::PoolPart,
    top: i32,
    whole: bool,
}

impl ThreatEarly {
    fn new() -> Self {
        Self {
            sums: ThreatSums::new(),
            best: Vec::new(),
            racks: 0,
            weigher: ThreatWeigher::new(),
            lists: None,
            left: Vec::new(),
            rack: Vec::new(),
            walk: None,
            size: 1,
            told: None,
        }
    }

    // none on a refused growth
    fn begin(&mut self, squares: usize) -> Option<()> {
        if self.best.is_empty() {
            self.sums.refill(0, squares)?;
            self.weigher.rack_square.try_reserve_exact(squares).ok()?;
            self.weigher.rack_square.resize(squares, (usize::MAX, 0));
            self.best.try_reserve_exact(squares).ok()?;
            self.best.resize(squares, i32::MIN);
        }
        Some(())
    }

    // the rack stamped counted, its best score and whether a play takes all
    // of it
    fn count(&mut self, found: (i32, bool)) {
        for &square in &self.weigher.touched {
            let score = self.weigher.rack_square[square].1;
            if score > self.best[square] {
                self.best[square] = score;
                self.sums.square_chance[square] = 0.0;
            }
        }
        (self.weigher).add(found, 1.0, &self.best, &mut self.sums);
        self.racks += 1;
    }

    // a rack of so many tiles, in tile order, by what the opponent may hold
    fn draw(
        &mut self,
        opponent: &opponent::OpponentLeaves,
        (unseen, size): (&[u8], usize),
        rng: &mut rand::rngs::ChaCha20Rng,
    ) {
        self.left.clear();
        self.left.extend_from_slice(unseen);
        self.rack.clear();
        match opponent {
            opponent::OpponentLeaves::Listed(listed) => {
                let total = listed.iter().map(|(_, weight)| weight).sum::<f64>();
                let mut at = rng.random::<f64>() * total;
                let mut held = &[][..];
                for (leave, weight) in listed.iter().filter(|(_, weight)| *weight > 0.0) {
                    held = leave;
                    at -= weight;
                    if at < 0.0 {
                        break;
                    }
                }
                self.rack.extend_from_slice(held);
            }
            opponent::OpponentLeaves::Inferred(inferred) => match &inferred.racks {
                Some(racks) => {
                    let mut counts = vec![0; racks.num_letters()];
                    racks.pick_into(rng.random::<f64>() * racks.total(), &mut counts);
                    for (tile, &count) in (0u8..).zip(&counts) {
                        (self.rack).extend(std::iter::repeat_n(tile, usize::from(count)));
                    }
                }
                None => {
                    let leaves = &inferred.leaves;
                    (self.rack)
                        .extend_from_slice(leaves.pick(rng.random::<f64>() * leaves.total()));
                }
            },
        }
        for &tile in &self.rack {
            self.left[usize::from(tile)] = self.left[usize::from(tile)].saturating_sub(1);
        }
        inferred::deal_to(&mut self.rack, size, &mut self.left, rng);
    }
}

// the chance that the opponent holds given tiles, from what is known of its
// rack: each leave by its weight, the rest dealt from the other tiles unseen
struct ThreatOdds<'a> {
    opponent: &'a opponent::OpponentLeaves,
    unseen: &'a [u8],
    rack: usize,
}

impl ThreatOdds<'_> {
    // tiles in tile order
    fn of(&self, tiles: &[u8]) -> f64 {
        let (mut sum, mut total) = (0.0, 0.0);
        let mut ways = Vec::new();
        let mut add = |leave: &[u8], weight: f64| {
            total += weight;
            let held = |of: &[u8], tile: u8| of.iter().filter(|&&other| other == tile).count();
            let unseen = self.unseen.iter().map(|&n| usize::from(n)).sum::<usize>();
            let mut others = unseen.saturating_sub(leave.len());
            let draw = self.rack.saturating_sub(leave.len()).min(others);
            let all = inferred::choose(others, draw);
            ways.clear();
            ways.resize(draw + 1, 0.0);
            ways[0] = 1.0;
            for run in tiles.chunk_by(|a, b| a == b) {
                let kept = held(leave, run[0]);
                let missing = run.len().saturating_sub(kept);
                if missing == 0 {
                    continue;
                }
                let count = usize::from(self.unseen[usize::from(run[0])]).saturating_sub(kept);
                others -= count;
                for drawn in (0..=draw).rev() {
                    ways[drawn] = (missing..=count.min(drawn))
                        .map(|take| ways[drawn - take] * inferred::choose(count, take))
                        .sum();
                }
            }
            let holding = (ways.iter().enumerate())
                .filter(|&(drawn, &ways)| ways > 0.0 && draw - drawn <= others)
                .map(|(drawn, &ways)| ways * inferred::choose(others, draw - drawn))
                .sum::<f64>();
            sum += weight * holding / all;
        };
        match self.opponent {
            opponent::OpponentLeaves::Listed(listed) if listed.is_empty() => add(&[], 1.0),
            opponent::OpponentLeaves::Listed(listed) => {
                for (leave, weight) in listed {
                    add(leave, *weight);
                }
            }
            opponent::OpponentLeaves::Inferred(inferred) if inferred.leaves.is_empty() => {
                add(&[], 1.0);
            }
            opponent::OpponentLeaves::Inferred(inferred) => {
                for i in 0..inferred.leaves.len() {
                    add(inferred.leaves.leave(i), inferred.leaves.weight(i));
                }
            }
        }
        sum / total
    }
}

// dealing the racks' scratch: each tile's count left, the tiles from each tile
// on, the tiles dealt, a rack, and each rack's chance by its number
struct ThreatDeal {
    left: Vec<u8>,
    rest: Vec<usize>,
    held: Vec<u8>,
    rack: Vec<u8>,
    chances: Vec<f64>,
}

impl ThreatDeal {
    fn new() -> Self {
        Self {
            left: Vec::new(),
            rest: Vec::new(),
            held: Vec::new(),
            rack: Vec::new(),
            chances: Vec::new(),
        }
    }

    // emptied, the room of the racks' chances let go, the tiles' lists kept
    fn shrink(&mut self) {
        for list in [&mut self.left, &mut self.held, &mut self.rack] {
            list.clear();
        }
        self.rest.clear();
        self.chances.clear();
        self.chances.shrink_to_fit();
    }
}

// the tables a question walks, the same at each of its steps as at its making:
// its rules, its lexicon's graph, and a leave table of no leaves
pub struct ThreatsTables<'a, N: kwg::Node, L: kwg::Node> {
    pub game_config: &'a game_config::GameConfig,
    pub vocab: &'a movegen::Vocab<N>,
    pub no_leaves: &'a klv::Klv<L>,
}

// what the opponent may play next on a board, by score alone (no leave is
// read): the board as the opponent will find it; the tiles unseen, a count
// each tile (the tiles the watcher would draw stay unseen, so a board with a
// play on it asks after that play); what is known of the opponent's rack (with
// nothing known, a rack's tiles, or all unseen when fewer, are dealt from the
// tiles unseen); how many of the best plays an answer lists (none: all of
// them); and the seed of the racks drawn when a step's time runs out
pub struct ThreatsQuestion<'q> {
    pub board_tiles: &'q [u8],
    pub unseen: &'q [u8],
    pub opponent: opponent::OpponentRack<'q>,
    pub count: Option<usize>,
    pub seed: crate::streams::Seed<rand::rngs::ChaCha20Rng>,
}

// a threats question's buffers: they live with the question, reused from step
// to step, and are given back as it is freed (Threats::free), the lists sized
// by the board, rack, or tiles kept as they are and the room of those that
// grow with what the question walks or deals let go (shrink), so that no
// holder keeps a large question's memory for good; with the generator a
// question of these rules walks on
pub struct ThreatsRoom<M: movegen::Moves> {
    pub move_generator: Option<M>,
    available_tally: Vec<u8>,
    board_tiles: Vec<u8>,
    deal: ThreatDeal,
    racks: Vec<(u32, f64)>,
    rack_tiles: interned::Interned,
    pool: Vec<u8>,
    keys: interned::Interned,
    key: Vec<u8>,
    best: Vec<i32>,
    found: Vec<ThreatFound>,
    found_list: Vec<ThreatFound>,
    order: Vec<u32>,
    lists: movegen::PoolLists,
    lane: ThreatLane,
    lanes_reach: Vec<Vec<(u32, u16, i32)>>,
    reach: Vec<(u16, i32)>,
    reach_from: Vec<usize>,
    square_best: Vec<i32>,
    exact_sums: ThreatSums,
    drawn_sums: ThreatSums,
    spare_sums: ThreatSums,
    onward: Vec<f64>,
    weigher: ThreatWeigher,
}

impl<M: movegen::Moves> ThreatsRoom<M> {
    // a room holding nothing, with this generator, if any
    pub fn new(move_generator: Option<M>) -> Self {
        Self {
            move_generator,
            available_tally: Vec::new(),
            board_tiles: Vec::new(),
            deal: ThreatDeal::new(),
            racks: Vec::new(),
            rack_tiles: interned::Interned::new(),
            pool: Vec::new(),
            keys: interned::Interned::new(),
            key: Vec::new(),
            best: Vec::new(),
            found: Vec::new(),
            found_list: Vec::new(),
            order: Vec::new(),
            lists: Default::default(),
            lane: ThreatLane::new(),
            lanes_reach: Vec::new(),
            reach: Vec::new(),
            reach_from: Vec::new(),
            square_best: Vec::new(),
            exact_sums: ThreatSums::new(),
            drawn_sums: ThreatSums::new(),
            spare_sums: ThreatSums::new(),
            onward: Vec::new(),
            weigher: ThreatWeigher::new(),
        }
    }

    // emptied, the lists sized by the board, rack, or tiles kept, the room of
    // the others let go
    pub fn shrink(&mut self) {
        for list in [
            &mut self.available_tally,
            &mut self.board_tiles,
            &mut self.pool,
            &mut self.key,
        ] {
            list.clear();
        }
        self.deal.shrink();
        self.racks.clear();
        self.racks.shrink_to_fit();
        self.rack_tiles.shrink();
        self.keys.shrink();
        self.best.clear();
        self.best.shrink_to_fit();
        self.square_best.clear();
        self.found.clear();
        self.found.shrink_to_fit();
        self.found_list.clear();
        self.found_list.shrink_to_fit();
        self.order.clear();
        self.order.shrink_to_fit();
        self.lists.shrink();
        self.lane.shrink();
        self.lanes_reach.clear();
        self.lanes_reach.shrink_to_fit();
        self.reach.clear();
        self.reach.shrink_to_fit();
        self.reach_from.clear();
        self.reach_from.shrink_to_fit();
        for sums in [
            &mut self.exact_sums,
            &mut self.drawn_sums,
            &mut self.spare_sums,
        ] {
            sums.shrink();
        }
        self.onward.clear();
        self.onward.shrink_to_fit();
        self.weigher.shrink();
    }
}

// a threats question, every play listed and every rack dealt, weighed a step
// at a time: the racks counted exactly so far (the likeliest first), their
// sums and what an answer reads
pub struct Threats<M: movegen::Moves> {
    keys: interned::Interned, // each multiset's tiles, by its id
    key: Vec<u8>,             // a walk's scratch: a play's multiset
    best: Vec<i32>,
    kept: ThreatTop,
    found: Vec<ThreatFound>,      // plays let go, their words' room kept
    found_list: Vec<ThreatFound>, // empty, with room for a top's heap
    order: Vec<u32>,              // an answer's top plays, best first
    // the square and how many order is of, where it is of kept
    order_of: Option<(Option<usize>, usize)>,
    ranked: Vec<u32>,         // every play kept, best first, once put in order
    ranking: Option<usize>,   // how far that is under way
    page: Option<ThreatPage>, // the plays through the last square asked
    walk: Option<ThreatWalk>,
    lanes: usize,
    all_listed: bool,
    kept_most: usize,
    lists: movegen::PoolLists,
    count: u64, // how many plays there are
    count_asked: Option<usize>,
    lane: ThreatLane,
    lanes_reach: Vec<Vec<(u32, u16, i32)>>,
    reach: Vec<(u16, i32)>,
    out_of_memory: bool,
    reach_from: Vec<usize>,
    reach_lanes: usize,  // lanes counted or placed while reach is built
    reach_placing: bool, // whether reach is done counting, now placing
    square_best: Vec<i32>,
    board_tiles: Vec<u8>, // each square's tile, 0 for none
    cols: usize,
    rack_size: usize,
    opponent_rack: usize,
    twice: bool,            // whether the top plays take a walk of their own
    racks: Vec<(u32, f64)>, // each rack's number in rack_tiles, its chance
    rack_tiles: interned::Interned,
    counted: usize,
    covered: f64,
    exact_sums: ThreatSums,
    weigher: ThreatWeigher,
    rng: rand::rngs::ChaCha20Rng,
    list_ms: f64,
    drawn: (ThreatSums, f64, usize), // last weighing's draws, weights, count
    spare_sums: ThreatSums,          // room for the next weighing's draws
    onward: Vec<f64>,                // from each rack on, the chances summed
    making: Option<ThreatMaking>,    // none once all are made
    opponent: opponent::OpponentLeaves,
    early: ThreatEarly,
    pool: Vec<u8>,
    available_tally: Vec<u8>, // the tiles unseen, as the question read them
    deal: ThreatDeal,
    move_generator: M,
    memory: Option<endgame::MemoryLimit>, // keep_within's
}

// a step of a question: when the racks stop being counted exactly and drawn
// instead (none: never), whether steps go on drawing racks while plays are
// listed (else only one with no answer yet does), when the step's time ends
// (none: no end), a flag that stops it once set (none: none), how long on the
// step's clock between the times it says how far it has got (none: it never
// says), whether it weighs at all, how many of the best plays its answer lists
// (none: as many as the question was asked), and the square they all place a
// tile on, as its row and column (none: any)
pub struct ThreatsStep<'s> {
    pub half: Option<f64>,
    pub draws: bool,
    pub deadline: Option<f64>,
    pub stop: Option<&'s std::sync::atomic::AtomicBool>,
    pub every: Option<f64>,
    pub weigh: bool,
    pub count: Option<usize>,
    pub square: Option<[usize; 2]>,
}

// racks to draw in place of listing every play: how many, whether each
// square's plays are weighed (else each rack's best play alone), how many of
// the best plays found are listed (none: as many as the question was asked),
// the square they all place a tile on (none: any), and a flag that stops it
// once set. An answer's bingo is then a rack's best play taking all of it
pub struct ThreatsDraw<'s> {
    pub racks: usize,
    pub squares: bool,
    pub count: Option<usize>,
    pub square: Option<[usize; 2]>,
    pub stop: Option<&'s std::sync::atomic::AtomicBool>,
}

// a play the opponent may make, as a step's answer lists it: the play, its
// score, the tiles it places in tile order (0 for a blank), and the chance the
// opponent's rack holds them
pub struct ThreatPlay<'a> {
    pub down: bool,
    pub lane: i8,
    pub idx: i8,
    pub word: &'a [u8],
    pub score: equity::Equity,
    pub tiles: &'a [u8],
    pub chance: f64,
}

// an answer's plays
pub struct ThreatPlays<'a> {
    held: &'a [ThreatFound],
    order: &'a [u32], // those it lists, the best first
    keys: &'a interned::Interned,
    holds: ThreatTotal<'a>,
    odds: Option<ThreatOdds<'a>>, // in place of holds
}

impl<'a> ThreatPlays<'a> {
    pub fn iter(&self) -> impl Iterator<Item = ThreatPlay<'a>> + '_ {
        (self.order.iter())
            .map(|&at| &self.held[at as usize])
            .map(|play| ThreatPlay {
                down: play.down,
                lane: play.lane,
                idx: play.idx,
                word: &play.word,
                score: equity::Equity::new(play.score),
                tiles: self.keys.get(play.id as usize),
                chance: match &self.odds {
                    Some(odds) => odds.of(self.keys.get(play.id as usize)),
                    None => self.holds.at(play.id as usize),
                },
            })
    }

    // of those listed, count of them from the one at from on, or as many as
    // there are
    pub fn part(&mut self, from: usize, count: usize) {
        let (_, after) = self.order.split_at(from.min(self.order.len()));
        self.order = &after[..count.min(after.len())];
    }

    // none listed, as an answer with no room for its plays gives them
    pub fn clear(&mut self) {
        self.order = &[];
    }
}

// an empty square, as a step's answer gives it: the best score in points of a
// play placing a tile on it (0 if none does), the chance the opponent holds a
// play that does and scores that much, the expected score in points of the
// opponent's best play placing a tile on it (a rack with none scoring 0), and
// the chance the opponent holds any play placing a tile on it
pub struct ThreatSquare {
    pub best: i32,
    pub chance: f64,
    pub expected: f64,
    pub reach: f64,
}

// a board's squares, as a step's answer gives them
pub struct ThreatSquares<'a> {
    board_tiles: &'a [u8],
    square_best: &'a [i32],
    early_best: Option<&'a [i32]>, // the drawn racks', which chance is of
    chance: ThreatTotal<'a>,
    expected: ThreatTotal<'a>,
    reach: ThreatTotal<'a>,
}

impl ThreatSquares<'_> {
    // the square at (row * cols + col): none where a tile is
    pub fn get(&self, at: usize) -> Option<ThreatSquare> {
        let early = self.early_best.map_or(i32::MIN, |best| best[at]);
        let best = self.square_best[at].max(early);
        (self.board_tiles[at] == 0).then(|| ThreatSquare {
            best: equity::Equity::new(best.max(0)).descaled().raw(),
            chance: match self.early_best {
                Some(_) if best > early => 0.0,
                _ => self.chance.at(at),
            },
            expected: self.expected.at(at) / equity::SCALE as f64,
            reach: self.reach.at(at),
        })
    }
}

// what the opponent may play, by its rack's chance of holding the tiles: how
// many distinct racks it may hold; how many plays it may make of the tiles
// unseen; its best play's expected score in points (0 with no play); the
// chance it holds a play of a whole rack (none: its rack holds fewer); the
// chance the racks counted exactly hold; how many racks were drawn; the time
// listing every play took; whether every play is listed and every rack counted
// (else each chance and expected score is the counted racks' exact sums plus
// an unbiased estimate of the rest's from racks drawn among them); how far the
// listing has got, from 0 to 1; whether part of it did not fit in memory; its
// plays; and its squares
pub struct ThreatsAnswer<'a> {
    pub racks: usize,
    pub count: u64,
    pub expected_best: f64,
    pub bingo: Option<f64>,
    pub covered: f64,
    pub samples: usize,
    pub list_ms: f64,
    pub exact: bool,
    pub walked: f64,
    pub out_of_memory: bool,
    pub plays: ThreatPlays<'a>,
    pub squares: ThreatSquares<'a>,
}

impl<M: movegen::Moves> Threats<M> {
    // the question made in room, every check passed before its buffers are
    // taken (the room is then emptied, its generator taken, or one made); the
    // racks are yet to be made (make_racks)
    pub fn begin(
        game_config: &game_config::GameConfig,
        room: &mut ThreatsRoom<M>,
        question: ThreatsQuestion<'_>,
    ) -> error::Returns<Self> {
        let rack_size = game_config.rack_size() as usize;
        let alphabet_len = game_config.alphabet().len() as usize;
        let dim = game_config.board_layout().dim();
        let cols = dim.cols as usize;
        let squares = dim.rows as usize * cols;
        room.available_tally.clear();
        room.board_tiles.clear();
        room.available_tally
            .try_reserve_exact(question.unseen.len())?;
        room.board_tiles
            .try_reserve_exact(question.board_tiles.len())?;
        room.available_tally.extend_from_slice(question.unseen);
        room.board_tiles.extend_from_slice(question.board_tiles);
        let unseen = &room.available_tally;
        let num_unseen = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let opponent_rack = rack_size.min(num_unseen);
        let opponent = opponent::opponent_leaves(question.opponent, opponent_rack, unseen)?;
        // filled by make_racks
        room.rack_tiles.clear();
        room.racks.clear();
        let ThreatDeal {
            left,
            rest,
            held,
            rack,
            chances,
        } = &mut room.deal;
        chances.clear();
        left.clear();
        rest.clear();
        held.clear();
        rack.clear();
        left.try_reserve_exact(alphabet_len)?;
        rest.try_reserve_exact(alphabet_len + 1)?;
        held.try_reserve_exact(opponent_rack)?;
        rack.try_reserve_exact(opponent_rack)?;
        left.resize(alphabet_len, 0);
        rest.resize(alphabet_len + 1, 0);
        let mut path = Vec::new();
        path.try_reserve_exact(alphabet_len)?;
        path.resize(alphabet_len, 0);

        room.pool.clear();
        room.weigher.rack_square.clear();
        room.square_best.clear();
        room.pool.try_reserve_exact(num_unseen)?;
        room.weigher.rack_square.try_reserve_exact(squares)?;
        room.square_best.try_reserve_exact(squares)?;
        room.pool.extend(
            (0u8..)
                .zip(unseen.iter())
                .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
        );
        room.weigher.rack_square.resize(squares, (usize::MAX, 0));
        room.weigher.stamp = 0;
        room.square_best.resize(squares, i32::MIN);
        let move_generator = match room.move_generator.take() {
            Some(mut move_generator) => {
                move_generator.reset_for_another_kwg();
                move_generator
            }
            None => {
                M::check_board(game_config)?;
                M::new_within(game_config, None).ok_or(endgame::Refused)?
            }
        };
        // every check passed: the room's buffers are the question's, the
        // others emptied as a new question's are made
        let room = std::mem::replace(room, ThreatsRoom::new(None));
        let (mut exact_sums, mut drawn_sums) = (room.exact_sums, room.drawn_sums);
        exact_sums.empty();
        drawn_sums.empty();
        let (mut keys, mut lists, mut lane) = (room.keys, room.lists, room.lane);
        keys.clear();
        lists.clear();
        lane.clear();
        let mut reach_from = room.reach_from;
        reach_from.clear();
        let (mut lanes_reach, mut reach, mut best) = (room.lanes_reach, room.reach, room.best);
        lanes_reach.clear();
        reach.clear();
        best.clear();
        Ok(Self {
            opponent,
            early: ThreatEarly::new(),
            exact_sums,
            weigher: room.weigher,
            keys,
            key: room.key,
            best,
            kept: ThreatTop::new(0),
            found: room.found,
            found_list: room.found_list,
            order: room.order,
            order_of: None,
            ranked: Vec::new(),
            ranking: None,
            page: None,
            walk: None,
            lanes: dim.rows as usize + cols,
            all_listed: false,
            kept_most: 0,
            lists,
            count: 0,
            count_asked: question.count,
            lane,
            lanes_reach,
            reach,
            out_of_memory: false,
            reach_from,
            reach_lanes: 0,
            reach_placing: false,
            square_best: room.square_best,
            board_tiles: room.board_tiles,
            cols,
            rack_size,
            opponent_rack,
            twice: M::walks_pool_twice(game_config),
            racks: room.racks,
            rack_tiles: room.rack_tiles,
            counted: 0,
            covered: 0.0,
            rng: question.seed.rng(),
            list_ms: 0.0,
            drawn: (drawn_sums, 0.0, 0),
            spare_sums: room.spare_sums,
            onward: room.onward,
            making: Some(ThreatMaking {
                next: 0,
                path,
                resuming: false,
                sorting: None,
                summing: None,
                size: 1,
            }),
            pool: room.pool,
            available_tally: room.available_tally,
            deal: room.deal,
            move_generator,
            memory: None,
        })
    }

    // begin's, its racks all made; refused, the room is given back
    pub fn new(
        game_config: &game_config::GameConfig,
        room: &mut ThreatsRoom<M>,
        question: ThreatsQuestion<'_>,
    ) -> error::Returns<Self> {
        let mut made = Self::begin(game_config, room, question)?;
        match made.make_racks(None, &|| 0.0) {
            Ok(_) => Ok(made),
            Err(e) => {
                *room = made.free();
                Err(e)
            }
        }
    }

    // held to this memory from here on: its racks refused, or its plays left
    // out_of_memory, once there is no room to go on
    pub fn keep_within(&mut self, memory: Option<endgame::MemoryLimit>) {
        self.move_generator.begin_within(memory.clone());
        self.memory = memory;
    }

    // whether every rack is made, till deadline if given. A rack's chance is
    // its leave's, and the rest of it dealt from the tiles unseen but the
    // leave's; after an exchange, its weight's share
    pub fn make_racks(
        &mut self,
        deadline: Option<f64>,
        now: &impl Fn() -> f64,
    ) -> error::Returns<bool> {
        let Some(mut making) = self.making.take() else {
            return Ok(true);
        };
        let opponent_rack = self.opponent_rack;
        let unseen = &self.available_tally;
        let rack_tiles = &mut self.rack_tiles;
        let racks = &mut self.racks;
        let onward = &mut self.onward;
        let ThreatDeal {
            left,
            rest,
            held,
            rack,
            chances,
        } = &mut self.deal;
        // each leave the opponent may keep, with its weight, read where it is
        // held; none (no kept leaves, or an inference holding none) deals the
        // whole rack
        let opponent = &self.opponent;
        let kept = match opponent {
            opponent::OpponentLeaves::Listed(listed) => listed.len(),
            opponent::OpponentLeaves::Inferred(inferred) => inferred.leaves.len(),
        };
        let leaves = kept.max(1);
        let leave = |i: usize| match opponent {
            _ if kept == 0 => (&[][..], 1.0),
            opponent::OpponentLeaves::Listed(listed) => (&listed[i].0[..], listed[i].1),
            opponent::OpponentLeaves::Inferred(inferred) => {
                (inferred.leaves.leave(i), inferred.leaves.weight(i))
            }
        };
        // after an exchange, the racks its mover may hold now, each whole
        let exchange_racks = match opponent {
            opponent::OpponentLeaves::Inferred(inferred) => inferred.racks.as_deref(),
            opponent::OpponentLeaves::Listed(_) => None,
        };
        let total = (0..leaves).map(|i| leave(i).1).sum::<f64>();
        // held to a memory, the room of every rack at once where it fits; else
        // the lists grow as the racks come
        let mut fits = false;
        if let Some(memory) = &self.memory
            && chances.is_empty()
            && making.sorting.is_none()
        {
            let most = match exchange_racks {
                Some(racks) => racks.num_racks(),
                // every tile unseen, a single rack: no room worth asking for
                None if self.pool.len() == opponent_rack => 0,
                None if kept == 0 => num_draws(unseen, opponent_rack),
                None => {
                    let every = num_draws(unseen, opponent_rack);
                    let mut most = 0usize;
                    for i in 0..leaves {
                        let (leave, _) = leave(i);
                        left.copy_from_slice(unseen);
                        for &tile in leave {
                            left[tile as usize] -= 1;
                        }
                        most = most.saturating_add(num_draws(left, opponent_rack - leave.len()));
                        if most >= every {
                            break;
                        }
                    }
                    most.min(every)
                }
            };
            fits = memory.has_room(racks_bytes(most, opponent_rack))
                && chances.try_reserve_exact(most).is_ok()
                && (rack_tiles.reserve(most, most.saturating_mul(opponent_rack))).is_some();
        }
        let mut at = deadline.map(|_| now());
        loop {
            let before = at;
            let mut budget = if deadline.is_some() {
                making.size
            } else if self.memory.is_some() {
                infer::PAUSE_AFTER as u64
            } else {
                u64::MAX
            };
            let mut refused = false;
            let mut add = |tiles: &[u8], chance: f64| {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                if chances.try_reserve(1).is_err() {
                    refused = true;
                    return false;
                }
                match rack_tiles.add(tiles) {
                    Some((id, false)) => chances[id as usize] += chance,
                    Some((_, true)) => chances.push(chance),
                    None => refused = true,
                }
                !refused
            };
            let done = match making.sorting {
                None => match exchange_racks {
                    Some(racks) => {
                        let total = racks.total();
                        left.resize(racks.num_letters(), 0);
                        let stopped =
                            racks.each_rack_from(making.next, left, |_, counts, weight| {
                                rack.clear();
                                rack.extend((0u8..).zip(counts.iter()).flat_map(
                                    |(tile, &count)| std::iter::repeat_n(tile, count as usize),
                                ));
                                add(rack, weight / total)
                            });
                        making.next = stopped.unwrap_or(0);
                        stopped.is_none()
                    }
                    None => {
                        let mut stopped = false;
                        while !stopped && making.next < leaves {
                            let (leave, weight) = leave(making.next);
                            if weight == 0.0 {
                                making.next += 1;
                                continue;
                            }
                            left.copy_from_slice(unseen);
                            for &tile in leave {
                                left[tile as usize] -= 1;
                            }
                            for tile in (0..left.len()).rev() {
                                rest[tile] = rest[tile + 1] + left[tile] as usize;
                            }
                            let more = opponent_rack - leave.len();
                            let chance = weight / total / inferred::choose(rest[0], more);
                            held.clear();
                            stopped = deal(
                                (left, rest),
                                (0, more, chance),
                                held,
                                (&mut making.path, &mut making.resuming),
                                &mut |dealt, ways| {
                                    rack.clear();
                                    rack.extend_from_slice(leave);
                                    rack.extend_from_slice(dealt);
                                    rack.sort_unstable();
                                    add(rack, ways)
                                },
                            );
                            making.resuming = stopped;
                            if !stopped {
                                making.next += 1;
                            }
                        }
                        !stopped
                    }
                },
                Some(_) => false,
            };
            // its lists may double, and then be put in order
            refused |= making.sorting.is_none()
                && !fits
                && (self.memory.as_ref()).is_some_and(|memory| {
                    !memory.has_room(racks_bytes(chances.len(), opponent_rack))
                });
            if refused {
                self.making = Some(making);
                return Err(Box::new(endgame::Refused));
            }
            if done {
                racks.clear();
                if racks.try_reserve_exact(chances.len()).is_err() {
                    self.making = Some(making);
                    return Err(Box::new(endgame::Refused));
                }
                racks.extend((0..).zip(chances.iter().copied()));
                if deadline.is_none() {
                    racks.sort_unstable_by(|a, b| rack_order(rack_tiles, a, b));
                    onward.clear();
                    if onward.try_reserve_exact(racks.len()).is_err() {
                        self.making = Some(making);
                        return Err(Box::new(endgame::Refused));
                    }
                    onward.resize(racks.len(), 0.0);
                    making.sorting = Some((false, 1));
                    making.summing = Some((racks.len(), 0.0, 0.0));
                } else {
                    making.sorting = Some((true, racks.len() / 2));
                }
                making.size = 1;
            } else if let Some((mut left, mut sum, mut compensation)) = making.summing {
                let mut adds = budget;
                while left > 0 && adds > 0 {
                    left -= 1;
                    let chance = racks[left].1;
                    let next = sum + chance;
                    compensation += (sum.max(chance) - next) + sum.min(chance);
                    sum = next;
                    onward[left] = sum + compensation;
                    adds -= 1;
                }
                if left == 0 {
                    return Ok(true);
                }
                making.summing = Some((left, sum, compensation));
            } else if let Some((building, mut place)) = making.sorting {
                let len = racks.len();
                let mut sifts = budget;
                if building {
                    while place > 0 && sifts > 0 {
                        place -= 1;
                        sift_down(racks, rack_tiles, place, len);
                        sifts -= 1;
                    }
                    if place > 0 {
                        making.sorting = Some((true, place));
                    } else {
                        making.sorting = Some((false, len));
                        place = len;
                    }
                }
                if let Some((false, _)) = making.sorting {
                    while place > 1 && sifts > 0 {
                        place -= 1;
                        racks.swap(0, place);
                        sift_down(racks, rack_tiles, 0, place);
                        sifts -= 1;
                    }
                    if place <= 1 {
                        onward.clear();
                        if onward.try_reserve_exact(len).is_err() {
                            self.making = Some(making);
                            return Err(Box::new(endgame::Refused));
                        }
                        onward.resize(len, 0.0);
                        making.summing = Some((len, 0.0, 0.0));
                    } else {
                        making.sorting = Some((false, place));
                    }
                }
            }
            let (Some(deadline), Some(before)) = (deadline, before) else {
                continue;
            };
            let now_at = now();
            at = Some(now_at);
            making.size = paced(making.size, (before, now_at, deadline));
            if now_at >= deadline {
                self.making = Some(making);
                return Ok(false);
            }
        }
    }

    // the question let go, its buffers given back as a room (ThreatsRoom),
    // shrunk, with its generator, whose walk's buffers are let go alike
    pub fn free(mut self) -> ThreatsRoom<M> {
        self.move_generator.shrink_walk_buffers();
        if self.memory.is_some() {
            self.move_generator.begin_within(None);
        }
        if let Some(walk) = self.walk.take() {
            self.retire_top(walk.top);
        }
        if let Some(page) = self.page.take() {
            self.retire_top(page.walk.top);
        }
        if let Some(told) = self.early.told.take() {
            self.retire_top(told);
        }
        let kept = std::mem::replace(&mut self.kept, ThreatTop::new(0));
        self.retire_top(kept);
        let mut room = ThreatsRoom {
            move_generator: Some(self.move_generator),
            available_tally: self.available_tally,
            board_tiles: self.board_tiles,
            deal: self.deal,
            racks: self.racks,
            rack_tiles: self.rack_tiles,
            pool: self.pool,
            keys: self.keys,
            key: self.key,
            best: self.best,
            found: self.found,
            found_list: self.found_list,
            order: self.order,
            lists: self.lists,
            lane: self.lane,
            lanes_reach: self.lanes_reach,
            reach: self.reach,
            reach_from: self.reach_from,
            square_best: self.square_best,
            exact_sums: self.exact_sums,
            drawn_sums: self.drawn.0,
            spare_sums: self.spare_sums,
            onward: self.onward,
            weigher: self.weigher,
        };
        room.shrink();
        room
    }

    // how many of the best plays an answer lists unless a step says
    pub fn count_asked(&self) -> Option<usize> {
        self.count_asked
    }

    // a top of most plays, taking over the room of plays let go
    fn top(&mut self, most: usize) -> ThreatTop {
        ThreatTop {
            most,
            heap: std::mem::take(&mut self.found_list).into(),
            spare: std::mem::take(&mut self.found),
            first: None,
        }
    }

    // whether every play is listed, and in order if steps have begun to put
    // them so, and every rack counted
    pub fn is_exact(&self) -> bool {
        self.all_listed
            && self.counted == self.racks.len()
            && self.walk.is_none()
            && self.ranking.is_none()
    }

    // how many plays are kept: all, or as many as asked for
    pub fn num_kept(&self) -> usize {
        self.kept.heap.len()
    }

    // the plays kept put in order from where the last step left off, till told
    // to pause; none on a refused growth
    fn rank_kept(&mut self, pause: impl Fn() -> bool) -> Option<()> {
        let held = self.kept.heap.as_slice();
        if self.ranking.is_none() {
            if self.ranked.len() == held.len() {
                return Some(());
            }
            self.ranked.try_reserve_exact(held.len()).ok()?;
            self.ranked.extend((0..).zip(held).map(|(at, _)| at));
        }
        let mut at = self.ranking.unwrap_or(0);
        let rank = |&a: &u32, &b: &u32| held[a as usize].cmp(&held[b as usize]);
        let is_done = infer::sort_in_steps(&mut self.ranked, rank, (&mut at, pause));
        self.ranking = (!is_done).then_some(at);
        Some(())
    }

    // a top let go, its plays' room kept for the next top
    fn retire_top(&mut self, top: ThreatTop) {
        self.retire_list(top.heap.into_vec());
        self.retire_list(top.spare);
    }

    // plays let go, their room kept in found (let go with them where found's
    // growth is refused), and the larger empty list kept for a top's heap
    fn retire_list(&mut self, mut list: Vec<ThreatFound>) {
        if list.capacity() > self.found.capacity() {
            std::mem::swap(&mut list, &mut self.found);
        }
        if self.found.try_reserve(list.len()).is_ok() {
            self.found.append(&mut list);
        }
        list.clear();
        if list.capacity() > self.found_list.capacity() {
            self.found_list = list;
        }
    }

    // a walk from lane on, its top of most plays
    pub fn new_walk(&mut self, most: usize, lane: usize) {
        let walk = ThreatWalk::new(self.top(most), lane);
        if let Some(old) = self.walk.replace(walk) {
            self.retire_top(old.top);
        }
    }

    fn walk_passes(&self) -> usize {
        if self.twice {
            2 * self.lanes
        } else {
            self.lanes
        }
    }

    // how many units its lanes hold, and how many plays it gave, if counted
    fn snapshot_walk<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        pass: ThreatPass,
        top: &mut ThreatTop,
    ) -> Option<(u64, u64)> {
        if self.pool.is_empty() {
            return Some((0, 0));
        }
        let board_snapshot = movegen::BoardSnapshot::new(
            &self.board_tiles,
            tables.game_config,
            tables.vocab,
            tables.no_leaves,
        );
        let cols = self.cols;
        let twice = self.twice;
        let aggregate = !self.all_listed && matches!(pass, ThreatPass::Lanes(..));
        let keys = &mut self.keys;
        let best = &mut self.best;
        let lane_reach = &mut self.lane;
        let stride = self.cols.max(self.lanes - self.cols);
        let square_best = &mut self.square_best;
        let mut given = 0;
        let most = top.most;
        let through = match pass {
            ThreatPass::Through(at, ..) => Some(at),
            _ => None,
        };
        let key = &mut self.key;
        let mut held = true;
        let found = |down: bool, lane: i8, idx: i8, word: &[u8], score: i32| {
            if !held {
                return;
            }
            if let Some(through) = through
                && !placed_squares((down, lane, idx, word), cols).any(|at| at == through)
            {
                return;
            }
            threat_key::<M::Scorer>(word, key);
            if best.try_reserve(1).is_err() {
                held = false;
                return;
            }
            let id = match keys.add(key) {
                Some((id, false)) => {
                    if aggregate {
                        best[id as usize] = best[id as usize].max(score);
                    }
                    id
                }
                Some((id, true)) => {
                    best.push(if aggregate { score } else { i32::MIN });
                    id
                }
                None => {
                    held = false;
                    return;
                }
            };
            if aggregate {
                given += 1;
                for along in placed_along((idx, word)) {
                    let at = square_at(down, (lane as usize, along), cols);
                    square_best[at] = square_best[at].max(score);
                    if !lane_reach.reach(id, along, stride, score) {
                        held = false;
                        return;
                    }
                }
            }
            held = top.offer((down, lane, idx, word), score, id);
        };
        let lists = &mut self.lists;
        let pass = match pass {
            ThreatPass::Through(at, window, part, floor) if twice => {
                let square = ((at / cols) as i8, (at % cols) as i8);
                movegen::PoolPass::Top(window, most, lists, floor, Some(square), part)
            }
            ThreatPass::Through(_, window, part, _) => {
                let budget = window.window.end - window.window.start;
                movegen::PoolPass::Best(window, budget, lists, part)
            }
            // a window of n multisets walks at most n blank choices
            ThreatPass::Lanes(window, part) if aggregate || !twice => {
                let budget = window.window.end - window.window.start;
                movegen::PoolPass::Best(window, budget, lists, part)
            }
            ThreatPass::Lanes(window, _) => movegen::PoolPass::Every(window),
            ThreatPass::Top(window, part, floor) => {
                movegen::PoolPass::Top(window, most, lists, floor, None, part)
            }
        };
        let seen = (self.move_generator).walk_pool(&board_snapshot, &self.pool, pass, found);
        (held && !self.move_generator.out_of_memory()).then_some((seen, given))
    }

    // the walk under way, lane by lane, till the deadline (none: to its end)
    // or the stop is set, the clock read by now (in milliseconds) after each
    // lane: where every play is listed, the reach of each multiset built, a
    // lane at a time; once the walk is done, the plays it kept. Each every
    // (none: never) since said, progress hears the share of the plays listed
    // and of the racks' chance counted, and said becomes the time it heard.
    // The time it reached, none where there is no walk or no memory to go on
    pub fn walk_lanes<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        (deadline, stop): (Option<f64>, Option<&std::sync::atomic::AtomicBool>),
        now: &impl Fn() -> f64,
        (every, said, progress): (
            Option<f64>,
            &mut f64,
            &mut impl FnMut(f64, f64) -> error::Returns<()>,
        ),
    ) -> error::Returns<Option<f64>> {
        if self.walk.is_none() || self.out_of_memory {
            return Ok(None);
        }
        let rows = self.lanes - self.cols;
        let passes = self.walk_passes();
        let from = now();
        let mut at = from;
        let mut walked = false;
        while let Some(mut walk) = self.walk.take() {
            if walked && every.is_some_and(|every| at >= *said + every) {
                *said = at;
                if let Err(e) = progress(self.walked_of(Some(&walk)), self.covered) {
                    self.walk = Some(walk);
                    return Err(e);
                }
            }
            if walked
                && (deadline.is_some_and(|deadline| at >= deadline)
                    || stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed)))
            {
                self.walk = Some(walk);
                break;
            }
            if (self.memory.as_ref()).is_some_and(|memory| memory.room() == 0) {
                self.out_of_memory = true;
                self.walk = Some(walk);
                break;
            }
            if walk.lane == passes {
                if !self.all_listed {
                    // every lane walked: the pool lists kept from lane to lane
                    // are let go before the reach is built
                    self.lists.shrink();
                    let keys = self.keys.len();
                    if !self.reach_placing {
                        if self.reach_from.is_empty() {
                            if self.reach_from.try_reserve_exact(keys + 1).is_err() {
                                self.out_of_memory = true;
                                self.walk = Some(walk);
                                break;
                            }
                            self.reach_from.resize(keys + 1, 0usize);
                        }
                        if let Some(lane) = self.lanes_reach.get(self.reach_lanes) {
                            for &(id, _, _) in lane {
                                self.reach_from[id as usize + 1] += 1;
                            }
                            self.reach_lanes += 1;
                        } else {
                            for id in 0..keys {
                                self.reach_from[id + 1] += self.reach_from[id];
                            }
                            self.reach.clear();
                            if self.reach.try_reserve_exact(self.reach_from[keys]).is_err() {
                                self.out_of_memory = true;
                                self.walk = Some(walk);
                                break;
                            }
                            self.reach.resize(self.reach_from[keys], (0u16, 0i32));
                            self.reach_placing = true;
                            self.reach_lanes = 0;
                        }
                    } else if let Some(lane) = self.lanes_reach.get_mut(self.reach_lanes) {
                        // each id's start is its next place while placing, so
                        // that it ends where the next id starts
                        for (id, along, score) in std::mem::take(lane) {
                            self.reach[self.reach_from[id as usize]] = (along, score);
                            self.reach_from[id as usize] += 1;
                        }
                        self.reach_lanes += 1;
                    } else {
                        let squares = self.square_best.len();
                        if self.exact_sums.refill(keys, squares).is_none() {
                            self.exact_sums.empty();
                            self.out_of_memory = true;
                            self.walk = Some(walk);
                            break;
                        }
                        // placed, each id's start is where the one before it
                        // ended, and the lanes' reach is let go
                        self.reach_from.copy_within(0..keys, 1);
                        self.reach_from[0] = 0;
                        self.lanes_reach.clear();
                        self.lanes_reach.shrink_to_fit();
                        self.all_listed = true;
                    }
                    if !self.all_listed {
                        walked = true;
                        if deadline.is_some() || every.is_some() {
                            at = now();
                        }
                        self.walk = Some(walk);
                        continue;
                    }
                }
                self.kept_most = walk.top.most;
                let kept = std::mem::replace(&mut self.kept, walk.top);
                self.order_of = None;
                self.ranked.clear();
                self.ranking = None;
                self.retire_top(kept);
                let spare = std::mem::take(&mut self.kept.spare);
                self.retire_list(spare);
                break;
            }
            let lane = walk.lane % self.lanes;
            let lanes = if lane < rows {
                (1 << lane, 0)
            } else {
                (0, 1 << (lane - rows))
            };
            let size = if deadline.is_some() {
                walk.size
            } else {
                u64::MAX
            };
            let to = walk.from.saturating_add(size);
            let before = at;
            let window = movegen::PoolWindow {
                lanes,
                window: walk.from..to,
            };
            let pass = if walk.lane < self.lanes {
                ThreatPass::Lanes(window, &mut walk.part)
            } else {
                ThreatPass::Top(window, &mut walk.part, &mut walk.floor)
            };
            match self.snapshot_walk(tables, pass, &mut walk.top) {
                Some((seen, given)) => {
                    walk.seen = seen;
                    let met = walk.part.met().take();
                    walk.left_out |= met.map_or(given != 0, |met| met != given);
                    self.count += met.unwrap_or(given);
                }
                None => {
                    self.out_of_memory = true;
                    self.walk = Some(walk);
                    break;
                }
            }
            walked = true;
            if deadline.is_some() || every.is_some() {
                at = now();
            }
            if let Some(deadline) = deadline {
                walk.size = paced(walk.size, (before, at, deadline));
            }
            let stopped = walk.part.stopped_at();
            if walk.seen <= to && stopped.is_none() {
                if !self.all_listed && walk.lane < self.lanes {
                    let cols = self.cols;
                    let at = |along: usize| {
                        if lane < rows {
                            lane * cols + along
                        } else {
                            along * cols + (lane - rows)
                        }
                    };
                    let stride = cols.max(rows);
                    match self.lane.drained(at, stride) {
                        Some(reached) if self.lanes_reach.try_reserve(1).is_ok() => {
                            self.lanes_reach.push(reached);
                        }
                        _ => {
                            self.out_of_memory = true;
                            self.walk = Some(walk);
                            break;
                        }
                    }
                }
                walk.lane += 1;
                if self.twice && walk.lane == self.lanes && !walk.left_out {
                    // nothing for a second walk to find
                    walk.lane = passes;
                } else if self.twice && walk.lane == self.lanes {
                    // the plays so far, found again by the second walk
                    let top = &mut walk.top;
                    if top.heap.len() == top.most
                        && let Some(worst) = top.heap.peek()
                    {
                        walk.floor.raise(worst.score - 1);
                    }
                    if top.spare.try_reserve(top.heap.len()).is_ok() {
                        top.spare.extend(top.heap.drain());
                    } else {
                        top.heap.clear();
                    }
                }
                // the second walk passes over the lanes the first found no
                // play in
                while (self.lanes..passes).contains(&walk.lane)
                    && (self.lanes_reach.get(walk.lane - self.lanes))
                        .is_some_and(|reached| reached.is_empty())
                {
                    walk.lane += 1;
                }
                walk.from = 0;
                walk.seen = 0;
                walk.size = 1;
                // a lane's lists cleared, their room kept for the next: held
                // end to end, that room is the largest one lane's lists
                self.lists.clear();
            } else {
                walk.from = stopped.unwrap_or(to);
            }
            self.walk = Some(walk);
        }
        let to = if deadline.is_some() { at } else { now() };
        self.list_ms += to - from;
        Ok(Some(to))
    }

    // the plays through a square walked on from where the last step left them,
    // if it was the same square's and kept as many, till the deadline (none:
    // to their end) or the stop is set, a window at least; whether there were
    // any left to walk
    fn walk_page<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        (square, most): (usize, usize),
        (deadline, stop): (Option<f64>, Option<&std::sync::atomic::AtomicBool>),
        now: &impl Fn() -> f64,
    ) -> bool {
        let mut page = match self.page.take() {
            Some(page) if page.square == square && page.walk.top.most >= most => page,
            other => {
                if let Some(other) = other {
                    self.retire_top(other.walk.top);
                }
                ThreatPage {
                    square,
                    walk: ThreatWalk::new(self.top(most), 0),
                    lists: Default::default(),
                    refused: false,
                }
            }
        };
        let was_done = page.is_done();
        let mut at = deadline.map(|_| now());
        while !page.is_done() {
            let ThreatWalk {
                lane,
                from,
                size,
                top,
                floor,
                part,
                ..
            } = &mut page.walk;
            let to = from.saturating_add(deadline.map_or(u64::MAX, |_| *size));
            let window = movegen::PoolWindow {
                lanes: match lane {
                    0 => (1 << (square / self.cols), 0),
                    _ => (0, 1 << (square % self.cols)),
                },
                window: *from..to,
            };
            std::mem::swap(&mut self.lists, &mut page.lists);
            let pass = ThreatPass::Through(square, window, part, floor);
            let seen = self.snapshot_walk(tables, pass, top);
            std::mem::swap(&mut self.lists, &mut page.lists);
            let Some((seen, _)) = seen else {
                page.refused = true;
                break;
            };
            part.met().take();
            // once as many as asked are found, none worth less than the last
            // of them is listed
            if top.heap.len() == top.most
                && let Some(worst) = top.heap.peek()
            {
                floor.raise(worst.score - 1);
            }
            let stopped = part.stopped_at();
            if seen <= to && stopped.is_none() {
                (*lane, *from, *size) = (*lane + 1, 0, 1);
                page.lists.clear();
            } else {
                *from = stopped.unwrap_or(to);
            }
            if let (Some(deadline), Some(before)) = (deadline, at) {
                let after = now();
                page.walk.size = paced(page.walk.size, (before, after, deadline));
                at = Some(after);
                if after >= deadline {
                    break;
                }
            }
            if stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed)) {
                break;
            }
        }
        if page.is_done() {
            page.lists.shrink();
        }
        self.page = Some(page);
        !was_done
    }

    // the share of the plays listed, as walk leaves it
    fn walked_of(&self, walk: Option<&ThreatWalk>) -> f64 {
        match walk {
            // every lane walked, reach not yet built
            Some(walk) if walk.lane == self.walk_passes() => 1.0 - 1e-9,
            Some(walk) if walk.seen > 0 => {
                (walk.lane as f64 + walk.from as f64 / walk.seen as f64) / self.walk_passes() as f64
            }
            Some(walk) => walk.lane as f64 / self.walk_passes() as f64,
            None if !self.all_listed => 0.0,
            None => 1.0,
        }
    }

    // the racks not yet counted counted exactly, the likeliest first, till
    // half (if given) passes, then racks drawn from those left (each as likely
    // as its chance) till the deadline does; and the answer. Each rack weighs
    // its chance in (ThreatWeigher::weigh), each draw the chance left over the
    // draws. A step that does not weigh answers from the last one's draws. The
    // plays: those placing a tile on the step's square if it has one, as many
    // of them as it asks (else as many as the question asked). Each every the
    // step gives, progress hears the share of the plays listed and of the
    // racks' chance counted
    pub fn step<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        step: ThreatsStep<'_>,
        now: &impl Fn() -> f64,
        progress: &mut impl FnMut(f64, f64) -> error::Returns<()>,
    ) -> error::Returns<ThreatsAnswer<'_>> {
        let ThreatsStep {
            half,
            draws,
            deadline,
            stop,
            every,
            weigh,
            count,
            square,
        } = step;
        let stopped = || stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed));
        let rows = self.board_tiles.len() / self.cols;
        let through = match square {
            None => None,
            Some([row, col]) if row < rows && col < self.cols => Some(row * self.cols + col),
            Some([row, col]) => return_error!(format!("square: [{row}, {col}] is off the board")),
        };
        let most = count.or(self.count_asked).unwrap_or(usize::MAX);
        let keep = most.max(self.count_asked.unwrap_or(0));
        if weigh && let Some(told) = self.early.told.take() {
            self.retire_top(told);
            self.early = ThreatEarly::new();
        }
        let whole = self.all_listed && !self.twice && self.kept.heap.len() as u64 == self.count;
        let walks_most =
            |walk: &Option<ThreatWalk>| walk.as_ref().is_some_and(|walk| walk.top.most >= most);
        if !self.all_listed && self.walk.is_none() && self.early.told.is_none() {
            self.new_walk(keep, 0);
        }
        if self.all_listed && self.twice && self.kept_most < most && !walks_most(&self.walk) {
            self.new_walk(keep, self.lanes);
        }
        if self.all_listed
            && !self.twice
            && !whole
            && self.kept.heap.len() < most
            && !self.out_of_memory
            && !walks_most(&self.walk)
        {
            self.new_walk(keep, 0);
        }
        // with a deadline, the square's plays first, in half the time while
        // racks are left to count
        let mut half = half;
        let counted = self.all_listed && self.counted == self.racks.len();
        if let (Some(at), Some(deadline)) = (through, deadline)
            && !whole
            && self.early.told.is_none()
        {
            let from = now();
            let till = match counted {
                true => deadline,
                false => f64::midpoint(from, deadline),
            };
            if self.walk_page(tables, (at, keep), (Some(till), stop), now) {
                half = half.map(|half| half.max(f64::midpoint(now(), deadline)));
            }
        }
        let mut said = if every.is_some() { now() } else { 0.0 };
        let unanswered = !self.all_listed && self.early.racks == 0;
        let shared = half.or(deadline);
        let till = if unanswered || (draws && !self.all_listed) {
            shared
        } else {
            deadline
        };
        let weighs = weigh;
        let weigh = weigh
            && match self.make_racks(till, now) {
                Ok(made) => made,
                Err(_) if deadline.is_some() => {
                    self.out_of_memory = true;
                    false
                }
                Err(e) => return Err(e),
            };
        let walked_to = if weigh {
            self.walk_lanes(tables, (till, stop), now, (every, &mut said, progress))?
        } else {
            None
        };
        if ((weighs && unanswered) || (weigh && draws))
            && !self.all_listed
            && self.pool.len() > self.opponent_rack
            && let Some(deadline) = deadline
        {
            self.draw_early(tables, (deadline, stop), now);
        }
        let weigh = weigh
            && !stopped()
            && walked_to.is_none_or(|to| deadline.is_none_or(|deadline| to < deadline));
        let whole = self.all_listed && !self.twice && self.kept.heap.len() as u64 == self.count;
        let mut refused = false;
        if self.all_listed {
            let tables = ThreatTables {
                keys: &self.keys,
                best: &self.best,
                reach: &self.reach,
                reach_from: &self.reach_from,
                square_best: &self.square_best,
                rack_size: self.rack_size,
            };
            let from = self.counted;
            let walked_share = self.walked_of(self.walk.as_ref());
            while weigh && self.counted < self.racks.len() && !stopped() {
                if let Some(every) = every {
                    let at = now();
                    if at >= said + every {
                        said = at;
                        progress(walked_share, self.covered)?;
                    }
                }
                if self.counted > from && half.is_some_and(|half| now() >= half) {
                    break;
                }
                let (rack, chance) = self.racks[self.counted];
                let rack = self.rack_tiles.get(rack as usize);
                self.weigher
                    .weigh(&tables, rack, chance, &mut self.exact_sums);
                self.covered += chance;
                self.counted += 1;
            }
            let exact = self.counted == self.racks.len();
            let mut drawn_sums = std::mem::replace(&mut self.spare_sums, ThreatSums::new());
            drawn_sums.empty();
            let mut samples = 0usize;
            let mut rest_chance = 0.0;
            if weigh && !exact {
                if drawn_sums
                    .refill(self.keys.len(), self.square_best.len())
                    .is_some()
                {
                    rest_chance = self.onward[self.counted];
                } else {
                    drawn_sums.empty();
                    refused = true;
                }
                let onward = &self.onward[self.counted..];
                while rest_chance > 0.0
                    && !stopped()
                    && !(samples > 0 && deadline.is_some_and(|deadline| now() >= deadline))
                {
                    if let Some(every) = every {
                        let at = now();
                        if at >= said + every {
                            said = at;
                            progress(walked_share, self.covered)?;
                        }
                    }
                    let past = rest_chance - self.rng.random::<f64>() * rest_chance;
                    let i = (onward.partition_point(|&sum| sum >= past)).max(1) - 1;
                    let rack = self.rack_tiles.get(self.racks[self.counted + i].0 as usize);
                    self.weigher.weigh(&tables, rack, 1.0, &mut drawn_sums);
                    samples += 1;
                }
            }
            let each = if samples > 0 {
                rest_chance / samples as f64
            } else {
                0.0
            };
            if weigh {
                std::mem::swap(&mut self.drawn.0, &mut drawn_sums);
                (self.drawn.1, self.drawn.2) = (each, samples);
            }
            self.spare_sums = drawn_sums;
        }
        let exact = self.all_listed && self.counted == self.racks.len();
        if let Some(deadline) = deadline
            && exact
            && self.walk.is_none()
        {
            let pause = || stopped() || now() >= deadline;
            refused |= self.rank_kept(pause).is_none();
        }
        let is_exact = self.is_exact();
        let is_ranked = self.ranking.is_none() && self.ranked.len() == self.kept.heap.len();
        let walked = self.walked_of(self.walk.as_ref());
        let early = !self.all_listed && self.early.racks > 0;
        let samples = match early {
            true => self.early.racks,
            false if exact => 0,
            false => self.drawn.2,
        };
        let mut out_of_memory = self.out_of_memory || refused;
        let paged = through.filter(|_| !whole && self.early.told.is_none());
        if let Some(at) = paged
            && deadline.is_none()
        {
            self.walk_page(tables, (at, keep), (None, stop), now);
        }
        let page = self.page.as_mut().filter(|_| paged.is_some());
        out_of_memory |= page.as_ref().is_some_and(|page| page.refused);
        let is_paged = page.as_ref().is_none_or(|page| page.is_done());
        let top = match page {
            _ if self.early.told.is_some() => self.early.told.as_mut(),
            Some(page) => Some(&mut page.walk.top),
            None if !self.all_listed => self.walk.as_mut().map(|walk| &mut walk.top),
            None => None,
        };
        let order_of = top.is_none().then_some((through, most));
        let from = top.unwrap_or(&mut self.kept);
        let ranked = (order_of.is_some() && is_ranked).then_some(&self.ranked[..]);
        // kept are of any square
        let held = match (order_of, through) {
            (Some(_), Some(_)) => Some(from.heap.as_slice()),
            _ if ranked.is_some() => Some(from.heap.as_slice()),
            _ => from.best(most),
        };
        out_of_memory |= held.is_none();
        let held = held.unwrap_or_default();
        let listed = ranked.filter(|_| through.is_none());
        if listed.is_none() && (order_of.is_none() || self.order_of != order_of) {
            let cols = self.cols;
            let wanted = |play: &ThreatFound| {
                through.is_none_or(|through| {
                    placed_squares((play.down, play.lane, play.idx, &play.word), cols)
                        .any(|at| at == through)
                })
            };
            self.order_of = order_of;
            let ordered = match ranked {
                Some(ranked) => {
                    let wanted = |&&at: &&u32| wanted(&held[at as usize]);
                    self.order.clear();
                    (self.order.try_reserve(held.len()).ok())
                        .map(|()| (self.order).extend(ranked.iter().filter(wanted).take(most)))
                }
                None => best_first(held, wanted, most, &mut self.order),
            };
            if ordered.is_none() {
                self.order.clear();
                self.order_of = None;
                out_of_memory = true;
            }
        }
        let early_each = 1.0 / self.early.racks as f64;
        let (drawn_sums, each) = match early {
            true => (&self.early.sums, &early_each),
            false => (&self.drawn.0, &self.drawn.1),
        };
        let odds = match &self.opponent {
            _ if exact => None,
            opponent::OpponentLeaves::Inferred(inferred) if inferred.racks.is_some() => None,
            opponent => Some(ThreatOdds {
                opponent,
                unseen: &self.available_tally,
                rack: self.opponent_rack,
            }),
        };
        let total = |pick: fn(&ThreatSums) -> &[f64]| ThreatTotal {
            exact: pick(&self.exact_sums),
            drawn: pick(drawn_sums),
            each: *each,
        };
        Ok(ThreatsAnswer {
            racks: self.racks.len(),
            count: self.count,
            expected_best: (self.exact_sums.expected_best + each * drawn_sums.expected_best)
                / equity::SCALE as f64,
            bingo: (self.opponent_rack == self.rack_size)
                .then_some(self.exact_sums.bingo + each * drawn_sums.bingo),
            covered: if exact { 1.0 } else { self.covered },
            samples,
            list_ms: self.list_ms,
            exact: is_exact && is_paged,
            walked,
            out_of_memory,
            plays: ThreatPlays {
                held,
                order: listed.map_or(&self.order, |listed| &listed[..most.min(listed.len())]),
                keys: &self.keys,
                holds: total(|sums| &sums.holds),
                odds,
            },
            squares: ThreatSquares {
                board_tiles: &self.board_tiles,
                square_best: &self.square_best,
                early_best: early.then_some(&self.early.best[..]),
                chance: total(|sums| &sums.square_chance),
                expected: total(|sums| &sums.square_expected),
                reach: total(|sums| &sums.square_reach),
            },
        })
    }

    // the question answered over racks drawn, no play listed but theirs: what
    // a step that does not weigh then tells
    pub fn draw_racks<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        draw: ThreatsDraw<'_>,
    ) -> error::Returns<()> {
        self.draw_racks_while(tables, draw, || true)
    }

    fn draw_racks_while<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        ThreatsDraw {
            racks,
            squares,
            count,
            square,
            stop,
        }: ThreatsDraw<'_>,
        more: impl Fn() -> bool,
    ) -> error::Returns<()> {
        let cols = self.cols;
        let rows = self.board_tiles.len() / cols;
        let through = match square {
            None => None,
            Some([row, col]) if row < rows && col < cols => Some(row * cols + col),
            Some([row, col]) => return_error!(format!("square: [{row}, {col}] is off the board")),
        };
        if let Some(walk) = self.walk.take() {
            self.retire_top(walk.top);
        }
        self.early = ThreatEarly::new();
        self.early
            .begin(self.board_tiles.len())
            .ok_or(endgame::Refused)?;
        let mut top = self.top(count.or(self.count_asked).unwrap_or(usize::MAX));
        let early = &mut self.early;
        let board_snapshot = movegen::BoardSnapshot::new(
            &self.board_tiles,
            tables.game_config,
            tables.vocab,
            tables.no_leaves,
        );
        let rack_size = self.rack_size;
        // an opening goes down as it goes across where the board is the same
        let mirrored = tables.game_config.board_layout().is_symmetric()
            && self.board_tiles.iter().all(|&tile| tile == 0);
        let lanes = (u128::MAX, if mirrored { 0 } else { u128::MAX });
        let (keys, key, best) = (&mut self.keys, &mut self.key, &mut self.best);
        let mut told = crate::fash::MyHashSet::<(bool, i8, i8, Vec<u8>)>::default();
        let mut held = true;
        let mut offer = |down: bool, lane: i8, idx: i8, word: &[u8], score: i32| {
            let taken = held
                && top.most > 0
                && (top.heap.len() < top.most
                    || top.heap.peek().is_some_and(|worst| score >= worst.score))
                && through.is_none_or(|at| {
                    placed_squares((down, lane, idx, word), cols).any(|square| square == at)
                })
                && told.insert((down, lane, idx, word.to_vec()));
            if !taken {
                return;
            }
            threat_key::<M::Scorer>(word, key);
            held = best.try_reserve(1).is_ok()
                && match keys.add(key) {
                    Some((id, new)) => {
                        if new {
                            best.push(i32::MIN);
                        }
                        top.offer((down, lane, idx, word), score, id)
                    }
                    None => false,
                };
        };
        while early.racks < racks
            && (early.racks == 0 || more())
            && !stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            let from = (&self.available_tally[..], self.opponent_rack);
            early.draw(&self.opponent, from, &mut self.rng);
            early.weigher.stamp += 1;
            early.weigher.touched.clear();
            let (mut most, mut whole) = (0, false);
            let placed = |word: &[u8]| word.iter().filter(|&&tile| tile != 0).count();
            if squares || through.is_some() {
                let lists = early.lists.get_or_insert_default();
                lists.clear();
                let ThreatWeigher {
                    rack_square,
                    touched,
                    stamp,
                    ..
                } = &mut early.weigher;
                self.move_generator.walk_pool(
                    &board_snapshot,
                    &early.rack,
                    movegen::PoolPass::Best(
                        movegen::PoolWindow {
                            lanes,
                            window: 0..u64::MAX,
                        },
                        u64::MAX,
                        lists,
                        &mut Default::default(),
                    ),
                    |down, lane, idx, word, score| {
                        if score > most {
                            (most, whole) = (score, placed(word) == rack_size);
                        }
                        for square in placed_squares((down, lane, idx, word), cols) {
                            let (seen, best) = &mut rack_square[square];
                            if *seen != *stamp {
                                (*seen, *best) = (*stamp, score);
                                touched.push(square);
                            } else {
                                *best = (*best).max(score);
                            }
                        }
                        offer(down, lane, idx, word, score);
                    },
                );
            } else {
                self.move_generator.best_by_score(
                    &board_snapshot,
                    &early.rack,
                    |down, lane, idx, word, score| {
                        (most, whole) = (score, placed(word) == rack_size);
                        offer(down, lane, idx, word, score);
                    },
                );
            }
            if self.move_generator.out_of_memory() {
                self.out_of_memory = true;
                break;
            }
            early.count((most, whole));
        }
        self.out_of_memory |= !held;
        self.early.told = Some(top);
        Ok(())
    }

    // racks drawn, each one's plays walked, till the deadline or the stop is
    // set; the rack under way goes on in the next step
    fn draw_early<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        (deadline, stop): (f64, Option<&std::sync::atomic::AtomicBool>),
        now: &impl Fn() -> f64,
    ) {
        let early = &mut self.early;
        if early.begin(self.board_tiles.len()).is_none() {
            self.out_of_memory = true;
            return;
        }
        let board_snapshot = movegen::BoardSnapshot::new(
            &self.board_tiles,
            tables.game_config,
            tables.vocab,
            tables.no_leaves,
        );
        let cols = self.cols;
        let rack_size = self.rack_size;
        let mut at = now();
        while at < deadline
            && !stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            let mut walk = match early.walk.take() {
                Some(walk) => walk,
                None => {
                    let from = (&self.available_tally[..], self.opponent_rack);
                    early.draw(&self.opponent, from, &mut self.rng);
                    early.lists.get_or_insert_default().clear();
                    early.weigher.stamp += 1;
                    early.weigher.touched.clear();
                    ThreatEarlyWalk {
                        from: 0,
                        part: Default::default(),
                        top: 0,
                        whole: false,
                    }
                }
            };
            let ThreatEarlyWalk {
                from,
                part,
                top,
                whole,
            } = &mut walk;
            let ThreatWeigher {
                rack_square,
                touched,
                stamp,
                ..
            } = &mut early.weigher;
            let to = from.saturating_add(early.size);
            let seen = self.move_generator.walk_pool(
                &board_snapshot,
                &early.rack,
                movegen::PoolPass::Best(
                    movegen::PoolWindow {
                        lanes: (u128::MAX, u128::MAX),
                        window: *from..to,
                    },
                    early.size,
                    early.lists.get_or_insert_default(),
                    part,
                ),
                |down, lane, idx, word, score| {
                    *top = (*top).max(score);
                    *whole |= word.iter().filter(|&&tile| tile != 0).count() == rack_size;
                    for square in placed_squares((down, lane, idx, word), cols) {
                        let (seen, best) = &mut rack_square[square];
                        if *seen != *stamp {
                            (*seen, *best) = (*stamp, score);
                            touched.push(square);
                        } else {
                            *best = (*best).max(score);
                        }
                    }
                },
            );
            if self.move_generator.out_of_memory() {
                self.out_of_memory = true;
                return;
            }
            let before = at;
            at = now();
            early.size = paced(early.size, (before, at, deadline));
            let stopped = walk.part.stopped_at();
            if seen > to || stopped.is_some() {
                walk.from = stopped.unwrap_or(to);
                early.walk = Some(walk);
                continue;
            }
            early.count((walk.top, walk.whole));
        }
    }

    // the question answered in one go: every play listed first, whatever the
    // deadline (none: no end), then the racks counted exactly in half the time
    // left and drawn in the rest, as step does; the plays those placing a tile
    // on square, if given
    pub fn once<N: kwg::Node, L: kwg::Node>(
        &mut self,
        tables: &ThreatsTables<'_, N, L>,
        (deadline, square): (Option<f64>, Option<[usize; 2]>),
        now: &impl Fn() -> f64,
    ) -> error::Returns<ThreatsAnswer<'_>> {
        self.new_walk(self.count_asked.unwrap_or(usize::MAX), 0);
        let mut said = 0.0;
        let listed = self
            .walk_lanes(
                tables,
                (None, None),
                now,
                (None, &mut said, &mut |_, _| Ok(())),
            )?
            .unwrap_or_else(now);
        let half = deadline.map(|deadline| listed + (deadline - listed).max(0.0) / 2.0);
        self.step(
            tables,
            ThreatsStep {
                half,
                draws: false,
                deadline,
                stop: None,
                every: None,
                weigh: true,
                count: None,
                square,
            },
            now,
            &mut |_, _| Ok(()),
        )
    }
}

pub struct CutBingo<'a> {
    pub board_tiles: &'a [u8],
    pub unseen: &'a [u8], // the mover's unseen tiles, a count each tile
    pub plays: &'a [movegen::ValuedMove],
    pub most: usize,         // plays kept: the least chance of a bingo
    pub millis: Option<f64>, // time a play's racks are counted, none: all
    // racks drawn for a play, none: every rack
    pub racks: Option<usize>,
    pub seed: crate::streams::Seed<rand::rngs::ChaCha20Rng>,
}

pub fn cut_bingo<M: movegen::Moves, N: kwg::Node, L: kwg::Node>(
    tables: &ThreatsTables<'_, N, L>,
    room: &mut ThreatsRoom<M>,
    cut: CutBingo<'_>,
    (board, chances): (&mut Vec<u8>, &mut Vec<(f64, usize)>), // work, result
    now: &impl Fn() -> f64,
) -> error::Returns<usize> {
    // plays whose chance is not exact, or is of fewer racks than asked
    chances.clear();
    chances.try_reserve(cut.plays.len())?;
    let mut inexact = 0;
    for (at, valued) in cut.plays.iter().enumerate() {
        crate::glance::board_after(tables.game_config, cut.board_tiles, &valued.play, board);
        let mut question = Threats::new(
            tables.game_config,
            room,
            ThreatsQuestion {
                board_tiles: board,
                unseen: cut.unseen,
                opponent: opponent::OpponentRack {
                    known: Vec::new(),
                    kept: Vec::new(),
                    inferred: None,
                },
                count: Some(0),
                seed: cut.seed.clone(),
            },
        )?;
        let deadline = cut.millis.map(|millis| now() + millis);
        let chance = match cut.racks {
            None => (question.once(tables, (deadline, None), now)).map(|answer| {
                inexact += usize::from(!answer.exact || answer.out_of_memory);
                answer.bingo.unwrap_or(0.0)
            }),
            Some(racks) => {
                let draw = ThreatsDraw {
                    racks,
                    squares: false,
                    count: None,
                    square: None,
                    stop: None,
                };
                let more = || deadline.is_none_or(|deadline| now() < deadline);
                question.draw_racks_while(tables, draw, more).map(|()| {
                    inexact += usize::from(question.early.racks < racks);
                    question.early.sums.bingo / question.early.racks.max(1) as f64
                })
            }
        };
        *room = question.free();
        chances.push((chance?, at));
    }
    chances.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    chances.truncate(cut.most);
    Ok(inexact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, build, infer};

    const A: u8 = 1;
    const B: u8 = 2;
    const C: u8 = 3;
    const D: u8 = 4;
    const E: u8 = 5;
    const F: u8 = 6;
    const G: u8 = 7;
    const H: u8 = 8;
    const I: u8 = 9;
    const J: u8 = 10;
    const S: u8 = 19;
    const T: u8 = 20;

    type Question = (Vec<u8>, Vec<u8>);

    // a few words, as a graph of the words
    fn tiny_lexicon() -> std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        let mut words = [
            &[A, T][..],
            &[T, A],
            &[A, S],
            &[E, S],
            &[E, T],
            &[C, A, T],
            &[A, C, T],
            &[C, A, T, S],
            &[S, C, A, T],
            &[A, C, T, S],
            &[E, A, T],
            &[A, T, E],
            &[T, E, A],
            &[E, T, A],
            &[E, A, T, S],
            &[S, E, A, T],
            &[T, E, A, S],
            &[S, A, T],
            &[S, E, T],
        ]
        .iter()
        .map(|&word| word.into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        std::sync::Arc::new(
            kwg::Kwg::from_reader::<kwg::Node22>(bytes.len(), |at, piece| {
                piece.copy_from_slice(&bytes[at..at + piece.len()])
            })
            .unwrap(),
        )
    }

    // a board for threats: CAT across row 11 from column 6. Every other tile
    // not unseen and not on the watcher's rack lies in a block from the top
    // left row by row. Its first row and first column hold tiles no word has.
    // So no play touches it. With the tiles unseen, as counts
    fn threats_board(
        game_config: &game_config::GameConfig,
        unseen: &[u8],
        rack: &[u8],
    ) -> Question {
        let alphabet = game_config.alphabet();
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        for &tile in unseen.iter().chain(rack).chain(&[C, A, T]) {
            left[tile as usize] -= 1;
        }
        assert_eq!(left[0], 0, "a blank goes unseen or on the rack");
        let (mut junk, mut others) = (Vec::new(), Vec::new());
        for tile in 1..alphabet.len() {
            for _ in 0..left[tile as usize] {
                if [A, C, E, S, T].contains(&tile) {
                    others.push(tile);
                } else {
                    junk.push(tile);
                }
            }
        }
        let mut board_tiles = vec![0u8; 15 * 15];
        let block = junk.len() + others.len();
        assert!(block / 15 < 10, "the block stays clear of CAT");
        for (at, square) in board_tiles[..block].iter_mut().enumerate() {
            let (row, col) = (at / 15, at % 15);
            *square = if row == 0 || col == 0 {
                junk.pop()
            } else {
                others.pop().or_else(|| junk.pop())
            }
            .unwrap();
        }
        board_tiles[11 * 15 + 6..][..3].copy_from_slice(&[C, A, T]);
        let mut counts = vec![0u8; alphabet.len() as usize];
        for &tile in unseen {
            counts[tile as usize] += 1;
        }
        (board_tiles, counts)
    }

    // an answer as text, every field and every play and square, so that two
    // answers compare whole; chances rounded to 9 places where asked
    fn text_of(answer: &ThreatsAnswer<'_>, rounded: bool) -> String {
        use std::fmt::Write;
        let chance = |chance: f64| {
            if rounded {
                (chance * 1e9).round()
            } else {
                chance
            }
        };
        let mut text = format!(
            "{} {} {:?} {:?} {:?} {} {} {:?} {}\n",
            answer.racks,
            answer.count,
            answer.expected_best,
            answer.bingo,
            answer.covered,
            answer.samples,
            answer.exact,
            answer.walked,
            answer.out_of_memory
        );
        for play in answer.plays.iter() {
            writeln!(
                text,
                "{} {} {} {:?} {} {:?} {:?}",
                play.down,
                play.lane,
                play.idx,
                play.word,
                play.score.raw(),
                play.tiles,
                chance(play.chance)
            )
            .unwrap();
        }
        for at in 0..15 * 15 {
            if let Some(square) = answer.squares.get(at) {
                writeln!(
                    text,
                    "{at} {} {:?} {:?} {:?}",
                    square.best, square.chance, square.expected, square.reach
                )
                .unwrap();
            }
        }
        text
    }

    struct Asked {
        game_config: game_config::GameConfig,
        kwg: std::sync::Arc<kwg::Kwg<kwg::Node24>>,
        no_leaves: klv::Klv<kwg::Node24>,
        question: Question,
    }

    impl Asked {
        fn new(unseen: &[u8], rack: &[u8]) -> Self {
            Self::under(game_config::make_english_game_config(), unseen, rack)
        }

        // as new, under these rules
        fn under(game_config: game_config::GameConfig, unseen: &[u8], rack: &[u8]) -> Self {
            let question = threats_board(&game_config, unseen, rack);
            Self {
                game_config,
                kwg: tiny_lexicon(),
                no_leaves: klv::Klv::empty().unwrap(),
                question,
            }
        }

        // the question made, with what is known of the opponent's rack, how
        // many plays to list, and the seed
        fn threats(
            &self,
            opponent: opponent::OpponentRack<'_>,
            count: Option<usize>,
            seed: u64,
        ) -> error::Returns<Threats<movegen::KurniaMoveGenerator>> {
            Threats::new(
                &self.game_config,
                &mut ThreatsRoom::new(None),
                ThreatsQuestion {
                    board_tiles: &self.question.0,
                    unseen: &self.question.1,
                    opponent,
                    count,
                    seed: crate::streams::Seed::Short(seed),
                },
            )
        }

        fn with_tables<T>(
            &self,
            f: impl FnOnce(&ThreatsTables<'_, kwg::Node24, kwg::Node24>) -> T,
        ) -> T {
            let tables = movegen::Tables::None;
            let vocab = movegen::Vocab::new(&self.game_config, &self.kwg, tables).unwrap();
            f(&ThreatsTables {
                game_config: &self.game_config,
                vocab: &vocab,
                no_leaves: &self.no_leaves,
            })
        }
    }

    fn nothing_known<'a>() -> opponent::OpponentRack<'a> {
        opponent::OpponentRack {
            known: Vec::new(),
            kept: Vec::new(),
            inferred: None,
        }
    }

    fn near(found: f64, want: f64) {
        assert!((found - want).abs() < 1e-12, "{found} is not {want}");
    }

    // held to a memory, its racks are refused where they do not fit, the room
    // given back as good as new, and else the answer is as without one
    #[test]
    fn threats_keep_within_a_memory() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let mut room = ThreatsRoom::<movegen::KurniaMoveGenerator>::new(None);
        for bytes in [None, Some(1000), Some(1 << 30)] {
            let question = ThreatsQuestion {
                board_tiles: &asked.question.0,
                unseen: &asked.question.1,
                opponent: nothing_known(),
                count: None,
                seed: crate::streams::Seed::Short(0),
            };
            let mut threats = Threats::begin(&asked.game_config, &mut room, question).unwrap();
            threats.keep_within(bytes.map(|bytes| endgame::MemoryLimit {
                bytes,
                held: || 0,
                reserved: None,
            }));
            let made = threats.make_racks(None, &|| 0.0);
            if bytes == Some(1000) {
                assert!(made.unwrap_err().is::<endgame::Refused>());
            } else {
                assert!(made.unwrap());
                asked.with_tables(|tables| {
                    let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
                    assert!(answer.exact && !answer.out_of_memory);
                    assert_eq!((answer.racks, answer.plays.iter().count()), (29, 3));
                });
            }
            room = threats.free();
        }
    }

    // unseen: two S and seven tiles no word has. A rack of 7 of them is one of
    // C(9, 7) = 36 ways. There are 29 racks: 1 with no S, 7 with one S, and 21
    // with two. Only the one with no S (all seven others) holds no play: each
    // play places one S (cats, scat, as down). So each play, each square some
    // play places a tile on, and the best play are held 35 times in 36
    #[test]
    fn threats_deal_the_opponent_a_rack_from_the_tiles_unseen() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let mut threats = asked.threats(nothing_known(), None, 0).unwrap();
        let listed = asked.with_tables(|tables| {
            let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
            assert_eq!(answer.racks, 29);
            assert_eq!(answer.count, 3);
            let plays = answer.plays.iter().collect::<Vec<_>>();
            let mut found = (plays.iter())
                .map(|play| {
                    (
                        play.down,
                        play.lane,
                        play.idx,
                        play.word.to_vec(),
                        play.tiles.to_vec(),
                    )
                })
                .collect::<Vec<_>>();
            found.sort_unstable();
            assert_eq!(
                found,
                [
                    (false, 11, 5, vec![S, 0, 0, 0], vec![S]),
                    (false, 11, 6, vec![0, 0, 0, S], vec![S]),
                    (true, 7, 11, vec![0, S], vec![S]),
                ]
            );
            for play in &plays {
                near(play.chance, 35.0 / 36.0);
            }
            let top = plays[0].score.descaled().raw();
            assert!(plays.iter().all(|play| play.score.descaled().raw() <= top));
            near(answer.expected_best, 35.0 / 36.0 * f64::from(top));
            assert_eq!(answer.bingo, Some(0.0));
            assert!(answer.exact);
            assert_eq!((answer.covered, answer.samples), (1.0, 0));
            assert!(answer.squares.get(11 * 15 + 6).is_none());
            let mut reached = 0;
            for at in 0..15 * 15 {
                let Some(square) = answer.squares.get(at) else {
                    continue;
                };
                if square.best == 0 {
                    assert_eq!(
                        (square.chance, square.expected, square.reach),
                        (0.0, 0.0, 0.0)
                    );
                    continue;
                }
                reached += 1;
                near(square.chance, 35.0 / 36.0);
                near(square.expected, 35.0 / 36.0 * f64::from(square.best));
                near(square.reach, 35.0 / 36.0);
            }
            assert_eq!(reached, 3);
            text_of(&answer, false)
        });
        // the best two of them, the best first
        let mut two = asked.threats(nothing_known(), Some(2), 0).unwrap();
        asked.with_tables(|tables| {
            let answer = two.once(tables, (None, None), &|| 0.0).unwrap();
            assert_eq!(answer.count, 3);
            let lines = text_of(&answer, false);
            let plays = |text: &str| {
                text.lines()
                    .skip(1)
                    .take(2)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            };
            assert_eq!(plays(&lines), plays(&listed));
            assert_eq!(answer.plays.iter().count(), 2);
        });
    }

    // the opponent kept an S or a B, alike. With the S it holds every play.
    // With the B its other six are 6 of the 8 left (two S among them): none is
    // an S once in C(8, 6) = 28 ways. So each play is held 1/2 + 1/2 * 27/28 =
    // 55/56 of the time. There are 29 racks: 28 with the S kept, and the one
    // with the B but no S
    #[test]
    fn threats_weigh_the_leaves_the_opponent_may_have_kept() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let kept = opponent::OpponentRack {
            known: Vec::new(),
            kept: vec![(vec![S], 1.0), (vec![B], 1.0)],
            inferred: None,
        };
        let mut threats = asked.threats(kept, None, 0).unwrap();
        asked.with_tables(|tables| {
            let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
            assert_eq!(answer.racks, 29);
            for play in answer.plays.iter() {
                near(play.chance, 55.0 / 56.0);
            }
            for at in 0..15 * 15 {
                if let Some(square) = answer.squares.get(at)
                    && square.best > 0
                {
                    near(square.chance, 55.0 / 56.0);
                }
            }
        });
    }

    // fewer tiles unseen than a rack holds: the opponent holds them all, so
    // every play of them is certain, a blank's as any letter as well as the S
    // as itself (cats with the S, or with the blank as an S)
    #[test]
    fn threats_give_the_opponent_every_tile_unseen_when_too_few_are_left() {
        let asked = Asked::new(&[0, S, B], &[0, I, I, I, I, I, I]);
        let mut threats = asked.threats(nothing_known(), None, 0).unwrap();
        asked.with_tables(|tables| {
            let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
            assert_eq!(answer.racks, 1);
            let plays = answer.plays.iter().collect::<Vec<_>>();
            assert_eq!(answer.count, plays.len() as u64);
            assert!(plays.iter().all(|play| play.chance == 1.0));
            for at in 0..15 * 15 {
                if let Some(square) = answer.squares.get(at)
                    && square.best > 0
                {
                    assert_eq!(square.chance, 1.0);
                    assert_eq!(square.expected, f64::from(square.best));
                }
            }
            assert_eq!(
                answer.expected_best,
                f64::from(plays[0].score.descaled().raw())
            );
            assert!(answer.bingo.is_none(), "three tiles, not a rack's");
            let has = |word: &[u8], tiles: &[u8]| {
                (plays.iter()).any(|play| {
                    (play.down, play.lane, play.idx, play.word, play.tiles)
                        == (false, 11, 6, word, tiles)
                })
            };
            assert!(has(&[0, 0, 0, S], &[S]));
            assert!(has(&[0, 0, 0, S | 0x80], &[0]));
        });
    }

    // the opponent known to hold an S: every rack holds one, so every play is
    // certain; an inference holding no leaves deals the whole rack, as no kept
    // leaves do
    #[test]
    fn threats_deal_around_the_tiles_the_opponent_is_known_to_hold() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let known = opponent::OpponentRack {
            known: vec![S],
            kept: Vec::new(),
            inferred: None,
        };
        let mut threats = asked.threats(known, None, 0).unwrap();
        asked.with_tables(|tables| {
            let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
            assert_eq!(answer.racks, 28);
            assert!(
                answer
                    .plays
                    .iter()
                    .all(|play| (play.chance - 1.0).abs() < 1e-12)
            );
        });
        let none = inferred::Inferred {
            leaves: std::sync::Arc::new(infer::PackedLeaves::new()),
            racks: None,
        };
        let inferred = opponent::OpponentRack {
            known: Vec::new(),
            kept: Vec::new(),
            inferred: Some((Some(1), &none)),
        };
        let mut threats = asked.threats(inferred, None, 0).unwrap();
        let mut dealt = asked.threats(nothing_known(), None, 0).unwrap();
        asked.with_tables(|tables| {
            let answer = text_of(&threats.once(tables, (None, None), &|| 0.0).unwrap(), false);
            assert_eq!(
                answer,
                text_of(&dealt.once(tables, (None, None), &|| 0.0).unwrap(), false)
            );
        });
    }

    // ms run out (a clock moving a whole ms each read): the half of it left
    // after the listing is gone once 16 racks are counted, the likeliest
    // first: the 7 with one S (2 ways in 36 each), then of those dealt 1 way,
    // in tile order, the one with no S and 8 with two. They hold 23/36 of the
    // chance and the plays 22/36 of it. Then 16 racks are drawn from the 13
    // left, each with two S, so each play's chance is estimated at 22/36 plus
    // the 13/36 left: 35/36, as an unbiased estimate must be here. The same
    // seed draws the same racks
    #[test]
    fn threats_count_the_likeliest_racks_then_draw_from_the_rest() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let ask = || {
            let clock = std::cell::Cell::new(0.0);
            let now = || {
                let time = clock.get();
                clock.set(time + 1.0);
                time
            };
            let mut threats = asked.threats(nothing_known(), None, 7).unwrap();
            asked.with_tables(|tables| {
                let deadline = Some(now() + 34.0);
                let answer = threats.once(tables, (deadline, None), &now).unwrap();
                assert_eq!(
                    clock.get(),
                    35.0,
                    "read when asked, listing, listed, then after each rack counted and drawn"
                );
                assert!(!answer.exact);
                assert_eq!(answer.list_ms, 1.0);
                near(answer.covered, 23.0 / 36.0);
                assert_eq!((answer.samples, answer.racks), (16, 29));
                for play in answer.plays.iter() {
                    near(play.chance, 35.0 / 36.0);
                }
                text_of(&answer, false)
            })
        };
        assert_eq!(ask(), ask());
    }

    // threats a step at a time: a step of 32 ms (each read of the clock moves
    // it on 1) counts 16 racks, the likeliest, and draws 16 from the rest, as
    // once with a deadline does; a step with no
    // deadline counts the rest, the answer then exact and as once gives it. A
    // step of no time weighs nothing: before any weighing every chance is 0.
    // Once every rack is weighed, a step of no time lists the plays through a
    // square (S on (11, 9) is cats's alone), as many as asked; a square off
    // the board is refused
    #[test]
    fn threats_step_count_every_rack_and_list_the_plays_through_a_square() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let clock = std::cell::Cell::new(0.0);
        let now = || {
            let time = clock.get();
            clock.set(time + 1.0);
            time
        };
        let mut threats = asked.threats(nothing_known(), None, 7).unwrap();
        let mut whole = asked.threats(nothing_known(), None, 7).unwrap();
        asked.with_tables(|tables| {
            let step = |threats: &mut Threats<movegen::KurniaMoveGenerator>,
                        ms: Option<f64>,
                        count: Option<usize>,
                        square: Option<[usize; 2]>| {
                let deadline = ms.map(|ms| now() + ms);
                let half = ms.zip(deadline).map(|(ms, deadline)| deadline - ms / 2.0);
                let weigh = ms != Some(0.0);
                let step = ThreatsStep {
                    half,
                    draws: false,
                    deadline,
                    stop: None,
                    every: None,
                    weigh,
                    count,
                    square,
                };
                threats
                    .step(tables, step, &now, &mut |_, _| Ok(()))
                    .map(|answer| {
                        (
                            text_of(&answer, true),
                            answer.walked,
                            answer.exact,
                            answer.covered,
                            answer.samples,
                            answer.plays.iter().count(),
                        )
                    })
            };
            let none = step(&mut threats, Some(0.0), None, None).unwrap();
            assert_eq!((none.2, none.3, none.4), (false, 0.0, 0));
            while step(&mut threats, Some(1.0), None, None).unwrap().1 != 1.0 {}
            let first = step(&mut threats, Some(32.0), None, None).unwrap();
            assert!(!first.2);
            near(first.3, 23.0 / 36.0);
            assert_eq!(first.4, 16);
            let last = step(&mut threats, None, None, None).unwrap();
            assert_eq!((last.2, last.3, last.4, last.5), (true, 1.0, 0, 3));
            let all = whole.once(tables, (None, None), &now).unwrap();
            assert_eq!(last.0, text_of(&all, true));
            let through = step(&mut threats, Some(0.0), None, Some([11, 9])).unwrap();
            assert!(through.2);
            assert_eq!(through.5, 1);
            assert!(
                through
                    .0
                    .contains(&format!("false 11 6 {:?}", [0, 0, 0, S]))
            );
            assert_eq!(step(&mut threats, Some(0.0), Some(2), None).unwrap().5, 2);
            assert_eq!(
                step(&mut threats, Some(0.0), None, Some([0, 0])).unwrap().5,
                0
            );
            assert_eq!(
                step(&mut threats, Some(0.0), None, Some([15, 0]))
                    .unwrap_err()
                    .to_string(),
                "square: [15, 0] is off the board"
            );
        });
    }

    type RackPlays = Vec<((bool, i8, i8, Vec<u8>), i32, f64)>;

    // a step whose stop is set walks a lane and weighs nothing; the next, its
    // stop clear, goes on to the answer once gives
    // the bag empty, the opponent holding every tile unseen, 1 to 7 of them:
    // as many of the plays as asked for, the best first, as all listed say
    #[test]
    fn threats_list_as_many_plays_as_asked_once_the_bag_is_empty() {
        for game_config in [
            game_config::make_english_game_config(),
            game_config::make_woadwage_english_game_config(),
            game_config::make_jumbled_english_game_config(),
            game_config::make_jumbled_woadwage_english_game_config(),
        ] {
            for held in 1..=7 {
                let unseen = [S, E, 0, T, B, S, D];
                let rack = [&unseen[held..], &[0]].concat();
                let asked = Asked::under(game_config.clone(), &unseen[..held], &rack);
                let listed = |count| {
                    let mut threats = asked.threats(nothing_known(), count, 0).unwrap();
                    asked.with_tables(|tables| {
                        let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
                        let mut plays = (answer.plays.iter())
                            .map(|play| {
                                let place = (play.down, play.lane, play.idx, play.word.to_vec());
                                (std::cmp::Reverse(play.score.raw()), place)
                            })
                            .collect::<Vec<_>>();
                        assert!(plays.is_sorted());
                        plays.truncate(count.unwrap_or(usize::MAX));
                        plays
                    })
                };
                let all = listed(None);
                assert!(!all.is_empty());
                for count in 1..=all.len() + 1 {
                    assert_eq!(
                        listed(Some(count)),
                        all[..count.min(all.len())],
                        "{held} held"
                    );
                }
            }
        }
    }

    #[test]
    fn threats_step_stops_once_its_flag_is_set() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let mut whole = asked.threats(nothing_known(), None, 0).unwrap();
        let whole = asked.with_tables(|tables| {
            text_of(&whole.once(tables, (None, None), &|| 0.0).unwrap(), false)
        });
        let mut threats = asked.threats(nothing_known(), None, 0).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(true);
        asked.with_tables(|tables| {
            let step = |stop| ThreatsStep {
                half: None,
                draws: false,
                deadline: None,
                stop,
                every: None,
                weigh: true,
                count: None,
                square: None,
            };
            let none = &mut |_, _| Ok(());
            let stopped = threats
                .step(tables, step(Some(&stop)), &|| 0.0, none)
                .unwrap();
            assert!(!stopped.exact && stopped.walked < 1.0 && stopped.covered == 0.0);
            let answer = threats.step(tables, step(None), &|| 0.0, none).unwrap();
            assert_eq!(text_of(&answer, false), whole);
        });
    }

    // a step on a clock a tick past each read, saying how far it has got each
    // tick, says so at each look, the shares never falling, and ends exact
    #[test]
    fn threats_step_says_how_far_it_has_got() {
        let asked = Asked::new(&[S, S, B, D, F, G, H, I, J], &[0, 0, I, I, I, I, I]);
        let mut threats = asked.threats(nothing_known(), None, 0).unwrap();
        let ticks = std::cell::Cell::new(0.0);
        let now = || {
            ticks.set(ticks.get() + 1.0);
            ticks.get()
        };
        let mut heard = Vec::new();
        let answer = asked.with_tables(|tables| {
            let step = ThreatsStep {
                half: None,
                draws: false,
                deadline: None,
                stop: None,
                every: Some(1.0),
                weigh: true,
                count: None,
                square: None,
            };
            let mut told = |walked, covered| {
                heard.push((walked, covered));
                Ok(())
            };
            threats.step(tables, step, &now, &mut told).unwrap().exact
        });
        assert!(answer && !heard.is_empty());
        assert!(
            heard.is_sorted_by(|a, b| a.0 <= b.0 && a.1 <= b.1),
            "{heard:?}"
        );
    }

    // under each rules, short steps asking for one play through a square, then
    // a step of no time asking for all: those of all listed whole that place a
    // tile there, and nothing listed again
    #[test]
    fn a_squares_plays_go_on_from_step_to_step() {
        let english = game_config::make_english_game_config();
        for game_config in [
            english.woadwage(),
            english.jumbled_woadwage(),
            english.jumbled(),
            english,
        ] {
            let asked = Asked::under(game_config, &[A, A, T, T, S, E, B, 0], &[0, I, I, I, I, I]);
            let mut whole = asked.threats(nothing_known(), None, 0).unwrap();
            let clock = std::cell::Cell::new(0.0);
            let now = || {
                clock.set(clock.get() + 1.0);
                clock.get()
            };
            asked.with_tables(|tables| {
                let listed = |answer: &ThreatsAnswer<'_>| {
                    (answer.plays.iter())
                        .map(|play| {
                            let place = (play.down, play.lane, play.idx, play.word.to_vec());
                            (play.score.raw(), place)
                        })
                        .collect::<Vec<_>>()
                };
                let all = listed(&whole.once(tables, (None, None), &now).unwrap());
                for square in [Some([11, 9]), Some([10, 6]), Some([12, 8]), None] {
                    let mut there = all.clone();
                    there.retain(|(_, (down, lane, idx, word))| {
                        square.is_none_or(|[row, col]| {
                            placed_squares((*down, *lane, *idx, word), 15)
                                .any(|at| at == row * 15 + col)
                        })
                    });
                    assert!(!there.is_empty(), "{square:?}");
                    let mut threats = asked.threats(nothing_known(), Some(usize::MAX), 0).unwrap();
                    let mut step = |millis: Option<f64>, count| {
                        let deadline = millis.map(|millis| now() + millis);
                        let step = ThreatsStep {
                            half: deadline,
                            draws: false,
                            deadline,
                            stop: None,
                            every: None,
                            weigh: millis != Some(0.0),
                            count,
                            square,
                        };
                        let answer =
                            (threats.step(tables, step, &now, &mut |_, _| Ok(()))).unwrap();
                        (answer.exact, answer.list_ms, listed(&answer))
                    };
                    let mut steps = 1;
                    let mut last = step(Some(40.0), Some(1));
                    while !last.0 {
                        assert!(last.2.len() <= 1);
                        steps += 1;
                        assert!(steps <= 100_000, "{square:?}");
                        last = step(Some(40.0), Some(1));
                    }
                    assert!(steps > 1);
                    assert_eq!(last.2, there[..1]);
                    assert_eq!(step(Some(0.0), None), (true, last.1, there));
                    assert!(threats.is_exact());
                }
            });
        }
    }

    // every rack the opponent may hold from the tiles unseen, each with its
    // chance, its plays found by the move generator rack by rack: each play's
    // score and the chance of a rack holding it, and the expected best score
    fn every_rack(asked: &Asked) -> (RackPlays, f64) {
        let unseen = &asked.question.1;
        let total = unseen.iter().map(|&count| count as usize).sum::<usize>();
        let size = total.min(asked.game_config.rack_size() as usize);
        let choose = |n: usize, k: usize| -> f64 {
            (0..k).fold(1.0, |ways, i| ways * (n - i) as f64 / (i + 1) as f64)
        };
        let ways = choose(total, size);
        let mut plays = std::collections::BTreeMap::<(bool, i8, i8, Vec<u8>), (i32, f64)>::new();
        let mut expected_best = 0.0;
        let mut taken = vec![0u8; unseen.len()];
        let mut rack = Vec::new();
        let mut move_generator = movegen::KurniaMoveGenerator::new(&asked.game_config);
        asked.with_tables(|tables| {
            let board_snapshot = movegen::BoardSnapshot::new(
                &asked.question.0,
                tables.game_config,
                tables.vocab,
                tables.no_leaves,
            );
            // each count of each tile in turn, the last tile taking the rest
            fn racks(
                tile: usize,
                left: usize,
                unseen: &[u8],
                taken: &mut [u8],
                each: &mut impl FnMut(&[u8]),
            ) {
                if tile == unseen.len() {
                    if left == 0 {
                        each(taken);
                    }
                    return;
                }
                for count in 0..=(unseen[tile] as usize).min(left) {
                    taken[tile] = count as u8;
                    racks(tile + 1, left - count, unseen, taken, each);
                }
                taken[tile] = 0;
            }
            racks(0, size, unseen, &mut taken, &mut |taken: &[u8]| {
                let chance = (0..unseen.len())
                    .map(|tile| choose(unseen[tile] as usize, taken[tile] as usize))
                    .product::<f64>()
                    / ways;
                rack.clear();
                for (tile, &count) in (0u8..).zip(taken) {
                    rack.extend(std::iter::repeat_n(tile, count as usize));
                }
                move_generator
                    .gen_moves_unfiltered(&movegen::GenMovesParams {
                        board_snapshot: &board_snapshot,
                        rack: &rack,
                        max_gen: usize::MAX,
                        num_exchanges_by_this_player: 0,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    })
                    .unwrap();
                let mut best = 0;
                for valued in &move_generator.plays {
                    if let movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        score,
                    } = &valued.play
                    {
                        let key = (*down, *lane, *idx, word.to_vec());
                        let held = plays.entry(key).or_insert((score.raw(), 0.0));
                        assert_eq!(held.0, score.raw());
                        held.1 += chance;
                        best = best.max(score.descaled().raw());
                    }
                }
                expected_best += chance * f64::from(best);
            });
        });
        let plays = (plays.into_iter())
            .map(|(key, (score, chance))| (key, score, chance))
            .collect();
        (plays, expected_best)
    }

    // a play's squares and the tiles it places there, sorted (a blank's letter
    // as written): of jumbled rules, the plays a threats list keeps one of
    // (the best), each arrangement of those tiles on those squares held by the
    // same racks
    fn placed_on(word: &[u8], placed: &mut Vec<u8>) -> u64 {
        placed.clear();
        let mut squares = 0u64;
        for (at, &tile) in word.iter().enumerate() {
            if tile != 0 {
                squares |= 1 << at;
                placed.push(tile);
            }
        }
        placed.sort_unstable();
        squares
    }

    type Placed = std::collections::BTreeMap<(bool, i8, i8, usize, u64, Vec<u8>), (i32, f64)>;

    // each squares and tiles placed, with the best score of the plays placing
    // them there and the chance of a rack holding those tiles
    fn best_placed(plays: impl Iterator<Item = ((bool, i8, i8, Vec<u8>), i32, f64)>) -> Placed {
        let mut best = Placed::new();
        let mut placed = Vec::new();
        for ((down, lane, idx, word), score, chance) in plays {
            let squares = placed_on(&word, &mut placed);
            let key = (down, lane, idx, word.len(), squares, placed.clone());
            let held = best.entry(key).or_insert((score, chance));
            assert_eq!(held.1.to_bits(), chance.to_bits());
            held.0 = held.0.max(score);
        }
        best
    }

    // under each rules (woadwage's joined words, jumbled or not, among its
    // plays), threats list every play every rack may hold, each with its score
    // and chance, and the expected best, as the move generator finds them rack
    // by rack; of jumbled rules, the best arrangement of each tiles placed on
    // each squares
    #[test]
    fn threats_list_every_racks_plays_under_each_rules() {
        let english = game_config::make_english_game_config();
        for game_config in [
            english.woadwage(),
            english.jumbled_woadwage(),
            english.jumbled(),
            english,
        ] {
            let jumbled = matches!(
                game_config.game_rules(),
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage
            );
            let asked = Asked::under(game_config, &[A, A, T, T, S, E, B], &[0, 0, I, I, I, I, I]);
            let (want, expected_best) = every_rack(&asked);
            let mut threats = asked.threats(nothing_known(), None, 0).unwrap();
            asked.with_tables(|tables| {
                let answer = threats.once(tables, (None, None), &|| 0.0).unwrap();
                assert!(answer.exact);
                let mut found = (answer.plays.iter())
                    .map(|play| {
                        let key = (play.down, play.lane, play.idx, play.word.to_vec());
                        (key, play.score.raw(), play.chance)
                    })
                    .collect::<Vec<_>>();
                found.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                if jumbled {
                    let found = best_placed(found.into_iter());
                    let want = best_placed(want.into_iter());
                    assert_eq!(found.len(), want.len());
                    for (found, want) in found.iter().zip(&want) {
                        assert_eq!((found.0, found.1.0), (want.0, want.1.0));
                        near(found.1.1, want.1.1);
                    }
                } else {
                    assert_eq!(answer.count, want.len() as u64);
                    assert_eq!(found.len(), want.len());
                    for (found, want) in found.iter().zip(&want) {
                        assert_eq!((&found.0, found.1), (&want.0, want.1));
                        near(found.2, want.2);
                    }
                }
                near(answer.expected_best, expected_best);
            });
        }
    }
}
