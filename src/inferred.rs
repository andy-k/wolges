// Copyright (C) 2020-2026 Andy Kurnia.

use super::{error, game_config, infer, movegen, play_scorer};

// an inference of a move: the leaves its player may have kept, their weights
// summing to 1, and after an exchange (or a pass weighed) the racks they may
// hold now, each whole; shared with what is given them, never copied
#[derive(Clone)]
pub struct Inferred {
    pub leaves: std::sync::Arc<infer::PackedLeaves>,
    pub racks: Option<std::sync::Arc<infer::ExchangeRacks>>,
}

// a move as an inference takes one, whatever rack made it: refused where it is
// no move on a board of these rules (an exchange of more tiles than a rack
// holds, or a placement off the board, of no tiles, or of a tile outside the
// alphabet)
pub fn check_play(
    game_config: &game_config::GameConfig,
    play: &movegen::Play,
) -> error::Returns<()> {
    match play {
        movegen::Play::Exchange { tiles } => {
            let rack_size = game_config.rack_size() as usize;
            if tiles.len() > rack_size {
                return_error!(format!(
                    "play: at most {rack_size} {} can be exchanged",
                    crate::text::plural(&rack_size, "tile", "tiles")
                ));
            }
        }
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } => {
            let dim = game_config.board_layout().dim();
            let (lanes, width) = if *down {
                (dim.cols, dim.rows)
            } else {
                (dim.rows, dim.cols)
            };
            if !(0..lanes).contains(lane)
                || !(0..width).contains(idx)
                || word.is_empty()
                || word.len() > (width - *idx) as usize
            {
                return_error!("play: word is outside the board".into());
            }
            let alphabet = game_config.alphabet();
            if (word.iter()).any(|&tile| tile & 0x7f != 0 && alphabet.of_board(tile).is_none()) {
                return_error!("play: tile is outside the alphabet".into());
            }
        }
    }
    Ok(())
}

// the tiles a placement puts on the board, a blank as 0, into tiles; none for
// an exchange
pub fn placed_tiles(play: &movegen::Play, tiles: &mut Vec<u8>) {
    placed_tiles_of::<play_scorer::PlayScorer>(play, tiles);
}

// the same, of a game whose placed tiles S reads
pub fn placed_tiles_of<S: play_scorer::Scores>(play: &movegen::Play, tiles: &mut Vec<u8>) {
    tiles.clear();
    if let movegen::Play::Place { word, .. } = play {
        tiles.extend((word.iter().filter(|&&tile| tile != 0)).map(|&tile| S::held_tile(tile)));
    }
}

// the tiles unseen before a move (a count each tile), made the tiles unseen
// after it: those it placed are on the board, but for a play challenged off
pub fn unseen_after(unseen: &mut [u8], play: &movegen::Play, challenged_off: bool) {
    unseen_after_of::<play_scorer::PlayScorer>(unseen, play, challenged_off);
}

// the same, of a game whose placed tiles S reads
pub fn unseen_after_of<S: play_scorer::Scores>(
    unseen: &mut [u8],
    play: &movegen::Play,
    challenged_off: bool,
) {
    if let movegen::Play::Place { word, .. } = play
        && !challenged_off
    {
        for &tile in word.iter().filter(|&&tile| tile != 0) {
            let tile = usize::from(S::held_tile(tile));
            unseen[tile] = unseen[tile].saturating_sub(1);
        }
    }
}

// leave and tiles both in tile order
fn holds_sorted(leave: &[u8], tiles: &[u8]) -> bool {
    let mut at = 0;
    tiles.iter().all(|&tile| {
        while at < leave.len() && leave[at] < tile {
            at += 1;
        }
        let held = at < leave.len() && leave[at] == tile;
        at += usize::from(held);
        held
    })
}

// the ways to choose k of n, as a float
pub fn choose(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |ways, i| {
        ways * n.saturating_sub(i) as f64 / (i + 1) as f64
    })
}

// tiles dealt from left (a count each tile) to a rack till it holds size, each
// tile left as likely, and the rack put in tile order
pub(crate) fn deal_to<R: rand::Rng + ?Sized>(
    rack: &mut Vec<u8>,
    size: usize,
    left: &mut [u8],
    rng: &mut R,
) {
    use rand::RngExt as _;
    let mut more = left.iter().map(|&count| usize::from(count)).sum::<usize>();
    while rack.len() < size && more > 0 {
        let mut at = rng.random_range(0..more);
        for (tile, count) in (0u8..).zip(left.iter_mut()) {
            if at < usize::from(*count) {
                *count -= 1;
                rack.push(tile);
                break;
            }
            at -= usize::from(*count);
        }
        more -= 1;
    }
    rack.sort_unstable();
}

// into held, each leave of leaves with the tiles of a play challenged off as
// well (they went back on the rack), in tile order, its weight as it was;
// tiles is the scratch a leave is made in
pub fn with_placed_back(
    leaves: &infer::PackedLeaves,
    placed_back: &[u8],
    (held, tiles): (&mut infer::PackedLeaves, &mut Vec<u8>),
) -> error::Returns<()> {
    held.clear();
    for i in 0..leaves.len() {
        push_with_back(leaves, i, placed_back, (held, tiles))?;
    }
    Ok(())
}

#[inline(always)]
fn push_with_back(
    leaves: &infer::PackedLeaves,
    i: usize,
    placed_back: &[u8],
    (held, tiles): (&mut infer::PackedLeaves, &mut Vec<u8>),
) -> error::Returns<()> {
    tiles.clear();
    tiles.extend_from_slice(leaves.leave(i));
    tiles.extend_from_slice(placed_back);
    tiles.sort_unstable();
    held.push(tiles, leaves.weight(i))
}

// what find_leave finds of a leave: its weight, or the reason the inference
// holds none
pub enum LeaveFound {
    Weight(f64),
    CannotBeMade,
    WrongSize,
    ZeroWeight,
}

// how far an inference is from the leaves infer found to what is told of it:
// Inferred::of, then the likeliest leaves, then the tiles' chances
#[derive(Default)]
pub struct Ending {
    held: usize, // leaves given back the tiles of a play challenged off
    with_back: infer::PackedLeaves,
    normalizing: infer::Normalizing,
    normalized: bool,
    sums: Vec<f64>,
    looked: usize, // leaves looked at for the likeliest, or steps of a sort
    counted: Counted,
}

// how far tile_chances is: the leaves or the places among the racks it has
// counted, and the racks' weights so far
#[derive(Default)]
struct Counted {
    begun: bool,
    at: usize,
    weights: f64,
}

// how far count_pair is, the leaves or the places among the racks counted and
// the racks' weights so far; done, what pair_chance gives
#[derive(Default)]
pub struct Paired {
    pub at: usize,
    weights: f64,
    pub held: f64,
    pub prior: f64,
}

// how far a leave's looking up is, find_leave and within at once: the leaves
// looked at, the weight of the leave where it was met, whether one of its size
// was, and the weights of those that hold it, as their sum begins
pub struct Looking {
    pub at: usize,
    found: Option<f64>,
    sized: bool,
    pub within: f64,
}

impl Looking {
    pub fn begin() -> Self {
        Self {
            at: 0,
            found: None,
            sized: false,
            within: std::iter::empty::<f64>().sum(),
        }
    }
}

fn found_of(looking: &Looking, sorted: &[u8], (unseen, left): (&[u8], &mut Vec<u8>)) -> LeaveFound {
    if let Some(weight) = looking.found {
        return LeaveFound::Weight(weight);
    }
    left.clear();
    left.extend_from_slice(unseen);
    let made = sorted
        .iter()
        .all(|&tile| match left.get_mut(tile as usize) {
            Some(count) if *count > 0 => {
                *count -= 1;
                true
            }
            _ => false,
        });
    if !made {
        LeaveFound::CannotBeMade
    } else if !looking.sized {
        LeaveFound::WrongSize
    } else {
        LeaveFound::ZeroWeight
    }
}

// leaves looked at between two looks at the time
const LOOKED_AT_ONCE: usize = if cfg!(test) { 1 << 4 } else { 1 << 16 };

// a loop taken on by step, entered anew each time it would ask whether to
// pause, for a page's first call: whether it is done
fn in_parts(
    pause: Option<infer::Pause<'_>>,
    mut step: impl FnMut(Option<infer::Pause<'_>>) -> bool,
) -> bool {
    while !step(Some(&|| true)) {
        if pause.is_some_and(|pause| pause()) {
            return false;
        }
    }
    true
}

impl Ending {
    // Inferred::of, going on till told to pause: none before it is made
    pub fn make(
        &mut self,
        tables: &infer::InferTables,
        leaves: &mut infer::PackedLeaves,
        (carried, placed_back): (&infer::Carried, &[u8]),
        tiles: &mut Vec<u8>,
        pause: Option<infer::Pause<'_>>,
    ) -> error::Returns<Option<Inferred>> {
        let sums = &mut self.sums;
        if !in_parts(pause, |pause| {
            infer::ExchangeRacks::sum_on(tables, carried, sums, pause)
        }) {
            return Ok(None);
        }
        if !placed_back.is_empty() && !self.normalized {
            while self.held < leaves.len() {
                push_with_back(leaves, self.held, placed_back, (&mut self.with_back, tiles))?;
                self.held += 1;
                if infer::paused_after(self.held, pause) {
                    return Ok(None);
                }
            }
            *leaves = std::mem::take(&mut self.with_back);
        }
        self.normalized = true;
        let normalizing = &mut self.normalizing;
        if !in_parts(pause, |pause| leaves.normalize_from(normalizing, pause)) {
            return Ok(None);
        }
        let sums = std::mem::take(&mut self.sums);
        Ok(Some(Inferred {
            leaves: std::sync::Arc::new(std::mem::take(leaves)),
            racks: infer::ExchangeRacks::of_sums(tables, carried, sums).map(std::sync::Arc::new),
        }))
    }

    // made.likeliest, going on till told to pause: whether they are found
    pub fn likeliest(
        &mut self,
        made: &Inferred,
        n: usize,
        at: &mut Vec<u32>,
        pause: Option<infer::Pause<'_>>,
    ) -> bool {
        let n = n.min(made.leaves.len());
        if n > LOOKED_AT_ONCE
            && let Some(pause) = pause
        {
            if at.is_empty() {
                at.extend(0..made.leaves.len() as u32);
            }
            let order = |&a: &u32, &b: &u32| made.likelier(a, b);
            let sorted = infer::sort_in_steps(at, order, (&mut self.looked, pause));
            if sorted {
                at.truncate(n);
            }
            return sorted;
        }
        if n > LOOKED_AT_ONCE {
            made.likeliest(n, at);
            return true;
        }
        while self.looked < made.leaves.len() && n != 0 {
            let to = (self.looked + LOOKED_AT_ONCE).min(made.leaves.len());
            at.extend(self.looked as u32..to as u32);
            made.keep_likeliest(n, at);
            self.looked = to;
            if pause.is_some_and(|pause| pause()) {
                return false;
            }
        }
        true
    }

    // made.tile_chances, going on till told to pause: whether they are counted
    pub fn tile_chances(
        &mut self,
        made: &Inferred,
        (unseen, rack): (&[u8], usize),
        (chances, left): (&mut Vec<(f64, f64)>, &mut Vec<u8>),
        pause: Option<infer::Pause<'_>>,
    ) -> bool {
        in_parts(pause, |pause| {
            made.count_chances((unseen, rack), (chances, left), &mut self.counted, pause)
        })
    }
}

impl Inferred {
    // the inference of a move from the leaves infer found for it
    // (kept_leaves_carried_into, or its lean form), and what it carried of an
    // exchange: for a play challenged off, whose tiles went back on the rack
    // (placed_back), each leave holds them as well (with_placed_back); the
    // weights then made to sum to 1
    pub fn of(
        tables: &infer::InferTables,
        mut leaves: infer::PackedLeaves,
        carried: &infer::Carried,
        placed_back: &[u8],
        tiles: &mut Vec<u8>,
    ) -> error::Returns<Self> {
        let racks = infer::ExchangeRacks::of(tables, carried).map(std::sync::Arc::new);
        if !placed_back.is_empty() {
            let mut held = infer::PackedLeaves::new();
            with_placed_back(&leaves, placed_back, (&mut held, tiles))?;
            leaves = held;
        }
        leaves.normalize();
        Ok(Self {
            leaves: std::sync::Arc::new(leaves),
            racks,
        })
    }

    // what the inference says of each tile, into chances, in tile order (the
    // blank first): the chance that the opponent's rack, after the move and
    // its draw, holds one or more of it, then the same chance with the whole
    // rack dealt from the tiles unseen. unseen: the tiles unseen after the
    // move, a count each tile; rack: the tiles the opponent's rack holds. With
    // racks, the first is the share of their weight on racks that hold it;
    // else each leave is taken by its weight, the rest of the rack dealt from
    // the tiles unseen less the leave; with neither, it is the second. left is
    // the scratch a leave's tiles unseen are counted in
    pub fn tile_chances(
        &self,
        unseen: &[u8],
        rack: usize,
        (chances, left): (&mut Vec<(f64, f64)>, &mut Vec<u8>),
    ) {
        self.count_chances(
            (unseen, rack),
            (chances, left),
            &mut Counted::default(),
            None,
        );
    }

    #[inline(never)]
    fn count_chances(
        &self,
        (unseen, rack): (&[u8], usize),
        (chances, left): (&mut Vec<(f64, f64)>, &mut Vec<u8>),
        counted: &mut Counted,
        pause: Option<infer::Pause<'_>>,
    ) -> bool {
        let total = unseen.iter().map(|&count| count as usize).sum::<usize>();
        // the chance a rack of more tiles dealt from left (n tiles) holds tile
        let dealt = |left: &[u8], n: usize, more: usize, tile: usize| {
            let others = n - left[tile] as usize;
            1.0 - choose(others, more) / choose(n, more)
        };
        if !counted.begun {
            counted.begun = true;
            chances.clear();
            chances.extend(
                (0..unseen.len()).map(|tile| (0.0, dealt(unseen, total, rack.min(total), tile))),
            );
        }
        if let Some(racks) = &self.racks {
            left.clear();
            left.resize(racks.num_letters(), 0);
            let mut done = 0;
            let stopped = racks.each_rack_from(counted.at, left, |_, counts, weight| {
                counted.weights += weight;
                for (chance, &count) in chances.iter_mut().zip(counts) {
                    if count > 0 {
                        chance.0 += weight;
                    }
                }
                done += 1;
                !infer::paused_after(done, pause)
            });
            if let Some(at) = stopped {
                counted.at = at + 1;
                return false;
            }
            for chance in chances.iter_mut() {
                chance.0 = if counted.weights > 0.0 {
                    chance.0 / counted.weights
                } else {
                    chance.1
                };
            }
            return true;
        }
        let leaves = &self.leaves;
        if leaves.is_empty() {
            for chance in chances.iter_mut() {
                chance.0 = chance.1;
            }
            return true;
        }
        left.clear();
        left.resize(unseen.len(), 0);
        while counted.at < leaves.len() {
            let (leave, weight) = (leaves.leave(counted.at), leaves.weight(counted.at));
            left.copy_from_slice(unseen);
            for &tile in leave {
                left[tile as usize] = left[tile as usize].saturating_sub(1);
            }
            let n = total - leave.len().min(total);
            let more = rack.saturating_sub(leave.len()).min(n);
            for (tile, chance) in chances.iter_mut().enumerate() {
                chance.0 += weight
                    * if leave.contains(&(tile as u8)) {
                        1.0
                    } else {
                        dealt(left, n, more, tile)
                    };
            }
            counted.at += 1;
            if infer::paused_after(counted.at, pause) {
                return false;
            }
        }
        true
    }

    // what the inference says of two tiles together, as tile_chances says it
    // of one: the chance that the opponent's rack, after the move and its
    // draw, holds one or more of each (one tile given twice, one or more of
    // it), then the same chance with the whole rack dealt from the tiles
    // unseen. unseen, rack, and left are as tile_chances takes them; refused
    // where a tile, or one a leave holds, is outside unseen's tiles
    pub fn pair_chance(
        &self,
        unseen: &[u8],
        rack: usize,
        (a, b): (usize, usize),
        left: &mut Vec<u8>,
    ) -> error::Returns<(f64, f64)> {
        let mut paired = Paired::default();
        self.count_pairs((unseen, rack), (a, b), left, &mut paired, None)?;
        Ok((paired.held, paired.prior))
    }

    // pair_chance, from where paired is till told to pause: whether it is
    // done. Its loop is entered as in_parts has it
    pub fn count_pair(
        &self,
        read_for: (&[u8], usize),
        tiles: (usize, usize),
        left: &mut Vec<u8>,
        paired: &mut Paired,
        pause: Option<infer::Pause<'_>>,
    ) -> error::Returns<bool> {
        while !self.count_pairs(read_for, tiles, left, paired, Some(&|| true))? {
            if pause.is_some_and(|pause| pause()) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[inline(never)]
    fn count_pairs(
        &self,
        (unseen, rack): (&[u8], usize),
        (a, b): (usize, usize),
        left: &mut Vec<u8>,
        paired: &mut Paired,
        pause: Option<infer::Pause<'_>>,
    ) -> error::Returns<bool> {
        if a.max(b) >= unseen.len() {
            return_error!("tile: outside the tiles unseen".into());
        }
        let total = unseen.iter().map(|&count| count as usize).sum::<usize>();
        // the chance a rack of more tiles dealt from left (n tiles) holds tile
        let dealt = |left: &[u8], n: usize, more: usize, tile: usize| {
            let others = n.saturating_sub(left[tile] as usize);
            1.0 - choose(others, more) / choose(n, more)
        };
        // the chance it holds both: 1 less the chance of no a, less the chance
        // of no b, plus the chance of neither
        let both = |left: &[u8], n: usize, more: usize| {
            let without = |others: usize| choose(others, more) / choose(n, more);
            let (la, lb) = (left[a] as usize, left[b] as usize);
            1.0 - without(n.saturating_sub(la)) - without(n.saturating_sub(lb))
                + without(n.saturating_sub(if a == b { la } else { la + lb }))
        };
        let prior = || both(unseen, total, rack.min(total));
        if let Some(racks) = &self.racks {
            if a.max(b) >= racks.pool().len() {
                return_error!("tile: outside the tiles the racks are of".into());
            }
            left.clear();
            left.resize(racks.num_letters(), 0);
            let mut done = 0;
            let stopped = racks.each_rack_from(paired.at, left, |_, counts, weight| {
                paired.weights += weight;
                if counts[a] > 0 && counts[b] > 0 {
                    paired.held += weight;
                }
                done += 1;
                !infer::paused_after(done, pause)
            });
            if let Some(at) = stopped {
                paired.at = at + 1;
                return Ok(false);
            }
            paired.prior = prior();
            paired.held = if paired.weights > 0.0 {
                paired.held / paired.weights
            } else {
                paired.prior
            };
            return Ok(true);
        }
        let leaves = &self.leaves;
        if leaves.is_empty() {
            paired.prior = prior();
            paired.held = paired.prior;
            return Ok(true);
        }
        left.clear();
        left.resize(unseen.len(), 0);
        while paired.at < leaves.len() {
            let (leave, weight) = (leaves.leave(paired.at), leaves.weight(paired.at));
            left.copy_from_slice(unseen);
            for &tile in leave {
                match left.get_mut(tile as usize) {
                    Some(count) => *count = count.saturating_sub(1),
                    None => return_error!("leave: a tile outside the tiles unseen".into()),
                }
            }
            let n = total - leave.len().min(total);
            let more = rack.saturating_sub(leave.len()).min(n);
            paired.held += weight
                * match (leave.contains(&(a as u8)), leave.contains(&(b as u8))) {
                    (true, true) => 1.0,
                    (true, false) => dealt(left, n, more, b),
                    (false, true) => dealt(left, n, more, a),
                    (false, false) => both(left, n, more),
                };
            paired.at += 1;
            if infer::paused_after(paired.at, pause) {
                return Ok(false);
            }
        }
        paired.prior = prior();
        Ok(true)
    }

    // how many leaves, or places among the racks, tile_chances and pair_chance
    // go over
    pub fn places(&self) -> usize {
        match &self.racks {
            Some(racks) => racks.weights().len(),
            None => self.leaves.len(),
        }
    }

    // the weight of the leave of these tiles (in any order), or why the
    // inference holds none: the tiles are not all among those unseen, no leave
    // it holds is of so many tiles, or the leave is of weight 0 (a rack of
    // weight 0 is not held). unseen: the tiles unseen after the move, a count
    // each tile; sorted and left are the scratch the tiles are sorted and
    // counted in
    pub fn find_leave(
        &self,
        tiles: &[u8],
        unseen: &[u8],
        (sorted, left): (&mut Vec<u8>, &mut Vec<u8>),
    ) -> LeaveFound {
        sorted.clear();
        sorted.extend_from_slice(tiles);
        sorted.sort_unstable();
        let leaves = &self.leaves;
        let mut looking = Looking::begin();
        self.find_in(0..leaves.len(), sorted, &mut looking);
        found_of(&looking, sorted, (unseen, left))
    }

    // find_leave and within of these tiles, sorted, from where looking is till
    // told to pause: what find_leave finds, once done
    pub fn look_on(
        &self,
        sorted: &[u8],
        unseen: &[u8],
        looking: &mut Looking,
        pause: Option<infer::Pause<'_>>,
    ) -> Option<LeaveFound> {
        let leaves = &self.leaves;
        while looking.at < leaves.len() {
            let end = match pause {
                Some(_) => leaves.len().min(looking.at + infer::PAUSE_AFTER),
                None => leaves.len(),
            };
            if looking.found.is_none() {
                self.find_in(looking.at..end, sorted, looking);
            }
            looking.within = self.within_of(looking.at..end, sorted, looking.within);
            looking.at = end;
            if infer::paused_after(end, pause) {
                return None;
            }
        }
        Some(found_of(looking, sorted, (unseen, &mut Vec::new())))
    }

    // the leave of these tiles, sorted, among those at, and whether one of its
    // size is met before it
    #[inline(never)]
    fn find_in(&self, at: std::ops::Range<usize>, sorted: &[u8], looking: &mut Looking) {
        let mut sized = looking.sized;
        for (leave, weight) in self.leaves.leaves_in(at) {
            if leave == sorted {
                looking.found = Some(weight);
                break;
            }
            sized |= leave.len() == sorted.len();
        }
        looking.sized = sized;
    }

    // the weights of those at that hold these tiles, sorted, added to sum
    #[inline(never)]
    fn within_of(&self, at: std::ops::Range<usize>, sorted: &[u8], sum: f64) -> f64 {
        (self.leaves.leaves_in(at))
            .filter(|(leave, _)| holds_sorted(leave, sorted))
            .fold(sum, |sum, (_, weight)| sum + weight)
    }

    // the chance the leave kept holds these tiles, in any order, alone or with
    // others; sorted is scratch
    pub fn within(&self, tiles: &[u8], sorted: &mut Vec<u8>) -> f64 {
        sorted.clear();
        sorted.extend_from_slice(tiles);
        sorted.sort_unstable();
        self.within_of(0..self.leaves.len(), sorted, Looking::begin().within)
    }

    // the places of the n likeliest leaves (every one, if there are no more),
    // into at, the likeliest first, those of equal weight in the order of
    // their tiles: found by a selection, so that a few of millions are not a
    // whole sort
    pub fn likeliest(&self, n: usize, at: &mut Vec<u32>) {
        let n = n.min(self.leaves.len());
        at.clear();
        if n == 0 {
            return;
        }
        at.extend(0..self.leaves.len() as u32);
        self.keep_likeliest(n, at);
    }

    // the order of the leaves at a and b, the likelier first, those of equal
    // weight in the order of their tiles
    fn likelier(&self, a: u32, b: u32) -> std::cmp::Ordering {
        let leaves = &self.leaves;
        let (a, b) = (a as usize, b as usize);
        (leaves.weight(b).total_cmp(&leaves.weight(a)))
            .then_with(|| leaves.leave(a).cmp(leaves.leave(b)))
    }

    // of the leaves at, the n likeliest (all, where they are fewer), in order
    fn keep_likeliest(&self, n: usize, at: &mut Vec<u32>) {
        let order = |&a: &u32, &b: &u32| self.likelier(a, b);
        if n < at.len() {
            at.select_nth_unstable_by(n - 1, order);
            at.truncate(n);
        }
        at.sort_unstable_by(order);
    }

    // the inference as bytes, after what bytes holds, for from_bytes to make
    // again: the count of leaves, then the count of their tiles in all (each a
    // u32, little-endian), each leave's length (a byte each), every leave's
    // tiles one after another, and each leave's weight (an f64 each,
    // little-endian), all in the order held; then, where it holds racks, the
    // byte 1, the rack's size and the count of letters (a byte each), each
    // letter's count unseen (a byte each), the count of racks (a u32,
    // little-endian), and each rack's weight (an f64 each, little-endian),
    // every rack of the rack's size in rank order. Refused where its counts do
    // not fit, or bytes has not room for them
    pub fn write_bytes(&self, bytes: &mut Vec<u8>) -> error::Returns<()> {
        let len = self.bytes_len()?;
        bytes.try_reserve_exact(len)?;
        self.write_part(0..len, bytes)
    }

    // how many bytes write_bytes writes
    pub fn bytes_len(&self) -> error::Returns<usize> {
        let too_many = "inference: too many leaves to export";
        let (tiles, weights) = self.leaves.packed();
        u32::try_from(weights.len().max(tiles.len())).map_err(|_| too_many)?;
        let racks_len = match &self.racks {
            Some(racks) => (racks.weights().len().checked_mul(8))
                .and_then(|len| len.checked_add(7 + racks.pool().len()))
                .ok_or(too_many)?,
            None => 0,
        };
        (weights.len().checked_mul(9))
            .and_then(|len| {
                len.checked_add(tiles.len())?
                    .checked_add(8)?
                    .checked_add(racks_len)
            })
            .ok_or_else(|| too_many.into())
    }

    // write_bytes's bytes from one place to another, after what bytes holds
    pub fn write_part(
        &self,
        part: std::ops::Range<usize>,
        bytes: &mut Vec<u8>,
    ) -> error::Returns<()> {
        let too_many = "inference: too many leaves to export";
        bytes.try_reserve(part.len())?;
        let mut from = 0;
        // the part's share of the next len bytes, as a range among them
        let mut next = |len: usize| {
            let start = from;
            from += len;
            part.start.clamp(start, from) - start..part.end.clamp(start, from) - start
        };
        let floats = |bytes: &mut Vec<u8>, floats: &[f64], part: std::ops::Range<usize>| {
            for (i, float) in (floats.iter().enumerate())
                .take(part.end.div_ceil(8))
                .skip(part.start / 8)
            {
                let at = i * 8;
                let cut = part.start.saturating_sub(at)..(part.end - at).min(8);
                bytes.extend_from_slice(&float.to_le_bytes()[cut]);
            }
        };
        let (tiles, weights) = self.leaves.packed();
        let mut head = Vec::with_capacity(8);
        for n in [weights.len(), tiles.len()] {
            head.extend_from_slice(&u32::try_from(n).map_err(|_| too_many)?.to_le_bytes());
        }
        bytes.extend_from_slice(&head[next(8)]);
        for i in next(weights.len()) {
            bytes.push(u8::try_from(self.leaves.leave(i).len()).map_err(|_| too_many)?);
        }
        bytes.extend_from_slice(&tiles[next(tiles.len())]);
        floats(bytes, weights, next(weights.len() * 8));
        if let Some(racks) = &self.racks {
            let small = |n: usize| u8::try_from(n).map_err(|_| too_many);
            head.clear();
            head.extend_from_slice(&[1, small(racks.rack_size())?, small(racks.pool().len())?]);
            head.extend_from_slice(racks.pool());
            let n = u32::try_from(racks.weights().len()).map_err(|_| too_many)?;
            head.extend_from_slice(&n.to_le_bytes());
            bytes.extend_from_slice(&head[next(head.len())]);
            floats(bytes, racks.weights(), next(racks.weights().len() * 8));
        }
        Ok(())
    }

    // write_bytes's bytes made an inference again, its racks with it where the
    // bytes go on to them; refused where the counts do not add up, or a
    // leave's weight or the racks' are not as an inference holds them, the
    // weights taken as they are
    pub fn from_bytes(bytes: &[u8]) -> error::Returns<Self> {
        let made = Reading::begin(bytes)?.go_on(bytes, None)?;
        made.ok_or_else(|| WRONG_BYTES.into())
    }
}

const WRONG_BYTES: &str = "the bytes do not add up";

// how far a from_bytes is: where the parts of the bytes begin, and what is
// made of them
pub struct Reading {
    count: usize,
    tiles: usize, // where the leaves' tiles begin
    weights: usize,
    racks: usize, // where the racks' weights begin
    summed: usize,
    sum: usize, // the lengths of the leaves summed
    read: usize,
    at: usize, // where the next leave's tiles are
    leaves: infer::PackedLeaves,
    weighing: Option<infer::Weighing>,
    weighed: usize,
}

impl Reading {
    // refused where the counts do not add up
    pub fn begin(bytes: &[u8]) -> error::Returns<Self> {
        let wrong = WRONG_BYTES;
        let (head, rest) = bytes.split_at_checked(8).ok_or(wrong)?;
        let (count, tiles) = head.split_at(4);
        let count = u32::from_le_bytes(count.try_into()?) as usize;
        let tiles = u32::from_le_bytes(tiles.try_into()?) as usize;
        let (_, rest) = rest.split_at_checked(count).ok_or(wrong)?;
        let (_, rest) = rest.split_at_checked(tiles).ok_or(wrong)?;
        let (_, more) = rest
            .split_at_checked(count.checked_mul(8).ok_or(wrong)?)
            .ok_or(wrong)?;
        let weighing = match more {
            [] => None,
            [1, rack_size, num_letters, more @ ..] => {
                let (pool, more) = more.split_at_checked(*num_letters as usize).ok_or(wrong)?;
                let (n, more) = more.split_at_checked(4).ok_or(wrong)?;
                let n = u32::from_le_bytes(n.try_into()?) as usize;
                if Some(more.len()) != n.checked_mul(8) {
                    return_error!(wrong.into());
                }
                let weighing = infer::Weighing::begin(pool, *rack_size as usize, n)?;
                Some((weighing, more.len()))
            }
            _ => return_error!(wrong.into()),
        };
        let mut leaves = infer::PackedLeaves::new();
        leaves.try_reserve(count, tiles)?;
        Ok(Self {
            count,
            tiles: 8 + count,
            weights: 8 + count + tiles,
            racks: bytes.len() - weighing.as_ref().map_or(0, |&(_, len)| len),
            summed: 0,
            sum: 0,
            read: 0,
            at: 8 + count,
            leaves,
            weighing: weighing.map(|(weighing, _)| weighing),
            weighed: 0,
        })
    }

    // the leaves and racks read on till told to pause: the inference, once
    // they all are
    pub fn go_on(
        &mut self,
        bytes: &[u8],
        pause: Option<infer::Pause<'_>>,
    ) -> error::Returns<Option<Inferred>> {
        let float = |at: usize| Some(f64::from_le_bytes(*bytes.get(at..)?.first_chunk::<8>()?));
        while self.summed < self.count {
            self.sum += usize::from(bytes[8 + self.summed]);
            self.summed += 1;
            if infer::paused_after(self.summed, pause) {
                return Ok(None);
            }
        }
        if self.sum != self.weights - self.tiles {
            return_error!(WRONG_BYTES.into());
        }
        while self.read < self.count {
            let end = self.at + usize::from(bytes[8 + self.read]);
            let weight = float(self.weights + self.read * 8).ok_or(WRONG_BYTES)?;
            self.leaves.push(&bytes[self.at..end], weight)?;
            self.at = end;
            self.read += 1;
            if infer::paused_after(self.read, pause) {
                return Ok(None);
            }
        }
        if let Some(weighing) = &mut self.weighing {
            while let Some(weight) = float(self.racks + self.weighed * 8) {
                weighing.add(weight)?;
                self.weighed += 1;
                if infer::paused_after(self.weighed, pause) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(Inferred {
            leaves: std::sync::Arc::new(std::mem::take(&mut self.leaves)),
            racks: (self.weighing.take()).map(|weighing| std::sync::Arc::new(weighing.end())),
        }))
    }

    // the share of the leaves and racks read
    pub fn walked(&self, bytes: &[u8]) -> f64 {
        let racks = (bytes.len() - self.racks) / 8;
        (self.summed + self.read + self.weighed) as f64 / (2 * self.count + racks).max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u8 = 1;
    const C: u8 = 3;
    const E: u8 = 5;
    const S: u8 = 19;
    const T: u8 = 20;

    fn packed(leaves: &[(&[u8], f64)]) -> infer::PackedLeaves {
        let mut packed = infer::PackedLeaves::new();
        for &(tiles, weight) in leaves {
            packed.push(tiles, weight).unwrap();
        }
        packed
    }

    fn listed(made: &Inferred) -> Vec<(Vec<u8>, f64)> {
        let leaves = &made.leaves;
        (0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect()
    }

    // CAT challenged off: each leave holds C, A, and T as well, in tile order,
    // the weights made to sum to 1; with nothing placed back, the leaves as
    // they were
    #[test]
    fn a_play_challenged_off_leaves_its_tiles_on_the_rack() {
        let game_config = game_config::make_english_game_config();
        let tables = infer::InferTables::new(
            &game_config,
            &crate::klv::Klv::<crate::kwg::Node24>::empty().unwrap(),
        )
        .unwrap();
        let cat = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 6,
            word: [C, A, T][..].into(),
            score: crate::equity::Equity::ZERO,
        };
        let mut placed = Vec::new();
        placed_tiles(&cat, &mut placed);
        assert_eq!(placed, [C, A, T]);
        let leaves = || packed(&[(&[E, S], 1.0), (&[A], 3.0)]);
        let mut tiles = Vec::new();
        let made = Inferred::of(
            &tables,
            leaves(),
            &infer::Carried::default(),
            &placed,
            &mut tiles,
        )
        .unwrap();
        assert_eq!(
            listed(&made),
            [(vec![A, C, E, S, T], 0.25), (vec![A, A, C, T], 0.75)]
        );
        assert!(made.racks.is_none());
        let kept = Inferred::of(
            &tables,
            leaves(),
            &infer::Carried::default(),
            &[],
            &mut tiles,
        )
        .unwrap();
        assert_eq!(listed(&kept), [(vec![E, S], 0.25), (vec![A], 0.75)]);
        // the tiles it placed stay unseen only if it was challenged off
        let mut unseen = vec![1u8; 27];
        unseen_after(&mut unseen, &cat, true);
        assert_eq!(unseen, vec![1u8; 27]);
        unseen_after(&mut unseen, &cat, false);
        assert_eq!(
            (unseen[A as usize], unseen[C as usize], unseen[E as usize]),
            (0, 0, 1)
        );
    }

    // two A, an E, and an S unseen, a rack of 2: with no leaves, each tile's
    // chance is the deal's, 1 - C(4 - k, 2) / C(4, 2) for k of it unseen; kept
    // an A for certain, the A is held, and the other tile is dealt from A, E,
    // and S, 1 in 3 for each
    #[test]
    fn each_tiles_chance_is_its_leaves_and_the_deal_of_the_rest() {
        let mut unseen = vec![0u8; 27];
        for tile in [A, A, E, S] {
            unseen[tile as usize] += 1;
        }
        let (mut chances, mut left) = (Vec::new(), Vec::new());
        let none = Inferred {
            leaves: std::sync::Arc::new(infer::PackedLeaves::new()),
            racks: None,
        };
        none.tile_chances(&unseen, 2, (&mut chances, &mut left));
        assert_eq!(chances.len(), 27);
        assert_eq!(chances[A as usize], (5.0 / 6.0, 5.0 / 6.0));
        assert_eq!(chances[E as usize], (0.5, 0.5));
        assert_eq!(chances[T as usize], (0.0, 0.0));
        let a = Inferred {
            leaves: std::sync::Arc::new(packed(&[(&[A], 1.0)])),
            racks: None,
        };
        a.tile_chances(&unseen, 2, (&mut chances, &mut left));
        assert_eq!(chances[A as usize].0, 1.0);
        assert!((chances[E as usize].0 - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(chances[E as usize].1, 0.5);
    }

    // the likeliest first, those alike in the order of their tiles, as many as
    // asked or as there are
    #[test]
    fn the_likeliest_leaves_come_first() {
        let made = Inferred {
            leaves: std::sync::Arc::new(packed(&[
                (&[S], 1.0),
                (&[E], 2.0),
                (&[A], 1.0),
                (&[T], 0.5),
            ])),
            racks: None,
        };
        let mut at = Vec::new();
        made.likeliest(3, &mut at);
        assert_eq!(at, [1, 2, 0]);
        made.likeliest(9, &mut at);
        assert_eq!(at, [1, 2, 0, 3]);
        made.likeliest(0, &mut at);
        assert!(at.is_empty());
    }

    // an inference as bytes is made again from them whole, its racks too, and
    // writes the same bytes; bytes that do not add up, or carry a weight that
    // is not finite, are refused
    #[test]
    fn an_inference_comes_back_whole_from_its_bytes() {
        let racks = infer::ExchangeRacks::from_weights(&[1, 1], 1, vec![0.25, 0.75]).unwrap();
        let made = Inferred {
            leaves: std::sync::Arc::new(packed(&[(&[E, S], 0.5), (&[], 0.5)])),
            racks: Some(std::sync::Arc::new(racks)),
        };
        let mut bytes = Vec::new();
        made.write_bytes(&mut bytes).unwrap();
        let again = Inferred::from_bytes(&bytes).unwrap();
        assert_eq!(listed(&again), listed(&made));
        let mut written = Vec::new();
        again.write_bytes(&mut written).unwrap();
        assert_eq!(written, bytes);
        let mut long = bytes.clone();
        long.push(0);
        let mut nan = bytes.clone();
        nan[8 + 2 + 2..][..8].copy_from_slice(&f64::NAN.to_le_bytes());
        for (wrong, said) in [
            (&bytes[..0], "the bytes"),
            (&bytes[..7], "the bytes"),
            (&bytes[..bytes.len() - 1], "the bytes"),
            (&long[..], "the bytes"),
            (&nan[..], "a leave's weight"),
        ] {
            let err = Inferred::from_bytes(wrong).err().unwrap().to_string();
            assert!(err.starts_with(said), "{err}");
        }
        let empty = Inferred::from_bytes(&[0; 8]).unwrap();
        written.clear();
        empty.write_bytes(&mut written).unwrap();
        assert_eq!(written, [0; 8]);
    }

    #[test]
    fn a_move_off_the_board_or_the_alphabet_is_refused() {
        let game_config = game_config::make_english_game_config();
        let place = |lane, idx, word: &[u8]| movegen::Play::Place {
            down: false,
            lane,
            idx,
            word: word.into(),
            score: crate::equity::Equity::ZERO,
        };
        let refused = |play: &movegen::Play| {
            check_play(&game_config, play)
                .err()
                .map(|err| err.to_string())
        };
        assert_eq!(refused(&place(7, 6, &[C, A, T])), None);
        assert_eq!(
            refused(&place(7, 13, &[C, A, T])).as_deref(),
            Some("play: word is outside the board")
        );
        assert_eq!(
            refused(&place(15, 0, &[A])).as_deref(),
            Some("play: word is outside the board")
        );
        assert_eq!(
            refused(&place(7, 6, &[27])).as_deref(),
            Some("play: tile is outside the alphabet")
        );
        let exchange = movegen::Play::Exchange {
            tiles: [A; 8][..].into(),
        };
        assert_eq!(
            refused(&exchange).as_deref(),
            Some("play: at most 7 tiles can be exchanged")
        );
    }
}
