// Copyright (C) 2020-2026 Andy Kurnia.

use super::{error, game_config, klv, kwg, movegen};

pub const MAX_RACK_SIZE: u8 = u8::BITS as u8;

const LEAVE_BYTES: usize = std::mem::size_of::<i32>();
const SUBRACK_BYTES: usize = LEAVE_BYTES + std::mem::size_of::<u8>();

// a subrack's state in the walk of the full racks: its size above SIZE_SHIFT,
// and below it its leave_index by the reversed alphabet
const SIZE_SHIFT: u32 = u64::BITS - u8::BITS;
const INDEX_MASK: u64 = (1 << SIZE_SHIFT) - 1;

// every full rack's setup as a generation makes it from a klv, made once: the
// leave of each part of the rack it keeps, by MultiLeaves's leave index, and
// the order the table walk takes its subracks in (movegen::subrack_order's),
// each rack found by its rank among the full racks the bag's tiles can deal. A
// generation given a full rack reads its setup here in place of walking the
// leaves' graph and sorting the subracks.
pub struct RackTable {
    rack_size: u8,
    counts: Box<[u8]>, // each tile's count in the bag, the blank's first
    ways: Box<[u64]>,  // k-tile racks that tiles t on can make, by t then k
    data: Box<[u8]>,   // the index, then each rack's leaves (i32), order (u8)
    data_start: usize, // where the setups start, past the index of their ends
}

// each subrack's leave as the walk reaches it, for a klv whose runs ascend
// (then one walk of the klv finds each leave as MultiLeaves's walk of a rack
// does): those of fewer than rack_size tiles by the reversed alphabet's
// leave_index (rev), and each full rack's own by rank (full), which the walk
// reads in turn
struct Ranked {
    rev: Box<[i32]>,
    full: Box<[i32]>,
}

impl Ranked {
    #[inline(always)]
    fn leave(&self, state: u64) -> i32 {
        self.rev[(state & INDEX_MASK) as usize]
    }

    // a rack's order from its subracks' states, as subrack_order sorts them:
    // by tiles played (a bucket each), then leave descending, then leave
    // index. The empty and the full subrack are each alone in their bucket, so
    // their leaves are not looked up
    #[inline(always)]
    fn order(&self, rack_size: usize, states: &[u64], keys: &mut [u64], orders: &mut [u8]) {
        let room = 1 << rack_size;
        let mut lens = [0usize; MAX_RACK_SIZE as usize + 1];
        let last = states.len() - 1;
        for (leave_idx, &state) in states.iter().enumerate() {
            let value = if leave_idx == 0 || leave_idx == last {
                0
            } else {
                self.leave(state)
            };
            let bucket = rack_size - (state >> SIZE_SHIFT) as usize;
            keys[bucket * room + lens[bucket]] =
                u64::from(!(value as u32 ^ i32::MIN as u32)) << u8::BITS | leave_idx as u64;
            lens[bucket] += 1;
        }
        let mut at = 0;
        for (bucket, &len) in lens[..=rack_size].iter().enumerate() {
            let bucket = &mut keys[bucket * room..bucket * room + len];
            bucket.sort_unstable();
            for (to, &key) in orders[at..].iter_mut().zip(bucket.iter()) {
                *to = key as u8;
            }
            at += len;
        }
    }
}

// the states of the subracks that tile t's c more tiles make with the subracks
// before it, which are the states before; steps are tile t's
#[inline(always)]
fn advance(steps: &[u64], width: usize, c: usize, before: &[u64], next: &mut Vec<u64>) {
    next.clear();
    for k in 0..=c {
        next.extend(before.iter().map(|&state| {
            let size = (state >> SIZE_SHIFT) as usize + k;
            (size as u64) << SIZE_SHIFT | ((state & INDEX_MASK) + steps[size * width + k])
        }));
    }
}

// a point in the walk of the full racks, as walk_from takes it
struct WalkPoint {
    t: usize,
    left: usize,
    level: usize,
    tally: Box<[u8]>,
    states: Vec<u64>,
}

impl RackTable {
    // count the racks of each size, or the subracks in all their setups.
    fn ways_of<const SUBRACKS: bool>(counts: &[u8], rack_size: u8) -> Box<[u64]> {
        let width = rack_size as usize + 1;
        let tiles = counts.len();
        let mut ways = vec![0u64; (tiles + 1) * width];
        ways[tiles * width] = 1;
        for t in (0..tiles).rev() {
            for k in 0..width {
                ways[t * width + k] = (0..=(counts[t] as usize).min(k))
                    .map(|c| {
                        ways[(t + 1) * width + k - c] * if SUBRACKS { c as u64 + 1 } else { 1 }
                    })
                    .sum();
            }
        }
        ways.into_boxed_slice()
    }

    // the full racks of rack_size tiles a bag of these counts deals, no setups
    fn of_bag(rack_size: u8, counts: Box<[u8]>) -> Self {
        Self {
            ways: Self::ways_of::<false>(&counts, rack_size),
            rack_size,
            counts,
            data: Box::new([]),
            data_start: 0,
        }
    }

    // the same, the tiles in reverse order
    fn reversed(&self) -> Self {
        Self::of_bag(self.rack_size, self.counts.iter().rev().copied().collect())
    }

    // the full racks the bag can deal
    #[inline(always)]
    fn num_racks(&self) -> error::Returns<usize> {
        Ok(usize::try_from(self.ways[self.rack_size as usize])?)
    }

    // a rack's rank among the full racks, ordered by their counts of each tile
    // (the blank's first, fewer first); none for a rack that is not full or
    // holds more of a tile than the bag
    #[inline(always)]
    fn rank(&self, rack_tally: &[u8]) -> Option<usize> {
        let width = self.rack_size as usize + 1;
        let mut left = self.rack_size as usize;
        let mut rank = 0u64;
        for (t, (&count, &most)) in rack_tally.iter().zip(&self.counts[..]).enumerate() {
            if count > most || count as usize > left {
                return None;
            }
            for c in 0..count as usize {
                rank += self.ways[(t + 1) * width + left - c];
            }
            left -= count as usize;
        }
        (left == 0
            && rack_tally[self.counts.len()..]
                .iter()
                .all(|&count| count == 0))
        .then_some(rank as usize)
    }

    // the full rack of this rank, into rack_tally
    #[cfg(test)]
    fn unrank(&self, mut rank: u64, rack_tally: &mut [u8]) {
        let width = self.rack_size as usize + 1;
        let mut left = self.rack_size as usize;
        for (t, count) in rack_tally.iter_mut().enumerate().take(self.counts.len()) {
            let mut c = 0;
            loop {
                let ways = self.ways[(t + 1) * width + left - c];
                if rank < ways {
                    break;
                }
                rank -= ways;
                c += 1;
            }
            *count = c as u8;
            left -= c;
        }
    }

    // the racks of fewer tiles than k, before the first of k in leave_index's
    // order
    #[inline(always)]
    fn leaves_before(&self, k: usize) -> usize {
        self.ways[..k].iter().sum::<u64>() as usize
    }

    // the racks before a rack of n tiles, within those of n, from the c of
    // tile t it holds, when it holds n less c of the tiles past t
    #[inline(always)]
    fn leave_step(&self, t: usize, n: usize, c: usize) -> usize {
        let width = self.rack_size as usize + 1;
        (0..c)
            .map(|fewer| self.ways[(t + 1) * width + n - fewer])
            .sum::<u64>() as usize
    }

    // a rack's index among the racks of at most rack_size tiles, by their
    // sizes, then as rank orders racks of one size; none for one the bag
    // cannot deal
    #[inline(always)]
    fn leave_index(&self, rack_tally: &[u8]) -> Option<usize> {
        let size = rack_tally.iter().map(|&c| c as usize).sum::<usize>();
        if size > self.rack_size as usize
            || rack_tally.len() > self.counts.len()
            || rack_tally
                .iter()
                .zip(&self.counts[..])
                .any(|(&c, &most)| c > most)
        {
            return None;
        }
        let mut left = size;
        let mut index = self.leaves_before(size);
        for (t, &count) in rack_tally.iter().enumerate() {
            index += self.leave_step(t, left, count as usize);
            left -= count as usize;
        }
        Some(index)
    }

    // what c of tile t add to a subrack's leave_index by the reversed
    // alphabet, the subrack then holding left tiles up to t, at (t *
    // (rack_size + 1) + left) * (rack_size + 1) + c: by the reversed alphabet,
    // a tile's part of the index needs only its count and the earlier tiles',
    // known as the walk reaches it, and the racks of fewer tiles before the
    // subrack's grow by those of left less c tiles to left less 1
    fn steps(&self) -> Box<[u64]> {
        let tiles = self.counts.len();
        let width = self.rack_size as usize + 1;
        let rev = self.reversed();
        let mut steps = vec![0u64; tiles * width * width];
        for t in 0..tiles {
            for left in 0..width {
                for c in 0..=left {
                    steps[(t * width + left) * width + c] =
                        (rev.leave_step(tiles - 1 - t, left, c) + self.leaves_before(left)
                            - self.leaves_before(left - c)) as u64;
                }
            }
        }
        steps.into_boxed_slice()
    }

    // the leaves the walk gathers from klv, or none for a klv whose runs do
    // not ascend: each rack's are then walked as MultiLeaves walks them
    fn ranked<L: kwg::Node>(&self, klv: &klv::Klv<L>) -> Option<Ranked> {
        if !klv.has_ordered_leave_runs() {
            return None;
        }
        let rack_size = self.rack_size as usize;
        let rev = self.reversed();
        let full_start = self.leaves_before(rack_size);
        let mut ranked = Ranked {
            rev: vec![0; full_start].into_boxed_slice(),
            full: vec![0; self.ways[rack_size] as usize].into_boxed_slice(),
        };
        let mut rev_tally = vec![0u8; self.counts.len()];
        klv.for_each_tally_leave_up_to(self.counts.len(), rack_size, |tally, value| {
            if tally.iter().map(|&c| c as usize).sum::<usize>() == rack_size {
                if let Some(index) = self.leave_index(tally) {
                    ranked.full[index - full_start] = value;
                }
            } else {
                for (to, &count) in rev_tally.iter_mut().rev().zip(tally) {
                    *to = count;
                }
                if let Some(index) = rev.leave_index(&rev_tally) {
                    ranked.rev[index] = value;
                }
            }
        });
        Some(ranked)
    }

    // every full rack by rank: its tally, and its subracks' states by leave
    // index, each its size and its index made of steps' parts
    fn walk(&self, steps: &[u64], f: impl FnMut(&[u8], &[u64])) {
        let tally = vec![0; self.counts.len()];
        self.walk_from(steps, (0, self.rack_size as usize, 0), &tally, &[0], f);
    }

    // the racks a walk reaches from a point in it: the tiles from tile t on
    // are left more tiles, after level tiles chosen, which hold tally and have
    // these states
    fn walk_from(
        &self,
        steps: &[u64],
        (t, left, level): (usize, usize, usize),
        tally: &[u8],
        states: &[u64],
        f: impl FnMut(&[u8], &[u64]),
    ) {
        struct Walk<'a, F> {
            table: &'a RackTable,
            steps: &'a [u64],
            levels: Box<[Vec<u64>]>,
            tally: Box<[u8]>,
            f: F,
        }

        impl<F: FnMut(&[u8], &[u64])> Walk<'_, F> {
            // the racks holding left more tiles from tile t on, the states of
            // the tiles before t at levels[level]
            fn go(&mut self, t: usize, left: usize, level: usize) {
                if left == 0 {
                    (self.f)(&self.tally, &self.levels[level]);
                    return;
                }
                let table = self.table;
                let width = table.rack_size as usize + 1;
                if table.ways[t * width + left] == 0 {
                    return;
                }
                self.go(t + 1, left, level);
                let steps = self.steps;
                let steps = &steps[t * width * width..(t + 1) * width * width];
                for c in 1..=(table.counts[t] as usize).min(left) {
                    // tile t is a slower digit than each before it: its count
                    // outer, the earlier tiles' states inner
                    let (before, after) = self.levels.split_at_mut(level + 1);
                    advance(steps, width, c, &before[level], &mut after[0]);
                    self.tally[t] = c as u8;
                    self.go(t + 1, left - c, level + 1);
                }
                self.tally[t] = 0;
            }
        }

        let rack_size = self.rack_size as usize;
        let mut levels = (0..=rack_size)
            .map(|_| Vec::with_capacity(1 << rack_size))
            .collect::<Box<[_]>>();
        levels[level].extend_from_slice(states);
        Walk {
            table: self,
            steps,
            levels,
            tally: tally.into(),
            f,
        }
        .go(t, left, level);
    }

    // the .krt of these leaves for this config's bag and rack size: a byte
    // each for the rack size, T, and each of the T tiles' counts in the bag
    // (the blank's first); then by rank a byte for each rack, its subracks
    // less one; then by rank each rack's order, its subracks' leave indices.
    // It holds no leaves: a load gathers them from these
    pub fn write_krt<L: kwg::Node>(
        klv: &klv::Klv<L>,
        game_config: &game_config::GameConfig,
        out: &mut impl std::io::Write,
    ) -> error::Returns<()> {
        game_config.supports(game_config::Op::Tables)?;
        let alphabet = game_config.alphabet();
        let table = Self::of_bag(
            game_config.rack_size(),
            (0..alphabet.len())
                .map(|tile| alphabet.freq(tile))
                .collect(),
        );
        let rack_size = table.rack_size as usize;
        let num_subracks =
            usize::try_from(Self::ways_of::<true>(&table.counts, table.rack_size)[rack_size])?;
        let (mut ns, mut orders) = (Vec::new(), Vec::new());
        ns.try_reserve_exact(table.num_racks()?)?;
        orders.try_reserve_exact(num_subracks)?;
        let steps = table.steps();
        match table.ranked(klv) {
            Some(ranked) => {
                let mut buckets = vec![0u64; (rack_size + 1) << rack_size];
                table.walk(&steps, |_, states| {
                    ns.push((states.len() - 1) as u8);
                    let from = orders.len();
                    orders.resize(from + states.len(), 0);
                    ranked.order(rack_size, states, &mut buckets, &mut orders[from..]);
                });
            }
            None => {
                let mut multi_leaves = klv::MultiLeaves::new();
                let (mut keys, mut order) = (Vec::new(), Vec::new());
                table.walk(&steps, |tally, states| {
                    ns.push((states.len() - 1) as u8);
                    multi_leaves.init_for_rack_table(tally, klv);
                    movegen::subrack_order(&multi_leaves, tally, &mut keys, &mut order);
                    orders.extend_from_slice(&order);
                });
            }
        }
        out.write_all(&[table.rack_size, alphabet.len()])?;
        out.write_all(&table.counts)?;
        out.write_all(&ns)?;
        out.write_all(&orders)?;
        Ok(())
    }

    // refuses bytes that are not a whole .krt of at most this many tiles
    pub fn check_krt(krt: &[u8], alphabet_len: u8) -> error::Returns<()> {
        let whole = (|| {
            let [rack_size, tiles, rest @ ..] = krt else {
                return None;
            };
            if !(1..=MAX_RACK_SIZE).contains(rack_size) || !(1..=alphabet_len).contains(tiles) {
                return None;
            }
            let (counts, rest) = rest.split_at_checked(usize::from(*tiles))?;
            let table = Self::of_bag(*rack_size, counts.into());
            let (ns, orders) = rest.split_at_checked(table.num_racks().ok()?)?;
            let mut ns = ns.iter();
            let mut orders = Some(orders);
            table.each_num_subracks((0, usize::from(*rack_size), 1), &mut |num_subracks| {
                orders = (|| {
                    let (order, later) = orders?.split_at_checked(num_subracks)?;
                    let last = *ns.next()?;
                    (usize::from(last) + 1 == num_subracks
                        && order.iter().fold(0, |most, &at| at.max(most)) <= last)
                        .then_some(later)
                })();
            });
            orders?.is_empty().then_some(())
        })();
        Ok(whole.ok_or("not a whole rack table of these tiles")?)
    }

    // each full rack's subracks by rank, as walk takes the racks, from tile t
    // on with left more tiles to choose, those before making num_subracks
    fn each_num_subracks(
        &self,
        (t, left, num_subracks): (usize, usize, usize),
        f: &mut impl FnMut(usize),
    ) {
        if left == 0 {
            f(num_subracks);
        } else if self.ways[t * (self.rack_size as usize + 1) + left] != 0 {
            for c in 0..=(self.counts[t] as usize).min(left) {
                self.each_num_subracks((t + 1, left - c, num_subracks * (c + 1)), f);
            }
        }
    }

    // a .krt's rack size, and each tile's count in the bag
    #[inline(always)]
    pub fn krt_header(krt: &[u8]) -> (u8, &[u8]) {
        (krt[0], &krt[2..2 + krt[1] as usize])
    }

    // the full racks a .krt's header deals, no setups, and the .krt past its
    // header: by rank each rack's subracks less one, then the orders
    #[inline(always)]
    fn of_krt(krt: &[u8]) -> (Self, &[u8], &[u8]) {
        let (rack_size, counts) = Self::krt_header(krt);
        let table = Self::of_bag(rack_size, counts.into());
        let (ns, orders) =
            krt[2 + counts.len()..].split_at(table.ways[rack_size as usize] as usize);
        (table, ns, orders)
    }

    // each rack a .krt holds, by rank: its tally, and its order, as many leave
    // indices as the .krt says it has subracks
    pub fn for_each_krt_rack(
        krt: &[u8],
        mut f: impl FnMut(&[u8], &[u8]) -> error::Returns<()>,
    ) -> error::Returns<()> {
        let (table, ns, mut orders) = Self::of_krt(krt);
        let mut rank = 0;
        let mut done = Ok(());
        table.walk(&table.steps(), |tally, _| {
            if done.is_ok() {
                let (order, later) = orders.split_at(ns[rank] as usize + 1);
                orders = later;
                rank += 1;
                done = f(tally, order);
            }
        });
        done
    }

    // the points the walk reaches when level tiles are chosen, or where a rack
    // is complete before then, in the order the walk reaches them
    fn walk_points(&self, steps: &[u64], level_limit: usize) -> Vec<WalkPoint> {
        struct Points<'a> {
            table: &'a RackTable,
            steps: &'a [u64],
            level_limit: usize,
            levels: Box<[Vec<u64>]>,
            tally: Box<[u8]>,
            out: Vec<WalkPoint>,
        }

        impl Points<'_> {
            fn go(&mut self, t: usize, left: usize, level: usize) {
                let table = self.table;
                let width = table.rack_size as usize + 1;
                if left > 0 && table.ways[t * width + left] == 0 {
                    return;
                }
                if left == 0 || level == self.level_limit {
                    self.out.push(WalkPoint {
                        t,
                        left,
                        level,
                        tally: self.tally.clone(),
                        states: self.levels[level].clone(),
                    });
                    return;
                }
                self.go(t + 1, left, level);
                let steps = self.steps;
                let steps = &steps[t * width * width..(t + 1) * width * width];
                for c in 1..=(table.counts[t] as usize).min(left) {
                    let (before, after) = self.levels.split_at_mut(level + 1);
                    advance(steps, width, c, &before[level], &mut after[0]);
                    self.tally[t] = c as u8;
                    self.go(t + 1, left - c, level + 1);
                }
                self.tally[t] = 0;
            }
        }

        let rack_size = self.rack_size as usize;
        let mut levels = (0..=rack_size).map(|_| Vec::new()).collect::<Box<[_]>>();
        levels[0].push(0);
        let mut points = Points {
            table: self,
            steps,
            level_limit,
            levels,
            tally: vec![0; self.counts.len()].into(),
            out: Vec::new(),
        };
        points.go(0, rack_size, 0);
        points.out
    }

    // the table write_krt's .krt of these leaves holds, made in memory by up
    // to this many threads (the caller's included), each taking the racks of a
    // part of the walk: the parts are cut finer until none holds more than an
    // even share of the subracks
    pub fn from_klv<L: kwg::Node + Sync>(
        klv: &klv::Klv<L>,
        game_config: &game_config::GameConfig,
        threads: usize,
    ) -> error::Returns<Self> {
        game_config.supports(game_config::Op::Tables)?;
        let alphabet = game_config.alphabet();
        let mut table = Self::of_bag(
            game_config.rack_size(),
            (0..alphabet.len())
                .map(|tile| alphabet.freq(tile))
                .collect(),
        );
        let rack_size = table.rack_size as usize;
        let width = rack_size + 1;
        let subracks = Self::ways_of::<true>(&table.counts, table.rack_size);
        let num_subracks = usize::try_from(subracks[rack_size])?;
        let data_start = table.num_racks()? * 8;
        let steps = table.steps();
        let ranked = table.ranked(klv);
        let mut level_limit = 0;
        let parts = loop {
            let parts = table
                .walk_points(&steps, level_limit)
                .into_iter()
                .map(|point| {
                    let racks = table.ways[point.t * width + point.left] as usize;
                    let prefix = point
                        .tally
                        .iter()
                        .map(|&c| u64::from(c) + 1)
                        .product::<u64>();
                    let setups = (prefix * subracks[point.t * width + point.left]) as usize;
                    (point, racks, setups)
                })
                .collect::<Vec<_>>();
            if level_limit == rack_size
                || parts
                    .iter()
                    .all(|&(_, _, setups)| setups.saturating_mul(threads) <= num_subracks)
            {
                break parts;
            }
            level_limit += 1;
        };
        let mut data = Vec::new();
        data.try_reserve_exact(data_start + num_subracks * SUBRACK_BYTES)?;
        data.resize(data_start + num_subracks * SUBRACK_BYTES, 0u8);
        {
            struct Part<'a> {
                point: WalkPoint,
                rank: usize,
                end: u64,
                index: &'a mut [u8],
                setups: &'a mut [u8],
            }

            let (mut index, mut setups) = data.split_at_mut(data_start);
            let (mut rank, mut end) = (0, 0u64);
            let mut queue = Vec::with_capacity(parts.len());
            for (point, racks, subracks) in parts {
                let (part_index, later) = std::mem::take(&mut index).split_at_mut(racks * 8);
                index = later;
                let (part_setups, later) =
                    std::mem::take(&mut setups).split_at_mut(subracks * SUBRACK_BYTES);
                setups = later;
                queue.push(Part {
                    point,
                    rank,
                    end,
                    index: part_index,
                    setups: part_setups,
                });
                rank += racks;
                end += (subracks * SUBRACK_BYTES) as u64;
            }
            let queue = std::sync::Mutex::new(queue.into_iter());
            let work = || {
                let mut buckets = vec![0u64; (rack_size + 1) << rack_size];
                let mut orders = Vec::new();
                let mut multi_leaves = klv::MultiLeaves::new();
                let mut keys = Vec::new();
                while let Some(part) = queue.lock().ok().and_then(|mut queue| queue.next()) {
                    let (mut r, mut at) = (0, 0);
                    let Part {
                        point,
                        rank,
                        end,
                        index,
                        setups,
                    } = part;
                    let point_at = (point.t, point.left, point.level);
                    table.walk_from(
                        &steps,
                        point_at,
                        &point.tally,
                        &point.states,
                        |tally, states| {
                            let n = states.len();
                            match &ranked {
                                Some(ranked) => {
                                    let (row, order) = setups[at..at + n * SUBRACK_BYTES]
                                        .split_at_mut(n * LEAVE_BYTES);
                                    ranked.order(rack_size, states, &mut buckets, order);
                                    let (row, full) = row.split_at_mut((n - 1) * LEAVE_BYTES);
                                    for (to, &state) in
                                        row.as_chunks_mut::<LEAVE_BYTES>().0.iter_mut().zip(states)
                                    {
                                        to.copy_from_slice(&ranked.leave(state).to_ne_bytes());
                                    }
                                    full.copy_from_slice(&ranked.full[rank + r].to_ne_bytes());
                                }
                                None => {
                                    multi_leaves.init_for_rack_table(tally, klv);
                                    movegen::subrack_order(
                                        &multi_leaves,
                                        tally,
                                        &mut keys,
                                        &mut orders,
                                    );
                                    for (to, value) in setups[at..]
                                        .as_chunks_mut::<LEAVE_BYTES>()
                                        .0
                                        .iter_mut()
                                        .zip(multi_leaves.leave_values())
                                    {
                                        to.copy_from_slice(&value.to_ne_bytes());
                                    }
                                    setups[at + n * LEAVE_BYTES..at + n * SUBRACK_BYTES]
                                        .copy_from_slice(&orders);
                                }
                            }
                            at += n * SUBRACK_BYTES;
                            index[r * 8..r * 8 + 8]
                                .copy_from_slice(&(end + at as u64).to_ne_bytes());
                            r += 1;
                        },
                    );
                }
            };
            std::thread::scope(|scope| -> error::Returns<()> {
                for _ in 1..threads {
                    if (std::thread::Builder::new().spawn_scoped(scope, work)).is_err() {
                        break;
                    }
                }
                work();
                Ok(())
            })?;
        }
        table.data = data.into_boxed_slice();
        table.data_start = data_start;
        Ok(table)
    }

    // the table a .krt holds, its leaves gathered from klv, the leaves it was
    // written from
    pub fn from_krt<L: kwg::Node>(klv: &klv::Klv<L>, krt: &[u8]) -> Self {
        let (mut table, ns, mut orders) = Self::of_krt(krt);
        let data_start = ns.len() * 8;
        let num_subracks = ns.iter().map(|&n| n as usize + 1).sum::<usize>();
        let mut data = Vec::with_capacity(data_start + num_subracks * SUBRACK_BYTES);
        let mut end = 0u64;
        for &n in ns {
            end += (u64::from(n) + 1) * SUBRACK_BYTES as u64;
            data.extend_from_slice(&end.to_ne_bytes());
        }
        let steps = table.steps();
        match table.ranked(klv) {
            Some(ranked) => {
                let mut rank = 0;
                let mut row = [[0u8; LEAVE_BYTES]; 1 << MAX_RACK_SIZE];
                table.walk(&steps, |_, states| {
                    let n = states.len();
                    for (to, &state) in row.iter_mut().zip(&states[..n - 1]) {
                        *to = ranked.leave(state).to_ne_bytes();
                    }
                    row[n - 1] = ranked.full[rank].to_ne_bytes();
                    rank += 1;
                    data.extend_from_slice(row[..n].as_flattened());
                    let (order, later) = orders.split_at(n);
                    data.extend_from_slice(order);
                    orders = later;
                });
            }
            None => {
                let mut multi_leaves = klv::MultiLeaves::new();
                table.walk(&steps, |tally, states| {
                    multi_leaves.init_for_rack_table(tally, klv);
                    for value in multi_leaves.leave_values() {
                        data.extend_from_slice(&value.to_ne_bytes());
                    }
                    let (order, later) = orders.split_at(states.len());
                    data.extend_from_slice(order);
                    orders = later;
                });
            }
        }
        table.data = data.into_boxed_slice();
        table.data_start = data_start;
        table
    }

    // where the setup of the rack of this rank ends, past the index
    #[inline(always)]
    fn end(&self, rank: usize) -> usize {
        u64::from_ne_bytes(self.data[..self.data_start].as_chunks::<8>().0[rank]) as usize
    }

    // a full rack's setup: its leaves (i32, native-endian) and its subracks'
    // order; none for a rack this table does not hold
    #[inline(always)]
    pub fn get(&self, rack_tally: &[u8]) -> Option<(&[u8], &[u8])> {
        let rank = self.rank(rack_tally)?;
        let from = if rank == 0 { 0 } else { self.end(rank - 1) };
        let setup = &self.data[self.data_start + from..self.data_start + self.end(rank)];
        Some(setup.split_at(setup.len() / SUBRACK_BYTES * LEAVE_BYTES))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_full_rack_has_its_own_rank() {
        // every full rack ranks to its own place, and that place's rack is it
        let counts = [2u8, 3, 0, 1, 2];
        let rack_size = 4;
        let table = RackTable {
            rack_size,
            counts: counts.into(),
            ways: RackTable::ways_of::<false>(&counts, rack_size),
            data: Box::new([]),
            data_start: 0,
        };
        let mut seen = 0;
        for a in 0..=2u8 {
            for b in 0..=3u8 {
                for d in 0..=1u8 {
                    for e in 0..=2u8 {
                        let rack = [a, b, 0, d, e, 0];
                        if a + b + d + e != rack_size {
                            assert_eq!(table.rank(&rack), None);
                            continue;
                        }
                        let rank = table.rank(&rack).unwrap();
                        assert!(rank < table.num_racks().unwrap());
                        let mut back = [9u8; 6];
                        back[5] = 0;
                        table.unrank(rank as u64, &mut back);
                        assert_eq!(back, rack);
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, table.num_racks().unwrap());
        assert_eq!(table.rank(&[0, 3, 1, 0, 0, 0]), None);
        assert_eq!(table.rank(&[0, 3, 0, 0, 0, 1]), None);
    }

    #[test]
    fn a_krt_loads_the_table_the_walk_makes() {
        // a .krt read with the leaves it was written from is, byte for byte,
        // the table of each full rack's leaves as init walks them and order as
        // subrack_order makes it, whose leaves init_from_leaves reads back,
        // and for_each_krt_rack gives each rack's order by its rank: for
        // leaves whose runs ascend, and for the same leaves with runs turned
        // round. Ten tiles, one the bag has none of, and racks of 8, so some
        // hold 8 kinds and have 256 subracks
        use kwg::Node;
        let alphabet = crate::alphabet::Alphabet::new_static_from_text(concat!(
            "? ? 2 0 0 0 0\nA A 2 1 1 0 0\nB B 2 1 0 0 0\nC C 2 1 0 0 0\nD D 2 1 0 0 0\n",
            "E E 0 1 1 0 0\nF F 2 1 0 0 0\nG G 2 1 0 0 0\nH H 2 1 0 0 0\nI I 3 1 1 0 0\n",
        ))
        .unwrap();
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let gc = game_config::GameConfig::Static(game_config::StaticGameConfig {
            alphabet,
            rack_size: 8,
            ..english
        });
        // the leaves of up to 2 tiles and some of each size to 8, a tile at
        // most 3 times (some more than the bag has), their values often tied
        let mut leaves = Vec::new();
        for code in 0..4u32.pow(10) {
            let word = (0..10u8)
                .flat_map(|t| std::iter::repeat_n(t, (code >> (2 * t)) as usize & 3))
                .collect::<Vec<_>>();
            if (1..=2).contains(&word.len()) || ((3..=8).contains(&word.len()) && code % 5 == 0) {
                leaves.push(word);
            }
        }
        leaves.sort_unstable();
        let valued = leaves
            .iter()
            .map(|word| {
                let hash = word.iter().fold(7u32, |a, &t| (a * 31 + u32::from(t)) % 97);
                (&word[..], (hash % 9) as f32 - 4.0)
            })
            .collect::<Vec<_>>();
        let ascending = klv::make_klv2(&valued);
        // each run entered only at its first node turned round: the same
        // leaves, valued in another order
        let mut turned = ascending.clone();
        let nodes = (0..kwg::read_le_u32(&ascending, 0) as usize)
            .map(|i| kwg::Node22::new(kwg::read_le_u32(&ascending, 4 + 4 * i)))
            .collect::<Vec<_>>();
        let mut entered = vec![false; nodes.len()];
        for node in &nodes {
            entered[node.arc_index() as usize] = true;
        }
        let mut start = 0;
        for end in 0..nodes.len() {
            if nodes[end].is_end() {
                if !entered[start + 1..=end].contains(&true) {
                    for (k, node) in nodes[start..=end].iter().rev().enumerate() {
                        let at = 4 + 4 * (start + k);
                        turned[at..at + 4].copy_from_slice(
                            &kwg::Node22::pack(
                                node.tile(),
                                node.accepts(),
                                start + k == end,
                                node.arc_index(),
                            )
                            .unwrap()
                            .to_le_bytes(),
                        );
                    }
                }
                start = end + 1;
            }
        }
        for (bytes, runs_ascend) in [(ascending, true), (turned, false)] {
            let klv = klv::kbwg_from_bytes_alloc(bytes).unwrap();
            assert_eq!(klv.has_ordered_leave_runs(), runs_ascend);
            let mut krt = Vec::new();
            RackTable::write_krt(&klv, &gc, &mut krt).unwrap();
            let table = RackTable::from_krt(&klv, &krt);
            let num_racks = table.num_racks().unwrap();
            let mut rack = vec![0u8; 10];
            let (mut walked, mut read) = (klv::MultiLeaves::new(), klv::MultiLeaves::new());
            let (mut keys, mut order) = (Vec::new(), Vec::new());
            let (mut index, mut setups) = (Vec::new(), Vec::new());
            for rank in 0..num_racks {
                table.unrank(rank as u64, &mut rack);
                walked
                    .init(
                        &rack,
                        &klv,
                        true,
                        klv::AdjustLeave::Identity,
                        walked.dense_most(),
                        std::iter::empty(),
                    )
                    .unwrap();
                movegen::subrack_order(&walked, &rack, &mut keys, &mut order);
                for value in walked.leave_values() {
                    setups.extend_from_slice(&value.to_ne_bytes());
                }
                setups.extend_from_slice(&order);
                index.extend_from_slice(&(setups.len() as u64).to_ne_bytes());
                let (leaves, _) = table.get(&rack).unwrap();
                read.init_from_leaves(&rack, leaves, read.dense_most(), std::iter::empty());
                assert_eq!(read.leave_values(), walked.leave_values());
                assert_eq!(read.num_playeds(), walked.num_playeds());
            }
            assert!(table.data_start == index.len() && table.data[..index.len()] == index[..]);
            assert!(table.data[index.len()..] == setups[..]);
            assert_eq!(
                RackTable::krt_header(&krt),
                (8, &[2, 2, 2, 2, 2, 0, 2, 2, 2, 3][..])
            );
            assert!(krt[12..12 + num_racks].contains(&255));
            assert_eq!(krt.len(), 12 + num_racks + setups.len() / SUBRACK_BYTES);
            let mut rank = 0;
            RackTable::for_each_krt_rack(&krt, |tally, order| {
                assert_eq!(table.rank(tally), Some(rank));
                assert_eq!(table.get(tally).unwrap().1, order);
                rank += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(rank, num_racks);
        }
    }
}
