// Copyright (C) 2020-2026 Andy Kurnia.

// note: this module is very slow and may need a lot of space
// and it still has many bugs

use super::{
    bites, display, equity, error, fash, game_config, game_state, infer, klv, kwg, matrix, movegen,
    play_scorer, zone,
};
use std::{
    io::Write,
    num::{NonZeroU8, NonZeroU32},
};

// how many nodes the search visits between looks at the clock and the memory,
// for their limits, at most
const LIMIT_CADENCE: u64 = 64;

// the time a timed search's nodes may take between looks at the clock: past
// it, it looks twice as often, down to every node, and else half as often, up
// to LIMIT_CADENCE
const LOOK_EVERY: std::time::Duration = std::time::Duration::from_millis(1);

// splitmix64's increment: https://prng.di.unimi.it/splitmix64.c
const SPLITMIX64_GAMMA: u64 = 0x9e3779b97f4a7c15;

// https://doi.org/10.1145/2714064.2660195 https://prng.di.unimi.it/splitmix64.c
#[inline(always)]
fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// a position's key is the XOR of the keys of its parts (zobrist hashing): each
// tile on its square, each count of each tile in each rack, the second player
// to move, and the scoreless turns before it (their counts, when any, or that
// a pass is answered); with tiles in the bag, each count of each tile in it
// and each player's exchanges so far too; for what one player knows (InfoSet),
// a kind of its own with their lead. The index-th key is splitmix64's draw
// after index others from state 0, so no table needs to hold them
#[inline(always)]
fn zobrist(index: u64) -> u64 {
    let mut state = index.wrapping_mul(SPLITMIX64_GAMMA);
    splitmix64(&mut state)
}

// the kind of key, in an index's upper half
const SQUARE_KEYS: u64 = 0;
const RACK_KEYS: u64 = 1 << 32;
const SECOND_TO_MOVE: u64 = 2 << 32;
const SCORELESS_TURNS: u64 = 3 << 32;
const ANSWERING_A_PASS: u64 = 4 << 32;
const BAG_KEYS: u64 = 5 << 32;
const EXCHANGES_MADE: u64 = 6 << 32;
const INFO_SETS: u64 = 7 << 32;
const INFO_LEAD: u64 = 8 << 32;
const ROOT_PLAYER: u64 = 9 << 32;
const PLAYER_GAINS: u64 = 10 << 32;
// past every player's PLAYER_GAINS
const KNOWN_TILES: u64 = 1 << 48;

#[inline(always)]
fn player_to_move_key(player: u8) -> u64 {
    if player == 0 {
        0
    } else {
        zobrist(SECOND_TO_MOVE | u64::from(player - 1))
    }
}

#[inline(always)]
fn player_gains_key(gains: &[i32], root: u8) -> u64 {
    let mut key = 0;
    for (player, &gain) in gains.iter().enumerate() {
        let lead = gain - gains[root as usize];
        if lead != 0 {
            key ^=
                zobrist((PLAYER_GAINS + ((player as u64) << 32)) | u64::from(lead.cast_unsigned()));
        }
    }
    key
}

#[inline(always)]
fn exchanges_made_key(player: usize, made: i16) -> u64 {
    zobrist(EXCHANGES_MADE | ((player as u64) << u16::BITS) | u64::from(made.cast_unsigned()))
}

#[inline(always)]
fn info_lead_key(lead: i32) -> u64 {
    zobrist(INFO_LEAD | u64::from(lead.cast_unsigned()))
}

// the key of tiles (sorted) one player knows are on a rack: on the other's
// (side 0), or on their own and known to the other (side 1)
fn known_key(side: u8, tiles: &[u8]) -> u64 {
    let mut key = 0;
    for (i, &tile) in tiles.iter().enumerate() {
        let count = tiles[..i].iter().rev().take_while(|&&t| t == tile).count() as u64;
        key ^= zobrist(KNOWN_TILES | (u64::from(side) << 24) | (u64::from(tile) << 16) | count);
    }
    key
}

// the scoreless turns before a node, as a pass there sees them: either the
// counts the config checks (the position's own until the line places tiles;
// none from then on) or that the line's move before was a pass. A pass
// answering a pass ends the line, worth the game's end here whatever the
// counts
#[derive(Clone)]
enum Scoreless {
    Counted { passes: u8, zeros: u8 },
    Answering,
}

impl Scoreless {
    // the key of the turns, which the position's key takes on; none for a
    // placement's state
    #[inline(always)]
    fn key(&self) -> u64 {
        match *self {
            Scoreless::Counted {
                passes: 0,
                zeros: 0,
            } => 0,
            Scoreless::Counted { passes, zeros } => {
                zobrist(SCORELESS_TURNS | (u64::from(passes) << 8) | u64::from(zeros))
            }
            Scoreless::Answering => zobrist(ANSWERING_A_PASS),
        }
    }

    // whether a pass at a node with these turns before it ends the line:
    // answering a pass, or bringing the counts to the config's (the board as
    // scoreless_turns_end takes it)
    #[inline(always)]
    fn a_pass_ends(self, gc: &game_config::GameConfig, board: &[u8]) -> bool {
        match self {
            Scoreless::Answering => true,
            Scoreless::Counted { passes, zeros } => scoreless_turns_end(
                gc,
                Some(board),
                passes.saturating_add(1),
                zeros.saturating_add(1),
            ),
        }
    }
}

// the key of a tile on a square; a blank is keyed apart from the tile it
// stands for
#[inline(always)]
fn square_key(square: usize, tile: u8) -> u64 {
    zobrist(SQUARE_KEYS | ((square as u64) << 8) | u64::from(tile))
}

// the change to a player's rack key when their count of a tile (a blank as 0)
// goes from count to count + 1, or back; a count of zero has no key
#[inline(always)]
fn rack_step(player: u8, tile: u8, count: usize) -> u64 {
    let key = |count: usize| {
        zobrist(RACK_KEYS | (u64::from(player) << 24) | (u64::from(tile) << 16) | count as u64)
    };
    if count == 0 {
        key(1)
    } else {
        key(count) ^ key(count + 1)
    }
}

// the key of a player's rack, in any order: each tile's count
#[inline(always)]
fn rack_key(player: u8, rack: &[u8]) -> u64 {
    let mut key = 0;
    for (i, &tile) in rack.iter().enumerate() {
        key ^= rack_step(
            player,
            tile,
            rack[..i].iter().filter(|&&t| t == tile).count(),
        );
    }
    key
}

// the rack tile behind a tile on the board: a blank for a blank
#[inline(always)]
fn held_tile(tile: u8) -> u8 {
    tile & !((tile as i8) >> 7) as u8
}

// how a stored value bounds its position's true value
#[derive(Clone, PartialEq)]
enum Bound {
    Exact, // ==
    Lower, // >=
    Upper, // <=
}

// the depth stored with a value when no line below it was cut short by the
// depth: it is then the position's value to the end, good for a search of any
// depth
const COMPLETE: i8 = i8::MAX;

// the least two values can differ by: every endgame value is a whole number of
// millipoints, so a window from a value less this to the value holds none
// strictly inside it
const LEAST_STEP: equity::Equity = equity::Equity::new(1);

// the best move as stored: its place among the moves the generator gives for
// the position, or a pass, or none
const PASS_PLAY: u16 = u16::MAX - 1;
const NO_PLAY: u16 = u16::MAX;

// what the table knows of a position
#[derive(Clone)]
struct Entry {
    value: equity::Equity,
    play: u16,
    depth: i8,
    bound: Bound,
}

// the positions the search has valued, in buckets of four entries, 64 bytes
// each, a cache line's size (not aligned to one). An entry is two words: the
// position's key, then, from the low bits up, the value's bits, the best move,
// the depth, the bound (none for an empty entry), and the generation of the
// solve that stored it or last read it. While the table grows (grow), first
// the bigger table, its room taken at once, is made empty a piece at a time;
// then, once it is the table, the old buckets are moved into it a piece at a
// time and as a key of theirs is read or stored (a moved bucket is left empty)
struct Table {
    buckets: Vec<[u64; 8]>,
    held: usize,                // entries in use, the old buckets' too
    generation: u64,            // the solve storing now
    next: Vec<[u64; 8]>,        // the bigger table while it is made empty
    target: usize,              // its buckets then
    old: Vec<[u64; 8]>,         // the old buckets while they are moved
    moved: usize,               // the old buckets below this one are moved
    spares: [Vec<[u64; 8]>; 2], // the biggest buffers let go, for a later one
    keeping: bool,              // buffers let go become spares
}

// the error a search a limit stopped returns: a unit, so it is made with no
// allocation however often a search stops; it reads as the text it stands for
struct LimitStopped;

const LIMIT_STOPPED: &str = "a limit stopped the search";

impl std::fmt::Display for LimitStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(LIMIT_STOPPED)
    }
}

impl std::fmt::Debug for LimitStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{LIMIT_STOPPED:?}")
    }
}

impl std::error::Error for LimitStopped {}

// the same for a search the memory limit stopped before it took what passes it
struct MemoryRefused;

const MEMORY_REFUSED: &str = "the memory limit stopped the search";

impl std::fmt::Display for MemoryRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(MEMORY_REFUSED)
    }
}

impl std::fmt::Debug for MemoryRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{MEMORY_REFUSED:?}")
    }
}

impl std::error::Error for MemoryRefused {}

// the buckets (1 MiB) a table grows to at once; a bigger one grows a piece at
// each store, so no store takes the time of a whole move, and a solve stops
// within its time limit
const GROW_AT_ONCE: usize = 1 << 14;
// the buckets a store makes empty, or moves, while the table grows
const EMPTY_PIECE: usize = 1 << 12;
const MOVE_PIECE: usize = 1 << 10;

impl Table {
    const DEPTH_SHIFT: u32 = u32::BITS + u16::BITS;

    // a bucket to start with; the table grows as the search fills it
    #[inline(always)]
    fn new() -> Self {
        Self {
            buckets: vec![[0; 8]],
            held: 0,
            generation: 0,
            next: Vec::new(),
            target: 0,
            old: Vec::new(),
            moved: 0,
            spares: [Vec::new(), Vec::new()],
            keeping: true,
        }
    }

    // the table as new makes it, in place where it holds the one bucket new's
    // does and is not growing
    #[inline]
    fn renew(&mut self) {
        if self.buckets.len() != 1 || self.growing() {
            self.remake_or_new(1);
            return;
        }
        self.buckets[0] = [0; 8];
        self.held = 0;
        self.generation = 0;
        self.next.clear();
        self.moved = 0;
    }

    // an empty table of this many buckets (at least one), else of as many as
    // it has, growing on from there as new's does: emptied in place where it
    // has that many, so a solver kept from one solve to the next keeps the
    // room its table grew to unless a size is asked. A table still growing
    // becomes its bigger table first, its old buckets let go, as nothing in
    // either is kept
    #[inline]
    fn empty_to(&mut self, buckets: Option<usize>) {
        if self.target != 0 {
            // the bigger table's room was taken whole when it began, so this
            // takes no more memory
            self.next.resize(self.target, [0; 8]);
            let bigger = std::mem::take(&mut self.next);
            let was = std::mem::replace(&mut self.buckets, bigger);
            self.keep_spare(was);
            self.target = 0;
        }
        let old = std::mem::take(&mut self.old);
        self.keep_spare(old);
        self.moved = 0;
        let buckets = buckets.map_or(self.buckets.len(), |buckets| buckets.max(1));
        if self.buckets.len() != buckets {
            self.remake_or_new(buckets);
            return;
        }
        self.buckets.fill([0; 8]);
        self.held = 0;
        self.generation = 0;
    }

    // an empty table of this many buckets (at least one), growing on from
    // there as new's does, its buffers kept as spares and its new one a spare
    // that fits where one does; false, the table as it was, where the buffer
    // is refused
    #[inline(never)]
    fn remake(&mut self, buckets: usize) -> bool {
        let buckets = buckets.max(1);
        let mut table = match self.take_spare(buckets) {
            Some(table) => table,
            None => {
                let mut table = Vec::new();
                if table.try_reserve_exact(buckets).is_err() {
                    return false;
                }
                table
            }
        };
        table.resize(buckets, [0; 8]);
        for buffer in [
            std::mem::replace(&mut self.buckets, table),
            std::mem::take(&mut self.next),
            std::mem::take(&mut self.old),
        ] {
            self.keep_spare(buffer);
        }
        self.held = 0;
        self.generation = 0;
        self.target = 0;
        self.moved = 0;
        true
    }

    // remake's table, else (refused) new's
    #[inline(always)]
    fn remake_or_new(&mut self, buckets: usize) {
        if !self.remake(buckets) {
            *self = Self {
                keeping: self.keeping,
                ..Self::new()
            };
        }
    }

    // of the spares, the smaller that has room for this many buckets, emptied
    #[inline(always)]
    fn take_spare(&mut self, buckets: usize) -> Option<Vec<[u64; 8]>> {
        let fits = |spare: &Vec<[u64; 8]>| spare.capacity() >= buckets;
        let [first, second] = &self.spares;
        let at = match (fits(first), fits(second)) {
            (true, true) => usize::from(second.capacity() < first.capacity()),
            (true, false) => 0,
            (false, true) => 1,
            (false, false) => return None,
        };
        let mut spare = std::mem::take(&mut self.spares[at]);
        spare.clear();
        Some(spare)
    }

    // a buffer let go, kept in place of the smaller spare where it is bigger,
    // while the table keeps spares
    #[inline(always)]
    fn keep_spare(&mut self, buffer: Vec<[u64; 8]>) {
        let smaller = usize::from(self.spares[1].capacity() < self.spares[0].capacity());
        if self.keeping && buffer.capacity() > self.spares[smaller].capacity() {
            self.spares[smaller] = buffer;
        }
    }

    // whether the table keeps spares, for a solve with no memory limit; else
    // they are let go, and its buffers each held at its length (the bigger
    // table's, while it is made empty, at its buckets) as a table that never
    // kept one holds them, so the limit counts what it would have
    #[inline(always)]
    fn keep_spares(&mut self, keeping: bool) {
        self.keeping = keeping;
        if !keeping {
            self.let_go_of_spares();
        }
    }

    #[inline(never)]
    fn let_go_of_spares(&mut self) {
        self.spares = [Vec::new(), Vec::new()];
        self.buckets.shrink_to_fit();
        self.old.shrink_to_fit();
        if self.target != 0 {
            self.next.shrink_to(self.target);
        }
    }

    // the positions the table has room for
    #[inline(always)]
    fn room(&self) -> usize {
        4 * self.buckets.len()
    }

    // a key's bucket, by multiply-shift, so the table can have any number of
    // buckets
    #[inline(always)]
    fn bucket(&self, key: u64) -> usize {
        ((u128::from(key) * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    fn word(&self, entry: Entry) -> u64 {
        u64::from(entry.value.raw().cast_unsigned())
            | u64::from(entry.play) << u32::BITS
            | u64::from(entry.depth.cast_unsigned()) << Self::DEPTH_SHIFT
            | (match entry.bound {
                Bound::Exact => 1,
                Bound::Lower => 2,
                Bound::Upper => 3,
            }) << 56
            | (self.generation & 0x3f) << 58
    }

    #[inline(always)]
    fn entry(word: u64) -> Option<Entry> {
        let bound = match (word >> 56) & 3 {
            1 => Bound::Exact,
            2 => Bound::Lower,
            3 => Bound::Upper,
            _ => return None,
        };
        Some(Entry {
            value: equity::Equity::new((word as u32).cast_signed()),
            play: (word >> 32) as u16,
            depth: Self::depth(word),
            bound,
        })
    }

    #[inline(always)]
    fn depth(word: u64) -> i8 {
        ((word >> Self::DEPTH_SHIFT) as u8).cast_signed()
    }

    // the position's entry, which becomes this solve's: what a solve reads is
    // kept before what earlier solves stored and no solve since has read, as a
    // solve in steps or a search with a tile in the bag reads what it stored
    // before
    #[inline(always)]
    fn probe(&mut self, key: u64) -> Option<Entry> {
        self.touch(key);
        let generation = self.generation & 0x3f;
        let index = self.bucket(key);
        let bucket = &mut self.buckets[index];
        let slot = (0..4)
            .find(|&slot| bucket[2 * slot] == key && (bucket[2 * slot + 1] >> 56) & 3 != 0)?;
        let word = &mut bucket[2 * slot + 1];
        *word = *word & !(0x3f << 58) | generation << 58;
        Self::entry(*word)
    }

    // store into the position's own entry, else an empty one, else over the
    // shallowest one an earlier solve stored, else over the shallowest; a
    // deeper value of the position stays unless this one is exact. Returns
    // whether it took an empty entry
    #[inline(always)]
    fn store(&mut self, key: u64, entry: Entry) -> bool {
        self.touch(key);
        let word = self.word(entry.clone());
        let generation = self.generation & 0x3f;
        let index = self.bucket(key);
        let bucket = &mut self.buckets[index];
        let mut victim = 0;
        let mut victim_rank = i32::MAX;
        for slot in 0..4 {
            let old = bucket[2 * slot + 1];
            if (old >> 56) & 3 == 0 {
                bucket[2 * slot] = key;
                bucket[2 * slot + 1] = word;
                self.held += 1;
                return true;
            }
            let depth = Self::depth(old);
            if bucket[2 * slot] == key {
                if depth <= entry.depth || entry.bound == Bound::Exact {
                    bucket[2 * slot + 1] = word;
                }
                return false;
            }
            let rank = i32::from(depth) + if old >> 58 == generation { 256 } else { 0 };
            if rank < victim_rank {
                victim = slot;
                victim_rank = rank;
            }
        }
        bucket[2 * victim] = key;
        bucket[2 * victim + 1] = word;
        false
    }

    // whether the table is growing
    #[inline(always)]
    fn growing(&self) -> bool {
        self.target != 0 || !self.old.is_empty()
    }

    // the bytes of the buckets a growing table leaves: its own while the
    // bigger table is made empty, then the old ones until they are moved; none
    // when it is not growing
    #[inline(always)]
    fn leaving(&self) -> usize {
        let buckets = if self.target != 0 {
            self.buckets.capacity()
        } else {
            self.old.capacity()
        };
        buckets * std::mem::size_of::<[u64; 8]>()
    }

    // begin moving the table to this many buckets, keeping every entry that
    // fits, a piece at each advance; false, the table as it was, when the
    // memory for them is refused (as a wasm32 page's may be before any limit
    // set here is reached)
    #[inline(never)]
    fn grow(&mut self, buckets: usize) -> bool {
        let next = match self.take_spare(buckets) {
            Some(next) => next,
            None => {
                let mut next = Vec::new();
                if next.try_reserve_exact(buckets).is_err() {
                    return false;
                }
                next
            }
        };
        self.next = next;
        self.target = buckets;
        true
    }

    // the growing done to its end
    #[inline(never)]
    fn finish(&mut self) {
        while self.growing() {
            self.advance();
        }
    }

    // a piece of the growing: empty buckets added to the bigger table, which
    // then becomes the table; or old buckets moved into it, the old table
    // freed once all are
    #[inline(never)]
    fn advance(&mut self) {
        if self.target != 0 {
            let len = (self.next.len() + EMPTY_PIECE).min(self.target);
            self.next.resize(len, [0; 8]);
            if len == self.target {
                self.old = std::mem::replace(&mut self.buckets, std::mem::take(&mut self.next));
                self.target = 0;
                self.moved = 0;
            }
            return;
        }
        let end = (self.moved + MOVE_PIECE).min(self.old.len());
        for index in self.moved..end {
            self.move_bucket(index);
        }
        self.moved = end;
        if end == self.old.len() {
            let old = std::mem::take(&mut self.old);
            self.keep_spare(old);
        }
    }

    // a key's old bucket moved, while the table grows, before the key is read
    // or stored, so a position is only ever in the table it moved to
    #[inline(always)]
    fn touch(&mut self, key: u64) {
        if !self.old.is_empty() {
            let index = ((u128::from(key) * self.old.len() as u128) >> 64) as usize;
            if index >= self.moved {
                self.move_bucket(index);
            }
        }
    }

    // an old bucket's entries put into the table, and the bucket left empty
    #[inline(always)]
    fn move_bucket(&mut self, index: usize) {
        let bucket = std::mem::take(&mut self.old[index]);
        for slot in 0..4 {
            let word = bucket[2 * slot + 1];
            if (word >> 56) & 3 != 0 {
                self.held -= 1;
                self.put(bucket[2 * slot], word);
            }
        }
    }

    // place a stored word of a position not in the table, as a growing keeps
    // it: in an empty entry, else in place of the shallowest if it is deeper
    #[inline(always)]
    fn put(&mut self, key: u64, word: u64) {
        let index = self.bucket(key);
        let bucket = &mut self.buckets[index];
        let mut victim = 0;
        let mut victim_depth = i8::MAX;
        for slot in 0..4 {
            let old = bucket[2 * slot + 1];
            if (old >> 56) & 3 == 0 {
                bucket[2 * slot] = key;
                bucket[2 * slot + 1] = word;
                self.held += 1;
                return;
            }
            let depth = Self::depth(old);
            if depth < victim_depth {
                victim = slot;
                victim_depth = depth;
            }
        }
        if Self::depth(word) > victim_depth {
            bucket[2 * victim] = key;
            bucket[2 * victim + 1] = word;
        }
    }
}

// a position's value as a search found it, and whether no line below it was
// cut short by the depth
struct Searched {
    value: equity::Equity,
    complete: bool,
}

// a node to search: negamax_eval's arguments
#[derive(Clone)]
struct Enter {
    ply: usize,
    player_idx: u8,
    depth: i8,
    alpha: equity::Equity,
    beta: equity::Equity,
    scoreless: Scoreless,
}

// a node on the search's stack: what negamax_eval keeps of it while its moves
// are searched, the recursion made a loop over these so that a stopped search
// can go on where it stopped
struct Frame {
    node: Enter,
    root: bool,
    key: u64,
    alpha_searched: equity::Equity,
    table_first: bool,
    best: Searched,
    best_play: u16,
    first_is_best: bool,
    next: usize, // the place in its order of the next move to search
    child: Child,
}

impl Frame {
    // a node's frame before any of its moves is searched
    #[inline(always)]
    fn new(node: Enter, root: bool, key: u64, table_first: bool) -> Self {
        // its first_is_best, at a pass's root: true when the first move
        // searched was the last finished pass's best, so that a later move
        // with a higher exact value outranks it at this depth
        Self {
            node: node.clone(),
            root,
            key,
            alpha_searched: node.alpha,
            table_first,
            best: Searched {
                value: equity::Equity::NEG_INFINITY,
                complete: true,
            },
            best_play: NO_PLAY,
            first_is_best: false,
            next: 0,
            child: Child::Moves,
        }
    }

    // a move's value taken (the move at place i of its order); whether it
    // reached beta
    #[inline(always)]
    fn take_value(
        &mut self,
        proven: &mut Option<(u16, equity::Equity)>,
        i: usize,
        index: u16,
        value: equity::Equity,
    ) -> bool {
        if value > self.best.value {
            if i > 0 && self.first_is_best && value > self.alpha_searched && value < self.node.beta
            {
                *proven = Some((index, value));
            }
            self.best.value = value;
            self.best_play = index;
            if value > self.node.alpha {
                self.node.alpha = value;
            }
            if value >= self.node.beta {
                return true;
            }
        }
        false
    }

    // the pass's value taken, as a move's is
    #[inline(always)]
    fn take_pass_value(
        &mut self,
        proven: &mut Option<(u16, equity::Equity)>,
        value: equity::Equity,
    ) {
        if value > self.best.value {
            if self.first_is_best && value > self.alpha_searched && value < self.node.beta {
                *proven = Some((PASS_PLAY, value));
            }
            self.best.value = value;
            self.best_play = PASS_PLAY;
        }
    }
}

// what a frame searches below it
enum Child {
    Moves, // none yet, its moves not done
    Move {
        index: u16,
        score: equity::Equity,
        found: usize, // its place in its ply's list
        scout: bool,  // searched first with a zero-width window
    }, // a move, placed
    Pass,  // the pass
    PassDone, // its moves and its pass done
}

// a frame's next step
enum Advance {
    Enter(Enter),   // a child to search
    Done(Searched), // its value, its frame popped
}

// a pass a limit stopped in a timed solve, kept for the next step's solve to
// go on from: the frames, the node it stopped at (and whether that was the
// root), which pass (the position's key, the mover, the depth, and the
// window), the move it proved, each ply's lists (which the frames read), and
// how many lists were generated, so that a list the next step's solver
// generates gets a serial none of those has
struct Stopped {
    frames: Vec<Frame>,
    pending: (Enter, bool),
    pass: (u64, u8, i8, equity::Equity, equity::Equity),
    proven: Option<(u16, equity::Equity)>,
    lists: Vec<Vec<Candidate>>,
    orders: Vec<Vec<u128>>,
    zones: Vec<(u128, u128)>,
    spent: Vec<u32>,
    keeps: Vec<bool>,
    serials: Vec<u64>,
    siblings: Vec<Siblings>,
    generated: u64,
}

// a line collect_pv read, what it was read for (the position's key, the mover,
// and the deepest finished pass), and the move and value it starts with. While
// the three stay and a stopped solve answers with that move, if any, it is the
// line again, read without the table, whose entries along it a later pass may
// replace
struct Line {
    of: (u64, u8, i8),
    start: Option<(u16, equity::Equity)>,
    plies: Vec<(equity::Equity, movegen::Play)>,
}

// a nonempty set of legal first plays of a particular position
pub struct RootMoves {
    plays: Vec<movegen::Play>,
    pass: bool,
    key: u64,
}

impl RootMoves {
    // check the plays against the position, using the normal move scorer
    pub fn checked<N: kwg::Node, L: kwg::Node>(
        snapshot: &movegen::BoardSnapshot<'_, N, L>,
        state: &game_state::GameState,
        plays: Vec<movegen::Play>,
        scorer: &mut play_scorer::PlayScorer,
    ) -> error::Returns<Self> {
        if plays.is_empty() {
            return Err(format!("root_moves: expected 1 to {PASS_PLAY} plays").into());
        }
        use std::hash::BuildHasher;
        let mut checked = Vec::new();
        checked.try_reserve_exact(plays.len())?;
        let hasher = fash::MyHasherDefault::default();
        let mut hashes = fash::MyHashSet::default();
        hashes.try_reserve(plays.len())?;
        let mut pass = false;
        for (i, play) in plays.into_iter().enumerate() {
            if let movegen::Play::Exchange { tiles } = &play
                && !tiles.is_empty()
                && (tiles.len() > state.bag.len()
                    || !exchange_legal(
                        snapshot.game_config,
                        state.bag.len(),
                        state.current_player().num_exchanges,
                    ))
            {
                return Err(format!("root_moves[{i}]: exchange is unavailable").into());
            }
            let play = scorer
                .validate_play(snapshot, state, &play)
                .map_err(|e| format!("root_moves[{i}]: {e}"))?
                .unwrap_or(play);
            if !scorer.words_are_valid(snapshot, &play) {
                return Err(format!("root_moves[{i}]: play makes an invalid word").into());
            }
            match &play {
                movegen::Play::Place { score, .. }
                    if score.raw() != scorer.compute_score(snapshot, &play) =>
                {
                    return Err(format!("root_moves[{i}]: wrong score").into());
                }
                movegen::Play::Exchange { tiles } if tiles.is_empty() => pass = true,
                _ => {}
            }
            // only a play whose hash was seen before can equal an earlier one
            if !hashes.insert(hasher.hash_one(&play)) && checked.contains(&play) {
                continue;
            }
            checked.push(play);
        }
        if checked.len() > PASS_PLAY as usize {
            return Err(format!("root_moves: expected 1 to {PASS_PLAY} plays").into());
        }
        let key = hasher.hash_one(&checked).max(1);
        Ok(Self {
            plays: checked,
            pass,
            key,
        })
    }
}

// bring named moves forward in request order, leaving the others ordered
fn prioritize<T>(
    mut pending: &mut [T],
    requested: &[movegen::Play],
    matches: impl Fn(&T, &movegen::Play) -> bool,
) {
    for play in requested {
        if let Some(at) = pending.iter().position(|item| matches(item, play)) {
            pending[..=at].rotate_right(1);
            pending = &mut pending[1..];
        }
    }
}

// a move generated for a position, as the search orders it
struct Candidate {
    play: movegen::Play,
    uses: u32,  // its rack places (first slots), set when its list keeps them
    index: u16, // its place in the sorted list, NO_PLAY past what fits
    valuation: equity::Equity, // a play out's whole value, else its score
    plays_out: bool,
    placed: u8, // the tiles it places
}

struct RefutingPlacement {
    parent: u64,
    down: bool,
    lane: i8,
    idx: i8,
    word: [u8; i8::MAX as usize],
    len: usize,
    score: equity::Equity,
}

impl RefutingPlacement {
    fn of(parent: u64, play: &movegen::Play) -> Option<Self> {
        let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = play
        else {
            return None;
        };
        let mut letters = [0; i8::MAX as usize];
        letters[..word.len()].copy_from_slice(word);
        Some(Self {
            parent,
            down: *down,
            lane: *lane,
            idx: *idx,
            word: letters,
            len: word.len(),
            score: *score,
        })
    }

    fn is(&self, play: &movegen::Play) -> bool {
        matches!(play, movegen::Play::Place { down, lane, idx, word, score }
            if self.down == *down && self.lane == *lane && self.idx == *idx
                && self.word[..self.len] == **word && self.score == *score)
    }
}

struct TwoTilePlays<'a> {
    before: &'a [Candidate],
    changed: (u128, u128),
    kept: [u8; 2],
}

impl TwoTilePlays<'_> {
    fn unchanged(&self) -> impl Iterator<Item = &movegen::Play> {
        self.before.iter().filter_map(|candidate| {
            if usize::from(candidate.placed) > self.kept.len() {
                return None;
            }
            let movegen::Play::Place {
                down, lane, word, ..
            } = &candidate.play
            else {
                return None;
            };
            let lanes = if *down {
                self.changed.1
            } else {
                self.changed.0
            };
            if lanes >> lane & 1 != 0 {
                return None;
            }
            let mut rack = self.kept;
            let mut len = rack.len();
            for tile in word
                .iter()
                .copied()
                .filter(|&tile| tile != 0)
                .map(held_tile)
            {
                let at = rack[..len].iter().position(|&held| held == tile)?;
                len -= 1;
                rack.swap(at, len);
            }
            Some(&candidate.play)
        })
    }
}

#[inline(always)]
fn add_placement(
    list: &mut Vec<Candidate>,
    ordered: &mut Vec<u128>,
    play: &movegen::Play,
    uses: u32,
    placed: usize,
    rack_len: usize,
    out_bonus: i32,
) -> error::Returns<()> {
    if let movegen::Play::Place {
        down,
        lane,
        idx,
        score,
        ..
    } = play
    {
        let plays_out = placed == rack_len;
        let valuation = if plays_out {
            score.raw() + out_bonus
        } else {
            score.raw()
        };
        let found = u32::try_from(list.len())?;
        ordered.push(order_key(valuation, *down, *lane, *idx, found));
        list.push(Candidate {
            play: play.clone(),
            uses,
            index: NO_PLAY,
            valuation: equity::Equity::new(valuation),
            plays_out,
            placed: placed as u8,
        });
    }
    Ok(())
}

// a ply's moves on the lanes only the move two plies up changed, found by the
// replies so far to one node's list (of, that list's serial): every reply that
// leaves such a lane alone finds the same moves there, the mover's rack being
// the same, so later ones copy them
#[derive(Default)]
struct Siblings {
    of: u64,
    rows: u128,
    cols: u128,
    moves: Vec<(movegen::Play, u8)>, // each with the tiles it places
}

// the plays out a ply keeps of the opponent's (OutReplies)
const OUT_SLOTS: usize = 4;

// a play out by the opponent of a ply's mover, legal on that ply's position:
// its score, its zone there (zone::footprint), and where it lies, to tell it
// from another
#[derive(Clone)]
struct Out {
    score: equity::Equity,
    zone: zone::Squares,
    down: bool,
    lane: i8,
    idx: i8,
}

// a node's plays out by the opponent, highest score first, found in its
// children's lists: of, its list's serial; floor, the lists generated when its
// last child was entered, so that the child's own list is told from an older
// one. A play out its move leaves alone (no square of its zone filled) is
// still the opponent's, at the same score, so the move is worth at most its
// score minus that play's score minus twice the rack the mover keeps
struct OutReplies {
    of: u64,
    floor: u64,
    len: usize,
    slots: [Out; OUT_SLOTS],
}

impl Default for OutReplies {
    fn default() -> Self {
        Self {
            of: 0,
            floor: u64::MAX,
            len: 0,
            slots: [const {
                Out {
                    score: equity::Equity::new(0),
                    zone: zone::Squares::NONE,
                    down: false,
                    lane: 0,
                    idx: 0,
                }
            }; OUT_SLOTS],
        }
    }
}

// 128-bit FNV-1a's offset basis and prime:
// http://www.isthe.com/chongo/tech/comp/fnv/index.html
const FNV128_BASIS: u128 = 0x6c62272e07bb014262b821756295c58d;
const FNV128_PRIME: u128 = (1 << 88) + 0x13b;

// a lane's key, its rack aside: whether the board is empty, the lane, each
// square's tile, or for an empty one the tiles beside it across the lane; so
// two lanes with one key take the same moves from the same rack. By 128-bit
// FNV-1a
#[inline(always)]
fn lane_key(
    board_tiles: &[u8],
    dim: &matrix::Dim,
    board_empty: bool,
    down: bool,
    lane: i8,
) -> u128 {
    let mut key = FNV128_BASIS;
    lane_bytes(board_tiles, dim, board_empty, down, lane, |byte| {
        key = (key ^ u128::from(byte)).wrapping_mul(FNV128_PRIME)
    });
    key
}

// the bytes a lane's key hashes (lane_key), each given to mix in turn; none of
// a lane's tiles is 0xff, so two lanes that differ in what the key holds never
// give the same bytes
#[inline(always)]
fn lane_bytes(
    board_tiles: &[u8],
    dim: &matrix::Dim,
    board_empty: bool,
    down: bool,
    lane: i8,
    mut mix: impl FnMut(u8),
) {
    mix(u8::from(board_empty));
    mix(u8::from(down));
    mix(lane as u8);
    let strider = dim.lane(down, lane);
    for i in 0..strider.len() {
        let tile = board_tiles[strider.at_in_lane(i)];
        mix(tile);
        if tile == 0 {
            let across = dim.lane(!down, i);
            for step in [-1i8, 1] {
                let mut at = lane + step;
                while at >= 0 && at < across.len() && board_tiles[across.at_in_lane(at)] != 0 {
                    mix(board_tiles[across.at_in_lane(at)]);
                    at += step;
                }
                mix(0xff);
            }
        }
    }
}

// a placement's tiles, or a rack's, in a pool's places (LanePool::places): a
// count each in four bits, NIBBLE_MOST at most
type Tiles = u64;

// the most a nibble counts below its top bit, which fits lifts
const NIBBLE_MOST: usize = 7;

// whether a rack's tiles hold need's: with each of the rack's counts lifted by
// eight, need's taken away leaves at least eight in each where the rack has
// enough, borrowing from no other count
#[inline(always)]
fn fits(held: Tiles, need: Tiles) -> bool {
    const LIFT: Tiles = Tiles::MAX / 15 * 8;
    ((held | LIFT) - need) & LIFT == LIFT
}

// the lane keys a pool's doorkeeper holds (LanePool::sighted)
const SIGHTED: usize = 1 << 16;

// a lane slot's list while its key is not known, and a key table's empty slot
const NO_LIST: u32 = u32::MAX;

// 128-bit keys, each a hash, to a u32 each other than NO_LIST: an open table
// whose slots are found by a multiplicative hash of the key's halves, then one
// after another, kept under half full by doubling
#[derive(Default)]
struct KeyTable {
    keys: Vec<u128>,
    values: Vec<u32>, // NO_LIST in an empty slot
    held: usize,
}

impl KeyTable {
    #[inline(always)]
    fn first(&self, key: u128) -> usize {
        let mixed = (key as u64 ^ (key >> 64) as u64).wrapping_mul(SPLITMIX64_GAMMA);
        (mixed >> (64 - self.keys.len().trailing_zeros())) as usize
    }

    #[inline(always)]
    fn get(&self, key: u128) -> Option<u32> {
        if self.keys.is_empty() {
            return None;
        }
        let mask = self.keys.len() - 1;
        let mut at = self.first(key);
        loop {
            let value = self.values[at];
            if value == NO_LIST {
                return None;
            }
            if self.keys[at] == key {
                return Some(value);
            }
            at = (at + 1) & mask;
        }
    }

    #[inline(always)]
    fn insert(&mut self, key: u128, value: u32) -> bool {
        if 2 * (self.held + 1) > self.keys.len() && !self.grow() {
            return false;
        }
        let mask = self.keys.len() - 1;
        let mut at = self.first(key);
        while self.values[at] != NO_LIST && self.keys[at] != key {
            at = (at + 1) & mask;
        }
        self.held += usize::from(self.values[at] == NO_LIST);
        self.keys[at] = key;
        self.values[at] = value;
        true
    }

    fn grow(&mut self) -> bool {
        let size = (2 * self.keys.len()).max(1 << 10);
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        if keys.try_reserve_exact(size).is_err() || values.try_reserve_exact(size).is_err() {
            return false;
        }
        keys.resize(size, 0);
        values.resize(size, NO_LIST);
        let keys = std::mem::replace(&mut self.keys, keys);
        let values = std::mem::replace(&mut self.values, values);
        self.held = 0;
        for (key, value) in keys.into_iter().zip(values) {
            if value != NO_LIST {
                self.insert(key, value);
            }
        }
        true
    }

    // the bytes it holds
    #[inline(always)]
    fn bytes(&self) -> usize {
        self.keys.capacity() * std::mem::size_of::<u128>()
            + self.values.capacity() * std::mem::size_of::<u32>()
    }

    // every slot made empty in place (a slot reads as empty by its value)
    #[inline]
    fn clear(&mut self) {
        self.values.fill(NO_LIST);
        self.held = 0;
    }
}

// whether every tile of a sorted rack is in a sorted pool, as many times
#[inline(always)]
fn within(rack: &[u8], pool: &[u8]) -> bool {
    let mut at = 0;
    rack.iter().all(|&tile| {
        while at < pool.len() && pool[at] < tile {
            at += 1;
        }
        let found = at < pool.len() && pool[at] == tile;
        at += 1;
        found
    })
}

#[inline(always)]
fn move_key_head(score: i32, len: usize, idx: i8, lane: i8, down: bool) -> u64 {
    (u64::from(score.cast_unsigned()) << u32::BITS)
        | ((len as u64) << (3 * u8::BITS))
        | (u64::from(idx.cast_unsigned()) << (2 * u8::BITS))
        | (u64::from(lane.cast_unsigned()) << u8::BITS)
        | u64::from(down)
}

// a move hashed into a list's key, eight bytes of it at a time, by FNV-1a's
// step on 128 bits (as lane_key)
#[inline(always)]
fn mix_move(key: u128, play: &movegen::Play) -> u128 {
    let movegen::Play::Place {
        down,
        lane,
        idx,
        word,
        score,
    } = play
    else {
        return key;
    };
    let mix = |key: u128, part: u64| (key ^ u128::from(part)).wrapping_mul(FNV128_PRIME);
    let head = move_key_head(score.raw(), word.len(), *idx, *lane, *down);
    word.chunks(8).fold(mix(key, head), |key, chunk| {
        let mut bytes = [0u8; 8];
        bytes[..chunk.len()].copy_from_slice(chunk);
        mix(key, u64::from_le_bytes(bytes))
    })
}

// the tiles a search with tiles in the bag deals from (its LanePool's pool):
// every one off the board at its root, sorted, the mover's among them (also
// sorted); and the bytes each of its pools may hold
#[derive(Clone, Default, PartialEq)]
struct Deal {
    pool: Vec<u8>,
    mover: Vec<u8>,
    budget: usize,
}

// the share of the memory limit a search's lane pools may hold, one over this,
// split alike among its threads
const POOL_SHARE: usize = 8;

// why a lane pool has no room for a walk's lists (LanePool::room_for): none
// past its budget or what its ids number (full), or none the memory limit
// leaves
#[derive(PartialEq)]
enum PoolRoom {
    Full,
    NoMemory,
}

// the pool's version of a lane's moves, for a search with tiles in the bag:
// made with the pool from the lane's tiles with its cross sets alone, every
// tile off the board at the search's root, placing no more tiles than a rack
// holds; so they hold for every endgame inside it, both players sharing them.
// A lane key met twice has its moves as a list of ids into one table, each
// move kept once, grouped by the tiles they place; a list made again is kept
// once. A rack takes each group its tiles hold. The slots (the rows', then the
// columns') hold the position searched's keys with their lists; a move placed
// makes its zone's stale, taking it back puts them back. Past its budget,
// every list is let go. Public only as the default arm's (ArmPool::Lanes), all
// of it private
pub struct LanePool {
    deal: Deal,                      // its pool, none outside such a search
    places: [u8; 256],               // each tile's nibble; 0xff off the pool
    moves: Vec<(movegen::Play, u8)>, // kept moves, with the tiles each places
    known: Vec<KeyTable>,            // each slot's moves' ids, by their hashes
    keys: KeyTable,                  // each lane key's list
    contents: KeyTable,              // each list, by its moves' hashes
    lists: Vec<[u32; 3]>,            // each list's groups and first entry
    needs: Vec<Tiles>,               // each group's tiles
    ends: Vec<u32>,                  // the place past each group's last entry
    entries: Vec<u32>,               // the groups' moves' ids
    slot_keys: Vec<u128>,
    slot_lists: Vec<u32>,         // NO_LIST where the key is not known
    undo: Vec<(u16, u128, u32)>,  // stale slots as they were
    marks: Vec<u32>,              // each placed move's start in undo
    fresh: Vec<u16>,              // a generation's slots with no list yet
    by_slot: Vec<u32>,            // a walk's moves, slot by slot
    starts: Vec<u32>,             // where each slot's moves end in by_slot
    hashes: Vec<u128>,            // a slot's moves' hashes, as walked
    sorting: Vec<(Tiles, u32)>,   // a new list's moves by their tiles
    scans: Vec<(u32, Tiles)>,     // each slot's list and rack last fetched
    ranges: Vec<Vec<(u32, u32)>>, // and the entries that fetch took
    seen: Vec<u64>,               // lane keys walked once, a tag each
    #[cfg(debug_assertions)]
    lanes: fash::MyHashMap<u128, std::ops::Range<usize>>, // in first_lanes
    #[cfg(debug_assertions)]
    first_lanes: Vec<u8>, // each key's lane as first met
}

impl Default for LanePool {
    fn default() -> Self {
        Self::new()
    }
}

impl LanePool {
    fn new() -> Self {
        Self {
            deal: Deal::default(),
            places: [0xff; 256],
            moves: Vec::new(),
            known: Vec::new(),
            keys: KeyTable::default(),
            contents: KeyTable::default(),
            lists: Vec::new(),
            needs: Vec::new(),
            ends: Vec::new(),
            entries: Vec::new(),
            slot_keys: Vec::new(),
            slot_lists: Vec::new(),
            undo: Vec::new(),
            marks: Vec::new(),
            fresh: Vec::new(),
            by_slot: Vec::new(),
            starts: Vec::new(),
            hashes: Vec::new(),
            sorting: Vec::new(),
            scans: Vec::new(),
            ranges: Vec::new(),
            seen: Vec::new(),
            #[cfg(debug_assertions)]
            lanes: fash::MyHashMap::default(),
            #[cfg(debug_assertions)]
            first_lanes: Vec::new(),
        }
    }

    // as new makes it, for another search, its lists' buffers kept: no deal
    // (the next one adopted lets every list go) and no lane key seen
    fn renew(&mut self) {
        self.deal.pool.clear();
        self.deal.mover.clear();
        self.deal.budget = 0;
        self.seen.fill(0);
    }

    // whether a lane key no list has was walked before: a key's first walk is
    // the rack's and its second the pool's, so a lane met once makes no list
    #[inline(always)]
    fn sighted(&mut self, key: u128) -> bool {
        debug_assert_eq!(self.seen.len(), SIGHTED);
        let mixed = (key as u64).wrapping_mul(SPLITMIX64_GAMMA);
        let at = (mixed >> (64 - SIGHTED.trailing_zeros())) as usize;
        let tag = (key >> 64) as u64 | 1;
        if self.seen[at] == tag {
            true
        } else {
            self.seen[at] = tag;
            false
        }
    }

    #[inline(always)]
    fn sees_within(&mut self, memory_limit: Option<MemoryLimit>) -> bool {
        !self.seen.is_empty() || self.see_within(memory_limit)
    }

    #[cold]
    fn see_within(&mut self, memory_limit: Option<MemoryLimit>) -> bool {
        let bytes = SIGHTED * std::mem::size_of::<u64>();
        let Some(_room) = reserve_in(memory_limit.as_ref(), bytes) else {
            return false;
        };
        let mut seen = Vec::new();
        if seen.try_reserve_exact(SIGHTED).is_err() {
            return false;
        }
        seen.resize(SIGHTED, 0);
        self.seen = seen;
        true
    }

    // the bytes its lists hold
    fn bytes(&self) -> usize {
        fn of<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        of(&self.moves)
            + (self.known.iter()).map(KeyTable::bytes).sum::<usize>()
            + self.keys.bytes()
            + self.contents.bytes()
            + of(&self.lists)
            + of(&self.needs)
            + of(&self.ends)
            + of(&self.entries)
    }

    // every list and move let go, the pool kept, each slot stale; with keep,
    // the lists' buffers emptied in place for the lists made again while they
    // fit the pool's budget, else freed
    fn let_go(&mut self, keep: bool) {
        if keep && self.bytes() <= self.deal.budget {
            self.moves.clear();
            self.known.iter_mut().for_each(KeyTable::clear);
            self.keys.clear();
            self.contents.clear();
            self.lists.clear();
            self.needs.clear();
            self.ends.clear();
            self.entries.clear();
        } else {
            self.moves = Vec::new();
            self.known = Vec::new();
            self.keys = KeyTable::default();
            self.contents = KeyTable::default();
            self.lists = Vec::new();
            self.needs = Vec::new();
            self.ends = Vec::new();
            self.entries = Vec::new();
        }
        self.slot_lists.fill(NO_LIST);
        self.scans.fill((NO_LIST, 0));
        for undone in self.undo.iter_mut() {
            undone.2 = NO_LIST;
        }
    }

    #[inline(always)]
    fn room_for(
        &self,
        memory_limit: Option<MemoryLimit>,
        plays: &[movegen::ValuedMove],
        (lanes, longest): (usize, usize),
    ) -> Result<Reserved, PoolRoom> {
        let moves = plays.len();
        let below = |len: usize, more: usize| len + more < NO_LIST as usize;
        if !(below(self.moves.len(), moves)
            && below(self.ends.len(), moves)
            && below(self.entries.len(), moves)
            && below(self.lists.len(), lanes))
        {
            return Err(PoolRoom::Full);
        }
        let Some(limit) = memory_limit else {
            return Ok(Reserved::NONE);
        };
        let table = |table: &KeyTable, more: usize| {
            if 2 * (table.held + more) > table.keys.len() {
                3 * table.bytes().max(1 << 14)
            } else {
                0
            }
        };
        let known: usize = (self.fresh.iter())
            .map(|&slot| match self.known.get(slot as usize) {
                Some(known) => table(known, moves),
                None => table(&KeyTable::default(), moves),
            })
            .sum();
        let needed = growth(&self.moves, moves)
            + growth(&self.needs, moves)
            + growth(&self.ends, moves)
            + growth(&self.entries, moves)
            + growth(&self.lists, lanes)
            + table(&self.keys, lanes)
            + table(&self.contents, lanes)
            + known;
        let slots = self.slot_lists.len();
        let scratch = growth(&self.by_slot, moves)
            + growth(&self.hashes, moves)
            + growth(&self.sorting, moves)
            + growth(&self.known, slots)
            + growth(&self.starts, slots + 1);
        let tiles = if bites::Bites::heap_bytes(longest) == 0 {
            0
        } else {
            (plays.iter())
                .map(|valued| play_bytes(&valued.play))
                .sum::<usize>()
        };
        let Some(room) = limit.reserve(needed + scratch + tiles) else {
            return Err(PoolRoom::NoMemory);
        };
        if self.bytes() + needed > self.deal.budget {
            Err(PoolRoom::Full)
        } else {
            Ok(room)
        }
    }

    // the deal of a search, its racks holding at most most tiles; no pool when
    // it holds more kinds than Tiles has nibbles, or a rack more tiles than a
    // nibble counts. A deal of another search lets every list go, their
    // buffers emptied in place when its budget is unbounded (no memory limit)
    fn adopt_deal(&mut self, deal: &Deal, most: usize) {
        if self.deal != *deal {
            let Deal {
                pool,
                mover,
                budget,
            } = deal;
            for (own, given) in [(&mut self.deal.pool, pool), (&mut self.deal.mover, mover)] {
                own.clear();
                own.reserve_exact(given.len());
                own.extend_from_slice(given);
            }
            self.deal.budget = *budget;
            self.places = [0xff; 256];
            let mut kinds = 0u32;
            for &tile in &deal.pool {
                let place = &mut self.places[tile as usize];
                if *place == 0xff {
                    *place = kinds as u8;
                    kinds += 1;
                }
            }
            if kinds > Tiles::BITS / 4 || most > NIBBLE_MOST || deal.mover.len() > most {
                self.deal.pool.clear();
            }
            self.let_go(deal.budget == usize::MAX);
        }
    }

    // a rack's tiles, each of them in the pool
    #[inline(always)]
    fn held_by(&self, rack: &[u8]) -> Tiles {
        (rack.iter())
            .map(|&tile| 1 << (4 * u32::from(self.places[tile as usize])))
            .sum()
    }

    // every slot stale, the position searched set afresh
    #[inline(always)]
    fn reset_slots(&mut self, slots: usize) {
        self.slot_keys.resize(slots, 0);
        self.slot_lists.clear();
        self.slot_lists.resize(slots, NO_LIST);
        self.scans.resize(slots, (NO_LIST, 0));
        self.ranges.resize_with(slots, Vec::new);
        self.undo.clear();
        self.marks.clear();
    }

    // a move about to be placed: its zone's slots kept, then made stale
    #[inline(always)]
    fn stale(&mut self, rows: u128, cols: u128, num_rows: usize) {
        self.marks.push(self.undo.len() as u32);
        for (mut lanes, base) in [(rows, 0), (cols, num_rows)] {
            while lanes != 0 {
                let slot = base + lanes.trailing_zeros() as usize;
                lanes &= lanes - 1;
                self.undo
                    .push((slot as u16, self.slot_keys[slot], self.slot_lists[slot]));
                self.slot_lists[slot] = NO_LIST;
            }
        }
    }

    // a move taken back: its zone's slots as they were
    #[inline(always)]
    fn unstale(&mut self) {
        let Some(mark) = self.marks.pop() else {
            return;
        };
        for &(slot, key, list) in &self.undo[mark as usize..] {
            self.slot_keys[slot as usize] = key;
            self.slot_lists[slot as usize] = list;
        }
        self.undo.truncate(mark as usize);
    }

    // a walk's moves on the fresh slots made their lists, then keyed: a slot's
    // moves as walked found by their hashes among the lists made before, else
    // grouped by the tiles they place, each move found in the table, else put
    // in it; false, every list let go, where the memory limit has no room for
    // them. A pool full keeps the lists' buffers for those made again; the
    // memory limit or the allocator refusing them, they are freed
    fn record(
        &mut self,
        plays: &[movegen::ValuedMove],
        memory_limit: Option<MemoryLimit>,
        num_rows: usize,
    ) -> bool {
        let longest = num_rows.max(self.slot_lists.len().saturating_sub(num_rows));
        let room = self.room_for(memory_limit, plays, (self.fresh.len(), longest));
        if room.is_ok() && self.record_lists(plays, num_rows) {
            return true;
        }
        self.let_go(room.err() == Some(PoolRoom::Full));
        false
    }

    fn record_lists(&mut self, plays: &[movegen::ValuedMove], num_rows: usize) -> bool {
        let Self {
            places,
            moves,
            known,
            keys,
            contents,
            lists,
            needs,
            ends,
            entries,
            slot_keys,
            slot_lists,
            fresh,
            by_slot,
            starts,
            hashes,
            sorting,
            ..
        } = self;
        by_slot.clear();
        hashes.clear();
        sorting.clear();
        if moves.try_reserve(plays.len()).is_err()
            || needs.try_reserve(plays.len()).is_err()
            || ends.try_reserve(plays.len()).is_err()
            || entries.try_reserve(plays.len()).is_err()
            || lists.try_reserve(fresh.len()).is_err()
            || by_slot.try_reserve(plays.len()).is_err()
            || hashes.try_reserve(plays.len()).is_err()
            || sorting.try_reserve(plays.len()).is_err()
        {
            return false;
        }
        known.resize_with(slot_lists.len(), KeyTable::default);
        let slot_of = |play: &movegen::Play| match play {
            movegen::Play::Place { down, lane, .. } => {
                Some(if *down { num_rows } else { 0 } + *lane as usize)
            }
            movegen::Play::Exchange { .. } => None,
        };
        // the moves slot by slot, each slot's as walked: counted, then each
        // put before the next one of its slot, last first
        starts.clear();
        starts.resize(slot_lists.len() + 1, 0);
        for valued in plays.iter() {
            if let Some(slot) = slot_of(&valued.play) {
                starts[slot + 1] += 1;
            }
        }
        for slot in 0..slot_lists.len() {
            starts[slot + 1] += starts[slot];
        }
        let placing = starts[slot_lists.len()] as usize;
        by_slot.clear();
        by_slot.resize(placing, 0);
        for (i, valued) in plays.iter().enumerate().rev() {
            if let Some(slot) = slot_of(&valued.play) {
                starts[slot + 1] -= 1;
                by_slot[starts[slot + 1] as usize] = i as u32;
            }
        }
        for &slot in fresh.iter() {
            let slot = slot as usize;
            let begin = starts[slot + 1] as usize;
            let end = starts.get(slot + 2).map_or(placing, |&end| end as usize);
            hashes.clear();
            let mut key = FNV128_BASIS;
            for &i in &by_slot[begin..end] {
                let hash = mix_move(FNV128_BASIS, &plays[i as usize].play);
                hashes.push(hash);
                key = (key ^ hash).wrapping_mul(FNV128_PRIME);
            }
            let list = match contents.get(key) {
                Some(list) => list,
                None => {
                    sorting.clear();
                    for (k, &i) in by_slot[begin..end].iter().enumerate() {
                        if let movegen::Play::Place { word, .. } = &plays[i as usize].play {
                            let need: Tiles = (word.iter())
                                .filter(|&&tile| tile != 0)
                                .map(|&tile| 1 << (4 * u32::from(places[held_tile(tile) as usize])))
                                .sum();
                            sorting.push((need, k as u32));
                        }
                    }
                    sorting.sort_unstable();
                    let (first_group, first_entry) = (needs.len(), entries.len());
                    for &(need, k) in sorting.iter() {
                        if needs.len() == first_group || needs[needs.len() - 1] != need {
                            if needs.len() > first_group {
                                ends.push(entries.len() as u32);
                            }
                            needs.push(need);
                        }
                        let hash = hashes[k as usize];
                        let id = match known[slot].get(hash) {
                            Some(id) => id,
                            None => {
                                let id = moves.len() as u32;
                                let play = &plays[by_slot[begin + k as usize] as usize].play;
                                let placed = match play {
                                    movegen::Play::Place { word, .. } => {
                                        word.iter().filter(|&&tile| tile != 0).count()
                                    }
                                    movegen::Play::Exchange { .. } => 0,
                                };
                                moves.push((play.clone(), placed as u8));
                                if !known[slot].insert(hash, id) {
                                    return false;
                                }
                                id
                            }
                        };
                        entries.push(id);
                    }
                    if needs.len() > first_group {
                        ends.push(entries.len() as u32);
                    }
                    let list = lists.len() as u32;
                    lists.push([first_group as u32, needs.len() as u32, first_entry as u32]);
                    if !contents.insert(key, list) {
                        return false;
                    }
                    list
                }
            };
            if !keys.insert(slot_keys[slot], list) {
                return false;
            }
            slot_lists[slot] = list;
        }
        true
    }
}

// the sorted rack's slots a placement plays, as bits: of each tile's slots,
// the first ones, or with last the last ones. Two moves, one by first slots
// and one by last, fit the rack together when their bits do not overlap
#[inline(always)]
fn rack_places(rack: &[u8], word: &[u8], last: bool) -> u32 {
    let mut places = 0u32;
    for &tile in word.iter().filter(|&&t| t != 0) {
        let held = held_tile(tile);
        let first = rack.partition_point(|&t| t < held) as u32;
        let end = rack.partition_point(|&t| t <= held) as u32;
        let taken = (u64::from(places) & ((1u64 << (end - first)) - 1) << first).count_ones();
        places |= 1 << if last { end - 1 - taken } else { first + taken };
    }
    places
}

// each tile's slots in a sorted rack, as rack_places finds them by binary
// search: its first, and the one past its last (a tile the rack lacks has the
// slot it would go in for both), found once for every move of a rack
struct RackSlots {
    first: [u8; 128],
    end: [u8; 128],
}

impl RackSlots {
    #[inline(always)]
    fn of(rack: &[u8]) -> Self {
        let (mut first, mut end) = ([0u8; 128], [0u8; 128]);
        let mut at = 0;
        for tile in 0..128u8 {
            first[tile as usize] = at as u8;
            while at < rack.len() && rack[at] <= tile {
                at += 1;
            }
            end[tile as usize] = at as u8;
        }
        Self { first, end }
    }

    // rack_places of the rack these slots are of
    #[inline(always)]
    fn places(&self, word: &[u8], last: bool) -> u32 {
        let mut places = 0u32;
        for &tile in word.iter().filter(|&&t| t != 0) {
            let held = held_tile(tile) as usize;
            let (first, end) = (u32::from(self.first[held]), u32::from(self.end[held]));
            let taken = (u64::from(places) & ((1u64 << (end - first)) - 1) << first).count_ones();
            places |= 1 << if last { end - 1 - taken } else { first + taken };
        }
        places
    }
}

// a move's sort key: valuation (best first), then direction, lane, and first
// square as movegen::cmp_play has them, then the move's place in the list
#[inline(always)]
fn order_key(valuation: i32, down: bool, lane: i8, idx: i8, found: u32) -> u128 {
    let by_valuation = !(valuation.cast_unsigned() ^ (1 << (i32::BITS - 1)));
    (u128::from(by_valuation) << u64::BITS)
        | (u128::from(down) << (u32::BITS + 2 * u8::BITS))
        | (u128::from(lane.cast_unsigned()) << (u32::BITS + u8::BITS))
        | (u128::from(idx.cast_unsigned()) << u32::BITS)
        | u128::from(found)
}

#[inline(always)]
fn ordered_play_index(key: u128) -> usize {
    (key & u128::from(u32::MAX)) as usize
}

// sort ordered (a key for each move of list, from order_key; list stays as
// found) by valuation, ties broken by the plays, so the order does not depend
// on how the moves were found. Each move's index becomes its place, counted
// from first_place (ordered may be a tail); the table's move goes first
#[inline(always)]
fn order(list: &mut [Candidate], ordered: &mut [u128], first_place: usize, table_play: u16) {
    ordered.sort_unstable();
    let mut start = 0;
    while start < ordered.len() {
        let end = start
            + ordered[start..]
                .iter()
                .take_while(|&&key| key >> 32 == ordered[start] >> 32)
                .count();
        if end - start > 1 {
            ordered[start..end].sort_unstable_by(|&a, &b| {
                movegen::cmp_play(
                    &list[ordered_play_index(a)].play,
                    &list[ordered_play_index(b)].play,
                )
            });
        }
        start = end;
    }
    for (place, &key) in (first_place..).zip(ordered.iter()) {
        list[ordered_play_index(key)].index = if place < PASS_PLAY as usize {
            place as u16
        } else {
            NO_PLAY
        };
    }
    if table_play < PASS_PLAY && (table_play as usize) < ordered.len() {
        ordered[..=table_play as usize].rotate_right(1);
    }
}

// bring only the first move in order to the front of ordered, with index 0,
// the rest left unsorted (most nodes cut off at their first move); ties as in
// order
#[inline(always)]
fn order_first(list: &mut [Candidate], ordered: &mut [u128]) {
    let Some(mut first) = (0..ordered.len()).min_by_key(|&i| ordered[i]) else {
        return;
    };
    for i in 0..ordered.len() {
        if ordered[i] >> 32 == ordered[first] >> 32
            && movegen::cmp_play(
                &list[ordered_play_index(ordered[i])].play,
                &list[ordered_play_index(ordered[first])].play,
            )
            .is_lt()
        {
            first = i;
        }
    }
    ordered.swap(0, first);
    list[ordered_play_index(ordered[0])].index = 0;
}

#[inline(always)]
fn player_of<'s, const TWO_PLAYERS: bool, T>(two: &'s [T; 2], any: &'s [T], player: u8) -> &'s T {
    if TWO_PLAYERS {
        &two[player as usize]
    } else {
        &any[player as usize]
    }
}

#[inline(always)]
fn player_of_mut<'s, const TWO_PLAYERS: bool, T>(
    two: &'s mut [T; 2],
    any: &'s mut [T],
    player: u8,
) -> &'s mut T {
    if TWO_PLAYERS {
        &mut two[player as usize]
    } else {
        &mut any[player as usize]
    }
}

#[inline(always)]
fn players_of<'s, const TWO_PLAYERS: bool, T>(two: &'s [T; 2], any: &'s [T]) -> &'s [T] {
    if TWO_PLAYERS { two } else { any }
}

#[inline(always)]
fn out_bonus<const TWO_PLAYERS: bool>(two: &[i32; 2], any: &[i32], player_idx: u8) -> i32 {
    if TWO_PLAYERS {
        2 * two[player_idx as usize ^ 1]
    } else {
        any.iter().sum::<i32>() - any[player_idx as usize]
    }
}

// a move a debug build's pool check notes: down, lane, idx, score, and where
// its word lies in the check's words
#[cfg(debug_assertions)]
type Noted = (bool, i8, i8, equity::Equity, usize, usize);

// a debug build's check that a pooled list holds the rack's own moves
// (generate): the moves taken from the pool, the moves walked with the rack,
// and their words, kept from one list to the next
#[cfg(debug_assertions)]
struct PoolCheck {
    from_pool: Vec<Noted>,
    walked: Vec<Noted>,
    words: Vec<u8>,
}

#[cfg(debug_assertions)]
impl PoolCheck {
    fn new() -> Self {
        Self {
            from_pool: Vec::new(),
            walked: Vec::new(),
            words: Vec::new(),
        }
    }

    // play in moves, its word in words, if it places tiles
    #[inline(always)]
    fn note(moves: &mut Vec<Noted>, words: &mut Vec<u8>, play: &movegen::Play) {
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = play
        {
            let start = words.len();
            words.extend_from_slice(word);
            moves.push((*down, *lane, *idx, *score, start, words.len()));
        }
    }
}

// the lane pool, its walker, and the deal it is given next, as the default
// arm's buffer holds them (ArmPool)
pub struct PoolParts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool> {
    lanes: LanePool,
    walker: Option<(u32, movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>)>,
    next_deal: Deal, // where pool_lanes writes a search's deal, reused
}

impl<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool> Default
    for PoolParts<G, JUMPS, ANY_SIDE>
{
    fn default() -> Self {
        Self {
            lanes: LanePool::new(),
            walker: None,
            next_deal: Deal::default(),
        }
    }
}

// an arm of the solver, by whether it is lean (as EndgameSolver is)
pub struct Arm<const LEAN: bool>;

// what an arm's solvers hold of the lane pool, chosen when they are compiled:
// the default arm the pool's parts, the lean arm, which pools nothing, none
// (zero-sized), so that a build that runs only that arm (the wasm) holds none
// of their code. Each function hands the pool to the default arm alone.
pub trait ArmPool {
    type Lanes: Default + Send; // a search's pool, kept between its solves
    type Parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>: Default + Send;

    fn lanes(lanes: &mut Self::Lanes) -> Option<&mut LanePool>;

    fn parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        parts: &mut Self::Parts<G, JUMPS, ANY_SIDE>,
    ) -> Option<&mut PoolParts<G, JUMPS, ANY_SIDE>>;

    // the pool in parts swapped with lanes, kept outside the buffer
    fn swap_lanes<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        parts: &mut Self::Parts<G, JUMPS, ANY_SIDE>,
        lanes: &mut Self::Lanes,
    );
}

impl ArmPool for Arm<false> {
    type Lanes = LanePool;
    type Parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool> =
        PoolParts<G, JUMPS, ANY_SIDE>;

    #[inline(always)]
    fn lanes(lanes: &mut LanePool) -> Option<&mut LanePool> {
        Some(lanes)
    }

    #[inline(always)]
    fn parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        parts: &mut PoolParts<G, JUMPS, ANY_SIDE>,
    ) -> Option<&mut PoolParts<G, JUMPS, ANY_SIDE>> {
        Some(parts)
    }

    #[inline(always)]
    fn swap_lanes<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        parts: &mut PoolParts<G, JUMPS, ANY_SIDE>,
        lanes: &mut LanePool,
    ) {
        std::mem::swap(&mut parts.lanes, lanes);
    }
}

impl ArmPool for Arm<true> {
    type Lanes = ();
    type Parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool> = ();

    #[inline(always)]
    fn lanes(_: &mut ()) -> Option<&mut LanePool> {
        None
    }

    #[inline(always)]
    fn parts<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        _: &mut (),
    ) -> Option<&mut PoolParts<G, JUMPS, ANY_SIDE>> {
        None
    }

    #[inline(always)]
    fn swap_lanes<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool>(
        _: &mut (),
        _: &mut (),
    ) {
    }
}

// the lane pool's parts a buffer of the arm holds (ArmPool)
type PartsOf<const LEAN: bool, G, const JUMPS: bool, const ANY_SIDE: bool> =
    <Arm<LEAN> as ArmPool>::Parts<G, JUMPS, ANY_SIDE>;

// a search's lane pool, kept between its solves, as the arm holds it
type LanesOf<const LEAN: bool> = <Arm<LEAN> as ArmPool>::Lanes;

// WorkBuffer contains reusable allocations.
// WorkBuffer can only be reused for the same game_config and kwg.
// (Refer to note at KurniaMoveGenerator.)
// The EndgameSolver holding it enforces this.
struct WorkBuffer<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool, const LEAN: bool>
where
    Arm<LEAN>: ArmPool,
{
    clock: Option<Clock>,             // the clock solves read, std's if none
    t0: Option<Started>,              // the solve's start, for its time limit
    dur_movegen: std::time::Duration, // timed only for a progress listener
    movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    run_letter_bits: Option<std::sync::Arc<[u64]>>,
    board_tiles: Vec<u8>,  // the position searched, made and unmade in place
    racks: [Vec<u8>; 2],   // its racks, each sorted
    rack_scores: [i32; 2], // what its racks' tiles score
    player_racks: Vec<Vec<u8>>,
    player_scores: Vec<i32>,
    gains: Vec<i32>,
    root_player: u8,
    key: u64,                      // its board's and racks' keys
    lists: Vec<Vec<Candidate>>,    // moves generated at each ply from the root
    orders: Vec<Vec<u128>>,        // each ply's sort keys (order_key)
    zones: Vec<(u128, u128)>,      // rows and columns a ply's move can change
    spent: Vec<u32>,               // rack places (last slots) of a ply's move
    keeps: Vec<bool>,              // whether each ply's list has rack places
    generated: u64,                // the lists generated, each list's serial
    serials: Vec<u64>,             // the serial of each ply's list
    siblings: Vec<Siblings>,       // a ply's moves its parent's replies share
    singles: Vec<(u64, Vec<u32>)>, // serial and one-tile moves of a ply's list
    outs: Vec<OutReplies>,         // each ply's plays out by the opponent
    out_skips: u64,                // moves OutReplies skipped, over all solves
    out_checks: u32,               // skips a debug build checked by a solve
    pool: PartsOf<LEAN, G, JUMPS, ANY_SIDE>,
    #[cfg(test)]
    copied: usize, // the lanes copied from an earlier reply's list
    #[cfg(debug_assertions)]
    pool_check: PoolCheck,
    table: Table,
    spare_table: Option<Box<Table>>, // the box of the table last given back
    can_grow: bool,                  // the table may still grow this solve
    max_depth: i8,                   // this pass's depth, for progress
    finished: i8,                    // the deepest pass this solve finished
    time_limit: Option<std::time::Duration>,
    state_limit: Option<usize>,
    memory_limit: Option<MemoryLimit>,
    stop_limit: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    held_kept: usize,   // the bytes a generated play holds beyond its list
    check_limits: bool, // from the second pass on, when a limit is set
    nodes: u64,         // this pass's nodes, to space the looks at the clock
    searched: u64,      // this solve's nodes, for progress
    cut_short: bool,    // a limit stopped this pass
    movegen_cut: bool,
    memory_cut: bool,    // the memory limit, and no other, stopped this solve
    in_bag: Option<u64>, // with a tile in the bag: endgames so far
    in_bag_moves: Option<(usize, usize)>, // root moves valued so far, of all
    at_root: bool,       // the next node searched is the root of a pass
    pass_best: u16,      // the root's best move in the last finished search
    root_best: u16,      // the root's best move in the deepest finished pass
    proven: Option<(u16, equity::Equity)>, // a move proved to beat the first
    answer: Option<(u16, equity::Equity)>, // a stopped solve's move and value
    frames: Vec<Frame>,  // the search's stack, root first
    pending: Option<(Enter, bool)>, // the node a limit stopped at, root or not
    resumable: bool,     // a limit stops a pass without unwinding it
    stopped: Option<(u64, u8, i8, equity::Equity, equity::Equity)>,
    resumed: u64,            // passes resumed from an earlier step
    line: Option<Box<Line>>, // the line collect_pv read last
    refutations: Vec<Option<RefutingPlacement>>,
    two_tile_plays: Vec<movegen::ValuedMove>,
    cadence: u64,   // the nodes between looks at the clock, 1 to LIMIT_CADENCE
    next_look: u64, // the nodes this pass searches before the next look
    last_look: std::time::Duration, // time of the last look, from the start
    threads: usize, // the solve's threads, one lane each (1: the plain search)
    deepest: i8,    // where a solve stops deepening, short of the end
    verdicts: Vec<Option<(equity::Equity, bool)>>, // bounds on failing moves
    helper_tables: Vec<Option<KeptTable>>, // lane tables kept across passes
    split_moves: Vec<(usize, usize, equity::Equity)>, // split_verdicts' moves
}

impl<G: movegen::LaneBits, const JUMPS: bool, const ANY_SIDE: bool, const LEAN: bool>
    WorkBuffer<G, JUMPS, ANY_SIDE, LEAN>
where
    Arm<LEAN>: ArmPool,
{
    fn new(
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        run_letter_bits: Option<std::sync::Arc<[u64]>>,
    ) -> Self {
        let held_kept = 2 * (std::mem::size_of::<Candidate>() + std::mem::size_of::<u128>())
            + movegen.longest_lane();
        Self {
            clock: None,
            t0: None,
            dur_movegen: Default::default(),
            movegen,
            run_letter_bits,
            board_tiles: Vec::new(),
            racks: [Vec::new(), Vec::new()],
            rack_scores: [0, 0],
            player_racks: Vec::new(),
            player_scores: Vec::new(),
            gains: Vec::new(),
            root_player: 0,
            key: 0,
            lists: Vec::new(),
            orders: Vec::new(),
            zones: Vec::new(),
            spent: Vec::new(),
            keeps: Vec::new(),
            generated: 0,
            serials: Vec::new(),
            siblings: Vec::new(),
            singles: Vec::new(),
            outs: Vec::new(),
            out_skips: 0,
            out_checks: 0,
            pool: Default::default(),
            #[cfg(test)]
            copied: 0,
            #[cfg(debug_assertions)]
            pool_check: PoolCheck::new(),
            table: Table::new(),
            spare_table: None,
            can_grow: true,
            max_depth: 0,
            finished: 0,
            time_limit: None,
            state_limit: None,
            memory_limit: None,
            stop_limit: None,
            held_kept,
            check_limits: false,
            nodes: 0,
            searched: 0,
            cut_short: false,
            movegen_cut: false,
            memory_cut: false,
            in_bag: None,
            in_bag_moves: None,
            at_root: false,
            pass_best: NO_PLAY,
            root_best: NO_PLAY,
            proven: None,
            answer: None,
            frames: Vec::new(),
            pending: None,
            resumable: false,
            stopped: None,
            resumed: 0,
            line: None,
            refutations: Vec::new(),
            two_tile_plays: Vec::new(),
            cadence: 1,
            next_look: 1,
            last_look: std::time::Duration::ZERO,
            threads: 1,
            deepest: COMPLETE,
            verdicts: Vec::new(),
            helper_tables: Vec::new(),
            split_moves: Vec::new(),
        }
    }

    // the buffer as new made it, for a solver kept from one bag search to the
    // next: what it holds over a solver's life starts again, and what is made
    // and remade in place (the generator, the board, the racks, and the lists,
    // each list's serial past every earlier one's) keeps its memory. The
    // walker of the lane pool is let go, as a solve's memory limit sizes it
    fn renew(&mut self) {
        let Self {
            clock,
            t0,
            dur_movegen,
            movegen: _,
            run_letter_bits: _,
            board_tiles: _,
            racks: _,
            rack_scores,
            key,
            lists: _,
            orders: _,
            zones: _,
            spent: _,
            keeps: _,
            generated: _,
            serials: _,
            siblings: _,
            singles: _,
            outs: _,
            out_skips,
            out_checks,
            pool: _,
            table: _,
            spare_table: _,
            can_grow,
            max_depth,
            finished,
            time_limit,
            state_limit,
            memory_limit,
            stop_limit,
            check_limits,
            nodes,
            searched,
            cut_short,
            movegen_cut,
            memory_cut,
            in_bag,
            in_bag_moves,
            at_root,
            pass_best,
            root_best,
            proven,
            answer,
            frames,
            pending,
            resumable,
            stopped,
            resumed,
            line,
            refutations,
            two_tile_plays,
            cadence,
            next_look,
            last_look,
            threads,
            verdicts,
            helper_tables,
            ..
        } = self;
        *clock = None;
        *t0 = None;
        *dur_movegen = Default::default();
        *rack_scores = [0, 0];
        *key = 0;
        *out_skips = 0;
        *out_checks = 0;
        *can_grow = true;
        *max_depth = 0;
        *finished = 0;
        *time_limit = None;
        *state_limit = None;
        *memory_limit = None;
        *stop_limit = None;
        *check_limits = false;
        *nodes = 0;
        *searched = 0;
        *cut_short = false;
        *movegen_cut = false;
        *memory_cut = false;
        *in_bag = None;
        *in_bag_moves = None;
        *at_root = false;
        *pass_best = NO_PLAY;
        *root_best = NO_PLAY;
        *proven = None;
        *answer = None;
        frames.clear();
        *pending = None;
        *resumable = false;
        *stopped = None;
        *resumed = 0;
        *line = None;
        refutations.clear();
        two_tile_plays.clear();
        *cadence = 1;
        *next_look = 1;
        *last_look = std::time::Duration::ZERO;
        *threads = 1;
        verdicts.clear();
        helper_tables.clear();
    }

    // store a value, growing the table once three quarters of it holds
    // positions: to twice its size, or as big as the memory limit allows while
    // the old table is still held, at once while it is small, else a piece at
    // each store. Once the limit or the allocator refuses, the table keeps its
    // size and stores replace other positions
    #[inline(always)]
    fn store(&mut self, key: u64, entry: Entry) {
        if self.table.growing() {
            self.table.advance();
        }
        if self.table.store(key, entry)
            && self.can_grow
            && !self.table.growing()
            && self.table.held >= 3 * self.table.buckets.len()
        {
            let now = self.table.buckets.len();
            let mut buckets = now.saturating_mul(2);
            let bucket = std::mem::size_of::<[u64; 8]>();
            if let Some(ref limit) = self.memory_limit {
                buckets = buckets.min(limit.room() / bucket);
            }
            let room = (buckets > now)
                .then(|| reserve_in(self.memory_limit.as_ref(), buckets.saturating_mul(bucket)))
                .flatten();
            self.can_grow = room.is_some() && self.table.grow(buckets);
            drop(room);
            if buckets <= GROW_AT_ONCE {
                self.table.finish();
            }
        }
    }

    #[inline(always)]
    fn begin_list(&mut self, ply: usize) {
        if self.lists.len() <= ply {
            self.lists.resize_with(ply + 1, Vec::new);
            self.orders.resize_with(ply + 1, Vec::new);
            self.zones.resize(ply + 1, (0, 0));
            self.spent.resize(ply + 1, 0);
            self.keeps.resize(ply + 1, false);
            self.serials.resize(ply + 1, 0);
            self.siblings.resize_with(ply + 1, Siblings::default);
        }
        self.generated += 1;
        self.serials[ply] = self.generated;
        self.movegen_cut = false;
    }

    // the lane pool; never on the lean arm, which holds none
    #[inline(always)]
    fn lane_pool(&mut self) -> Option<&mut LanePool> {
        Arm::<LEAN>::parts(&mut self.pool).map(|parts| &mut parts.lanes)
    }

    // the lane pool while it deals (inside a search with tiles in the bag)
    #[inline(always)]
    fn dealt_pool(&mut self) -> Option<&mut LanePool> {
        self.lane_pool().filter(|lanes| !lanes.deal.pool.is_empty())
    }

    // the lane pool swapped with lanes, kept outside the buffer (in a bag
    // search's progress, or a helper thread's); none on the lean arm
    #[inline(always)]
    fn swap_lanes(&mut self, lanes: &mut LanesOf<LEAN>) {
        Arm::<LEAN>::swap_lanes(&mut self.pool, lanes);
    }

    #[inline(always)]
    fn limit_memory(&mut self, memory: Option<MemoryLimit>) {
        self.table.keep_spares(memory.is_none());
        // a table holding nothing, kept at the size an earlier solve grew it
        // to, where the program passes the limit holding it, starts again at a
        // bucket as a new solver's does, so the solve is not stopped at once
        if let Some(limit) = &memory
            && self.table.held == 0
            && !self.table.growing()
            && self.table.buckets.len() > 1
            && limit.passed(0)
        {
            self.table.remake_or_new(1);
        }
        self.memory_limit = memory.clone();
        self.movegen.begin_within(memory.clone());
        if let Some(PoolParts {
            walker: Some((_, walker)),
            ..
        }) = Arm::<LEAN>::parts(&mut self.pool)
        {
            walker.begin_within(memory);
        }
    }

    // whether the memory limit has passed, the buckets a growing table leaves
    // not counted
    #[inline(always)]
    fn memory_passed(&self) -> bool {
        self.memory_limit
            .clone()
            .is_some_and(|limit| limit.passed(self.table.leaving()))
    }

    // whether the time or the memory limit has passed, or the stop is set,
    // looked at once the pass has searched next_look nodes; how many nodes on
    // the next look comes is set by how long the nodes since the last took
    // (LOOK_EVERY)
    fn time_or_memory_passed(&mut self) -> bool {
        if (self.stop_limit.as_ref())
            .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            return true;
        }
        let mut cadence = LIMIT_CADENCE;
        if let (Some(limit), Some(t0)) = (self.time_limit, self.t0.clone()) {
            let now = t0.elapsed();
            if now >= limit {
                return true;
            }
            let took = now.saturating_sub(self.last_look);
            self.last_look = now;
            if took > LOOK_EVERY {
                self.cadence = (self.cadence / 2).max(1);
            } else {
                self.cadence = (self.cadence * 2).min(LIMIT_CADENCE);
            }
            cadence = self.cadence;
        }
        self.next_look = self.nodes + cadence;
        self.memory_cut = self.memory_passed();
        self.memory_cut
    }
}

// past any limit a solve stops, and answers from the deepest search that
// finished; a stop given is a limit passed once its caller sets it (a pause)
pub struct Limits {
    pub time: Option<std::time::Duration>,
    pub states: Option<usize>, // a solve stops once the table holds this many
    pub memory: Option<MemoryLimit>,
    pub clock: Option<Clock>, // std's if none; a wasm32 page must give one
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Limits {
    pub const NONE: Self = Self {
        time: None,
        states: None,
        memory: None,
        clock: None,
        stop: None,
    };

    // whether any limit is given
    #[inline(always)]
    fn is_limited(&self) -> bool {
        self.time.is_some() || self.states.is_some() || self.memory.is_some() || self.stop.is_some()
    }
}

// n of a value for each move and split of a bag search, n none if it
// overflowed counting: an error, not a failed allocation, when the program
// cannot hold them (a bag of many tiles can have more splits than the memory)
fn cells_of<T: Clone>(n: Option<usize>, value: T) -> error::Returns<Vec<T>> {
    let refused = || -> error::BoxAnyError {
        error::new(format!(
            "a bag search needs {} cells for its moves and splits, more than it can hold",
            n.map_or("too many".to_string(), |n| n.to_string())
        ))
        .into()
    };
    let n = n.ok_or_else(refused)?;
    let mut cells = Vec::new();
    cells.try_reserve_exact(n).map_err(|_| refused())?;
    cells.resize(n, value);
    Ok(cells)
}

// each endgame of a search with a tile in the bag takes a copy
#[derive(Clone)]
pub struct MemoryLimit {
    pub bytes: usize,
    pub held: fn() -> usize,
    pub reserved: Option<&'static std::sync::atomic::AtomicUsize>,
}

impl MemoryLimit {
    // whether the program holds its bytes, not counting leaving: the buckets a
    // growing table leaves, freed as the growing ends. The growing took its
    // room with them held, so a solve stops as if the table had grown at once
    #[inline(always)]
    fn passed(&self, leaving: usize) -> bool {
        (self.held)().saturating_sub(leaving) >= self.bytes
    }

    #[inline(always)]
    pub(crate) fn room(&self) -> usize {
        let reserved = (self.reserved).map_or(0, |reserved| {
            reserved.load(std::sync::atomic::Ordering::Acquire)
        });
        (self.bytes.saturating_sub((self.held)()))
            .saturating_sub(reserved)
            .saturating_sub(1)
    }

    // whether the program may take on this many bytes and still hold fewer
    // than its bytes
    #[inline(always)]
    pub fn has_room(&self, bytes: usize) -> bool {
        bytes <= self.room()
    }

    #[inline(always)]
    pub fn reserve(&self, bytes: usize) -> Option<Reserved> {
        if bytes == 0 {
            return Some(Reserved::NONE);
        }
        match self.reserved {
            None => self.has_room(bytes).then_some(Reserved::NONE),
            Some(reserved) => self.reserve_shared(reserved, bytes),
        }
    }

    // reserve's room taken in the shared count first and held read after, so a
    // growth that gave its room back before that already held what it took,
    // and one that gives it back later was counted in it
    #[inline(never)]
    fn reserve_shared(
        &self,
        reserved: &'static std::sync::atomic::AtomicUsize,
        bytes: usize,
    ) -> Option<Reserved> {
        use std::sync::atomic::Ordering;
        let before = reserved
            .try_update(Ordering::AcqRel, Ordering::Acquire, |taken| {
                taken.checked_add(bytes)
            })
            .ok()?;
        let taken = Reserved {
            reserved: Some(reserved),
            bytes,
        };
        ((self.held)().saturating_add(before + bytes) < self.bytes).then_some(taken)
    }
}

#[must_use]
pub struct Reserved {
    reserved: Option<&'static std::sync::atomic::AtomicUsize>,
    bytes: usize,
}

impl Reserved {
    // room taken from no shared count, which gives nothing back
    pub const NONE: Self = Self {
        reserved: None,
        bytes: 0,
    };

    #[inline(always)]
    pub fn keep(&mut self, kept: usize) {
        if let Some(reserved) = self.reserved {
            let given = self.bytes.saturating_sub(kept);
            reserved.fetch_sub(given, std::sync::atomic::Ordering::Release);
            self.bytes -= given;
        }
    }
}

impl Drop for Reserved {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(reserved) = self.reserved {
            reserved.fetch_sub(self.bytes, std::sync::atomic::Ordering::Release);
        }
    }
}

// a growth a memory limit refused: taken, it would have had the program hold
// its bytes or more
#[derive(Debug)]
pub struct Refused;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the memory limit refused the room")
    }
}

impl std::error::Error for Refused {}

#[inline(always)]
pub fn reserve_in(memory: Option<&MemoryLimit>, bytes: usize) -> Option<Reserved> {
    match memory {
        Some(memory) => memory.reserve(bytes),
        None => Some(Reserved::NONE),
    }
}

// room in list for more items, its buffer grown when it has not: with no limit
// as std grows one, else only when the limit has room for the new buffer's
// bytes as well as the old one's, which the program holds while they move; to
// twice its capacity, or less where the limit has not room for that, never
// less than fits them. Refused, the list is as it was
#[inline(always)]
pub fn room_in<T>(
    memory: Option<&MemoryLimit>,
    list: &mut Vec<T>,
    more: usize,
) -> Result<(), Refused> {
    if list.capacity() - list.len() >= more {
        Ok(())
    } else {
        grow_in(memory, list, more)
    }
}

#[cold]
#[inline(never)]
fn grow_in<T>(memory: Option<&MemoryLimit>, list: &mut Vec<T>, more: usize) -> Result<(), Refused> {
    let Some(memory) = memory else {
        list.reserve(more);
        return Ok(());
    };
    let needed = list.len().checked_add(more).ok_or(Refused)?;
    let size = std::mem::size_of::<T>().max(1);
    let fits = memory.room() / size;
    if needed > fits {
        return Err(Refused);
    }
    let capacity = needed.max(list.capacity().saturating_mul(2).min(fits));
    let _room = memory.reserve(capacity * size).ok_or(Refused)?;
    list.try_reserve_exact(capacity - list.len())
        .map_err(|_| Refused)
}

pub struct Room {
    pub memory: Option<MemoryLimit>, // none: no limit
    refused: std::cell::Cell<bool>,
}

impl Room {
    #[inline(always)]
    pub fn of(memory: Option<MemoryLimit>) -> Self {
        Self {
            memory,
            refused: std::cell::Cell::new(false),
        }
    }

    #[inline(always)]
    pub(crate) fn copied(&self) -> Self {
        Self {
            memory: self.memory.clone(),
            refused: std::cell::Cell::new(self.refused.get()),
        }
    }

    #[inline(always)]
    pub fn refused(&self) -> bool {
        self.refused.get()
    }

    #[inline(always)]
    pub fn take(&self, bytes: usize) -> Option<Reserved> {
        if self.refused.get() {
            return None;
        }
        let Some(ref memory) = self.memory else {
            return Some(Reserved::NONE);
        };
        let taken = memory.reserve(bytes);
        self.refused.set(taken.is_none());
        taken
    }
}

pub trait Grow<T> {
    fn room_for(&mut self, room: &Room, more: usize) -> bool;
    fn push_in(&mut self, room: &Room, item: T);
    fn extend_in(&mut self, room: &Room, items: &[T])
    where
        T: Clone;
    fn resize_in(&mut self, room: &Room, len: usize, item: T)
    where
        T: Clone;
}

impl<T> Grow<T> for Vec<T> {
    #[inline(always)]
    fn room_for(&mut self, room: &Room, more: usize) -> bool {
        self.capacity() - self.len() >= more || grow_for(room, self, more)
    }

    #[inline(always)]
    fn push_in(&mut self, room: &Room, item: T) {
        if self.len() < self.capacity() || grow_for(room, self, 1) {
            self.push(item);
        }
    }

    #[inline(always)]
    fn extend_in(&mut self, room: &Room, items: &[T])
    where
        T: Clone,
    {
        if self.room_for(room, items.len()) {
            self.extend_from_slice(items);
        }
    }

    #[inline(always)]
    fn resize_in(&mut self, room: &Room, len: usize, item: T)
    where
        T: Clone,
    {
        if self.room_for(room, len.saturating_sub(self.len())) {
            self.resize(len, item);
        }
    }
}

#[cold]
fn grow_for<T>(room: &Room, list: &mut Vec<T>, more: usize) -> bool {
    if !room.refused.get() && grow_in(room.memory.as_ref(), list, more).is_err() {
        room.refused.set(true);
    }
    !room.refused.get()
}

// a clock: the time since any fixed start, never going back. A solve reads
// std's (Instant) unless its solver is given one, as a wasm32 page must give
// its own: std's has no clock there and panics when read
pub type Clock = fn() -> std::time::Duration;

// when a solve started, on std's clock or on a given one
#[derive(Clone)]
enum Started {
    Std(std::time::Instant),
    Given(Clock, std::time::Duration),
}

impl Started {
    #[inline(always)]
    fn now(clock: Option<Clock>) -> Self {
        match clock {
            None => Self::Std(std::time::Instant::now()),
            Some(clock) => Self::Given(clock, clock()),
        }
    }

    #[inline(always)]
    fn elapsed(&self) -> std::time::Duration {
        match *self {
            Self::Std(t0) => t0.elapsed(),
            Self::Given(clock, t0) => clock().saturating_sub(t0),
        }
    }
}

// a search with a tile in the bag solves many endgames as one solve: its time
// limit is one deadline for them all, on its clock, and its state limit
// applies to the table they share (the solver's own, lent with what its
// earlier solves found); the endgames take turns holding its one listener
struct BagLimits {
    time: Option<std::time::Duration>,
    states: Option<usize>,
    memory: Option<MemoryLimit>,
    t0: Started,
    dur_movegen: std::cell::Cell<std::time::Duration>,
    endgames: std::cell::Cell<u64>,
    nodes: std::cell::Cell<u64>, // the nodes its endgames searched
    moves: std::cell::Cell<Option<(usize, usize)>>, // root moves valued so far
    progress: std::cell::Cell<Option<ProgressFn>>,
    depth: std::cell::Cell<i8>, // the pass's depth, or to the end in one pass
    may_stop: std::cell::Cell<bool>, // a limit may stop it: it has an answer
    stopped: std::cell::Cell<bool>, // a limit stopped it
    refused: std::cell::Cell<bool>, // stopped before passing the memory limit
    memory_stopped: std::cell::Cell<bool>, // the memory limit stopped it
    estimates: bool,
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl BagLimits {
    // its clock (std's if none is given) starts now
    #[inline(always)]
    fn new(limits: &Limits, progress: Option<ProgressFn>) -> Self {
        Self {
            time: limits.time,
            states: limits.states,
            memory: limits.memory.clone(),
            t0: Started::now(limits.clock),
            dur_movegen: Default::default(),
            endgames: Default::default(),
            nodes: Default::default(),
            moves: Default::default(),
            progress: std::cell::Cell::new(progress),
            depth: std::cell::Cell::new(COMPLETE),
            may_stop: std::cell::Cell::new(false),
            stopped: std::cell::Cell::new(false),
            refused: std::cell::Cell::new(false),
            memory_stopped: std::cell::Cell::new(false),
            estimates: false,
            stop: limits.stop.clone(),
        }
    }

    #[inline(always)]
    fn is_limited(&self) -> bool {
        self.time.is_some() || self.states.is_some() || self.memory.is_some() || self.stop.is_some()
    }

    // what another thread of the same search needs to keep to its limits
    #[inline(always)]
    fn on_one_clock(&self) -> OnOneClock {
        OnOneClock {
            time: self.time,
            states: self.states,
            memory: self.memory.clone(),
            t0: self.t0.clone(),
            depth: self.depth.get(),
            estimates: self.estimates,
            stop: self.stop.clone(),
        }
    }

    // the limits of another thread of a search: the same limits on the same
    // clock, at the same pass, with no listener
    #[inline(always)]
    fn on_the_clock(clock: OnOneClock) -> Self {
        Self {
            time: clock.time,
            states: clock.states,
            memory: clock.memory,
            t0: clock.t0,
            dur_movegen: Default::default(),
            endgames: Default::default(),
            nodes: Default::default(),
            moves: Default::default(),
            progress: std::cell::Cell::new(None),
            depth: std::cell::Cell::new(clock.depth),
            may_stop: std::cell::Cell::new(false),
            stopped: std::cell::Cell::new(false),
            refused: std::cell::Cell::new(false),
            memory_stopped: std::cell::Cell::new(false),
            estimates: clock.estimates,
            stop: clock.stop,
        }
    }

    #[inline(always)]
    fn reserve(&self, bytes: usize) -> error::Returns<Reserved> {
        match self.memory {
            None => Ok(Reserved::NONE),
            Some(ref memory) => memory.reserve(bytes).ok_or_else(|| self.stop_refused()),
        }
    }

    #[inline(always)]
    fn room<T>(&self, list: &mut Vec<T>, more: usize) -> error::Returns<()> {
        if list.capacity() - list.len() >= more {
            Ok(())
        } else {
            self.grow(list, more)
        }
    }

    #[cold]
    fn grow<T>(&self, list: &mut Vec<T>, more: usize) -> error::Returns<()> {
        room_in(self.memory.as_ref(), list, more).map_err(|_| self.stop_refused())
    }

    // the search stopped by the memory limit before it took what passes it
    // (stopped and refused set): the error it stops with
    #[inline(never)]
    fn stop_refused(&self) -> error::BoxAnyError {
        self.stopped.set(true);
        self.refused.set(true);
        Box::new(MemoryRefused)
    }

    // whether the memory limit cut the search short
    #[inline(always)]
    fn out_of_memory(&self) -> bool {
        self.refused.get() || self.memory_stopped.get()
    }

    // whether any limit has passed, on the table the endgames share; the
    // memory is looked at last, and noted as the one past only when no other
    // is
    #[inline(always)]
    fn other_passed(&self, table: &Table) -> bool {
        self.time.is_some_and(|time| self.t0.elapsed() >= time)
            || self.states.is_some_and(|states| table.held >= states)
            || (self.stop.as_ref())
                .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[inline(always)]
    fn passed(&self, table: &Table) -> bool {
        if self.other_passed(table) {
            return true;
        }
        let memory = (self.memory)
            .as_ref()
            .is_some_and(|memory| memory.passed(table.leaving()));
        self.memory_stopped.set(self.memory_stopped.get() | memory);
        memory
    }
}

// the limits, the clock they run on, and the pass's depth, as a search with
// tiles in the bag hands them to each thread it runs on (BagLimits holds them
// in cells, which one thread alone may use)
#[derive(Clone)]
struct OnOneClock {
    time: Option<std::time::Duration>,
    states: Option<usize>,
    memory: Option<MemoryLimit>,
    t0: Started,
    depth: i8,
    estimates: bool,
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

// an average of values in millipoints, such as the peg's margin, kept in f32,
// which holds whole ones exactly, and rounded to the nearest
#[cfg(test)]
#[inline(always)]
fn to_equity(v: f32) -> equity::Equity {
    debug_assert!(v.abs() <= (1u32 << f32::MANTISSA_DIGITS) as f32, "{v}");
    equity::Equity::new(v.round() as i32)
}

// a bound in f64 as an endgame's beta: a whole value is below it when it is
// below the bound rounded up
#[inline(always)]
fn beta_equity(beta: f64) -> error::Returns<equity::Equity> {
    if beta == f64::INFINITY {
        Ok(equity::Equity::INFINITY)
    } else if beta == f64::NEG_INFINITY {
        Ok(equity::Equity::NEG_INFINITY)
    } else {
        let beta = beta.ceil();
        if !(beta > f64::from(i32::MIN) && beta < f64::from(i32::MAX)) {
            crate::return_error!(format!("endgame beta is out of range: {beta}"));
        }
        Ok(equity::Equity::new(beta as i32))
    }
}

fn checked_expected_margin(margin: f64) -> error::Returns<equity::Equity> {
    let rounded = margin.round();
    if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&rounded) {
        crate::return_error!(format!("expected margin is out of range: {margin}"));
    }
    Ok(equity::Equity::new(rounded as i32))
}

// An individual outcome can exceed the score range even when the mean fits.
fn reported_split_margin(margin: f64) -> equity::Equity {
    equity::Equity::new(margin.round() as i32)
}

// a solve's answer: exact, or the value of the deepest search that finished
// before a limit stopped it, or that of a move the stopped search found worth
// more (partway is that search's depth)
// a first move of the position to solve and its value (value_first_moves):
// none when a limit stopped its first depth; exact when no line was cut short
// by the depth
pub struct FirstMove {
    pub play: movegen::Play,
    pub value: Option<equity::Equity>,
    pub exact: bool,
}

// the value of the move a solve searched first at its root
// (solve_within_first), at the deepest depth its own search finished: none
// when no depth did; exact when no line after it was cut short by the depth
pub struct FirstValued {
    pub value: Option<equity::Equity>,
    pub depth: i8,
    pub exact: bool,
}

// the move a solve searches first at its root, challenged off if so, and its
// value so far
struct RootFirst {
    play: movegen::Play,
    challenged_off: bool,
    valued: FirstValued,
}

impl RootFirst {
    // whether its turn is a pass as the solve counts one, or a play challenged
    // off that the rules count as no pass (the turn passed on, the zeros
    // counted, the passes not); none where it places tiles
    #[inline(always)]
    fn scoreless(&self, gc: &game_config::GameConfig) -> Option<bool> {
        let counted = gc.challenges_are_passes();
        match self.play {
            _ if self.challenged_off => Some(counted),
            movegen::Play::Exchange { .. } => Some(true),
            movegen::Play::Place { .. } => None,
        }
    }

    // its place in a root's list, where it is one of the root's placements
    #[inline(always)]
    fn found_in(&self, list: &[Candidate]) -> Option<usize> {
        if self.challenged_off {
            return None;
        }
        list.iter()
            .position(|candidate| same_placement(&candidate.play, &self.play))
    }
}

// whether two plays place the same tiles on the same squares, whatever score
// each holds
#[inline(always)]
fn same_placement(a: &movegen::Play, b: &movegen::Play) -> bool {
    matches!(
        (a, b),
        (
            movegen::Play::Place { down, lane, idx, word, .. },
            movegen::Play::Place {
                down: down_b,
                lane: lane_b,
                idx: idx_b,
                word: word_b,
                ..
            },
        ) if down == down_b && lane == lane_b && idx == idx_b && word == word_b
    )
}

pub struct Solved {
    pub value: Option<equity::Equity>, // none when no move was proved
    pub depth: i8,
    pub exact: bool,
    pub partway: Option<i8>, // the stopped depth, if it proved the answer
    pub out_of_memory: bool,
    pub out_of_memory_in_moves: bool,
}

// how far a solve has got, sent to its listener at every node, and at each
// finished depth with that depth's value (and its best move, while the solver
// names passes: EndgameSolver::naming_passes); with a tile in the bag, at
// every node alone. The listener keeps the time, on its own clock
pub struct Progress {
    pub endgames: Option<u64>, // with a tile in the bag: endgames so far
    pub moves: Option<(usize, usize)>, // root moves valued so far, of all
    pub depth: i8,
    pub value: Option<equity::Equity>, // the depth's value, once finished
    pub movegen: std::time::Duration,
    pub nodes: u64,                  // the solve's nodes so far
    pub held: usize,                 // the positions the table holds
    pub room: usize,                 // the positions it has room for
    pub best: Option<movegen::Play>, // its best move, when named
}

impl Progress {
    // its line, with the time its listener has kept since the solve began
    #[inline(always)]
    pub fn after(&self, elapsed: std::time::Duration) -> ProgressLine<'_> {
        ProgressLine {
            progress: self,
            elapsed,
        }
    }
}

pub struct ProgressLine<'a> {
    progress: &'a Progress,
    elapsed: std::time::Duration,
}

impl std::fmt::Display for ProgressLine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let p = self.progress;
        if let Some(endgames) = p.endgames {
            write!(f, "{endgames} endgames searched, now ")?;
        }
        match p.value {
            Some(value) => write!(f, "depth {} is {}", p.depth, value)?,
            None => write!(f, "depth {}", p.depth)?,
        }
        if let Some((valued, of)) = p.moves {
            write!(f, ", {valued} of {of} moves valued")?;
        }
        write!(
            f,
            ": after {:?} ({:?} on movegen), {} nodes, the table holds {} positions of {}",
            self.elapsed, p.movegen, p.nodes, p.held, p.room,
        )
    }
}

type ProgressFn = Box<dyn FnMut(&Progress) -> error::Returns<()> + Send>;

// the raw moves of rack on the rows and columns in the masks, as the search
// generates them: with no exchange made, a pass a candidate, and on the
// default arm each walk along a run stopping at its last candidate. A solver
// made lean generates by the lean arm alone, so that a build that runs only
// that arm (the wasm) need not carry the other.
#[inline(always)]
fn gen_raw_lanes<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    generator: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    run_letter_bits: Option<&[u64]>,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    rack: &[u8],
    rows: u128,
    cols: u128,
    limit: Option<movegen::HeldBytes>,
) -> error::Returns<bool> {
    match (run_letter_bits, limit) {
        (Some(run_letter_bits), None) => {
            generator.gen_moves_raw_lanes_unsorted_by_runs(
                run_letter_bits,
                board_snapshot,
                rack,
                rows,
                cols,
            )?;
            Ok(false)
        }
        (Some(run_letter_bits), Some(limit)) => generator
            .gen_moves_raw_lanes_unsorted_by_runs_within(
                run_letter_bits,
                board_snapshot,
                rack,
                rows,
                cols,
                limit,
            ),
        (None, None) => {
            if LEAN {
                generator.gen_moves_raw_lanes_unsorted_lean(
                    board_snapshot,
                    rack,
                    0, // TODO: use game_state to track this
                    movegen::PassPolicy::AsACandidate,
                    rows,
                    cols,
                )
            } else {
                generator.gen_moves_raw_lanes_unsorted(
                    board_snapshot,
                    rack,
                    0, // TODO: use game_state to track this
                    movegen::PassPolicy::AsACandidate,
                    rows,
                    cols,
                )
            }?;
            Ok(false)
        }
        (None, Some(limit)) => {
            generator.gen_moves_raw_lanes_unsorted_within(board_snapshot, rack, rows, cols, limit)
        }
    }
}

// the raw moves of rack, every lane; by the lean arm alone when lean, as
// gen_raw_lanes
#[inline(always)]
fn gen_raw_all<
    'a,
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    generator: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    board_snapshot: &'a movegen::BoardSnapshot<'a, N, L>,
    rack: &'a [u8],
    num_exchanges_by_this_player: i16,
    pass_policy: movegen::PassPolicy,
) -> error::Returns<()> {
    if LEAN {
        generator.gen_moves_raw_all_unsorted_lean(
            board_snapshot,
            rack,
            num_exchanges_by_this_player,
            pass_policy,
        )
    } else {
        generator.gen_moves_raw_all_unsorted(
            board_snapshot,
            rack,
            num_exchanges_by_this_player,
            pass_policy,
        )
    }
}

// a solver's table kept apart from it (take_table), to be given back only to a
// solver of the game_config, kwg, and arm_tables it was made with, by address
pub struct KeptTable {
    table: Box<Table>,
    made_with: [usize; 3],
    stopped: Option<Box<Stopped>>, // a pass a limit stopped, for the next step
    line: Option<Box<Line>>,       // the line its solver read last
    cadence: u64,                  // nodes between looks at the clock
}

impl KeptTable {
    // the table alone, for a solve of another position: a table's entries are
    // keyed by the whole position and hold values from it on, so they serve
    // any root, but a stopped pass and the line read last are the old root's
    pub fn for_another_root(self) -> Self {
        Self {
            stopped: None,
            line: None,
            ..self
        }
    }

    // the table for a solver of another graph of the same lexicon, each graph
    // pruned to the words its own board can still take: a value kept is of a
    // position holding the old board's tiles, and one the new search finds
    // holds the new board's too, so either graph keeps every word it can play
    pub fn for_another_graph<N: kwg::Node>(self, graphs: &'_ movegen::Vocab<N>) -> Self {
        let [game_config, _, arm_tables] = self.made_with;
        Self {
            made_with: [
                game_config,
                std::ptr::from_ref(graphs.words()).addr(),
                arm_tables,
            ],
            ..self.for_another_root()
        }
    }
}

// a helper thread's solver between its searches: all of it but what it
// borrows, its listener, and its own helpers, so that a thread can be handed
// it (EndgameSolver::into_helper, EndgameSolver::of_helper)
struct Helper<
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
    const LEAN: bool,
> where
    Arm<LEAN>: ArmPool,
{
    klv: Box<klv::Klv<L>>,
    board_tiles: Vec<u8>,
    racks: [Vec<u8>; 2],
    player_racks: Vec<Vec<u8>>,
    work_buffer: WorkBuffer<G, JUMPS, ANY_SIDE, LEAN>,
    kept_mg: Option<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>>,
    kept_sub: KeptSub<L, G, JUMPS, ANY_SIDE, LEAN>,
}

// a solver kept apart from any (EndgameSolver::into_kept), to be made whole
// only by one of the game_config, kwg, and arm_tables it was made with, by
// address (EndgameSolver::with_kept), of its arm (lean or not)
pub struct KeptSolver<
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
    const LEAN: bool = false,
> where
    Arm<LEAN>: ArmPool,
{
    own: Helper<L, G, JUMPS, ANY_SIDE, LEAN>, // its bag searches' solver
    helpers: Vec<Option<Helper<L, G, JUMPS, ANY_SIDE, LEAN>>>,
    made_with: [usize; 3],
}

// a solver's sub-solver, kept between its bag searches' solves
type KeptSub<L, G, const JUMPS: bool, const ANY_SIDE: bool, const LEAN: bool> =
    Box<Option<KeptSolver<L, G, JUMPS, ANY_SIDE, LEAN>>>;

pub const DEFAULT_ASPIRATION_WINDOW_POINTS: NonZeroU32 = NonZeroU32::new(32).unwrap();

#[inline(always)]
fn subtract_window_bound(left: equity::Equity, right: equity::Equity) -> equity::Equity {
    if left.is_finite() && right.is_finite() {
        equity::Equity::new(left.raw().saturating_sub(right.raw()))
    } else {
        left - right
    }
}

// the rules a solver plays by: its caller's, borrowed, or shared with it, so
// that a solver kept as long as its caller likes holds them as long
#[derive(Clone)]
enum Rules<'a> {
    Borrowed(&'a game_config::GameConfig),
    Shared(std::sync::Arc<game_config::GameConfig>),
}

impl std::ops::Deref for Rules<'_> {
    type Target = game_config::GameConfig;

    #[inline(always)]
    fn deref(&self) -> &game_config::GameConfig {
        match self {
            Rules::Borrowed(game_config) => game_config,
            Rules::Shared(game_config) => game_config,
        }
    }
}

// EndgameSolver is the main two-player endgame solver.
// EndgameSolver can only be reused for the same game_config and kwg.
// (Refer to note at WorkBuffer.)
// Its fields are private and never replaced, and its table moves only through
// swap_tables, which refuses a solver of another game or lexicon. A lean one
// generates by the lean arm alone (gen_raw_lanes).
pub struct EndgameSolver<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const LEAN: bool = false,
    G: movegen::LaneBits = u128,
    const JUMPS: bool = true,
    const ANY_SIDE: bool = true,
    const TWO_PLAYERS: bool = true,
> where
    Arm<LEAN>: ArmPool,
{
    game_config: Rules<'a>,
    graphs: movegen::Vocab<N>, // a share of the graph and its tables
    run_letters: kwg::RunBits, // the graph's, for its sub-solvers
    klv: Box<klv::Klv<L>>,
    board_tiles: Vec<u8>,
    racks: [Vec<u8>; 2],
    player_racks: Vec<Vec<u8>>,
    scoreless: [u8; 2],            // passes and zeros before the position
    root_moves: Option<RootMoves>, // the solve's, lent to it (rooted)
    first: Option<RootFirst>,      // solve_within_first's, while it runs
    work_buffer: WorkBuffer<G, JUMPS, ANY_SIDE, LEAN>,
    progress: Option<ProgressFn>, // its listener, apart from the buffer
    names_passes: bool,           // whether a depth's best move is said
    helpers: Vec<Option<Helper<L, G, JUMPS, ANY_SIDE, LEAN>>>, // across passes
    kept_sub: KeptSub<L, G, JUMPS, ANY_SIDE, LEAN>, // bag searches'
    kept_mg: Option<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>>,
    kept_peg: Option<Box<PegBagProgress<LEAN>>>, // solve_peg's, for the next
    kept_reply: Option<Box<Self>>,               // check_out_skip's
    their_words: Option<Box<TheirWords<N>>>,     // set_their_words's
}

// a player whose moves form only words of its own lexicon (set_their_words),
// with the scratch its moves' words are read into
struct TheirWords<N: kwg::Node> {
    player: u8,
    words: movegen::Vocab<N>,
    rules: game_config::GameRules,
    checker: crate::move_filter::LimitedVocabChecker,
    set: bool, // whether the player is set, the box kept for the next when not
}

impl<N: kwg::Node> TheirWords<N> {
    // whether every word play forms on the board (its main word and each word
    // across) is in the player's lexicon, as the rules read a word
    fn knows<L: kwg::Node>(
        &mut self,
        board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
        play: &movegen::Play,
    ) -> bool {
        let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } = play
        else {
            return true;
        };
        let (words, rules) = (self.words.words(), &self.rules);
        self.checker
            .words_placed_are_ok(board_snapshot, *down, *lane, *idx, word, |formed| {
                // each word read as the play scorer reads it under the rules
                match rules {
                    game_config::GameRules::Classic => {
                        let mut p = 0;
                        for &tile in formed {
                            p = words.seek(p, tile);
                            if p <= 0 {
                                return false;
                            }
                        }
                        words.node_in_run(p).accepts()
                    }
                    game_config::GameRules::Woadwage => crate::woadwage::accepts(words, formed),
                    game_config::GameRules::JumbledWoadwage => {
                        crate::jumbled_woadwage::accepts(words, formed)
                    }
                    game_config::GameRules::Jumbled => {
                        let mut p = 0;
                        let mut least = formed.iter().min();
                        while let Some(&current) = least {
                            for &tile in formed {
                                if tile == current {
                                    p = words.seek(p, tile);
                                    if p <= 0 {
                                        return false;
                                    }
                                }
                            }
                            least = formed.iter().filter(|&&tile| tile > current).min();
                        }
                        words.node_in_run(p).accepts()
                    }
                }
            })
    }
}

impl<'a, N: kwg::Node, L: kwg::Node, const LEAN: bool, const TWO_PLAYERS: bool>
    EndgameSolver<'a, N, L, LEAN, u128, true, true, TWO_PLAYERS>
where
    Arm<LEAN>: ArmPool,
{
    pub fn new(
        game_config: &'a game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
    ) -> error::Returns<Self> {
        // the lean arm's tables hold the graph's run letters; else they are
        // found here, as this is made once for its graph
        let run_letters = match graphs.rack_lengths() {
            Some(rack_lengths) => rack_lengths.run_letters().of(graphs.words())?,
            None => graphs.words().run_letters(),
        };
        Self::with_generator(
            game_config,
            graphs,
            run_letters,
            movegen::KurniaMoveGenerator::new(game_config),
        )
    }
}

impl<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const LEAN: bool,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
    const TWO_PLAYERS: bool,
> EndgameSolver<'a, N, L, LEAN, G, JUMPS, ANY_SIDE, TWO_PLAYERS>
where
    Arm<LEAN>: ArmPool,
{
    // as new, generating by the caller's move generator (the wasm's, in u32),
    // with the run letters found where the graph loaded
    // (kwg::Kwg::run_letters);
    // the game config must have passed supports(Op::Endgame) at init, as this
    // is made for each solve and each of a search's sub-solves
    pub fn with_generator(
        game_config: &'a game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    ) -> error::Returns<Self> {
        Self::with_rules(&Rules::Borrowed(game_config), graphs, run_letters, movegen)
    }

    // as with_generator, holding a share of the game config, so that the
    // solver may be kept as long as it is wanted
    pub fn with_generator_shared(
        game_config: &std::sync::Arc<game_config::GameConfig>,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    ) -> error::Returns<Self> {
        let game_config = Rules::Shared(std::sync::Arc::clone(game_config));
        Self::with_rules(&game_config, graphs, run_letters, movegen)
    }

    // as with_generator, by the rules given
    fn with_rules(
        game_config: &Rules<'a>,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    ) -> error::Returns<Self> {
        // the run letters (the rack lengths' own when those are loaded), only
        // for a graph whose runs ascend, as a walk with them goes straight to
        // a tile's node
        let run_letter_bits = (run_letters.of(graphs.words())?).cloned();
        Ok(Self {
            game_config: game_config.clone(),
            graphs: graphs.clone(),
            run_letters: run_letters.run_bits().clone(),
            klv: Box::new(klv::Klv::<L>::empty()?),
            board_tiles: Vec::new(),
            racks: [Vec::new(), Vec::new()],
            player_racks: Vec::new(),
            scoreless: [0, 0],
            root_moves: None,
            first: None,
            work_buffer: WorkBuffer::new(movegen, run_letter_bits),
            progress: None,
            names_passes: false,
            helpers: Vec::new(),
            kept_sub: Box::new(None),
            kept_mg: None,
            kept_peg: None,
            kept_reply: None,
            their_words: None,
        })
    }

    pub fn with_generator_within(
        game_config: &'a game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        within: (&klv::Klv<L>, Option<MemoryLimit>),
    ) -> error::Returns<Option<Self>> {
        let game_config = &Rules::Borrowed(game_config);
        Self::with_rules_within(game_config, graphs, run_letters, movegen, within)
    }

    // as with_generator_within, by the rules given
    fn with_rules_within(
        game_config: &Rules<'a>,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        movegen: movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        (like, memory): (&klv::Klv<L>, Option<MemoryLimit>),
    ) -> error::Returns<Option<Self>> {
        let rest = std::mem::size_of::<Option<KeptSolver<L, G, JUMPS, ANY_SIDE, LEAN>>>()
            + std::mem::size_of::<klv::Klv<L>>()
            + 2 * like.held_bytes()
            + std::mem::size_of::<[u64; 8]>();
        let Some(_rest) = reserve_in(memory.as_ref(), rest) else {
            return Ok(None);
        };
        Self::with_rules(game_config, graphs, run_letters, movegen).map(Some)
    }

    // the solver as with_generator made it, for one kept from search to
    // search, what it holds of its generator and its lists kept
    // (WorkBuffer::renew)
    #[inline]
    fn renew(&mut self) {
        self.board_tiles.clear();
        self.racks[0].clear();
        self.racks[1].clear();
        self.player_racks.clear();
        self.scoreless = [0, 0];
        self.progress = None;
        self.work_buffer.renew();
    }

    // the solver as with_generator made it, for a caller that keeps it from
    // one solve to the next (a shell's, a batch's), with what it holds of its
    // generators, its lists, its bag searches' solver, and its threads' kept,
    // and its table emptied at the size it grew to, or, where a size is asked
    // (a reserve the user typed), as reserve_table makes one of this many
    // bytes in a new solver, smaller or bigger
    #[inline]
    pub fn renew_for_another_solve(&mut self, table_bytes: Option<usize>) {
        self.renew();
        let buckets = table_bytes.map(|bytes| bytes / std::mem::size_of::<[u64; 8]>());
        (self.work_buffer.table).empty_to(buckets);
    }

    // the solver a helper thread keeps between its searches, taken apart
    #[inline(always)]
    fn into_helper(self) -> Helper<L, G, JUMPS, ANY_SIDE, LEAN> {
        Helper {
            klv: self.klv,
            board_tiles: self.board_tiles,
            racks: self.racks,
            player_racks: self.player_racks,
            work_buffer: self.work_buffer,
            kept_mg: self.kept_mg,
            kept_sub: self.kept_sub,
        }
    }

    // a helper thread's kept solver, made whole again with what it borrows and
    // renewed for its next search, or one just made within memory (none: no
    // limit), refused (MemoryRefused) where it has no room: its generator, its
    // kept sub-solver's box and its leaves' box, its leaves (empty, as like's,
    // made through a buffer no larger than they are), and its table's bucket;
    // like is none only where a helper is given
    #[inline]
    fn of_helper(
        game_config: &Rules<'a>,
        graphs: &movegen::Vocab<N>,
        run_letters: &kwg::RunBits,
        helper: Option<Helper<L, G, JUMPS, ANY_SIDE, LEAN>>,
        (like, memory): (Option<&klv::Klv<L>>, Option<MemoryLimit>),
    ) -> error::Returns<Self> {
        let Some(helper) = helper else {
            let Some(movegen) =
                movegen::KurniaMoveGenerator::new_within(game_config, memory.clone())
            else {
                return Err(Box::new(MemoryRefused));
            };
            let like = like.ok_or("a solver made afresh needs leaves to be like")?;
            let made = Self::with_rules_within(
                game_config,
                graphs,
                run_letters.of(graphs.words())?,
                movegen,
                (like, memory),
            )?;
            return made.ok_or_else(|| Box::new(MemoryRefused) as error::BoxAnyError);
        };
        let mut own = Self {
            game_config: game_config.clone(),
            graphs: graphs.clone(),
            run_letters: run_letters.clone(),
            klv: helper.klv,
            board_tiles: helper.board_tiles,
            racks: helper.racks,
            player_racks: helper.player_racks,
            scoreless: [0, 0],
            root_moves: None,
            first: None,
            work_buffer: helper.work_buffer,
            progress: None,
            names_passes: false,
            helpers: Vec::new(),
            kept_sub: helper.kept_sub,
            kept_mg: helper.kept_mg,
            kept_peg: None,
            kept_reply: None,
            their_words: None,
        };
        own.renew();
        Ok(own)
    }

    // the solver taken apart from what it borrows, for a caller that keeps no
    // solver between solves (a wasm32 page keeps it in a handle, beside the
    // table it takes first with take_table), with its bag searches' solver and
    // its threads' kept too
    #[inline]
    pub fn into_kept(self) -> KeptSolver<L, G, JUMPS, ANY_SIDE, LEAN> {
        KeptSolver {
            made_with: self.made_with(),
            helpers: self.helpers,
            own: Helper {
                klv: self.klv,
                board_tiles: self.board_tiles,
                racks: self.racks,
                player_racks: self.player_racks,
                work_buffer: self.work_buffer,
                kept_mg: self.kept_mg,
                kept_sub: self.kept_sub,
            },
        }
    }

    // a kept solver made whole again with what it borrows, as with_generator
    // makes one (renew), with the memory it holds kept; refused for any
    // game_config, kwg, or arm_tables but those it was made with, by address
    #[inline]
    pub fn with_kept(
        game_config: &'a game_config::GameConfig,
        graphs: &movegen::Vocab<N>,
        run_letters: kwg::RunLetters<'_>,
        kept: KeptSolver<L, G, JUMPS, ANY_SIDE, LEAN>,
    ) -> error::Returns<Self> {
        let made_with = [
            std::ptr::from_ref(game_config).addr(),
            std::ptr::from_ref(graphs.words()).addr(),
            graphs.tables_addr(),
        ];
        if kept.made_with != made_with {
            return Err("a kept solver is given back only to its own tables".into());
        }
        run_letters.of(graphs.words())?;
        let mut own = Self::of_helper(
            &Rules::Borrowed(game_config),
            graphs,
            run_letters.run_bits(),
            Some(kept.own),
            (None, None),
        )?;
        own.helpers = kept.helpers;
        Ok(own)
    }

    #[inline]
    fn take_sub(&mut self, limits: &BagLimits) -> error::Returns<Self> {
        let kept = self.kept_sub.take();
        let (own, helpers) = match kept {
            Some(kept) => (Some(kept.own), kept.helpers),
            None => (None, Vec::new()),
        };
        let mut sub = Self::of_helper(
            &self.game_config,
            &self.graphs,
            &self.run_letters,
            own,
            (Some(&self.klv), limits.memory.clone()),
        )
        .map_err(|e| {
            if e.is::<MemoryRefused>() {
                limits.stop_refused()
            } else {
                e
            }
        })?;
        sub.helpers = helpers;
        Ok(sub)
    }

    // the solver take_sub gave, kept again in its box
    #[inline(always)]
    fn keep_sub(&mut self, sub: Self) {
        *self.kept_sub = Some(sub.into_kept());
    }

    #[inline(always)]
    fn take_mg(
        &mut self,
        limits: &BagLimits,
    ) -> error::Returns<movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>> {
        let mut mg = match self.kept_mg.take() {
            Some(mg) => mg,
            None => {
                movegen::KurniaMoveGenerator::new_within(&self.game_config, limits.memory.clone())
                    .ok_or_else(|| limits.stop_refused())?
            }
        };
        mg.begin_within(limits.memory.clone());
        Ok(mg)
    }

    #[inline]
    fn take_both(
        &mut self,
        limits: &BagLimits,
    ) -> error::Returns<(Self, movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>)> {
        let sub = self.take_sub(limits)?;
        match self.take_mg(limits) {
            Ok(mg) => Ok((sub, mg)),
            Err(e) => {
                self.keep_sub(sub);
                Err(e)
            }
        }
    }

    // the player whose moves form only words of words (its own lexicon, as a
    // graph without the words it does not know), or none: every player plays
    // the solver's graph. Its table's values hold only for the setting they
    // were found with, so a table is kept for one setting
    pub fn set_their_words(&mut self, their: Option<(u8, &movegen::Vocab<N>)>) {
        let rules = self.game_config.game_rules().clone();
        match (their, &mut self.their_words) {
            (Some((player, words)), Some(kept)) => {
                kept.player = player;
                kept.words.clone_from(words);
                kept.rules = rules;
                kept.set = true;
            }
            (Some((player, words)), None) => {
                self.their_words = Some(Box::new(TheirWords {
                    player,
                    words: words.clone(),
                    rules,
                    checker: crate::move_filter::LimitedVocabChecker::new(),
                    set: true,
                }));
            }
            (None, Some(kept)) => kept.set = false,
            (None, None) => {}
        }
    }

    // set the position to solve, with no scoreless turns before it; the table
    // keeps what it knows, which holds for any position of the same game and
    // lexicon
    pub fn init<const PLAYERS: usize>(&mut self, board_tiles: &[u8], racks: [&[u8]; PLAYERS]) {
        const { assert!(!TWO_PLAYERS || PLAYERS == 2) };
        self.init_after_scoreless_turns(board_tiles, racks, 0, 0);
    }

    // as init, after this many passes and this many scoreless turns (the
    // zeros, which count the passes too) as the game counts them: a line of
    // the search ends when they reach the config's counts
    pub fn init_after_scoreless_turns<const PLAYERS: usize>(
        &mut self,
        board_tiles: &[u8],
        racks: [&[u8]; PLAYERS],
        passes: u16,
        zeros: u16,
    ) {
        const { assert!(!TWO_PLAYERS || PLAYERS == 2) };
        self.init_players_after_scoreless_turns(board_tiles, racks.into_iter(), passes, zeros);
    }

    pub fn init_players_after_scoreless_turns<'r>(
        &mut self,
        board_tiles: &[u8],
        racks: impl ExactSizeIterator<Item = &'r [u8]>,
        passes: u16,
        zeros: u16,
    ) {
        self.board_tiles.clear();
        self.board_tiles.extend_from_slice(board_tiles);
        if !TWO_PLAYERS {
            self.player_racks.resize_with(racks.len(), Vec::new);
        }
        let held = if TWO_PLAYERS {
            &mut self.racks[..]
        } else {
            &mut self.player_racks[..]
        };
        for (rack, from) in held.iter_mut().zip(racks) {
            rack.clear();
            rack.extend_from_slice(from);
        }
        self.scoreless = scoreless_counts([passes, zeros]);
        self.work_buffer.refutations.clear();
    }

    #[inline(always)]
    fn root_key(&self, player_idx: u8, scoreless: Scoreless) -> u64 {
        self.node_key(player_idx, scoreless) ^ self.root_moves.as_ref().map_or(0, |root| root.key)
    }

    #[inline(always)]
    fn allows_pass(&self, root: bool) -> bool {
        !root || self.root_moves.as_ref().is_none_or(|moves| moves.pass)
    }

    // reset the position searched to the one to solve, computing its key
    // afresh
    #[inline]
    fn reset_position(&mut self) {
        let alphabet = self.game_config.alphabet();
        let work_buffer = &mut self.work_buffer;
        work_buffer.board_tiles.clone_from(&self.board_tiles);
        work_buffer.key = 0;
        for (square, &tile) in work_buffer.board_tiles.iter().enumerate() {
            if tile != 0 {
                work_buffer.key ^= square_key(square, tile);
            }
        }
        let players = players_of::<TWO_PLAYERS, _>(&self.racks, &self.player_racks).len();
        if !TWO_PLAYERS {
            work_buffer.player_racks.resize_with(players, Vec::new);
            work_buffer.player_scores.resize(players, 0);
            work_buffer.gains.clear();
            work_buffer.gains.resize(players, 0);
            work_buffer.key ^= zobrist(ROOT_PLAYER | u64::from(work_buffer.root_player));
        }
        for player in 0..players {
            let player = player as u8;
            let rack = player_of_mut::<TWO_PLAYERS, _>(
                &mut work_buffer.racks,
                &mut work_buffer.player_racks,
                player,
            );
            rack.clone_from(player_of::<TWO_PLAYERS, _>(
                &self.racks,
                &self.player_racks,
                player,
            ));
            rack.sort_unstable();
            for (i, &tile) in rack.iter().enumerate() {
                let count = rack[..i].iter().rev().take_while(|&&t| t == tile).count();
                work_buffer.key ^= rack_step(player, tile, count);
            }
            let score = alphabet.scaled_rack_score(rack).raw();
            *player_of_mut::<TWO_PLAYERS, _>(
                &mut work_buffer.rack_scores,
                &mut work_buffer.player_scores,
                player,
            ) = score;
        }
        if let Some(lane_pool) = work_buffer.dealt_pool() {
            let dim = self.game_config.board_layout().dim();
            lane_pool.reset_slots(dim.rows as usize + dim.cols as usize);
        }
    }

    // the scoreless turns before the position to solve, as its search starts:
    // where the game's last turn was a pass (its passes above none), the
    // mover's pass answers it, else the counts
    #[inline(always)]
    fn entering(&self) -> Scoreless {
        if TWO_PLAYERS && self.scoreless[0] > 0 {
            Scoreless::Answering
        } else {
            Scoreless::Counted {
                passes: self.scoreless[0],
                zeros: self.scoreless[1],
            }
        }
    }

    // the key of the position searched with player_idx to move and these
    // scoreless turns before it
    #[inline(always)]
    fn node_key(&self, player_idx: u8, scoreless: Scoreless) -> u64 {
        if !TWO_PLAYERS {
            return self.work_buffer.key ^ player_to_move_key(player_idx) ^ scoreless.key();
        }
        let mut key = self.work_buffer.key;
        if player_idx != 0 {
            key ^= zobrist(SECOND_TO_MOVE);
        }
        key ^ scoreless.key()
    }

    fn placement_key(&self, key: u64, mover: u8, play: &movegen::Play, counts: &mut [u8]) -> u64 {
        let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } = play
        else {
            unreachable!();
        };
        let strider = self.game_config.board_layout().dim().lane(*down, *lane);
        let mut key = key;
        for (i, &tile) in (*idx..).zip(word.iter()).filter(|(_, tile)| **tile != 0) {
            let held = held_tile(tile);
            let count = &mut counts[usize::from(held)];
            *count -= 1;
            key ^= square_key(strider.at_in_lane(i), tile);
            key ^= rack_step(mover, held, usize::from(*count));
        }
        for &tile in word.iter().filter(|&&tile| tile != 0) {
            counts[usize::from(held_tile(tile))] += 1;
        }
        key
    }

    // whether a pass at a node with these scoreless turns before it ends the
    // line, on the position searched
    #[inline(always)]
    fn pass_ends_the_line(&self, scoreless: Scoreless) -> bool {
        (!TWO_PLAYERS
            && matches!(scoreless, Scoreless::Counted { passes, .. }
                if usize::from(passes) + 1 >= self.player_racks.len()))
            || scoreless.a_pass_ends(&self.game_config, &self.work_buffer.board_tiles)
    }

    #[inline(always)]
    fn after_pass(&self, scoreless: Scoreless) -> Scoreless {
        match scoreless {
            _ if TWO_PLAYERS => Scoreless::Answering,
            Scoreless::Counted { passes, zeros } => Scoreless::Counted {
                passes: passes.saturating_add(1),
                zeros: zeros.saturating_add(1),
            },
            Scoreless::Answering => Scoreless::Counted {
                passes: 1,
                zeros: 1,
            },
        }
    }

    #[inline(always)]
    fn next_player(&self, player_idx: u8) -> u8 {
        if TWO_PLAYERS {
            player_idx ^ 1
        } else {
            ((player_idx as usize + 1) % self.player_racks.len()) as u8
        }
    }

    #[inline(always)]
    fn side_changes(&self, player_idx: u8) -> bool {
        let root = self.work_buffer.root_player;
        TWO_PLAYERS || (player_idx == root) != (self.next_player(player_idx) == root)
    }

    #[inline(always)]
    fn credit(valuation: equity::Equity) -> equity::Equity {
        if TWO_PLAYERS {
            valuation
        } else {
            equity::Equity::ZERO
        }
    }

    #[inline(always)]
    fn after_reply(
        &self,
        player_idx: u8,
        credit: equity::Equity,
        reply: equity::Equity,
    ) -> equity::Equity {
        if self.side_changes(player_idx) {
            credit.finite_sub(reply)
        } else {
            reply
        }
    }

    #[inline(always)]
    fn reply_window(
        &self,
        player_idx: u8,
        credit: equity::Equity,
        alpha: equity::Equity,
        beta: equity::Equity,
    ) -> (equity::Equity, equity::Equity) {
        if self.side_changes(player_idx) {
            (
                subtract_window_bound(credit, beta),
                subtract_window_bound(credit, alpha),
            )
        } else {
            (alpha, beta)
        }
    }

    #[inline(always)]
    fn players_end_value(&self, player_idx: u8, out: Option<(u8, i32)>) -> equity::Equity {
        let work_buffer = &self.work_buffer;
        let root = work_buffer.root_player as usize;
        let scores = &work_buffer.player_scores;
        let racks: i32 = scores.iter().sum();
        let end = |player: usize| match out {
            Some((out, score)) if out as usize == player => {
                work_buffer.gains[player] + score + racks - scores[player]
            }
            _ => work_buffer.gains[player] - scores[player],
        };
        let most = (0..work_buffer.gains.len())
            .filter(|&player| player != root)
            .map(end)
            .max()
            .unwrap_or(0);
        let value = equity::Equity::new(end(root) - most);
        if player_idx as usize == root {
            value
        } else {
            -value
        }
    }

    #[inline(always)]
    fn out_value(&self, player_idx: u8, candidate: &Candidate) -> equity::Equity {
        if TWO_PLAYERS {
            return candidate.valuation;
        }
        let score = match &candidate.play {
            movegen::Play::Place { score, .. } => score.raw(),
            movegen::Play::Exchange { .. } => 0,
        };
        self.players_end_value(player_idx, Some((player_idx, score)))
    }

    #[inline(always)]
    fn add_gain(&mut self, player_idx: u8, points: i32) {
        let work_buffer = &mut self.work_buffer;
        let root = work_buffer.root_player;
        work_buffer.key ^= player_gains_key(&work_buffer.gains, root);
        work_buffer.gains[player_idx as usize] += points;
        work_buffer.key ^= player_gains_key(&work_buffer.gains, root);
    }

    // play player_idx's move on the position searched
    #[inline(always)]
    fn place(&mut self, player_idx: u8, play: &movegen::Play) {
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = play
        {
            if !TWO_PLAYERS {
                self.add_gain(player_idx, score.raw());
            }
            if self.work_buffer.dealt_pool().is_some() {
                let (rows, cols) = self.zone_lanes(play);
                let num_rows = self.game_config.board_layout().dim().rows as usize;
                if let Some(lane_pool) = self.work_buffer.lane_pool() {
                    lane_pool.stale(rows, cols, num_rows);
                }
            }
            let strider = self.game_config.board_layout().dim().lane(*down, *lane);
            let alphabet = self.game_config.alphabet();
            let work_buffer = &mut self.work_buffer;
            let rack = player_of_mut::<TWO_PLAYERS, _>(
                &mut work_buffer.racks,
                &mut work_buffer.player_racks,
                player_idx,
            );
            for (i, &tile) in (*idx..).zip(word.iter()) {
                if tile != 0 {
                    let square = strider.at_in_lane(i);
                    work_buffer.board_tiles[square] = tile;
                    work_buffer.key ^= square_key(square, tile);
                    let held = held_tile(tile);
                    let at = rack.partition_point(|&t| t < held);
                    let count = rack[at..].iter().take_while(|&&t| t == held).count();
                    work_buffer.key ^= rack_step(player_idx, held, count - 1);
                    rack.remove(at);
                    *player_of_mut::<TWO_PLAYERS, _>(
                        &mut work_buffer.rack_scores,
                        &mut work_buffer.player_scores,
                        player_idx,
                    ) -= alphabet.scaled_score(held).raw();
                }
            }
        }
    }

    // take player_idx's move back from the position searched
    #[inline(always)]
    fn unplace(&mut self, player_idx: u8, play: &movegen::Play) {
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = play
        {
            if !TWO_PLAYERS {
                self.add_gain(player_idx, -score.raw());
            }
            let strider = self.game_config.board_layout().dim().lane(*down, *lane);
            let alphabet = self.game_config.alphabet();
            let work_buffer = &mut self.work_buffer;
            let rack = player_of_mut::<TWO_PLAYERS, _>(
                &mut work_buffer.racks,
                &mut work_buffer.player_racks,
                player_idx,
            );
            for (i, &tile) in (*idx..).zip(word.iter()) {
                if tile != 0 {
                    let square = strider.at_in_lane(i);
                    work_buffer.board_tiles[square] = 0;
                    work_buffer.key ^= square_key(square, tile);
                    let held = held_tile(tile);
                    let at = rack.partition_point(|&t| t < held);
                    let count = rack[at..].iter().take_while(|&&t| t == held).count();
                    work_buffer.key ^= rack_step(player_idx, held, count);
                    rack.insert(at, held);
                    *player_of_mut::<TWO_PLAYERS, _>(
                        &mut work_buffer.rack_scores,
                        &mut work_buffer.player_scores,
                        player_idx,
                    ) += alphabet.scaled_score(held).raw();
                }
            }
            if let Some(lane_pool) = work_buffer.dealt_pool() {
                lane_pool.unstale();
            }
        }
    }

    // place player_idx's move at place found of ply's list, the list set aside
    // while it is placed (place reads no list)
    #[inline(always)]
    fn place_listed(&mut self, player_idx: u8, ply: usize, found: usize) {
        let list = std::mem::take(&mut self.work_buffer.lists[ply]);
        self.place(player_idx, &list[found].play);
        self.work_buffer.lists[ply] = list;
    }

    // unplace player_idx's move at place found of ply's list, as place_listed
    // places it
    #[inline(always)]
    fn unplace_listed(&mut self, player_idx: u8, ply: usize, found: usize) {
        let list = std::mem::take(&mut self.work_buffer.lists[ply]);
        self.unplace(player_idx, &list[found].play);
        self.work_buffer.lists[ply] = list;
    }

    // the value for player_idx if both players pass now, each losing their
    // rack
    #[inline(always)]
    fn both_pass_value(&self, player_idx: u8) -> equity::Equity {
        if !TWO_PLAYERS {
            return self.players_end_value(player_idx, None);
        }
        let rack_scores = &self.work_buffer.rack_scores;
        equity::Equity::new(rack_scores[player_idx as usize ^ 1] - rack_scores[player_idx as usize])
    }

    // both_pass_value for the other player after player_idx plays the move at
    // place found of ply's list, as placing it would leave the rack scores
    #[inline(always)]
    fn both_pass_value_after(&self, player_idx: u8, ply: usize, found: usize) -> equity::Equity {
        let alphabet = self.game_config.alphabet();
        let rack_scores = &self.work_buffer.rack_scores;
        let mut mover = rack_scores[player_idx as usize];
        if let movegen::Play::Place { word, .. } = &self.work_buffer.lists[ply][found].play {
            for &tile in word.iter().filter(|&&t| t != 0) {
                mover -= alphabet.scaled_score(held_tile(tile)).raw();
            }
        }
        equity::Equity::new(mover - rack_scores[player_idx as usize ^ 1])
    }

    // the ceiling on what player_idx's last tile adds after their move from
    // this ply (its zone set there): the larger of the both-pass value and
    // that tile's highest single placement with the opponent's rack counted
    // double. Placements on lanes the move left alone are read from this ply's
    // list, made before the move; zone lanes are generated only when the best
    // found so far, the both-pass value included, is at or under need
    #[inline(always)]
    fn one_tile_bound(
        &mut self,
        ply: usize,
        player_idx: u8,
        need: equity::Equity,
    ) -> error::Returns<equity::Equity> {
        let (rows, cols) = self.work_buffer.zones[ply];
        let work_buffer = &mut self.work_buffer;
        let left = work_buffer.racks[player_idx as usize][0];
        let out_bonus = 2 * work_buffer.rack_scores[player_idx as usize ^ 1];
        let mut best = work_buffer.rack_scores[player_idx as usize ^ 1]
            - work_buffer.rack_scores[player_idx as usize];
        // not set aside with a stopped pass's lists, so grown on its own
        if work_buffer.singles.len() <= ply {
            work_buffer.singles.resize_with(ply + 1, Default::default);
        }
        let list = &work_buffer.lists[ply];
        let (of, singles) = &mut work_buffer.singles[ply];
        if *of != work_buffer.serials[ply] {
            singles.clear();
            for (index, candidate) in list.iter().enumerate() {
                if candidate.placed == 1 {
                    singles.push(u32::try_from(index)?);
                }
            }
            *of = work_buffer.serials[ply];
            // highest score first, so the read stops at the first it takes
            singles.sort_unstable_by_key(|&at| {
                std::cmp::Reverse(match &list[at as usize].play {
                    movegen::Play::Place { score, .. } => *score,
                    movegen::Play::Exchange { .. } => equity::Equity::NEG_INFINITY,
                })
            });
        }
        for &at in singles.iter() {
            let candidate = &list[at as usize];
            // a move placing one tile, whose word alone is read for it
            if let movegen::Play::Place {
                down,
                lane,
                word,
                score,
                ..
            } = &candidate.play
                && (if *down { cols } else { rows }) >> lane & 1 == 0
                && let Some(&tile) = word.iter().find(|&&t| t != 0)
                && held_tile(tile) == left
            {
                best = best.max(score.raw() + out_bonus);
                break;
            }
        }
        if equity::Equity::new(best) > need {
            return Ok(equity::Equity::new(best));
        }
        self.generate_bound_plays(player_idx, rows, cols, None)?;
        for valued in &self.work_buffer.movegen.plays {
            if let movegen::Play::Place { score, .. } = &valued.play {
                best = best.max(score.raw() + out_bonus);
            }
        }
        Ok(equity::Equity::new(best))
    }

    fn generate_bound_plays(
        &mut self,
        player_idx: u8,
        rows: u128,
        cols: u128,
        limit: Option<movegen::HeldBytes>,
    ) -> error::Returns<bool> {
        let work = &mut self.work_buffer;
        let started = (self.progress.is_some()).then(|| Started::now(work.clock));
        let stopped = gen_raw_lanes::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
            &mut work.movegen,
            work.run_letter_bits.as_deref(),
            &movegen::BoardSnapshot::new(
                &work.board_tiles,
                &self.game_config,
                &self.graphs,
                &self.klv,
            ),
            &work.racks[usize::from(player_idx)],
            rows,
            cols,
            limit,
        )?;
        if let Some(started) = started {
            work.dur_movegen += started.elapsed();
        }
        Ok(stopped)
    }

    fn bound_memory(&self) -> Option<movegen::HeldBytes> {
        let work = &self.work_buffer;
        work.memory_limit.as_ref().map(|memory| movegen::HeldBytes {
            memory: MemoryLimit {
                bytes: memory.bytes.saturating_add(work.table.leaving()),
                ..memory.clone()
            },
            kept: 0,
        })
    }

    fn two_tiles_bound(
        &mut self,
        ply: usize,
        player_idx: u8,
        need: i64,
    ) -> error::Returns<Option<i64>> {
        let best = self.pass_spread(player_idx);
        let start = Scoreless::Counted {
            passes: 0,
            zeros: 0,
        };
        if best > need || self.pass_ends_the_line(start) {
            return Ok(Some(best));
        }
        let before = std::mem::take(&mut self.work_buffer.lists[ply]);
        let rack = &self.work_buffer.racks[usize::from(player_idx)];
        let changed = self.work_buffer.zones[ply];
        let prior = TwoTilePlays {
            before: &before,
            changed,
            kept: [rack[0], rack[1]],
        };
        let bounded = self.pair_against_passes(player_idx, &prior, best, need);
        self.work_buffer.lists[ply] = before;
        bounded
    }

    fn pass_spread(&self, player_idx: u8) -> i64 {
        let scores = &self.work_buffer.rack_scores;
        i64::from(scores[usize::from(player_idx ^ 1)]) - i64::from(scores[usize::from(player_idx)])
    }

    fn cap_with_spread(score: equity::Equity, spread: Option<i64>) -> equity::Equity {
        spread
            .and_then(|spread| i64::from(score.raw()).checked_add(spread))
            .and_then(|total| i32::try_from(total).ok())
            .map(equity::Equity::new)
            .filter(|equity| equity.is_finite())
            .unwrap_or(equity::Equity::INFINITY)
    }

    fn pair_against_passes(
        &mut self,
        player_idx: u8,
        prior: &TwoTilePlays<'_>,
        best: i64,
        need: i64,
    ) -> error::Returns<Option<i64>> {
        let out = 2 * i64::from(self.work_buffer.rack_scores[usize::from(player_idx ^ 1)]);
        let alphabet = self.game_config.alphabet();
        for play in prior.unchanged() {
            let movegen::Play::Place { word, score, .. } = play else {
                unreachable!();
            };
            let mut tiles = word.iter().copied().filter(|&tile| tile != 0);
            let first = tiles.next().unwrap();
            let tail = if tiles.next().is_some() {
                out
            } else {
                best + i64::from(alphabet.scaled_score(held_tile(first)).raw())
            };
            let spread = i64::from(score.raw()) + tail;
            if spread > need {
                return Ok(Some(spread));
            }
        }
        let (rows, cols) = prior.changed;
        if self.generate_bound_plays(player_idx, rows, cols, self.bound_memory())? {
            return Ok(None);
        }
        let mut spare = std::mem::take(&mut self.work_buffer.two_tile_plays);
        std::mem::swap(&mut spare, &mut self.work_buffer.movegen.plays);
        let plays = || {
            prior
                .unchanged()
                .chain(spare.iter().map(|placed| &placed.play))
        };
        let bounded = self.best_against_passes(player_idx, plays, best, need);
        self.work_buffer.two_tile_plays = spare;
        bounded
    }

    fn best_against_passes<'p, I: Iterator<Item = &'p movegen::Play>>(
        &mut self,
        player_idx: u8,
        plays: impl Fn() -> I,
        mut best: i64,
        need: i64,
    ) -> error::Returns<Option<i64>> {
        let out = 2 * i64::from(self.work_buffer.rack_scores[usize::from(player_idx ^ 1)]);
        let start = Scoreless::Counted {
            passes: 0,
            zeros: 0,
        };
        for play in plays() {
            let movegen::Play::Place { word, score, .. } = play else {
                continue;
            };
            let score = i64::from(score.raw());
            let mut tiles = word.iter().copied().filter(|&tile| tile != 0);
            if tiles.next().is_none() {
                continue;
            }
            if tiles.next().is_some() {
                best = best.max(score + out);
            } else {
                let (rows, cols) = self.zone_lanes(play);
                self.place(player_idx, play);
                best = best.max(score + self.pass_spread(player_idx));
                if best <= need && !self.pass_ends_the_line(start.clone()) {
                    let left = self.work_buffer.racks[usize::from(player_idx)][0];
                    for other in plays() {
                        if let movegen::Play::Place {
                            down,
                            lane,
                            word,
                            score: after,
                            ..
                        } = other
                            && (if *down { cols } else { rows }) >> lane & 1 == 0
                            && word
                                .iter()
                                .copied()
                                .filter(|&tile| tile != 0)
                                .map(held_tile)
                                .eq([left])
                        {
                            best = best.max(score + i64::from(after.raw()) + out);
                        }
                    }
                    if best <= need {
                        match self.generate_bound_plays(player_idx, rows, cols, self.bound_memory())
                        {
                            Ok(false) => {}
                            stopped => {
                                self.unplace(player_idx, play);
                                return stopped.map(|_| None);
                            }
                        }
                        for after in &self.work_buffer.movegen.plays {
                            if let movegen::Play::Place { score: after, .. } = &after.play {
                                best = best.max(score + i64::from(after.raw()) + out);
                            }
                        }
                    }
                }
                self.unplace(player_idx, play);
            }
            if best > need {
                break;
            }
        }
        Ok(Some(best))
    }

    // the rows and columns whose moves a move can change, on the position
    // searched before it is made
    #[inline(always)]
    fn zone_lanes(&self, play: &movegen::Play) -> (u128, u128) {
        let dim = self.game_config.board_layout().dim();
        zone::zone_lanes_on_board(
            dim,
            &zone::footprint_on_board(dim, &self.work_buffer.board_tiles, play).zone,
        )
    }

    // a child of ply's node about to be entered: that node's plays out, kept
    // while its list is the one they were found for, and the lists generated
    // so far, past which the child's own list is numbered
    #[inline(always)]
    fn enter_outs(&mut self, ply: usize) {
        let work_buffer = &mut self.work_buffer;
        if work_buffer.outs.len() <= ply {
            work_buffer.outs.resize_with(ply + 1, Default::default);
        }
        let outs = &mut work_buffer.outs[ply];
        if outs.of != work_buffer.serials[ply] {
            outs.of = work_buffer.serials[ply];
            outs.len = 0;
        }
        outs.floor = work_buffer.generated;
    }

    // the move ply's node searched below it taken back: the opponent's plays
    // out in the reply's list, when the reply generated one, kept among the
    // node's highest-scoring few when each is a play out on the node's own
    // position too, at the same score: the move filled no square of its zone
    // there, nor any square it plays through
    #[inline]
    fn harvest_outs(&mut self, ply: usize, depth: i8, play: &movegen::Play) {
        let work_buffer = &mut self.work_buffer;
        if ply == 0 || depth < 2 {
            return;
        }
        let Some(outs) = work_buffer.outs.get(ply) else {
            return;
        };
        if outs.of != work_buffer.serials[ply]
            || (work_buffer.serials.get(ply + 1)).is_none_or(|&serial| serial <= outs.floor)
        {
            return;
        }
        let dim = self.game_config.board_layout().dim();
        let board = &work_buffer.board_tiles[..];
        let fills = zone::footprint_on_board(dim, board, play).fills;
        let outs = &mut work_buffer.outs[ply];
        for candidate in work_buffer.lists[ply + 1].iter() {
            if !candidate.plays_out {
                continue;
            }
            let movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } = &candidate.play
            else {
                continue;
            };
            if outs.len == OUT_SLOTS && outs.slots[OUT_SLOTS - 1].score >= *score {
                continue;
            }
            if (outs.slots[..outs.len]).iter().any(|out| {
                out.down == *down && out.lane == *lane && out.idx == *idx && out.score == *score
            }) {
                continue;
            }
            let strider = dim.lane(*down, *lane);
            if (*idx..)
                .zip(word.iter())
                .any(|(i, &tile)| tile == 0 && board[strider.at_in_lane(i)] == 0)
            {
                continue;
            }
            let zone = zone::footprint_on_board(dim, board, &candidate.play).zone;
            if zone.meets(&fills) {
                continue;
            }
            let at = (outs.slots[..outs.len]).partition_point(|out| out.score >= *score);
            let end = outs.len.min(OUT_SLOTS - 1);
            outs.slots[at..=end].rotate_right(1);
            outs.slots[at] = Out {
                score: *score,
                zone,
                down: *down,
                lane: *lane,
                idx: *idx,
            };
            outs.len = (outs.len + 1).min(OUT_SLOTS);
        }
    }

    // the cap on player_idx's move from ply before it is placed: by the
    // highest-scoring play out the node keeps that the move filled no square
    // of the zone of (fills), its score minus that play's score minus twice
    // the rack the mover keeps; with its slot, when no higher than alpha
    #[inline(always)]
    fn out_cap(
        &self,
        ply: usize,
        player_idx: u8,
        score: equity::Equity,
        alpha: equity::Equity,
        fills: &zone::Squares,
        play: &movegen::Play,
    ) -> Option<(usize, equity::Equity)> {
        let work_buffer = &self.work_buffer;
        let outs = work_buffer.outs.get(ply)?;
        if outs.of != work_buffer.serials[ply] {
            return None;
        }
        let k = (outs.slots[..outs.len])
            .iter()
            .position(|out| !out.zone.meets(fills))?;
        let movegen::Play::Place { word, .. } = play else {
            return None;
        };
        let alphabet = self.game_config.alphabet();
        let spent: i32 = word
            .iter()
            .filter(|&&tile| tile != 0)
            .map(|&tile| alphabet.scaled_score(held_tile(tile)).raw())
            .sum();
        let kept = work_buffer.rack_scores[player_idx as usize] - spent;
        let reply = outs.slots[k]
            .score
            .finite_add(equity::Equity::new(2 * kept));
        let cap = score.finite_sub(reply);
        (cap <= alpha).then_some((k, cap))
    }

    // a debug build's check of a skip (out_cap), the move placed: the play out
    // is one of the opponent's on the position after it, at its score, and,
    // for the first few skips of a solver, a solve of the reply from there
    // values the move at no more than the cap; true, as it asserts the rest
    #[inline(never)]
    fn check_out_skip(
        &mut self,
        ply: usize,
        player_idx: u8,
        k: usize,
        score: equity::Equity,
        cap: equity::Equity,
    ) -> error::Returns<bool> {
        let out = self.work_buffer.outs[ply].slots[k].clone();
        let other = player_idx ^ 1;
        let work_buffer = &mut self.work_buffer;
        gen_raw_lanes::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
            &mut work_buffer.movegen,
            work_buffer.run_letter_bits.as_deref(),
            &movegen::BoardSnapshot::new(
                &work_buffer.board_tiles,
                &self.game_config,
                &self.graphs,
                &self.klv,
            ),
            &work_buffer.racks[other as usize],
            !0,
            !0,
            None,
        )?;
        let held = work_buffer.racks[other as usize].len();
        assert!(
            work_buffer.movegen.plays.iter().any(|valued| matches!(
                &valued.play,
                movegen::Play::Place { down, lane, idx, word, score }
                    if *down == out.down && *lane == out.lane && *idx == out.idx
                        && *score == out.score
                        && word.iter().filter(|&&tile| tile != 0).count() == held
            )),
            "a skip's play out is not the opponent's after the move"
        );
        if work_buffer.out_checks >= 16 {
            return Ok(true);
        }
        work_buffer.out_checks += 1;
        // the replies' solver, kept from one check to the next
        let mut reply = match self.kept_reply.take() {
            Some(mut reply) => {
                reply.renew_for_another_solve(None);
                reply
            }
            None => Box::new(
                Self::with_rules(
                    &self.game_config,
                    &self.graphs,
                    self.run_letters.of(self.graphs.words()).unwrap(),
                    movegen::KurniaMoveGenerator::new_in(&self.game_config),
                )
                .unwrap(),
            ),
        };
        // the reply skips too, but solves no replies of its own to check its
        // skips, lest the checks nest
        reply.work_buffer.out_checks = u32::MAX;
        let work_buffer = &self.work_buffer;
        reply.init(
            &work_buffer.board_tiles,
            [&work_buffer.racks[0], &work_buffer.racks[1]],
        );
        let replied = reply.solve(other, &mut None)?;
        self.kept_reply = Some(reply);
        assert!(
            score - replied <= cap,
            "a skipped move is worth {} past its cap {cap}",
            score - replied
        );
        Ok(true)
    }

    // a root's requested placements. Two plies down makes its own list since
    // the requested placements cannot supply all the unchanged lanes
    fn generate_root(&mut self, player_idx: u8, keeps: bool) -> error::Returns<()> {
        let Some(root) = &self.root_moves else {
            return self.generate(0, player_idx, keeps);
        };
        let work = &mut self.work_buffer;
        work.begin_list(0);
        work.keeps[0] = false;
        let list = &mut work.lists[0];
        let order = &mut work.orders[0];
        list.clear();
        order.clear();
        let places = root.plays.len() - usize::from(root.pass);
        if list.try_reserve(places).is_err() || order.try_reserve(places).is_err() {
            work.movegen_cut = true;
            return Ok(());
        }
        let rack_len =
            player_of::<TWO_PLAYERS, _>(&work.racks, &work.player_racks, player_idx).len();
        let bonus = out_bonus::<TWO_PLAYERS>(&work.rack_scores, &work.player_scores, player_idx);
        for play in &root.plays {
            if let movegen::Play::Place { word, .. } = play {
                let placed = word.iter().filter(|&&tile| tile != 0).count();
                add_placement(list, order, play, 0, placed, rack_len, bonus)?;
            }
        }
        work.movegen_cut = work.memory_passed();
        Ok(())
    }

    // generate player_idx's moves that place tiles (a pass is searched on its
    // own) on the position searched, into this ply's list, and their keys,
    // unsorted, into its orders. Below the first two plies, only the zones of
    // the previous two moves are generated afresh, and the mover's moves on
    // other lanes are copied from the list of their previous turn if the rack
    // still has those tiles; of the lanes only the move two plies up changed,
    // those an earlier reply to the same list found are copied from it. With
    // keeps, the moves record rack places for reuse two plies down
    #[inline]
    fn generate(&mut self, ply: usize, player_idx: u8, keeps: bool) -> error::Returns<()> {
        let work_buffer = &mut self.work_buffer;
        work_buffer.begin_list(ply);
        let leaving = work_buffer.table.leaving();
        let limit = work_buffer
            .memory_limit
            .as_ref()
            .map(|limit| movegen::HeldBytes {
                memory: MemoryLimit {
                    bytes: limit.bytes.saturating_add(leaving),
                    ..limit.clone()
                },
                kept: work_buffer.held_kept,
            });
        let kept_from = ply >= 2 && work_buffer.keeps[ply - 2];
        work_buffer.keeps[ply] = keeps;
        let (rows, cols) = if kept_from {
            let (rows, cols) = work_buffer.zones[ply - 2];
            let (replied_rows, replied_cols) = work_buffer.zones[ply - 1];
            (rows | replied_rows, cols | replied_cols)
        } else {
            (!0, !0)
        };
        let spent = if kept_from {
            work_buffer.spent[ply - 2]
        } else {
            0
        };
        // the lanes only the move two plies up changed, and of those, the ones
        // an earlier reply to the same list found
        let (only_rows, only_cols, copy_rows, copy_cols) = if kept_from {
            let (rows, cols) = work_buffer.zones[ply - 2];
            let (replied_rows, replied_cols) = work_buffer.zones[ply - 1];
            let (only_rows, only_cols) = (rows & !replied_rows, cols & !replied_cols);
            let parent = work_buffer.serials[ply - 1];
            let siblings = &mut work_buffer.siblings[ply];
            if siblings.of != parent {
                siblings.of = parent;
                siblings.rows = 0;
                siblings.cols = 0;
                siblings.moves.clear();
            }
            let (copy_rows, copy_cols) = (only_rows & siblings.rows, only_cols & siblings.cols);
            (only_rows, only_cols, copy_rows, copy_cols)
        } else {
            (0, 0, 0, 0)
        };
        #[cfg(test)]
        {
            work_buffer.copied += (copy_rows.count_ones() + copy_cols.count_ones()) as usize;
        }
        let (walk_rows, walk_cols) = (rows & !copy_rows, cols & !copy_cols);
        let walks = walk_rows != 0 || walk_cols != 0;
        // inside a search with tiles in the bag (LanePool), each lane to walk
        // takes its moves from its key's list, the pool's walk made into one
        // the second time the key is met (the first is the rack's walk); where
        // the memory limit or the pool's budget leaves no room for a list (or
        // the limit for the keys walked once), every lane is walked with the
        // rack, as outside one. The lean arm pools nothing, so its builds
        // carry no pool
        let mut pooled = walks && {
            let rack = player_of::<TWO_PLAYERS, _>(
                &work_buffer.racks,
                &work_buffer.player_racks,
                player_idx,
            );
            Arm::<LEAN>::parts(&mut work_buffer.pool).is_some_and(|parts| {
                let lane_pool = &mut parts.lanes;
                !lane_pool.deal.pool.is_empty()
                    && rack.len() <= self.game_config.rack_size() as usize
                    && within(rack, &lane_pool.deal.pool)
                    && lane_pool.sees_within(work_buffer.memory_limit.clone())
            })
        };
        let (mut rack_rows, mut rack_cols) = (0u128, 0u128);
        if pooled
            && let Some(PoolParts {
                lanes: lane_pool,
                walker: pool_walker,
                ..
            }) = Arm::<LEAN>::parts(&mut work_buffer.pool)
        {
            let dim = self.game_config.board_layout().dim();
            let num_rows = dim.rows as usize;
            let board = &work_buffer.board_tiles[..];
            let board_empty = || !board.iter().any(|&tile| tile != 0);
            lane_pool.fresh.clear();
            for (mask, lanes, base, down) in [
                (walk_rows, dim.rows, 0, false),
                (walk_cols, dim.cols, num_rows, true),
            ] {
                for lane in 0..lanes {
                    if mask >> lane & 1 == 0 {
                        continue;
                    }
                    let slot = base + lane as usize;
                    if lane_pool.slot_lists[slot] != NO_LIST {
                        debug_assert!(
                            lane_pool.slot_keys[slot]
                                == lane_key(board, dim, board_empty(), down, lane)
                        );
                        continue;
                    }
                    let key = lane_key(board, dim, board_empty(), down, lane);
                    #[cfg(debug_assertions)]
                    {
                        // the lane after the lanes first met, kept only as the
                        // first of its key
                        let first_lanes = &mut lane_pool.first_lanes;
                        let start = first_lanes.len();
                        let mut fits = true;
                        lane_bytes(board, dim, board_empty(), down, lane, |byte| {
                            fits &= first_lanes.try_reserve(1).is_ok();
                            if fits {
                                first_lanes.push(byte);
                            }
                        });
                        let met = start..first_lanes.len();
                        if let Some(first) = lane_pool.lanes.get(&key) {
                            assert!(
                                !fits || first_lanes[first.clone()] == first_lanes[met],
                                "two lanes' keys clash"
                            );
                            first_lanes.truncate(start);
                        } else if fits && lane_pool.lanes.try_reserve(1).is_ok() {
                            lane_pool.lanes.insert(key, met);
                        } else {
                            first_lanes.truncate(start);
                        }
                    }
                    lane_pool.slot_keys[slot] = key;
                    match lane_pool.keys.get(key) {
                        Some(list) => lane_pool.slot_lists[slot] = list,
                        None if lane_pool.sighted(key) => lane_pool.fresh.push(slot as u16),
                        None if down => rack_cols |= 1 << lane,
                        None => rack_rows |= 1 << lane,
                    }
                }
            }
            if !lane_pool.fresh.is_empty() {
                let (mut new_rows, mut new_cols) = (0u128, 0u128);
                for &slot in &lane_pool.fresh {
                    if (slot as usize) < num_rows {
                        new_rows |= 1 << slot;
                    } else {
                        new_cols |= 1 << (slot as usize - num_rows);
                    }
                }
                let t1 = (self.progress.is_some()).then(|| Started::now(work_buffer.clock));
                // its walks' rack is the whole pool, so its leaves' table is
                // held to the pool's budget, and to the bound others keep
                let dense_most = (lane_pool.deal.budget / klv::LEAVE_BYTES)
                    .min(klv::DENSE_LEAVES_MOST as usize) as u32;
                let walker = match pool_walker.take() {
                    Some((made_for, walker)) if made_for == dense_most => walker,
                    Some((_, walker)) => walker.with_dense_most(dense_most),
                    None => {
                        let memory = work_buffer.memory_limit.clone();
                        let Some(walker) =
                            movegen::KurniaMoveGenerator::new_within(&self.game_config, memory)
                        else {
                            work_buffer.movegen_cut = true;
                            return Ok(());
                        };
                        walker.with_dense_most(dense_most)
                    }
                };
                let walker = &mut pool_walker.insert((dense_most, walker)).1;
                work_buffer.movegen_cut |= gen_raw_lanes::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
                    walker,
                    work_buffer.run_letter_bits.as_deref(),
                    &movegen::BoardSnapshot::new(board, &self.game_config, &self.graphs, &self.klv),
                    &lane_pool.deal.pool,
                    new_rows,
                    new_cols,
                    limit.clone(),
                )?;
                if work_buffer.movegen_cut {
                    return Ok(());
                }
                if let Some(t1) = t1 {
                    work_buffer.dur_movegen += t1.elapsed();
                }
                pooled =
                    lane_pool.record(&walker.plays, work_buffer.memory_limit.clone(), num_rows);
            }
        }
        // the lanes met once, walked with the rack
        let racked = pooled && (rack_rows != 0 || rack_cols != 0);
        if (!pooled && walks) || racked {
            let (rack_walk_rows, rack_walk_cols) = if pooled {
                (rack_rows, rack_cols)
            } else {
                (walk_rows, walk_cols)
            };
            let t1 = (self.progress.is_some()).then(|| Started::now(work_buffer.clock));
            work_buffer.movegen_cut |= gen_raw_lanes::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
                &mut work_buffer.movegen,
                work_buffer.run_letter_bits.as_deref(),
                &movegen::BoardSnapshot::new(
                    &work_buffer.board_tiles,
                    &self.game_config,
                    &self.graphs,
                    &self.klv,
                ),
                player_of::<TWO_PLAYERS, _>(
                    &work_buffer.racks,
                    &work_buffer.player_racks,
                    player_idx,
                ),
                rack_walk_rows,
                rack_walk_cols,
                limit.clone(),
            )?;
            if work_buffer.movegen_cut {
                return Ok(());
            }
            if let Some(t1) = t1 {
                work_buffer.dur_movegen += t1.elapsed();
            }
        }
        let rack =
            player_of::<TWO_PLAYERS, _>(&work_buffer.racks, &work_buffer.player_racks, player_idx);
        let slots = keeps.then(|| RackSlots::of(rack));
        let out_bonus = out_bonus::<TWO_PLAYERS>(
            &work_buffer.rack_scores,
            &work_buffer.player_scores,
            player_idx,
        );
        let (above, here) = work_buffer.lists.split_at_mut(ply);
        let list = &mut here[0];
        let ordered = &mut work_buffer.orders[ply];
        let siblings = &mut work_buffer.siblings[ply];
        list.clear();
        ordered.clear();
        // a player that knows only its own lexicon's words lists no other
        // move: push answers whether it listed the move
        let board_snapshot = &movegen::BoardSnapshot::new(
            &work_buffer.board_tiles,
            &self.game_config,
            &self.graphs,
            &self.klv,
        );
        let mut their_words = (self.their_words.as_deref_mut())
            .filter(|their| their.set && their.player == player_idx);
        let mut push = |play: &movegen::Play, uses: u32, placed: usize| {
            if let Some(their) = their_words.as_deref_mut()
                && !their.knows(board_snapshot, play)
            {
                return Ok(false);
            }
            add_placement(list, ordered, play, uses, placed, rack.len(), out_bonus).map(|()| true)
        };
        // the lanes walked that only the move two plies up changed are kept
        // for the later replies to the same list
        let (keep_rows, keep_cols) = (only_rows & !copy_rows, only_cols & !copy_cols);
        #[cfg(debug_assertions)]
        let pool_check = &mut work_buffer.pool_check;
        #[cfg(debug_assertions)]
        {
            pool_check.from_pool.clear();
            pool_check.words.clear();
        }
        if pooled
            && let Some(PoolParts {
                lanes: lane_pool, ..
            }) = Arm::<LEAN>::parts(&mut work_buffer.pool)
        {
            // each walked lane's list: the groups whose tiles the rack holds,
            // found again only when the list differs from the last fetch's, or
            // the rack's tiles do
            let held = lane_pool.held_by(rack);
            let LanePool {
                lists,
                needs,
                ends,
                entries,
                moves,
                slot_lists,
                scans,
                ranges,
                ..
            } = lane_pool;
            let dim = self.game_config.board_layout().dim();
            let num_rows = dim.rows as usize;
            for (mask, lanes, base, keep_mask) in [
                (walk_rows & !rack_rows, dim.rows, 0, keep_rows),
                (walk_cols & !rack_cols, dim.cols, num_rows, keep_cols),
            ] {
                for lane in 0..lanes {
                    if mask >> lane & 1 == 0 {
                        continue;
                    }
                    let keep = keep_mask >> lane & 1 != 0;
                    let slot = base + lane as usize;
                    let list = slot_lists[slot];
                    let taken = &mut ranges[slot];
                    if scans[slot] != (list, held) {
                        scans[slot] = (list, held);
                        taken.clear();
                        let [first, last, mut from] = lists[list as usize];
                        for group in first as usize..last as usize {
                            let end = ends[group];
                            if fits(held, needs[group]) {
                                match taken.last_mut() {
                                    Some(range) if range.1 == from => range.1 = end,
                                    _ => taken.push((from, end)),
                                }
                            }
                            from = end;
                        }
                    }
                    for &(from, end) in taken.iter() {
                        for &id in &entries[from as usize..end as usize] {
                            let (play, placed) = &moves[id as usize];
                            let movegen::Play::Place { word, .. } = play else {
                                continue;
                            };
                            let uses =
                                (slots.as_ref()).map_or(0, |slots| slots.places(word, false));
                            if push(play, uses, *placed as usize)? && keep {
                                siblings.moves.push((play.clone(), *placed));
                            }
                            #[cfg(debug_assertions)]
                            PoolCheck::note(&mut pool_check.from_pool, &mut pool_check.words, play);
                        }
                    }
                }
            }
        }
        if (!pooled && walks) || racked {
            for valued in work_buffer.movegen.plays.iter() {
                if let movegen::Play::Place {
                    down, lane, word, ..
                } = &valued.play
                {
                    // a move's rack places are a bit a tile it places, so with
                    // them its tiles are counted without a second pass
                    let (placed, listed) = match &slots {
                        Some(slots) => {
                            let uses = slots.places(word, false);
                            debug_assert_eq!(
                                uses.count_ones() as usize,
                                word.iter().filter(|&&t| t != 0).count()
                            );
                            let listed = push(&valued.play, uses, uses.count_ones() as usize)?;
                            (uses.count_ones() as u8, listed)
                        }
                        None => {
                            let placed = word.iter().filter(|&&t| t != 0).count();
                            (placed as u8, push(&valued.play, 0, placed)?)
                        }
                    };
                    if listed && (if *down { keep_cols } else { keep_rows }) >> lane & 1 != 0 {
                        siblings.moves.push((valued.play.clone(), placed));
                    }
                    #[cfg(debug_assertions)]
                    if pooled {
                        PoolCheck::note(
                            &mut pool_check.from_pool,
                            &mut pool_check.words,
                            &valued.play,
                        );
                    }
                }
            }
        }
        // a debug build walks a pooled list's lanes with the rack again, for
        // the same moves
        #[cfg(debug_assertions)]
        if pooled {
            work_buffer.movegen_cut |= gen_raw_lanes::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
                &mut work_buffer.movegen,
                work_buffer.run_letter_bits.as_deref(),
                &movegen::BoardSnapshot::new(
                    &work_buffer.board_tiles,
                    &self.game_config,
                    &self.graphs,
                    &self.klv,
                ),
                rack,
                walk_rows,
                walk_cols,
                limit,
            )?;
            if work_buffer.movegen_cut {
                return Ok(());
            }
            let PoolCheck {
                from_pool,
                walked,
                words,
            } = pool_check;
            walked.clear();
            for valued in work_buffer.movegen.plays.iter() {
                PoolCheck::note(walked, words, &valued.play);
            }
            let seen = |noted: &Noted| {
                let &(down, lane, idx, score, start, end) = noted;
                (down, lane, idx, &words[start..end], score)
            };
            from_pool.sort_unstable_by(|a, b| seen(a).cmp(&seen(b)));
            walked.sort_unstable_by(|a, b| seen(a).cmp(&seen(b)));
            assert!(
                from_pool.len() == walked.len()
                    && (from_pool.iter().zip(walked.iter())).all(|(a, b)| seen(a) == seen(b)),
                "a lane's pool moves differ from its walk: {} against {}; rack {rack:?}; pool {:?}",
                from_pool.len(),
                walked.len(),
                Arm::<LEAN>::parts(&mut work_buffer.pool)
                    .map_or(&[][..], |parts| &parts.lanes.deal.pool)
            );
        }
        siblings.rows |= keep_rows;
        siblings.cols |= keep_cols;
        if copy_rows != 0 || copy_cols != 0 {
            for (play, placed) in &siblings.moves {
                if let movegen::Play::Place {
                    down, lane, word, ..
                } = play
                    && (if *down { copy_cols } else { copy_rows }) >> lane & 1 != 0
                {
                    let uses = (slots.as_ref()).map_or(0, |slots| slots.places(word, false));
                    push(play, uses, *placed as usize)?;
                }
            }
        }
        if kept_from {
            // off the reached lanes, the moves two plies up whose tiles the
            // rack still holds
            for kept in &above[ply - 2] {
                let movegen::Play::Place {
                    down, lane, word, ..
                } = &kept.play
                else {
                    continue;
                };
                if (if *down { cols } else { rows }) >> lane & 1 == 0 && kept.uses & spent == 0 {
                    let uses = (slots.as_ref()).map_or(0, |slots| slots.places(word, false));
                    push(&kept.play, uses, kept.uses.count_ones() as usize)?;
                }
            }
        }
        Ok(())
    }

    // the longest line from the position to solve, player_idx to move: a move
    // that does not end it places tiles and leaves the mover some, or passes;
    // a pass answering a pass ends it, as does a pass bringing the scoreless
    // turns to the config's count, and a play out. A mover holding one tile
    // can pass before and after every tile the other places, so its line can
    // run a ply longer than any a mover holding more can make; a rack with no
    // tiles can only pass, as a rack holding its last tile does short of
    // ending the game, so it counts as one tile
    #[inline(always)]
    fn longest_line(&self, player_idx: u8) -> usize {
        if !TWO_PLAYERS {
            let players = self.player_racks.len();
            let tiles: usize = self.player_racks.iter().map(Vec::len).sum();
            return (players * (tiles + 1)).min(COMPLETE as usize - 1);
        }
        let mine = self.racks[player_idx as usize].len().max(1);
        let theirs = self.racks[player_idx as usize ^ 1].len().max(1);
        (2 * (mine + theirs) + usize::from(mine == 1) - 3).min(COMPLETE as usize - 1)
    }

    // start a search of the position to solve within the limits, on the clock
    // as it stands
    #[inline(always)]
    fn begin_search(&mut self, limits: &Limits) {
        let work_buffer = &mut self.work_buffer;
        work_buffer.time_limit = limits.time;
        work_buffer.state_limit = limits.states;
        work_buffer.limit_memory(limits.memory.clone());
        work_buffer.stop_limit = limits.stop.clone();
        work_buffer.can_grow = true;
        work_buffer.searched = 0;
        work_buffer.memory_cut = false;
        work_buffer.finished = 0;
        work_buffer.root_best = NO_PLAY;
        work_buffer.answer = None;
        work_buffer.table.generation += 1;
        work_buffer.last_look = std::time::Duration::ZERO;
    }

    #[inline]
    fn run_id_loop(
        &mut self,
        player_idx: u8,
        verbose: bool,
        limits: &Limits,
        finished: Option<(i8, equity::Equity)>,
        resumable: bool,
        aspiration_window_points: NonZeroU32,
    ) -> error::Returns<Solved> {
        let limited = limits.is_limited();
        self.work_buffer.resumable = resumable && limited;
        let solved = self.run_id_loop_below(
            player_idx,
            verbose,
            limits,
            finished,
            equity::Equity::INFINITY,
            aspiration_window_points,
        );
        self.work_buffer.resumable = false;
        solved
    }

    // the search deepening depth by depth, as run_id_loop; with a finite beta,
    // each depth searched below it alone, so a value not below beta says only
    // that the position is worth that much at least
    #[inline]
    fn run_id_loop_below(
        &mut self,
        player_idx: u8,
        verbose: bool,
        limits: &Limits,
        finished: Option<(i8, equity::Equity)>,
        beta: equity::Equity,
        aspiration_window_points: NonZeroU32,
    ) -> error::Returns<Solved> {
        let mut last_valuation = None;
        let longest = self.longest_line(player_idx);
        // the deepest pass: the longest line's, or one short of it where a
        // solve to a depth stops (solve_within_to_depth)
        let deepest = longest.min(self.work_buffer.deepest as usize);
        self.begin_search(limits);
        // under a time or state limit, every depth is searched, so a stopped
        // solve answers from the latest. A memory limit rarely stops a solve
        // (the table reuses its room), so without the other two, each pass
        // after the second goes two plies deeper, up to the deepest pass
        let limited = limits.is_limited();
        let every_depth = limits.time.is_some() || limits.states.is_some();
        let mut max_depth = 0i8;
        // deepening on from a depth a solve before it finished on this table,
        // with the value found there: short of the deepest pass, to search it
        if let Some((depth, value)) = finished {
            max_depth = depth.clamp(0, deepest as i8 - 1);
            self.work_buffer.finished = max_depth;
            last_valuation = Some(value);
        }
        // whether the last pass cut no line short by its depth
        let mut complete = false;
        while (max_depth as usize) < deepest {
            max_depth = if every_depth || max_depth < 2 {
                max_depth + 1
            } else {
                (max_depth + 2).min(deepest as i8)
            };
            self.work_buffer.max_depth = max_depth;
            // the first pass always finishes, so a solve cut short still has a
            // value
            self.work_buffer.check_limits = max_depth > 1 && limited;
            self.work_buffer.nodes = 0;
            self.work_buffer.next_look = self.work_buffer.cadence;
            self.work_buffer.cut_short = false;
            // a stopped pass resumed keeps the move it proved
            if !(self.work_buffer.resumable
                && (self.work_buffer.stopped).is_some_and(|(_, _, depth, _, _)| depth == max_depth))
            {
                self.work_buffer.proven = None;
            }
            // the move a solve searches first (solve_within_first) is valued
            // at the depth before the root is searched, which a limit may stop
            let searched = if let Err(e) = self.value_first(player_idx, max_depth) {
                Err(e)
            } else if beta < equity::Equity::INFINITY {
                self.root_search(player_idx, max_depth, equity::Equity::NEG_INFINITY, beta)
            } else if let Some(last_valuation) = last_valuation
                && max_depth > 1
            {
                self.aspiration_search(
                    player_idx,
                    max_depth,
                    last_valuation,
                    aspiration_window_points,
                )
            } else {
                self.root_search(
                    player_idx,
                    max_depth,
                    equity::Equity::NEG_INFINITY,
                    equity::Equity::INFINITY,
                )
            };
            let searched = match searched {
                Ok(searched) => searched,
                // the answer is the deepest finished pass's best move and
                // value, named here because deepening by two can skip the pass
                // before and the root's table entry may since hold another
                // move; or, when the stopped pass recorded another move worth
                // more than that best (proven), that move and its value
                Err(_) if self.work_buffer.cut_short => {
                    let work_buffer = &mut self.work_buffer;
                    let best = (work_buffer.root_best != NO_PLAY)
                        .then_some(work_buffer.root_best)
                        .zip(last_valuation);
                    work_buffer.answer = work_buffer.proven.or(best);
                    return Ok(Solved {
                        value: work_buffer.answer.map(|(_, v)| v).or(last_valuation),
                        depth: work_buffer.finished,
                        exact: false,
                        partway: work_buffer.proven.map(|_| max_depth),
                        out_of_memory: work_buffer.movegen_cut || work_buffer.memory_cut,
                        out_of_memory_in_moves: work_buffer.movegen_cut
                            && work_buffer.finished == 0,
                    });
                }
                Err(e) => return Err(e),
            };
            last_valuation = Some(searched.value);
            self.work_buffer.finished = max_depth;
            self.work_buffer.root_best = self.work_buffer.pass_best;
            if self.work_buffer.in_bag.is_none() {
                // the depth's best move, read as a verbose solve reads its
                // line, for a listener that names passes
                let best = if self.names_passes && self.progress.is_some() {
                    self.first_of_pv_rooted(player_idx)?
                } else {
                    None
                };
                self.report(Some(searched.value), best)?;
            }
            if verbose {
                self.print_best_line_rooted(player_idx)?;
            }

            // no line was cut short by the depth, so the value is the
            // position's
            complete = searched.complete;
            if complete {
                break;
            }
            // a pass that ended past a limit is the last
            if (max_depth as usize) < deepest && self.past_a_limit() {
                return Ok(Solved {
                    value: Some(searched.value),
                    depth: max_depth,
                    exact: false,
                    partway: None,
                    out_of_memory: self.work_buffer.memory_cut,
                    out_of_memory_in_moves: false,
                });
            }
        }
        // the longest line's pass cuts no line short
        Ok(Solved {
            value: last_valuation,
            depth: self.work_buffer.max_depth,
            exact: complete || deepest == longest,
            partway: None,
            out_of_memory: false,
            out_of_memory_in_moves: false,
        })
    }

    #[inline(always)]
    fn past_a_limit(&mut self) -> bool {
        let work_buffer = &mut self.work_buffer;
        if work_buffer.time_limit.is_some_and(|limit| {
            work_buffer
                .t0
                .as_ref()
                .is_some_and(|t0| t0.elapsed() >= limit)
        }) || work_buffer
            .state_limit
            .is_some_and(|limit| work_buffer.table.held >= limit)
            || (work_buffer.stop_limit.as_ref())
                .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            return true;
        }
        work_buffer.memory_cut = work_buffer.memory_passed();
        work_buffer.memory_cut
    }

    // search the position to solve to depth within alpha and beta
    #[inline]
    fn root_search(
        &mut self,
        player_idx: u8,
        depth: i8,
        alpha: equity::Equity,
        beta: equity::Equity,
    ) -> error::Returns<Searched> {
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        if !self.work_buffer.resumable {
            self.work_buffer.verdicts.clear();
            self.work_buffer.at_root = true;
            return self.negamax_eval(0, player_idx, depth, alpha, beta, self.entering());
        }
        // a timed solve's pass: a stopped one of the same position and pass
        // goes on where it stopped, its moves placed again on the board as it
        // left them; any other is dropped. A limit keeps this one's frames
        let pass = (
            self.root_key(player_idx, self.entering()),
            player_idx,
            depth,
            alpha,
            beta,
        );
        let enter = if self.work_buffer.stopped == Some(pass) && self.work_buffer.pending.is_some()
        {
            for t in 0..self.work_buffer.frames.len() {
                let frame = &self.work_buffer.frames[t];
                if let Child::Move { found, .. } = frame.child {
                    let (mover, ply) = (frame.node.player_idx, frame.node.ply);
                    self.place_listed(mover, ply, found);
                }
            }
            self.work_buffer.resumed += 1;
            self.work_buffer
                .pending
                .take()
                .map(|(node, root)| (node, Some(root)))
        } else {
            self.work_buffer.frames.clear();
            self.work_buffer.pending = None;
            self.work_buffer.verdicts.clear();
            self.work_buffer.at_root = true;
            let scoreless = self.entering();
            Some((
                Enter {
                    ply: 0,
                    player_idx,
                    depth,
                    alpha,
                    beta,
                    scoreless,
                },
                None,
            ))
        };
        self.work_buffer.stopped = None;
        let searched = self.search_from(0, enter);
        match searched {
            Err(_) if self.work_buffer.cut_short => self.work_buffer.stopped = Some(pass),
            Err(_) => self.unwind(0),
            Ok(_) => {}
        }
        searched
    }

    #[inline]
    fn aspiration_search(
        &mut self,
        player_idx: u8,
        max_depth: i8,
        last_valuation: equity::Equity,
        aspiration_window_points: NonZeroU32,
    ) -> error::Returns<Searched> {
        let width = i64::from(aspiration_window_points.get()) * i64::from(equity::SCALE);
        let center = i64::from(last_valuation.raw());
        let lo = equity::Equity::new(i32::try_from(center - width).unwrap_or(i32::MIN));
        let hi = equity::Equity::new(i32::try_from(center + width).unwrap_or(i32::MAX));
        // a stopped search with the full window goes on as that, the narrow
        // one having been searched
        let full = (self.work_buffer.stopped).is_some_and(|(_, mover, depth, alpha, beta)| {
            mover == player_idx
                && depth == max_depth
                && alpha == equity::Equity::NEG_INFINITY
                && beta == equity::Equity::INFINITY
        });
        if !(self.work_buffer.resumable && full) {
            let searched = self.root_search(player_idx, max_depth, lo, hi)?;
            if searched.value > lo && searched.value < hi {
                return Ok(searched);
            }
        }
        self.root_search(
            player_idx,
            max_depth,
            equity::Equity::NEG_INFINITY,
            equity::Equity::INFINITY,
        )
    }

    // the nodes the last solve searched, every one its listener heard of
    #[inline(always)]
    pub fn searched(&self) -> u64 {
        self.work_buffer.searched
    }

    // what f makes, each finished depth said to the listener with its best
    // move (Progress::best)
    pub fn naming_passes<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let before = std::mem::replace(&mut self.names_passes, true);
        let made = f(self);
        self.names_passes = before;
        made
    }

    // every solve f makes sends its progress to the listener, at every node
    // and at each finished depth; outside f it goes nowhere
    #[inline(always)]
    pub fn listening<T>(
        &mut self,
        progress: impl FnMut(&Progress) -> error::Returns<()> + Send + 'static,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let before = self.progress.replace(Box::new(progress));
        let made = f(self);
        self.progress = before;
        made
    }

    // what f makes with root_moves, the first plays its solve checks (none:
    // every one), lent to the solver while it runs and then given back
    #[inline(always)]
    fn rooted<T>(
        &mut self,
        root_moves: &mut Option<RootMoves>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        std::mem::swap(&mut self.root_moves, root_moves);
        let made = f(self);
        std::mem::swap(&mut self.root_moves, root_moves);
        made
    }

    #[inline(always)]
    fn start_clock(&mut self, limits: &Limits) {
        self.work_buffer.clock = limits.clock;
        self.work_buffer.t0 = Some(Started::now(limits.clock));
        self.work_buffer.dur_movegen = Default::default();
    }

    // solve within the limits, also printing each finished depth's best line
    #[inline(always)]
    pub fn evaluate(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.rooted(root_moves, |solver| {
            solver.start_clock(limits);
            solver.run_id_loop(
                player_idx,
                true,
                limits,
                None,
                false,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            )
        })
    }

    pub fn evaluate_on_threads(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        threads: usize,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.work_buffer.threads = threads;
        let solved = self.evaluate(player_idx, limits, root_moves);
        self.work_buffer.threads = 1;
        solved
    }

    #[inline(always)]
    pub fn solve(
        &mut self,
        player_idx: u8,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<equity::Equity> {
        self.solve_within(player_idx, &Limits::NONE, root_moves)?
            .value
            .ok_or_else(|| "a solve without limits finished no depth".into())
    }

    // solve within the limits, checking root_moves first (rooted)
    #[inline(always)]
    pub fn solve_within(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.rooted(root_moves, |solver| {
            solver.start_clock(limits);
            solver.run_id_loop(
                player_idx,
                false,
                limits,
                None,
                true,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            )
        })
    }

    // solve_within, play (challenged off, if so) searched first at the root:
    // each depth, before the root, its reply is searched with the whole
    // window, so that its value there is exact for that depth whatever window
    // or table entry the root meets, and at the root it goes first where it is
    // one of the root's placements. A play the root does not hold (challenged
    // off where the rules count that as no pass, or one whose words stood
    // unchecked) is valued all the same, never as the root's. Once the solve
    // is exact, the play alone is searched deeper till it is too, or a limit
    // stops it. The solve, and the play's value at the deepest depth its own
    // search finished, which may be deeper than the solve's, by a depth or by
    // several
    pub fn solve_within_first(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
        (play, challenged_off): (&movegen::Play, bool),
    ) -> error::Returns<(Solved, FirstValued)> {
        self.first = Some(RootFirst {
            play: play.clone(),
            challenged_off,
            valued: FirstValued {
                value: None,
                depth: 0,
                exact: false,
            },
        });
        let solved = self.rooted(root_moves, |solver| {
            solver.start_clock(limits);
            let solved = solver.run_id_loop(
                player_idx,
                false,
                limits,
                None,
                true,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            )?;
            if solved.exact {
                solver.value_first_to_the_end(player_idx, limits.is_limited(), solved.depth)?;
            }
            error::Returns::Ok(solved)
        });
        let first = self.first.take();
        let valued = first.map_or(
            FirstValued {
                value: None,
                depth: 0,
                exact: false,
            },
            |first| first.valued,
        );
        Ok((solved?, valued))
    }

    // the move searched first (solve_within_first), unless none is or its
    // value is exact already, valued at depth (value_first_at)
    #[inline(always)]
    fn value_first(&mut self, player_idx: u8, depth: i8) -> error::Returns<()> {
        if (self.first.as_ref()).is_none_or(|first| first.valued.exact) {
            return Ok(());
        }
        self.value_first_at(player_idx, depth)
    }

    // the move searched first valued at depth (first_value), any stopped pass
    // set aside meanwhile, as a line's search sets it aside; its value kept
    // with that depth, exact where no line after it was cut short, or where
    // the depth reaches the longest line and the move is one a root may hold
    // (a placement or a pass), as the root's own pass at that depth is exact
    fn value_first_at(&mut self, player_idx: u8, depth: i8) -> error::Returns<()> {
        let Some(mut first) = self.first.take() else {
            return Ok(());
        };
        let stopped = self.take_depth();
        let found = self.first_value(player_idx, depth, &first);
        self.restore_paused_depth(stopped);
        let found = found.map(|(value, complete)| {
            let longest = depth as usize >= self.longest_line(player_idx)
                && first.scoreless(&self.game_config) != Some(false);
            first.valued = FirstValued {
                value: Some(value),
                depth,
                exact: complete || longest,
            };
        });
        self.first = Some(first);
        found
    }

    // the move searched first, after a solve that was exact, searched alone
    // deeper than its last depth, one depth at a time, till its value is exact
    // too or a limit stops it (keeping its value at the deepest depth
    // finished)
    fn value_first_to_the_end(
        &mut self,
        player_idx: u8,
        limited: bool,
        last: i8,
    ) -> error::Returns<()> {
        for depth in last.saturating_add(1)..COMPLETE {
            if (self.first.as_ref()).is_none_or(|first| first.valued.exact)
                || (limited && self.past_a_limit())
            {
                break;
            }
            let work_buffer = &mut self.work_buffer;
            work_buffer.check_limits = limited;
            work_buffer.nodes = 0;
            work_buffer.next_look = work_buffer.cadence;
            work_buffer.cut_short = false;
            match self.value_first_at(player_idx, depth) {
                Ok(()) => {}
                Err(_) if self.work_buffer.cut_short => break,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    // the value for player_idx of the move searched first, at depth, and
    // whether no line after it was cut short there: its reply searched with
    // the whole window, to the same depth after a forced pass, as the root
    // searches its pass; a play out, or a turn that ends the game, valued at
    // once. A limit stops it as it stops a pass
    fn first_value(
        &mut self,
        player_idx: u8,
        depth: i8,
        first: &RootFirst,
    ) -> error::Returns<(equity::Equity, bool)> {
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        self.generate_root(player_idx, false)?;
        if self.work_buffer.movegen_cut {
            self.work_buffer.cut_short = true;
            return Err(Box::new(LimitStopped));
        }
        let scoreless = self.entering();
        let (placed, credit, after, child_depth) = match first.scoreless(&self.game_config) {
            Some(pass) => {
                // a pass, or a play challenged off counted as GameState's
                // challenged_off counts it: the zeros, not the passes
                let after = if pass {
                    if self.pass_ends_the_line(scoreless.clone()) {
                        return Ok((self.both_pass_value(player_idx), true));
                    }
                    self.after_pass(scoreless)
                } else {
                    let zeros = self.scoreless[1].saturating_add(1);
                    let board = Some(&self.work_buffer.board_tiles[..]);
                    if scoreless_turns_end(&self.game_config, board, 0, zeros) {
                        return Ok((self.both_pass_value(player_idx), true));
                    }
                    Scoreless::Counted { passes: 0, zeros }
                };
                let forced = self.work_buffer.lists[0].is_empty();
                let child_depth = if forced { depth } else { depth - 1 };
                (None, equity::Equity::ZERO, after, child_depth)
            }
            None => {
                let found = match first.found_in(&self.work_buffer.lists[0]) {
                    Some(found) => found,
                    None => self.list_first(player_idx, &first.play)?,
                };
                let candidate = &self.work_buffer.lists[0][found];
                if candidate.plays_out {
                    return Ok((self.out_value(player_idx, candidate), true));
                }
                let (play, credit) = (candidate.play.clone(), Self::credit(candidate.valuation));
                self.place(player_idx, &play);
                let after = Scoreless::Counted {
                    passes: 0,
                    zeros: 0,
                };
                (Some(play), credit, after, depth - 1)
            }
        };
        self.work_buffer.at_root = false;
        let searched = self.negamax_eval(
            1,
            self.next_player(player_idx),
            child_depth,
            equity::Equity::NEG_INFINITY,
            equity::Equity::INFINITY,
            after,
        );
        if let Some(play) = &placed {
            self.unplace(player_idx, play);
        }
        let searched = searched?;
        let value = self.after_reply(player_idx, credit, searched.value);
        Ok((value, searched.complete))
    }

    // a placement the root's list does not hold (one whose words stood
    // unchecked) added to it, taken as given (its squares on the board and
    // empty, its tiles on player_idx's rack); its place in the list
    fn list_first(&mut self, player_idx: u8, play: &movegen::Play) -> error::Returns<usize> {
        let movegen::Play::Place { word, .. } = play else {
            return Err("the move searched first places no tiles".into());
        };
        let work_buffer = &mut self.work_buffer;
        let rack =
            player_of::<TWO_PLAYERS, _>(&work_buffer.racks, &work_buffer.player_racks, player_idx);
        let placed = word.iter().filter(|&&tile| tile != 0).count();
        let rack_len = rack.len();
        let bonus = out_bonus::<TWO_PLAYERS>(
            &work_buffer.rack_scores,
            &work_buffer.player_scores,
            player_idx,
        );
        let (list, ordered) = (&mut work_buffer.lists[0], &mut work_buffer.orders[0]);
        add_placement(list, ordered, play, 0, placed, rack_len, bonus)?;
        Ok(list.len() - 1)
    }

    pub fn solve_with_aspiration_window_points(
        &mut self,
        player_idx: u8,
        width: NonZeroU32,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.rooted(root_moves, |solver| {
            solver.start_clock(&Limits::NONE);
            solver.run_id_loop(player_idx, false, &Limits::NONE, None, false, width)
        })
    }

    pub fn solve_within_on_threads(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        threads: usize,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.work_buffer.threads = threads;
        let solved = self.solve_within(player_idx, limits, root_moves);
        self.work_buffer.threads = 1;
        solved
    }

    // solve within the limits, deepening no further than depth: a line cut
    // short there is valued as if both passed, and the answer is exact only
    // where no line was. It reads no clock unless the limits hold a time
    pub fn solve_within_to_depth(
        &mut self,
        player_idx: u8,
        depth: NonZeroU8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.rooted(root_moves, |solver| {
            if limits.time.is_some() {
                solver.start_clock(limits);
            }
            solver.work_buffer.deepest = i8::try_from(depth.get()).unwrap_or(COMPLETE);
            let solved = solver.run_id_loop(
                player_idx,
                false,
                limits,
                None,
                false,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            );
            solver.work_buffer.deepest = COMPLETE;
            solved
        })
    }

    // a table of as many buckets as fit in this many bytes from the start, in
    // place of a smaller one holding nothing; false, the table as it was,
    // otherwise. A table grown from one bucket replaces positions while it is
    // small that the solve then searches again
    pub fn reserve_table(&mut self, bytes: usize) -> bool {
        let buckets = bytes / std::mem::size_of::<[u64; 8]>();
        let table = &mut self.work_buffer.table;
        if table.held != 0 || table.growing() || table.room() >= 4 * buckets {
            return false;
        }
        table.remake(buckets)
    }

    // solve_within, deepening on from a depth a solve of the same position on
    // this table finished, with the value it found there, as a page solving in
    // steps does: the first pass is the next depth, which a limit may stop,
    // and a solve stopped there answers from the depth it was given. A pass a
    // limit stopped goes on where it stopped, the table (taken and given)
    // carrying it
    #[inline(always)]
    pub fn solve_within_after(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        finished: (i8, equity::Equity),
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Solved> {
        self.rooted(root_moves, |solver| {
            solver.start_clock(limits);
            solver.run_id_loop(
                player_idx,
                false,
                limits,
                Some(finished),
                true,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            )
        })
    }

    // the move for player_idx to play: the first of the solve's best line,
    // within the limits (stopped, the deepest finished pass's); none when no
    // pass finished
    pub fn solved_move(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Option<movegen::Play>> {
        self.rooted(root_moves, |solver| {
            solver.start_clock(limits);
            solver.run_id_loop(
                player_idx,
                false,
                limits,
                None,
                false,
                DEFAULT_ASPIRATION_WINDOW_POINTS,
            )?;
            solver.first_of_pv_rooted(player_idx)
        })
    }

    // every move of player_idx from the position to solve (each that places
    // tiles, and the pass), each with its value: its own, less its reply's,
    // the reply searched depth by depth with a full window on the table kept
    // (warm from a solve before it), till no line is cut short by the depth
    // (exact) or a limit stops it (the value of the last depth it finished, or
    // none). Best first, by value, then as the solve's root orders them, the
    // moves in first valued first. The limits are on one clock for all of them
    pub fn value_first_moves(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        root_moves: &mut Option<RootMoves>,
        first: &[movegen::Play],
    ) -> error::Returns<Vec<FirstMove>> {
        self.rooted(root_moves, |solver| {
            solver.value_first_moves_rooted(player_idx, limits, first)
        })
    }

    fn value_first_moves_rooted(
        &mut self,
        player_idx: u8,
        limits: &Limits,
        first: &[movegen::Play],
    ) -> error::Returns<Vec<FirstMove>> {
        self.start_clock(limits);
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        self.generate_root(player_idx, false)?;
        if self.work_buffer.movegen_cut {
            return Ok(Vec::new());
        }
        let work_buffer = &mut self.work_buffer;
        order(
            &mut work_buffer.lists[0],
            &mut work_buffer.orders[0],
            0,
            NO_PLAY,
        );
        let mut plays = (self.work_buffer.lists[0].iter())
            .map(|candidate| {
                (
                    candidate.play.clone(),
                    if candidate.plays_out {
                        self.out_value(player_idx, candidate)
                    } else {
                        candidate.valuation
                    },
                    candidate.plays_out,
                )
            })
            .collect::<Vec<_>>();
        if self.allows_pass(true) {
            let last_pass = self.pass_ends_the_line(self.entering());
            let valuation = if last_pass {
                self.both_pass_value(player_idx)
            } else {
                equity::Equity::ZERO
            };
            plays.push((
                movegen::Play::Exchange {
                    tiles: [][..].into(),
                },
                valuation,
                last_pass,
            ));
        }
        prioritize(&mut plays, first, |candidate, play| candidate.0 == *play);
        let mut valued = Vec::with_capacity(plays.len());
        for (play, valuation, ends) in plays {
            let (value, exact) = if ends {
                (Some(valuation), true)
            } else {
                self.first_move_value(player_idx, &play, valuation, limits)?
            };
            valued.push(FirstMove { play, value, exact });
        }
        // a sort that keeps the root's order among equals
        valued.sort_by_key(|first| std::cmp::Reverse(first.value));
        Ok(valued)
    }

    // the moves player_idx's root searches in the position to solve (those of
    // root_moves, where given), the pass last where it is one of them; none
    // when the memory limit cut their generation
    pub fn root_plays(
        &mut self,
        player_idx: u8,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<Option<Vec<movegen::Play>>> {
        self.rooted(root_moves, |solver| solver.root_plays_rooted(player_idx))
    }

    fn root_plays_rooted(&mut self, player_idx: u8) -> error::Returns<Option<Vec<movegen::Play>>> {
        self.reset_position();
        self.generate_root(player_idx, false)?;
        if self.work_buffer.movegen_cut {
            return Ok(None);
        }
        let mut plays = (self.work_buffer.lists[0].iter())
            .map(|candidate| candidate.play.clone())
            .collect::<Vec<_>>();
        if self.allows_pass(true) {
            plays.push(movegen::Play::Exchange {
                tiles: [][..].into(),
            });
        }
        Ok(Some(plays))
    }

    // the value of player_idx's move play from the position to solve, as
    // value_first_moves takes it, and whether it is exact
    #[inline]
    fn first_move_value(
        &mut self,
        player_idx: u8,
        play: &movegen::Play,
        valuation: equity::Equity,
        limits: &Limits,
    ) -> error::Returns<(Option<equity::Equity>, bool)> {
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        let after = match play {
            movegen::Play::Exchange { .. } => self.after_pass(self.entering()),
            movegen::Play::Place { .. } => Scoreless::Counted {
                passes: 0,
                zeros: 0,
            },
        };
        self.work_buffer.at_root = false;
        self.place(player_idx, play);
        let work_buffer = &mut self.work_buffer;
        work_buffer.time_limit = limits.time;
        work_buffer.state_limit = limits.states;
        work_buffer.limit_memory(limits.memory.clone());
        work_buffer.stop_limit = limits.stop.clone();
        work_buffer.check_limits = limits.is_limited();
        let mut found = Ok((None, false));
        for depth in 1..COMPLETE {
            self.work_buffer.cut_short = false;
            match self.negamax_eval(
                1,
                self.next_player(player_idx),
                depth,
                equity::Equity::NEG_INFINITY,
                equity::Equity::INFINITY,
                after.clone(),
            ) {
                Ok(searched) => {
                    let value =
                        self.after_reply(player_idx, Self::credit(valuation), searched.value);
                    found = Ok((Some(value), searched.complete));
                    if searched.complete {
                        break;
                    }
                }
                Err(_) if self.work_buffer.cut_short => break,
                Err(e) => {
                    found = Err(e);
                    break;
                }
            }
        }
        self.unplace(player_idx, play);
        found
    }

    // based on https://en.wikipedia.org/wiki/Negamax
    // search the position for player_idx to move, depth plies on, within alpha
    // and beta, its moves at this ply's list; scoreless is the scoreless turns
    // before it, which say whether a pass now ends the line. A limit unwinds
    // the search (a timed solve's root search keeps it instead)
    fn negamax_eval(
        &mut self,
        ply: usize,
        player_idx: u8,
        depth: i8,
        alpha: equity::Equity,
        beta: equity::Equity,
        scoreless: Scoreless,
    ) -> error::Returns<Searched> {
        let base = self.work_buffer.frames.len();
        let node = Enter {
            ply,
            player_idx,
            depth,
            alpha,
            beta,
            scoreless,
        };
        let searched = self.search_from(base, Some((node, None)));
        if searched.is_err() {
            self.unwind(base);
        }
        searched
    }

    // the recursion of negamax_eval as a loop over the frames above base, from
    // the node to enter (whether it is a pass's root given when it resumes a
    // stopped search, else taken from at_root); a limit leaves the frames as
    // they stand and the node it stopped at pending
    fn search_from(
        &mut self,
        base: usize,
        mut enter: Option<(Enter, Option<bool>)>,
    ) -> error::Returns<Searched> {
        let mut value = None;
        loop {
            if let Some((node, root)) = enter.take() {
                value = self.enter_node(node, root)?;
            }
            if let Some(searched) = value.take() {
                if self.work_buffer.frames.len() == base {
                    return Ok(searched);
                }
                if let Some(again) = self.child_returned(searched) {
                    enter = Some((again, None));
                    continue;
                }
            }
            match self.advance_top()? {
                Advance::Enter(node) => enter = Some((node, None)),
                Advance::Done(searched) => value = Some(searched),
            }
        }
    }

    // a node entered: its value at once (at depth 0, or from the table), or
    // its frame pushed, its moves generated and ordered
    fn enter_node(&mut self, node: Enter, root: Option<bool>) -> error::Returns<Option<Searched>> {
        let Enter {
            ply,
            player_idx,
            depth,
            alpha,
            beta,
            ref scoreless,
        } = node;
        // a line cut short by the depth is valued as if both passed
        if depth == 0 {
            return Ok(Some(Searched {
                value: self.both_pass_value(player_idx),
                complete: false,
            }));
        }
        // a pass's root, the only node that records moves for a solve stopped
        // partway (the principal variation also searches from ply 0, never as
        // a root)
        let root = root.unwrap_or_else(|| std::mem::take(&mut self.work_buffer.at_root));

        if self.progress.is_some() {
            self.report(None, None)?;
        }
        self.work_buffer.searched += 1;

        // the table is looked at every node, the clock and the memory every
        // few nodes, the fewer the slower they come (time_or_memory_passed)
        if self.work_buffer.check_limits {
            let work_buffer = &mut self.work_buffer;
            work_buffer.nodes += 1;
            if work_buffer
                .state_limit
                .is_some_and(|limit| work_buffer.table.held >= limit)
                || (work_buffer.nodes >= work_buffer.next_look
                    && work_buffer.time_or_memory_passed())
            {
                work_buffer.cut_short = true;
                work_buffer.pending = Some((node, root));
                return Err(Box::new(LimitStopped));
            }
        }

        // a value stored deep enough answers when it is exact or a bound past
        // the window; its move goes first either way. A bound inside the
        // window does not narrow it, so what this search finds is bounded by
        // the window alone, and a full window always finds the exact value
        let key = if root {
            self.root_key(player_idx, scoreless.clone())
        } else {
            self.node_key(player_idx, scoreless.clone())
        };
        let mut table_play = NO_PLAY;
        if let Some(entry) = self.work_buffer.table.probe(key) {
            table_play = entry.play;
            if entry.depth >= depth
                && match entry.bound {
                    Bound::Exact => true,
                    Bound::Lower => entry.value >= beta,
                    Bound::Upper => entry.value <= alpha,
                }
            {
                if root {
                    self.work_buffer.pass_best = entry.play;
                }
                return Ok(Some(Searched {
                    value: entry.value,
                    complete: entry.depth == COMPLETE,
                }));
            }
        }

        // the list stays at its ply while searched, for the ply two down to
        // reuse. Sort lazily: with a table move, all of them, that one first;
        // else the first only, and the rest once it has not cut off
        if root {
            self.generate_root(player_idx, TWO_PLAYERS && depth >= 3)?;
        } else {
            self.generate(ply, player_idx, TWO_PLAYERS && depth >= 3)?;
        }
        if self.work_buffer.movegen_cut {
            let work_buffer = &mut self.work_buffer;
            work_buffer.cut_short = true;
            work_buffer.pending = Some((node, root));
            return Err(Box::new(LimitStopped));
        }
        let table_first =
            table_play < PASS_PLAY && (table_play as usize) < self.work_buffer.orders[ply].len();
        // the move a solve searches first (solve_within_first), where it is
        // one of the root's placements: all of them sorted, it put first
        let first = if root {
            (self.first.as_ref()).and_then(|first| first.found_in(&self.work_buffer.lists[ply]))
        } else {
            None
        };
        let work_buffer = &mut self.work_buffer;
        let refuting = if TWO_PLAYERS && !root && work_buffer.in_bag.is_none() && ply > 0 {
            work_buffer
                .refutations
                .get(ply)
                .and_then(Option::as_ref)
                .filter(|reply| reply.parent == work_buffer.serials[ply - 1])
        } else {
            None
        };
        let mut prioritized = table_first;
        {
            let (list, ordered) = (&mut work_buffer.lists[ply], &mut work_buffer.orders[ply]);
            if let Some(found) = refuting.and_then(|reply| {
                list.iter().position(|candidate| {
                    candidate.plays_out && candidate.valuation >= beta && reply.is(&candidate.play)
                })
            }) {
                order(list, ordered, 0, table_play);
                if let Some(at) = ordered
                    .iter()
                    .position(|&key| ordered_play_index(key) == found)
                {
                    ordered[..=at].rotate_right(1);
                }
                prioritized = true;
            } else if let Some(found) = first {
                order(list, ordered, 0, table_play);
                if let Some(at) = ordered
                    .iter()
                    .position(|&key| ordered_play_index(key) == found)
                {
                    ordered[..=at].rotate_right(1);
                }
                prioritized = true;
            } else if table_first {
                order(list, ordered, 0, table_play);
            } else {
                order_first(list, ordered);
            }
        }
        let table_first = prioritized;
        if TWO_PLAYERS && depth == 1 && !work_buffer.lists[ply].is_empty() {
            return Ok(Some(self.search_last_ply(node, root, key, table_first)));
        }
        let mut frame = Frame::new(node, root, key, table_first);
        if TWO_PLAYERS && self.work_buffer.in_bag.is_none() && self.read_child_values(&mut frame) {
            self.finish(&frame);
            return Ok(Some(frame.best));
        }
        self.work_buffer.frames.push(frame);
        Ok(None)
    }

    fn read_child_values(&mut self, frame: &mut Frame) -> bool {
        let Enter {
            ply,
            player_idx,
            depth,
            alpha,
            beta,
            ref scoreless,
            ..
        } = frame.node;
        let mut key = frame.key ^ scoreless.key() ^ zobrist(SECOND_TO_MOVE);
        if frame.root {
            key ^= self.root_moves.as_ref().map_or(0, |moves| moves.key);
        }
        let mut counts = [0; i8::MAX as usize + 1];
        for &tile in &self.work_buffer.racks[usize::from(player_idx)] {
            counts[usize::from(tile)] += 1;
        }
        let mut cutoff = None;
        let mut first = None;
        for (i, &ordered) in self.work_buffer.orders[ply].iter().enumerate() {
            let found = ordered_play_index(ordered);
            let candidate = &self.work_buffer.lists[ply][found];
            if candidate.plays_out {
                continue;
            }
            let child_key = self.placement_key(key, player_idx, &candidate.play, &mut counts);
            let Some(entry) = self
                .work_buffer
                .table
                .probe(child_key)
                .filter(|entry| entry.depth >= depth - 1)
            else {
                continue;
            };
            let value = candidate.valuation.finite_sub(entry.value);
            if entry.bound != Bound::Lower
                && value >= beta
                && cutoff.is_none()
                && (!frame.root || i == 0)
            {
                cutoff = Some((Some(found), value, entry.depth == COMPLETE));
            }
            if i == 0
                && (entry.bound == Bound::Exact || entry.bound == Bound::Lower && value <= alpha)
            {
                first = Some((candidate.index, value, entry.depth == COMPLETE));
            }
        }
        if self.allows_pass(frame.root) && !self.pass_ends_the_line(scoreless.clone()) {
            let forced = self.work_buffer.lists[ply].is_empty();
            let child_depth = depth - i8::from(!forced);
            if let Some(entry) = self
                .work_buffer
                .table
                .probe(key ^ Scoreless::Answering.key())
                && entry.depth >= child_depth
                && entry.bound != Bound::Lower
                && -entry.value >= beta
                && cutoff.is_none()
                && (!frame.root || forced)
            {
                cutoff = Some((None, -entry.value, entry.depth == COMPLETE));
            }
        }
        let Some((found, value, complete)) = cutoff else {
            if let Some((index, value, complete)) = first {
                frame.best.complete = complete;
                frame.first_is_best = frame.root && index == self.work_buffer.root_best;
                frame.take_value(&mut self.work_buffer.proven, 0, index, value);
                frame.next = 1;
            }
            return false;
        };
        let index = if let Some(found) = found {
            let work_buffer = &mut self.work_buffer;
            let list = &mut work_buffer.lists[ply];
            if !frame.table_first && ordered_play_index(work_buffer.orders[ply][0]) != found {
                order(list, &mut work_buffer.orders[ply][1..], 1, NO_PLAY);
            }
            list[found].index
        } else {
            PASS_PLAY
        };
        frame.best = Searched { value, complete };
        frame.best_play = index;
        true
    }

    // the top frame's next step: the next move or the pass to search below it,
    // or, its moves and its pass done, its value stored and its frame popped
    fn advance_top(&mut self) -> error::Returns<Advance> {
        let t = self.work_buffer.frames.len() - 1;
        let frame = &self.work_buffer.frames[t];
        let Enter {
            ply,
            player_idx,
            depth,
            ..
        } = frame.node;
        if matches!(frame.child, Child::Moves) {
            let (root, table_first, mut next) = (frame.root, frame.table_first, frame.next);
            // use the reply's alternatives when there is only one first play.
            let split = TWO_PLAYERS
                && self.work_buffer.threads > 1
                && (root
                    || (ply == 1
                        && self.work_buffer.frames[0].root
                        && self.work_buffer.orders[0].len() + usize::from(self.allows_pass(true))
                            == 1));
            let moves = self.work_buffer.orders[ply].len();
            while next < moves {
                let i = next;
                next += 1;
                let work_buffer = &mut self.work_buffer;
                if i == 1 && !table_first {
                    order(
                        &mut work_buffer.lists[ply],
                        &mut work_buffer.orders[ply][1..],
                        1,
                        NO_PLAY,
                    );
                }
                if split
                    && i == 1
                    && work_buffer.in_bag.is_none()
                    && work_buffer.verdicts.is_empty()
                {
                    self.split_verdicts(t, player_idx, depth)?;
                }
                let work_buffer = &mut self.work_buffer;
                let found = ordered_play_index(work_buffer.orders[ply][i]);
                let candidate = &work_buffer.lists[ply][found];
                let (index, plays_out, score) =
                    (candidate.index, candidate.plays_out, candidate.valuation);
                if root && i == 0 {
                    work_buffer.frames[t].first_is_best = index == work_buffer.root_best;
                }
                if plays_out {
                    let value = if TWO_PLAYERS {
                        score
                    } else {
                        self.out_value(player_idx, &self.work_buffer.lists[ply][found])
                    };
                    if self.take_value(i, index, value) {
                        break;
                    }
                    continue;
                }
                if split && let Some(&Some((value, complete))) = work_buffer.verdicts.get(i) {
                    work_buffer.frames[t].best.complete &= complete;
                    self.take_value(i, index, value);
                    continue;
                }
                // the math goes like this:
                // child negamax returns v.
                // this parent negamax wants (score - v),
                // where alpha <= (score - v) <= beta.
                // so (score - beta) <= v <= (score - alpha).
                // since child_alpha <= v <= child_beta,
                // we set child_alpha = (score - beta)
                // and child_beta = (score - alpha).
                let play = &self.work_buffer.lists[ply][found].play;
                let skip_outs = TWO_PLAYERS && ply > 0 && depth >= 2;
                let mut fills = zone::Squares::NONE;
                // read by the next two plies when they generate
                if depth >= 2 {
                    if skip_outs {
                        let dim = self.game_config.board_layout().dim();
                        let fp = zone::footprint_on_board(dim, &self.work_buffer.board_tiles, play);
                        self.work_buffer.zones[ply] = zone::zone_lanes_on_board(dim, &fp.zone);
                        fills = fp.fills;
                    } else {
                        self.work_buffer.zones[ply] = self.zone_lanes(play);
                    }
                    if let movegen::Play::Place { word, .. } = play {
                        self.work_buffer.spent[ply] = rack_places(
                            player_of::<TWO_PLAYERS, _>(
                                &self.work_buffer.racks,
                                &self.work_buffer.player_racks,
                                player_idx,
                            ),
                            word,
                            true,
                        );
                    }
                }
                // for a move that brings its player to a last tile, its score
                // plus one_tile_bound caps its value; a cap no higher than
                // alpha is used as the value in place of the reply's search
                // (an upper bound, as a fail low gives). Below the root only,
                // where depth is at least 2
                let Enter { alpha, beta, .. } = self.work_buffer.frames[t].node;
                // a remembered play out the move leaves alone caps it, as the
                // reply's search would take that play at that value; a cap no
                // higher than alpha is used as one_tile_bound's is
                if skip_outs
                    && let Some((k, cap)) =
                        self.out_cap(ply, player_idx, score, alpha, &fills, play)
                {
                    debug_assert!({
                        self.place_listed(player_idx, ply, found);
                        let checked = self.check_out_skip(ply, player_idx, k, score, cap);
                        self.unplace_listed(player_idx, ply, found);
                        checked?
                    });
                    self.work_buffer.out_skips += 1;
                    if self.take_value(i, index, cap) {
                        break;
                    }
                    continue;
                }
                self.place_listed(player_idx, ply, found);
                let bound = if skip_outs {
                    let need = subtract_window_bound(alpha, score);
                    match self.work_buffer.racks[usize::from(player_idx)].len() {
                        1 => self
                            .one_tile_bound(ply, player_idx, need)
                            .map(|v| score + v),
                        2 if self.work_buffer.in_bag.is_none() && need.is_finite() => self
                            .two_tiles_bound(ply, player_idx, i64::from(need.raw()))
                            .map(|spread| Self::cap_with_spread(score, spread)),
                        _ => Ok(equity::Equity::INFINITY),
                    }
                } else {
                    Ok(equity::Equity::INFINITY)
                };
                let bound = match bound {
                    Ok(bound) => bound,
                    Err(error) => {
                        self.unplace_listed(player_idx, ply, found);
                        return Err(error);
                    }
                };
                if bound <= alpha {
                    self.unplace_listed(player_idx, ply, found);
                    if self.take_value(i, index, bound) {
                        break;
                    }
                    continue;
                }
                // a move after the first is searched with a zero-width window
                // at alpha, which only says whether it beats alpha; one that
                // does without reaching beta is searched again with the whole
                // window (child_returned)
                let score = Self::credit(score);
                let (child_alpha, child_beta) = self.reply_window(player_idx, score, alpha, beta);
                let flips = self.side_changes(player_idx);
                let scout = i > 0
                    && if flips {
                        child_alpha < child_beta - LEAST_STEP
                    } else {
                        child_alpha + LEAST_STEP < child_beta
                    };
                if skip_outs {
                    self.enter_outs(ply);
                }
                let frame = &mut self.work_buffer.frames[t];
                frame.next = next;
                frame.child = Child::Move {
                    index,
                    score,
                    found,
                    scout,
                };
                return Ok(Advance::Enter(Enter {
                    ply: ply + 1,
                    player_idx: self.next_player(player_idx),
                    depth: depth - 1,
                    alpha: if scout && flips {
                        child_beta - LEAST_STEP
                    } else {
                        child_alpha
                    },
                    beta: if scout && !flips {
                        child_alpha + LEAST_STEP
                    } else {
                        child_beta
                    },
                    scoreless: Scoreless::Counted {
                        passes: 0,
                        zeros: 0,
                    },
                }));
            }

            // the pass, unless a move placing tiles has already reached beta:
            // it ends the line when it answers a pass or brings the scoreless
            // turns to the config's count, each player losing their rack. The
            // depth stays the same across a forced pass (no move placing
            // tiles)
            let pass = self.allows_pass(self.work_buffer.frames[t].root);
            let frame = &mut self.work_buffer.frames[t];
            frame.next = next;
            frame.child = Child::PassDone;
            if pass && frame.best.value < frame.node.beta {
                let (scoreless, alpha, beta) = (
                    frame.node.scoreless.clone(),
                    frame.node.alpha,
                    frame.node.beta,
                );
                if self.pass_ends_the_line(scoreless.clone()) {
                    let value = self.both_pass_value(player_idx);
                    self.take_pass_value(value);
                } else {
                    self.work_buffer.zones[ply] = (0, 0);
                    self.work_buffer.spent[ply] = 0;
                    let forced = self.work_buffer.lists[ply].is_empty();
                    self.work_buffer.frames[t].child = Child::Pass;
                    let (alpha, beta) = if self.side_changes(player_idx) {
                        (-beta, -alpha)
                    } else {
                        (alpha, beta)
                    };
                    return Ok(Advance::Enter(Enter {
                        ply: ply + 1,
                        player_idx: self.next_player(player_idx),
                        depth: if forced { depth } else { depth - 1 },
                        alpha,
                        beta,
                        scoreless: self.after_pass(scoreless),
                    }));
                }
            }
        }

        let frame = self.work_buffer.frames.pop().unwrap();
        self.finish(&frame);
        Ok(Advance::Done(frame.best))
    }

    // a move failing low at the first alpha never beats a later alpha, so its
    // bound stands in for its search
    fn split_verdicts(&mut self, frame: usize, player_idx: u8, depth: i8) -> error::Returns<()> {
        let mut moves = std::mem::take(&mut self.work_buffer.split_moves);
        let work_buffer = &self.work_buffer;
        let Enter { alpha, ply, .. } = work_buffer.frames[frame].node;
        let (list, orders) = (&work_buffer.lists[ply], &work_buffer.orders[ply]);
        moves.clear();
        moves.extend((1..orders.len()).filter_map(|i| {
            let at = ordered_play_index(orders[i]);
            let candidate = &list[at];
            (!candidate.plays_out).then_some((i, at, candidate.valuation))
        }));
        let threads = work_buffer.threads.min(moves.len());
        if threads < 2 {
            self.work_buffer.split_moves = moves;
            return Ok(());
        }
        // the search's own limits, on its clock: a helper stopped by one
        // leaves the moves it did not reach to the search
        let limits = Limits {
            time: work_buffer.time_limit,
            states: work_buffer.state_limit,
            memory: work_buffer.memory_limit.clone(),
            clock: work_buffer.clock,
            stop: work_buffer.stop_limit.clone(),
        };
        let (t0, check_limits) = (work_buffer.t0.clone(), work_buffer.check_limits);
        let t0 = &t0;
        let room = work_buffer.table.buckets.len() * std::mem::size_of::<[u64; 8]>();
        let mut kept = std::mem::take(&mut self.work_buffer.helper_tables);
        kept.resize_with(threads, || None);
        let mut helpers = std::mem::take(&mut self.helpers);
        helpers.resize_with(threads, || None);
        let room = limits
            .memory
            .clone()
            .map_or(room, |limit| room.min(limit.room() / threads));
        let (gc, graphs) = (&self.game_config.clone(), &self.graphs);
        let (run_letters, like) = (&self.run_letters, &*self.klv);
        let (board_tiles, racks, scoreless) = (
            &self.work_buffer.board_tiles,
            &self.work_buffer.racks,
            self.scoreless,
        );
        let (split, limits, list) = (&moves, &limits, &self.work_buffer.lists[ply]);
        // each lane's solver, made at its first pass and kept for the next
        let lane = move |lane: usize, table: Option<KeptTable>, helper| {
            let mut found = Vec::new();
            let fresh = (Some(like), limits.memory.clone());
            let Ok(mut own) = Self::of_helper(gc, graphs, run_letters, helper, fresh) else {
                return Ok((lane, found, table, None));
            };
            if let Some(table) = table {
                let _ = own.give_table(table);
            } else if let Some(_table) = reserve_in(limits.memory.as_ref(), room) {
                own.reserve_table(room);
            }
            own.board_tiles.clone_from(board_tiles);
            own.racks.clone_from(racks);
            own.scoreless = scoreless;
            own.begin_search(limits);
            own.work_buffer.clock = limits.clock;
            own.work_buffer.t0.clone_from(t0);
            own.work_buffer.check_limits = check_limits;
            own.work_buffer.nodes = 0;
            own.work_buffer.next_look = own.work_buffer.cadence;
            own.reset_position();
            own.generate(0, player_idx, false)?;
            for (i, at, score) in split.iter().skip(lane).step_by(threads) {
                let play = &list[*at].play;
                own.place(player_idx, play);
                let child_beta = subtract_window_bound(*score, alpha);
                let searched = own.negamax_eval(
                    1,
                    player_idx ^ 1,
                    depth - 1,
                    child_beta - LEAST_STEP,
                    child_beta,
                    Scoreless::Counted {
                        passes: 0,
                        zeros: 0,
                    },
                );
                own.unplace(player_idx, play);
                let searched = match searched {
                    Ok(searched) => searched,
                    Err(e) if e.is::<LimitStopped>() => break,
                    Err(e) => return Err(e),
                };
                let value = *score - searched.value;
                if value <= alpha {
                    found.push((*i, value, searched.complete));
                }
            }
            let table = own.take_table();
            Ok((lane, found, Some(table), Some(own.into_helper())))
        };
        let helped = std::thread::scope(|s| {
            let handles = (kept.into_iter().zip(helpers).enumerate())
                .map(|(k, (table, helper))| s.spawn(move || lane(k, table, helper)))
                .collect::<Vec<_>>();
            (handles.into_iter())
                .map(|handle| handle.join().unwrap())
                .collect::<Vec<_>>()
        });
        let work_buffer = &mut self.work_buffer;
        work_buffer
            .verdicts
            .resize(work_buffer.orders[ply].len(), None);
        for result in helped {
            let (_, found, table, helper) = result?;
            for (i, value, complete) in found {
                work_buffer.verdicts[i] = Some((value, complete));
            }
            work_buffer.helper_tables.push(table);
            self.helpers.push(helper);
        }
        self.work_buffer.split_moves = moves;
        Ok(())
    }

    // a node one ply from the depth with moves to search, searched in one go,
    // no frame pushed, as a limit is looked at only as a node is entered: each
    // reply, the pass's too, is valued as if both passed (as enter_node values
    // depth 0), by the rack scores alone, no move placed; its moves taken in
    // advance_top's order, and its entry stored as advance_top stores it
    #[inline(never)]
    fn search_last_ply(
        &mut self,
        node: Enter,
        root: bool,
        key: u64,
        table_first: bool,
    ) -> Searched {
        let mut frame = Frame::new(node.clone(), root, key, table_first);
        let Enter {
            ply, player_idx, ..
        } = node;
        for i in 0..self.work_buffer.orders[ply].len() {
            if i == 1 && !frame.table_first && frame.node.beta == equity::Equity::INFINITY {
                // nothing can cut: the best of the rest found by a scan, named
                // as the sort would have named it
                self.take_best_of_rest(&mut frame, player_idx, ply);
                break;
            }
            let work_buffer = &mut self.work_buffer;
            if i == 1 && !frame.table_first {
                order(
                    &mut work_buffer.lists[ply],
                    &mut work_buffer.orders[ply][1..],
                    1,
                    NO_PLAY,
                );
            }
            let found = ordered_play_index(work_buffer.orders[ply][i]);
            let candidate = &work_buffer.lists[ply][found];
            let (index, plays_out, score) =
                (candidate.index, candidate.plays_out, candidate.valuation);
            if frame.root && i == 0 {
                frame.first_is_best = index == work_buffer.root_best;
            }
            let value = if plays_out {
                score
            } else {
                frame.best.complete = false;
                score.finite_sub(self.both_pass_value_after(player_idx, ply, found))
            };
            if frame.take_value(&mut self.work_buffer.proven, i, index, value) {
                break;
            }
        }
        if self.allows_pass(root) && frame.best.value < frame.node.beta {
            let value = if self.pass_ends_the_line(frame.node.scoreless.clone()) {
                self.both_pass_value(player_idx)
            } else {
                self.work_buffer.zones[ply] = (0, 0);
                self.work_buffer.spent[ply] = 0;
                frame.best.complete = false;
                -self.both_pass_value(player_idx ^ 1)
            };
            frame.take_pass_value(&mut self.work_buffer.proven, value);
        }
        self.finish(&frame);
        frame.best
    }

    // search_last_ply's moves after its first, beta infinite: each valued, the
    // best taken (the first in order's among equals) with the index order
    // would give it, the others left unsorted
    #[inline(always)]
    fn take_best_of_rest(&mut self, frame: &mut Frame, player_idx: u8, ply: usize) {
        let work_buffer = &self.work_buffer;
        let (list, ordered) = (&work_buffer.lists[ply], &work_buffer.orders[ply]);
        let before = |a: u128, b: u128| {
            a >> 32 < b >> 32
                || a >> 32 == b >> 32
                    && movegen::cmp_play(
                        &list[ordered_play_index(a)].play,
                        &list[ordered_play_index(b)].play,
                    )
                    .is_lt()
        };
        let mut best: Option<(equity::Equity, u128)> = None;
        for &key in &ordered[1..] {
            let candidate = &list[ordered_play_index(key)];
            let value = if candidate.plays_out {
                candidate.valuation
            } else {
                frame.best.complete = false;
                let after = self.both_pass_value_after(player_idx, ply, ordered_play_index(key));
                candidate.valuation.finite_sub(after)
            };
            if best.is_none_or(|(v, b)| value > v || value == v && before(key, b)) {
                best = Some((value, key));
            }
        }
        let Some((value, key)) = best else {
            return;
        };
        let place = 1 + ordered[1..].iter().filter(|&&k| before(k, key)).count();
        let index = if place < PASS_PLAY as usize {
            place as u16
        } else {
            NO_PLAY
        };
        self.work_buffer.lists[ply][ordered_play_index(key)].index = index;
        frame.take_value(&mut self.work_buffer.proven, place, index, value);
    }

    // a node's search done: its value stored, and at a pass's root its move
    // named the pass's best
    #[inline(always)]
    fn finish(&mut self, frame: &Frame) {
        if frame.root {
            self.work_buffer.pass_best = frame.best_play;
        } else if TWO_PLAYERS
            && self.work_buffer.in_bag.is_none()
            && frame.node.ply > 0
            && frame.best.value >= frame.node.beta
            && frame.best_play < PASS_PLAY
        {
            self.remember_refutation(frame.node.ply, frame.best_play);
        }
        self.work_buffer.store(
            frame.key,
            Entry {
                value: frame.best.value,
                play: frame.best_play,
                depth: if frame.best.complete {
                    COMPLETE
                } else {
                    frame.node.depth
                },
                bound: if frame.best.value <= frame.alpha_searched {
                    Bound::Upper
                } else if frame.best.value >= frame.node.beta {
                    Bound::Lower
                } else {
                    Bound::Exact
                },
            },
        );
    }

    fn remember_refutation(&mut self, ply: usize, play: u16) {
        let work = &mut self.work_buffer;
        let Some(candidate) = work.lists[ply].iter().find(|c| c.index == play) else {
            return;
        };
        let more = (ply + 1).saturating_sub(work.refutations.len());
        if more > 0 {
            if room_in(work.memory_limit.as_ref(), &mut work.refutations, more).is_err() {
                return;
            }
            work.refutations.resize_with(ply + 1, || None);
        }
        work.refutations[ply] = RefutingPlacement::of(work.serials[ply - 1], &candidate.play);
    }

    // the top frame takes the value its child returned: a move's, unplaced
    // first, or the pass's; or, for a move its zero-width window found between
    // alpha and beta, the move's search again with the whole window, the move
    // left placed
    fn child_returned(&mut self, child: Searched) -> Option<Enter> {
        if !TWO_PLAYERS {
            return self.players_child_returned(child);
        }
        let frame = self.work_buffer.frames.last_mut().unwrap();
        if let Child::Move {
            score,
            scout: scout @ true,
            ..
        } = &mut frame.child
        {
            let value = score.finite_sub(child.value);
            if value > frame.node.alpha && value < frame.node.beta {
                *scout = false;
                let Enter {
                    ply,
                    player_idx,
                    depth,
                    alpha,
                    beta,
                    ..
                } = frame.node;
                return Some(Enter {
                    ply: ply + 1,
                    player_idx: player_idx ^ 1,
                    depth: depth - 1,
                    alpha: subtract_window_bound(*score, beta),
                    beta: subtract_window_bound(*score, alpha),
                    scoreless: Scoreless::Counted {
                        passes: 0,
                        zeros: 0,
                    },
                });
            }
        }
        frame.best.complete &= child.complete;
        match std::mem::replace(&mut frame.child, Child::Moves) {
            Child::Move {
                index,
                score,
                found,
                ..
            } => {
                let (mover, i) = (frame.node.player_idx, frame.next - 1);
                let (ply, depth) = (frame.node.ply, frame.node.depth);
                // the list set aside as place_listed sets it (harvest_outs
                // reads the reply's list, not this one)
                let list = std::mem::take(&mut self.work_buffer.lists[ply]);
                self.unplace(mover, &list[found].play);
                self.harvest_outs(ply, depth, &list[found].play);
                self.work_buffer.lists[ply] = list;
                if self.take_value(i, index, score.finite_sub(child.value)) {
                    self.work_buffer.frames.last_mut().unwrap().next = usize::MAX;
                }
            }
            Child::Pass => {
                frame.child = Child::PassDone;
                self.take_pass_value(-child.value);
            }
            Child::Moves | Child::PassDone => unreachable!("a child returned to no search"),
        }
        None
    }

    fn players_child_returned(&mut self, child: Searched) -> Option<Enter> {
        let mover = self.work_buffer.frames.last().unwrap().node.player_idx;
        let (flips, next) = (self.side_changes(mover), self.next_player(mover));
        let after_reply = |credit: equity::Equity, reply: equity::Equity| {
            if flips {
                credit.finite_sub(reply)
            } else {
                reply
            }
        };
        let frame = self.work_buffer.frames.last_mut().unwrap();
        if let Child::Move {
            score,
            scout: scout @ true,
            ..
        } = &mut frame.child
        {
            let value = after_reply(*score, child.value);
            if value > frame.node.alpha && value < frame.node.beta {
                *scout = false;
                let Enter {
                    ply,
                    depth,
                    alpha,
                    beta,
                    ..
                } = frame.node;
                let (alpha, beta) = if flips {
                    (
                        subtract_window_bound(*score, beta),
                        subtract_window_bound(*score, alpha),
                    )
                } else {
                    (alpha, beta)
                };
                return Some(Enter {
                    ply: ply + 1,
                    player_idx: next,
                    depth: depth - 1,
                    alpha,
                    beta,
                    scoreless: Scoreless::Counted {
                        passes: 0,
                        zeros: 0,
                    },
                });
            }
        }
        frame.best.complete &= child.complete;
        match std::mem::replace(&mut frame.child, Child::Moves) {
            Child::Move {
                index,
                score,
                found,
                ..
            } => {
                let i = frame.next - 1;
                let (ply, depth) = (frame.node.ply, frame.node.depth);
                let list = std::mem::take(&mut self.work_buffer.lists[ply]);
                self.unplace(mover, &list[found].play);
                if TWO_PLAYERS {
                    self.harvest_outs(ply, depth, &list[found].play);
                }
                self.work_buffer.lists[ply] = list;
                if self.take_value(i, index, after_reply(score, child.value)) {
                    self.work_buffer.frames.last_mut().unwrap().next = usize::MAX;
                }
            }
            Child::Pass => {
                frame.child = Child::PassDone;
                self.take_pass_value(if flips { -child.value } else { child.value });
            }
            Child::Moves | Child::PassDone => unreachable!("a child returned to no search"),
        }
        None
    }

    // the top frame takes a move's value (Frame::take_value)
    #[inline(always)]
    fn take_value(&mut self, i: usize, index: u16, value: equity::Equity) -> bool {
        let work_buffer = &mut self.work_buffer;
        let frame = work_buffer.frames.last_mut().unwrap();
        frame.take_value(&mut work_buffer.proven, i, index, value)
    }

    // the top frame takes the pass's value
    #[inline(always)]
    fn take_pass_value(&mut self, value: equity::Equity) {
        let work_buffer = &mut self.work_buffer;
        let frame = work_buffer.frames.last_mut().unwrap();
        frame.take_pass_value(&mut work_buffer.proven, value);
    }

    // the frames above base unwound, each move placed for a child unplaced, as
    // an error unwound negamax_eval's recursion
    fn unwind(&mut self, base: usize) {
        while self.work_buffer.frames.len() > base {
            let frame = self.work_buffer.frames.pop().unwrap();
            if let Child::Move { found, .. } = frame.child {
                self.unplace_listed(frame.node.player_idx, frame.node.ply, found);
            }
        }
        self.work_buffer.pending = None;
    }

    // the principal variation of the deepest pass that finished: each move
    // with the value of the position it is played from, for its mover, read
    // from the table to the end of the line or as deep as that pass went; a
    // position the table cannot answer exactly is searched again with a full
    // window, but while a stopped pass waits, it ends the line, as a search
    // would replace entries the pass reads. A stopped solve's line starts with
    // the move it answers with. The line read last is read again while the
    // position, the mover, the deepest finished pass, and that move stay
    #[inline]
    pub fn collect_pv(
        &mut self,
        player_idx: u8,
        out: &mut Vec<(equity::Equity, movegen::Play)>,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<()> {
        self.rooted(root_moves, |solver| {
            solver.collect_pv_rooted(player_idx, out)
        })
    }

    #[inline]
    fn collect_pv_rooted(
        &mut self,
        player_idx: u8,
        out: &mut Vec<(equity::Equity, movegen::Play)>,
    ) -> error::Returns<()> {
        self.keep_line_rooted(player_idx)?;
        if let Some(line) = &self.work_buffer.line {
            out.clone_from(&line.plies);
        }
        Ok(())
    }

    // the first move of the line collect_pv_rooted reads, none where it reads
    // none, with no copy of the line
    fn first_of_pv_rooted(&mut self, player_idx: u8) -> error::Returns<Option<movegen::Play>> {
        self.keep_line_rooted(player_idx)?;
        let line = self.work_buffer.line.as_ref();
        Ok((line.and_then(|line| line.plies.first())).map(|(_, play)| play.clone()))
    }

    // the line of player_idx to move kept, read afresh where the one kept is
    // not of this position, mover and pass
    fn keep_line_rooted(&mut self, player_idx: u8) -> error::Returns<()> {
        let stopped = self.take_depth();
        let search = stopped.is_none();
        let of = self.line_of(player_idx);
        let start = self.work_buffer.answer;
        let found = if (self.work_buffer.line.as_ref()).is_some_and(|line| {
            line.of == of && start.is_none_or(|start| line.start == Some(start))
        }) {
            Ok(())
        } else {
            self.keep_line(of, player_idx, search)
        };
        self.restore_paused_depth(stopped);
        found
    }

    // what a line of player_idx to move is read for: the key of the position
    // to solve, the mover, and the deepest finished pass
    #[inline]
    fn line_of(&mut self, player_idx: u8) -> (u64, u8, i8) {
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        let key = self.root_key(player_idx, self.entering());
        (key, player_idx, self.work_buffer.finished)
    }

    // the line read for of and kept, searching where the table cannot answer
    // only if search
    #[inline]
    fn keep_line(&mut self, of: (u64, u8, i8), player_idx: u8, search: bool) -> error::Returns<()> {
        // the line read into the one kept, its box and its room
        let mut kept = self.work_buffer.line.take();
        let mut plies =
            (kept.as_mut()).map_or_else(Vec::new, |line| std::mem::take(&mut line.plies));
        let check_limits = std::mem::replace(&mut self.work_buffer.check_limits, false);
        let found = self.collect_pv_of(player_idx, &mut plies, search);
        self.work_buffer.check_limits = check_limits;
        let start = found?;
        let line = Line { of, start, plies };
        self.work_buffer.line = Some(match kept {
            Some(mut kept) => {
                *kept = line;
                kept
            }
            None => Box::new(line),
        });
        Ok(())
    }

    // the line, and the move and value it starts with
    #[inline]
    fn collect_pv_of(
        &mut self,
        player_idx: u8,
        out: &mut Vec<(equity::Equity, movegen::Play)>,
        search: bool,
    ) -> error::Returns<Option<(u16, equity::Equity)>> {
        out.clear();
        let mut start = None;
        self.work_buffer.root_player = player_idx;
        self.reset_position();
        let mut player_idx = player_idx;
        let mut scoreless = self.entering();
        let mut depth = self.work_buffer.finished;
        let mut answer = self.work_buffer.answer;
        let mut restricted = self.root_moves.is_some();
        while depth > 0 {
            let key = if restricted {
                self.root_key(player_idx, scoreless.clone())
            } else {
                self.node_key(player_idx, scoreless.clone())
            };
            let fits = |entry: &Entry| {
                entry.bound == Bound::Exact && entry.depth >= depth && entry.play != NO_PLAY
            };
            let entry = match answer.take() {
                Some((play, value)) => Entry {
                    value,
                    play,
                    depth,
                    bound: Bound::Exact,
                },
                None => match self.work_buffer.table.probe(key).filter(fits) {
                    Some(entry) => entry,
                    None => {
                        if !search {
                            break;
                        }
                        self.work_buffer.verdicts.clear();
                        self.work_buffer.at_root = restricted;
                        match self.negamax_eval(
                            0,
                            player_idx,
                            depth,
                            equity::Equity::NEG_INFINITY,
                            equity::Equity::INFINITY,
                            scoreless.clone(),
                        ) {
                            Ok(_) => {}
                            Err(e) if e.is::<LimitStopped>() => break,
                            Err(e) => return Err(e),
                        }
                        match self.work_buffer.table.probe(key).filter(fits) {
                            Some(entry) => entry,
                            None => break,
                        }
                    }
                },
            };
            if start.is_none() {
                start = Some((entry.play, entry.value));
            }
            let value = entry.value;
            // a ply of depth, none for a forced pass, as in the search
            let mut cost = 1;
            if entry.play == PASS_PLAY {
                out.push((
                    value,
                    movegen::Play::Exchange {
                        tiles: [][..].into(),
                    },
                ));
                // a pass answering a pass, or bringing the scoreless turns to
                // the config's count, ends the line
                if self.pass_ends_the_line(scoreless.clone()) {
                    break;
                }
                if restricted {
                    self.generate_root(player_idx, false)?;
                } else {
                    self.generate(0, player_idx, false)?;
                }
                if self.work_buffer.lists[0].is_empty() {
                    cost = 0;
                }
                scoreless = self.after_pass(scoreless);
            } else {
                // the move the table keeps, generated again
                if restricted {
                    self.generate_root(player_idx, false)?;
                } else {
                    self.generate(0, player_idx, false)?;
                }
                let work_buffer = &mut self.work_buffer;
                order(
                    &mut work_buffer.lists[0],
                    &mut work_buffer.orders[0],
                    0,
                    NO_PLAY,
                );
                let Some(candidate) = self.work_buffer.lists[0]
                    .iter()
                    .find(|candidate| candidate.index == entry.play)
                else {
                    break;
                };
                let play = candidate.play.clone();
                let plays_out = candidate.plays_out;
                self.place(player_idx, &play);
                out.push((value, play));
                if plays_out {
                    break;
                }
                scoreless = Scoreless::Counted {
                    passes: 0,
                    zeros: 0,
                };
            }
            restricted = false;
            player_idx = self.next_player(player_idx);
            depth -= cost;
        }
        Ok(start)
    }

    #[inline]
    pub fn print_best_line(
        &mut self,
        player_idx: u8,
        root_moves: &mut Option<RootMoves>,
    ) -> error::Returns<()> {
        self.rooted(root_moves, |solver| {
            solver.print_best_line_rooted(player_idx)
        })
    }

    #[inline]
    fn print_best_line_rooted(&mut self, player_idx: u8) -> error::Returns<()> {
        let mut line = Vec::new();
        self.collect_pv_rooted(player_idx, &mut line)?;
        let mut board_tiles = self.board_tiles.clone();
        let mut racks = self.racks.clone();
        let mut player_racks = self.player_racks.clone();
        let players = players_of::<TWO_PLAYERS, _>(&racks, &player_racks).len();
        let mut leftover_of = None;
        let mut i = 0usize;
        for (equity, play) in &line {
            let player_turn_idx = (player_idx as usize + i) % players;
            let rack = player_of_mut::<TWO_PLAYERS, _>(
                &mut racks,
                &mut player_racks,
                player_turn_idx as u8,
            );
            leftover_of = Some((
                player_turn_idx,
                equity::Equity::new(
                    equity.raw()
                        - match play {
                            movegen::Play::Exchange { .. } => 0,
                            movegen::Play::Place { score, .. } => score.raw(),
                        },
                ),
            ));
            writeln!(
                std::io::stdout(),
                "{:>2}: p{}: {}{:width$} {:>4} {}",
                i,
                player_turn_idx,
                self.game_config.alphabet().fmt_rack(rack),
                "",
                equity,
                play.fmt(&movegen::BoardSnapshot::new(
                    &board_tiles,
                    &self.game_config,
                    &self.graphs,
                    &self.klv
                ))?,
                width = self.game_config.rack_size() as usize - rack.len(),
            )?;
            if let movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score: _,
            } = play
            {
                let strider = self.game_config.board_layout().dim().lane(*down, *lane);

                // place the tiles
                for (i, &tile) in (*idx..).zip(word.iter()) {
                    if tile != 0 {
                        board_tiles[strider.at_in_lane(i)] = tile;
                        let tombstone_idx =
                            rack.iter().rposition(|&t| t == held_tile(tile)).unwrap();
                        rack[tombstone_idx] = 0x80;
                    }
                }
                rack.retain(|&t| t != 0x80);
            }
            i += 1;
        }
        for _ in 0..players {
            let player_turn_idx = (player_idx as usize + i) % players;
            let rack = player_of::<TWO_PLAYERS, _>(&racks, &player_racks, player_turn_idx as u8);
            let leftover = leftover_of
                .filter(|&(player, _)| player == player_turn_idx)
                .map(|(_, leftover)| leftover);
            write!(
                std::io::stdout(),
                " e: p{}: {}",
                player_turn_idx,
                self.game_config.alphabet().fmt_rack(rack)
            )?;
            if let Some(leftover) = leftover {
                write!(
                    std::io::stdout(),
                    "{:width$} {:>4}",
                    "",
                    leftover,
                    width = self.game_config.rack_size() as usize - rack.len(),
                )?;
            }
            writeln!(std::io::stdout())?;
            i += 1;
        }
        display::print_board(
            self.game_config.alphabet(),
            self.game_config.board_layout(),
            &board_tiles,
        )?;
        Ok(())
    }

    #[inline]
    fn report(
        &mut self,
        value: Option<equity::Equity>,
        best: Option<movegen::Play>,
    ) -> error::Returns<()> {
        let work_buffer = &mut self.work_buffer;
        match self.progress.as_mut() {
            Some(progress_fn) => progress_fn(&Progress {
                endgames: work_buffer.in_bag,
                moves: work_buffer.in_bag_moves,
                depth: work_buffer.max_depth,
                value,
                movegen: work_buffer.dur_movegen,
                nodes: work_buffer.searched,
                held: work_buffer.table.held,
                room: work_buffer.table.room(),
                best,
            }),
            None => Ok(()),
        }
    }

    // the game_config, kwg, and arm_tables this solver was made with, by
    // address
    #[inline(always)]
    fn made_with(&self) -> [usize; 3] {
        [
            std::ptr::from_ref::<game_config::GameConfig>(&self.game_config).addr(),
            std::ptr::from_ref(self.graphs.words()).addr(),
            self.graphs.tables_addr(),
        ]
    }

    // a taken table given back, to this solver or another of the same
    // game_config, kwg, and arm_tables; any other is refused the table, which
    // comes back whole
    #[inline(always)]
    pub fn give_table(&mut self, kept: KeptTable) -> Result<(), KeptTable> {
        if kept.made_with != self.made_with() {
            return Err(kept);
        }
        let mut table = kept.table;
        std::mem::swap(&mut self.work_buffer.table, &mut *table);
        self.work_buffer.spare_table = Some(table);
        self.work_buffer.line = kept.line;
        self.work_buffer.cadence = kept.cadence;
        self.restore_paused_depth(kept.stopped.map(|stopped| *stopped));
        Ok(())
    }

    // the table taken out, an empty one left in its place, for a caller that
    // keeps it apart from any solver between solves (a wasm32 page keeps it in
    // a handle, as it can keep no solver)
    #[inline(always)]
    pub fn take_table(&mut self) -> KeptTable {
        // the box the last table given back came in, holding the table it
        // displaced, made as new makes one (in place when it can be)
        let mut table =
            (self.work_buffer.spare_table.take()).unwrap_or_else(|| Box::new(Table::new()));
        table.renew();
        std::mem::swap(&mut self.work_buffer.table, &mut *table);
        KeptTable {
            stopped: self.take_depth().map(Box::new),
            table,
            made_with: self.made_with(),
            line: self.work_buffer.line.take(),
            cadence: self.work_buffer.cadence,
        }
    }

    // a stopped pass taken out of the work buffer with the lists its frames
    // read, for a table taken or a line collected; none without one
    fn take_depth(&mut self) -> Option<Stopped> {
        let work_buffer = &mut self.work_buffer;
        let pass = work_buffer.stopped.take()?;
        let pending = work_buffer.pending.take()?;
        Some(Stopped {
            frames: std::mem::take(&mut work_buffer.frames),
            pending,
            pass,
            proven: work_buffer.proven,
            lists: std::mem::take(&mut work_buffer.lists),
            orders: std::mem::take(&mut work_buffer.orders),
            zones: std::mem::take(&mut work_buffer.zones),
            spent: std::mem::take(&mut work_buffer.spent),
            keeps: std::mem::take(&mut work_buffer.keeps),
            serials: std::mem::take(&mut work_buffer.serials),
            siblings: std::mem::take(&mut work_buffer.siblings),
            generated: work_buffer.generated,
        })
    }

    // a stopped pass set aside put back, to be resumed
    fn restore_paused_depth(&mut self, stopped: Option<Stopped>) {
        if let Some(stopped) = stopped {
            self.restore_depth(stopped);
        }
    }

    fn restore_depth(&mut self, stopped: Stopped) {
        let work_buffer = &mut self.work_buffer;
        work_buffer.frames = stopped.frames;
        work_buffer.pending = Some(stopped.pending);
        work_buffer.stopped = Some(stopped.pass);
        work_buffer.proven = stopped.proven;
        work_buffer.lists = stopped.lists;
        work_buffer.orders = stopped.orders;
        work_buffer.zones = stopped.zones;
        work_buffer.spent = stopped.spent;
        work_buffer.keeps = stopped.keeps;
        work_buffer.serials = stopped.serials;
        work_buffer.siblings = stopped.siblings;
        work_buffer.generated = work_buffer.generated.max(stopped.generated);
        // its plays out were not set aside, and those held are of other lists
        work_buffer.outs.clear();
    }
}

impl<
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const LEAN: bool,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
> EndgameSolver<'a, N, L, LEAN, G, JUMPS, ANY_SIDE>
where
    Arm<LEAN>: ArmPool,
{
    #[inline(always)]
    fn solve_in_bag_below(
        &mut self,
        player_idx: u8,
        beta: equity::Equity,
        limits: &BagLimits,
        exact: &mut bool,
    ) -> error::Returns<equity::Equity> {
        let may_stop = limits.may_stop.get();
        if may_stop && limits.passed(&self.work_buffer.table) {
            limits.stopped.set(true);
            return Err(Box::new(LimitStopped));
        }
        let longest = self.longest_line(player_idx) as i8;
        let depth = longest.min(limits.depth.get());
        self.begin_search(&Limits {
            time: limits.time,
            states: limits.states,
            memory: limits.memory.clone(),
            clock: None,
            stop: limits.stop.clone(),
        });
        let work_buffer = &mut self.work_buffer;
        work_buffer.t0 = Some(limits.t0.clone());
        work_buffer.dur_movegen = limits.dur_movegen.get();
        work_buffer.in_bag = Some(limits.endgames.get());
        work_buffer.in_bag_moves = limits.moves.get();
        work_buffer.resumable = may_stop || work_buffer.stopped.is_some();
        work_buffer.check_limits = may_stop;
        work_buffer.max_depth = depth;
        work_buffer.nodes = 0;
        work_buffer.next_look = work_buffer.cadence;
        work_buffer.cut_short = false;
        self.progress = limits.progress.take();
        let searched = self.root_search(player_idx, depth, equity::Equity::NEG_INFINITY, beta);
        let work_buffer = &mut self.work_buffer;
        limits.dur_movegen.set(work_buffer.dur_movegen);
        limits.endgames.set(limits.endgames.get() + 1);
        limits.nodes.set(limits.nodes.get() + work_buffer.searched);
        limits.progress.set(self.progress.take());
        work_buffer.in_bag = None;
        work_buffer.in_bag_moves = None;
        work_buffer.resumable = false;
        if work_buffer.cut_short {
            limits.stopped.set(true);
            let memory = work_buffer.movegen_cut || work_buffer.memory_cut;
            limits
                .memory_stopped
                .set(limits.memory_stopped.get() || memory);
            return Err(Box::new(LimitStopped));
        }
        let searched = searched?;
        *exact &= searched.complete || depth == longest;
        Ok(searched.value)
    }

    // swap tables with sub, to lend or take back; the values are for one
    // game_config, kwg, and arm_tables, so any other solver is an error
    #[inline(always)]
    fn swap_tables(&mut self, sub: &mut Self) -> error::Returns<()> {
        if !(std::ptr::eq::<game_config::GameConfig>(&*self.game_config, &*sub.game_config)
            && std::ptr::eq(self.graphs.words(), sub.graphs.words())
            && self.graphs.tables_addr() == sub.graphs.tables_addr())
        {
            return Err("tables swap only between solvers of one game and lexicon".into());
        }
        std::mem::swap(&mut sub.work_buffer.table, &mut self.work_buffer.table);
        Ok(())
    }

    // a search with tiles in the bag pools every tile off the board at its
    // root (the mover's rack and the unseen ones): each endgame inside it,
    // whatever the deal, takes its lanes' moves from the same lists
    // (LanePool), each of its threads' pools held to its share of the memory
    // limit (POOL_SHARE)
    fn pool_lanes(
        &mut self,
        mover_rack: &[u8],
        unseen_tally: &[u8],
        memory_limit: Option<MemoryLimit>,
        threads: usize,
    ) {
        let most = self.game_config.rack_size() as usize;
        // the lean arm, whose builds hold little memory (the wasm's), pools
        // nothing (holds no pool): each lane is walked with the rack
        let Some(PoolParts {
            lanes,
            next_deal: deal,
            ..
        }) = Arm::<LEAN>::parts(&mut self.work_buffer.pool)
        else {
            return;
        };
        // written in the buffer's own deal, as each solve of a search pools
        deal.mover.clear();
        deal.mover.extend_from_slice(mover_rack);
        deal.mover.sort_unstable();
        deal.pool.clone_from(&deal.mover);
        for (tile, &count) in unseen_tally.iter().enumerate() {
            deal.pool
                .extend(std::iter::repeat_n(tile as u8, count as usize));
        }
        deal.pool.sort_unstable();
        deal.budget = memory_limit.map_or(usize::MAX, |limit| {
            limit.bytes / (POOL_SHARE * threads.max(1))
        });
        lanes.adopt_deal(deal, most);
    }

    // the search with any number of tiles in the bag: the mover commits to a
    // move not knowing which of the tiles they cannot see are in it, and each
    // move is valued over every split of those tiles into the opponent's rack
    // and the bag, weighed by the deals that give it, what each player knows
    // after it as the position's model says (PegModel, BagSearch). The answer
    // is the move with the most wins (a tie counted half), then the best mean
    // margin, ties going to the move found first (in_bag_moves's order)
    #[inline]
    pub fn solve_peg(
        &mut self,
        position: PegBagPosition,
        choices: PegBagChoices,
        limits: &Limits,
        threads: usize,
        first: &[movegen::Play],
    ) -> error::Returns<Result<PegBagResult, PegUnsupported>>
    where
        N: Sync,
    {
        let mut progress = match self.kept_peg.take() {
            Some(mut progress) => {
                progress.renew(&self.game_config, position, choices)?;
                progress
            }
            None => Box::new(PegBagProgress::new(&self.game_config, position, choices)?),
        };
        let result = self.resume_peg(&mut progress, limits, threads, first);
        self.kept_peg = Some(progress);
        result
    }

    // the search with tiles in the bag that progress holds, going on from
    // where the last solve given it stopped, its moves valued on this many
    // threads (a wasm build runs one whatever is given), those in first first
    #[inline]
    pub fn resume_peg(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        limits: &Limits,
        threads: usize,
        first: &[movegen::Play],
    ) -> error::Returns<Result<PegBagResult, PegUnsupported>>
    where
        N: Sync,
    {
        let mut result = self.resume_peg_best(progress, limits, threads, first)?;
        if let Ok(result) = &mut result {
            result.moves = progress.answer_moves(0..usize::MAX);
        }
        Ok(result)
    }

    // resume and report the leader of each pass before the next one starts.
    pub fn resume_peg_reporting(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        limits: &Limits,
        threads: usize,
        first: &[movegen::Play],
        mut report: impl FnMut(PegBagPass) -> error::Returns<()>,
    ) -> error::Returns<Result<PegBagResult, PegUnsupported>>
    where
        N: Sync,
    {
        let mut result =
            self.resume_peg_best_with(progress, limits, threads, first, Some(&mut report))?;
        if let Ok(result) = &mut result {
            result.moves = progress.answer_moves(0..usize::MAX);
        }
        Ok(result)
    }

    // the search as resume_peg, its answer without the moves (moves empty),
    // which progress.answer_moves then lists as far as asked
    #[inline]
    pub fn resume_peg_best(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        limits: &Limits,
        threads: usize,
        first: &[movegen::Play],
    ) -> error::Returns<Result<PegBagResult, PegUnsupported>>
    where
        N: Sync,
    {
        self.resume_peg_best_with(progress, limits, threads, first, None)
    }

    fn resume_peg_best_with(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        limits: &Limits,
        threads: usize,
        first: &[movegen::Play],
        report: Option<&mut dyn FnMut(PegBagPass) -> error::Returns<()>>,
    ) -> error::Returns<Result<PegBagResult, PegUnsupported>>
    where
        N: Sync,
    {
        let gc = &self.game_config.clone();
        if std::mem::take(&mut progress.renewed) && limits.memory.is_some() {
            progress.let_go_of_kept();
        }
        if exchanges_without_forced_end(gc, &progress.position, progress.mover_unknown) {
            return Ok(Err(PegUnsupported::ExchangeWithoutForcedEnd));
        }
        // an exchange given draws from the bag less the mover's unknown tiles,
        // so it holds no more tiles than are left there
        let bag_len = progress.position.bag_size - progress.mover_unknown;
        let too_many = |play: &movegen::Play| match play {
            movegen::Play::Exchange { tiles } => tiles.len() > bag_len,
            movegen::Play::Place { .. } => false,
        };
        if (progress.root_moves.as_ref()).is_some_and(|root| root.plays.iter().any(too_many)) {
            return Err("root_moves: an exchange of more tiles than the bag holds".into());
        }
        if gc.num_passes_to_end() == 0 && gc.num_zeros_to_end() == 0 {
            return Ok(Err(PegUnsupported::PassWithoutForcedEnd));
        }
        if progress.state.done {
            return Ok(Ok(peg_bag_answer(&progress.state, false)));
        }
        self.work_buffer.clock = limits.clock;
        let mut limits = BagLimits::new(limits, self.progress.take());
        limits.estimates = progress.estimates;
        let (mut sub, mut mg) = match self.take_both(&limits) {
            Ok(both) => both,
            Err(_) if limits.stopped.get() => {
                self.progress = limits.progress.take();
                let memory = !limits.other_passed(&self.work_buffer.table);
                return Ok(Ok(peg_bag_answer(&progress.state, memory)));
            }
            Err(e) => {
                self.progress = limits.progress.take();
                return Err(e);
            }
        };
        // the endgames keep what they learn in this solver's table, lent to
        // the one solving them, so each knows what the others found
        self.swap_tables(&mut sub)?;
        // the search's lane pool, kept with its progress between solves
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        let position = &progress.position;
        // a wasm build has no threads (peg_bag_by)
        let threads = if cfg!(target_family = "wasm") {
            1
        } else {
            threads
        };
        let (rack, unseen) = (&position.mover_rack, &position.unseen_tally);
        sub.pool_lanes(rack, unseen, limits.memory.clone(), threads);
        let result = Self::peg_bag_by(
            &mut sub,
            &self.klv,
            &mut mg,
            progress,
            (first, report),
            &limits,
            threads,
        );
        if progress.state.answer.is_none() {
            // the pass under way is the answer, and it may have valued more
            progress.state.rank_answer();
        }
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        self.swap_tables(&mut sub)?;
        self.keep_sub(sub);
        self.kept_mg = Some(mg);
        self.progress = limits.progress.take();
        progress.endgames += limits.endgames.get();
        progress.nodes += limits.nodes.get();
        Ok(Ok(result?))
    }

    // a move's rows: each split valued again, at the depth of the pass the
    // answer is of, over what that pass valued below the moves (read through,
    // never written). Under a time or state limit, or none, on one thread,
    // they are the rows the search found
    #[inline]
    pub fn peg_bag_rows(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        play: &movegen::Play,
        rows: std::ops::Range<usize>,
        limits: &Limits,
    ) -> error::Returns<Result<PegBagRows, PegBagRowsMissing>> {
        let state = &progress.state;
        let (values, depth) = match state.answer {
            Some((_, depth)) => (&state.answered, depth),
            None => (&state.valued, state.depth),
        };
        let valued = (state.moves.iter().zip(values.iter()))
            .any(|(other, value)| other == play && value.is_some());
        let Some(splits) = progress.splits.get(rows).filter(|_| valued) else {
            return Ok(Err(PegBagRowsMissing::Unvalued));
        };
        let mut limits = BagLimits::new(limits, None);
        limits.estimates = progress.estimates;
        limits.depth.set(depth);
        limits.may_stop.set(true);
        let gc = &self.game_config.clone();
        let (mut sub, mut mg) = match self.take_both(&limits) {
            Ok(both) => both,
            Err(_) if limits.stopped.get() => {
                return Ok(Err(PegBagRowsMissing::Stopped {
                    out_of_memory: true,
                }));
            }
            Err(e) => return Err(e),
        };
        self.swap_tables(&mut sub)?;
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        let position = &progress.position;
        let arenas = &mut progress.arenas;
        let (rack, unseen) = (&position.mover_rack, &position.unseen_tally);
        sub.pool_lanes(rack, unseen, limits.memory.clone(), 1);
        let scoreless = scoreless_counts(position.scoreless);
        let at = |limits: &BagLimits, opp_rack: &[u8], bag: &[u8], pos: &mut InBag| {
            position.after_split(limits, scoreless, opp_rack, bag, pos)
        };
        let score_diff = f64::from(position.score_diff.raw());
        let state = &progress.state;
        let searched = if state.answer.is_none() || state.done {
            Some(&state.searched)
        } else {
            state.answered_searched.as_ref()
        };
        let Some(valued) = searched.map(BagValued::over) else {
            sub.work_buffer.swap_lanes(&mut progress.lanes);
            self.swap_tables(&mut sub)?;
            self.keep_sub(sub);
            self.kept_mg = Some(mg);
            return Ok(Err(PegBagRowsMissing::Stopped {
                out_of_memory: true,
            }));
        };
        let found = (|| {
            let tiles = gc.alphabet().len() as usize;
            BagArena::at_least(arenas, 1, tiles, position.bag_size, &limits)?;
            let mut search = BagSearch {
                gc,
                graphs: &self.graphs,
                klv: &self.klv,
                sub: &mut sub,
                mg: &mut mg,
                valued: &valued,
                limits: &limits,
                model: position.model.clone(),
                exact: true,
                hand_overs: &[],
                hand_over: None,
                ply: 0,
                arena: &mut arenas[0],
                heap: None,
                mover_unknown: progress.mover_unknown,
                challenged_off: progress.challenged_off,
                shown: &progress.shown,
            };
            let mut found = PegBagRows::default();
            for split in splits {
                let mut draws = Vec::new();
                let (value, win) =
                    value_root_split(&mut search, split, &at, play, score_diff, Some(&mut draws))?;
                let (_, bag, ways) = split;
                limits.room(&mut found.hypotheses, 1)?;
                limits.room(&mut found.wins, 1)?;
                limits.room(&mut found.draws, 1)?;
                let _tiles = limits.reserve(bag.iter().map(|&count| count as usize).sum())?;
                (found.hypotheses).push((tiles_of(bag), *ways, reported_split_margin(value)));
                found.wins.push(win);
                found.draws.push(draws);
            }
            Ok(found)
        })();
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        self.swap_tables(&mut sub)?;
        self.keep_sub(sub);
        self.kept_mg = Some(mg);
        match found {
            Ok(found) => Ok(Ok(found)),
            Err(_) if limits.stopped.get() => Ok(Err(PegBagRowsMissing::Stopped {
                out_of_memory: limits.out_of_memory(),
            })),
            Err(e) => Err(e),
        }
    }

    // a move followed to the game's end for one order of the bag (the bag's
    // tiles in the order they are drawn, the move's draw first; the opponent's
    // rack the tiles unseen less these): the move, then each reply as the
    // random-draws model makes it, both racks known and each later draw
    // weighed over the tiles it may bring, the draws themselves taken from the
    // order (tiles an exchange throws back going under the rest), and once the
    // bag is empty the endgame's best line. The mover's lead at the game's end
    // gives the outcome. Within the limits: an error where one stops it
    pub fn peg_line(
        &mut self,
        progress: &mut PegBagProgress<LEAN>,
        play: &movegen::Play,
        order: &[u8],
        limits: &Limits,
    ) -> error::Returns<PegLine> {
        let position = &progress.position;
        if progress.mover_unknown != 0 || progress.challenged_off {
            return Err("a line: only for a mover whose whole rack is known".into());
        }
        // the play fits the board and the mover's rack (its words and score
        // taken as given)
        PegBagProgress::played_root(&self.game_config, position, play.clone(), false)?;
        // the opponent's rack: the tiles unseen less the bag's (the order,
        // taken as given)
        let room = &mut progress.line_room;
        room.rest.clone_from(&position.unseen_tally);
        room.bag.clear();
        room.bag.resize(room.rest.len(), 0);
        for &tile in order {
            room.rest[tile as usize] -= 1;
            room.bag[tile as usize] += 1;
        }
        room.opp_rack.clear();
        for (tile, &count) in (0u8..).zip(room.rest.iter()) {
            room.opp_rack
                .extend(std::iter::repeat_n(tile, count as usize));
        }
        let given = limits;
        let limits = BagLimits::new(limits, None);
        limits.depth.set(COMPLETE);
        limits.may_stop.set(limits.is_limited());
        let gc = &self.game_config.clone();
        let (mut sub, mut mg) = self.take_both(&limits)?;
        self.swap_tables(&mut sub)?;
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        let position = &progress.position;
        let arenas = &mut progress.arenas;
        let room = &mut progress.line_room;
        sub.pool_lanes(
            &position.mover_rack,
            &position.unseen_tally,
            limits.memory.clone(),
            1,
        );
        let scoreless = scoreless_counts(position.scoreless);
        let valued = BagValued::new(1);
        let mover = position.mover;
        let found = (|| {
            let tiles = gc.alphabet().len() as usize;
            BagArena::at_least(arenas, 1, tiles, position.bag_size, &limits)?;
            let mut pos = InBag::default();
            position.after_split(&limits, scoreless, &room.opp_rack, &room.bag, &mut pos)?;
            let mut search = BagSearch {
                gc,
                graphs: &self.graphs,
                klv: &self.klv,
                sub: &mut sub,
                mg: &mut mg,
                valued: &valued,
                limits: &limits,
                model: PegModel::RandomDraws,
                exact: true,
                hand_overs: &[],
                hand_over: None,
                ply: 0,
                arena: &mut arenas[0],
                heap: None,
                mover_unknown: 0,
                challenged_off: false,
                shown: &[],
            };
            search.line_for_order(&mut pos, (play, order), (room, given))
        })();
        sub.work_buffer.swap_lanes(&mut progress.lanes);
        self.swap_tables(&mut sub)?;
        self.keep_sub(sub);
        self.kept_mg = Some(mg);
        let (plays, gained) = found?;
        let other = (mover ^ 1) as usize;
        let margin = i64::from(gained[mover as usize]) - i64::from(gained[other]);
        let lead = i64::from(position.score_diff.raw()) + margin;
        Ok(PegLine {
            plays,
            gained: gained.map(equity::Equity::new),
            outcome: lead.cmp(&0),
        })
    }

    // the search with tiles in the bag, its endgames solved by sub. Deepening,
    // the first pass values the placements by score, highest first, then the
    // other moves, and each later pass the moves best first by the pass
    // before; a limit may stop it anywhere, and the answer is the best move of
    // the deepest pass that valued every move, or, the first stopped, the best
    // of those it valued, none before it valued one. A pass keeps what it has
    // valued, so a solve resuming it goes on at the move it stopped at, and
    // the positions it valued below that move stay valued (state.searched)
    fn peg_bag_by(
        sub: &mut Self,
        klv: &klv::Klv<L>,
        mg: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        progress: &mut PegBagProgress<LEAN>,
        (priority, mut report): PegBagWatch<'_, '_>,
        limits: &BagLimits,
        threads: usize,
    ) -> error::Returns<PegBagResult>
    where
        N: Sync,
    {
        let gc = &sub.game_config.clone();
        let graphs = &sub.graphs.clone(); // a share, as sub is lent on
        let may_stop = limits.is_limited();
        let PegBagProgress {
            position,
            splits,
            moves_at,
            part: _,
            estimates: _,
            mover_unknown,
            root_moves: selected,
            challenged_off,
            shown,
            steered,
            cuts,
            state,
            endgames: _,
            nodes: _,
            lanes: _,
            arenas,
            renewed: _,
            split_lists: _,
            line_room: _,
        } = progress;
        let cuts = &*cuts;
        let tiles = gc.alphabet().len() as usize;
        match BagArena::at_least(arenas, 1, tiles, position.bag_size, limits) {
            Ok(()) => {}
            Err(_) if limits.stopped.get() => {
                return Ok(peg_bag_answer(state, limits.out_of_memory()));
            }
            Err(e) => return Err(e),
        }
        let scoreless = scoreless_counts(position.scoreless);
        let at = |limits: &BagLimits, opp_rack: &[u8], bag: &[u8], pos: &mut InBag| {
            position.after_split(limits, scoreless, opp_rack, bag, pos)
        };
        // a wasm build has no threads
        let threads = if cfg!(target_family = "wasm") {
            1
        } else {
            threads.max(1)
        };
        if state.moves.is_empty() {
            // the moves are the same whatever the split: they read only the
            // board, the mover's rack, and how many tiles the bag holds (so a
            // part's are made at the whole's first split)
            let (opp_rack, bag) = &*moves_at;
            // the root's lists, made once a search at their full lengths, so
            // no pass grows them. Where the memory limit has no room for them
            // the search stops before it starts, nothing kept, and the next
            // step tries again
            let mut lists = (
                std::mem::take(&mut state.moves),
                std::mem::take(&mut state.order),
                std::mem::take(&mut state.valued),
                std::mem::take(&mut state.answered),
                std::mem::take(&mut state.reached),
                (
                    std::mem::take(&mut state.ranked),
                    std::mem::take(&mut state.places),
                ),
            );
            // the position and the scratch the root's moves are made in: the
            // first arena's kept ones, or under a memory limit, which counts
            // what the program holds, ones made for this alone
            let arena = &mut arenas[0];
            let mut lent = arena.take_lists(0);
            let (mut own_pos, mut own_scratch) = (InBag::default(), Vec::new());
            let (pos, scratch) = if limits.memory.is_some() {
                (&mut own_pos, &mut own_scratch)
            } else {
                (&mut arena.root, &mut lent.scratch)
            };
            let filled = (|| -> error::Returns<()> {
                let (moves, order, valued, answered, reached, (ranked, places)) = &mut lists;
                at(limits, opp_rack, bag, pos)?;
                if let Some(selected) = selected {
                    refill(limits, moves, selected.plays.len())?;
                    for play in &selected.plays {
                        let _word = limits.reserve(play_word_len(play))?;
                        moves.push(play.clone());
                    }
                } else {
                    let bag_len = pos.bag_len() - *mover_unknown;
                    root_moves::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
                        gc,
                        graphs,
                        klv,
                        &mut *mg,
                        (pos, bag_len),
                        (moves, scratch),
                        limits,
                    )?;
                }
                let n = moves.len();
                refill(limits, order, n)?;
                refill(limits, valued, n)?;
                refill(limits, answered, n)?;
                refill(limits, reached, n)?;
                refill(limits, ranked, n)?;
                refill(limits, places, n)
            })();
            arena.give_lists(0, lent);
            if let Err(e) = filled {
                // nothing kept: the lists given back empty, as the state was
                let (moves, order, valued, answered, reached, (ranked, places)) = lists;
                (state.moves, state.order, state.valued) = (moves, order, valued);
                (state.answered, state.reached) = (answered, reached);
                (state.ranked, state.places) = (ranked, places);
                state.moves.clear();
                state.order.clear();
                state.valued.clear();
                state.answered.clear();
                state.reached.clear();
                state.ranked.clear();
                state.places.clear();
                // out of memory only when no other limit has passed, as passed
                // notes it
                if limits.stopped.get() {
                    return Ok(peg_bag_answer(
                        state,
                        !limits.other_passed(&sub.work_buffer.table),
                    ));
                }
                return Err(e);
            }
            let (moves, mut order, mut valued, answered, reached, ranks) = lists;
            order.extend(0..moves.len());
            order.sort_unstable_by_key(|&i| {
                let score = match &moves[i] {
                    movegen::Play::Place { score, .. } => *score,
                    _ => equity::Equity::NEG_INFINITY,
                };
                (std::cmp::Reverse(score), i)
            });
            valued.resize_with(moves.len(), || None);
            (state.moves, state.order, state.valued) = (moves, order, valued);
            (state.answered, state.reached) = (answered, reached);
            (state.ranked, state.places) = ranks;
            state.pass_exact = true;
            state.depth = if limits.estimates { 1 } else { COMPLETE };
        }
        // what each move took in each split, which orders the threads' tasks:
        // kept only while the search runs on threads (a step may be given more
        // threads than the one before, set_threads)
        let cells = state.moves.len().checked_mul(splits.len());
        if threads > 1 && cells != Some(state.took.len()) {
            // none made, the next step tries again; none either where the
            // memory limit has no room for them (refused, the search stopped),
            // and then the threads' pass values none (value_on_threads)
            state.took = Vec::new();
            let room = match cells {
                None => Some(Reserved::NONE),
                Some(n) => (limits)
                    .reserve(n.saturating_mul(std::mem::size_of::<std::time::Duration>()))
                    .ok(),
            };
            if let Some(_cells) = room {
                state.took = cells_of(cells, std::time::Duration::ZERO)?;
            }
        }
        let score_diff = f64::from(position.score_diff.raw());
        if state.searched.shards.is_empty() {
            state.searched = BagValued::new(threads);
        }
        if !state.done && (may_stop || threads > 1) && state.kept_splits.is_empty() {
            if let Err(e) = limits.room(&mut state.kept_splits, state.moves.len()) {
                if limits.stopped.get() {
                    return Ok(peg_bag_answer(state, limits.out_of_memory()));
                }
                return Err(e);
            }
            state.kept_splits.resize_with(state.moves.len(), Vec::new);
        }
        if !steered.is_empty() && state.standing.len() != state.moves.len() {
            state.stand(steered);
        }

        while !state.done {
            if !state.standing.is_empty() && !state.steer_order() {
                return Ok(peg_bag_answer(state, limits.out_of_memory()));
            }
            prioritize(&mut state.order[state.next..], priority, |&i, play| {
                state.moves[i] == *play
            });
            limits.depth.set(state.depth);
            let stopped = if threads > 1 {
                Self::value_on_threads(
                    sub,
                    klv,
                    &mut *mg,
                    state,
                    PegBagRoot {
                        splits,
                        at: &at,
                        score_diff,
                        arenas: &mut *arenas,
                        model: position.model.clone(),
                        cuts: *cuts,
                        mover_unknown: *mover_unknown,
                        challenged_off: *challenged_off,
                        shown,
                    },
                    limits,
                    threads,
                )?
            } else {
                let mut stopped = false;
                let arena = &mut arenas[0];
                let mut beat = (*cuts && !state.reached.is_empty()).then(|| {
                    let best = peg_bag_best(&state.reached, &state.valued);
                    halves_down(state.valued[best].as_ref().unwrap().win, splits)
                });
                while let Some(&i) = state.order.get(state.next) {
                    limits.moves.set(Some((state.next, state.order.len())));
                    limits.may_stop.set(may_stop);
                    let mut search = BagSearch {
                        gc,
                        graphs,
                        klv,
                        sub: &mut *sub,
                        mg: &mut *mg,
                        valued: &state.searched,
                        limits,
                        model: position.model.clone(),
                        exact: true,
                        hand_overs: &[],
                        hand_over: None,
                        ply: 0,
                        arena: &mut *arena,
                        heap: None,
                        mover_unknown: *mover_unknown,
                        challenged_off: *challenged_off,
                        shown,
                    };
                    let play = &state.moves[i];
                    let order = if beat.is_some() {
                        &state.split_order[..]
                    } else {
                        &[]
                    };
                    let found = &mut state.split_found;
                    let above = (*cuts && !state.reached.is_empty()).then(|| {
                        let best = peg_bag_best(&state.reached, &state.valued);
                        let value = state.valued[best].as_ref().unwrap();
                        let kept = state.best_splits_of == Some(best);
                        AboveBest {
                            best: (value.win, value.marg, best),
                            i,
                            splits: if kept { &state.best_splits[..] } else { &[] },
                        }
                    });
                    let kept = match state.kept_splits.get_mut(i) {
                        Some(kept) => {
                            let missing = splits.len() - kept.len();
                            if let Err(e) = limits.room(kept, missing) {
                                if limits.stopped.get() {
                                    stopped = true;
                                    break;
                                }
                                return Err(e);
                            }
                            kept.resize(splits.len(), None);
                            &mut kept[..]
                        }
                        None => &mut [],
                    };
                    match value_root_move(
                        &mut search,
                        splits,
                        &at,
                        play,
                        (score_diff, beat, above),
                        order,
                        (found, kept),
                    ) {
                        Ok(value) => {
                            if let Some(kept) = state.kept_splits.get_mut(i) {
                                drop(std::mem::take(kept));
                            }
                            if *cuts {
                                let halves = halves_down(value.win, splits);
                                beat = Some(beat.map_or(halves, |beat| beat.max(halves)));
                                if state.split_order.is_empty() && !value.cut {
                                    let found = &state.split_found;
                                    let order = &mut state.split_order;
                                    if refill(limits, order, splits.len()).is_ok() {
                                        order.extend(0..splits.len());
                                        order.sort_by(|&a, &b| {
                                            found[a].1.total_cmp(&found[b].1).then(a.cmp(&b))
                                        });
                                    }
                                }
                            }
                            let cut = value.cut;
                            state.pass_exact &= value.exact;
                            state.valued[i] = Some(value);
                            state.reached.push(i);
                            state.next += 1;
                            if !cut && peg_bag_best(&state.reached, &state.valued) == i {
                                state.best_splits_of = None;
                                state.best_splits.clear();
                                let room = limits.room(&mut state.best_splits, splits.len());
                                if room.is_ok() && state.split_found.len() == splits.len() {
                                    state.best_splits.extend_from_slice(&state.split_found);
                                    state.best_splits_of = Some(i);
                                }
                            }
                        }
                        Err(_) if limits.stopped.get() => {
                            stopped = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                stopped
            };
            if stopped {
                if state.answer.is_none() {
                    // no pass valued every move: the best of those valued, if
                    // any
                    return Ok(peg_bag_answer(state, limits.out_of_memory()));
                }
                break;
            }
            state.searched.clear_pauses();
            for kept in &mut state.kept_splits {
                drop(std::mem::take(kept));
            }
            let best = peg_bag_best(&state.reached, &state.valued);
            state.answer = Some((best, state.depth));
            let done = state.pass_exact || state.depth == COMPLETE;
            if !done {
                // the next pass values the moves best first by this one,
                // afresh; each list keeps its room
                std::mem::swap(&mut state.order, &mut state.reached);
                state.reached.clear();
                let valued = &state.valued;
                (state.order).sort_unstable_by(|&a, &b| peg_bag_ranks(valued, a, b));
            }
            if !state.standing.is_empty() {
                state.carry_paused();
            }
            std::mem::swap(&mut state.answered, &mut state.valued);
            state.valued.clear();
            state.best_splits_of = None;
            state.valued.resize_with(state.answered.len(), || None);
            state.rank_answer();
            if done {
                state.done = true;
                break;
            }
            state.next = 0;
            state.split_order.clear();
            state.pass_exact = true;
            let kept = state.answered_searched.take();
            state.answered_searched = (state.searched).deepen_keeping(kept, limits.memory.clone());
            state.depth += 1;
            if let Some(report) = report.as_mut() {
                let value = state.answered[best].as_ref().unwrap();
                report(PegBagPass {
                    depth: state.depth - 1,
                    moves: state.moves.len(),
                    leader: PegBagMove {
                        play: state.moves[best].clone(),
                        win_pct: value.win,
                        expected_margin: Some(value.expected_margin),
                        exact: value.exact,
                        cut: false,
                    },
                })?;
            }
        }
        if state.answer.is_none() {
            unreachable!("the first move of the first pass is always valued");
        }
        Ok(peg_bag_answer(state, limits.out_of_memory()))
    }

    // a pass's moves from state.next on, valued on threads. Each thread takes
    // the next move and split not yet taken, the costliest by the pass before
    // first: a costly move's splits spread over the threads, and none is begun
    // as the others end. This thread works with sub (its listener and the
    // table lent to it); each other one works with a solver of its own, given
    // the table it left the pass before (state.tables). They run on one clock,
    // sharing what they value below the moves (state.searched). Whether a
    // limit stopped the pass; the moves it valued in every split then go first
    // in the order, so a solve resuming the pass goes on after them
    fn value_on_threads<At: Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()> + Sync>(
        sub: &mut Self,
        klv: &klv::Klv<L>,
        mg: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
        state: &mut PegBagState<LanesOf<LEAN>>,
        root: PegBagRoot<'_, At>,
        limits: &BagLimits,
        threads: usize,
    ) -> error::Returns<bool>
    where
        N: Sync,
    {
        use std::sync::atomic::{
            AtomicBool, AtomicU64, AtomicUsize,
            Ordering::{AcqRel, Relaxed},
        };
        let PegBagRoot {
            splits,
            at,
            score_diff,
            arenas,
            model,
            cuts,
            mover_unknown,
            challenged_off,
            shown,
        } = root;
        let gc = &sub.game_config.clone();
        let graphs = &sub.graphs.clone(); // a share, as sub is lent on
        let run_letters = &sub.run_letters.clone();
        let may_stop = limits.is_limited();
        let base = state.next;
        let rest = state.order.len() - base;
        let num_splits = splits.len();
        // each thread's room to work in (BagArena), this one's first, sized
        // for the tiles of the game and of the bag
        let tiles = gc.alphabet().len() as usize;
        let bag_len = (splits.first()).map_or(0, |(_, bag, _)| {
            bag.iter().map(|&count| count as usize).sum()
        });
        match BagArena::at_least(arenas, threads, tiles, bag_len, limits) {
            Ok(()) => {}
            Err(_) if limits.stopped.get() => {
                return Ok(true); // stopped, nothing valued
            }
            Err(e) => return Err(e),
        }
        let (mine, theirs) = arenas.split_at_mut(1);
        let tasks = rest * num_splits;
        // what each move took, none where the memory limit had no room for it
        if state.took.len() != state.moves.len() * num_splits {
            return Ok(true); // stopped, nothing valued
        }
        for &i in &state.order[base..] {
            let row = &mut state.kept_splits[i];
            let missing = num_splits - row.len();
            if let Err(e) = limits.room(row, missing) {
                if limits.stopped.get() {
                    return Ok(true);
                }
                return Err(e);
            }
            row.resize(num_splits, None);
        }
        let kept = &state.kept_splits;
        let Ok(lists) = limits.reserve(
            tasks * (std::mem::size_of::<usize>() + std::mem::size_of::<HandOver>())
                + rest
                    * (std::mem::size_of::<AtomicUsize>()
                        + 2 * std::mem::size_of::<AtomicU64>()
                        + std::mem::size_of::<AtomicBool>()),
        ) else {
            return Ok(true); // stopped, nothing valued
        };
        let next = AtomicUsize::new(0);
        // the tasks (each a move's place in the rest of the order and a
        // split), the costliest by the pass before first, ties in the order
        let mut taking = cells_of(Some(tasks), 0usize)?;
        (taking.iter_mut().enumerate()).for_each(|(task, at)| *at = task);
        taking.retain(|&task| {
            let i = state.order[base + task / num_splits];
            kept[i][task % num_splits].is_none()
        });
        taking.sort_by_key(|&task| {
            let i = state.order[base + task / num_splits];
            std::cmp::Reverse(state.took[i * num_splits + task % num_splits])
        });
        // each move's splits not yet valued, and the moves valued in every one
        let unvalued = (state.order[base..].iter())
            .map(|&i| AtomicUsize::new(kept[i].iter().filter(|cell| cell.is_none()).count()))
            .collect::<Vec<_>>();
        let moves_valued = AtomicUsize::new(state.reached.len());
        let all = splits.iter().map(|split| split.2).sum::<u64>().max(1);
        state.lost.clear();
        state.lost.resize_with(rest, || AtomicU64::new(0));
        state.won.clear();
        state.won.resize_with(rest, || AtomicU64::new(0));
        state.cut.clear();
        state.cut.resize_with(rest, || AtomicBool::new(false));
        let (lost, won, cut) = (&state.lost[..], &state.won[..], &state.cut[..]);
        for (m, &i) in state.order[base..].iter().enumerate() {
            for (split, saved) in splits.iter().zip(&kept[i]) {
                if let Some((_, win, _)) = *saved {
                    let ways = split.2;
                    lost[m].fetch_add(2 * ways - halves_up(win, ways), Relaxed);
                    won[m].fetch_add((win * (2 * ways) as f64).floor() as u64, Relaxed);
                }
            }
        }
        let beat = AtomicU64::new(if cuts && !state.reached.is_empty() {
            let best = peg_bag_best(&state.reached, &state.valued);
            halves_down(state.valued[best].as_ref().unwrap().win, splits)
        } else {
            0
        });
        let stop = AtomicBool::new(false);
        // any thread's memory limit stopped it
        let refused = AtomicBool::new(false);
        let memory_stopped = AtomicBool::new(false);
        let on_one_clock = limits.on_one_clock();
        let (order, moves) = (&state.order, &state.moves);
        // each task's hand-over (HandOver), and how many tasks that hand the
        // turn over are still being valued
        let hand_overs = (0..tasks).map(|_| HandOver::new()).collect::<Vec<_>>();
        let handing = AtomicUsize::new(0);
        // a thread's share: each move and split it valued (by its task, the
        // move's place in the rest of the order times the splits, plus the
        // split's), with the value, the chance to win, whether it was exact,
        // and the time it took; and whether a limit stopped it
        type Share = (Vec<(usize, f64, f64, bool, std::time::Duration)>, bool);
        let stopped_by = |limits: &BagLimits| {
            stop.store(true, Relaxed);
            refused.fetch_or(limits.refused.get(), Relaxed);
            memory_stopped.fetch_or(limits.memory_stopped.get(), Relaxed);
        };
        let work = |search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
                    limits: &BagLimits|
         -> error::Returns<Share> {
            let mut mine = Vec::new();
            // the margins of a move helped with, kept from one to the next
            let mut margins = Vec::new();
            while !stop.load(Relaxed) {
                let Some(&task) = taking.get(next.fetch_add(1, Relaxed)) else {
                    break;
                };
                let (m, s) = (task / num_splits, task % num_splits);
                if cuts {
                    let most = 2 * all - lost[m].load(Relaxed);
                    if cut[m].load(Relaxed) || most < beat.load(Relaxed) {
                        cut[m].store(true, Relaxed);
                        continue;
                    }
                }
                limits
                    .moves
                    .set(Some((moves_valued.load(Relaxed), order.len())));
                limits.may_stop.set(may_stop);
                search.exact = true;
                let play = &moves[order[base + m]];
                let began = limits.t0.elapsed();
                let hands_over = matches!(play, movegen::Play::Exchange { .. });
                if hands_over {
                    handing.fetch_add(1, Relaxed);
                    search.hand_over = Some(task);
                }
                let valued = value_root_split(search, &splits[s], at, play, score_diff, None);
                if hands_over {
                    search.hand_over = None;
                    handing.fetch_sub(1, Relaxed);
                }
                match valued.and_then(|found| limits.room(&mut mine, 1).map(|()| found)) {
                    Ok((value, win)) => {
                        let took = limits.t0.elapsed().saturating_sub(began);
                        mine.push((task, value, win, search.exact, took));
                        let ways = splits[s].2;
                        lost[m].fetch_add(2 * ways - halves_up(win, ways), Relaxed);
                        let down = (win * (2 * ways) as f64).floor() as u64;
                        won[m].fetch_add(down, Relaxed);
                        if unvalued[m].fetch_sub(1, AcqRel) == 1 {
                            moves_valued.fetch_add(1, Relaxed);
                            if cuts && !cut[m].load(Relaxed) {
                                beat.fetch_max(won[m].load(Relaxed), Relaxed);
                            }
                        }
                    }
                    Err(_) if limits.stopped.get() => {
                        stopped_by(limits);
                        return Ok((mine, true));
                    }
                    Err(e) => {
                        stop.store(true, Relaxed);
                        return Err(e);
                    }
                }
            }
            // no task left: while a task that hands the turn over is valued,
            // help the one with the most moves left, from the end
            while !stop.load(Relaxed) {
                let open = (hand_overs.iter())
                    .filter_map(|help| {
                        let work = help.opened()?;
                        let back = help.back.load(Relaxed);
                        let left = back.saturating_sub(help.forward.load(Relaxed) + 1);
                        (left > 0).then_some((help, work, left))
                    })
                    .max_by_key(|(_, _, left)| *left);
                let Some((help, work, _)) = open else {
                    if handing.load(Relaxed) == 0 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                };
                let Some(j) = help.take_back() else {
                    continue;
                };
                let floor = help.floor.load(Relaxed);
                let floor = (floor != NO_FLOOR).then(|| f64::from_bits(floor));
                let (info, work, splits) = &*work;
                // the info set a root move handed over is a move below the
                // root
                search.ply = 1;
                margins.clear();
                let helped = search.info_move(info, &work[j], splits, floor, &mut margins);
                search.ply = 0;
                match helped {
                    Ok(_) => {}
                    Err(_) if limits.stopped.get() => {
                        stopped_by(limits);
                        return Ok((mine, true));
                    }
                    Err(e) => {
                        stop.store(true, Relaxed);
                        return Err(e);
                    }
                }
            }
            memory_stopped.fetch_or(limits.memory_stopped.get(), Relaxed);
            Ok((mine, false))
        };
        let valued = &state.searched;
        let hand_overs = &hand_overs[..];
        let memory = limits.memory.clone();
        let others = threads - 1;
        let deal_bytes = (sub.work_buffer.lane_pool())
            .map_or(0, |lanes| lanes.deal.pool.len() + lanes.deal.mover.len());
        let Ok(_others) = limits.reserve(
            deal_bytes
                + growth(&state.tables, others.saturating_sub(state.tables.len()))
                + growth(&state.lanes, others.saturating_sub(state.lanes.len()))
                + growth(&sub.helpers, others.saturating_sub(sub.helpers.len())),
        ) else {
            return Ok(true); // stopped, nothing valued
        };
        let (other_endgames, other_nodes) = (&AtomicU64::new(0), &AtomicU64::new(0));
        // each other thread's table and lane pool as the pass before left them
        let mut kept = std::mem::take(&mut state.tables);
        kept.resize_with(threads - 1, || None);
        let mut pools = std::mem::take(&mut state.lanes);
        pools.resize_with(threads - 1, Default::default);
        // the main solver's deal, read before its search takes sub (none on
        // the lean arm, which pools nothing)
        if let Some(main) = sub.work_buffer.lane_pool() {
            let (deal, most) = (&main.deal, gc.rack_size());
            for lanes in &mut pools {
                if let Some(lanes) = Arm::<LEAN>::lanes(lanes) {
                    lanes.adopt_deal(deal, most as usize);
                }
            }
        }
        // and its solver and generator, made at its first pass and kept
        let mut helpers = std::mem::take(&mut sub.helpers);
        helpers.resize_with(threads - 1, || None);
        let (shares, kept, pools, helpers) = std::thread::scope(|s| {
            let handles = (kept
                .into_iter()
                .zip(pools)
                .zip(helpers)
                .zip(theirs.iter_mut()))
            .map(|(((table, lanes), helper), arena)| {
                let work = &work;
                let (memory, on_one_clock, model) = (&memory, &on_one_clock, &model);
                s.spawn(move || {
                    let fresh = (Some(klv), memory.clone());
                    let own = Self::of_helper(gc, graphs, run_letters, helper, fresh);
                    let mut own = match own {
                        Ok(own) => own,
                        Err(e) => return (Err(e), table, lanes, None),
                    };
                    if let Some(table) = table {
                        // made by a solver of this game and lexicon, so taken
                        let _ = own.give_table(table);
                    }
                    let mut lanes = lanes;
                    own.work_buffer.swap_lanes(&mut lanes);
                    drop(lanes); // the buffer's own, let go as before
                    let limits = BagLimits::on_the_clock(on_one_clock.clone());
                    let mut mg = match own.take_mg(&limits) {
                        Ok(mg) => mg,
                        Err(e) => {
                            let mut lanes = Default::default();
                            own.work_buffer.swap_lanes(&mut lanes);
                            let table = own.take_table();
                            return (Err(e), Some(table), lanes, Some(own.into_helper()));
                        }
                    };
                    let mut search = BagSearch {
                        gc,
                        graphs,
                        klv,
                        sub: &mut own,
                        mg: &mut mg,
                        valued,
                        limits: &limits,
                        model: model.clone(),
                        exact: true,
                        hand_overs,
                        hand_over: None,
                        ply: 0,
                        arena,
                        heap: None,
                        mover_unknown,
                        challenged_off,
                        shown,
                    };
                    let share = work(&mut search, &limits);
                    other_endgames.fetch_add(limits.endgames.get(), Relaxed);
                    other_nodes.fetch_add(limits.nodes.get(), Relaxed);
                    own.kept_mg = Some(mg);
                    let mut lanes = Default::default();
                    own.work_buffer.swap_lanes(&mut lanes);
                    let table = own.take_table();
                    (share, Some(table), lanes, Some(own.into_helper()))
                })
            })
            .collect::<Vec<_>>();
            let mut search = BagSearch {
                gc,
                graphs,
                klv,
                sub: &mut *sub,
                mg,
                valued,
                limits,
                model: model.clone(),
                exact: true,
                hand_overs,
                hand_over: None,
                ply: 0,
                arena: &mut mine[0],
                heap: None,
                mover_unknown,
                challenged_off,
                shown,
            };
            let mine = work(&mut search, limits);
            let (mut shares, mut kept, mut pools, mut helpers) =
                (vec![mine], Vec::new(), Vec::new(), Vec::new());
            for handle in handles {
                let (share, table, lanes, helper) = handle.join().unwrap();
                shares.push(share);
                kept.push(table);
                pools.push(lanes);
                helpers.push(helper);
            }
            (shares, kept, pools, helpers)
        });
        state.tables = kept;
        state.lanes = pools;
        sub.helpers = helpers;
        state.others.0 += other_endgames.load(Relaxed);
        state.others.1 += other_nodes.load(Relaxed);
        if refused.load(Relaxed) {
            limits.refused.set(true);
        }
        if memory_stopped.load(Relaxed) {
            limits.memory_stopped.set(true);
        }
        let mut stopped = false;
        drop(lists);
        for share in shares {
            let (mine, stopped_here) = share?;
            stopped |= stopped_here;
            for (task, value, win, exact, took) in mine {
                let i = state.order[base + task / num_splits];
                let split = task % num_splits;
                state.kept_splits[i][split] = Some((value, win, exact));
                state.took[i * num_splits + split] = took;
            }
        }
        let (mut taken, mut left) = (Vec::new(), Vec::new());
        for (m, &i) in state.order[base..].iter().enumerate() {
            let per_split = &mut state.kept_splits[i];
            if cut[m].load(Relaxed) && !per_split.iter().all(Option::is_some) {
                let exact =
                    (per_split.iter()).all(|found| found.as_ref().is_none_or(|found| found.2));
                let (mut win, mut marg, mut total) = (0.0, 0.0, 0u64);
                for ((_, _, ways), found) in splits.iter().zip(per_split.iter()) {
                    if let Some((value, chance, _)) = found {
                        win += *ways as f64 * chance;
                        marg += *ways as f64 * value;
                        total += ways;
                    }
                }
                let most = (win + (all - total) as f64) / all as f64;
                let mean = peg_bag_value(win, marg, total, exact)?;
                state.valued[i] = Some(PegBagValue {
                    win: most,
                    cut: true,
                    ..mean
                });
                state.pass_exact &= exact;
                state.reached.push(i);
                taken.push(i);
                drop(std::mem::take(per_split));
            } else if per_split.iter().all(Option::is_some) {
                let exact = (per_split.iter()).all(|found| found.as_ref().unwrap().2);
                let (mut win, mut marg, mut total) = (0.0, 0.0, 0u64);
                for ((_, _, ways), found) in splits.iter().zip(per_split.iter()) {
                    let (value, chance, _) = found.unwrap();
                    win += *ways as f64 * chance;
                    marg += *ways as f64 * value;
                    total += ways;
                }
                let value = peg_bag_value(win, marg, total, exact)?;
                state.pass_exact &= value.exact;
                state.valued[i] = Some(value);
                state.reached.push(i);
                taken.push(i);
                drop(std::mem::take(per_split));
            } else {
                left.push(i);
            }
        }
        state.order.truncate(base);
        state.next += taken.len();
        state.order.extend(taken);
        state.order.extend(left);
        Ok(stopped)
    }
}

#[derive(Debug)]
pub enum PegUnsupported {
    ExchangeWithoutForcedEnd,
    PassWithoutForcedEnd,
}

impl std::fmt::Display for PegUnsupported {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PegUnsupported::ExchangeWithoutForcedEnd => f.write_str(
                "exchange is legal with these tiles in the bag but scoreless turns \
                 never force the game to end, so this position is not solvable",
            ),
            PegUnsupported::PassWithoutForcedEnd => f.write_str(
                "no count of scoreless turns ends the game, so passes could go on \
                 for good and this position is not solvable",
            ),
        }
    }
}

// a position with tiles in the bag to search: the mover, the board, the
// mover's rack, the tiles they cannot see (a count per tile), how many of
// those are in the bag (the rest on the opponent's rack), the mover's lead,
// the passes and scoreless turns so far, each player's exchanges, what the
// search takes each player to know, and the tiles of the unseen the mover
// knows are on the opponent's rack (none, or a phony's taken back)
#[derive(Clone)]
pub struct PegBagPosition {
    pub mover: u8,
    pub board: Vec<u8>,
    pub mover_rack: Vec<u8>,
    pub unseen_tally: Vec<u8>,
    pub bag_size: usize,
    pub score_diff: equity::Equity,
    pub scoreless: [u16; 2],
    pub exchanges: [i16; 2],
    pub model: PegModel,
    pub opponent_known: Vec<u8>,
}

// what a search with tiles in the bag takes each player to know once the first
// move is made. InfoSets, the target: each player to move chooses blind, by
// the mean over every split of what they cannot see (weighed by its deals) of
// the other's value as the other then sees it, until the bag empties; the
// chance to win counts first, then the mean margin. Not the whole game either:
// a player infers nothing from the other's moves, and two blind players may
// want mixed strategies. RandomDraws, a fast approximation: only the first
// move is blind, both racks then known, each draw averaged over every set of
// tiles it may bring
#[derive(Clone, PartialEq)]
pub enum PegModel {
    InfoSets,
    RandomDraws,
}

impl PegBagPosition {
    // the position after a split (the other's rack and the bag), after these
    // scoreless turns, its mover to move, made in pos
    fn after_split(
        &self,
        limits: &BagLimits,
        scoreless: [u8; 2],
        opp_rack: &[u8],
        bag: &[u8],
        pos: &mut InBag,
    ) -> error::Returns<()> {
        let mover = self.mover;
        let mut racks: [&[u8]; 2] = [&[], &[]];
        racks[mover as usize] = &self.mover_rack;
        racks[(mover ^ 1) as usize] = opp_rack;
        pos.fill(limits, &self.board, racks, bag)?;
        pos.mover = mover;
        pos.passes = scoreless[0];
        pos.zeros = scoreless[1];
        pos.answering = scoreless[0] > 0; // the game's last turn a pass
        pos.exchanges = self.exchanges;
        Ok(())
    }
}

// part: (k, n) values only the splits whose index is k mod n; the n parts'
// rows, merged by their deals, are the whole search's. estimates: passes
// follow plies only to their depth, valuing a cut-short line by its score.
// cuts: a move is no longer valued once it cannot win as often as the best one
// valued before it. mover_unknown: the mover holds this many tiles more than
// mover_rack, which no one knows, dealt as the opponent's are: of the bag_size
// tiles off the opponent's rack, the bag holds the rest. The search draws them
// with what the mover's first move draws, which deals them alike, and checks
// that move against the bag alone; a pass draws them alone, and a value cut
// short at that move is the mean over their draws. roots: the moves it values
pub struct PegBagChoices {
    pub part: (usize, usize),
    pub estimates: bool,
    pub cuts: bool,
    pub mover_unknown: usize,
    pub roots: PegBagRoots,
}

// the moves a search with tiles in the bag values: every move; only these
// (RootMoves::checked's); or the move played alone, as it was played: its
// score as given and its words standing whatever they are, or, challenged off
// (whatever move it was), the turn lost with the board and the racks as they
// were, counted as GameState::challenged_off counts it, refused where the
// board or the mover's rack could not hold it
pub enum PegBagRoots {
    Every,
    Only(RootMoves),
    Played(movegen::Play, bool), // challenged off
}

// a search with tiles in the bag that goes on across solves: each split of the
// tiles the mover cannot see (the opponent's rack, the bag's counts, the deals
// giving it), what it is, how far it has got, and the endgames and nodes its
// solves searched on the thread solving it
pub struct PegBagProgress<const LEAN: bool = false>
where
    Arm<LEAN>: ArmPool,
{
    position: PegBagPosition,
    splits: Vec<(Vec<u8>, Vec<u8>, u64)>,
    moves_at: (Vec<u8>, Vec<u8>), // the whole's first split, for root moves
    part: (usize, usize),
    estimates: bool,
    mover_unknown: usize, // its choices'
    root_moves: Option<RootMoves>,
    challenged_off: bool,              // its choices'
    shown: Vec<u8>,                    // tiles a play challenged off showed
    steered: Vec<(movegen::Play, u8)>, // those not running
    cuts: bool,
    state: PegBagState<LanesOf<LEAN>>,
    endgames: u64,
    nodes: u64,
    lanes: LanesOf<LEAN>,    // its endgames' lane pool, on its thread
    arenas: Vec<BagArena>,   // each thread's search room, this thread's first
    renewed: bool,           // by renew, not yet solved
    split_lists: SplitLists, // renew's
    line_room: LineRoom,     // peg_line's
}

// what peg_line fills, kept for the next: the opponent's rack as a tally and
// as tiles, the bag's tally, the order (with the tiles exchanges throw back),
// a draw's and a throw's tallies, and an endgame's line
struct LineRoom {
    rest: Vec<u8>,
    bag: Vec<u8>,
    opp_rack: Vec<u8>,
    order: Vec<u8>,
    drawn: Vec<u8>,
    thrown: Vec<u8>,
    line: Vec<(equity::Equity, movegen::Play)>,
}

impl LineRoom {
    // the LineRoom holding nothing
    fn empty() -> Self {
        Self {
            rest: Vec::new(),
            bag: Vec::new(),
            opp_rack: Vec::new(),
            order: Vec::new(),
            drawn: Vec::new(),
            thrown: Vec::new(),
            line: Vec::new(),
        }
    }
}

impl<const LEAN: bool> PegBagProgress<LEAN>
where
    Arm<LEAN>: ArmPool,
{
    // the root moves of PegBagRoots::Played: the move played alone, or a pass
    // where it was challenged off, refused where the board or the mover's rack
    // could not hold it
    fn played_root(
        game_config: &game_config::GameConfig,
        position: &PegBagPosition,
        play: movegen::Play,
        challenged_off: bool,
    ) -> error::Returns<RootMoves> {
        use std::hash::BuildHasher;
        let play = if challenged_off {
            movegen::Play::Exchange {
                tiles: [][..].into(),
            }
        } else {
            play
        };
        let mut rack = position.mover_rack.clone();
        match &play {
            movegen::Play::Exchange { tiles } => {
                game_state::use_tiles(&mut rack, tiles.iter().copied())?;
            }
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            } => {
                let dim = game_config.board_layout().dim();
                dim.check_span(*down, *lane, *idx, word.len())?;
                let strider = dim.lane(*down, *lane);
                for (i, &tile) in (*idx..).zip(word.iter()) {
                    if tile != 0 && position.board[strider.at_in_lane(i)] != 0 {
                        return Err("cannot place a tile onto an occupied square".into());
                    }
                }
                let placed = word.iter().filter(|&&tile| tile != 0);
                game_state::use_tiles(&mut rack, placed.map(|&tile| held_tile(tile)))?;
            }
        }
        let pass = matches!(&play, movegen::Play::Exchange { tiles } if tiles.is_empty());
        let plays = vec![play];
        let key = fash::MyHasherDefault::default().hash_one(&plays).max(1);
        Ok(RootMoves { plays, pass, key })
    }

    // a search of the position, not yet begun; an error for a bag that the
    // tiles the mover cannot see do not fill
    #[inline]
    pub fn new(
        game_config: &game_config::GameConfig,
        position: PegBagPosition,
        choices: PegBagChoices,
    ) -> error::Returns<Self> {
        match Self::new_within(game_config, position, choices, None)? {
            Some(progress) => Ok(progress),
            None => unreachable!("no limit refuses the splits"),
        }
    }

    // new, its splits taken only where memory, if given, has room for them
    // all: else none
    #[inline]
    pub fn new_within(
        game_config: &game_config::GameConfig,
        mut position: PegBagPosition,
        choices: PegBagChoices,
        memory: Option<&MemoryLimit>,
    ) -> error::Returns<Option<Self>> {
        let PegBagChoices {
            part,
            estimates,
            cuts,
            mover_unknown,
            roots,
        } = choices;
        let mut shown = Vec::new();
        let (root_moves, challenged_off) = Self::checked(
            game_config,
            &mut position,
            (part, mover_unknown),
            roots,
            &mut shown,
        )?;
        let (mut splits, mut moves_at) = (Vec::new(), (Vec::new(), Vec::new()));
        if !Self::split_into(
            &position,
            part,
            memory,
            &mut splits,
            &mut moves_at,
            &mut SplitLists::new(),
        )? {
            return Ok(None);
        }
        Ok(Some(Self {
            position,
            splits,
            moves_at,
            part,
            estimates,
            mover_unknown,
            root_moves,
            challenged_off,
            shown,
            steered: Vec::new(),
            cuts,
            state: Default::default(),
            endgames: 0,
            nodes: 0,
            lanes: Default::default(),
            arenas: Vec::new(),
            renewed: false,
            split_lists: SplitLists::new(),
            line_room: LineRoom::empty(),
        }))
    }

    // the search of another position, as new makes it, in place: the lists of
    // its splits, of its lane pool, and of its rooms kept for it (let go at
    // its first solve under a memory limit, as new holds none)
    pub fn renew(
        &mut self,
        game_config: &game_config::GameConfig,
        mut position: PegBagPosition,
        choices: PegBagChoices,
    ) -> error::Returns<()> {
        let PegBagChoices {
            part,
            estimates,
            cuts,
            mover_unknown,
            roots,
        } = choices;
        let (root_moves, challenged_off) = Self::checked(
            game_config,
            &mut position,
            (part, mover_unknown),
            roots,
            &mut self.shown,
        )?;
        let Self {
            position: was_position,
            splits,
            moves_at,
            part: was_part,
            estimates: was_estimates,
            mover_unknown: was_unknown,
            root_moves: was_roots,
            challenged_off: was_off,
            shown: _,
            steered,
            cuts: was_cuts,
            state,
            endgames,
            nodes,
            lanes,
            arenas,
            renewed,
            split_lists,
            line_room: _,
        } = self;
        Self::split_into(&position, part, None, splits, moves_at, split_lists)?;
        let tiles = game_config.alphabet().len() as usize;
        if arenas.first().is_some_and(|arena| arena.tiles != tiles) {
            arenas.clear();
        }
        *was_position = position;
        (*was_part, *was_estimates, *was_cuts) = (part, estimates, cuts);
        (*was_unknown, *was_roots, *was_off) = (mover_unknown, root_moves, challenged_off);
        steered.clear();
        state.renew();
        (*endgames, *nodes) = (0, 0);
        if let Some(lanes) = Arm::<LEAN>::lanes(lanes) {
            lanes.renew();
        }
        *renewed = true;
        Ok(())
    }

    // a renewed search as new makes it, for its first solve under a memory
    // limit, which counts what the program holds: what renew kept let go
    fn let_go_of_kept(&mut self) {
        let (mut splits, mut moves_at) = (Vec::new(), (Vec::new(), Vec::new()));
        let lists = &mut SplitLists::new();
        let split = Self::split_into(
            &self.position,
            self.part,
            None,
            &mut splits,
            &mut moves_at,
            lists,
        );
        if let Ok(true) = split {
            (self.splits, self.moves_at) = (splits, moves_at);
        }
        self.state = Default::default();
        self.lanes = Default::default();
        self.arenas = Vec::new();
        self.split_lists = SplitLists::new();
    }

    // the checks new makes of a search's position and choices (the part and
    // the mover's unknown tiles), the mover's rack sorted: the root moves its
    // roots give, and whether the move played was challenged off, the tiles it
    // placed (shown, sorted, none for any other) written over shown
    fn checked(
        game_config: &game_config::GameConfig,
        position: &mut PegBagPosition,
        ((k, n), unknown): ((usize, usize), usize),
        roots: PegBagRoots,
        shown: &mut Vec<u8>,
    ) -> error::Returns<(Option<RootMoves>, bool)> {
        shown.clear();
        if let PegBagRoots::Played(movegen::Play::Place { word, .. }, true) = &roots {
            shown.try_reserve(word.len())?;
            let placed = word.iter().filter(|&&tile| tile != 0);
            shown.extend(placed.map(|&tile| held_tile(tile)));
            shown.sort_unstable();
        }
        let unseen = (position.unseen_tally.iter())
            .map(|&count| count as usize)
            .sum::<usize>();
        if position.bag_size > unseen {
            return Err(format!(
                "bag_size: at most the {unseen} tiles the mover cannot see, found {}",
                position.bag_size
            )
            .into());
        }
        if k >= n {
            return Err(format!("part: k below n, found {k} of {n}").into());
        }
        if unknown > position.bag_size {
            return Err(format!(
                "mover_unknown: at most the {} tiles off the opponent's rack, found {unknown}",
                position.bag_size
            )
            .into());
        }
        position.mover_rack.sort_unstable();
        Ok(match roots {
            PegBagRoots::Every => (None, false),
            PegBagRoots::Only(root) => (Some(root), false),
            PegBagRoots::Played(play, off) => (
                Some(Self::played_root(game_config, position, play, off)?),
                off,
            ),
        })
    }

    // the part's splits of the position (every n-th from the k-th) and the
    // whole's first, written over what splits and moves_at held; false,
    // nothing written, where memory, if given, has no room for them all
    fn split_into(
        position: &PegBagPosition,
        (k, n): (usize, usize),
        memory: Option<&MemoryLimit>,
        splits: &mut Vec<(Vec<u8>, Vec<u8>, u64)>,
        moves_at: &mut (Vec<u8>, Vec<u8>),
        lists: &mut SplitLists,
    ) -> error::Returns<bool> {
        let SplitLists {
            known,
            pool,
            walk: walker,
        } = lists;
        let unseen = (position.unseen_tally.iter())
            .map(|&count| count as usize)
            .sum::<usize>();
        // the part's splits, counted first, so that their list, each rack,
        // each bag's counts, and the first split's copy are taken at their
        // full lengths, once the limit has room for them
        let rack_len = unseen - position.bag_size;
        let counts = position.unseen_tally.len();
        // the opponent's rack holds what the mover knows of it, and the rest
        // of it is split from the rest of the unseen, each split weighed by
        // its own deals
        known.clear();
        known.resize(counts, 0);
        for &tile in &position.opponent_known {
            known[tile as usize] += 1;
        }
        pool.clear();
        pool.extend(
            (position.unseen_tally.iter().zip(known.iter()))
                .map(|(&unseen, &known)| unseen - known),
        );
        let rest_len = rack_len - position.opponent_known.len();
        let walk = (counts + 1) * std::mem::size_of::<usize>() + 2 * counts;
        let Some(walking) = reserve_in(memory, walk) else {
            return Ok(false);
        };
        let mut num_splits = 0;
        each_split(pool, rest_len, walker, &mut |_, _, _| {
            num_splits += 1;
        });
        drop(walking);
        let kept = num_splits / n + usize::from(k < num_splits % n);
        let bytes = (kept.saturating_add(1))
            .saturating_mul(std::mem::size_of::<(Vec<u8>, Vec<u8>, u64)>() + rack_len + counts)
            .saturating_add(walk);
        let Some(_splits) = reserve_in(memory, bytes) else {
            return Ok(false);
        };
        splits.try_reserve_exact(kept.saturating_sub(splits.len()))?;
        let rack = |rest: &[u8], tiles: &mut Vec<u8>| {
            tiles.clear();
            tiles.reserve_exact(rack_len);
            tiles.extend((0u8..).zip(rest).zip(known.iter()).flat_map(
                |((tile, &count), &known)| {
                    std::iter::repeat_n(tile, count as usize + known as usize)
                },
            ));
        };
        let counted = |bag: &[u8], tally: &mut Vec<u8>| {
            tally.clear();
            tally.reserve_exact(bag.len());
            tally.extend_from_slice(bag);
        };
        let (mut i, mut at) = (0, 0);
        each_split(pool, rest_len, walker, &mut |rest, bag, ways| {
            if i == 0 {
                rack(rest, &mut moves_at.0);
                counted(bag, &mut moves_at.1);
            }
            if i % n == k {
                if at == splits.len() {
                    splits.push((Vec::new(), Vec::new(), ways));
                }
                let split = &mut splits[at];
                rack(rest, &mut split.0);
                counted(bag, &mut split.1);
                split.2 = ways;
                at += 1;
            }
            i += 1;
        });
        splits.truncate(at);
        Ok(true)
    }

    // the part it is, k of n (0 of 1 when whole)
    #[inline(always)]
    pub fn part_of(&self) -> (usize, usize) {
        self.part
    }

    // the endgames its solves searched on the thread solving it, and their
    // nodes (the other threads' not counted)
    #[inline(always)]
    pub fn searched(&self) -> (u64, u64) {
        (self.endgames, self.nodes)
    }

    pub fn searched_on_every_thread(&self) -> (u64, u64) {
        let (endgames, nodes) = self.state.others;
        (self.endgames + endgames, self.nodes + nodes)
    }

    // the splits each move is valued over, and the deals giving them
    #[inline(always)]
    pub fn splits(&self) -> (usize, u64) {
        (
            self.splits.len(),
            self.splits.iter().map(|split| split.2).sum(),
        )
    }

    // the pass under way: the moves it has valued, of all it values; none
    // before the search began
    #[inline(always)]
    pub fn moves(&self) -> Option<(usize, usize)> {
        let state = &self.state;
        (!state.order.is_empty()).then_some((state.next, state.order.len()))
    }

    // the moves the last solve's answer valued (PegBagResult::moves)
    #[inline(always)]
    pub fn answer_total(&self) -> usize {
        self.state.ranked.len()
    }

    // those of the last solve's answer's moves, best first, at the places in
    // range (clamped to the moves valued): the same as that slice of
    // PegBagResult::moves, a slice of the ranking kept with the answer
    pub fn answer_moves(&self, range: std::ops::Range<usize>) -> Vec<PegBagMove> {
        let state = &self.state;
        let valued = state.answer_values();
        let to = range.end.min(state.ranked.len());
        let from = range.start.min(to);
        (state.ranked[from..to].iter())
            .map(|&i| {
                let value = valued[i].as_ref().unwrap();
                PegBagMove {
                    play: state.moves[i].clone(),
                    win_pct: value.win,
                    expected_margin: (!value.cut).then_some(value.expected_margin),
                    exact: value.exact && !value.cut,
                    cut: value.cut,
                }
            })
            .collect()
    }

    // where the last solve's answer lists this move, best first (the place
    // answer_moves gives it); none if the answer did not value it
    pub fn answer_place(&self, play: &movegen::Play) -> Option<usize> {
        let state = &self.state;
        let valued = state.answer_values();
        let at =
            (0..state.moves.len()).find(|&i| valued[i].is_some() && state.moves[i] == *play)?;
        Some(state.places[at])
    }

    // the depth of the pass under way, which the answer's will be once it has
    // valued every move (i8::MAX for a pass to the end); none before the
    // search began or once it is done
    #[inline(always)]
    pub fn depth_under_way(&self) -> Option<i8> {
        let state = &self.state;
        (!state.done && !state.moves.is_empty()).then_some(state.depth)
    }

    // the orders the bag's tiles may be drawn in, over every deal of the part:
    // each deal's bag drawn in each order of its tiles, every tile told apart,
    // so that a move's share of wins times these is the orders it wins, a tie
    // counted half (a whole or half count)
    pub fn bag_orders(&self) -> u64 {
        let (_, deals) = self.splits();
        let bag = self.position.bag_size as u64;
        (1..=bag).fold(deals, u64::saturating_mul)
    }

    // the moves the last solve's answer has not valued yet, in the order the
    // search values them: those it has yet to reach in the pass under way, or
    // after a pass, those added since; none it no longer values (removed)
    pub fn answer_unvalued(&self) -> impl Iterator<Item = &movegen::Play> {
        let state = &self.state;
        let valued = state.answer_values();
        let listed = (state.order.iter()).filter(|&&i| valued[i].is_none() && state.live(i));
        let order = &state.order;
        // a move outside the order (paused before the pass began) comes after
        let rest = (0..state.moves.len()).filter(move |&i| {
            valued[i].is_none()
                && state
                    .standing
                    .get(i)
                    .is_some_and(|&s| s & STAND_PAUSED != 0)
                && !order.contains(&i)
        });
        (listed.copied().chain(rest)).map(|i| &state.moves[i])
    }

    pub fn change(&mut self, play: &movegen::Play, change: PegBagChange) -> PegBagStanding {
        let moves = &self.state.moves;
        if !moves.is_empty() && !moves.contains(play) {
            return PegBagStanding::Absent;
        }
        let listed = self.steered.iter().position(|(other, _)| other == play);
        let was = listed.map_or(0, |k| self.steered[k].1);
        let now = stand_after(change, was);
        match listed {
            _ if now == was => {}
            Some(k) if now == 0 => {
                self.steered.remove(k);
            }
            Some(k) => self.steered[k].1 = now,
            None => self.steered.push((play.clone(), now)),
        }
        if now != was && !self.state.moves.is_empty() {
            self.state.stand(&self.steered);
            self.state.steered(play, now);
        }
        standing_of(was)
    }

    #[inline(always)]
    pub fn is_done(&self) -> bool {
        self.state.done
    }
}

pub enum PegBagChange {
    Add,
    Remove,
    Pause,
    Resume,
}

pub enum PegBagStanding {
    Absent,
    Running,
    Paused,
}

fn stand_after(change: PegBagChange, was: u8) -> u8 {
    match change {
        PegBagChange::Add if was == STAND_ABSENT => 0,
        PegBagChange::Resume if was == STAND_PAUSED => 0,
        PegBagChange::Remove => STAND_ABSENT,
        PegBagChange::Pause if was == 0 => STAND_PAUSED,
        _ => was,
    }
}

fn standing_of(stand: u8) -> PegBagStanding {
    match stand {
        STAND_PAUSED => PegBagStanding::Paused,
        STAND_ABSENT => PegBagStanding::Absent,
        _ => PegBagStanding::Running,
    }
}

// an empty bag's first moves (root_plays's), steered as a search with tiles in
// the bag steers its moves: each running, paused, or absent. The running ones
// are the root moves a solve takes, the solve's own while none is steered
pub struct RootSteering {
    plays: Vec<movegen::Play>,
    steered: Vec<(movegen::Play, u8)>, // those not running
    running: Option<RootMoves>,        // once one is steered
}

impl RootSteering {
    #[inline(always)]
    pub fn new(plays: Vec<movegen::Play>) -> Self {
        Self {
            plays,
            steered: Vec::new(),
            running: None,
        }
    }

    // a first move's change: what it was, and whether it changed (a solve's
    // answer then searched afresh); a play that is no first move stays absent
    pub fn change(
        &mut self,
        play: &movegen::Play,
        change: PegBagChange,
    ) -> error::Returns<(PegBagStanding, bool)> {
        if !self.plays.contains(play) {
            return Ok((PegBagStanding::Absent, false));
        }
        let listed = self.steered.iter().position(|(other, _)| other == play);
        let was = listed.map_or(0, |k| self.steered[k].1);
        let now = stand_after(change, was);
        match listed {
            _ if now == was => return Ok((standing_of(was), false)),
            Some(k) if now == 0 => {
                self.steered.remove(k);
            }
            Some(k) => self.steered[k].1 = now,
            None => {
                self.steered.try_reserve(1)?;
                self.steered.push((play.clone(), now));
            }
        }
        use std::hash::BuildHasher;
        let running = self.running.get_or_insert_with(|| RootMoves {
            plays: Vec::new(),
            pass: false,
            key: 0,
        });
        running.plays.clear();
        running.plays.try_reserve(self.plays.len())?;
        running.plays.extend(
            (self.plays.iter())
                .filter(|play| self.steered.iter().all(|(other, _)| other != *play))
                .cloned(),
        );
        running.pass = (running.plays.iter())
            .any(|play| matches!(play, movegen::Play::Exchange { tiles } if tiles.is_empty()));
        running.key = fash::MyHasherDefault::default()
            .hash_one(&running.plays)
            .max(1);
        Ok((standing_of(was), true))
    }

    pub fn standing(&self, play: &movegen::Play) -> PegBagStanding {
        if !self.plays.contains(play) {
            return PegBagStanding::Absent;
        }
        standing_of(self.stand(play))
    }

    fn stand(&self, play: &movegen::Play) -> u8 {
        (self.steered.iter())
            .find(|(other, _)| other == play)
            .map_or(0, |&(_, stand)| stand)
    }

    // the root moves a solve takes: given while none is steered, else the
    // running ones; none when every first move is paused or absent
    pub fn roots<'a>(
        &'a mut self,
        given: &'a mut Option<RootMoves>,
    ) -> Option<&'a mut Option<RootMoves>> {
        if self.steered.is_empty() {
            return Some(given);
        }
        let running = self.running.as_ref()?;
        if running.plays.is_empty() {
            return None;
        }
        Some(&mut self.running)
    }

    fn is_paused(&self, play: &movegen::Play) -> bool {
        self.stand(play) == STAND_PAUSED
    }
}

// an empty bag's first moves as value_first_moves values them, each a limit
// stopped before its first depth left out; best first, where steered the
// absent ones out and the paused ones last
pub struct FirstMoves {
    pub rows: Vec<FirstMove>,
    places: fash::MyHashMap<u64, usize>, // merge's, each row's by its hash
    paused: Vec<FirstMove>,
}

impl Default for FirstMoves {
    #[inline(always)]
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            places: fash::MyHashMap::default(),
            paused: Vec::new(),
        }
    }
}

impl FirstMoves {
    // the moves valued, with the paused moves' rows kept from before
    pub fn replace(
        &mut self,
        valued: Vec<FirstMove>,
        steering: Option<&RootSteering>,
    ) -> error::Returns<()> {
        self.keep_paused(steering);
        self.rows.try_reserve(valued.len())?;
        self.rows
            .splice(0..0, valued.into_iter().filter(|row| row.value.is_some()));
        self.order(steering);
        Ok(())
    }

    // the moves valued, each taking its row unless its row is exact and it is
    // not, the rest kept; best first
    pub fn merge(
        &mut self,
        valued: Vec<FirstMove>,
        steering: Option<&RootSteering>,
    ) -> error::Returns<()> {
        use std::hash::BuildHasher;
        let hasher = fash::MyHasherDefault::default();
        let (rows, places) = (&mut self.rows, &mut self.places);
        rows.try_reserve(valued.len())?;
        places.clear();
        places.try_reserve(rows.len() + valued.len())?;
        for (at, row) in rows.iter().enumerate() {
            places.entry(hasher.hash_one(&row.play)).or_insert(at);
        }
        for row in valued.into_iter().filter(|row| row.value.is_some()) {
            let hash = hasher.hash_one(&row.play);
            let at = match places.get(&hash) {
                Some(&at) if rows[at].play == row.play => Some(at),
                // another play has its hash
                Some(_) => rows.iter().position(|old| old.play == row.play),
                None => None,
            };
            match at {
                Some(at) if !rows[at].exact || row.exact => rows[at] = row,
                None => {
                    places.entry(hash).or_insert(rows.len());
                    rows.push(row);
                }
                _ => {}
            }
        }
        // a sort that keeps the order among equals
        rows.sort_by_key(|row| std::cmp::Reverse(row.value));
        self.order(steering);
        Ok(())
    }

    // only the paused moves' rows, as they were
    pub fn keep_paused(&mut self, steering: Option<&RootSteering>) {
        match steering {
            Some(steering) => self.rows.retain(|row| steering.is_paused(&row.play)),
            None => self.rows.clear(),
        }
    }

    // the absent moves' rows taken out, the paused moves' put last
    fn order(&mut self, steering: Option<&RootSteering>) {
        let Some(steering) = steering.filter(|steering| !steering.steered.is_empty()) else {
            return;
        };
        self.rows
            .retain(|row| steering.stand(&row.play) != STAND_ABSENT);
        self.paused.clear();
        self.paused.extend(
            self.rows
                .extract_if(.., |row| steering.stand(&row.play) != 0),
        );
        self.rows.append(&mut self.paused);
    }
}

struct AboveBest<'b> {
    best: (f64, f64, usize),
    i: usize,
    splits: &'b [(f64, f64)],
}

// a move's value with tiles in the bag over the splits, and its chance to win,
// each from the mover's lead before it
fn value_root_move<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    splits: &[(Vec<u8>, Vec<u8>, u64)],
    at: &impl Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()>,
    play: &movegen::Play,
    (score_diff, beat, above): (f64, Option<u64>, Option<AboveBest<'_>>),
    order: &[usize],
    (found, kept): (&mut Vec<(f64, f64)>, &mut [Option<RootSplitValue>]),
) -> error::Returns<PegBagValue>
where
    Arm<LEAN>: ArmPool,
{
    let depth = search.limits.depth.get();
    let above = above.filter(|_| kept.is_empty());
    if let (Some(above), PegModel::InfoSets, COMPLETE) = (&above, search.model.clone(), depth)
        && splits.len() > 1
        && let Some(value) =
            value_root_splits_above(search, splits, at, play, score_diff, above, found)?
    {
        return Ok(value);
    }
    if let (Some(AboveBest { best, i, .. }), [split], PegModel::InfoSets, COMPLETE) =
        (above, splits, search.model.clone(), depth)
    {
        let bag_len =
            split.1.iter().map(|&count| count as usize).sum::<usize>() - search.mover_unknown;
        let from = (empties_bag(play, bag_len))
            .then(|| least_margin_above(score_diff, score_diff, best, i))
            .flatten();
        if let Some(from) = from {
            found.clear();
            search.limits.room(found, 1)?;
            let valued = value_root_split_from(search, split, at, play, score_diff, from)?;
            found.extend(valued);
            let Some((value, chance)) = valued else {
                let most = from - 1.0;
                return Ok(PegBagValue {
                    win: beats(score_diff + most, 0.0),
                    marg: most + score_diff,
                    expected_margin: checked_expected_margin(most + score_diff)?,
                    exact: search.exact,
                    cut: true,
                });
            };
            let ways = split.2;
            return peg_bag_value(
                ways as f64 * chance,
                ways as f64 * value,
                ways,
                search.exact,
            );
        }
    }
    let (mut win, mut marg, mut total, mut won) = (0.0, 0.0, 0u64, 0u64);
    let all = splits.iter().map(|split| split.2).sum::<u64>().max(1);
    found.clear();
    search.limits.room(found, splits.len())?;
    found.resize(splits.len(), (0.0, 0.0));
    for k in 0..splits.len() {
        let s = order.get(k).copied().unwrap_or(k);
        let split = &splits[s];
        // in halves of a deal: a won split rounds up and the best's share
        // down, so a move whose share could tie the best is kept
        let most = (win + (all - total) as f64) / all as f64;
        if beat.is_some_and(|beat| won + 2 * (all - total) < beat) {
            let mean = peg_bag_value(win, marg, total, search.exact)?;
            return Ok(PegBagValue {
                win: most,
                cut: true,
                ..mean
            });
        }
        let prior_exact = search.exact;
        let (value, chance) = match kept.get_mut(s) {
            Some(Some((value, chance, exact))) => {
                search.exact &= *exact;
                (*value, *chance)
            }
            Some(saved) => {
                search.exact = true;
                let (value, chance) = value_root_split(search, split, at, play, score_diff, None)?;
                *saved = Some((value, chance, search.exact));
                search.exact &= prior_exact;
                (value, chance)
            }
            None => value_root_split(search, split, at, play, score_diff, None)?,
        };
        found[s] = (value, chance);
        let ways = split.2;
        won += halves_up(chance, ways);
        win += ways as f64 * chance;
        marg += ways as f64 * value;
        total += ways;
    }
    let (mut win, mut marg) = (0.0, 0.0);
    for (split, &(value, chance)) in splits.iter().zip(found.iter()) {
        win += split.2 as f64 * chance;
        marg += split.2 as f64 * value;
    }
    peg_bag_value(win, marg, total, search.exact)
}

// a move's value with tiles in the bag in one split, and its chance to win
// there, from the mover's lead before it, under the search's model; the
// mover's unknown tiles in the split's bag, the bag the mover knows of holds
// the rest
#[inline(always)]
fn value_root_split<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    (opp_rack, bag, _): &(Vec<u8>, Vec<u8>, u64),
    at: &impl Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()>,
    play: &movegen::Play,
    score_diff: f64,
    draws: Option<&mut Vec<PegBagDraw>>,
) -> error::Returns<(f64, f64)>
where
    Arm<LEAN>: ArmPool,
{
    // the split's position, and what the mover knows there, in the arena's
    // room for the root
    let mut pos = std::mem::take(&mut search.arena.root);
    at(search.limits, opp_rack, bag, &mut pos)?;
    if search.model == PegModel::InfoSets {
        let mut info = std::mem::take(&mut search.arena.root_info);
        info.of(search.limits, &pos, score_diff as i32, search.shown)?;
        info.bag_len -= search.mover_unknown;
        search.arena.root = pos;
        let found = search.info_split(&info, play, opp_rack, bag);
        search.arena.root_info = info;
        let (win, margin) = found?;
        return Ok((margin + score_diff, win));
    }
    let found = value_root_draws(search, &mut pos, play, score_diff, draws);
    search.arena.root = pos;
    found
}

fn value_root_splits_above<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    splits: &[(Vec<u8>, Vec<u8>, u64)],
    at: &impl Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()>,
    play: &movegen::Play,
    score_diff: f64,
    above: &AboveBest<'_>,
    found: &mut Vec<(f64, f64)>,
) -> error::Returns<Option<PegBagValue>>
where
    Arm<LEAN>: ArmPool,
{
    let bag_len = (splits.first()).map_or(0, |(_, bag, _)| {
        bag.iter().map(|&count| count as usize).sum::<usize>() - search.mover_unknown
    });
    let best = above.splits;
    if best.len() != splits.len()
        || !empties_bag(play, bag_len)
        || best
            .iter()
            .any(|&(value, chance)| chance != beats(value, 0.0))
    {
        return Ok(None);
    }
    let below = above.best.2 < above.i;
    let from = |value: f64| least_margin_past(value, score_diff, below);
    let mut high = false;
    for (split, &(value, _)) in splits.iter().zip(best) {
        if value_root_split_from(search, split, at, play, score_diff, from(value))?.is_some() {
            high = true;
            break;
        }
    }
    let (mut win, mut marg, mut total) = (0.0, 0.0, 0u64);
    if !high {
        for (split, &(value, _)) in splits.iter().zip(best) {
            let most = from(value) - 1.0 + score_diff;
            win += split.2 as f64 * beats(most, 0.0);
            marg += split.2 as f64 * most;
            total += split.2;
        }
        return Ok(Some(PegBagValue {
            cut: true,
            ..peg_bag_value(win, marg, total, search.exact)?
        }));
    }
    found.clear();
    search.limits.room(found, splits.len())?;
    for split in splits {
        let (value, chance) = value_root_split(search, split, at, play, score_diff, None)?;
        found.push((value, chance));
        win += split.2 as f64 * chance;
        marg += split.2 as f64 * value;
        total += split.2;
    }
    Ok(Some(peg_bag_value(win, marg, total, search.exact)?))
}

fn least_margin_past(value: f64, offset: f64, below: bool) -> f64 {
    let past = |m: f64| m + offset > value || (!below && m + offset == value);
    let near = (value - offset).floor();
    if past(near) { near } else { near + 1.0 }
}

fn value_root_split_from<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    (opp_rack, bag, _): &(Vec<u8>, Vec<u8>, u64),
    at: &impl Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()>,
    play: &movegen::Play,
    score_diff: f64,
    from: f64,
) -> error::Returns<Option<(f64, f64)>>
where
    Arm<LEAN>: ArmPool,
{
    let mut pos = std::mem::take(&mut search.arena.root);
    at(search.limits, opp_rack, bag, &mut pos)?;
    let mut info = std::mem::take(&mut search.arena.root_info);
    info.of(search.limits, &pos, score_diff as i32, search.shown)?;
    info.bag_len -= search.mover_unknown;
    search.arena.root = pos;
    let found = search.info_split_from(&info, play, opp_rack, bag, from);
    search.arena.root_info = info;
    Ok(found?.map(|(win, margin)| (margin + score_diff, win)))
}

// value_root_split's value under RandomDraws at pos, with its chance to win,
// each draw the move makes listed on draws where it is given
#[inline(always)]
fn value_root_draws<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    search: &mut BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    pos: &mut InBag,
    play: &movegen::Play,
    score_diff: f64,
    mut draws: Option<&mut Vec<PegBagDraw>>,
) -> error::Returns<(f64, f64)>
where
    Arm<LEAN>: ArmPool,
{
    let limits = search.limits;
    let mut refused = false;
    let value = search.move_value_each(pos, play, |drawn, ways, value| {
        let Some(draws) = draws.as_deref_mut() else {
            return;
        };
        if refused {
            return;
        }
        let tiles = drawn.iter().map(|&count| count as usize).sum::<usize>();
        let room = (limits.room(draws, 1)).and_then(|()| limits.reserve(tiles));
        let Ok(_tiles) = room else {
            refused = true;
            return;
        };
        draws.push(PegBagDraw {
            tiles: tiles_of(drawn),
            ways,
            margin: reported_split_margin(value + score_diff),
            win: 0.0,
        });
    })? + score_diff;
    if refused {
        return Err(limits.stop_refused());
    }
    let mut at_draw = 0;
    let win = search.move_win_each(pos, play, -score_diff, |_, _, win| {
        if let Some(draws) = draws.as_deref_mut() {
            draws[at_draw].win = win;
        }
        at_draw += 1;
    })?;
    debug_assert!(draws.is_none_or(|draws| at_draw == draws.len()));
    Ok((value, win))
}

fn tiles_of(tally: &[u8]) -> Vec<u8> {
    let mut tiles = Vec::with_capacity(tally.iter().map(|&count| count as usize).sum());
    tiles.extend(
        (0u8..)
            .zip(tally.iter())
            .flat_map(|(tile, &count)| std::iter::repeat_n(tile, count as usize)),
    );
    tiles
}

fn halves_up(chance: f64, ways: u64) -> u64 {
    (chance * (2 * ways) as f64).ceil() as u64
}

fn halves_down(share: f64, splits: &[(Vec<u8>, Vec<u8>, u64)]) -> u64 {
    let all = splits.iter().map(|split| split.2).sum::<u64>().max(1);
    (share * (2 * all) as f64).floor() as u64
}

// a move's value, summed over its splits weighed by the deals giving them, and
// whether every endgame valuing it was exact
fn peg_bag_value(win: f64, marg: f64, total: u64, exact: bool) -> error::Returns<PegBagValue> {
    // a part given no split (PegBagProgress::part) has no deals to weigh
    let total = total.max(1);
    let marg = marg / total as f64;
    Ok(PegBagValue {
        win: win / total as f64,
        marg,
        expected_margin: checked_expected_margin(marg)?,
        exact,
        cut: false,
    })
}

// what a pass values each move against: each split of the unseen tiles (the
// other's rack, the bag, and the deals that give it), the position a split
// makes (at), the mover's lead, and the threads' arenas
struct PegBagRoot<'r, At: Fn(&BagLimits, &[u8], &[u8], &mut InBag) -> error::Returns<()> + Sync> {
    splits: &'r [(Vec<u8>, Vec<u8>, u64)],
    at: &'r At,
    score_diff: f64,
    arenas: &'r mut Vec<BagArena>, // each thread's, kept by PegBagProgress
    model: PegModel,
    cuts: bool,
    mover_unknown: usize, // PegBagChoices::mover_unknown
    challenged_off: bool, // PegBagRoots::Played's
    shown: &'r [u8],      // PegBagProgress::shown
}

// the search so far: the moves; the order its pass values them in, the next to
// value, each one's latest value, the time each of its splits took on threads
// in the latest pass to value it, and those the pass has valued; whether all
// the pass's endgames were exact, and its depth; what the search has valued
// below the moves; the table and lane pool each thread but the calling one
// left; the best move of the deepest pass that valued every move, with that
// depth, that pass's values, and what it had valued below the moves as it
// ended (none where the memory limit refused the room); whether that answer is
// final; and the answer's valued moves best first, with each move's place
// among them
type RootSplitValue = (f64, f64, bool);

// the search's state; its helper threads' lane pools each as the arm holds
// them (ArmPool::Lanes)
#[derive(Default)]
struct PegBagState<P> {
    moves: Vec<movegen::Play>,
    order: Vec<usize>,
    next: usize,
    valued: Vec<Option<PegBagValue>>,
    took: Vec<std::time::Duration>,
    reached: Vec<usize>,
    pass_exact: bool,
    depth: i8,
    searched: BagValued,
    tables: Vec<Option<KeptTable>>,
    lanes: Vec<P>,
    answer: Option<(usize, i8)>,
    answered: Vec<Option<PegBagValue>>,
    answered_searched: Option<BagValued>,
    done: bool,
    ranked: Vec<usize>,
    places: Vec<usize>,
    standing: Vec<u8>, // each move's (STAND_*), empty until one is steered
    stale: Vec<bool>,  // each answer value kept from an older pass
    split_order: Vec<usize>,
    split_found: Vec<(f64, f64)>,
    kept_splits: Vec<Vec<Option<RootSplitValue>>>,
    best_splits: Vec<(f64, f64)>,
    best_splits_of: Option<usize>,
    others: (u64, u64),
    lost: Vec<std::sync::atomic::AtomicU64>,
    won: Vec<std::sync::atomic::AtomicU64>,
    cut: Vec<std::sync::atomic::AtomicBool>,
}

// a move's standing in PegBagState::standing, and the marks steer_order sets
const STAND_PAUSED: u8 = 1;
const STAND_ABSENT: u8 = 2;
const MARK_REACHED: u8 = 4;
const MARK_TAKEN: u8 = 8;

impl<P> PegBagState<P> {
    // as Default makes it, for another search, its lists emptied in place
    fn renew(&mut self) {
        let Self {
            moves,
            order,
            next,
            valued,
            took,
            reached,
            pass_exact,
            depth,
            searched,
            tables,
            lanes,
            answer,
            answered,
            answered_searched,
            done,
            ranked,
            places,
            standing,
            stale,
            split_order,
            split_found,
            kept_splits,
            best_splits,
            best_splits_of,
            others,
            lost,
            won,
            cut,
        } = self;
        moves.clear();
        order.clear();
        valued.clear();
        took.clear();
        reached.clear();
        answered.clear();
        ranked.clear();
        places.clear();
        standing.clear();
        stale.clear();
        split_order.clear();
        split_found.clear();
        kept_splits.clear();
        best_splits.clear();
        tables.clear();
        lanes.clear();
        lost.clear();
        won.clear();
        cut.clear();
        (*next, *pass_exact, *depth, *done, *others) = (0, false, 0, false, (0, 0));
        (*answer, *answered_searched, *best_splits_of) = (None, None, None);
        searched.empty();
    }

    fn stand(&mut self, steered: &[(movegen::Play, u8)]) {
        if steered.is_empty() && self.standing.is_empty() {
            return;
        }
        self.standing.clear();
        self.standing.extend(self.moves.iter().map(|play| {
            steered
                .iter()
                .find(|(other, _)| other == play)
                .map_or(0, |&(_, s)| s)
        }));
        self.stale.resize(self.moves.len(), false);
    }

    #[inline(always)]
    fn live(&self, i: usize) -> bool {
        self.standing.get(i).is_none_or(|&s| s & 3 == 0)
    }

    fn steered(&mut self, play: &movegen::Play, now: u8) {
        let Some(i) = self.moves.iter().position(|other| other == play) else {
            return;
        };
        if now == STAND_ABSENT {
            self.valued[i] = None;
            if let Some(value) = self.answered.get_mut(i) {
                *value = None;
            }
        }
        if now != 0 {
            self.best_splits_of = None;
            self.reached.retain(|&other| other != i);
            for values in [&mut self.valued, &mut self.answered] {
                for value in values.iter_mut() {
                    if value.as_ref().is_some_and(|value| value.cut) {
                        *value = None;
                    }
                }
            }
            let valued = &self.valued;
            (self.reached).retain(|&other| valued[other].is_some());
        }
        if let Some((_, depth)) = self.answer {
            let live = (0..self.moves.len())
                .filter(|&k| self.live(k) && self.answered[k].is_some() && !self.stale[k])
                .collect::<Vec<_>>();
            if !live.is_empty() {
                self.answer = Some((peg_bag_best(&live, &self.answered), depth));
            }
        }
        let values = self.answer_values();
        let lacking = (0..self.moves.len())
            .any(|k| self.live(k) && (values[k].is_none() || self.stale.get(k) == Some(&true)));
        if self.done && lacking {
            self.reopen();
        }
        self.rank_answer();
    }

    fn reopen(&mut self) {
        self.done = false;
        if self.answered.len() == self.moves.len() {
            self.valued.clone_from(&self.answered);
        }
        self.best_splits_of = None;
        self.reached.clear();
        for i in 0..self.moves.len() {
            if self.live(i) && self.valued[i].is_some() && !self.stale[i] {
                self.reached.push(i);
            }
        }
        self.order.clear();
        self.order.extend_from_slice(&self.reached);
        self.next = self.reached.len();
        self.pass_exact = (self.reached.iter()).all(|&i| self.valued[i].as_ref().unwrap().exact);
    }

    fn steer_order(&mut self) -> bool {
        for &i in &self.reached {
            self.standing[i] |= MARK_REACHED;
        }
        let mut keep = 0;
        for k in 0..self.order.len() {
            let i = self.order[k];
            let s = self.standing[i];
            if (k < self.next && s & MARK_REACHED != 0) || (k >= self.next && s & 3 == 0) {
                self.order[keep] = i;
                keep += 1;
            }
        }
        self.order.truncate(keep);
        self.next = self.reached.len();
        for &i in &self.order {
            self.standing[i] |= MARK_TAKEN;
        }
        for i in 0..self.moves.len() {
            if self.standing[i] == 0 {
                self.order.push(i);
            }
            self.standing[i] &= 3;
        }
        (0..self.moves.len()).any(|i| self.live(i))
    }

    fn carry_paused(&mut self) {
        for i in 0..self.moves.len() {
            self.stale[i] = false;
            if self.standing[i] & STAND_PAUSED != 0 && self.valued[i].is_none() {
                self.valued[i] = self.answered.get(i).cloned().flatten();
                self.stale[i] = self.valued[i].is_some();
            }
        }
    }

    // the values the answer is of: the deepest pass's that valued every move,
    // or, before one did, the pass's under way
    #[inline(always)]
    fn answer_values(&self) -> &[Option<PegBagValue>] {
        if self.answer.is_some() {
            &self.answered
        } else {
            &self.valued
        }
    }

    // rank the answer's valued moves, best first, and note each one's place:
    // made when an answer is swapped in, and after a solve while the pass
    // under way is the answer
    #[inline]
    fn rank_answer(&mut self) {
        let valued = if self.answer.is_some() {
            &self.answered
        } else {
            &self.valued
        };
        self.ranked.clear();
        (self.ranked).extend((0..valued.len()).filter(|&i| valued[i].is_some()));
        (self.ranked).sort_unstable_by(|&a, &b| peg_bag_ranks(valued, a, b));
        if !self.standing.is_empty() {
            let standing = &self.standing;
            (self.ranked).sort_by_key(|&i| standing[i] & 3 != 0);
        }
        self.places.clear();
        self.places.resize(valued.len(), 0);
        for (place, &i) in self.ranked.iter().enumerate() {
            self.places[i] = place;
        }
    }
}

// a move's value with tiles in the bag: the share of deals it wins (a tie
// counted half), its mean margin, and whether every endgame valuing it was
// searched to its end
#[derive(Clone)]
struct PegBagValue {
    win: f64,
    marg: f64,
    expected_margin: equity::Equity,
    exact: bool,
    cut: bool,
}

// a move's rows with tiles in the bag, for some of its splits: each split's
// (the bag's tiles, the deals giving it, the margin there), its chance to win
// there (wins) and, where the model draws at the root (random draws), each
// draw the move makes there (draws), all in the splits' order
#[derive(Default, PartialEq)]
pub struct PegBagRows {
    pub hypotheses: Vec<(Vec<u8>, u64, equity::Equity)>,
    pub wins: Vec<f64>,
    pub draws: Vec<Vec<PegBagDraw>>,
}

// a move's line to the game's end for one order of the bag
// (EndgameSolver::peg_line): each play with its player, the mover's first, the
// points each player gains from now to the end (the plays' scores and the
// racks counted at the end, as GameState::check_game_ended counts them), by
// player, and how the mover's lead then compares with 0 (greater: a win)
pub struct PegLine {
    pub plays: Vec<(u8, movegen::Play)>,
    pub gained: [equity::Equity; 2],
    pub outcome: std::cmp::Ordering,
}

// a line for one order of the bag (line_for_order): each play with its player,
// and the points each player gains to the game's end
type OrderLine = (Vec<(u8, movegen::Play)>, [i32; 2]);

// why a move has no rows: the answer has no value of it, or a limit stopped
// their search (out of memory when the memory limit did)
#[derive(Debug)]
pub enum PegBagRowsMissing {
    Unvalued,
    Stopped { out_of_memory: bool },
}

// a draw a move makes at the root with tiles left in the bag: the tiles it
// draws, the deals that give them, the margin then, and the chance to win
#[derive(PartialEq)]
pub struct PegBagDraw {
    pub tiles: Vec<u8>,
    pub ways: u64,
    pub margin: equity::Equity,
    pub win: f64,
}

// a move of a search with tiles in the bag and its value: its share of the
// deals won (a tie counted half), its mean margin, and whether every endgame
// valuing it was searched to its end; its rows are
// EndgameSolver::peg_bag_rows's
pub struct PegBagMove {
    pub play: movegen::Play,
    pub win_pct: f64,
    pub expected_margin: Option<equity::Equity>,
    pub exact: bool,
    pub cut: bool,
}

// the leader and coverage of a completed pass before the next pass starts.
pub struct PegBagPass {
    pub depth: i8,
    pub moves: usize,
    pub leader: PegBagMove,
}

type PegBagWatch<'priority, 'report> = (
    &'priority [movegen::Play],
    Option<&'report mut dyn FnMut(PegBagPass) -> error::Returns<()>>,
);

// a search's answer with tiles in the bag: the best move's share of wins and
// mean margin; the move, none if a limit stopped the search before it valued
// one (the share and margin then 0); every move the answering pass valued,
// best first, each with its own; whether it is exact; and the pass it is of (0
// none finished, i8::MAX one to the end)
pub struct PegBagResult {
    pub win_pct: f64,
    pub expected_margin: equity::Equity,
    pub best_move: Option<movegen::Play>,
    pub moves: Vec<PegBagMove>,
    pub exact: bool,
    pub depth: i8,
    pub out_of_memory: bool, // the memory limit stopped the search
}

fn peg_bag_answer<P>(state: &PegBagState<P>, out_of_memory: bool) -> PegBagResult {
    match state.answer {
        Some((best, depth)) => peg_bag_result(
            &state.moves,
            &state.answered,
            Some(best),
            depth,
            state.done && state.pass_exact,
            out_of_memory,
        ),
        None => {
            let best =
                (!state.reached.is_empty()).then(|| peg_bag_best(&state.reached, &state.valued));
            peg_bag_result(&state.moves, &state.valued, best, 0, false, out_of_memory)
        }
    }
}

// the best of these moves: the most wins, then the best mean margin, ties
// going to the move found first
fn peg_bag_best(reached: &[usize], valued: &[Option<PegBagValue>]) -> usize {
    let mut best = reached[0];
    for &i in &reached[1..] {
        let (value, other) = (valued[i].as_ref().unwrap(), valued[best].as_ref().unwrap());
        if value.win > other.win
            || (value.win == other.win
                && (value.marg > other.marg || (value.marg == other.marg && i < best)))
        {
            best = i;
        }
    }
    best
}

// the answer from these values: the best move's, if any, without the moves
// (PegBagProgress::answer_moves lists them)
fn peg_bag_result(
    moves: &[movegen::Play],
    valued: &[Option<PegBagValue>],
    best: Option<usize>,
    depth: i8,
    exact: bool,
    out_of_memory: bool,
) -> PegBagResult {
    let value = best.map(|best| valued[best].as_ref().unwrap());
    PegBagResult {
        win_pct: value.map_or(0.0, |value| value.win),
        expected_margin: value.map_or(equity::Equity::ZERO, |value| value.expected_margin),
        best_move: best.map(|best| moves[best].clone()),
        moves: Vec::new(),
        exact,
        depth,
        out_of_memory,
    }
}

// the first ranks before the second, best first as peg_bag_best ranks them
fn peg_bag_ranks(valued: &[Option<PegBagValue>], a: usize, b: usize) -> std::cmp::Ordering {
    let (x, y) = (valued[a].as_ref().unwrap(), valued[b].as_ref().unwrap());
    (y.win.total_cmp(&x.win))
        .then(y.marg.total_cmp(&x.marg))
        .then(a.cmp(&b))
}

// the points each player gains to the game's end, those gained by plays given,
// with the racks counted at the end as GameState::check_game_ended counts
// them: the player that went out, if one did, gains twice the other's rack
// where the rules say so, else each loses its own rack and that player gains
// them all
fn counted_at_end(
    gc: &game_config::GameConfig,
    mut gained: [i32; 2],
    racks: &[Vec<u8>; 2],
    out: Option<usize>,
) -> [i32; 2] {
    let held = racks
        .each_ref()
        .map(|rack| gc.alphabet().scaled_rack_score(rack).raw());
    match out {
        Some(player) if gc.going_out_doubles() => gained[player] += 2 * held[player ^ 1],
        _ => {
            gained[0] -= held[0];
            gained[1] -= held[1];
            if let Some(player) = out {
                gained[player] += held[0] + held[1];
            }
        }
    }
    gained
}

#[inline(always)]
fn scoreless_counts(counts: [u16; 2]) -> [u8; 2] {
    counts.map(|count| count.min(u16::from(u8::MAX)) as u8)
}

// whether these scoreless turns (the passes, and the zeros, which count the
// passes too) end the game by the config's counts: a count of zero never ends
// it. Given the board, the zeros' count is barred on an empty one when the
// config says so, as the game itself counts
#[inline]
fn scoreless_turns_end(
    gc: &game_config::GameConfig,
    board: Option<&[u8]>,
    passes: u8,
    zeros: u8,
) -> bool {
    let npte = gc.num_passes_to_end();
    let nzte = gc.num_zeros_to_end();
    (npte != 0 && passes >= npte)
        || (nzte != 0
            && zeros >= nzte
            && board.is_none_or(|board| {
                gc.zeros_can_end_empty_board() || board.iter().any(|&tile| tile != 0)
            }))
}

// count the one-in-bag win and mean before clamping the reported margins to
// i32
#[derive(Default)]
struct PegOutcomes {
    deals: u64,
    wins: f64,
    margin: f64,
}

impl PegOutcomes {
    #[inline]
    fn record(&mut self, weight: u32, margin: i64) -> error::Returns<()> {
        self.deals = self
            .deals
            .checked_add(u64::from(weight))
            .ok_or("deal count is out of range")?;
        let weight = f64::from(weight);
        self.wins += weight
            * match margin.cmp(&0) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
        self.margin += weight * margin as f64;
        Ok(())
    }

    #[inline]
    fn averages(&self) -> (f64, f64) {
        if self.deals == 0 {
            (0.0, 0.0)
        } else {
            let deals = self.deals as f64;
            (self.wins / deals, self.margin / deals)
        }
    }
}

#[inline]
pub fn peg_aggregate(
    hypotheses: &[(u32, equity::Equity)],
) -> error::Returns<(f64, equity::Equity)> {
    let mut outcomes = PegOutcomes::default();
    for &(weight, value) in hypotheses {
        outcomes.record(weight, i64::from(value.raw()))?;
    }
    let (win, margin) = outcomes.averages();
    Ok((win, checked_expected_margin(margin)?))
}

// how many ways there are to choose k of n alike tiles, a deal telling them
// apart (each step's product divides exactly: it is C(n, i + 1) times i + 1)
#[inline(always)]
fn binom(n: usize, k: usize) -> u64 {
    (0..k).fold(1u64, |ways, i| ways * (n - i) as u64 / (i + 1) as u64)
}

// each_split's lists, kept from walk to walk: the tiles the walk may yet take
// from each tile on, and a split's two parts
struct SplitWalk {
    cap: Vec<usize>,
    part: Vec<u8>,
    rest: Vec<u8>,
}

impl SplitWalk {
    const fn new() -> Self {
        Self {
            cap: Vec::new(),
            part: Vec::new(),
            rest: Vec::new(),
        }
    }
}

// split_into's lists, kept from search to search: the tiles the mover knows
// are on the opponent's rack and the rest of the unseen (a count each), and
// each_split's
struct SplitLists {
    known: Vec<u8>,
    pool: Vec<u8>,
    walk: SplitWalk,
}

impl SplitLists {
    const fn new() -> Self {
        Self {
            known: Vec::new(),
            pool: Vec::new(),
            walk: SplitWalk::new(),
        }
    }
}

// every way a pool of tiles (a count per tile) splits into n tiles and the
// rest, to f: the n's counts, the rest's counts, and how many deals give that
// split, the product, tile by tile, of the ways to choose the n's copies of
// it. The splits of the tiles one player cannot see into the other's rack and
// the bag, and those of the bag into a draw and what stays, are each this
fn each_split(pool: &[u8], n: usize, walk: &mut SplitWalk, f: &mut impl FnMut(&[u8], &[u8], u64)) {
    let SplitWalk { cap, part, rest } = walk;
    cap.clear();
    cap.resize(pool.len() + 1, 0);
    for t in (0..pool.len()).rev() {
        cap[t] = cap[t + 1] + pool[t] as usize;
    }
    part.clear();
    part.resize(pool.len(), 0);
    rest.clear();
    rest.resize(pool.len(), 0);
    infer::each_tally_of_size(pool, cap, 0, n, part, &mut |part| {
        let mut ways = 1u64;
        for (t, (&p, &taken)) in pool.iter().zip(part).enumerate() {
            rest[t] = p - taken;
            ways *= binom(p as usize, taken as usize);
        }
        f(part, rest, ways);
    });
}

// a position with tiles in the bag as a search with the racks known walks it:
// the board, each rack (sorted), the bag's counts, the player to move, the
// scoreless turns before it (the passes, the zeros, and whether the line's
// move before was a pass), and each player's exchanges so far
#[derive(Default)]
struct InBag {
    board: Vec<u8>,
    racks: [Vec<u8>; 2],
    bag: Vec<u8>,
    mover: u8,
    passes: u8,
    zeros: u8,
    answering: bool, // the line's move before was a pass
    exchanges: [i16; 2],
}

impl Clone for InBag {
    fn clone(&self) -> Self {
        let mut pos = Self::default();
        pos.clone_from(self);
        pos
    }

    // a copy in the room this one holds
    fn clone_from(&mut self, from: &Self) {
        let Self {
            board,
            racks: [rack0, rack1],
            bag,
            mover,
            passes,
            zeros,
            answering,
            exchanges,
        } = from;
        self.board.clone_from(board);
        self.racks[0].clone_from(rack0);
        self.racks[1].clone_from(rack1);
        self.bag.clone_from(bag);
        (self.mover, self.passes, self.zeros) = (*mover, *passes, *zeros);
        (self.answering, self.exchanges) = (*answering, *exchanges);
    }
}

impl InBag {
    #[inline(always)]
    fn fill(
        &mut self,
        limits: &BagLimits,
        board: &[u8],
        racks: [&[u8]; 2],
        bag: &[u8],
    ) -> error::Returns<()> {
        let bag_len = bag.iter().map(|&count| count as usize).sum::<usize>();
        self.board.clear();
        limits.room(&mut self.board, board.len())?;
        self.board.extend_from_slice(board);
        for (rack, from) in self.racks.iter_mut().zip(racks) {
            rack.clear();
            limits.room(rack, from.len() + bag_len)?;
            rack.extend_from_slice(from);
        }
        self.bag.clear();
        limits.room(&mut self.bag, bag.len())?;
        self.bag.extend_from_slice(bag);
        Ok(())
    }

    // the position's key: its board's tiles, each rack's counts, the bag's
    // counts, the mover, the scoreless turns, and the exchanges made
    fn key(&self) -> u64 {
        let mut key = 0;
        for (square, &tile) in self.board.iter().enumerate() {
            if tile != 0 {
                key ^= square_key(square, tile);
            }
        }
        for (player, rack) in (0u8..).zip(self.racks.iter()) {
            key ^= rack_key(player, rack);
        }
        for (tile, &count) in self.bag.iter().enumerate() {
            if count != 0 {
                key ^= zobrist(BAG_KEYS | ((tile as u64) << 8) | u64::from(count));
            }
        }
        if self.mover != 0 {
            key ^= zobrist(SECOND_TO_MOVE);
        }
        key ^= Scoreless::Counted {
            passes: self.passes,
            zeros: self.zeros,
        }
        .key();
        if self.answering {
            key ^= Scoreless::Answering.key();
        }
        for (player, &made) in self.exchanges.iter().enumerate() {
            if made != 0 {
                key ^= exchanges_made_key(player, made);
            }
        }
        key
    }

    // whether a pass here ends the line: answering a pass the line made, or
    // bringing the scoreless turns to the config's count
    #[inline(always)]
    fn a_pass_ends(&self, gc: &game_config::GameConfig) -> bool {
        self.answering
            || scoreless_turns_end(
                gc,
                Some(&self.board),
                self.passes.saturating_add(1),
                self.zeros.saturating_add(1),
            )
    }

    // the scoreless turns before it, to set back once a move is unmade
    #[inline(always)]
    fn turn(&self) -> InBagTurn {
        InBagTurn {
            passes: self.passes,
            zeros: self.zeros,
            answering: self.answering,
        }
    }

    #[inline(always)]
    fn set_turn(&mut self, turn: InBagTurn) {
        self.passes = turn.passes;
        self.zeros = turn.zeros;
        self.answering = turn.answering;
    }

    // the mover passes, the turn not yet passed on; a pass there answers this
    // one. What set_turn unmakes it with
    #[inline(always)]
    fn pass(&mut self) -> InBagTurn {
        let turn = self.turn();
        self.passes = self.passes.saturating_add(1);
        self.zeros = self.zeros.saturating_add(1);
        self.answering = true;
        turn
    }

    // whether the mover's play challenged off here ends the line: as a pass
    // does where the config counts challenges as passes, else as a scoreless
    // turn that ends a run of passes does (GameState::challenged_off)
    #[inline(always)]
    fn a_challenge_ends(&self, gc: &game_config::GameConfig) -> bool {
        if gc.challenges_are_passes() {
            return self.a_pass_ends(gc);
        }
        scoreless_turns_end(gc, Some(&self.board), 0, self.zeros.saturating_add(1))
    }

    // the mover's play challenged off, the turn not yet passed on: a pass
    // where the config counts challenges as passes, else a scoreless turn that
    // ends a run of passes. What set_turn unmakes it with
    #[inline(always)]
    fn challenged_off(&mut self, gc: &game_config::GameConfig) -> InBagTurn {
        if gc.challenges_are_passes() {
            return self.pass();
        }
        let turn = self.turn();
        self.passes = 0;
        self.zeros = self.zeros.saturating_add(1);
        self.answering = false;
        turn
    }

    // how many tiles the bag holds
    #[inline(always)]
    fn bag_len(&self) -> usize {
        self.bag.iter().map(|&count| count as usize).sum()
    }

    // the mover places play, before they draw: the tiles on the board, off the
    // rack, and both scoreless counts back to none. What unplace unmakes it
    // with
    fn place(&mut self, gc: &game_config::GameConfig, play: &movegen::Play) -> InBagTurn {
        let turn = self.turn();
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } = play
        {
            let strider = gc.board_layout().dim().lane(*down, *lane);
            let rack = &mut self.racks[self.mover as usize];
            for (i, &tile) in (*idx..).zip(word.iter()) {
                if tile != 0 {
                    self.board[strider.at_in_lane(i)] = tile;
                    let held = held_tile(tile);
                    let p = rack.iter().rposition(|&t| t == held).unwrap();
                    rack.remove(p);
                }
            }
        }
        self.passes = 0;
        self.zeros = 0;
        self.answering = false;
        turn
    }

    // place unmade: the tiles off the board, back on the rack (sorted), and
    // the scoreless turns as they were
    fn unplace(&mut self, gc: &game_config::GameConfig, play: &movegen::Play, turn: InBagTurn) {
        if let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } = play
        {
            let strider = gc.board_layout().dim().lane(*down, *lane);
            let rack = &mut self.racks[self.mover as usize];
            for (i, &tile) in (*idx..).zip(word.iter()) {
                if tile != 0 {
                    self.board[strider.at_in_lane(i)] = 0;
                    let held = held_tile(tile);
                    rack.insert(rack.partition_point(|&t| t <= held), held);
                }
            }
        }
        self.set_turn(turn);
    }

    // the mover draws these tiles (a count per tile) from the bag
    fn draw(&mut self, drawn: &[u8]) {
        let rack = &mut self.racks[self.mover as usize];
        for (tile, (&d, count)) in (0u8..).zip(drawn.iter().zip(self.bag.iter_mut())) {
            *count -= d;
            rack.extend(std::iter::repeat_n(tile, d as usize));
        }
        rack.sort_unstable();
    }

    // draw unmade: the tiles (a count per tile) off the mover's rack (sorted),
    // back in the bag
    fn undraw(&mut self, drawn: &[u8]) {
        let rack = &mut self.racks[self.mover as usize];
        for (tile, (&d, count)) in (0u8..).zip(drawn.iter().zip(self.bag.iter_mut())) {
            *count += d;
            if d != 0 {
                let p = rack.partition_point(|&t| t < tile);
                rack.drain(p..p + d as usize);
            }
        }
    }

    // the mover puts these tiles (a count per tile) back in the bag
    fn put_back(&mut self, tiles: &[u8]) {
        let rack = &mut self.racks[self.mover as usize];
        for (tile, (&n, count)) in (0u8..).zip(tiles.iter().zip(self.bag.iter_mut())) {
            *count += n;
            for _ in 0..n {
                let p = rack.iter().position(|&t| t == tile).unwrap();
                rack.remove(p);
            }
        }
    }

    // put_back unmade: the tiles (a count per tile) out of the bag, back on
    // the mover's rack (sorted)
    fn take_back(&mut self, tiles: &[u8]) {
        let rack = &mut self.racks[self.mover as usize];
        for (tile, (&n, count)) in (0u8..).zip(tiles.iter().zip(self.bag.iter_mut())) {
            *count -= n;
            if n != 0 {
                let p = rack.partition_point(|&t| t <= tile);
                rack.splice(p..p, std::iter::repeat_n(tile, n as usize));
            }
        }
    }

    // the mover exchanges: draws these tiles, then puts those back (a count
    // per tile each), as GameState::play makes them, the scoreless turns then
    // none but these zeros, and one more exchange made. What unexchange
    // unmakes it with
    fn exchange(&mut self, drawn: &[u8], thrown: &[u8], zeros: u8) -> InBagTurn {
        let turn = self.turn();
        self.draw(drawn);
        self.put_back(thrown);
        self.passes = 0;
        self.zeros = zeros;
        self.answering = false;
        self.exchanges[self.mover as usize] += 1;
        turn
    }

    fn unexchange(&mut self, drawn: &[u8], thrown: &[u8], turn: InBagTurn) {
        self.exchanges[self.mover as usize] -= 1;
        self.set_turn(turn);
        self.take_back(thrown);
        self.undraw(drawn);
    }

    // the turn passes to the other player
    #[inline(always)]
    fn next_turn(&mut self) {
        self.mover ^= 1;
    }

    // what the game's end is worth to the mover when scoreless turns end it:
    // each player loses their own rack
    #[inline(always)]
    fn racks_lost(&self, gc: &game_config::GameConfig) -> f64 {
        let alphabet = gc.alphabet();
        f64::from(
            (alphabet.scaled_rack_score(&self.racks[(self.mover ^ 1) as usize])
                - alphabet.scaled_rack_score(&self.racks[self.mover as usize]))
            .raw(),
        )
    }
}

// a position's scoreless turns before it (InBag), kept to unmake a move
struct InBagTurn {
    passes: u8,
    zeros: u8,
    answering: bool,
}

// what the player to move knows with tiles in the bag, as the search over each
// player's own information walks it: the board, their rack (sorted), what they
// cannot see (a count per tile: the other's rack with the bag) less the tiles
// they know are on the other's rack (known, sorted), the tiles of their rack
// the other knows are there (shown, sorted), how many of those they cannot see
// are in the bag, which player they are, the scoreless turns before it, each
// player's exchanges so far, and their lead
#[derive(Default)]
struct InfoSet {
    board: Vec<u8>,
    rack: Vec<u8>,
    unseen: Vec<u8>,
    known: Vec<u8>,
    shown: Vec<u8>,
    bag_len: usize,
    mover: u8,
    passes: u8,
    zeros: u8,
    answering: bool, // the line's move before was a pass
    exchanges: [i16; 2],
    lead: i32,
}

impl Clone for InfoSet {
    fn clone(&self) -> Self {
        let mut info = Self::default();
        info.clone_from(self);
        info
    }

    // a copy in the room this one holds
    fn clone_from(&mut self, from: &Self) {
        let Self {
            board,
            rack,
            unseen,
            known,
            shown,
            bag_len,
            mover,
            passes,
            zeros,
            answering,
            exchanges,
            lead,
        } = from;
        self.board.clone_from(board);
        self.rack.clone_from(rack);
        self.unseen.clone_from(unseen);
        self.known.clone_from(known);
        self.shown.clone_from(shown);
        (self.bag_len, self.mover, self.passes) = (*bag_len, *mover, *passes);
        (self.zeros, self.answering) = (*zeros, *answering);
        (self.exchanges, self.lead) = (*exchanges, *lead);
    }
}

impl InfoSet {
    // made over as what the mover of pos knows, with this lead, these tiles of
    // their rack known to the other, keeping its buffers
    fn of(
        &mut self,
        limits: &BagLimits,
        pos: &InBag,
        lead: i32,
        shown: &[u8],
    ) -> error::Returns<()> {
        self.fill(
            limits,
            &pos.board,
            &pos.racks[pos.mover as usize],
            &pos.bag,
            &pos.racks[(pos.mover ^ 1) as usize],
        )?;
        self.known.clear();
        self.shown.clear();
        limits.room(&mut self.shown, shown.len())?;
        self.shown.extend_from_slice(shown);
        self.bag_len = pos.bag_len();
        self.mover = pos.mover;
        self.passes = pos.passes;
        self.zeros = pos.zeros;
        self.answering = pos.answering;
        self.exchanges = pos.exchanges;
        self.lead = lead;
        Ok(())
    }

    // made over with this board and rack, what it cannot see the bag's counts
    // with the tiles of unseen, keeping its buffers, within the limits
    #[inline(always)]
    fn fill(
        &mut self,
        limits: &BagLimits,
        board: &[u8],
        rack: &[u8],
        bag: &[u8],
        unseen: &[u8],
    ) -> error::Returns<()> {
        self.board.clear();
        limits.room(&mut self.board, board.len())?;
        self.board.extend_from_slice(board);
        self.rack.clear();
        limits.room(&mut self.rack, rack.len())?;
        self.rack.extend_from_slice(rack);
        self.unseen.clear();
        limits.room(&mut self.unseen, bag.len())?;
        self.unseen.extend_from_slice(bag);
        for &tile in unseen {
            self.unseen[tile as usize] += 1;
        }
        Ok(())
    }

    // its key: the board's tiles, the mover's rack's counts, the tiles known
    // either way, the mover, the scoreless turns (and whether the move before
    // was a pass), the exchanges made, and the lead (what the mover cannot see
    // follows from the board with the rack), kept apart from a position's
    fn key(&self) -> u64 {
        let mut key = zobrist(INFO_SETS) ^ known_key(0, &self.known) ^ known_key(1, &self.shown);
        for (square, &tile) in self.board.iter().enumerate() {
            if tile != 0 {
                key ^= square_key(square, tile);
            }
        }
        key ^= rack_key(self.mover, &self.rack);
        if self.mover != 0 {
            key ^= zobrist(SECOND_TO_MOVE);
        }
        key ^= Scoreless::Counted {
            passes: self.passes,
            zeros: self.zeros,
        }
        .key();
        if self.answering {
            key ^= Scoreless::Answering.key();
        }
        for (player, &made) in self.exchanges.iter().enumerate() {
            if made != 0 {
                key ^= exchanges_made_key(player, made);
            }
        }
        key ^ info_lead_key(self.lead)
    }

    // each split of what the mover cannot see into the other's rack (sorted,
    // the known tiles on it) and the bag (a count per tile), with the deals
    // that give it, in each_split's order, written over the first entries of
    // splits (its entries' buffers kept, one added where it has too few),
    // drawn the room to walk them in; how many
    fn splits(
        &self,
        limits: &BagLimits,
        splits: &mut Vec<(Vec<u8>, Vec<u8>, u64)>,
        drawn: &mut Vec<u8>,
    ) -> error::Returns<usize> {
        let pool = &self.unseen;
        let unseen = pool.iter().map(|&count| count as usize).sum::<usize>();
        let dealt = unseen - self.bag_len;
        let rack_len = dealt + self.known.len();
        drawn.clear();
        limits.room(drawn, pool.len())?;
        drawn.resize(pool.len(), 0);
        let mut num = 0;
        let mut more = first_draw(pool, dealt, drawn);
        while more {
            if num == splits.len() {
                limits.room(splits, 1)?;
                splits.push(Default::default());
            }
            let (rack, bag, ways) = &mut splits[num];
            rack.clear();
            bag.clear();
            limits.room(rack, rack_len)?;
            limits.room(bag, pool.len())?;
            for (tile, (&count, &d)) in (0u8..).zip(pool.iter().zip(drawn.iter())) {
                rack.extend(std::iter::repeat_n(tile, d as usize));
                bag.push(count - d);
            }
            if !self.known.is_empty() {
                rack.extend_from_slice(&self.known);
                rack.sort_unstable();
            }
            *ways = draw_ways(pool, drawn);
            num += 1;
            more = next_draw(pool, drawn);
        }
        Ok(num)
    }

    // the position of one split, everything known, made in pos
    fn at(
        &self,
        limits: &BagLimits,
        other: &[u8],
        bag: &[u8],
        pos: &mut InBag,
    ) -> error::Returns<()> {
        let mut racks: [&[u8]; 2] = [&[], &[]];
        racks[self.mover as usize] = &self.rack;
        racks[(self.mover ^ 1) as usize] = other;
        pos.fill(limits, &self.board, racks, bag)?;
        pos.mover = self.mover;
        pos.passes = self.passes;
        pos.zeros = self.zeros;
        pos.answering = self.answering;
        pos.exchanges = self.exchanges;
        Ok(())
    }

    // what the other knows at one split (their rack other, the bag's counts)
    // after the mover's turn: this board, the mover's tiles sees seen with the
    // bag's, the tiles shown still known on the mover's rack (less those
    // placed, a word's; none after an exchange), the tiles known on theirs
    // known to them, bag_len in the bag, these scoreless turns and exchanges,
    // and this lead; made in next
    #[inline(always)]
    fn theirs(
        &self,
        limits: &BagLimits,
        next: &mut InfoSet,
        (board, other, bag, sees): Tiles4,
        placed: Option<&[u8]>,
        turn: TheirTurn,
    ) -> error::Returns<()> {
        next.fill(limits, board, other, bag, sees)?;
        next.known.clear();
        if let Some(placed) = placed {
            limits.room(&mut next.known, self.shown.len())?;
            next.known.extend_from_slice(&self.shown);
            for tile in placed.iter().filter(|&&tile| tile != 0) {
                let tile = held_tile(*tile);
                if let Some(at) = next.known.iter().position(|&known| known == tile) {
                    next.known.remove(at);
                }
            }
        }
        for &tile in &next.known {
            next.unseen[tile as usize] -= 1;
        }
        next.shown.clear();
        limits.room(&mut next.shown, self.known.len())?;
        next.shown.extend_from_slice(&self.known);
        next.bag_len = turn.bag_len;
        next.mover = self.mover ^ 1;
        next.passes = turn.passes;
        next.zeros = turn.zeros;
        next.answering = turn.answering;
        next.exchanges = turn.exchanges;
        next.lead = turn.lead;
        Ok(())
    }
}

// a split of what a player cannot see: the other's rack (sorted), the bag's
// counts, and the deals that give it
type Split = (Vec<u8>, Vec<u8>, u64);

// InfoSet::theirs's board, the other's rack, the bag's counts, and the tiles
// the other sees
type Tiles4<'t> = (&'t [u8], &'t [u8], &'t [u8], &'t [u8]);

// InfoSet::theirs's bag length, scoreless turns, exchanges, and lead
struct TheirTurn {
    bag_len: usize,
    passes: u8,
    zeros: u8,
    answering: bool,
    exchanges: [i16; 2],
    lead: i32,
}

// the moves at a position with tiles in the bag, in the order a tie between
// them goes to the first: the pass, the placements as the generator finds
// them, then the exchanges the bag allows, by how many tiles, then by tile
fn in_bag_moves<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    gc: &game_config::GameConfig,
    graphs: &'_ movegen::Vocab<N>,
    klv: &klv::Klv<L>,
    mg: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    pos: &InBag,
    (lists, limits): (&mut PlyLists, &BagLimits),
) -> error::Returns<()> {
    let mover = pos.mover as usize;
    let (rack, made) = (&pos.racks[mover], pos.exchanges[mover]);
    moves_of::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
        mg,
        &movegen::BoardSnapshot::new(&pos.board, gc, graphs, klv),
        rack,
        made,
        pos.bag_len(),
        (&mut lists.moves, &mut lists.scratch),
        limits,
    )
}

// in_bag_moves's moves on the snapshot's board for this rack, the mover having
// exchanged made times, with bag_len tiles in the bag, into moves (cleared);
// under a memory limit, each list grown and each play's tiles taken within it,
// the placements moved out of the generator's list (root_moves's way)
fn moves_of<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    mg: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    snapshot: &movegen::BoardSnapshot<'_, N, L>,
    rack: &[u8],
    made: i16,
    bag_len: usize,
    (moves, scratch): (&mut Vec<movegen::Play>, &mut Vec<u8>),
    limits: &BagLimits,
) -> error::Returns<()> {
    let gc = snapshot.game_config;
    moves.clear();
    if let Some(ref memory) = limits.memory {
        let cut = mg.gen_moves_raw_all_unsorted_held(
            snapshot,
            rack,
            made,
            movegen::PassPolicy::OnlyWhenForced,
            movegen::HeldBytes {
                memory: memory.clone(),
                kept: 0,
            },
        )?;
        if cut {
            return Err(limits.stop_refused());
        }
        let places = (mg.plays.iter())
            .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
            .count();
        scratch.clear();
        limits.room(scratch, 2 * gc.alphabet().len() as usize + rack.len())?;
        let (mut exchanges, mut tiles) = (0, 0);
        each_exchange(gc, rack, made, bag_len, scratch, |thrown| {
            exchanges += 1;
            tiles += bites::Bites::heap_bytes(thrown.len());
        });
        limits.room(moves, 1 + places + exchanges)?;
        let _tiles = limits.reserve(tiles)?;
        moves.push(movegen::Play::Exchange {
            tiles: [][..].into(),
        });
        moves.extend(
            (mg.plays.drain(..))
                .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
                .map(|vm| vm.play),
        );
        each_exchange(gc, rack, made, bag_len, scratch, |tiles| {
            moves.push(movegen::Play::Exchange {
                tiles: tiles.into(),
            })
        });
        return Ok(());
    }
    moves.push(movegen::Play::Exchange {
        tiles: [][..].into(),
    });
    gen_raw_all::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
        mg,
        snapshot,
        rack,
        made,
        movegen::PassPolicy::OnlyWhenForced,
    )?;
    moves.extend(
        (mg.plays.iter())
            .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
            .map(|vm| vm.play.clone()),
    );
    each_exchange(gc, rack, made, bag_len, scratch, |tiles| {
        moves.push(movegen::Play::Exchange {
            tiles: tiles.into(),
        })
    });
    Ok(())
}

// the exchanges moves_of lists after the placements, each as its tiles: by how
// many tiles, then by tile; worked in scratch, the rack's tally, an exchange's
// tally, then room for its tiles, which each is written into
fn each_exchange(
    gc: &game_config::GameConfig,
    rack: &[u8],
    made: i16,
    bag_len: usize,
    scratch: &mut Vec<u8>,
    mut found: impl FnMut(&[u8]),
) {
    if !exchange_legal(gc, bag_len, made) {
        return;
    }
    let tiles_at = gc.alphabet().len() as usize;
    scratch.clear();
    scratch.resize(2 * tiles_at + rack.len(), 0);
    let (tally, rest) = scratch.split_at_mut(tiles_at);
    let (drawn, thrown) = rest.split_at_mut(tiles_at);
    for &tile in rack {
        tally[tile as usize] += 1;
    }
    for n in 1..=rack.len().min(bag_len) {
        let mut more = first_draw(tally, n, drawn);
        while more {
            let mut len = 0;
            for (tile, &count) in (0u8..).zip(drawn.iter()) {
                thrown[len..len + count as usize].fill(tile);
                len += count as usize;
            }
            found(&thrown[..len]);
            more = next_draw(tally, drawn);
        }
    }
}

fn play_word_len(play: &movegen::Play) -> usize {
    match play {
        movegen::Play::Exchange { tiles } => tiles.len(),
        movegen::Play::Place { word, .. } => word.len(),
    }
}

// in_bag_moves's moves at a search's root, with bag_len tiles in the bag (its
// mover's unknown tiles out of pos's bag), each growth of them checked against
// the memory limit, where there is one, before it is taken: the placements
// found, every one moved (not copied) into a list made at its full length, and
// the generator's list let go. Refused (the search stopped) where one would
// pass the limit, nothing kept
fn root_moves<
    const LEAN: bool,
    N: kwg::Node,
    L: kwg::Node,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
>(
    gc: &game_config::GameConfig,
    graphs: &'_ movegen::Vocab<N>,
    klv: &klv::Klv<L>,
    mg: &mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    (pos, bag_len): (&InBag, usize),
    (moves, scratch): (&mut Vec<movegen::Play>, &mut Vec<u8>),
    limits: &BagLimits,
) -> error::Returns<()> {
    let mover = pos.mover as usize;
    let (rack, made) = (&pos.racks[mover], pos.exchanges[mover]);
    let Some(ref memory) = limits.memory else {
        return moves_of::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
            mg,
            &movegen::BoardSnapshot::new(&pos.board, gc, graphs, klv),
            rack,
            made,
            bag_len,
            (moves, scratch),
            limits,
        );
    };
    let cut = mg.gen_moves_raw_all_unsorted_held(
        &movegen::BoardSnapshot::new(&pos.board, gc, graphs, klv),
        rack,
        made,
        movegen::PassPolicy::OnlyWhenForced,
        movegen::HeldBytes {
            memory: memory.clone(),
            kept: 0,
        },
    )?;
    let mut plays = std::mem::take(&mut mg.plays);
    if cut {
        return Err(limits.stop_refused());
    }
    let places = (plays.iter())
        .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
        .count();
    // the scratch each_exchange works in, then the pass, the placements, and
    // the exchanges, then each exchange's tiles
    refill(
        limits,
        scratch,
        2 * gc.alphabet().len() as usize + rack.len(),
    )?;
    let mut exchanges = 0;
    each_exchange(gc, rack, made, bag_len, scratch, |_| exchanges += 1);
    refill(limits, moves, 1 + places + exchanges)?;
    let _tiles = limits.reserve((exchanges + 1) * rack.len())?;
    moves.push(movegen::Play::Exchange {
        tiles: [][..].into(),
    });
    moves.extend(
        (plays.drain(..))
            .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
            .map(|vm| vm.play),
    );
    drop(plays);
    each_exchange(gc, rack, made, bag_len, scratch, |tiles| {
        moves.push(movegen::Play::Exchange {
            tiles: tiles.into(),
        })
    });
    Ok(())
}

#[inline(always)]
pub(crate) fn play_bytes(play: &movegen::Play) -> usize {
    bites::Bites::heap_bytes(match play {
        movegen::Play::Place { word, .. } => word.len(),
        movegen::Play::Exchange { tiles } => tiles.len(),
    })
}

fn growth<T>(v: &Vec<T>, more: usize) -> usize {
    if v.len() + more <= v.capacity() {
        0
    } else {
        ((2 * v.capacity()).max(v.len() + more) + v.capacity()) * std::mem::size_of::<T>()
    }
}

// list emptied with room for n, under the memory limit: refused (the search
// stopped) where it would take more than the room left
fn refill<T>(limits: &BagLimits, list: &mut Vec<T>, n: usize) -> error::Returns<()> {
    let _list = limits.reserve(n.saturating_mul(std::mem::size_of::<T>()))?;
    list.clear();
    list.try_reserve_exact(n).map_err(|_| limits.stop_refused())
}

// whether a player who has exchanged this many times may exchange with this
// many tiles in the bag
#[inline(always)]
fn exchange_legal(gc: &game_config::GameConfig, bag_len: usize, made: i16) -> bool {
    gc.bag_allows_exchange(bag_len) && made < gc.exchanges_allowed_per_player()
}

// whether one player's exchanges can go on with no count of scoreless turns
// ending the game, so that a search could never end: where the bag (with the
// mover's unknown tiles out of it) lets them exchange and exchanges are not
// zeros the config ends on
#[inline(always)]
fn exchanges_without_forced_end(
    gc: &game_config::GameConfig,
    position: &PegBagPosition,
    unknown: usize,
) -> bool {
    let board = Some(position.board.as_slice());
    if gc.exchanges_allowed_per_player() != i16::MAX || exchanges_end_on_zeros(gc, board) {
        return false;
    }
    let bag_len = position.bag_size - unknown;
    let [a, b] = position
        .exchanges
        .map(|made| exchange_legal(gc, bag_len, made));
    if scoreless_turns_end(gc, board, 1, 1) {
        a && b
    } else {
        a || b
    }
}

#[inline(always)]
fn exchanges_end_on_zeros(gc: &game_config::GameConfig, board: Option<&[u8]>) -> bool {
    gc.exchanges_are_zeros() && scoreless_turns_end(gc, board, 0, gc.num_zeros_to_end())
}

#[inline(always)]
fn long_finite_exchanges(
    gc: &game_config::GameConfig,
    board: &[u8],
    bag: usize,
    made: [i16; 2],
) -> bool {
    gc.exchanges_allowed_per_player() != i16::MAX
        && !exchanges_end_on_zeros(gc, Some(board))
        && made.into_iter().any(|n| exchange_legal(gc, bag, n))
}

// the chance a final spread of v beats t, a tie counted half
#[inline(always)]
fn beats(v: f64, t: f64) -> f64 {
    if v > t {
        1.0
    } else if v == t {
        0.5
    } else {
        0.0
    }
}

#[inline(always)]
fn empties_bag(play: &movegen::Play, bag_len: usize) -> bool {
    match play {
        movegen::Play::Place { word, .. } => {
            word.iter().filter(|&&tile| tile != 0).count() >= bag_len
        }
        movegen::Play::Exchange { .. } => false,
    }
}

#[inline(always)]
fn ranks_above(
    (win, value, i): (f64, f64, usize),
    (best_win, best_value, best): (f64, f64, usize),
) -> bool {
    win > best_win || (win == best_win && (value > best_value || (value == best_value && i < best)))
}

fn least_margin_above(lead: f64, offset: f64, best: (f64, f64, usize), i: usize) -> Option<f64> {
    let above = |m: f64| ranks_above((beats(lead + m, 0.0), m + offset, i), best);
    let near = (best.1 - offset).floor();
    [near - 1.0, near, near + 1.0, near + 2.0, -lead, 1.0 - lead]
        .into_iter()
        .filter(|&m| m.is_finite() && above(m))
        .min_by(f64::total_cmp)
}

// the first draw of n tiles a pool (a count per tile) allows, in the order
// each_split gives them (each tile's count rising, the first tile's slowest),
// written into drawn; false if the pool holds fewer than n
fn first_draw(pool: &[u8], n: usize, drawn: &mut [u8]) -> bool {
    let mut left = n;
    for (d, &count) in drawn.iter_mut().zip(pool).rev() {
        let take = left.min(count as usize);
        *d = take as u8;
        left -= take;
    }
    left == 0
}

// the draw after drawn in first_draw's order, written over it; false after the
// last
fn next_draw(pool: &[u8], drawn: &mut [u8]) -> bool {
    let mut after = 0usize; // the tiles drawn past t
    for t in (0..drawn.len()).rev() {
        if after > 0 && drawn[t] < pool[t] {
            drawn[t] += 1;
            first_draw(&pool[t + 1..], after - 1, &mut drawn[t + 1..]);
            return true;
        }
        after += drawn[t] as usize;
    }
    false
}

// how many deals give a draw from a pool, as each_split counts them
#[inline(always)]
fn draw_ways(pool: &[u8], drawn: &[u8]) -> u64 {
    (pool.iter().zip(drawn)).fold(1u64, |ways, (&p, &d)| ways * binom(p as usize, d as usize))
}

// the room the search with tiles in the bag works in, made once for a search
// and kept across its root moves, a ply's room for each ply (PlyRoom). Sized
// at setup for as many plies as the bag has tiles and one more, each placement
// drawing at least one; a line of scoreless turns past that adds a ply's room
// once, kept from then on. With it, the heap a search on the heap left done
// (heap_value), emptied, for the next
struct BagArena {
    tiles: usize,
    plies: Vec<PlyRoom>,
    root: InBag,        // a root split's position
    root_info: InfoSet, // what the mover knows there
    heap: Option<BagHeap>,
}

// a ply's room: a count per tile for each of the bag a draw is made from, the
// draw, and one more tally (the tiles an exchange throws back, or the whole
// bag a placement draws), each lent out on its own; the moves of the position
// valued there with the order they are asked in, lent out together; and a
// split's position (InfoSet::at) and what the other then knows
// (InfoSet::theirs), each lent out on its own
#[derive(Default)]
struct PlyRoom {
    tallies: [Vec<u8>; 3],
    lists: PlyLists,
    pos: InBag,
    next: InfoSet,
}

// the lists of a position valued at a ply, lent out together: its moves, the
// order they are asked in, moves_of's scratch, an info set's splits (the first
// num_splits of them), and the moves info_best finds at the best chance with
// each one's chance, their margins a split each in turn
#[derive(Default)]
struct PlyLists {
    moves: Vec<movegen::Play>,
    asked: Vec<usize>,
    scratch: Vec<u8>,
    splits: Vec<(Vec<u8>, Vec<u8>, u64)>,
    num_splits: usize,
    valued: Vec<(usize, f64)>,
    margins: Vec<Option<f64>>,
}

// which of a ply's tallies (BagArena)
const DRAW_POOL: usize = 0;
const DRAW: usize = 1;
const TALLY: usize = 2;

impl BagArena {
    fn at_least(
        arenas: &mut Vec<Self>,
        n: usize,
        tiles: usize,
        bag_len: usize,
        limits: &BagLimits,
    ) -> error::Returns<()> {
        if arenas.len() < n {
            let made = n - arenas.len();
            limits.room(arenas, made)?;
            let room = std::mem::size_of::<PlyRoom>() + 3 * tiles;
            let _plies = limits.reserve(made.saturating_mul(bag_len + 1).saturating_mul(room))?;
            arenas.resize_with(n, || Self::new(tiles, bag_len));
        }
        Ok(())
    }

    fn new(tiles: usize, bag_len: usize) -> Self {
        Self {
            tiles,
            plies: (0..=bag_len).map(|_| Self::room(tiles)).collect(),
            root: Default::default(),
            root_info: Default::default(),
            heap: None,
        }
    }

    #[inline(always)]
    fn room(tiles: usize) -> PlyRoom {
        PlyRoom {
            tallies: [vec![0u8; tiles], vec![0u8; tiles], vec![0u8; tiles]],
            ..Default::default()
        }
    }

    // a ply's room, made the first time the ply is reached
    #[inline(always)]
    fn ply(&mut self, ply: usize) -> &mut PlyRoom {
        if ply >= self.plies.len() {
            let tiles = self.tiles;
            self.plies.resize_with(ply + 1, || Self::room(tiles));
        }
        &mut self.plies[ply]
    }

    // one of a ply's tallies, lent out until given back (one an error kept is
    // made again)
    #[inline(always)]
    fn take(&mut self, ply: usize, which: usize) -> Vec<u8> {
        let tiles = self.tiles;
        let mut tally = std::mem::take(&mut self.ply(ply).tallies[which]);
        tally.resize(tiles, 0);
        tally
    }

    #[inline(always)]
    fn give(&mut self, ply: usize, which: usize, tally: Vec<u8>) {
        self.plies[ply].tallies[which] = tally;
    }

    // a ply's lists, lent out until given back
    #[inline(always)]
    fn take_lists(&mut self, ply: usize) -> PlyLists {
        std::mem::take(&mut self.ply(ply).lists)
    }

    // a ply's split position, lent out until given back
    #[inline(always)]
    fn take_pos(&mut self, ply: usize) -> InBag {
        std::mem::take(&mut self.ply(ply).pos)
    }

    #[inline(always)]
    fn give_pos(&mut self, ply: usize, pos: InBag) {
        self.plies[ply].pos = pos;
    }

    // a ply's info set for the other, lent out until given back
    #[inline(always)]
    fn take_next(&mut self, ply: usize) -> InfoSet {
        std::mem::take(&mut self.ply(ply).next)
    }

    #[inline(always)]
    fn give_next(&mut self, ply: usize, next: InfoSet) {
        self.plies[ply].next = next;
    }

    #[inline(always)]
    fn give_lists(&mut self, ply: usize, lists: PlyLists) {
        self.plies[ply].lists = lists;
    }
}

// what the search with tiles in the bag has valued, one for all its threads:
// shards by key, each behind a lock of its own (BagShard), each shared with a
// copy until written (copy on write); and, read through where its own shard
// has no entry for a key, the shards of another it was laid over (under, none
// unless over made it)
#[derive(Default)]
struct BagValued {
    shards: Box<[std::sync::Mutex<std::sync::Arc<BagShard>>]>,
    under: Box<[std::sync::Arc<BagShard>]>,
    pauses: BagWork<BagDepth, Stopped>,
    heap_pauses: BagWork<BagNeed, BagHeap>,
}

type BagDepth = (u64, i8, equity::Equity);

enum BagWorkSlot<K, T> {
    Empty,
    Running,
    Paused(K, T),
}

struct BagWork<K, T> {
    slots: std::sync::Mutex<Vec<BagWorkSlot<K, T>>>,
    has_pauses: std::sync::atomic::AtomicBool,
}

impl<K, T> Default for BagWork<K, T> {
    fn default() -> Self {
        Self {
            slots: Default::default(),
            has_pauses: Default::default(),
        }
    }
}

impl<K: PartialEq, T> BagWork<K, T> {
    fn start(&self, key: &K, limits: &BagLimits) -> error::Returns<(Option<usize>, Option<T>)> {
        use std::sync::atomic::Ordering::Relaxed;
        let may_stop = limits.may_stop.get();
        if !may_stop && !self.has_pauses.load(Relaxed) {
            return Ok((None, None));
        }
        let mut slots = self.slots.lock().unwrap();
        if let Some(i) = slots
            .iter()
            .position(|slot| matches!(slot, BagWorkSlot::Paused(at, _) if at == key))
        {
            let BagWorkSlot::Paused(_, work) =
                std::mem::replace(&mut slots[i], BagWorkSlot::Running)
            else {
                unreachable!("paused work");
            };
            self.has_pauses.store(
                slots
                    .iter()
                    .any(|slot| matches!(slot, BagWorkSlot::Paused(..))),
                Relaxed,
            );
            return Ok((Some(i), Some(work)));
        }
        if !may_stop {
            return Ok((None, None));
        }
        if let Some(i) = slots
            .iter()
            .position(|slot| matches!(slot, BagWorkSlot::Empty))
        {
            slots[i] = BagWorkSlot::Running;
            return Ok((Some(i), None));
        }
        limits.room(&mut slots, 1)?;
        let i = slots.len();
        slots.push(BagWorkSlot::Running);
        Ok((Some(i), None))
    }

    fn finish(&self, slot: Option<usize>, key: K, work: Option<T>) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(i) = slot {
            let mut slots = self.slots.lock().unwrap();
            slots[i] = if let Some(work) = work {
                self.has_pauses.store(true, Relaxed);
                BagWorkSlot::Paused(key, work)
            } else {
                BagWorkSlot::Empty
            };
        }
    }

    fn clear(&mut self) {
        self.slots.get_mut().unwrap().clear();
        *self.has_pauses.get_mut() = false;
    }
}

// one shard of what the search has valued, by key, each kind in a table of its
// own: each position's value to its mover (BagEntry); each endgame's value to
// its mover, and whether exact, or none where a shallower pass found it not
// exact; and as much as a position's for what a player knows (InfoSet), whose
// value is their chance to win with their mean margin
#[derive(Clone, Default)]
struct BagShard {
    nodes: BagTable<BagEntry<f64>>,
    endgames: BagTable<Option<(f64, bool)>>,
    infos: BagTable<BagEntry<(f64, f64)>>,
}

// what the search with tiles in the bag keeps for a position, or for what a
// player knows: its value, the move that gets it, and whether no endgame a
// depth cut short went into it; or, from a shallower pass, the move found best
// there alone, to be tried first
#[derive(Clone)]
enum BagEntry<V> {
    Valued(V, movegen::Play, bool),
    First(movegen::Play),
}

impl<V> BagEntry<V> {
    // what a full table gives up first: a move to try first, then a value not
    // exact, then an exact one
    #[inline(always)]
    fn worth(&self) -> u8 {
        match self {
            BagEntry::First(_) => 0,
            BagEntry::Valued(_, _, exact) => 1 + u8::from(*exact),
        }
    }

    // for a deeper pass: an exact value as it is, any other's move to be tried
    // first
    #[inline(always)]
    fn deepened(self) -> Self {
        match self {
            BagEntry::Valued(_, play, false) => BagEntry::First(play),
            entry => entry,
        }
    }
}

impl<V: Clone> BagEntry<V> {
    // as deepened, from an entry another table still shares
    #[inline(always)]
    fn deepened_from(&self) -> Self {
        match self {
            BagEntry::Valued(_, play, false) => BagEntry::First(play.clone()),
            entry => entry.clone(),
        }
    }
}

// what a search with tiles in the bag keeps of one kind, by key: in one row of
// entries, a key's first place by multiply-shift, its later ones each the next
// in turn, the first empty entry ending them (linear probing). Before three
// quarters of the entries would hold, it grows at once to twice as many, while
// the program stays within its memory limit with the old ones still held, so
// nothing is lost while it can grow. Refused, it keeps its size: a key not in
// it takes the place of the first entry worth least on its way, and is not
// kept when its first place is empty
#[derive(Clone)]
struct BagTable<T> {
    entries: Vec<Option<(u64, T)>>,
    held: usize, // the entries holding a key
}

impl<T> Default for BagTable<T> {
    // four entries to start with
    fn default() -> Self {
        Self {
            entries: (0..4).map(|_| None).collect(),
            held: 0,
        }
    }
}

impl<T> BagTable<T> {
    #[inline(always)]
    fn bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<Option<(u64, T)>>()
    }

    // a key's first place
    #[inline(always)]
    fn first(&self, key: u64) -> usize {
        ((u128::from(key) * self.entries.len() as u128) >> 64) as usize
    }

    // the place after at, the first after the last
    #[inline(always)]
    fn after(&self, at: usize) -> usize {
        if at + 1 == self.entries.len() {
            0
        } else {
            at + 1
        }
    }

    // what the table keeps for a key
    #[inline(always)]
    fn get(&self, key: u64) -> Option<&T> {
        let mut at = self.first(key);
        loop {
            match &self.entries[at] {
                Some((kept, value)) if *kept == key => return Some(value),
                Some(_) => at = self.after(at),
                None => return None,
            }
        }
    }

    // keep a value for a key, the table grown first, as the memory limit
    // allows, once three quarters of it would hold; worth ranks what a full
    // table gives up
    #[inline(always)]
    fn keep(&mut self, key: u64, value: T, memory: Option<MemoryLimit>, worth: impl Fn(&T) -> u8) {
        if 4 * (self.held + 1) > 3 * self.entries.len() {
            self.grow(memory);
        }
        let full = 4 * (self.held + 1) > 3 * self.entries.len();
        let mut at = self.first(key);
        let mut least = None;
        loop {
            match &self.entries[at] {
                Some((kept, _)) if *kept == key => break,
                Some((_, kept)) => {
                    let kept = worth(kept);
                    if full && least.is_none_or(|(so_far, _)| kept < so_far) {
                        least = Some((kept, at));
                    }
                    at = self.after(at);
                }
                None if !full => {
                    self.held += 1;
                    break;
                }
                None => match least {
                    Some((_, place)) => {
                        at = place;
                        break;
                    }
                    None => return,
                },
            }
        }
        self.entries[at] = Some((key, value));
    }

    // the table grown to twice its entries, each kept put in the first empty
    // one of its places; as it was when the memory limit or the allocator
    // refuses the room
    #[inline(never)]
    fn grow(&mut self, memory: Option<MemoryLimit>) {
        let len = 2 * self.entries.len();
        let bytes = len * std::mem::size_of::<Option<(u64, T)>>();
        let mut entries = Vec::new();
        let room = reserve_in(memory.as_ref(), bytes);
        if room.is_none() || entries.try_reserve_exact(len).is_err() {
            return;
        }
        drop(room);
        entries.resize_with(len, || None);
        for (key, value) in std::mem::replace(&mut self.entries, entries)
            .into_iter()
            .flatten()
        {
            let mut at = self.first(key);
            while self.entries[at].is_some() {
                at = self.after(at);
            }
            self.entries[at] = Some((key, value));
        }
    }

    // nothing kept, every entry emptied in place
    fn empty(&mut self) {
        self.entries.iter_mut().for_each(|entry| *entry = None);
        self.held = 0;
    }

    // each value kept passed through f
    fn each_kept(&mut self, mut f: impl FnMut(T) -> T) {
        for entry in self.entries.iter_mut() {
            if let Some((key, value)) = entry.take() {
                *entry = Some((key, f(value)));
            }
        }
    }

    // a table each value of which is one kept here passed through f, each in
    // the place it has here
    fn kept_through(&self, f: impl Fn(&T) -> T) -> Self {
        Self {
            entries: (self.entries.iter())
                .map(|entry| entry.as_ref().map(|(key, value)| (*key, f(value))))
                .collect(),
            held: self.held,
        }
    }

    // this table made as kept_through makes one from from, in the room it
    // holds
    fn refill_through(&mut self, from: &Self, f: impl Fn(&T) -> T) {
        self.entries.clear();
        self.entries.reserve_exact(from.entries.len());
        (self.entries).extend(
            (from.entries.iter()).map(|entry| entry.as_ref().map(|(key, value)| (*key, f(value)))),
        );
        self.held = from.held;
    }
}

impl BagValued {
    // for a deeper pass, with what this pass valued kept for what reads it
    // while that pass runs: this pass's tables moved to the one returned,
    // which takes kept's shards (the one the pass before returned) for its
    // own, and these refilled, in the room kept held, with copies of them as
    // deepen leaves them. None, kept let go and these deepened in place, where
    // the memory limit refuses the room for the copies, counted whole as when
    // they were made afresh
    fn deepen_keeping(&mut self, kept: Option<Self>, memory: Option<MemoryLimit>) -> Option<Self> {
        let bytes = (self.shards.iter_mut())
            .map(|shard| {
                let shard = shard.get_mut().unwrap();
                shard.nodes.bytes() + shard.endgames.bytes() + shard.infos.bytes()
            })
            .sum::<usize>();
        let Some(copies) = reserve_in(memory.as_ref(), bytes) else {
            drop(kept);
            self.deepen();
            return None;
        };
        let mut answered = kept.unwrap_or_else(|| Self::new(self.shards.len()));
        debug_assert_eq!(answered.shards.len(), self.shards.len());
        std::mem::swap(&mut self.shards, &mut answered.shards);
        let endgame = |endgame: &Option<(f64, bool)>| endgame.filter(|&(_, exact)| exact);
        for (shard, from) in (self.shards.iter_mut()).zip(answered.shards.iter_mut()) {
            let shard = std::sync::Arc::make_mut(shard.get_mut().unwrap());
            let from = &**from.get_mut().unwrap();
            (shard.nodes).refill_through(&from.nodes, BagEntry::deepened_from);
            (shard.endgames).refill_through(&from.endgames, endgame);
            (shard.infos).refill_through(&from.infos, BagEntry::deepened_from);
        }
        drop(copies);
        Some(answered)
    }

    // nothing valued yet, in as many shards as threads search
    fn new(threads: usize) -> Self {
        Self {
            shards: (0..threads.max(1)).map(|_| Default::default()).collect(),
            ..Default::default()
        }
    }

    // nothing valued yet, laid over what under has valued: read through to it,
    // written apart from it, which it shares but never sees
    fn over(under: &Self) -> Self {
        Self {
            shards: (0..under.shards.len())
                .map(|_| Default::default())
                .collect(),
            under: (under.shards.iter())
                .map(|shard| shard.lock().unwrap().clone())
                .collect(),
            ..Default::default()
        }
    }

    fn clear_pauses(&mut self) {
        self.pauses.clear();
        self.heap_pauses.clear();
    }

    // nothing valued, as new makes it, each shard emptied in place where no
    // copy shares it
    fn empty(&mut self) {
        for shard in self.shards.iter_mut() {
            let shard = shard.get_mut().unwrap();
            match std::sync::Arc::get_mut(shard) {
                Some(own) => {
                    let BagShard {
                        nodes,
                        endgames,
                        infos,
                    } = own;
                    nodes.empty();
                    endgames.empty();
                    infos.empty();
                }
                None => *shard = Default::default(),
            }
        }
        self.under = Box::default();
        self.clear_pauses();
    }

    // what read finds for key in the shard that holds it, else in the one
    // under it
    #[inline(always)]
    fn read<R>(&self, key: u64, read: impl Fn(&BagShard) -> Option<R>) -> Option<R> {
        let at = key as usize % self.shards.len();
        let found = read(&self.shards[at].lock().unwrap());
        found.or_else(|| self.under.get(at).and_then(|shard| read(shard)))
    }

    // write to the shard that holds key, locked, copied first where a copy
    // still shares it
    #[inline(always)]
    fn write<R>(&self, key: u64, write: impl FnOnce(&mut BagShard) -> R) -> R {
        let mut shard = self.shards[key as usize % self.shards.len()]
            .lock()
            .unwrap();
        write(std::sync::Arc::make_mut(&mut shard))
    }

    // for a deeper pass: the exact values kept, and the move found best at
    // each other position, to be tried first there; a shard a copy shares made
    // afresh in one walk, the copy keeping its own
    fn deepen(&mut self) {
        for shard in self.shards.iter_mut() {
            let shard = shard.get_mut().unwrap();
            let endgame = |endgame: &Option<(f64, bool)>| endgame.filter(|&(_, exact)| exact);
            match std::sync::Arc::get_mut(shard) {
                Some(shard) => {
                    shard.nodes.each_kept(BagEntry::deepened);
                    shard.infos.each_kept(BagEntry::deepened);
                    (shard.endgames).each_kept(|kept| endgame(&kept));
                }
                None => {
                    *shard = std::sync::Arc::new(BagShard {
                        nodes: shard.nodes.kept_through(BagEntry::deepened_from),
                        endgames: shard.endgames.kept_through(endgame),
                        infos: shard.infos.kept_through(BagEntry::deepened_from),
                    });
                }
            }
        }
    }
}

// what a root task that hands the turn over (a pass or an exchange) opens to
// the threads with no task left: the info set it hands the other, its moves in
// the order it values them, and its splits (work, put once, then open); the
// place in that order it has reached (forward), one past the next a helper
// takes from the end (back), and its floor as f64 bits (NO_FLOOR for none). A
// helper values moves from the end into the shared table, so the task finds
// them there; the task still values every move itself, so what it finds is
// what it would find alone
struct HandOver {
    work: std::sync::Mutex<Option<std::sync::Arc<HandOverWork>>>,
    open: std::sync::atomic::AtomicBool,
    forward: std::sync::atomic::AtomicUsize,
    back: std::sync::atomic::AtomicUsize,
    floor: std::sync::atomic::AtomicU64,
}

type HandOverWork = (InfoSet, Vec<movegen::Play>, Vec<(Vec<u8>, Vec<u8>, u64)>);

const NO_FLOOR: u64 = u64::MAX;

impl HandOver {
    fn new() -> Self {
        Self {
            work: std::sync::Mutex::new(None),
            open: Default::default(),
            forward: Default::default(),
            back: Default::default(),
            floor: std::sync::atomic::AtomicU64::new(NO_FLOOR),
        }
    }

    // work opened to helpers, the first time only
    fn put(&self, work: HandOverWork) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let mut kept = self.work.lock().unwrap();
        if kept.is_none() {
            self.back.store(work.1.len(), Relaxed);
            *kept = Some(std::sync::Arc::new(work));
            self.open.store(true, Release);
        }
    }

    // the work, once opened
    fn opened(&self) -> Option<std::sync::Arc<HandOverWork>> {
        if !self.open.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        self.work.lock().unwrap().clone()
    }

    // the next move from the end for a helper, while it is past the task's
    // place
    fn take_back(&self) -> Option<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let forward = self.forward.load(Relaxed);
        (self.back)
            .try_update(Relaxed, Relaxed, |back| {
                (back > forward + 1).then(|| back - 1)
            })
            .ok()
            .map(|back| back - 1)
    }
}

enum BagNeed {
    Node(u64, usize),
    Win(u64, u64, usize),
    Info(u64, usize),
}

impl BagNeed {
    fn identity(&self) -> (std::mem::Discriminant<Self>, u64, usize, Option<u64>) {
        let (pos, ply, threshold) = match *self {
            Self::Node(pos, ply) | Self::Info(pos, ply) => (pos, ply, None),
            Self::Win(pos, threshold, ply) => (pos, ply, Some(threshold)),
        };
        (std::mem::discriminant(self), pos, ply, threshold)
    }
}

impl Clone for BagNeed {
    fn clone(&self) -> Self {
        match *self {
            Self::Node(pos, ply) => Self::Node(pos, ply),
            Self::Win(pos, threshold, ply) => Self::Win(pos, threshold, ply),
            Self::Info(pos, ply) => Self::Info(pos, ply),
        }
    }
}

impl PartialEq for BagNeed {
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for BagNeed {}

impl std::hash::Hash for BagNeed {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.identity(), state);
    }
}

enum BagHeapInput {
    Node(InBag),
    Win(InBag, f64),
    Info(InfoSet),
}

enum BagHeapValue {
    Node(f64, movegen::Play),
    Win(f64),
    Info(f64, f64),
}

impl Clone for BagHeapValue {
    fn clone(&self) -> Self {
        match self {
            Self::Node(value, play) => Self::Node(*value, play.clone()),
            &Self::Win(win) => Self::Win(win),
            &Self::Info(win, margin) => Self::Info(win, margin),
        }
    }
}

struct BagHeapFrame {
    key: BagNeed,
    ply: usize,
    input: BagHeapInput,
    checked_splits: usize,
}

// a search on the heap: its frames, the next one asked for, what it has
// valued, its own arena while it is not running (boxed, for the outer arena
// keeps a done heap), and the inputs of frames valued, for the next frames
struct BagHeap {
    ply: usize,
    split_at: usize,
    checked_splits: usize,
    stack: Vec<BagHeapFrame>,
    next: Option<BagHeapFrame>,
    values: fash::MyHashMap<BagNeed, (BagHeapValue, bool)>,
    arena: Option<Box<BagArena>>,
    spare: Vec<BagHeapInput>,
}

impl BagHeap {
    fn new() -> Self {
        Self {
            ply: 0,
            split_at: 0,
            checked_splits: 0,
            stack: Vec::new(),
            next: None,
            values: Default::default(),
            arena: None,
            spare: Vec::new(),
        }
    }

    // as new makes it, keeping its room: its arena, the inputs kept, and its
    // lists
    fn empty(&mut self) {
        (self.ply, self.split_at, self.checked_splits) = (0, 0, 0);
        self.stack.clear();
        self.next = None;
        self.values.clear();
    }
}

struct NeedBagHeapValue;

impl std::fmt::Debug for NeedBagHeapValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NeedBagHeapValue")
    }
}

impl std::fmt::Display for NeedBagHeapValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad("a bag search needs another position")
    }
}

impl std::error::Error for NeedBagHeapValue {}

// the search with tiles in the bag, under either model (PegModel): under
// InfoSets each player to move chooses blind (info_value); under RandomDraws,
// the fast approximation, both players know both racks; a draw is at random,
// so a move's value is what it scores less the next mover's value over what
// the draw may bring, each draw weighed by the deals that give it. Once a
// placement empties the bag, sub solves the endgame. What it carries down,
// with the root tasks' hand-overs on threads (by task, none off threads) and
// the one the first info set it values opens
struct BagSearch<
    's,
    'a,
    N: kwg::Node,
    L: kwg::Node,
    const LEAN: bool,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
> where
    Arm<LEAN>: ArmPool,
{
    gc: &'s game_config::GameConfig,
    graphs: &'s movegen::Vocab<N>,
    klv: &'s klv::Klv<L>,
    sub: &'s mut EndgameSolver<'a, N, L, LEAN, G, JUMPS, ANY_SIDE>,
    mg: &'s mut movegen::KurniaMoveGenerator<G, JUMPS, ANY_SIDE>,
    valued: &'s BagValued,
    limits: &'s BagLimits,
    model: PegModel,
    exact: bool, // cleared by an endgame a limit cut short
    hand_overs: &'s [HandOver],
    hand_over: Option<usize>,
    ply: usize, // the index into the arena's scratch
    arena: &'s mut BagArena,
    heap: Option<BagHeap>,
    mover_unknown: usize, // the root mover's (PegBagChoices::mover_unknown)
    challenged_off: bool, // the root's pass (PegBagRoots::Played)
    shown: &'s [u8],      // the tiles the root's play challenged off showed
}

impl<
    N: kwg::Node,
    L: kwg::Node,
    const LEAN: bool,
    G: movegen::LaneBits,
    const JUMPS: bool,
    const ANY_SIDE: bool,
> BagSearch<'_, '_, N, L, LEAN, G, JUMPS, ANY_SIDE>
where
    Arm<LEAN>: ArmPool,
{
    // whether a limit has passed, read at each position the search values once
    // it may stop: a line of scoreless turns, as exchanges make with seven or
    // more in the bag, starts no endgame, the one other place a limit is read
    // (solve_in_bag_below), so the search would run on past its time there.
    // An error, with stopped set
    #[inline(always)]
    fn stop_at_a_limit(&self) -> error::Returns<()> {
        if self.limits.may_stop.get() && self.limits.passed(&self.sub.work_buffer.table) {
            self.limits.stopped.set(true);
            return Err(Box::new(LimitStopped));
        }
        Ok(())
    }

    // whether a move made at the position valued, its line leaving tiles in
    // the bag, is valued by its equity (estimate): the passes estimating, one
    // at its depth in the plies before the bag empties, the move the last of
    // them it follows
    #[inline(always)]
    fn at_horizon(&self) -> bool {
        let depth = self.limits.depth.get();
        self.limits.estimates && depth != COMPLETE && self.logical_ply() + 1 >= depth as usize
    }

    // whether a pass valued here is the root's play challenged off
    #[inline(always)]
    fn challenged_off_here(&self) -> bool {
        self.challenged_off && self.logical_ply() == 0
    }

    // a move's equity to its mover, the line cut short there: what it scores
    // and the value of the tiles it keeps (the rack less those thrown back) by
    // the search's leaves; not exact
    fn estimate(&mut self, score: f64, rack: &[u8], thrown: &[u8]) -> f64 {
        self.exact = false;
        // the kept tiles' tally in this ply's room (BagArena)
        let mut kept = self.arena.take(self.ply, TALLY);
        kept.fill(0);
        for &tile in rack {
            kept[tile as usize] += 1;
        }
        for &tile in thrown {
            kept[tile as usize] -= 1;
        }
        let value = score + f64::from(self.klv.leave_value_from_tally(&kept).raw());
        self.arena.give(self.ply, TALLY, kept);
        value
    }

    // f's value at a position a move after the one valued
    #[inline(always)]
    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> error::Returns<T>) -> error::Returns<T> {
        self.ply += 1;
        let value = f(self);
        self.ply -= 1;
        value
    }

    #[inline(always)]
    fn logical_ply(&self) -> usize {
        self.heap.as_ref().map_or(0, |heap| heap.ply) + self.ply
    }

    #[inline(always)]
    fn key_ply(&self) -> usize {
        if self.limits.estimates {
            self.logical_ply()
        } else {
            0
        }
    }

    #[inline(always)]
    fn use_heap(&self, board: &[u8], bag: usize, made: [i16; 2]) -> bool {
        self.heap.is_some() || long_finite_exchanges(self.gc, board, bag, made)
    }

    fn heap_in_bag(
        &mut self,
        pos: &InBag,
        key: BagNeed,
        threshold: Option<f64>,
    ) -> error::Returns<BagHeapValue> {
        let bytes = pos.board.len() + pos.bag.len() + pos.racks.iter().map(Vec::len).sum::<usize>();
        self.heap_value(key, bytes, |spare| {
            let mut kept = match spare {
                Some(BagHeapInput::Node(kept) | BagHeapInput::Win(kept, _)) => kept,
                _ => InBag::default(),
            };
            kept.clone_from(pos);
            match threshold {
                Some(t) => BagHeapInput::Win(kept, t),
                None => BagHeapInput::Node(kept),
            }
        })
    }

    // the value at key, by a search on the heap: the one running, which asks
    // for it as its next frame, else one of its own; input makes the frame's
    // input from one a frame valued left, if any
    fn heap_value(
        &mut self,
        key: BagNeed,
        bytes: usize,
        input: impl FnOnce(Option<BagHeapInput>) -> BagHeapInput,
    ) -> error::Returns<BagHeapValue> {
        let ply = self.logical_ply();
        if let Some(heap) = self.heap.as_ref() {
            if let Some((value, exact)) = heap.values.get(&key) {
                let _copy = match value {
                    BagHeapValue::Node(_, play) => Some(self.limits.reserve(play_bytes(play))?),
                    _ => None,
                };
                self.exact &= *exact;
                return Ok(value.clone());
            }
            self.stop_at_a_limit()?;
            let _snapshot = self.limits.reserve(bytes)?;
            let heap = self.heap.as_mut().unwrap();
            heap.next = Some(BagHeapFrame {
                key,
                ply,
                input: input(heap.spare.pop()),
                checked_splits: 0,
            });
            return Err(Box::new(NeedBagHeapValue));
        }
        self.stop_at_a_limit()?;
        let (slot, resumed) = self.valued.heap_pauses.start(&key, self.limits)?;
        let mut heap =
            resumed.unwrap_or_else(|| self.arena.heap.take().unwrap_or_else(BagHeap::new));
        let setup = (|| {
            if heap.stack.is_empty() && heap.next.is_none() {
                let _snapshot = self.limits.reserve(bytes)?;
                heap.next = Some(BagHeapFrame {
                    key: key.clone(),
                    ply,
                    input: input(heap.spare.pop()),
                    checked_splits: 0,
                });
            }
            if let Some(arena) = heap.arena.take() {
                return Ok(arena);
            }
            let tiles = self.arena.tiles;
            let _scratch = self
                .limits
                .reserve(2 * (std::mem::size_of::<PlyRoom>() + 3 * tiles))?;
            Ok(Box::new(BagArena::new(tiles, 1)))
        })();
        let mut inner = match setup {
            Ok(ready) => ready,
            Err(e) => {
                let paused = !heap.stack.is_empty() || heap.next.is_some();
                self.valued
                    .heap_pauses
                    .finish(slot, key, paused.then_some(heap));
                return Err(e);
            }
        };
        let prior = self.exact;
        let arena_ply = self.ply;
        // the heap's arena in the search's place while it runs, the search's
        // in the heap's box
        std::mem::swap(self.arena, &mut inner);
        self.heap = Some(heap);
        let result = self.run_bag_heap();
        let mut heap = self.heap.take().unwrap();
        std::mem::swap(self.arena, &mut inner);
        heap.arena = Some(inner);
        self.ply = arena_ply;
        self.exact &= prior;
        let stopped = result.is_err() && self.limits.stopped.get();
        if stopped {
            self.valued.heap_pauses.finish(slot, key, Some(heap));
        } else {
            self.valued.heap_pauses.finish(slot, key, None);
            heap.empty();
            self.arena.heap = Some(heap);
        }
        result
    }

    fn run_bag_heap(&mut self) -> error::Returns<BagHeapValue> {
        let limits = self.limits;
        loop {
            let heap = self.heap.as_mut().unwrap();
            if heap.next.is_some() {
                limits.room(&mut heap.stack, 1)?;
                heap.stack.push(heap.next.take().unwrap());
            }
            let mut frame = heap.stack.pop().unwrap();
            if !heap.stack.is_empty() && heap.values.len() == heap.values.capacity() {
                let bytes = heap
                    .values
                    .capacity()
                    .max(1)
                    .saturating_add(1)
                    .saturating_mul(2)
                    .saturating_mul(
                        std::mem::size_of::<(BagNeed, (BagHeapValue, bool))>()
                            + std::mem::size_of::<u8>()
                            + std::mem::align_of::<BagNeed>(),
                    );
                let reserved = limits.reserve(bytes);
                let room = reserved.and_then(|_room| {
                    heap.values
                        .try_reserve(1)
                        .map_err(|_| limits.stop_refused())
                });
                if let Err(e) = room {
                    heap.stack.push(frame);
                    return Err(e);
                }
            }
            heap.ply = frame.ply;
            heap.split_at = 0;
            heap.checked_splits = frame.checked_splits;
            self.ply = 0;
            self.exact = true;
            let value = match &mut frame.input {
                BagHeapInput::Node(pos) => {
                    let key = pos.key();
                    self.node_searched(pos, key, None)
                        .map(|(value, best)| BagHeapValue::Node(value, best))
                }
                BagHeapInput::Win(pos, t) => self.node_win_searched(pos, *t).map(BagHeapValue::Win),
                BagHeapInput::Info(info) => self
                    .info_searched(info, info.key(), None)
                    .map(|(win, margin)| BagHeapValue::Info(win, margin)),
            };
            let heap = self.heap.as_mut().unwrap();
            match value {
                Ok(value) => {
                    // its input kept for a frame to come, where the memory
                    // limit leaves room to keep it
                    if room_in(limits.memory.as_ref(), &mut heap.spare, 1).is_ok() {
                        heap.spare.push(frame.input);
                    }
                    if heap.stack.is_empty() {
                        return Ok(value);
                    }
                    heap.values.insert(frame.key, (value, self.exact));
                }
                Err(e) => {
                    frame.checked_splits = heap.checked_splits;
                    heap.stack.push(frame);
                    if !e.is::<NeedBagHeapValue>() {
                        return Err(e);
                    }
                }
            }
        }
    }

    // the tiles an exchange throws back, a count per tile, in this ply's room
    // (BagArena), to be given back
    #[inline(always)]
    fn thrown(&mut self, tiles: &[u8]) -> Vec<u8> {
        let mut put = self.arena.take(self.ply, TALLY);
        put.fill(0);
        for &tile in tiles {
            put[tile as usize] += 1;
        }
        put
    }

    // each draw of n tiles from pos's bag with its deals, to f with pos, until
    // f says to stop (false), walked in this ply's room (BagArena); f leaves
    // pos as it found it
    fn each_draw(
        &mut self,
        pos: &mut InBag,
        n: usize,
        mut f: impl FnMut(&mut Self, &mut InBag, &[u8], u64) -> error::Returns<bool>,
    ) -> error::Returns<()> {
        let ply = self.ply;
        let mut pool = self.arena.take(ply, DRAW_POOL);
        pool.copy_from_slice(&pos.bag);
        let mut drawn = self.arena.take(ply, DRAW);
        let mut walked = Ok(());
        let mut more = first_draw(&pool, n, &mut drawn);
        while more {
            more = match f(self, pos, &drawn, draw_ways(&pool, &drawn)) {
                Ok(true) => next_draw(&pool, &mut drawn),
                Ok(false) => false,
                Err(e) => {
                    walked = Err(e);
                    false
                }
            };
        }
        self.arena.give(ply, DRAW, drawn);
        self.arena.give(ply, DRAW_POOL, pool);
        walked
    }

    // f's value at pos after its mover places play, draws the whole bag, and
    // passes the turn on; pos then as it was
    fn after_emptying<T>(
        &mut self,
        pos: &mut InBag,
        play: &movegen::Play,
        f: impl FnOnce(&mut Self, &InBag) -> error::Returns<T>,
    ) -> error::Returns<T> {
        let turn = pos.place(self.gc, play);
        let mut all = self.arena.take(self.ply, TALLY);
        all.copy_from_slice(&pos.bag);
        pos.draw(&all);
        pos.next_turn();
        let value = f(self, pos);
        pos.next_turn();
        pos.undraw(&all);
        self.arena.give(self.ply, TALLY, all);
        pos.unplace(self.gc, play, turn);
        value
    }

    // a position's value to its mover: the most any move gets them, a tie
    // going to the move first in in_bag_moves's order. The move a shallower
    // pass found best goes first, then the placements, highest score first;
    // once one has a value, a placement that empties the bag is only asked
    // whether its endgame is worth little enough for it to be the best, and is
    // valued only if so (endgame_below); a pass or another placement is valued
    // only if a bound leaves it room to be the best (cannot_beat)
    fn node(&mut self, pos: &mut InBag) -> error::Returns<f64> {
        // read even where the position has its value: a node may visit a
        // great many valued ones, each exchange times each draw, between two
        // it searches
        if self.heap.is_none() {
            self.stop_at_a_limit()?;
        }
        let key = pos.key();
        let found = self.valued.read(key, |shard| {
            shard.nodes.get(key).map(|entry| match entry {
                &BagEntry::Valued(value, _, exact) => Ok((value, exact)),
                BagEntry::First(play) => Err(play.clone()),
            })
        });
        let first = match found {
            Some(Ok((value, exact))) => {
                self.exact &= exact;
                return Ok(value);
            }
            Some(Err(play)) => Some(play),
            None => None,
        };
        if self.use_heap(&pos.board, pos.bag_len(), pos.exchanges) {
            let BagHeapValue::Node(value, _) =
                self.heap_in_bag(pos, BagNeed::Node(key, self.key_ply()), None)?
            else {
                unreachable!("a node value");
            };
            return Ok(value);
        }
        Ok(self.node_searched(pos, key, first)?.0)
    }

    // the move node finds best at a position: the one kept with its value, or,
    // when another entry has taken its place, searched for again
    fn node_play(&mut self, pos: &mut InBag) -> error::Returns<movegen::Play> {
        let key = pos.key();
        let found = self.valued.read(key, |shard| {
            shard.nodes.get(key).map(|entry| match entry {
                BagEntry::Valued(_, play, exact) => (play.clone(), Some(*exact)),
                BagEntry::First(play) => (play.clone(), None),
            })
        });
        let first = match found {
            Some((play, Some(exact))) => {
                self.exact &= exact;
                return Ok(play);
            }
            Some((play, None)) => Some(play),
            None => None,
        };
        if self.use_heap(&pos.board, pos.bag_len(), pos.exchanges) {
            let BagHeapValue::Node(_, play) =
                self.heap_in_bag(pos, BagNeed::Node(key, self.key_ply()), None)?
            else {
                unreachable!("a node play");
            };
            return Ok(play);
        }
        Ok(self.node_searched(pos, key, first)?.1)
    }

    // a position's value to its mover and the move that gets it, searched as
    // node describes, first the move a shallower pass found best, and kept
    fn node_searched(
        &mut self,
        pos: &mut InBag,
        key: u64,
        first: Option<movegen::Play>,
    ) -> error::Returns<(f64, movegen::Play)> {
        self.stop_at_a_limit()?;
        let was_exact = std::mem::replace(&mut self.exact, true);
        // the moves, and the order they are asked in, in the ply's room
        let mut lists = self.arena.take_lists(self.ply);
        in_bag_moves::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
            self.gc,
            self.graphs,
            self.klv,
            self.mg,
            pos,
            (&mut lists, self.limits),
        )?;
        let PlyLists { moves, asked, .. } = &mut lists;
        asked.clear();
        self.limits.room(asked, moves.len())?;
        asked.extend(0..moves.len());
        asked.sort_unstable_by_key(|&i| match &moves[i] {
            play if first.as_ref() == Some(play) => {
                (false, std::cmp::Reverse(equity::Equity::INFINITY), i)
            }
            movegen::Play::Place { score, .. } => (true, std::cmp::Reverse(*score), i),
            _ => (true, std::cmp::Reverse(equity::Equity::NEG_INFINITY), i),
        });
        let limits = self.limits;
        let found = (self.node_best(pos, moves, asked)).and_then(|(value, i)| {
            let _copies = limits.reserve(2 * play_bytes(&moves[i]))?;
            Ok((value, moves[i].clone(), moves[i].clone()))
        });
        self.arena.give_lists(self.ply, lists);
        let (value, play, kept) = found?;
        let exact = self.exact;
        self.exact = was_exact && exact;
        let entry = BagEntry::Valued(value, kept, exact);
        let memory = self.limits.memory.clone();
        (self.valued).write(key, |shard| {
            shard.nodes.keep(key, entry, memory, BagEntry::worth)
        });
        Ok((value, play))
    }

    // the best of the moves at pos, asked in this order, as node_searched
    // finds it: its value and its place in moves
    fn node_best(
        &mut self,
        pos: &mut InBag,
        moves: &[movegen::Play],
        asked: &[usize],
    ) -> error::Returns<(f64, usize)> {
        let bag_len = pos.bag_len();
        let mut best = (f64::NEG_INFINITY, usize::MAX);
        for &i in asked {
            let value = match &moves[i] {
                movegen::Play::Place { word, score, .. }
                    if best.1 != usize::MAX
                        && word.iter().filter(|&&tile| tile != 0).count() >= bag_len =>
                {
                    // the best so far, or a tie with it coming first, needs
                    // the next mover's endgame worth score - best at most
                    let room = f64::from(score.raw()) - best.0;
                    let most = if i < best.1 {
                        room.floor()
                    } else {
                        room.ceil() - 1.0
                    };
                    (self.after_emptying(pos, &moves[i], |this, next| {
                        this.endgame_below(next, most + 1.0)
                    })?)
                    .map(|theirs| f64::from(score.raw()) - theirs)
                }
                play if best.1 != usize::MAX && self.cannot_beat(pos, play, best, i)? => None,
                play => Some(self.move_value(pos, play)?),
            };
            if let Some(value) = value
                && (value > best.0 || (value == best.0 && i < best.1))
            {
                best = (value, i);
            }
        }
        Ok(best)
    }

    // whether a pass or a placement that leaves tiles in the bag cannot be the
    // best at pos, without valuing it: it gets its mover at most what it
    // scores less the least the next mover gets after each draw (least), worth
    // less than the best so far, or no more with the best coming first. An
    // exchange, or a pass that ends the game, is never ruled out this way
    fn cannot_beat(
        &mut self,
        pos: &mut InBag,
        play: &movegen::Play,
        best: (f64, usize),
        i: usize,
    ) -> error::Returns<bool> {
        let most = match play {
            // a move valued by its equity is not ruled out by a bound below it
            _ if self.at_horizon() => return Ok(false),
            movegen::Play::Place { word, score, .. } => {
                let turn = pos.place(self.gc, play);
                let n = word.iter().filter(|&&tile| tile != 0).count();
                let (mut sum, mut total, mut bounded) = (0.0, 0u64, true);
                let walked = self.each_draw(pos, n.min(pos.bag_len()), |this, pos, drawn, ways| {
                    pos.draw(drawn);
                    pos.next_turn();
                    let least = this.least(pos);
                    pos.next_turn();
                    pos.undraw(drawn);
                    let Some(least) = least? else {
                        bounded = false;
                        return Ok(false);
                    };
                    sum += ways as f64 * least;
                    total += ways;
                    Ok(true)
                });
                pos.unplace(self.gc, play, turn);
                walked?;
                if !bounded {
                    return Ok(false);
                }
                f64::from(score.raw()) - sum / total as f64
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                if pos.a_pass_ends(self.gc) {
                    return Ok(false);
                }
                let turn = pos.pass();
                pos.next_turn();
                let least = self.least(pos);
                pos.next_turn();
                pos.set_turn(turn);
                let Some(least) = least? else {
                    return Ok(false);
                };
                -least
            }
            movegen::Play::Exchange { .. } => return Ok(false),
        };
        Ok(most < best.0 || (most == best.0 && i > best.1))
    }

    // at least what the mover at pos, with tiles in the bag, gets: its value
    // once known, else what one placement that empties the bag gets them (the
    // move a shallower pass found best there, if it is one, else the
    // highest-scoring); none without such a placement
    fn least(&mut self, pos: &mut InBag) -> error::Returns<Option<f64>> {
        let key = pos.key();
        let found = self.valued.read(key, |shard| {
            shard.nodes.get(key).map(|entry| match entry {
                &BagEntry::Valued(value, _, exact) => Ok((value, exact)),
                BagEntry::First(play) => Err(play.clone()),
            })
        });
        let first = match found {
            Some(Ok((value, exact))) => {
                self.exact &= exact;
                return Ok(Some(value));
            }
            Some(Err(play)) => Some(play),
            None => None,
        };
        let bag_len = pos.bag_len();
        let empties = |play: &movegen::Play| {
            matches!(play, movegen::Play::Place { word, .. }
                if word.iter().filter(|&&tile| tile != 0).count() >= bag_len)
        };
        let play = match first {
            Some(play) if empties(&play) => play,
            _ => {
                // in_bag_moves's placements, read from the generator
                let mover = pos.mover as usize;
                gen_raw_all::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
                    self.mg,
                    &movegen::BoardSnapshot::new(&pos.board, self.gc, self.graphs, self.klv),
                    &pos.racks[mover],
                    pos.exchanges[mover],
                    movegen::PassPolicy::OnlyWhenForced,
                )?;
                let plays = self.mg.plays.iter().map(|vm| &vm.play);
                let Some(play) =
                    (plays.filter(|play| empties(play))).max_by_key(|play| match play {
                        movegen::Play::Place { score, .. } => *score,
                        movegen::Play::Exchange { .. } => equity::Equity::NEG_INFINITY,
                    })
                else {
                    return Ok(None);
                };
                play.clone()
            }
        };
        let movegen::Play::Place { score, .. } = play else {
            unreachable!("a placement empties the bag");
        };
        let theirs = self.after_emptying(pos, &play, |this, next| this.endgame(next))?;
        Ok(Some(f64::from(score.raw()) - theirs))
    }

    // the value to its mover of a position whose bag is empty: its endgame
    fn endgame(&mut self, pos: &InBag) -> error::Returns<f64> {
        if let Some(value) = self.played_out(pos) {
            return Ok(value);
        }
        let key = pos.key();
        let found = (self.valued).read(key, |shard| shard.endgames.get(key).copied().flatten());
        if let Some((value, exact)) = found {
            self.exact &= exact;
            return Ok(value);
        }
        let (value, exact) = self.search_endgame(pos, key, equity::Equity::INFINITY)?;
        self.keep_endgame(key, value, exact);
        Ok(value)
    }

    #[inline(always)]
    fn played_out(&self, pos: &InBag) -> Option<f64> {
        if !pos.racks[(pos.mover ^ 1) as usize].is_empty() {
            return None;
        }
        let rack = &pos.racks[pos.mover as usize];
        Some(f64::from(
            -2 * self.gc.alphabet().scaled_rack_score(rack).raw(),
        ))
    }

    // an endgame's value kept, and whether exact: what a full table gives up
    // first is one a shallower pass found not exact, then one not exact
    #[inline(always)]
    fn keep_endgame(&self, key: u64, value: f64, exact: bool) {
        let memory = self.limits.memory.clone();
        (self.valued).write(key, |shard| {
            (shard.endgames).keep(key, Some((value, exact)), memory, |endgame| {
                endgame.map_or(0, |(_, exact)| 1 + u8::from(exact))
            })
        });
    }

    // the endgame's value to its mover when it is below beta (a whole number
    // of millipoints, as every endgame value is), else none: searched below
    // beta alone, which stops sooner than a search for the value
    fn endgame_below(&mut self, pos: &InBag, beta: f64) -> error::Returns<Option<f64>> {
        if let Some(value) = self.played_out(pos) {
            return Ok((value < beta).then_some(value));
        }
        let key = pos.key();
        let found = (self.valued).read(key, |shard| shard.endgames.get(key).copied().flatten());
        if let Some((value, exact)) = found {
            self.exact &= exact;
            return Ok((value < beta).then_some(value));
        }
        let (value, exact) = self.search_endgame(pos, key, beta_equity(beta)?)?;
        if value < beta {
            self.keep_endgame(key, value, exact);
            Ok(Some(value))
        } else {
            Ok(None)
        }
    }

    fn search_endgame(
        &mut self,
        pos: &InBag,
        key: u64,
        beta: equity::Equity,
    ) -> error::Returns<(f64, bool)> {
        self.sub.init_after_scoreless_turns(
            &pos.board,
            [&pos.racks[0], &pos.racks[1]],
            u16::from(pos.passes),
            u16::from(pos.zeros),
        );
        let at = (key, self.limits.depth.get(), beta);
        let (slot, stopped) = self.valued.pauses.start(&at, self.limits)?;
        if let Some(stopped) = stopped {
            self.sub.restore_depth(stopped);
        }
        let mut exact = true;
        let value = self
            .sub
            .solve_in_bag_below(pos.mover, beta, self.limits, &mut exact);
        self.valued.pauses.finish(slot, at, self.sub.take_depth());
        self.exact &= exact;
        Ok((f64::from(value?.raw()), exact))
    }

    // the value to the next mover of the position after this one's turn, the
    // bag empty or not
    #[inline(always)]
    fn next_value(&mut self, next: &mut InBag) -> error::Returns<f64> {
        if next.bag_len() == 0 {
            self.endgame(next)
        } else {
            self.node(next)
        }
    }

    // each draw of n tiles from pos's bag with its deals, to f, at the root
    // alone: the root's draws are told (move_value_each), and a move valued by
    // its equity below it makes none
    fn each_draw_at_root(&mut self, pos: &mut InBag, n: usize, mut f: impl FnMut(&[u8], u64)) {
        if self.logical_ply() == 0 {
            // f makes no error
            let _ = self.each_draw(pos, n, |_, _, drawn, ways| {
                f(drawn, ways);
                Ok(true)
            });
        }
    }

    // the root mover's unknown tiles (PegBagChoices::mover_unknown) at the
    // root, none below it
    #[inline(always)]
    fn unknown_here(&self) -> usize {
        if self.logical_ply() == 0 {
            self.mover_unknown
        } else {
            0
        }
    }

    // to of estimate's value, its mean over each draw of unknown tiles from
    // pos's bag onto its mover's rack, each told with its deals and that
    // value; pos then as it was
    fn estimate_dealt(
        &mut self,
        pos: &mut InBag,
        unknown: usize,
        (score, thrown): (f64, &[u8]),
        to: impl Fn(f64) -> f64,
        mut each: impl FnMut(&[u8], u64, f64),
    ) -> error::Returns<f64> {
        let (mut sum, mut total) = (0.0, 0u64);
        self.each_draw(pos, unknown, |this, pos, drawn, ways| {
            pos.draw(drawn);
            let value = to(this.estimate(score, &pos.racks[pos.mover as usize], thrown));
            pos.undraw(drawn);
            each(drawn, ways, value);
            sum += ways as f64 * value;
            total += ways;
            Ok(true)
        })?;
        Ok(sum / total as f64)
    }

    // a move's value to its mover
    #[inline(always)]
    fn move_value(&mut self, pos: &mut InBag, play: &movegen::Play) -> error::Returns<f64> {
        self.move_value_each(pos, play, |_, _, _| {})
    }

    // the same, each draw the move makes told with its deals and its value
    // (drawn as a tally)
    fn move_value_each(
        &mut self,
        pos: &mut InBag,
        play: &movegen::Play,
        mut each: impl FnMut(&[u8], u64, f64),
    ) -> error::Returns<f64> {
        match play {
            movegen::Play::Place { word, score, .. } => {
                // what it scores, less the next mover's value over the draws
                // that refill the rack (with the root mover's unknown tiles)
                let unknown = self.unknown_here();
                let n = word.iter().filter(|&&tile| tile != 0).count() + unknown;
                if n < pos.bag_len() && self.at_horizon() {
                    let turn = pos.place(self.gc, play);
                    let score = f64::from(score.raw());
                    if unknown > 0 {
                        let value =
                            self.estimate_dealt(pos, unknown, (score, &[]), |v| v, &mut each);
                        pos.unplace(self.gc, play, turn);
                        return value;
                    }
                    let value = self.estimate(score, &pos.racks[pos.mover as usize], &[]);
                    pos.unplace(self.gc, play, turn);
                    self.each_draw_at_root(pos, n, |drawn, ways| each(drawn, ways, value));
                    return Ok(value);
                }
                let turn = pos.place(self.gc, play);
                let (mut sum, mut total) = (0.0, 0u64);
                let walked = self.each_draw(pos, n.min(pos.bag_len()), |this, pos, drawn, ways| {
                    pos.draw(drawn);
                    pos.next_turn();
                    let theirs = this.deeper(|this| this.next_value(pos));
                    pos.next_turn();
                    pos.undraw(drawn);
                    let theirs = theirs?;
                    each(drawn, ways, f64::from(score.raw()) - theirs);
                    sum += ways as f64 * theirs;
                    total += ways;
                    Ok(true)
                });
                pos.unplace(self.gc, play, turn);
                walked?;
                Ok(f64::from(score.raw()) - sum / total as f64)
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                let unknown = self.unknown_here();
                if unknown == 0 {
                    return self.pass_value(pos);
                }
                // over the draws of the root mover's unknown tiles
                let (mut sum, mut total) = (0.0, 0u64);
                self.each_draw(pos, unknown, |this, pos, drawn, ways| {
                    pos.draw(drawn);
                    let value = this.pass_value(pos);
                    pos.undraw(drawn);
                    let value = value?;
                    each(drawn, ways, value);
                    sum += ways as f64 * value;
                    total += ways;
                    Ok(true)
                })?;
                Ok(sum / total as f64)
            }
            movegen::Play::Exchange { tiles } => {
                // over the draws of as many tiles from the bag (with the root
                // mover's unknown tiles), made before the tiles go back as
                // GameState::play makes them: the game's end where the turn
                // ends it, else the next mover's value
                let unknown = self.unknown_here();
                let zeros = if self.gc.exchanges_are_zeros() {
                    pos.zeros.saturating_add(1)
                } else {
                    0
                };
                let ends = scoreless_turns_end(self.gc, Some(&pos.board), 0, zeros);
                if !ends && self.at_horizon() {
                    if unknown > 0 {
                        return self.estimate_dealt(pos, unknown, (0.0, tiles), |v| v, each);
                    }
                    let value = self.estimate(0.0, &pos.racks[pos.mover as usize], tiles);
                    self.each_draw_at_root(pos, tiles.len(), |drawn, ways| {
                        each(drawn, ways, value)
                    });
                    return Ok(value);
                }
                let put = self.thrown(tiles);
                let (mut sum, mut total) = (0.0, 0u64);
                let n = tiles.len() + unknown;
                let walked = self.each_draw(pos, n, |this, pos, drawn, ways| {
                    let turn = pos.exchange(drawn, &put, zeros);
                    let value = if ends {
                        Ok(pos.racks_lost(this.gc))
                    } else {
                        pos.next_turn();
                        let theirs = this.deeper(|this| this.node(pos));
                        pos.next_turn();
                        theirs.map(|theirs| -theirs)
                    };
                    pos.unexchange(drawn, &put, turn);
                    let value = value?;
                    each(drawn, ways, value);
                    sum += ways as f64 * value;
                    total += ways;
                    Ok(true)
                });
                self.arena.give(self.ply, TALLY, put);
                walked?;
                Ok(sum / total as f64)
            }
        }
    }

    // a move and the line after it for one order of the bag's tiles
    // (EndgameSolver::peg_line, whose limits the endgame's solve takes): each
    // play with its player, and the points each player gains to the game's end
    fn line_for_order(
        &mut self,
        pos: &mut InBag,
        (play, order): (&movegen::Play, &[u8]),
        (room, limits): (&mut LineRoom, &Limits),
    ) -> error::Returns<OrderLine> {
        let tiles = self.gc.alphabet().len() as usize;
        // the tiles as a tally, in place
        let tally = |tally: &mut Vec<u8>, drawn: &[u8]| {
            tally.clear();
            tally.resize(tiles, 0);
            for &tile in drawn {
                tally[tile as usize] += 1;
            }
        };
        let LineRoom {
            order: kept,
            drawn: drawn_tally,
            thrown: thrown_tally,
            line,
            ..
        } = room;
        kept.clear();
        kept.extend_from_slice(order);
        let order = kept;
        let mut at = 0;
        let mut plays = Vec::new();
        let mut gained = [0i32; 2];
        let mut next = Some(play.clone());
        while pos.bag_len() > 0 {
            let play = match next.take() {
                Some(play) => play,
                None => self.node_play(pos)?,
            };
            let player = pos.mover;
            match &play {
                movegen::Play::Place { word, score, .. } => {
                    gained[player as usize] += score.raw();
                    let placed = word.iter().filter(|&&tile| tile != 0).count();
                    let to = (at + placed).min(order.len());
                    pos.place(self.gc, &play);
                    tally(drawn_tally, &order[at..to]);
                    pos.draw(drawn_tally);
                    at = to;
                }
                movegen::Play::Exchange { tiles: thrown } if thrown.is_empty() => {
                    let ends = pos.a_pass_ends(self.gc);
                    plays.push((player, play));
                    if ends {
                        return Ok((plays, counted_at_end(self.gc, gained, &pos.racks, None)));
                    }
                    pos.pass();
                    pos.next_turn();
                    continue;
                }
                movegen::Play::Exchange { tiles: thrown } => {
                    let zeros = if self.gc.exchanges_are_zeros() {
                        pos.zeros.saturating_add(1)
                    } else {
                        0
                    };
                    let to = (at + thrown.len()).min(order.len());
                    tally(drawn_tally, &order[at..to]);
                    tally(thrown_tally, thrown);
                    pos.exchange(drawn_tally, thrown_tally, zeros);
                    at = to;
                    order.extend_from_slice(thrown);
                    if scoreless_turns_end(self.gc, Some(&pos.board), 0, zeros) {
                        plays.push((player, play));
                        return Ok((plays, counted_at_end(self.gc, gained, &pos.racks, None)));
                    }
                }
            }
            plays.push((player, play));
            pos.next_turn();
        }
        // the bag empty: the endgame's best line, solved again from where a
        // line read from the table stops short of the game's end (the table
        // also holds values the passes searched less deep)
        loop {
            self.sub.init_after_scoreless_turns(
                &pos.board,
                [&pos.racks[0], &pos.racks[1]],
                u16::from(pos.passes),
                u16::from(pos.zeros),
            );
            let solved = self.sub.solve_within(pos.mover, limits, &mut None)?;
            if !solved.exact {
                return Err("a line: a limit stopped the endgame's solve".into());
            }
            line.clear();
            self.sub.collect_pv(pos.mover, line, &mut None)?;
            if line.is_empty() {
                return Err("a line: the endgame's solve found no move".into());
            }
            for (_, play) in line.drain(..) {
                let player = pos.mover;
                if let movegen::Play::Place { score, .. } = &play {
                    gained[player as usize] += score.raw();
                    pos.place(self.gc, &play);
                    plays.push((player, play));
                    if pos.racks[player as usize].is_empty() {
                        let out = Some(player as usize);
                        return Ok((plays, counted_at_end(self.gc, gained, &pos.racks, out)));
                    }
                } else {
                    plays.push((player, play));
                    let (passes, zeros) =
                        (pos.passes.saturating_add(1), pos.zeros.saturating_add(1));
                    if scoreless_turns_end(self.gc, Some(&pos.board), passes, zeros) {
                        return Ok((plays, counted_at_end(self.gc, gained, &pos.racks, None)));
                    }
                    pos.pass();
                }
                pos.next_turn();
            }
        }
    }

    // a pass's value to its mover: the game's end where the pass answers a
    // pass the line made or brings the scoreless turns to the config's count,
    // else the next mover's value. A pass answering a pass ends the line as an
    // empty bag's endgame ends it: the position is as it was two plies back.
    // The root's play challenged off is counted as GameState::challenged_off
    // counts it
    #[inline(always)]
    fn pass_value(&mut self, pos: &mut InBag) -> error::Returns<f64> {
        let off = self.challenged_off_here();
        if (off && pos.a_challenge_ends(self.gc)) || (!off && pos.a_pass_ends(self.gc)) {
            return Ok(pos.racks_lost(self.gc));
        }
        if self.at_horizon() {
            return Ok(self.estimate(0.0, &pos.racks[pos.mover as usize], &[]));
        }
        let turn = if off {
            pos.challenged_off(self.gc)
        } else {
            pos.pass()
        };
        pos.next_turn();
        let theirs = self.deeper(|this| this.node(pos));
        pos.next_turn();
        pos.set_turn(turn);
        Ok(-theirs?)
    }

    // the chance a move leaves its mover's final spread above t (a tie counted
    // half), each player after it making the move node found best
    #[inline(always)]
    fn move_win(&mut self, pos: &mut InBag, play: &movegen::Play, t: f64) -> error::Returns<f64> {
        self.move_win_each(pos, play, t, |_, _, _| {})
    }

    // the same, each draw the move makes told with its deals and its chance
    // (drawn as a tally)
    fn move_win_each(
        &mut self,
        pos: &mut InBag,
        play: &movegen::Play,
        t: f64,
        mut each: impl FnMut(&[u8], u64, f64),
    ) -> error::Returns<f64> {
        match play {
            movegen::Play::Place { word, score, .. } => {
                let score = f64::from(score.raw());
                let unknown = self.unknown_here();
                let n = word.iter().filter(|&&tile| tile != 0).count() + unknown;
                if n < pos.bag_len() && self.at_horizon() {
                    let turn = pos.place(self.gc, play);
                    if unknown > 0 {
                        let to = |value| beats(value, t);
                        let win = self.estimate_dealt(pos, unknown, (score, &[]), to, &mut each);
                        pos.unplace(self.gc, play, turn);
                        return win;
                    }
                    let value = self.estimate(score, &pos.racks[pos.mover as usize], &[]);
                    pos.unplace(self.gc, play, turn);
                    let win = beats(value, t);
                    self.each_draw_at_root(pos, n, |drawn, ways| each(drawn, ways, win));
                    return Ok(win);
                }
                let turn = pos.place(self.gc, play);
                let (mut sum, mut total) = (0.0, 0u64);
                let walked = self.each_draw(pos, n.min(pos.bag_len()), |this, pos, drawn, ways| {
                    pos.draw(drawn);
                    pos.next_turn();
                    // the mover's spread is the score less the next mover's
                    let win = if pos.bag_len() == 0 {
                        this.endgame(pos).map(|theirs| beats(score - theirs, t))
                    } else {
                        (this.deeper(|this| this.node_win(pos, score - t))).map(|w| 1.0 - w)
                    };
                    pos.next_turn();
                    pos.undraw(drawn);
                    let win = win?;
                    each(drawn, ways, win);
                    sum += ways as f64 * win;
                    total += ways;
                    Ok(true)
                });
                pos.unplace(self.gc, play, turn);
                walked?;
                Ok(sum / total as f64)
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                let unknown = self.unknown_here();
                if unknown == 0 {
                    return self.pass_win(pos, t);
                }
                let (mut sum, mut total) = (0.0, 0u64);
                self.each_draw(pos, unknown, |this, pos, drawn, ways| {
                    pos.draw(drawn);
                    let win = this.pass_win(pos, t);
                    pos.undraw(drawn);
                    let win = win?;
                    each(drawn, ways, win);
                    sum += ways as f64 * win;
                    total += ways;
                    Ok(true)
                })?;
                Ok(sum / total as f64)
            }
            movegen::Play::Exchange { tiles } => {
                let unknown = self.unknown_here();
                let zeros = if self.gc.exchanges_are_zeros() {
                    pos.zeros.saturating_add(1)
                } else {
                    0
                };
                let ends = scoreless_turns_end(self.gc, Some(&pos.board), 0, zeros);
                if !ends && self.at_horizon() {
                    if unknown > 0 {
                        let to = |value| beats(value, t);
                        return self.estimate_dealt(pos, unknown, (0.0, tiles), to, each);
                    }
                    let value = self.estimate(0.0, &pos.racks[pos.mover as usize], tiles);
                    let win = beats(value, t);
                    self.each_draw_at_root(pos, tiles.len(), |drawn, ways| each(drawn, ways, win));
                    return Ok(win);
                }
                let put = self.thrown(tiles);
                let (mut sum, mut total) = (0.0, 0u64);
                let n = tiles.len() + unknown;
                let walked = self.each_draw(pos, n, |this, pos, drawn, ways| {
                    let turn = pos.exchange(drawn, &put, zeros);
                    let win = if ends {
                        Ok(beats(pos.racks_lost(this.gc), t))
                    } else {
                        pos.next_turn();
                        let theirs = this.deeper(|this| this.node_win(pos, -t));
                        pos.next_turn();
                        theirs.map(|theirs| 1.0 - theirs)
                    };
                    pos.unexchange(drawn, &put, turn);
                    let win = win?;
                    each(drawn, ways, win);
                    sum += ways as f64 * win;
                    total += ways;
                    Ok(true)
                });
                self.arena.give(self.ply, TALLY, put);
                walked?;
                Ok(sum / total as f64)
            }
        }
    }

    // a pass's chance to leave its mover's final spread above t, as pass_value
    // values it
    #[inline(always)]
    fn pass_win(&mut self, pos: &mut InBag, t: f64) -> error::Returns<f64> {
        let off = self.challenged_off_here();
        if (off && pos.a_challenge_ends(self.gc)) || (!off && pos.a_pass_ends(self.gc)) {
            return Ok(beats(pos.racks_lost(self.gc), t));
        }
        if self.at_horizon() {
            let value = self.estimate(0.0, &pos.racks[pos.mover as usize], &[]);
            return Ok(beats(value, t));
        }
        let turn = if off {
            pos.challenged_off(self.gc)
        } else {
            pos.pass()
        };
        pos.next_turn();
        let theirs = self.deeper(|this| this.node_win(pos, -t));
        pos.next_turn();
        pos.set_turn(turn);
        Ok(1.0 - theirs?)
    }

    // the chance a position leaves its mover's final spread above t, each
    // player making the move node found best
    fn node_win(&mut self, pos: &mut InBag, t: f64) -> error::Returns<f64> {
        if self.use_heap(&pos.board, pos.bag_len(), pos.exchanges) {
            let key = BagNeed::Win(pos.key(), t.to_bits(), self.key_ply());
            let BagHeapValue::Win(win) = self.heap_in_bag(pos, key, Some(t))? else {
                unreachable!("a node's chance to win");
            };
            return Ok(win);
        }
        self.node_win_searched(pos, t)
    }

    fn node_win_searched(&mut self, pos: &mut InBag, t: f64) -> error::Returns<f64> {
        let play = self.node_play(pos)?;
        self.move_win(pos, &play, t)
    }

    // what the player to move at info gets under InfoSets (their chance to win
    // with their mean margin), choosing blind: the move whose mean over every
    // split of what they cannot see, weighed by its deals, is best, the chance
    // first, then the margin, a tie going to the first in in_bag_moves's
    // order. The move a shallower pass found best goes first, then the
    // placements, highest score first; a move stops once the splits left
    // cannot lift its chance to the best's (info_move). The chances come
    // first, then the margins of the moves at the best chance alone, a split
    // whose margin the chance's search left unfound solved whole
    fn info_value(&mut self, info: &InfoSet) -> error::Returns<(f64, f64)> {
        // read even where the info set has its value, as node does
        if self.heap.is_none() {
            self.stop_at_a_limit()?;
        }
        let key = info.key();
        let found = self.valued.read(key, |shard| {
            shard.infos.get(key).map(|entry| match entry {
                &BagEntry::Valued(value, _, exact) => Ok((value, exact)),
                BagEntry::First(play) => Err(play.clone()),
            })
        });
        let first = match found {
            Some(Ok((value, exact))) => {
                self.exact &= exact;
                return Ok(value);
            }
            Some(Err(play)) => Some(play),
            None => None,
        };
        if self.use_heap(&info.board, info.bag_len, info.exchanges) {
            let bytes = info.board.len() + info.rack.len() + info.unseen.len();
            let need = BagNeed::Info(key, self.key_ply());
            let BagHeapValue::Info(win, margin) = self.heap_value(need, bytes, |spare| {
                let mut kept = match spare {
                    Some(BagHeapInput::Info(kept)) => kept,
                    _ => InfoSet::default(),
                };
                kept.clone_from(info);
                BagHeapInput::Info(kept)
            })?
            else {
                unreachable!("an info set's value");
            };
            return Ok((win, margin));
        }
        self.info_searched(info, key, first)
    }

    fn info_searched(
        &mut self,
        info: &InfoSet,
        key: u64,
        first: Option<movegen::Play>,
    ) -> error::Returns<(f64, f64)> {
        let was_exact = std::mem::replace(&mut self.exact, true);
        let made = info.exchanges[info.mover as usize];
        let (gc, graphs, klv) = (self.gc, self.graphs, self.klv);
        // the moves, and the order they are asked in, in the ply's room
        let mut lists = self.arena.take_lists(self.ply);
        let PlyLists {
            moves,
            asked,
            scratch,
            splits,
            num_splits,
            valued,
            margins,
        } = &mut lists;
        moves_of::<LEAN, _, _, _, JUMPS, ANY_SIDE>(
            self.mg,
            &movegen::BoardSnapshot::new(&info.board, gc, graphs, klv),
            &info.rack,
            made,
            info.bag_len,
            (moves, scratch),
            self.limits,
        )?;
        *num_splits = info.splits(self.limits, splits, scratch)?;
        asked.clear();
        self.limits.room(asked, moves.len())?;
        asked.extend(0..moves.len());
        asked.sort_unstable_by_key(|&i| match &moves[i] {
            play if first.as_ref() == Some(play) => {
                (false, std::cmp::Reverse(equity::Equity::INFINITY), i)
            }
            movegen::Play::Place { score, .. } => (true, std::cmp::Reverse(*score), i),
            _ => (true, std::cmp::Reverse(equity::Equity::NEG_INFINITY), i),
        });
        let splits = &splits[..*num_splits];
        let limits = self.limits;
        let found = (self.info_best(info, (moves, asked, splits), valued, margins)).and_then(
            |(win, margin, i)| {
                let _copy = limits.reserve(play_bytes(&moves[i]))?;
                Ok((win, margin, moves[i].clone()))
            },
        );
        self.arena.give_lists(self.ply, lists);
        let (win, margin, play) = found?;
        let exact = self.exact;
        self.exact = was_exact && exact;
        let entry = BagEntry::Valued((win, margin), play, exact);
        let memory = self.limits.memory.clone();
        (self.valued).write(key, |shard| {
            shard.infos.keep(key, entry, memory, BagEntry::worth)
        });
        Ok((win, margin))
    }

    // the best of the moves at info, asked in this order, over these splits,
    // as info_value finds it: its chance, its margin, and its place in moves;
    // valued and margins the room it keeps the moves at the best chance in
    fn info_best(
        &mut self,
        info: &InfoSet,
        (moves, asked, splits): (&[movegen::Play], &[usize], &[Split]),
        valued: &mut Vec<(usize, f64)>,
        margins: &mut Vec<Option<f64>>,
    ) -> error::Returns<(f64, f64, usize)> {
        // a root task's hand-over opens these moves to the threads with none
        // left, who value them from the end into the shared table
        use std::sync::atomic::Ordering::Relaxed;
        let hand_overs = self.hand_overs;
        // A heap frame visits the same splits in the same order on resuming.
        let help = if self.heap.is_none() {
            self.hand_over.take().map(|task| &hand_overs[task])
        } else {
            None
        };
        let num_asked = asked.len();
        if let (None, [split], COMPLETE) = (help, splits, self.limits.depth.get()) {
            return self.info_best_of_one(info, (moves, asked), split);
        }
        if let Some(help) = help {
            let bytes = (info.board.len() + info.rack.len() + info.unseen.len())
                + (asked.iter())
                    .map(|&i| std::mem::size_of::<movegen::Play>() + play_bytes(&moves[i]))
                    .sum::<usize>()
                + (splits.iter())
                    .map(|(rack, bag, _)| std::mem::size_of::<Split>() + rack.len() + bag.len())
                    .sum::<usize>()
                + 2 * std::mem::size_of::<usize>() // the Arc's two counts
                + std::mem::size_of::<HandOverWork>();
            let room = self.limits.reserve(bytes)?;
            let work = asked.iter().map(|&i| moves[i].clone()).collect();
            help.put((info.clone(), work, splits.to_vec()));
            drop(room);
        }
        valued.clear();
        margins.clear();
        let mut floor = None;
        for (k, &i) in asked.iter().enumerate() {
            if let Some(help) = help {
                help.forward.store(k, Relaxed);
            }
            // this move's margins follow those kept
            let at = margins.len();
            let Some(win) = self.info_move(info, &moves[i], splits, floor, margins)? else {
                continue;
            };
            // only the moves at the best chance are read below: those the
            // floor passes are let go as it rises, and none is kept below it
            if floor.is_none_or(|floor| win > floor) {
                floor = Some(win);
                valued.clear();
                margins.drain(..at);
                if let Some(help) = help {
                    help.floor.store(win.to_bits(), Relaxed);
                }
            } else if floor.is_some_and(|floor| win < floor) {
                margins.truncate(at);
                continue;
            }
            self.limits.room(valued, 1)?;
            valued.push((i, win));
        }
        if let Some(help) = help {
            help.forward.store(num_asked, Relaxed);
        }
        let total = splits.iter().map(|&(_, _, ways)| ways).sum::<u64>() as f64;
        let mut best = (f64::NEG_INFINITY, f64::NEG_INFINITY, usize::MAX);
        for (&(i, win), margins) in valued.iter().zip(margins.chunks(splits.len().max(1))) {
            if Some(win) != floor {
                continue;
            }
            let mut margin = 0.0;
            for ((other, bag, ways), &found) in splits.iter().zip(margins) {
                let m = match found {
                    Some(m) => m,
                    None => self.info_split(info, &moves[i], other, bag)?.1,
                };
                margin += *ways as f64 * m;
            }
            let margin = margin / total;
            if margin > best.1 || (margin == best.1 && i < best.2) {
                best = (win, margin, i);
            }
        }
        Ok(best)
    }

    fn info_best_of_one(
        &mut self,
        info: &InfoSet,
        (moves, asked): (&[movegen::Play], &[usize]),
        (other, bag, ways): &Split,
    ) -> error::Returns<(f64, f64, usize)> {
        let total = *ways as f64;
        let lead = f64::from(info.lead);
        let mut best = (f64::NEG_INFINITY, f64::NEG_INFINITY, usize::MAX);
        for &i in asked {
            let play = &moves[i];
            let from = (best.2 != usize::MAX && empties_bag(play, info.bag_len))
                .then(|| least_margin_above(lead, 0.0, best, i))
                .flatten();
            let found = match from {
                Some(from) => self.info_split_from(info, play, other, bag, from)?,
                None => Some(self.info_split(info, play, other, bag)?),
            };
            let Some((w, m)) = found else {
                continue;
            };
            let (win, margin) = (*ways as f64 * w / total, *ways as f64 * m / total);
            if ranks_above((win, margin, i), best) {
                best = (win, margin, i);
            }
        }
        Ok(best)
    }

    fn stop_at_a_split_limit(&mut self) -> error::Returns<()> {
        if let Some(heap) = &mut self.heap
            && heap.split_at < heap.checked_splits
        {
            heap.split_at += 1;
            return Ok(());
        }
        self.stop_at_a_limit()?;
        if let Some(heap) = &mut self.heap {
            heap.split_at += 1;
            heap.checked_splits = heap.split_at;
        }
        Ok(())
    }

    fn info_split_from(
        &mut self,
        info: &InfoSet,
        play: &movegen::Play,
        other: &[u8],
        bag: &[u8],
        from: f64,
    ) -> error::Returns<Option<(f64, f64)>> {
        self.stop_at_a_split_limit()?;
        let movegen::Play::Place { score, .. } = play else {
            unreachable!("a placement empties the bag");
        };
        let mut next = self.arena.take_pos(self.ply);
        info.at(self.limits, other, bag, &mut next)?;
        next.place(self.gc, play);
        next.draw(bag);
        next.next_turn();
        let score = f64::from(score.raw());
        let below = self.endgame_below(&next, score - from + 1.0);
        self.arena.give_pos(self.ply, next);
        Ok(below?.map(|theirs| {
            let margin = score - theirs;
            (beats(f64::from(info.lead) + margin, 0.0), margin)
        }))
    }

    // a move's chance to win at info over the splits weighed by their deals,
    // with each split's margin where its search found it pushed on margins;
    // none, margins as they were, once even a win in every split left would
    // leave its chance below floor. While the floor is above 0 a split is
    // asked its chance alone (info_split_chance); below that every move may
    // tie at the best chance, its margins wanted
    fn info_move(
        &mut self,
        info: &InfoSet,
        play: &movegen::Play,
        splits: &[(Vec<u8>, Vec<u8>, u64)],
        floor: Option<f64>,
        margins: &mut Vec<Option<f64>>,
    ) -> error::Returns<Option<f64>> {
        let total = splits.iter().map(|&(_, _, ways)| ways).sum::<u64>() as f64;
        let (mut win, mut left) = (0.0, total);
        // the margins' room for every split, its growth (the old list held
        // beside the new) taken only within the memory limit
        room_in(self.limits.memory.as_ref(), margins, splits.len())
            .map_err(|_| self.limits.stop_refused())?;
        let at = margins.len();
        for (other, bag, ways) in splits {
            // a share a hair under the floor is not ruled out, lest a sum's
            // rounding rule out a tie
            if floor.is_some_and(|floor| (win + left) / total < floor - 1e-9) {
                margins.truncate(at);
                return Ok(None);
            }
            let (w, m) = if floor.is_some_and(|floor| floor > 0.0) {
                self.info_split_chance(info, play, other, bag)?
            } else {
                let (w, m) = self.info_split(info, play, other, bag)?;
                (w, Some(m))
            };
            win += *ways as f64 * w;
            left -= *ways as f64;
            margins.push(m);
        }
        Ok(Some(win / total))
    }

    // a move's chance to win at info in one split, as info_split finds it,
    // with its margin where that came too: a placement that empties the bag
    // asks its endgame only whether the next mover's value leaves the mover a
    // win or a tie (endgame_below), which finds the margin of either but not
    // of a loss
    fn info_split_chance(
        &mut self,
        info: &InfoSet,
        play: &movegen::Play,
        other: &[u8],
        bag: &[u8],
    ) -> error::Returns<(f64, Option<f64>)> {
        // read at each split, as info_split does
        self.stop_at_a_split_limit()?;
        if let movegen::Play::Place { word, score, .. } = play
            && word.iter().filter(|&&tile| tile != 0).count() >= info.bag_len
        {
            let mut next = self.arena.take_pos(self.ply);
            info.at(self.limits, other, bag, &mut next)?;
            next.place(self.gc, play);
            next.draw(bag);
            next.next_turn();
            // a win or a tie leaves the next mover the lead with the score at
            // most, every endgame value a whole number of millipoints
            let most = f64::from(info.lead) + f64::from(score.raw());
            let below = self.endgame_below(&next, most + 1.0);
            self.arena.give_pos(self.ply, next);
            return Ok(match below? {
                Some(theirs) => {
                    let margin = f64::from(score.raw()) - theirs;
                    (beats(f64::from(info.lead) + margin, 0.0), Some(margin))
                }
                None => (0.0, None),
            });
        }
        let (win, margin) = self.info_split_value(info, play, other, bag)?;
        Ok((win, Some(margin)))
    }

    // a move's chance to win and margin at info in one split of what the mover
    // cannot see (the other's rack, the bag's counts): once the bag empties,
    // the endgame, everything then known; else what the other then knows
    // (info_value), their chance with their margin turned to the mover's. The
    // other sees the mover's tiles with the bag's, whatever the mover draws
    fn info_split(
        &mut self,
        info: &InfoSet,
        play: &movegen::Play,
        other: &[u8],
        bag: &[u8],
    ) -> error::Returns<(f64, f64)> {
        // read at each split: a blind choice values every move over every
        // split, and one that ends the game (an exchange with the scoreless
        // turns at the count, its draws averaged) visits no position at all
        self.stop_at_a_split_limit()?;
        self.info_split_value(info, play, other, bag)
    }

    fn info_split_value(
        &mut self,
        info: &InfoSet,
        play: &movegen::Play,
        other: &[u8],
        bag: &[u8],
    ) -> error::Returns<(f64, f64)> {
        let lead = f64::from(info.lead);
        match play {
            movegen::Play::Place { word, score, .. } => {
                let n = word.iter().filter(|&&tile| tile != 0).count();
                // the split's position after the move, in the ply's room
                let mut pos = self.arena.take_pos(self.ply);
                info.at(self.limits, other, bag, &mut pos)?;
                pos.place(self.gc, play);
                if n >= info.bag_len {
                    pos.draw(bag);
                    pos.next_turn();
                    let ev = self.endgame(&pos);
                    self.arena.give_pos(self.ply, pos);
                    let margin = f64::from(score.raw()) - ev?;
                    return Ok((beats(lead + margin, 0.0), margin));
                }
                if self.at_horizon() {
                    // with the root mover's unknown tiles, the split's bag
                    // holding them beyond the bag it knows of
                    let unknown =
                        bag.iter().map(|&count| count as usize).sum::<usize>() - info.bag_len;
                    let score = f64::from(score.raw());
                    let margin = if unknown > 0 {
                        self.estimate_dealt(&mut pos, unknown, (score, &[]), |v| v, |_, _, _| {})
                    } else {
                        Ok(self.estimate(score, &pos.racks[info.mover as usize], &[]))
                    };
                    self.arena.give_pos(self.ply, pos);
                    let margin = margin?;
                    return Ok((beats(lead + margin, 0.0), margin));
                }
                let mut next = self.arena.take_next(self.ply);
                let leave = &pos.racks[info.mover as usize];
                let turn = TheirTurn {
                    bag_len: info.bag_len - n,
                    passes: 0,
                    zeros: 0,
                    answering: false,
                    exchanges: info.exchanges,
                    lead: -(info.lead + score.raw()),
                };
                info.theirs(
                    self.limits,
                    &mut next,
                    (&pos.board, other, bag, leave),
                    Some(word),
                    turn,
                )?;
                self.arena.give_pos(self.ply, pos);
                let found = self.deeper(|this| this.info_value(&next));
                self.arena.give_next(self.ply, next);
                let (w, m) = found?;
                Ok((1.0 - w, f64::from(score.raw()) - m))
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                // the root's play challenged off is a pass only where the
                // config counts challenges as passes, else a scoreless turn
                // that ends a run of passes (GameState::challenged_off)
                let pass = !self.challenged_off_here() || self.gc.challenges_are_passes();
                let passes = if pass {
                    info.passes.saturating_add(1)
                } else {
                    0
                };
                let zeros = info.zeros.saturating_add(1);
                // the game's end where the pass answers a pass the line made
                // or brings the scoreless turns to the config's count
                if (pass && info.answering)
                    || scoreless_turns_end(self.gc, Some(&info.board), passes, zeros)
                {
                    // the root mover's unknown tiles, which the split's bag
                    // holds beyond the bag it knows of, theirs at the end too
                    let unknown =
                        bag.iter().map(|&count| count as usize).sum::<usize>() - info.bag_len;
                    if unknown > 0 {
                        return self.lost_over_draws(info, (other, bag), unknown, &[]);
                    }
                    // each player loses their own rack (InBag::racks_lost)
                    let alphabet = self.gc.alphabet();
                    let lost = f64::from(
                        (alphabet.scaled_rack_score(other)
                            - alphabet.scaled_rack_score(&info.rack))
                        .raw(),
                    );
                    return Ok((beats(lead + lost, 0.0), lost));
                }
                if self.at_horizon() {
                    let margin = self.info_estimate(info, (other, bag), &[])?;
                    return Ok((beats(lead + margin, 0.0), margin));
                }
                let mut next = self.arena.take_next(self.ply);
                let turn = TheirTurn {
                    bag_len: info.bag_len,
                    passes,
                    zeros,
                    answering: pass,
                    exchanges: info.exchanges,
                    lead: -info.lead,
                };
                info.theirs(
                    self.limits,
                    &mut next,
                    (&info.board, other, bag, &info.rack),
                    Some(&[]),
                    turn,
                )?;
                let found = self.deeper(|this| this.info_value(&next));
                self.arena.give_next(self.ply, next);
                let (w, m) = found?;
                Ok((1.0 - w, -m))
            }
            movegen::Play::Exchange { tiles } => {
                let zeros = if self.gc.exchanges_are_zeros() {
                    info.zeros.saturating_add(1)
                } else {
                    0
                };
                let mut exchanges = info.exchanges;
                exchanges[info.mover as usize] += 1;
                if scoreless_turns_end(self.gc, Some(&info.board), 0, zeros) {
                    // the game ends with the mover holding what they drew in
                    // place of the tiles (with the root mover's unknown
                    // tiles): the mean over the draws
                    let unknown =
                        bag.iter().map(|&count| count as usize).sum::<usize>() - info.bag_len;
                    return self.lost_over_draws(info, (other, bag), tiles.len() + unknown, tiles);
                }
                if self.at_horizon() {
                    let margin = self.info_estimate(info, (other, bag), tiles)?;
                    return Ok((beats(lead + margin, 0.0), margin));
                }
                let mut next = self.arena.take_next(self.ply);
                let turn = TheirTurn {
                    bag_len: info.bag_len,
                    passes: 0,
                    zeros,
                    answering: false,
                    exchanges,
                    lead: -info.lead,
                };
                info.theirs(
                    self.limits,
                    &mut next,
                    (&info.board, other, bag, &info.rack),
                    None,
                    turn,
                )?;
                let found = self.deeper(|this| this.info_value(&next));
                self.arena.give_next(self.ply, next);
                let (w, m) = found?;
                Ok((1.0 - w, -m))
            }
        }
    }

    // a scoreless turn's estimate at info's split (the other's rack, the bag's
    // counts), these tiles thrown back: its mean over the draws of the root
    // mover's unknown tiles, which the split's bag holds beyond the bag it
    // knows of
    fn info_estimate(
        &mut self,
        info: &InfoSet,
        (other, bag): (&[u8], &[u8]),
        thrown: &[u8],
    ) -> error::Returns<f64> {
        let unknown = bag.iter().map(|&count| count as usize).sum::<usize>() - info.bag_len;
        if unknown == 0 {
            return Ok(self.estimate(0.0, &info.rack, thrown));
        }
        let mut pos = self.arena.take_pos(self.ply);
        let found = info.at(self.limits, other, bag, &mut pos).and_then(|()| {
            self.estimate_dealt(&mut pos, unknown, (0.0, thrown), |v| v, |_, _, _| {})
        });
        self.arena.give_pos(self.ply, pos);
        found
    }

    // the game's end at info's split (the other's rack, the bag's counts), its
    // mover having drawn n tiles from the bag and put thrown back: each player
    // loses their own rack (InBag::racks_lost), the mover's chance to win with
    // the mean over the draws
    fn lost_over_draws(
        &mut self,
        info: &InfoSet,
        (other, bag): (&[u8], &[u8]),
        n: usize,
        thrown: &[u8],
    ) -> error::Returns<(f64, f64)> {
        let lead = f64::from(info.lead);
        let put = self.thrown(thrown);
        let (mut win, mut margin, mut total) = (0.0, 0.0, 0u64);
        let mut pos = self.arena.take_pos(self.ply);
        info.at(self.limits, other, bag, &mut pos)?;
        let walked = self.each_draw(&mut pos, n, |this, pos, drawn, ways| {
            pos.draw(drawn);
            pos.put_back(&put);
            let lost = pos.racks_lost(this.gc);
            pos.take_back(&put);
            pos.undraw(drawn);
            win += ways as f64 * beats(lead + lost, 0.0);
            margin += ways as f64 * lost;
            total += ways;
            Ok(true)
        });
        self.arena.give(self.ply, TALLY, put);
        self.arena.give_pos(self.ply, pos);
        walked?;
        Ok((win / total as f64, margin / total as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::{EndgameSolver, ordered_play_index, splitmix64};
    use crate::{alphabet, anagrams, bites, build, equity, fash, game_config, klv, kwg, movegen};

    #[inline]
    fn tiny_word_list() -> Vec<bites::Bites> {
        let gc = game_config::make_english_game_config();
        let reader = alphabet::AlphabetReader::new_for_words(gc.alphabet());
        let word_strs = [
            "AA", "AB", "AH", "AT", "BA", "HA", "TA", "AAH", "ABA", "BAA", "BAT", "TAB", "TAT",
            "HAT", "THAT", "AAHS", "BATH", "HAH", "AAL",
        ];
        let mut words = Vec::<bites::Bites>::new();
        let mut buf = Vec::new();
        for w in word_strs {
            if reader.set_word(w, &mut buf).is_ok() {
                words.push(buf[..].into());
            }
        }
        words.sort_unstable();
        words.dedup();
        words
    }

    #[inline]
    fn tiny_kwg_bytes() -> bites::Bites {
        build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &tiny_word_list(),
        )
        .unwrap()
    }

    // each arm, flagged true for the lean one
    #[inline]
    fn both_arms(
        kwg: &kwg::Kwg<kwg::Node24>,
        gc: &game_config::GameConfig,
    ) -> [(bool, std::sync::Arc<anagrams::ArmTables>); 2] {
        [false, true].map(|lean| {
            (
                lean,
                std::sync::Arc::new(anagrams::ArmTables::build(kwg, gc, lean).unwrap()),
            )
        })
    }

    #[inline]
    fn apply_place(
        gc: &game_config::GameConfig,
        board: &mut [u8],
        rack: &mut Vec<u8>,
        down: bool,
        lane: i8,
        idx: i8,
        word: &[u8],
    ) {
        let strider = gc.board_layout().dim().lane(down, lane);
        for (i, &tile) in (idx..).zip(word.iter()) {
            if tile != 0 {
                board[strider.at_in_lane(i)] = tile;
                let blanked = tile & !((tile as i8) >> 7) as u8;
                let p = rack.iter().rposition(|&t| t == blanked).unwrap();
                rack[p] = 0x80;
            }
        }
        rack.retain(|&t| t != 0x80);
    }

    // a state a reference solve has valued: the kind of search, the board, the
    // racks, the mover, the bag's tile, the passes, the zeros, and whether the
    // move before was a pass
    type ReferenceState = (u8, Vec<u8>, Vec<u8>, Vec<u8>, u8, u8, u8, u8, bool);

    // a reference solve's fixed parts, carried down its recursion, and the
    // states it has valued, since the scoreless turns the config counts to
    // make the pass lines many
    struct Reference<'s, N: kwg::Node, L: kwg::Node> {
        gc: &'s game_config::GameConfig,
        kwg: &'s std::sync::Arc<kwg::Kwg<N>>,
        klv: &'s klv::Klv<L>,
        mg: &'s mut movegen::KurniaMoveGenerator,
        memo: super::fash::MyHashMap<ReferenceState, f32>,
    }

    // the value of the position for the mover, by a plain search with no
    // table: passes and zeros are the scoreless turns so far, ending the game
    // at the config's counts, and answering whether the game's last turn
    // before the search was a pass, which a pass here answers and so ends the
    // game. The search counts its own passes to the end, which values every
    // position as ending a pass answering a pass does: the position is as it
    // was two plies back
    fn reference<N: kwg::Node, L: kwg::Node>(
        fixed: &mut Reference<'_, N, L>,
        board: &[u8],
        racks: &[Vec<u8>; 2],
        mover: usize,
        passes: u8,
        zeros: u8,
        answering: bool,
    ) -> f32 {
        let key = (
            0u8,
            board.to_vec(),
            racks[0].clone(),
            racks[1].clone(),
            mover as u8,
            0u8,
            passes,
            zeros,
            answering,
        );
        if let Some(&value) = fixed.memo.get(&key) {
            return value;
        }
        let alphabet = fixed.gc.alphabet();
        let vocab_view = crate::movegen::Vocab::bare(fixed.kwg).with_tables(None);
        let snapshot = movegen::BoardSnapshot::new(board, fixed.gc, &vocab_view, fixed.klv);
        fixed
            .mg
            .gen_moves_raw_all_unsorted(
                &snapshot,
                &racks[mover],
                0,
                movegen::PassPolicy::AsACandidate,
            )
            .unwrap();

        let mut places: Vec<movegen::Play> = Vec::new();
        for vm in &fixed.mg.plays {
            if let movegen::Play::Place { .. } = &vm.play {
                places.push(vm.play.clone());
            }
        }

        let opp = mover ^ 1;
        let mut best = f32::NEG_INFINITY;
        for play in &places {
            if let movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } = play
            {
                let placed = word.iter().filter(|&&t| t != 0).count();
                let val = if placed == racks[mover].len() {
                    (score.raw() + 2 * alphabet.scaled_rack_score(&racks[opp]).raw()) as f32
                } else {
                    let mut nb = board.to_vec();
                    let mut nr = racks.clone();
                    apply_place(fixed.gc, &mut nb, &mut nr[mover], *down, *lane, *idx, word);
                    score.raw() as f32 - reference(fixed, &nb, &nr, opp, 0, 0, false)
                };
                if val > best {
                    best = val;
                }
            }
        }

        let pass_passes = passes.saturating_add(1);
        let pass_zeros = zeros.saturating_add(1);
        let pass_val = if answering
            || super::scoreless_turns_end(fixed.gc, Some(board), pass_passes, pass_zeros)
        {
            (alphabet.scaled_rack_score(&racks[opp]).raw()
                - alphabet.scaled_rack_score(&racks[mover]).raw()) as f32
        } else {
            -reference(fixed, board, racks, opp, pass_passes, pass_zeros, false)
        };
        if pass_val > best {
            best = pass_val;
        }
        fixed.memo.insert(key, best);
        best
    }

    struct Position {
        board: Vec<u8>,
        racks: [Vec<u8>; 2],
    }

    #[inline(always)]
    fn empty_board() -> Vec<u8> {
        vec![0u8; 15 * 15]
    }

    #[inline]
    fn put_word(board: &mut [u8], row: i8, col0: i8, word: &[u8]) {
        for (k, &t) in word.iter().enumerate() {
            board[(row as usize) * 15 + col0 as usize + k] = t;
        }
    }

    #[inline]
    fn describe(gc: &game_config::GameConfig, pos: &Position) -> String {
        let a = gc.alphabet();
        let mut s = String::new();
        s.push_str("board:");
        for (i, &t) in pos.board.iter().enumerate() {
            if t != 0 {
                let r = i / 15;
                let c = i % 15;
                s.push_str(&format!(" r{r}c{c}={}", a.of_board(t).unwrap_or("?")));
            }
        }
        s.push_str(&format!(
            " rack0=[{}] rack1=[{}]",
            a.fmt_rack(&pos.racks[0]),
            a.fmt_rack(&pos.racks[1]),
        ));
        s.push_str(&format!(
            " bytes board={:?} r0={:?} r1={:?}",
            pos.board
                .iter()
                .enumerate()
                .filter(|&(_, &t)| t != 0)
                .map(|(i, &t)| (i, t))
                .collect::<Vec<_>>(),
            pos.racks[0],
            pos.racks[1]
        ));
        s
    }

    #[inline]
    fn embedded_positions() -> Vec<(String, Position)> {
        let mut out = Vec::new();

        out.push((
            "both-pass-only (BB vs HT)".to_string(),
            Position {
                board: empty_board(),
                racks: [vec![2, 2], vec![8, 20]],
            },
        ));

        out.push((
            "both-pass-only (BB vs BH)".to_string(),
            Position {
                board: empty_board(),
                racks: [vec![2, 2], vec![2, 8]],
            },
        ));

        {
            let mut b = empty_board();
            put_word(&mut b, 7, 6, &[1, 20]); // A T at r7 c6,c7
            out.push((
                "one-side-pass (board AT; p0=[B] p1=[B])".to_string(),
                Position {
                    board: b,
                    racks: [vec![2], vec![2]],
                },
            ));
        }

        out.push((
            "playout race (AB vs AT)".to_string(),
            Position {
                board: empty_board(),
                racks: [vec![1, 2], vec![1, 20]],
            },
        ));

        {
            let mut b = empty_board();
            put_word(&mut b, 7, 6, &[1, 20]); // AT
            out.push((
                "playout with board (p0=[B,A] p1=[H,A])".to_string(),
                Position {
                    board: b,
                    racks: [vec![2, 1], vec![8, 1]],
                },
            ));
        }

        {
            let mut b = empty_board();
            put_word(&mut b, 7, 6, &[1, 1, 8]); // A A H (AAH)
            out.push((
                "3-tile (board AAH; p0=[B,A,T] p1=[H,A,T])".to_string(),
                Position {
                    board: b,
                    racks: [vec![2, 1, 20], vec![8, 1, 20]],
                },
            ));
        }

        {
            let mut b = empty_board();
            put_word(&mut b, 7, 6, &[1, 20]); // AT
            out.push((
                "finished game, the mover's rack empty (board AT; p0=[] p1=[H])".to_string(),
                Position {
                    board: b,
                    racks: [vec![], vec![8]],
                },
            ));
        }

        {
            let mut b = empty_board();
            put_word(&mut b, 7, 6, &[1, 20]); // AT
            out.push((
                "finished game, the other's rack empty (board AT; p0=[H,B] p1=[])".to_string(),
                Position {
                    board: b,
                    racks: [vec![8, 2], vec![]],
                },
            ));
        }

        out
    }

    #[inline]
    fn random_positions(n: usize) -> Vec<(String, Position)> {
        let letters = [1u8, 2, 20, 8]; // A B T H
        let words: Vec<Vec<u8>> = vec![
            vec![1, 20],     // AT
            vec![1, 1],      // AA
            vec![8, 1],      // HA
            vec![1, 1, 8],   // AAH
            vec![2, 1, 20],  // BAT
            vec![20, 1, 2],  // TAB
            vec![20, 1, 20], // TAT
        ];
        let mut seed = 0u64;
        let mut out = Vec::new();
        let mut made = 0usize;
        while made < n {
            let mut b = empty_board();

            let w = &words[(splitmix64(&mut seed) as usize) % words.len()];
            let row = (splitmix64(&mut seed) % 15) as i8;
            let col0 = (splitmix64(&mut seed) % (15 - w.len() as u64)) as i8;
            put_word(&mut b, row, col0, w);

            let mut racks: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            for rack in racks.iter_mut() {
                let size = if splitmix64(&mut seed).is_multiple_of(5) {
                    3
                } else {
                    2
                };
                for _ in 0..size {
                    let roll = splitmix64(&mut seed);
                    let t = if roll.is_multiple_of(11) {
                        0u8 // blank
                    } else {
                        letters[(roll as usize / 11) % letters.len()]
                    };
                    rack.push(t);
                }
                rack.sort_unstable();
            }
            if racks[0].is_empty() || racks[1].is_empty() {
                continue;
            }
            out.push((format!("rand#{made}"), Position { board: b, racks }));
            made += 1;
        }
        out
    }

    #[inline]
    fn all_positions() -> Vec<(String, Position)> {
        let mut v = embedded_positions();
        v.extend(random_positions(200));
        v
    }

    // the positions of all_positions with these names, in its order
    fn named_positions(names: &[&str]) -> Vec<(String, Position)> {
        (all_positions().into_iter())
            .filter(|(name, _)| names.contains(&&name[..]))
            .collect()
    }

    #[test]
    fn child_entries_cut_with_incremental_keys() {
        use super::{
            Bound, COMPLETE, Enter, Entry, Frame, NO_PLAY, SECOND_TO_MOVE, Scoreless, order_first,
            zobrist,
        };

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut cuts = 0;
        for (name, pos) in all_positions() {
            for player_idx in 0..gc.num_players() {
                solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
                solver.reset_position();
                solver.generate(0, player_idx, false).unwrap();
                let work = &mut solver.work_buffer;
                order_first(&mut work.lists[0], &mut work.orders[0]);
                let scoreless = Scoreless::Answering;
                let key = solver.node_key(player_idx, scoreless.clone());
                let mut counts = [0; i8::MAX as usize + 1];
                for &tile in &solver.work_buffer.racks[usize::from(player_idx)] {
                    counts[usize::from(tile)] += 1;
                }
                let child_scoreless = Scoreless::Counted {
                    passes: 0,
                    zeros: 0,
                };
                for found in 0..solver.work_buffer.lists[0].len() {
                    let candidate = &solver.work_buffer.lists[0][found];
                    if candidate.plays_out {
                        continue;
                    }
                    let (play, beta) = (candidate.play.clone(), candidate.valuation);
                    let child_key = solver.placement_key(
                        key ^ scoreless.key() ^ zobrist(SECOND_TO_MOVE),
                        player_idx,
                        &play,
                        &mut counts,
                    );
                    solver.place(player_idx, &play);
                    assert_eq!(
                        child_key,
                        solver.node_key(player_idx ^ 1, child_scoreless.clone()),
                        "{name}"
                    );
                    solver.unplace(player_idx, &play);
                    solver.work_buffer.table.renew();
                    solver.work_buffer.table.store(
                        child_key,
                        Entry {
                            value: equity::Equity::ZERO,
                            play: NO_PLAY,
                            depth: COMPLETE,
                            bound: Bound::Upper,
                        },
                    );
                    let node = Enter {
                        ply: 0,
                        player_idx,
                        depth: 2,
                        alpha: equity::Equity::NEG_INFINITY,
                        beta,
                        scoreless: scoreless.clone(),
                    };
                    let mut frame = Frame::new(node, false, key, false);
                    assert!(solver.read_child_values(&mut frame), "{name}");
                    assert_eq!(frame.best.value, beta, "{name}");
                    assert!(frame.best.complete, "{name}");
                    assert_eq!(frame.best_play, solver.work_buffer.lists[0][found].index);
                    assert_ne!(frame.best_play, NO_PLAY, "{name}");
                    cuts += 1;
                }
            }
        }
        assert!(cuts > 0);
    }

    #[test]
    fn child_entry_gives_the_first_move_value() {
        use super::{
            Bound, COMPLETE, Enter, Entry, Frame, NO_PLAY, SECOND_TO_MOVE, Scoreless, order_first,
            ordered_play_index, zobrist,
        };

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let scoreless = Scoreless::Counted {
            passes: 0,
            zeros: 0,
        };
        let mut reused = 0;
        for (name, pos) in all_positions() {
            for player_idx in 0..gc.num_players() {
                solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
                solver.reset_position();
                solver.generate(0, player_idx, false).unwrap();
                let work = &mut solver.work_buffer;
                order_first(&mut work.lists[0], &mut work.orders[0]);
                let Some(&ordered) = solver.work_buffer.orders[0].first() else {
                    continue;
                };
                let candidate = &solver.work_buffer.lists[0][ordered_play_index(ordered)];
                if candidate.plays_out {
                    continue;
                }
                let (play, index) = (candidate.play.clone(), candidate.index);
                let valuation = candidate.valuation;
                let key = solver.node_key(player_idx, scoreless.clone());
                let mut counts = [0; i8::MAX as usize + 1];
                for &tile in &solver.work_buffer.racks[usize::from(player_idx)] {
                    counts[usize::from(tile)] += 1;
                }
                let child_key = solver.placement_key(
                    key ^ scoreless.key() ^ zobrist(SECOND_TO_MOVE),
                    player_idx,
                    &play,
                    &mut counts,
                );
                solver.work_buffer.table.renew();
                solver.work_buffer.table.store(
                    child_key,
                    Entry {
                        value: equity::Equity::ZERO,
                        play: NO_PLAY,
                        depth: COMPLETE,
                        bound: Bound::Exact,
                    },
                );
                let node = Enter {
                    ply: 0,
                    player_idx,
                    depth: 2,
                    alpha: equity::Equity::NEG_INFINITY,
                    beta: equity::Equity::INFINITY,
                    scoreless: scoreless.clone(),
                };
                let mut frame = Frame::new(node, false, key, false);
                assert!(!solver.read_child_values(&mut frame), "{name}");
                assert_eq!(frame.next, 1, "{name}");
                assert_eq!(frame.best.value, valuation, "{name}");
                assert!(frame.best.complete, "{name}");
                assert_eq!(frame.best_play, index, "{name}");
                reused += 1;
            }
        }
        assert!(reused > 0);
    }

    #[test]
    fn pass_entry_cuts() {
        use super::{
            Bound, COMPLETE, Enter, Entry, Frame, NO_PLAY, PASS_PLAY, SECOND_TO_MOVE, Scoreless,
            order_first, zobrist,
        };

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let scoreless = Scoreless::Counted {
            passes: 0,
            zeros: 0,
        };
        let mut cuts = 0;
        for (name, pos) in all_positions() {
            for player_idx in 0..gc.num_players() {
                solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
                solver.reset_position();
                solver.generate(0, player_idx, false).unwrap();
                let work = &mut solver.work_buffer;
                order_first(&mut work.lists[0], &mut work.orders[0]);
                let key = solver.node_key(player_idx, scoreless.clone());
                let pass_key = key ^ scoreless.key() ^ zobrist(SECOND_TO_MOVE);
                let pass_key = pass_key ^ Scoreless::Answering.key();
                assert_eq!(
                    pass_key,
                    solver.node_key(player_idx ^ 1, Scoreless::Answering),
                    "{name}"
                );
                let value = equity::Equity::ZERO;
                solver.work_buffer.table.renew();
                solver.work_buffer.table.store(
                    pass_key,
                    Entry {
                        value,
                        play: NO_PLAY,
                        depth: COMPLETE,
                        bound: Bound::Upper,
                    },
                );
                let node = Enter {
                    ply: 0,
                    player_idx,
                    depth: 2,
                    alpha: equity::Equity::NEG_INFINITY,
                    beta: -value,
                    scoreless: scoreless.clone(),
                };
                let mut frame = Frame::new(node, false, key, false);
                assert!(solver.read_child_values(&mut frame), "{name}");
                assert_eq!(frame.best.value, -value, "{name}");
                assert!(frame.best.complete, "{name}");
                assert_eq!(frame.best_play, PASS_PLAY, "{name}");
                cuts += 1;
            }
        }
        assert!(cuts > 0);
    }

    #[test]
    fn a_refuting_out_goes_first_against_a_sibling() {
        use super::{Enter, Frame, NO_PLAY, order};

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let player_idx = 0;
        let child = 1;
        for (_, pos) in all_positions() {
            solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
            solver.reset_position();
            solver.generate(0, player_idx ^ 1, false).unwrap();
            solver.generate(child, player_idx, false).unwrap();
            let work = &mut solver.work_buffer;
            order(&mut work.lists[child], &mut work.orders[child], 0, NO_PLAY);
            let Some(candidate) = work.orders[child][1.min(work.orders[child].len())..]
                .iter()
                .map(|&key| &work.lists[child][ordered_play_index(key)])
                .find(|c| c.plays_out)
            else {
                continue;
            };
            let (play, index, beta) =
                (candidate.play.clone(), candidate.index, candidate.valuation);
            let scoreless = solver.entering();
            let node = Enter {
                ply: child,
                player_idx,
                depth: 2,
                alpha: equity::Equity::NEG_INFINITY,
                beta,
                scoreless: scoreless.clone(),
            };
            let mut frame = Frame::new(
                node.clone(),
                false,
                solver.node_key(player_idx, scoreless),
                true,
            );
            frame.best.value = beta;
            frame.best_play = index;
            solver.finish(&frame);
            solver.work_buffer.table.renew();
            assert!(
                solver
                    .enter_node(node.clone(), Some(false))
                    .unwrap()
                    .is_none()
            );
            let work = &solver.work_buffer;
            let first = &work.lists[child][ordered_play_index(work.orders[child][0])];
            assert!(first.play == play);
            assert_eq!(first.index, index);

            solver.work_buffer.frames.clear();
            solver.generate(0, player_idx ^ 1, false).unwrap();
            assert!(solver.enter_node(node, Some(false)).unwrap().is_none());
            let work = &solver.work_buffer;
            let first = &work.lists[child][ordered_play_index(work.orders[child][0])];
            assert!(first.play != play);
            return;
        }
        panic!("no sibling has a later play out");
    }

    #[test]
    fn aspiration_width_preserves_exact_values() {
        use std::num::NonZeroU32;

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let fresh = |pos: &Position| {
            let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
            solver
        };
        let finite_edge = NonZeroU32::new((i32::MAX / equity::SCALE) as u32).unwrap();
        let default_width = super::DEFAULT_ASPIRATION_WINDOW_POINTS;
        for (name, pos) in all_positions() {
            for mover in 0..gc.num_players() {
                let mut stock = fresh(&pos);
                let want = stock.solve(mover, &mut None).unwrap();
                let mut pv = Vec::new();
                let nodes = stock.searched();
                stock.collect_pv(mover, &mut pv, &mut None).unwrap();
                for width in [NonZeroU32::MIN, default_width, finite_edge, NonZeroU32::MAX] {
                    let mut solver = fresh(&pos);
                    let got = solver
                        .solve_with_aspiration_window_points(mover, width, &mut None)
                        .unwrap();
                    assert!(got.exact, "{name} mover {mover} width {width}");
                    assert_eq!(got.value, Some(want), "{name} mover {mover} width {width}");
                    if width == default_width {
                        let mut explicit = Vec::new();
                        assert_eq!(solver.searched(), nodes);
                        solver.collect_pv(mover, &mut explicit, &mut None).unwrap();
                        assert!(explicit.first().map(|(_, p)| p) == pv.first().map(|(_, p)| p));
                    }
                }
            }
        }
    }

    // sort a ply's whole list, as the search does past the first move
    #[inline]
    fn order_ply(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        ply: usize,
        table_play: u16,
    ) {
        let work_buffer = &mut egs.work_buffer;
        super::order(
            &mut work_buffer.lists[ply],
            &mut work_buffer.orders[ply],
            0,
            table_play,
        );
    }

    #[test]
    #[inline]
    fn a_solve_on_threads_finds_one_threads_value() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let solved = |pos: &Position, mover: u8, threads: usize| {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let solved = egs
                .solve_within_on_threads(mover, &super::Limits::NONE, threads, &mut None)
                .unwrap();
            let orders = &egs.work_buffer.orders;
            let split_ply = usize::from(orders[0].is_empty());
            assert!(
                egs.work_buffer.helper_tables.len() <= orders[split_ply].len().saturating_sub(1)
            );
            solved.value
        };
        // and one where a root move beats the first tried by under a point
        let close = random_positions(1100).pop();
        for (name, pos) in all_positions().into_iter().chain(close) {
            for mover in 0..2u8 {
                let want = solved(&pos, mover, 1);
                for threads in 2..4 {
                    assert_eq!(
                        solved(&pos, mover, threads),
                        want,
                        "[{name}] mover {mover} threads {threads}"
                    );
                }
            }
        }
    }

    #[test]
    fn helper_tables_share_the_memory_left_to_reserve() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        solver.init(&[0; 225], [&[1, 1, 2, 8, 12, 20, 20], &[5, 6]]);
        assert!(solver.reserve_table(32 << 10));
        solver.reset_position();
        solver.generate_root(0, false).unwrap();
        let node = super::Enter {
            ply: 0,
            player_idx: 0,
            depth: 1,
            alpha: equity::Equity::ZERO,
            beta: equity::Equity::INFINITY,
            scoreless: super::Scoreless::Counted {
                passes: 0,
                zeros: 0,
            },
        };
        let work = &mut solver.work_buffer;
        work.frames
            .push(super::Frame::new(node.clone(), true, 0, false));
        work.threads = 4;
        let limit = super::MemoryLimit {
            bytes: 64 << 10,
            held: || 32 << 10,
            reserved: None,
        };
        work.memory_limit = Some(limit.clone());
        // depth zero below each helper move leaves its initial table size.
        solver.split_verdicts(0, 0, node.depth).unwrap();
        assert_eq!(solver.work_buffer.helper_tables.len(), 4);
        let bytes = solver
            .work_buffer
            .helper_tables
            .iter()
            .flatten()
            .map(|kept| kept.table.buckets.len() * std::mem::size_of::<[u64; 8]>())
            .sum::<usize>();
        assert!(bytes <= limit.room(), "{bytes} helper table bytes");
    }

    #[test]
    fn the_only_first_play_can_split_its_replies() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut split = [false; 2];
        for (name, pos) in all_positions().into_iter().take(40) {
            let mut state = crate::game_state::GameState::new(&gc);
            state.bag.set_from_iter([]);
            state.board_tiles.copy_from_slice(&pos.board);
            state.players[0].rack.extend_from_slice(&pos.racks[0]);
            state.players[1].rack.extend_from_slice(&pos.racks[1]);
            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
            let snapshot = movegen::BoardSnapshot::new(&state.board_tiles, &gc, &vocab_view, &klv);
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
            let mut choices = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            choices.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
            choices.reset_position();
            choices.generate_root(0, false).unwrap();
            let place = choices.work_buffer.lists[0]
                .iter()
                .find(|candidate| !candidate.plays_out)
                .map(|candidate| candidate.play.clone());
            let pass = movegen::Play::Exchange {
                tiles: [][..].into(),
            };
            let mut scorer = crate::play_scorer::PlayScorer::new();
            for (kind, play) in [Some(pass), place].into_iter().enumerate() {
                let Some(play) = play else { continue };
                let checked = super::RootMoves::checked(&snapshot, &state, vec![play], &mut scorer);
                let mut root = Some(checked.unwrap());
                let mut solve = |threads| {
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
                    let mut solver =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
                    let result = solver
                        .solve_within_on_threads(0, &super::Limits::NONE, threads, &mut root)
                        .unwrap();
                    assert!(result.exact);
                    (result.value, solver.work_buffer.helper_tables.len())
                };
                let (serial, _) = solve(1);
                let (parallel, helpers) = solve(4);
                assert_eq!(serial, parallel, "{name}, root kind {kind}");
                split[kind] |= helpers != 0;
            }
        }
        assert_eq!(split, [true; 2]);
    }

    #[test]
    #[inline]
    fn every_first_move_is_valued_exactly_warm_or_cold() {
        // each first move's value, with no limit, is exact; the best is the
        // solve's, none is more, and a solver warm from that solve values
        // every move as a cold one does
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut moves = 0usize;
        let mut checked = 0usize;
        for (name, pos) in all_positions()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| [15, 95, 195].contains(i))
            .map(|(_, named)| named)
        {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            for mover in 0..2u8 {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut cold =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                cold.init(&pos.board, racks);
                let cold_moves = cold
                    .value_first_moves(mover, &super::Limits::NONE, &mut None, &[])
                    .unwrap();
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut warm =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                warm.init(&pos.board, racks);
                let want = warm.solve(mover, &mut None).unwrap();
                let warm_moves = warm
                    .value_first_moves(mover, &super::Limits::NONE, &mut None, &[])
                    .unwrap();
                assert!(!cold_moves.is_empty(), "[{name}] mover {mover}");
                assert!(
                    cold_moves
                        .iter()
                        .all(|first| first.exact && first.value.is_some()),
                    "[{name}] mover {mover}"
                );
                assert_eq!(cold_moves[0].value, Some(want), "[{name}] mover {mover}");
                assert!(
                    cold_moves.iter().all(|first| first.value <= Some(want)),
                    "[{name}] mover {mover}"
                );
                let values = |firsts: &[super::FirstMove]| {
                    let mut values = (firsts.iter())
                        .map(|first| {
                            let key = match &first.play {
                                movegen::Play::Place {
                                    down,
                                    lane,
                                    idx,
                                    word,
                                    score,
                                } => Some((*down, *lane, *idx, word[..].to_vec(), *score)),
                                movegen::Play::Exchange { .. } => None,
                            };
                            (key, first.value)
                        })
                        .collect::<Vec<_>>();
                    values.sort_unstable();
                    values
                };
                assert_eq!(
                    values(&cold_moves),
                    values(&warm_moves),
                    "[{name}] mover {mover}"
                );
                // a placing move that leaves the mover tiles is its score less
                // the reply's own solve on the board after it
                let mut after = Vec::new();
                for first in &cold_moves {
                    let movegen::Play::Place { word, score, .. } = &first.play else {
                        continue;
                    };
                    let mut left = racks[mover as usize].to_vec();
                    crate::game_state::use_tiles(
                        &mut left,
                        word.iter()
                            .filter(|&&tile| tile != 0)
                            .map(|&tile| if tile & 0x80 != 0 { 0 } else { tile }),
                    )
                    .unwrap();
                    if left.is_empty() {
                        continue;
                    }
                    crate::glance::board_after(&gc, &pos.board, &first.play, &mut after);
                    let mut next = [racks[0].to_vec(), racks[1].to_vec()];
                    next[mover as usize] = left;
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut reply =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    reply.init(&after, [&next[0][..], &next[1][..]]);
                    let replied = reply.solve(mover ^ 1, &mut None).unwrap();
                    assert_eq!(
                        first.value,
                        Some(*score - replied),
                        "[{name}] mover {mover}"
                    );
                    checked += 1;
                }
                // the pass is less the reply's solve, the reply's own pass
                // ending the game
                let passed = (cold_moves.iter())
                    .find(|first| matches!(first.play, movegen::Play::Exchange { .. }))
                    .unwrap();
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut reply =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                reply.init_after_scoreless_turns(&pos.board, racks, 1, 1);
                let replied = reply.solve(mover ^ 1, &mut None).unwrap();
                assert_eq!(
                    passed.value,
                    Some(equity::Equity::new(-replied.raw())),
                    "[{name}] mover {mover}: the pass"
                );
                moves += cold_moves.len();
            }
        }
        println!("{moves} first moves valued, {checked} checked by the reply's solve");
        assert!(checked > 0);
    }

    #[test]
    #[inline]
    fn a_solve_in_steps_goes_on_where_each_step_stopped() {
        // a page's steps: each a fresh solver given the table the step before
        // took (a pass a limit stopped with it), deepening on from the depth
        // the steps before finished, its line read between steps; each step
        // stops a few stored positions on, and the last answers as one solve
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut resumed = 0u64;
        let mut stepped = 0usize;
        for (name, pos) in all_positions() {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            for mover in 0..2u8 {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut whole =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                whole.init(&pos.board, racks);
                let want = whole.solve(mover, &mut None).unwrap();
                let mut table = None;
                let mut finished = None;
                for step in 0.. {
                    assert!(step < 100_000, "[{name}] mover {mover}: no end");
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut solver =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    if let Some(table) = table.take() {
                        assert!(solver.give_table(table).is_ok());
                    }
                    // a list it generates is numbered past every list kept
                    let generated = solver.work_buffer.generated;
                    let kept = &solver.work_buffer.serials;
                    assert!(kept.iter().all(|&serial| serial <= generated), "[{name}]");
                    solver.init(&pos.board, racks);
                    let limits = super::Limits {
                        states: Some(solver.work_buffer.table.held + 7),
                        time: None,
                        memory: None,
                        clock: None,
                        stop: None,
                    };
                    let solved = match finished {
                        Some(finished) => {
                            solver.solve_within_after(mover, &limits, finished, &mut None)
                        }
                        None => solver.solve_within(mover, &limits, &mut None),
                    }
                    .unwrap();
                    resumed += solver.work_buffer.resumed;
                    let mut line = Vec::new();
                    solver.collect_pv(mover, &mut line, &mut None).unwrap();
                    let mut again = Vec::new();
                    solver.collect_pv(mover, &mut again, &mut None).unwrap();
                    assert!(again == line, "[{name}] mover {mover}");
                    table = Some(solver.take_table());
                    finished = Some((solved.depth, solved.value.unwrap()));
                    stepped += 1;
                    if solved.exact {
                        assert_eq!(solved.value.unwrap(), want, "[{name}] mover {mover}");
                        assert_eq!(
                            line.first().map(|ply| ply.0),
                            Some(want),
                            "[{name}] mover {mover}"
                        );
                        break;
                    }
                }
            }
        }
        println!("{stepped} steps, {resumed} passes resumed");
        assert!(resumed > 0);
    }

    #[test]
    #[inline]
    fn a_value_cut_short_is_no_bound_either_way() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let (mut below, mut above, mut equal) = ([0u64; 3], [0u64; 3], [0u64; 3]);
        for (_name, pos) in all_positions()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| [15, 64].contains(i))
            .map(|(_, named)| named)
        {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            for mover in 0..2u8 {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let new = || {
                    let mut s =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    s.init(&pos.board, racks);
                    s
                };
                let want = new().solve(mover, &mut None).unwrap();
                let exact_firsts = new()
                    .value_first_moves(mover, &super::Limits::NONE, &mut None, &[])
                    .unwrap();
                let mut tally = |k: usize, got: equity::Equity, want: equity::Equity| {
                    if got < want {
                        below[k] += 1
                    } else if got > want {
                        above[k] += 1
                    } else {
                        equal[k] += 1
                    }
                };
                let longest = new().longest_line(mover) as i8;
                for cap in 1..longest {
                    let mut s = new();
                    let limits = super::BagLimits::new(&super::Limits::NONE, None);
                    limits.depth.set(cap);
                    let mut exact = true;
                    let value = s
                        .solve_in_bag_below(mover, equity::Equity::INFINITY, &limits, &mut exact)
                        .unwrap();
                    if !exact {
                        tally(0, value, want);
                    }
                }
                for states in [1usize, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233] {
                    let limits = super::Limits {
                        states: Some(states),
                        time: None,
                        memory: None,
                        clock: None,
                        stop: None,
                    };
                    let solved = new().solve_within(mover, &limits, &mut None).unwrap();
                    if !solved.exact {
                        tally(1, solved.value.unwrap(), want);
                    }
                    for first in new()
                        .value_first_moves(mover, &limits, &mut None, &[])
                        .unwrap()
                    {
                        if let (false, Some(v)) = (first.exact, first.value) {
                            let w = exact_firsts.iter().find(|f| f.play == first.play).unwrap();
                            tally(2, v, w.value.unwrap());
                        }
                    }
                }
            }
        }
        println!("below {below:?}, above {above:?}, equal {equal:?}");
        assert!(below.iter().chain(&above).all(|&n| n > 0));
    }

    #[test]
    #[inline]
    fn a_peg_value_cut_short_is_no_bound_either_way() {
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let (mut below, mut above, mut equal) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        let mut tally = |k: usize, got: f64, want: f64| {
            if got < want {
                below[k] += 1
            } else if got > want {
                above[k] += 1
            } else {
                equal[k] += 1
            }
        };
        let gc = game_config::make_english_game_config();
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1, 2, 8] {
            unseen_tally[tile] += 1;
        }
        for (rack, score_diff) in [
            ([2u8, 2], equity::Equity::ZERO),
            ([1, 1], equity::Equity::ZERO),
            ([1, 1], equity::Equity::new(-16 * equity::SCALE)),
        ] {
            let position = bag_position(&board, &rack, &unseen_tally, 2, score_diff);
            let full = egs
                .solve_peg(
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                    &super::Limits::NONE,
                    1,
                    &[],
                )
                .unwrap()
                .unwrap();
            let limits = super::Limits {
                states: Some(62),
                time: None,
                memory: None,
                clock: None,
                stop: None,
            };
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let choices = super::PegBagChoices {
                part: (0, 1),
                estimates: true,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            };
            let mut progress = super::PegBagProgress::new(&gc, position, choices).unwrap();
            let got = solver
                .resume_peg(&mut progress, &limits, 1, &[])
                .unwrap()
                .unwrap();
            if !got.exact && got.best_move.is_some() {
                tally(
                    0,
                    f64::from(got.expected_margin.raw()),
                    f64::from(full.expected_margin.raw()),
                );
                tally(1, got.win_pct, full.win_pct);
            }
        }
        println!("below {below:?}, above {above:?}, equal {equal:?}");
        assert!(below.iter().chain(&above).all(|&n| n > 0));
    }

    // line, solved for mover from the position with no scoreless turns, is a
    // best line by the reference: each ply's value is the reference's for its
    // mover there, and each ply's move gets that value; its plies counted
    fn assert_a_best_line<N: kwg::Node, L: kwg::Node>(
        fixed: &mut Reference<'_, N, L>,
        board: &[u8],
        racks: &[Vec<u8>; 2],
        mover: u8,
        line: &[(equity::Equity, movegen::Play)],
        what: &str,
    ) -> usize {
        let alphabet = fixed.gc.alphabet();
        let (mut board, mut racks) = (board.to_vec(), racks.clone());
        let (mut mover, mut passes, mut zeros) = (mover as usize, 0u8, 0u8);
        assert!(!line.is_empty(), "{what}: no line");
        for (ply, (value, play)) in line.iter().enumerate() {
            let want = reference(fixed, &board, &racks, mover, passes, zeros, false);
            assert_eq!(*value, super::to_equity(want), "{what}: ply {ply}'s value");
            let opp = mover ^ 1;
            let got = match play {
                movegen::Play::Place {
                    down,
                    lane,
                    idx,
                    word,
                    score,
                } => {
                    let placed = word.iter().filter(|&&tile| tile != 0).count();
                    let out = placed == racks[mover].len();
                    let got = if out {
                        (score.raw() + 2 * alphabet.scaled_rack_score(&racks[opp]).raw()) as f32
                    } else {
                        let mut next_board = board.clone();
                        let mut next_racks = racks.clone();
                        apply_place(
                            fixed.gc,
                            &mut next_board,
                            &mut next_racks[mover],
                            *down,
                            *lane,
                            *idx,
                            word,
                        );
                        let got = score.raw() as f32
                            - reference(fixed, &next_board, &next_racks, opp, 0, 0, false);
                        (board, racks) = (next_board, next_racks);
                        got
                    };
                    (passes, zeros) = (0, 0);
                    got
                }
                movegen::Play::Exchange { .. } => {
                    let (pass_passes, pass_zeros) = (passes + 1, zeros + 1);
                    let got = if super::scoreless_turns_end(
                        fixed.gc,
                        Some(&board),
                        pass_passes,
                        pass_zeros,
                    ) {
                        (alphabet.scaled_rack_score(&racks[opp]).raw()
                            - alphabet.scaled_rack_score(&racks[mover]).raw())
                            as f32
                    } else {
                        -reference(fixed, &board, &racks, opp, pass_passes, pass_zeros, false)
                    };
                    (passes, zeros) = (pass_passes, pass_zeros);
                    got
                }
            };
            assert_eq!(
                super::to_equity(got),
                super::to_equity(want),
                "{what}: ply {ply}'s move"
            );
            mover = opp;
        }
        line.len()
    }

    #[test]
    #[inline]
    fn a_solve_skipping_by_plays_out_answers_as_the_reference_does() {
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut positions = all_positions();
        // AA across row 6 from column 9, AAT against BH
        let mut aa = empty_board();
        put_word(&mut aa, 6, 9, &[1, 1]);
        positions.push((
            "AA; AAT vs BH".to_string(),
            Position {
                board: aa,
                racks: [vec![1, 1, 20], vec![2, 8]],
            },
        ));
        let mut checks = 0u64;
        // positions in which a solve skips moves
        for (rules, gc, name, movers) in [
            (
                "classic",
                game_config::make_english_game_config(),
                "rand#0",
                &[0u8, 1][..],
            ),
            (
                "classic",
                game_config::make_english_game_config(),
                "AA; AAT vs BH",
                &[1][..],
            ),
            (
                "super",
                game_config::make_super_english_game_config(),
                "rand#56",
                &[0][..],
            ),
            (
                "super",
                game_config::make_super_english_game_config(),
                "rand#87",
                &[0][..],
            ),
        ] {
            let cols = gc.board_layout().dim().cols as usize;
            let rows = gc.board_layout().dim().rows as usize;
            let mut mg = movegen::KurniaMoveGenerator::new(&gc);
            let mut fixed = Reference {
                gc: &gc,
                kwg: &kwg,
                klv: &klv,
                mg: &mut mg,
                memo: Default::default(),
            };
            let arm_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
            let (_, pos) = positions.iter().find(|(n, _)| n == name).unwrap();
            let mut board = vec![0u8; rows * cols];
            for r in 0..15 {
                board[r * cols..r * cols + 15].copy_from_slice(&pos.board[r * 15..r * 15 + 15]);
            }
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            let mut skipped = 0u64;
            for &mover in movers {
                let what = format!("[{rules} {name}] mover {mover}");
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&board, racks);
                let value = egs.solve(mover, &mut None).unwrap();
                let mut line = Vec::new();
                egs.collect_pv(mover, &mut line, &mut None).unwrap();
                skipped += egs.work_buffer.out_skips;
                checks += u64::from(egs.work_buffer.out_checks);
                let want = reference(&mut fixed, &board, &pos.racks, mover as usize, 0, 0, false);
                assert_eq!(value, super::to_equity(want), "{what}: value");
                assert_a_best_line(&mut fixed, &board, &pos.racks, mover, &line, &what);
            }
            assert!(skipped > 0, "[{rules} {name}]: no move skipped");
        }
        debug_assert!(checks > 0);
    }

    type BagReferenceKey = (Vec<u8>, [Vec<u8>; 2], Vec<u8>, u8, u8, u8, bool, [i16; 2]);

    fn exhaustive_bag_reference<N: kwg::Node, L: kwg::Node>(
        fixed: &mut Reference<'_, N, L>,
        known: &mut fash::MyHashMap<BagReferenceKey, f64>,
        pos: &super::InBag,
    ) -> f64 {
        if pos.bag_len() == 0 {
            return reference(
                fixed,
                &pos.board,
                &pos.racks,
                pos.mover as usize,
                pos.passes,
                pos.zeros,
                pos.answering,
            ) as f64;
        }
        let key = (
            pos.board.clone(),
            pos.racks.clone(),
            pos.bag.clone(),
            pos.mover,
            pos.passes,
            pos.zeros,
            pos.answering,
            pos.exchanges,
        );
        if let Some(&value) = known.get(&key) {
            return value;
        }
        let mover = pos.mover as usize;
        fixed
            .mg
            .gen_moves_raw_all_unsorted(
                &movegen::BoardSnapshot::new(
                    &pos.board,
                    fixed.gc,
                    &crate::movegen::Vocab::bare(fixed.kwg).with_tables(None),
                    fixed.klv,
                ),
                &pos.racks[mover],
                0,
                movegen::PassPolicy::AsACandidate,
            )
            .unwrap();
        let mut moves = (fixed.mg.plays.iter())
            .filter(|vm| matches!(vm.play, movegen::Play::Place { .. }))
            .map(|vm| vm.play.clone())
            .chain(std::iter::once(movegen::Play::Exchange {
                tiles: [][..].into(),
            }))
            .collect::<Vec<_>>();
        if super::exchange_legal(fixed.gc, pos.bag_len(), pos.exchanges[mover]) {
            fn throws(rest: &[u8], thrown: &mut Vec<u8>, most: usize, out: &mut Vec<Vec<u8>>) {
                if !thrown.is_empty() {
                    out.push(thrown.clone());
                }
                if thrown.len() == most {
                    return;
                }
                for (i, &tile) in rest.iter().enumerate() {
                    if i > 0 && rest[i - 1] == tile {
                        continue;
                    }
                    thrown.push(tile);
                    throws(&rest[i + 1..], thrown, most, out);
                    thrown.pop();
                }
            }
            let mut thrown = Vec::new();
            let rack = &pos.racks[mover];
            throws(
                rack,
                &mut Vec::new(),
                rack.len().min(pos.bag_len()),
                &mut thrown,
            );
            moves.extend(thrown.into_iter().map(|tiles| movegen::Play::Exchange {
                tiles: tiles[..].into(),
            }));
        }
        let value = (moves.iter())
            .map(|play| exhaustive_bag_reference_move(fixed, known, pos, play))
            .fold(f64::NEG_INFINITY, f64::max);
        known.insert(key, value);
        value
    }

    fn exhaustive_bag_reference_move<N: kwg::Node, L: kwg::Node>(
        fixed: &mut Reference<'_, N, L>,
        known: &mut fash::MyHashMap<BagReferenceKey, f64>,
        pos: &super::InBag,
        play: &movegen::Play,
    ) -> f64 {
        let gc = fixed.gc;
        let draws = |n: usize| {
            let mut draws = Vec::new();
            super::each_split(
                &pos.bag,
                n,
                &mut super::SplitWalk::new(),
                &mut |drawn, _, ways| draws.push((drawn.to_vec(), ways)),
            );
            draws
        };
        let (mut sum, mut total) = (0.0, 0u64);
        match play {
            movegen::Play::Place { word, score, .. } => {
                let mut placed = pos.clone();
                placed.place(gc, play);
                let n = (word.iter().filter(|&&tile| tile != 0).count()).min(pos.bag_len());
                for (drawn, ways) in draws(n) {
                    let mut next = placed.clone();
                    next.draw(&drawn);
                    next.next_turn();
                    sum += ways as f64 * exhaustive_bag_reference(fixed, known, &next);
                    total += ways;
                }
                score.raw() as f64 - sum / total as f64
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                if pos.a_pass_ends(gc) {
                    return pos.racks_lost(gc);
                }
                let mut next = pos.clone();
                next.pass();
                next.next_turn();
                -exhaustive_bag_reference(fixed, known, &next)
            }
            movegen::Play::Exchange { tiles } => {
                let zeros = if gc.exchanges_are_zeros() {
                    pos.zeros.saturating_add(1)
                } else {
                    0
                };
                let ends = super::scoreless_turns_end(gc, Some(&pos.board), 0, zeros);
                let mut thrown = vec![0u8; gc.alphabet().len() as usize];
                for &tile in tiles.iter() {
                    thrown[tile as usize] += 1;
                }
                for (drawn, ways) in draws(tiles.len()) {
                    let mut next = pos.clone();
                    next.exchange(&drawn, &thrown, zeros);
                    let value = if ends {
                        next.racks_lost(gc)
                    } else {
                        next.next_turn();
                        -exhaustive_bag_reference(fixed, known, &next)
                    };
                    sum += ways as f64 * value;
                    total += ways;
                }
                sum / total as f64
            }
        }
    }

    #[test]
    fn a_woadwage_bag_search_answers_as_an_exhaustive_search_at_every_bag() {
        use crate::movegen::tests::{
            jumbled_woadwage_toy, woadwage_rng, woadwage_toy, woadwage_toy_boards,
            woadwage_toy_config, woadwage_toy_letters,
        };
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut seed = 425u64;
        let mut checked = 0;
        for jumbled in [false, true] {
            let side = 5i8;
            let (mut gc, (kwg, explicit)) = if jumbled {
                (
                    woadwage_toy_config(side).jumbled_woadwage(),
                    jumbled_woadwage_toy(),
                )
            } else {
                (woadwage_toy_config(side), woadwage_toy())
            };
            let game_config::GameConfig::Static(toy) = &mut gc;
            toy.rack_size = (1u8..)
                .find(|&size| {
                    (explicit.iter())
                        .map(|word| word.len())
                        .filter(|&len| len <= size as usize)
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        > 1
                })
                .unwrap();
            toy.exchange_tile_limit = toy.rack_size as i16;
            let rack_size = gc.rack_size() as usize;
            let boards = woadwage_toy_boards(side, &explicit, &mut seed, 1, rack_size);
            let arm_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let mut mg = movegen::KurniaMoveGenerator::new(&gc);
            let mut fixed = Reference {
                gc: &gc,
                kwg: &kwg,
                klv: &klv,
                mg: &mut mg,
                memo: Default::default(),
            };
            let mut known = fash::MyHashMap::default();
            let toy_rack = |seed: &mut u64| {
                let mut rack = (0..rack_size)
                    .map(|_| (woadwage_rng(seed) % (woadwage_toy_letters() as u64 + 1)) as u8)
                    .collect::<Vec<_>>();
                rack.sort_unstable();
                rack
            };
            for bag_size in 1..=rack_size {
                let board = &boards[bag_size % boards.len()];
                let mover_rack = toy_rack(&mut seed);
                let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
                for tile in toy_rack(&mut seed)
                    .into_iter()
                    .chain(toy_rack(&mut seed).into_iter().take(bag_size))
                {
                    unseen_tally[tile as usize] += 1;
                }
                let what = format!(
                    "[{jumbled} {side}] bag {bag_size} {board:?} {mover_rack:?} {unseen_tally:?}"
                );
                let position = bag_position(
                    board,
                    &mover_rack,
                    &unseen_tally,
                    bag_size,
                    equity::Equity::ZERO,
                );
                let cut = (egs.solve_peg(
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                    &super::Limits::NONE,
                    1,
                    &[],
                ))
                .unwrap()
                .unwrap();
                let whole = uncut_peg(&mut egs, position.clone()).unwrap().unwrap();
                assert!(cut.exact && whole.exact, "{what}");
                let progress = super::PegBagProgress::<false>::new(
                    &gc,
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                for (result, every) in [(&cut, false), (&whole, true)] {
                    for super::PegBagMove {
                        play,
                        expected_margin,
                        ..
                    } in &result.moves
                    {
                        let Some(margin) = expected_margin else {
                            assert!(!every, "{what}");
                            continue;
                        };
                        let (mut sum, mut total) = (0.0, 0u64);
                        for (opp_rack, bag, ways) in &progress.splits {
                            let pos = super::InBag {
                                board: board.clone(),
                                racks: [mover_rack.clone(), opp_rack.clone()],
                                bag: bag.clone(),
                                ..Default::default()
                            };
                            sum += *ways as f64
                                * exhaustive_bag_reference_move(&mut fixed, &mut known, &pos, play);
                            total += ways;
                        }
                        let want = sum / total as f64;
                        assert!(
                            (f64::from(margin.raw()) - want).abs() <= 1.0,
                            "{what}: {margin:?} against {want}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    #[inline]
    fn a_woadwage_solve_answers_as_the_reference_does() {
        use crate::movegen::tests::{
            WoadwageToyRules, woadwage_rng, woadwage_toy_boards, woadwage_toy_rack,
            woadwage_toy_rules,
        };
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut seed = 403u64;
        let mut solved = 0usize;
        let mut lines = 0usize;
        for jumbled in [false, true] {
            for side in [5i8, 7] {
                let WoadwageToyRules(gc, kwg, explicit) = woadwage_toy_rules(side, jumbled);
                let arm_tables =
                    std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
                let mut mg = movegen::KurniaMoveGenerator::new(&gc);
                let mut fixed = Reference {
                    gc: &gc,
                    kwg: &kwg,
                    klv: &klv,
                    mg: &mut mg,
                    memo: Default::default(),
                };
                let boards = woadwage_toy_boards(side, &explicit, &mut seed, 2, 5);
                // racks a tile short of the longest word, so that each
                // reference search is a small one
                let most = crate::movegen::tests::woadwage_toy_longest() - 1;
                for board in boards.iter().filter(|board| board.iter().any(|&t| t != 0)) {
                    let racks = [
                        woadwage_toy_rack(&mut seed, most),
                        woadwage_toy_rack(&mut seed, most),
                    ];
                    let mover = (woadwage_rng(&mut seed) % gc.num_players() as u64) as u8;
                    let what = format!("[{jumbled} {side}] {board:?} {racks:?} mover {mover}");
                    let want = reference(&mut fixed, board, &racks, mover as usize, 0, 0, false);
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    egs.init(board, [&racks[0][..], &racks[1][..]]);
                    assert_eq!(
                        egs.solve(mover, &mut None).unwrap(),
                        super::to_equity(want),
                        "{what}"
                    );
                    let mut line = Vec::new();
                    egs.collect_pv(mover, &mut line, &mut None).unwrap();
                    lines += line.len();
                    assert_a_best_line(&mut fixed, board, &racks, mover, &line, &what);
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut lean =
                        EndgameSolver::<kwg::Node24, kwg::Node24, true>::new(&gc, &tabled).unwrap();
                    lean.init(board, [&racks[0][..], &racks[1][..]]);
                    assert_eq!(
                        lean.solve(mover, &mut None).unwrap(),
                        super::to_equity(want),
                        "{what}"
                    );
                    solved += 1;
                }
            }
        }
        assert!(solved > 0, "{solved}");
        assert!(lines > 0, "{lines}");
    }

    #[test]
    #[inline]
    fn a_woadwage_graph_pruned_to_the_words_the_board_can_take_solves_as_the_whole() {
        use crate::movegen::tests::{
            WoadwageToyRules, woadwage_rng, woadwage_toy_boards, woadwage_toy_rack,
            woadwage_toy_rules, woadwage_within_bag,
        };
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut seed = 409u64;
        let mut solved = 0usize;
        for jumbled in [false, true] {
            for side in [5i8, 7] {
                let WoadwageToyRules(gc, whole, explicit) = woadwage_toy_rules(side, jumbled);
                let boards = woadwage_toy_boards(side, &explicit, &mut seed, 10, 5);
                for board in (boards.iter()).filter(|board| {
                    board.iter().any(|&t| t != 0) && woadwage_within_bag(&gc, board)
                }) {
                    let mut kept = Vec::<Vec<u8>>::new();
                    movegen::KurniaMoveGenerator::new(&gc)
                        .gen_remaining_words(
                            &movegen::BoardSnapshot::new(
                                board,
                                &gc,
                                &crate::movegen::Vocab::bare(&whole).with_tables(None),
                                &klv,
                            ),
                            |word: &[u8]| kept.push(word.to_vec()),
                        )
                        .unwrap();
                    let pruned = std::sync::Arc::new(if jumbled {
                        crate::jumbled_woadwage::tests::kad_for(&kept)
                    } else {
                        kwg::kbwg_from_bytes_alloc(
                            build::build(
                                build::BuildContent::Gaddawg,
                                build::BuildLayout::Wolges,
                                build::BuildOrder::Sorted,
                                &(kept.iter())
                                    .map(|word| bites::Bites::from(&word[..]))
                                    .collect::<Vec<_>>(),
                            )
                            .unwrap()
                            .to_vec(),
                            false,
                        )
                        .unwrap()
                    });
                    let racks = [
                        woadwage_toy_rack(&mut seed, crate::movegen::tests::woadwage_toy_longest()),
                        woadwage_toy_rack(&mut seed, crate::movegen::tests::woadwage_toy_longest()),
                    ];
                    let with_racks = (board.iter().copied())
                        .chain(
                            (racks.iter().flatten())
                                .map(|&tile| if tile == 0 { 0x80 } else { tile }),
                        )
                        .collect::<Vec<_>>();
                    if !woadwage_within_bag(&gc, &with_racks) {
                        continue;
                    }
                    let mover = (woadwage_rng(&mut seed) % gc.num_players() as u64) as u8;
                    let solve = |kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>| {
                        let arm_tables = std::sync::Arc::new(
                            anagrams::ArmTables::build(kwg, &gc, false).unwrap(),
                        );
                        let vocab = crate::movegen::Vocab::bare(kwg);
                        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                        let mut egs =
                            EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                        egs.init(board, [&racks[0][..], &racks[1][..]]);
                        egs.solve(mover, &mut None).unwrap()
                    };
                    assert_eq!(
                        solve(&pruned),
                        solve(&whole),
                        "[{jumbled} {side}] {board:?} {racks:?} mover {mover}"
                    );
                    solved += 1;
                }
            }
        }
        assert!(solved > 0, "{solved}");
    }

    #[test]
    #[inline]
    fn a_solve_in_steps_skipping_by_plays_out_ends_as_one_unbroken_solve() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let mut fixed = Reference {
            gc: &gc,
            kwg: &kwg,
            klv: &klv,
            mg: &mut mg,
            memo: Default::default(),
        };
        let (mut resumed, mut skipped, mut stepped, mut same_line) = (0u64, 0u64, 0usize, 0usize);
        for (name, pos) in named_positions(&["rand#0", "rand#7"]) {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            for mover in 0..2u8 {
                let what = format!("[{name}] mover {mover}");
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut whole =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                whole.init(&pos.board, racks);
                let want = whole.solve(mover, &mut None).unwrap();
                let mut want_line = Vec::new();
                whole.collect_pv(mover, &mut want_line, &mut None).unwrap();
                let mut table = None;
                let mut finished = None;
                for step in 0.. {
                    assert!(step < 100_000, "{what}: no end");
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut solver =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    if let Some(table) = table.take() {
                        assert!(solver.give_table(table).is_ok());
                    }
                    solver.init(&pos.board, racks);
                    let limits = super::Limits {
                        states: Some(solver.work_buffer.table.held + 7),
                        time: None,
                        memory: None,
                        clock: None,
                        stop: None,
                    };
                    let solved = match finished {
                        Some(finished) => {
                            solver.solve_within_after(mover, &limits, finished, &mut None)
                        }
                        None => solver.solve_within(mover, &limits, &mut None),
                    }
                    .unwrap();
                    resumed += solver.work_buffer.resumed;
                    skipped += solver.work_buffer.out_skips;
                    let mut line = Vec::new();
                    solver.collect_pv(mover, &mut line, &mut None).unwrap();
                    table = Some(solver.take_table());
                    finished = Some((solved.depth, solved.value.unwrap()));
                    stepped += 1;
                    if solved.exact {
                        assert_eq!(solved.value.unwrap(), want, "{what}");
                        assert_eq!(line.first().map(|ply| ply.0), Some(want), "{what}");
                        assert_a_best_line(&mut fixed, &pos.board, &pos.racks, mover, &line, &what);
                        same_line += usize::from(line == want_line);
                        break;
                    }
                }
            }
        }
        println!(
            "{stepped} steps, {resumed} passes resumed, {skipped} moves skipped, {same_line} lines as the whole solve's"
        );
        assert!(resumed > 0);
        assert!(skipped > 0);
    }

    #[test]
    #[inline]
    fn a_timed_solve_on_a_slow_clock_looks_at_every_node() {
        // a clock moving twice LOOK_EVERY at each read: each look finds more
        // than LOOK_EVERY gone, so the looks come twice as often each time,
        // and the next step's solver, given the table, looks from its first
        // node on and stops a few nodes in, past its limit of sixteen
        // LOOK_EVERY (a look every LIMIT_CADENCE nodes would search 64 first)
        static READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fn slow() -> std::time::Duration {
            let reads = READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            super::LOOK_EVERY * 2 * reads as u32
        }
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let limits = super::Limits {
            time: Some(super::LOOK_EVERY * 16),
            clock: Some(slow),
            states: None,
            memory: None,
            stop: None,
        };
        let mut stopped = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                let mut table = None;
                for step in 0..2 {
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut solver =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    if let Some(table) = table.take() {
                        assert!(solver.give_table(table).is_ok());
                    }
                    solver.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                    let solved = solver.solve_within(mover, &limits, &mut None).unwrap();
                    if step == 1 && !solved.exact {
                        let nodes = solver.work_buffer.nodes;
                        assert!(nodes <= 16, "[{name}] mover {mover}: {nodes} nodes");
                        stopped += 1;
                    }
                    table = Some(solver.take_table());
                }
            }
        }
        assert!(stopped > 0);
    }

    #[test]
    #[inline]
    fn a_lean_solver_in_u32_solves_as_the_default_one() {
        // the wasm's solver, generating by its move generator (in u32, never
        // jumping, each side its own copy), values every position as the
        // default one does
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut wide = EndgameSolver::<kwg::Node24, kwg::Node24, true>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut narrow =
            EndgameSolver::<kwg::Node24, kwg::Node24, true, u32, false, false>::with_generator(
                &gc,
                &tabled,
                kwg.run_letters(),
                movegen::KurniaMoveGenerator::try_new(&gc).unwrap(),
            )
            .unwrap();
        let mut solved = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                wide.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                narrow.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                assert_eq!(
                    narrow.solve(mover, &mut None).unwrap(),
                    wide.solve(mover, &mut None).unwrap(),
                    "[{name}] mover {mover}"
                );
                solved += 1;
            }
        }
        assert!(solved > 0);
    }

    #[test]
    fn selected_first_moves_keep_their_own_table_answer() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut state = crate::game_state::GameState::new(&gc);
        state.bag.set_from_iter([]);
        state.players[0].rack.extend([1, 2]); // AB
        state.players[1].rack.push(8); // H
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let make = || {
            let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            solver.init(
                &state.board_tiles,
                [&state.players[0].rack, &state.players[1].rack],
            );
            solver
        };
        let mut full = make();
        let best = full.solve(0, &mut None).unwrap();
        let first = full
            .value_first_moves(0, &super::Limits::NONE, &mut None, &[])
            .unwrap();
        let pass = first
            .iter()
            .find(|p| matches!(&p.play, movegen::Play::Exchange { tiles } if tiles.is_empty()))
            .unwrap();
        assert!(pass.value.unwrap() < best);
        let root = super::RootMoves::checked(
            &movegen::BoardSnapshot::new(
                &state.board_tiles,
                &gc,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &state,
            vec![pass.play.clone()],
            &mut crate::play_scorer::PlayScorer::new(),
        )
        .unwrap();
        let mut root = Some(root);
        let mut restricted = make();
        assert!(restricted.give_table(full.take_table()).is_ok());
        assert_eq!(restricted.solve(0, &mut root).unwrap(), pass.value.unwrap());
        let mut line = Vec::new();
        restricted.collect_pv(0, &mut line, &mut root).unwrap();
        assert!(line.first().is_some_and(|(_, play)| play == &pass.play));
        let selected = restricted
            .value_first_moves(0, &super::Limits::NONE, &mut root, &[])
            .unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].value, pass.value);
        assert!(full.give_table(restricted.take_table()).is_ok());
        assert_eq!(full.solve(0, &mut None).unwrap(), best);
    }

    #[test]
    fn a_move_searched_first_is_valued_as_a_solve_of_it_alone() {
        // a solve with a move searched first finds the value and the best line
        // a plain solve finds, and the move's value exact, as a solve kept to
        // it (RootMoves) finds it: every first move, the pass too, cold and on
        // a table warm from the solves before it; a play challenged off, as a
        // solve of the other to move after it finds it
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let mut scorer = crate::play_scorer::PlayScorer::new();
        let mut checked = 0usize;
        for (name, pos) in all_positions()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| [15, 95, 195].contains(i))
            .map(|(_, named)| named)
        {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            let make = |passes, zeros| {
                let mut solver =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                solver.init_after_scoreless_turns(&pos.board, racks, passes, zeros);
                solver
            };
            let mut state = crate::game_state::GameState::new(&gc);
            state.bag.set_from_iter([]);
            state.board_tiles.copy_from_slice(&pos.board);
            state.players[0].rack.extend_from_slice(&pos.racks[0]);
            state.players[1].rack.extend_from_slice(&pos.racks[1]);
            for mover in 0..2u8 {
                state.turn = mover;
                let snapshot =
                    movegen::BoardSnapshot::new(&state.board_tiles, &gc, &vocab_view, &klv);
                let mut plain = make(0, 0);
                let best = plain.solve(mover, &mut None).unwrap();
                let plays = plain.root_plays(mover, &mut None).unwrap().unwrap();
                let alone = (plays.iter())
                    .map(|play| {
                        let root = super::RootMoves::checked(
                            &snapshot,
                            &state,
                            vec![play.clone()],
                            &mut scorer,
                        );
                        make(0, 0).solve(mover, &mut Some(root.unwrap())).unwrap()
                    })
                    .collect::<Vec<_>>();
                let mut warm = make(0, 0);
                for (play, &its) in plays.iter().zip(&alone) {
                    let mut cold = make(0, 0);
                    for solver in [&mut cold, &mut warm] {
                        let (solved, first) = solver
                            .solve_within_first(
                                mover,
                                &super::Limits::NONE,
                                &mut None,
                                (play, false),
                            )
                            .unwrap();
                        assert!(solved.exact, "[{name}] mover {mover}");
                        assert_eq!(solved.value, Some(best), "[{name}] mover {mover}");
                        assert!(first.exact, "[{name}] mover {mover}");
                        assert_eq!(first.value, Some(its), "[{name}] mover {mover}");
                        // the line starts with a move worth the best
                        let mut line = Vec::new();
                        solver.collect_pv(mover, &mut line, &mut None).unwrap();
                        let (value, start) = line.first().unwrap();
                        assert_eq!(*value, best, "[{name}] mover {mover}");
                        let at = plays.iter().position(|play| play == start).unwrap();
                        assert_eq!(alone[at], best, "[{name}] mover {mover}");
                    }
                    checked += 1;
                }
                let after = make(0, 1).solve(mover ^ 1, &mut None).unwrap();
                let (_, off) = make(0, 0)
                    .solve_within_first(mover, &super::Limits::NONE, &mut None, (&plays[0], true))
                    .unwrap();
                assert!(off.exact, "[{name}] mover {mover}");
                assert_eq!(off.value, Some(-after), "[{name}] mover {mover}");
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn root_plays_are_the_first_moves() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut state = crate::game_state::GameState::new(&gc);
        state.bag.set_from_iter([]);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        state.players[0].rack.extend([1, 2]); // AB
        state.players[1].rack.push(8); // H
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        solver.init(
            &state.board_tiles,
            [&state.players[0].rack, &state.players[1].rack],
        );
        let first = (solver
            .value_first_moves(0, &super::Limits::NONE, &mut None, &[])
            .unwrap())
        .into_iter()
        .map(|first| first.play)
        .collect::<Vec<_>>();
        let plays = solver.root_plays(0, &mut None).unwrap().unwrap();
        assert!(
            matches!(plays.last(), Some(movegen::Play::Exchange { tiles }) if tiles.is_empty())
        );
        assert!(plays.len() >= 2 && plays.len() == first.len());
        assert!(plays.iter().all(|play| first.contains(play)));
        let root = super::RootMoves::checked(
            &movegen::BoardSnapshot::new(
                &state.board_tiles,
                &gc,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &state,
            vec![plays[0].clone()],
            &mut crate::play_scorer::PlayScorer::new(),
        )
        .unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut restricted = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        restricted.init(
            &state.board_tiles,
            [&state.players[0].rack, &state.players[1].rack],
        );
        let mut root = Some(root);
        assert!(restricted.root_plays(0, &mut root).unwrap().unwrap() == plays[..1]);
    }

    #[test]
    fn steered_first_moves_are_the_root_moves_still_running() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut state = crate::game_state::GameState::new(&gc);
        state.bag.set_from_iter([]);
        state.players[0].rack.extend([1, 2]); // AB
        state.players[1].rack.push(8); // H
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let make = || {
            let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            solver.init(
                &state.board_tiles,
                [&state.players[0].rack, &state.players[1].rack],
            );
            solver
        };
        let mut solver = make();
        let plays = solver.root_plays(0, &mut None).unwrap().unwrap();
        assert!(plays.len() >= 3);
        let mut steering = super::RootSteering::new(plays.clone());
        let mut given = None;
        assert!(
            steering
                .roots(&mut given)
                .is_some_and(|roots| roots.is_none())
        );
        let other = movegen::Play::Exchange {
            tiles: [1][..].into(),
        };
        assert!(matches!(
            steering.change(&other, super::PegBagChange::Add).unwrap(),
            (super::PegBagStanding::Absent, false)
        ));
        assert!(matches!(
            steering
                .change(&plays[0], super::PegBagChange::Pause)
                .unwrap(),
            (super::PegBagStanding::Running, true)
        ));
        assert!(matches!(
            steering
                .change(&plays[1], super::PegBagChange::Remove)
                .unwrap(),
            (super::PegBagStanding::Running, true)
        ));
        assert!(matches!(
            steering
                .change(&plays[0], super::PegBagChange::Add)
                .unwrap(),
            (super::PegBagStanding::Paused, false)
        ));
        assert!(matches!(
            steering.standing(&plays[1]),
            super::PegBagStanding::Absent
        ));
        let view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let snapshot = movegen::BoardSnapshot::new(&state.board_tiles, &gc, &view, &klv);
        let mut checked = Some(
            super::RootMoves::checked(
                &snapshot,
                &state,
                plays[2..].to_vec(),
                &mut crate::play_scorer::PlayScorer::new(),
            )
            .unwrap(),
        );
        let roots = steering.roots(&mut given).unwrap();
        let mut steered = make();
        assert_eq!(
            steered.solve(0, &mut *roots).unwrap(),
            make().solve(0, &mut checked).unwrap()
        );
        assert!(steered.root_plays(0, roots).unwrap().unwrap() == plays[2..]);
        for play in &plays[2..] {
            steering.change(play, super::PegBagChange::Pause).unwrap();
        }
        assert!(steering.roots(&mut given).is_none());
        for play in &plays {
            steering.change(play, super::PegBagChange::Resume).unwrap();
            steering.change(play, super::PegBagChange::Add).unwrap();
        }
        assert!(
            steering
                .roots(&mut given)
                .is_some_and(|roots| roots.is_none())
        );
    }

    fn first_rows(rows: &[(u8, Option<i32>, bool)]) -> Vec<super::FirstMove> {
        (rows.iter())
            .map(|&(tile, value, exact)| super::FirstMove {
                play: movegen::Play::Exchange {
                    tiles: [tile][..].into(),
                },
                value: value.map(equity::Equity::new),
                exact,
            })
            .collect()
    }

    fn first_tiles(first: &super::FirstMoves) -> Vec<(u8, i32, bool)> {
        (first.rows.iter())
            .map(|row| match &row.play {
                movegen::Play::Exchange { tiles } => {
                    (tiles[0], row.value.unwrap().raw(), row.exact)
                }
                movegen::Play::Place { .. } => unreachable!(),
            })
            .collect()
    }

    #[test]
    fn first_moves_list_the_paused_last_and_the_absent_not() {
        let plays = first_rows(&[(1, None, false), (2, None, false), (3, None, false)])
            .into_iter()
            .map(|row| row.play)
            .collect::<Vec<_>>();
        let mut steering = super::RootSteering::new(plays.clone());
        let mut first = super::FirstMoves::default();
        let valued = first_rows(&[(1, Some(5), true), (2, Some(3), true), (3, None, false)]);
        first.replace(valued, Some(&steering)).unwrap();
        assert_eq!(first_tiles(&first), [(1, 5, true), (2, 3, true)]);
        steering
            .change(&plays[0], super::PegBagChange::Pause)
            .unwrap();
        first.keep_paused(Some(&steering));
        assert_eq!(first_tiles(&first), [(1, 5, true)]);
        steering
            .change(&plays[2], super::PegBagChange::Remove)
            .unwrap();
        let valued = first_rows(&[(3, Some(9), true), (2, Some(4), false)]);
        first.replace(valued, Some(&steering)).unwrap();
        assert_eq!(first_tiles(&first), [(2, 4, false), (1, 5, true)]);
        first
            .replace(first_rows(&[(2, Some(1), true)]), None)
            .unwrap();
        assert_eq!(first_tiles(&first), [(2, 1, true)]);
    }

    #[test]
    fn merged_first_moves_keep_an_exact_value_over_a_partial_one() {
        let mut first = super::FirstMoves::default();
        let valued = first_rows(&[(1, Some(5), true), (2, Some(3), false), (3, None, false)]);
        first.merge(valued, None).unwrap();
        assert_eq!(first_tiles(&first), [(1, 5, true), (2, 3, false)]);
        let valued = first_rows(&[(1, Some(7), false), (2, Some(8), false), (4, Some(3), true)]);
        first.merge(valued, None).unwrap();
        assert_eq!(
            first_tiles(&first),
            [(2, 8, false), (1, 5, true), (4, 3, true)]
        );
        let valued = first_rows(&[(1, Some(2), true), (3, Some(9), false)]);
        first.merge(valued, None).unwrap();
        assert_eq!(
            first_tiles(&first),
            [(3, 9, false), (2, 8, false), (4, 3, true), (1, 2, true)]
        );
    }

    #[test]
    fn selected_first_moves_take_a_play_named_twice_once() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut state = crate::game_state::GameState::new(&gc);
        state.bag.set_from_iter([]);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        state.players[0].rack.extend([1, 2]); // AB
        state.players[1].rack.push(8); // H
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        solver.init(
            &state.board_tiles,
            [&state.players[0].rack, &state.players[1].rack],
        );
        let plays = (solver
            .value_first_moves(0, &super::Limits::NONE, &mut None, &[])
            .unwrap())
        .into_iter()
        .map(|first| first.play)
        .collect::<Vec<_>>();
        assert!(plays.len() >= 2);
        let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
        let snapshot = movegen::BoardSnapshot::new(&state.board_tiles, &gc, &vocab_view, &klv);
        let mut scorer = crate::play_scorer::PlayScorer::new();
        let once = super::RootMoves::checked(&snapshot, &state, plays.clone(), &mut scorer);
        let once = once.unwrap();
        for play in &plays {
            let mut named = plays.clone();
            named.push(play.clone());
            let twice = super::RootMoves::checked(&snapshot, &state, named, &mut scorer);
            let twice = twice.unwrap();
            assert!(twice.plays == once.plays);
            assert_eq!(twice.key, once.key);
        }
    }

    #[test]
    #[inline]
    fn order_first_agrees_with_order() {
        // order_first picks the move order sorts first, ties included, and
        // gives it index 0
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut firsts = 0usize;
        let mut tied = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                egs.reset_position();
                egs.generate(0, mover, false).unwrap();
                let mut keys = egs.work_buffer.orders[0].clone();
                super::order_first(&mut egs.work_buffer.lists[0], &mut keys);
                let Some(&key) = keys.first() else {
                    continue;
                };
                let first = egs.work_buffer.lists[0][ordered_play_index(key)]
                    .play
                    .clone();
                assert_eq!(
                    egs.work_buffer.lists[0][ordered_play_index(key)].index,
                    0,
                    "[{name}] the first move's index"
                );
                if keys.iter().filter(|&&k| k >> 32 == key >> 32).count() > 1 {
                    tied += 1;
                }
                order_ply(&mut egs, 0, super::NO_PLAY);
                let whole = egs.work_buffer.orders[0][0];
                assert!(
                    first == egs.work_buffer.lists[0][ordered_play_index(whole)].play,
                    "[{name}] order_first's first is order's first"
                );
                firsts += 1;
            }
        }
        println!("order_first: {firsts} lists, {tied} tied at the top");
        assert!(firsts > 0);
    }

    #[test]
    #[inline]
    fn the_order_ignores_generation_order() {
        // the list reversed, or rotated, sorts the same: by valuation, ties by
        // play, each index its place; a table move goes first and the rest
        // keep their order
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut ties = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                egs.reset_position();
                egs.generate(0, mover, false).unwrap();
                order_ply(&mut egs, 0, super::NO_PLAY);
                let list = std::mem::take(&mut egs.work_buffer.lists[0]);
                let ordered = std::mem::take(&mut egs.work_buffer.orders[0]);
                let moves = ordered
                    .iter()
                    .map(|&key| &list[ordered_play_index(key)])
                    .collect::<Vec<_>>();
                for (i, candidate) in moves.iter().enumerate() {
                    assert_eq!(
                        candidate.index as usize, i,
                        "[{name}] an index is its place"
                    );
                }
                for pair in moves.windows(2) {
                    let by_valuation = pair[1].valuation.cmp(&pair[0].valuation);
                    if by_valuation.is_eq() {
                        ties += 1;
                        assert!(
                            movegen::cmp_play(&pair[0].play, &pair[1].play).is_lt(),
                            "[{name}] ties in play order"
                        );
                    } else {
                        assert!(by_valuation.is_lt(), "[{name}] the best valuation first");
                    }
                }
                for turn in [0, list.len() / 3] {
                    let mut again = list
                        .iter()
                        .rev()
                        .map(|candidate| super::Candidate {
                            play: candidate.play.clone(),
                            uses: candidate.uses,
                            index: super::NO_PLAY,
                            valuation: candidate.valuation,
                            plays_out: candidate.plays_out,
                            placed: candidate.placed,
                        })
                        .collect::<Vec<_>>();
                    again.rotate_left(turn);
                    let mut keys = again
                        .iter()
                        .enumerate()
                        .map(|(found, candidate)| {
                            let movegen::Play::Place {
                                down, lane, idx, ..
                            } = candidate.play
                            else {
                                unreachable!("a candidate places tiles");
                            };
                            super::order_key(
                                candidate.valuation.raw(),
                                down,
                                lane,
                                idx,
                                u32::try_from(found).unwrap(),
                            )
                        })
                        .collect::<Vec<_>>();
                    super::order(&mut again, &mut keys, 0, super::NO_PLAY);
                    assert!(
                        keys.iter()
                            .map(|&key| &again[ordered_play_index(key)])
                            .zip(&moves)
                            .all(|(a, b)| a.play == b.play && a.index == b.index),
                        "[{name}] the same order however generated"
                    );
                }
                if moves.len() >= 2 {
                    let table_play = (moves.len() / 2) as u16;
                    egs.generate(0, mover, false).unwrap();
                    order_ply(&mut egs, 0, table_play);
                    let again = &egs.work_buffer.lists[0];
                    let first = egs.work_buffer.orders[0]
                        .iter()
                        .map(|&key| &again[ordered_play_index(key)])
                        .collect::<Vec<_>>();
                    assert!(
                        first[0].play == moves[table_play as usize].play,
                        "[{name}] the table's move first"
                    );
                    assert!(
                        first[1..].iter().map(|c| &c.play).eq(moves
                            .iter()
                            .filter(|c| c.index != table_play)
                            .map(|c| &c.play)),
                        "[{name}] the rest in order"
                    );
                }
            }
        }
        assert!(ties > 0, "no position had a tie");
    }

    #[test]
    #[inline]
    fn reused_lists_equal_a_full_generation_along_random_lines() {
        // over random play from each position, every reused list (a reuse of a
        // reuse too) matches generating from scratch, order included, on both
        // arms
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        // deep enough for most lines to keep rack places to their end
        const DEPTH: usize = 12;
        let mut seed = 0u64;
        let mut checked = 0usize;
        let mut chained = 0usize;
        let in_order = |solver: &EndgameSolver<kwg::Node24, kwg::Node24>, ply: usize| {
            solver.work_buffer.orders[ply]
                .iter()
                .map(|&key| &solver.work_buffer.lists[ply][ordered_play_index(key)])
                .map(|c| (c.play.clone(), c.index, c.valuation, c.plays_out))
                .collect::<Vec<_>>()
        };
        for (lean, arm_tables) in &both_arms(&kwg, &gc) {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
            let mut afresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            for (name, pos) in all_positions() {
                for mover in 0..2u8 {
                    for _ in 0..16 {
                        egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                        egs.reset_position();
                        let mut line = Vec::new();
                        let mut made = [false; DEPTH];
                        let mut player = mover;
                        let mut passes = 0;
                        for ply in 0..DEPTH {
                            let depth = DEPTH - ply;
                            egs.generate(ply, player, depth >= 3).unwrap();
                            order_ply(&mut egs, ply, super::NO_PLAY);
                            if ply >= 2 && egs.work_buffer.keeps[ply - 2] {
                                afresh.init(
                                    &egs.work_buffer.board_tiles,
                                    [&egs.work_buffer.racks[0][..], &egs.work_buffer.racks[1][..]],
                                );
                                afresh.reset_position();
                                afresh.generate(0, player, false).unwrap();
                                order_ply(&mut afresh, 0, super::NO_PLAY);
                                assert!(
                                    in_order(&egs, ply) == in_order(&afresh, 0),
                                    "[{name}] lean={lean} the moves made at ply {ply}"
                                );
                                made[ply] = true;
                                checked += 1;
                                chained += usize::from(made[ply - 2]);
                            }
                            // a random move or pass, lanes and rack places set
                            // as the search sets them
                            let moves = egs.work_buffer.lists[ply].len();
                            let pick = (splitmix64(&mut seed) % (moves as u64 + 1)) as usize;
                            let play = (pick < moves)
                                .then(|| egs.work_buffer.lists[ply][pick].play.clone());
                            if depth >= 2 {
                                egs.work_buffer.zones[ply] =
                                    play.as_ref().map_or((0, 0), |play| egs.zone_lanes(play));
                                egs.work_buffer.spent[ply] = match &play {
                                    Some(movegen::Play::Place { word, .. }) => super::rack_places(
                                        &egs.work_buffer.racks[player as usize],
                                        word,
                                        true,
                                    ),
                                    _ => 0,
                                };
                            }
                            if let Some(play) = &play {
                                egs.place(player, play);
                                passes = 0;
                            } else {
                                passes += 1;
                            }
                            line.push((player, play));
                            // a play out or a second pass ends the line
                            if egs.work_buffer.racks[player as usize].is_empty() || passes == 2 {
                                break;
                            }
                            player ^= 1;
                        }
                        for (player, play) in line.iter().rev() {
                            if let Some(play) = play {
                                egs.unplace(*player, play);
                            }
                        }
                    }
                }
            }
        }
        println!("along random lines: {checked} reused lists, {chained} reused from a reused one");
        assert!(checked > 0 && chained > 0);
    }

    #[test]
    #[inline]
    fn every_table_copies_the_same_lanes() {
        // no table read beside the word graph turns the lane copy off: with
        // the anagrams, the rack lengths, or neither, each with and without
        // the run letters, after each move and reply (a pass among them) a
        // lane the reply leaves alone is copied when an earlier reply to the
        // same list walked it, as many lanes as the moves' zones alone say,
        // the same count under every table, each list equal to a full
        // generation; and full solves copy lanes under every table, valuing
        // every position the same
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let [(_, with_tables), (_, lean)] = both_arms(&kwg, &gc);
        let neither = std::sync::Arc::new(anagrams::ArmTables::None);
        assert!(with_tables.anagrams().is_some() && lean.rack_lengths().is_some());
        let spent_by = |solver: &EndgameSolver<kwg::Node24, kwg::Node24>,
                        mover: u8,
                        play: &Option<movegen::Play>| match play {
            Some(movegen::Play::Place { word, .. }) => {
                super::rack_places(&solver.work_buffer.racks[mover as usize], word, true)
            }
            _ => 0,
        };
        let in_order = |solver: &EndgameSolver<kwg::Node24, kwg::Node24>, ply: usize| {
            solver.work_buffer.orders[ply]
                .iter()
                .map(|&key| &solver.work_buffer.lists[ply][ordered_play_index(key)])
                .map(|c| (c.play.clone(), c.index, c.valuation, c.plays_out))
                .collect::<Vec<_>>()
        };
        // each table and letters setting: the lanes copied along the lines
        // below, those copied by full solves, and the values solved
        let mut runs = Vec::new();
        for (tables, arm_tables) in [
            ("anagrams", &with_tables),
            ("rack lengths", &lean),
            ("neither", &neither),
        ] {
            for letters in [true, false] {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
                let new_solver = || {
                    let mut solver =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    if !letters {
                        solver.work_buffer.run_letter_bits = None;
                    }
                    solver
                };
                let mut egs = new_solver();
                // every table walks by the run letters, the rack lengths' own
                // among them
                assert_eq!(egs.work_buffer.run_letter_bits.is_some(), letters);
                let mut afresh = new_solver();
                let mut expected = 0usize;
                let positions = named_positions(&["rand#0"]);
                for (name, pos) in &positions {
                    for mover in 0..2u8 {
                        egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                        egs.reset_position();
                        egs.generate(0, mover, true).unwrap();
                        let moves = egs.work_buffer.lists[0].len();
                        for i in 0..=moves {
                            let first =
                                (i < moves).then(|| egs.work_buffer.lists[0][i].play.clone());
                            egs.work_buffer.zones[0] =
                                first.as_ref().map_or((0, 0), |play| egs.zone_lanes(play));
                            egs.work_buffer.spent[0] = spent_by(&egs, mover, &first);
                            if let Some(play) = &first {
                                egs.place(mover, play);
                            }
                            egs.generate(1, mover ^ 1, true).unwrap();
                            let replies = egs.work_buffer.lists[1].len();
                            // a lane only the move changed is walked by the
                            // first reply that leaves it alone, then copied by
                            // each later one that does
                            let (rows, cols) = egs.work_buffer.zones[0];
                            let (mut walked_rows, mut walked_cols) = (0u128, 0u128);
                            for j in 0..=replies {
                                let reply =
                                    (j < replies).then(|| egs.work_buffer.lists[1][j].play.clone());
                                egs.work_buffer.zones[1] =
                                    reply.as_ref().map_or((0, 0), |play| egs.zone_lanes(play));
                                egs.work_buffer.spent[1] = spent_by(&egs, mover ^ 1, &reply);
                                if let Some(play) = &reply {
                                    egs.place(mover ^ 1, play);
                                }
                                let (replied_rows, replied_cols) = egs.work_buffer.zones[1];
                                let (only_rows, only_cols) =
                                    (rows & !replied_rows, cols & !replied_cols);
                                expected += ((only_rows & walked_rows).count_ones()
                                    + (only_cols & walked_cols).count_ones())
                                    as usize;
                                walked_rows |= only_rows;
                                walked_cols |= only_cols;
                                egs.generate(2, mover, false).unwrap();
                                order_ply(&mut egs, 2, super::NO_PLAY);
                                afresh.init(
                                    &egs.work_buffer.board_tiles,
                                    [&egs.work_buffer.racks[0][..], &egs.work_buffer.racks[1][..]],
                                );
                                afresh.reset_position();
                                afresh.generate(0, mover, false).unwrap();
                                order_ply(&mut afresh, 0, super::NO_PLAY);
                                assert!(
                                    in_order(&egs, 2) == in_order(&afresh, 0),
                                    "[{name}] {tables} letters={letters} the moves made from two \
                                     plies up"
                                );
                                if let Some(play) = &reply {
                                    egs.unplace(mover ^ 1, play);
                                }
                            }
                            if let Some(play) = &first {
                                egs.unplace(mover, play);
                            }
                        }
                    }
                }
                assert_eq!(
                    egs.work_buffer.copied, expected,
                    "{tables} letters={letters}: the lanes copied along the lines"
                );
                // full solves, the search choosing which lists keep rack
                // places
                let mut solver = new_solver();
                let values = positions
                    .iter()
                    .map(|(_, pos)| {
                        solver.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                        solver.solve(0, &mut None).unwrap()
                    })
                    .collect::<Vec<_>>();
                runs.push((tables, letters, expected, solver.work_buffer.copied, values));
            }
        }
        // both letters settings were tried
        assert!(runs.iter().any(|run| run.1) && runs.iter().any(|run| !run.1));
        for (tables, letters, along_lines, in_solves, values) in &runs {
            println!(
                "{tables} letters={letters}: {along_lines} lanes copied along the lines, \
                 {in_solves} in full solves"
            );
            assert!(
                *along_lines > 0,
                "{tables} letters={letters}: no lane copied"
            );
            assert_eq!(
                *along_lines, runs[0].2,
                "{tables} letters={letters}: the lanes copied"
            );
            assert!(
                *in_solves > 0,
                "{tables} letters={letters}: no lane copied in full solves"
            );
            assert!(
                *values == runs[0].4,
                "{tables} letters={letters}: the values solved"
            );
        }
    }

    #[test]
    #[inline]
    fn one_tile_bound_equals_a_full_generation() {
        // after each move that brings its player to a last tile,
        // one_tile_bound is the better of both passing and a full generation's
        // best play out, on both arms; for some the best is on the zone's
        // lanes
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let mut checked = 0usize;
        let mut zoned = 0usize;
        for (lean, arm_tables) in &both_arms(&kwg, &gc) {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
            let mut afresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            for (name, pos) in all_positions() {
                for mover in 0..2u8 {
                    egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                    egs.reset_position();
                    egs.generate(0, mover, false).unwrap();
                    let rack_len = egs.work_buffer.racks[mover as usize].len();
                    for i in 0..egs.work_buffer.lists[0].len() {
                        let play = egs.work_buffer.lists[0][i].play.clone();
                        let movegen::Play::Place { word, .. } = &play else {
                            continue;
                        };
                        if word.iter().filter(|&&t| t != 0).count() + 1 != rack_len {
                            continue;
                        }
                        egs.work_buffer.zones[0] = egs.zone_lanes(&play);
                        egs.place(mover, &play);
                        let bound = egs
                            .one_tile_bound(0, mover, equity::Equity::INFINITY)
                            .unwrap();
                        afresh.init(
                            &egs.work_buffer.board_tiles,
                            [&egs.work_buffer.racks[0][..], &egs.work_buffer.racks[1][..]],
                        );
                        afresh.reset_position();
                        afresh.generate(0, mover, false).unwrap();
                        let mut whole = afresh.both_pass_value(mover);
                        for candidate in &afresh.work_buffer.lists[0] {
                            assert!(candidate.plays_out, "[{name}] a single plays out");
                            whole = whole.max(candidate.valuation);
                        }
                        assert_eq!(
                            bound, whole,
                            "[{name}] lean={lean} the bound after move {i}"
                        );
                        let unreached = egs
                            .one_tile_bound(0, mover, equity::Equity::NEG_INFINITY)
                            .unwrap();
                        zoned += usize::from(unreached < whole);
                        checked += 1;
                        egs.unplace(mover, &play);
                    }
                }
            }
        }
        println!("one tile left: {checked} bounds, {zoned} with the best on the zone's lanes");
        assert!(checked > 0 && zoned > 0);
    }

    #[test]
    fn two_tiles_bound_equals_full_pass_lines() {
        fn through_passes(
            solver: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
            mover: u8,
        ) -> equity::Equity {
            use super::Scoreless;

            let mut best = solver.both_pass_value(mover);
            if solver.pass_ends_the_line(Scoreless::Counted {
                passes: 0,
                zeros: 0,
            }) {
                return best;
            }
            solver.generate(0, mover, false).unwrap();
            let moves = solver.work_buffer.lists[0]
                .iter()
                .map(|c| (c.play.clone(), c.valuation, c.plays_out))
                .collect::<Vec<_>>();
            for (play, value, out) in moves {
                let line = if out {
                    value
                } else {
                    solver.place(mover, &play);
                    let line = value + through_passes(solver, mover);
                    solver.unplace(mover, &play);
                    line
                };
                best = best.max(line);
            }
            best
        }

        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let mut checked = 0;
        for (lean, tables) in &both_arms(&kwg, &gc) {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(tables)));
            let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(tables)));
            let mut afresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            for (name, pos) in all_positions() {
                for mover in 0..gc.num_players() {
                    solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
                    solver.reset_position();
                    solver.generate(0, mover, false).unwrap();
                    for found in 0..solver.work_buffer.lists[0].len() {
                        let placement = &solver.work_buffer.lists[0][found];
                        if usize::from(placement.placed) + 2 != pos.racks[usize::from(mover)].len()
                        {
                            continue;
                        }
                        let play = placement.play.clone();
                        solver.work_buffer.zones[0] = solver.zone_lanes(&play);
                        solver.place(mover, &play);
                        afresh.init(
                            &solver.work_buffer.board_tiles,
                            [&solver.work_buffer.racks[0], &solver.work_buffer.racks[1]],
                        );
                        afresh.reset_position();
                        let want = through_passes(&mut afresh, mover);
                        let got = solver.two_tiles_bound(0, mover, i64::MAX).unwrap();
                        assert_eq!(
                            got,
                            Some(i64::from(want.raw())),
                            "{name}, lean={lean}, move {found}"
                        );
                        solver.unplace(mover, &play);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn a_two_tile_bound_can_exceed_equity() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let (_, pos) = named_positions(&["playout race (AB vs AT)"]).pop().unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        solver.init(&pos.board, [&pos.racks[0], &pos.racks[1]]);
        solver.reset_position();
        solver.generate(0, 1, false).unwrap();
        solver.work_buffer.zones[0] = (!0, !0);
        solver.work_buffer.rack_scores[0] = i32::MAX;
        let spread = solver.two_tiles_bound(0, 1, i64::MAX).unwrap().unwrap();
        assert!(spread > i64::from(i32::MAX));
        assert_eq!(
            EndgameSolver::<kwg::Node24, kwg::Node24>::cap_with_spread(
                equity::Equity::ZERO,
                Some(spread)
            ),
            equity::Equity::INFINITY,
        );
    }

    #[test]
    #[inline]
    fn differential_reference_vs_solve() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let arms = both_arms(&kwg, &gc);

        let mut disagreements = 0usize;
        let mut total = 0usize;
        let mut fixed = Reference {
            gc: &gc,
            kwg: &kwg,
            klv: &klv,
            mg: &mut mg,
            memo: Default::default(),
        };
        // from no scoreless turns, and after a pass
        for (name, pos) in named_positions(&["rand#0", "rand#7"]) {
            for (passes, zeros) in [(0, 0), (1, 1)] {
                let refv = reference(
                    &mut fixed,
                    &pos.board,
                    &pos.racks,
                    0,
                    passes,
                    zeros,
                    passes > 0, // the game's last turn a pass
                );
                for (lean, arm_tables) in &arms {
                    total += 1;
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    egs.init_after_scoreless_turns(
                        &pos.board,
                        [&pos.racks[0][..], &pos.racks[1][..]],
                        u16::from(passes),
                        u16::from(zeros),
                    );
                    let solvev = egs.solve(0, &mut None).unwrap();
                    if solvev != super::to_equity(refv) {
                        disagreements += 1;
                        let ratio = if refv != 0.0 {
                            solvev.raw() as f32 / refv
                        } else {
                            f32::NAN
                        };
                        println!(
                            "DISAGREE [{name}] lean={lean} scoreless={passes},{zeros}: ref={refv} solve={} ratio={ratio}\n   {}",
                            solvev.raw(),
                            describe(&gc, &pos)
                        );
                    }
                }
            }
        }
        println!("differential: {disagreements} disagreements out of {total} solves");
        assert_eq!(disagreements, 0, "solve() disagreed with the reference");
    }

    // a late board: TA across row 3 from column 6, and, from row 8 on, every
    // other tile but the racks' (a blank as an A), which no play can touch,
    // their runs too long to be words; so the tiles unseen are the racks'
    fn late_board(gc: &game_config::GameConfig, racks: [&[u8]; 2]) -> Vec<u8> {
        let alphabet = gc.alphabet();
        let cols = gc.board_layout().dim().cols as usize;
        let rows = gc.board_layout().dim().rows as usize;
        let mut left = (0..alphabet.len())
            .map(|tile| alphabet.freq(tile))
            .collect::<Vec<_>>();
        let mut board = vec![0u8; rows * cols];
        for (col, tile) in [(6, 20u8), (7, 1)] {
            board[3 * cols + col] = tile;
            left[tile as usize] -= 1;
        }
        for &tile in racks.iter().copied().flatten() {
            left[tile as usize] -= 1;
        }
        let mut squares = board[8 * cols..].iter_mut();
        for (tile, &count) in left.iter().enumerate() {
            for _ in 0..count {
                *squares.next().unwrap() = if tile == 0 { 0x81 } else { tile as u8 };
            }
        }
        board
    }

    // the endgame command solves on a graph of the words the board can still
    // take, whatever the racks: on it the solver answers as on the whole
    // graph, under classic rules and under jumbled ones, whose words lie on
    // the board with their tiles in any order (so BATH through TA, from B and
    // H)
    #[test]
    #[inline]
    fn a_graph_pruned_to_the_words_the_board_can_take_solves_as_the_whole() {
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        // a graph of these words, of alphagrams under jumbled rules
        let graph = |jumbled: bool, words: &[bites::Bites]| {
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    if jumbled {
                        build::BuildContent::DawgOnly
                    } else {
                        build::BuildContent::Gaddawg
                    },
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap()
        };
        for (rules, gc, jumbled) in [
            ("classic", game_config::make_english_game_config(), false),
            (
                "jumbled",
                game_config::make_jumbled_english_game_config(),
                true,
            ),
        ] {
            let words = tiny_word_list();
            let words = if jumbled {
                build::make_alphagrams(&words).unwrap().into_vec()
            } else {
                words
            };
            let whole = std::sync::Arc::new(graph(jumbled, &words));
            let mut pruned_away = 0;
            // a blank, A B H S T, each rack sorted
            for racks in [
                [&[2u8, 8][..], &[1, 1, 19]],
                [&[1, 2], &[8, 19]],
                [&[8, 19], &[1, 2]],
                [&[2, 8, 19], &[1, 1]],
                [&[0, 8], &[1, 2]],
                [&[8, 20], &[1, 2, 19]],
            ] {
                let board = late_board(&gc, racks);
                let mut found = fash::MyHashSet::<bites::Bites>::default();
                movegen::KurniaMoveGenerator::new(&gc)
                    .gen_remaining_words(
                        &movegen::BoardSnapshot::new(
                            &board,
                            &gc,
                            &crate::movegen::Vocab::bare(&whole).with_tables(None),
                            &klv,
                        ),
                        |word: &[u8]| {
                            found.insert(word.into());
                        },
                    )
                    .unwrap();
                let mut found = found.into_iter().collect::<Vec<_>>();
                found.sort_unstable();
                let found = if jumbled {
                    build::make_alphagrams(&found).unwrap().into_vec()
                } else {
                    found
                };
                if found.len() < words.len() {
                    pruned_away += 1;
                }
                let pruned = std::sync::Arc::new(graph(jumbled, &found));
                let solve = |kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>| {
                    let arm_tables =
                        std::sync::Arc::new(anagrams::ArmTables::build(kwg, &gc, false).unwrap());
                    let vocab = crate::movegen::Vocab::bare(kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    egs.init(&board, racks);
                    egs.solve(0, &mut None).unwrap()
                };
                assert_eq!(solve(&pruned), solve(&whole), "[{rules} {racks:?}]");
            }
            assert!(pruned_away > 0, "{rules}: no graph lost a word");
        }
    }

    // the commonest letters, A, E, I, N, O, R, and T
    const CROSSING_LETTERS: [u8; 7] = [1, 5, 9, 14, 15, 18, 20];

    // a word list of strings of the commonest letters, two to four long, about
    // one in four of them chosen at random, so a board of random moves crosses
    // itself often and its lines take few of the letters
    #[inline]
    fn crossing_word_list() -> Vec<bites::Bites> {
        let letters = CROSSING_LETTERS;
        let mut seed = 0u64;
        let mut words = Vec::<bites::Bites>::new();
        for len in 2..=4 {
            for index in 0..letters.len().pow(len) {
                if splitmix64(&mut seed).is_multiple_of(4) {
                    let word = (0..len)
                        .map(|place| letters[index / letters.len().pow(place) % letters.len()])
                        .collect::<Vec<_>>();
                    words.push(word[..].into());
                }
            }
        }
        words.sort_unstable();
        words
    }

    // a move placing tiles: down or across, its lane, its first square, and
    // its tiles, 0 where it plays through one on the board
    type PlayAt<'w> = (bool, i8, i8, &'w [u8]);

    // the words a move made, read on the board after it: its own along its
    // line and each across it through a tile it placed, of two letters or more
    fn words_made(
        gc: &game_config::GameConfig,
        board: &[u8],
        (down, lane, idx, word): PlayAt<'_>,
    ) -> Vec<Vec<u8>> {
        let dim = gc.board_layout().dim();
        let run = |down: bool, lane: i8, at: i8| {
            let strider = dim.lane(down, lane);
            let mut first = at;
            while first > 0 && board[strider.at_in_lane(first - 1)] != 0 {
                first -= 1;
            }
            let mut last = at;
            while last + 1 < strider.len() && board[strider.at_in_lane(last + 1)] != 0 {
                last += 1;
            }
            (first..=last)
                .map(|i| board[strider.at_in_lane(i)] & 0x7f)
                .collect::<Vec<_>>()
        };
        let mut made = vec![run(down, lane, idx)];
        for (i, &tile) in (idx..).zip(word) {
            if tile != 0 {
                made.push(run(!down, i, lane));
            }
        }
        made.retain(|word| word.len() >= 2);
        made
    }

    // the word prune keeps every word a later move can make, however the tiles
    // not on the board come to the racks: on boards of random moves, crowded
    // now and then by tiles of letters no word holds, and along lines of
    // random moves from each, every word that every move of each rack drawn
    // from the tiles left makes (its own and each across it) is one the prune
    // of the line's first board keeps; and the prune gives each word once, in
    // ascending order
    #[test]
    #[inline]
    fn the_word_prune_keeps_every_word_a_later_move_makes() {
        let gc = game_config::make_english_game_config();
        let alphabet = gc.alphabet();
        let dim = gc.board_layout().dim();
        let rack_size = gc.rack_size() as usize;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &crossing_word_list(),
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let mut seed = 1u64;
        let mut random = move |n: usize| (splitmix64(&mut seed) % n as u64) as usize;
        // a rack drawn from the tiles left, its every move, and the board
        // after one of them chosen at random with the rack's other tiles put
        // back; None when the rack has no move
        let mut step = |board: &mut Vec<u8>,
                        left: &mut Vec<u8>,
                        each_move: &mut dyn FnMut(&[u8], PlayAt<'_>)|
         -> Option<()> {
            let mut rack = Vec::new();
            while rack.len() < rack_size && !left.is_empty() {
                rack.push(left.swap_remove(random(left.len())));
            }
            mg.gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    board,
                    &gc,
                    &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                    &klv,
                ),
                rack: &rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })
            .unwrap();
            let places = (mg.plays.iter())
                .filter_map(|valued| match &valued.play {
                    movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        ..
                    } => Some((*down, *lane, *idx, word.clone())),
                    movegen::Play::Exchange { .. } => None,
                })
                .collect::<Vec<_>>();
            for (down, lane, idx, word) in &places {
                let mut after = board.clone();
                apply_place(&gc, &mut after, &mut rack.clone(), *down, *lane, *idx, word);
                each_move(&after, (*down, *lane, *idx, &word[..]));
            }
            let chosen = (!places.is_empty()).then(|| {
                let (down, lane, idx, word) = &places[random(places.len())];
                apply_place(&gc, board, &mut rack, *down, *lane, *idx, word);
            });
            left.extend(rack);
            chosen
        };
        let mut scatter = 2u64;
        let (mut words_checked, mut words_kept) = (0, 0);
        for _ in 0..10 {
            let mut board = vec![0u8; dim.rows as usize * dim.cols as usize];
            let mut left = (0..alphabet.len())
                .flat_map(|tile| std::iter::repeat_n(tile, alphabet.freq(tile) as usize))
                .collect::<Vec<_>>();
            for turn in 0..30 {
                // after a few moves, tiles of letters no word holds put on
                // random empty squares: a crowded board, the squares beside
                // them taking nothing
                for _ in 0..if turn % 4 == 0 && turn > 0 {
                    splitmix64(&mut scatter) % 31
                } else {
                    0
                } {
                    let blockers = (0..left.len())
                        .filter(|&at| left[at] != 0 && !CROSSING_LETTERS.contains(&left[at]))
                        .collect::<Vec<_>>();
                    let empty = (0..board.len())
                        .filter(|&at| board[at] == 0)
                        .collect::<Vec<_>>();
                    if blockers.is_empty() || empty.is_empty() {
                        break;
                    }
                    let pick =
                        |n: usize, scatter: &mut u64| (splitmix64(scatter) % n as u64) as usize;
                    let tile = left.swap_remove(blockers[pick(blockers.len(), &mut scatter)]);
                    board[empty[pick(empty.len(), &mut scatter)]] = tile;
                }
                let mut kept = Vec::<bites::Bites>::new();
                movegen::KurniaMoveGenerator::new(&gc)
                    .gen_remaining_words(
                        &movegen::BoardSnapshot::new(
                            &board,
                            &gc,
                            &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                            &klv,
                        ),
                        |word: &[u8]| kept.push(word.into()),
                    )
                    .unwrap();
                assert!(kept.windows(2).all(|pair| pair[0] < pair[1]));
                words_kept += kept.len();
                for _ in 0..3 {
                    let (mut line_board, mut line_left) = (board.clone(), left.clone());
                    for _ in 0..6 {
                        let moved = step(&mut line_board, &mut line_left, &mut |after, play| {
                            for word in words_made(&gc, after, play) {
                                assert!(
                                    kept.binary_search_by(|k| k[..].cmp(&word)).is_ok(),
                                    "{word:?} made on {after:?}"
                                );
                                words_checked += 1;
                            }
                        });
                        if moved.is_none() {
                            break;
                        }
                    }
                }
                if step(&mut board, &mut left, &mut |_, _| {}).is_none() {
                    break;
                }
            }
        }
        assert!(words_checked > 0);
        // as many as the prune keeps
        assert_eq!(words_kept, 91021);
    }

    // on boards of random moves, each rack drawn from the tiles not on the
    // board makes the same moves, scored and in the same order, on the graph
    // of the words the board can still take with its own tables of either arm
    // as on the whole graph with the whole graph's tables
    #[test]
    #[inline]
    fn the_graph_a_board_can_still_take_generates_as_the_whole() {
        let gc = game_config::make_english_game_config();
        let alphabet = gc.alphabet();
        let dim = gc.board_layout().dim();
        let rack_size = gc.rack_size() as usize;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &crossing_word_list(),
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut whole_generator = movegen::KurniaMoveGenerator::new(&gc);
        let mut board_generator = movegen::KurniaMoveGenerator::new(&gc);
        let mut seed = 3u64;
        let mut compared = 0;
        for lean in [false, true] {
            let whole_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, lean).unwrap());
            for _ in 0..6 {
                let mut board = vec![0u8; dim.rows as usize * dim.cols as usize];
                let mut left = (0..alphabet.len())
                    .flat_map(|tile| std::iter::repeat_n(tile, alphabet.freq(tile) as usize))
                    .collect::<Vec<_>>();
                for _ in 0..12 {
                    let mut words = Vec::<bites::Bites>::new();
                    movegen::KurniaMoveGenerator::new(&gc)
                        .gen_remaining_words(
                            &movegen::BoardSnapshot::new(
                                &board,
                                &gc,
                                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                                &klv,
                            ),
                            |word: &[u8]| words.push(word.into()),
                        )
                        .unwrap();
                    let board_kwg = std::sync::Arc::new(
                        kwg::Kwg::<kwg::Node24>::from_bytes_alloc(
                            &build::build_for_game(&gc, &words).unwrap(),
                        )
                        .unwrap(),
                    );
                    let board_tables = std::sync::Arc::new(
                        anagrams::ArmTables::build(&board_kwg, &gc, lean).unwrap(),
                    );
                    board_generator.reset_for_another_kwg();
                    let mut moved = false;
                    for _ in 0..3 {
                        let mut rack = Vec::new();
                        while rack.len() < rack_size && !left.is_empty() {
                            let at = (splitmix64(&mut seed) % left.len() as u64) as usize;
                            rack.push(left.swap_remove(at));
                        }
                        for (generator, graph, tables) in [
                            (&mut whole_generator, &kwg, &whole_tables),
                            (&mut board_generator, &board_kwg, &board_tables),
                        ] {
                            generator
                                .gen_moves_unfiltered(&movegen::GenMovesParams {
                                    board_snapshot: &movegen::BoardSnapshot::new(
                                        &board,
                                        &gc,
                                        &crate::movegen::Vocab::bare(graph)
                                            .with_tables(Some(std::sync::Arc::clone(tables))),
                                        &klv,
                                    ),
                                    rack: &rack,
                                    max_gen: usize::MAX,
                                    num_exchanges_by_this_player: 0,
                                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                    dynamic_leaves: None,
                                })
                                .unwrap();
                        }
                        assert!(
                            whole_generator.plays == board_generator.plays,
                            "lean={lean}"
                        );
                        compared += 1;
                        // the game goes on by the rack's first move that
                        // places tiles, if it has one
                        let first =
                            whole_generator
                                .plays
                                .iter()
                                .find_map(|valued| match &valued.play {
                                    movegen::Play::Place {
                                        down,
                                        lane,
                                        idx,
                                        word,
                                        ..
                                    } => Some((*down, *lane, *idx, word.clone())),
                                    movegen::Play::Exchange { .. } => None,
                                });
                        if let (false, Some((down, lane, idx, word))) = (moved, first) {
                            apply_place(&gc, &mut board, &mut rack, down, lane, idx, &word);
                            moved = true;
                        }
                        left.extend(rack);
                    }
                    if !moved {
                        break;
                    }
                }
            }
        }
        assert!(compared > 0);
    }

    // a graph with runs turned round (each node keeping its arc; only runs no
    // arc enters past their first node, as the builder shares a run's tail, so
    // the same words) has runs that do not ascend; the solver walks it without
    // the run letters' jumps and answers as on the graph as built
    #[test]
    #[inline]
    fn a_graph_whose_runs_descend_solves_as_the_one_built() {
        use kwg::Node;
        let gc = game_config::make_english_game_config();
        let built = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &tiny_word_list(),
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        assert!(built.runs_ascend());
        let mut entered = vec![false; built.0.len()];
        for node in built.0.iter() {
            entered[node.arc_index() as usize] = true;
        }
        let mut nodes = built.0.to_vec();
        let mut start = 0;
        let mut turned = 0;
        for end in 0..nodes.len() {
            if built.0[end].is_end() {
                if end > start && !entered[start + 1..=end].contains(&true) {
                    for (k, node) in built.0[start..=end].iter().rev().enumerate() {
                        let at = start + k;
                        nodes[at] = kwg::Node24::new(
                            kwg::Node24::pack(
                                node.tile(),
                                node.accepts(),
                                at == end,
                                node.arc_index(),
                            )
                            .unwrap(),
                        );
                    }
                    turned += 1;
                }
                start = end + 1;
            }
        }
        assert!(turned > 0, "no run could be turned round");
        let descending = std::sync::Arc::new(kwg::Kwg(nodes));
        assert!(!descending.runs_ascend());
        for racks in [
            [&[2u8, 8][..], &[1, 1, 19]],
            [&[1, 2], &[8, 19]],
            [&[0, 8], &[1, 2]],
        ] {
            let board = late_board(&gc, racks);
            let solve = |kwg: &std::sync::Arc<kwg::Kwg<kwg::Node24>>| {
                let arm_tables =
                    std::sync::Arc::new(anagrams::ArmTables::build(kwg, &gc, false).unwrap());
                let vocab = crate::movegen::Vocab::bare(kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&board, racks);
                egs.solve(0, &mut None).unwrap()
            };
            assert_eq!(solve(&descending), solve(&built), "{racks:?}");
        }
    }

    #[test]
    #[inline]
    fn a_solve_a_limit_stops_answers_from_a_finished_depth() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());

        let mut cut = 0usize;
        let mut crowded = 0usize;
        for (name, pos) in all_positions() {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let full = egs
                .solve_within(0, &super::Limits::NONE, &mut None)
                .unwrap();
            assert!(full.exact, "[{name}] an unlimited solve is exact");

            // each depth a solve finishes under a limit never reached (an
            // unlimited one skips some), with its value and table size; its
            // answer is the unlimited one's, at most a depth sooner
            let finished = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let seen = finished.clone();
            let heard = move |p: &super::Progress| {
                if let Some(value) = p.value {
                    seen.lock().unwrap().push((p.depth, value, p.held));
                }
                Ok(())
            };
            let never = super::Limits {
                time: None,
                states: Some(usize::MAX),
                memory: None,
                clock: None,
                stop: None,
            };
            let every = egs
                .listening(heard, |egs| egs.solve_within(0, &never, &mut None))
                .unwrap();
            let finished = finished.lock().unwrap();
            assert!(
                every.exact
                    && every.value == full.value
                    && (full.depth - 1..=full.depth).contains(&every.depth),
                "[{name}] a limit never reached answers the unlimited value, a depth sooner at most"
            );
            assert_eq!(
                finished.last().map(|&(d, v, _)| (d, v)),
                Some((every.depth, every.value.unwrap())),
                "[{name}] the last finished depth is the answer"
            );
            if finished.len() < 2 {
                continue;
            }

            // no time at all: the first depth always finishes, and is the
            // answer
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: Some(std::time::Duration::ZERO),
                states: None,
                memory: None,
                clock: None,
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            assert!(
                !solved.exact,
                "[{name}] a zero time limit cuts the solve short"
            );
            assert_eq!(
                (solved.depth, solved.value),
                (finished[0].0, Some(finished[0].1)),
                "[{name}] a zero time limit answers the first depth"
            );

            // the time read on a given clock, never std's: on one that never
            // moves, however little time is given is never used up
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: Some(std::time::Duration::from_nanos(1)),
                states: None,
                memory: None,
                clock: Some(|| std::time::Duration::ZERO),
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            assert!(
                solved.exact
                    && solved.value == full.value
                    && (solved.depth, solved.value) == (every.depth, every.value),
                "[{name}] on a clock that never moves, a time limit is never reached: \
                 depth {} value {:?} exact {}",
                solved.depth,
                solved.value,
                solved.exact
            );

            // the memory past its limit from the start: the same
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: None,
                states: None,
                memory: Some(super::MemoryLimit {
                    bytes: 1,
                    held: || usize::MAX,
                    reserved: None,
                }),
                clock: None,
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            assert!(
                !solved.exact,
                "[{name}] a memory limit passed cuts the solve short"
            );
            assert!(
                solved.out_of_memory
                    && solved.out_of_memory_in_moves
                    && solved.depth == 0
                    && solved.value.is_none(),
                "[{name}] a memory limit passed stops the first generation, no depth finished"
            );

            // a memory limit never reached changes nothing
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: None,
                states: None,
                memory: Some(super::MemoryLimit {
                    bytes: usize::MAX,
                    held: || 0,
                    reserved: None,
                }),
                clock: None,
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            assert!(
                solved.exact && (solved.depth, solved.value) == (full.depth, full.value),
                "[{name}] a memory limit never reached answers as no limit"
            );

            // with nothing held and one byte allowed, the table cannot grow
            // past its first bucket, so its positions replace each other, and
            // the solve still runs to the end
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: None,
                states: None,
                memory: Some(super::MemoryLimit {
                    bytes: 1,
                    held: || 0,
                    reserved: None,
                }),
                clock: None,
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            assert!(
                solved.exact && solved.value == full.value,
                "[{name}] a table that may not grow answers as an unlimited solve"
            );
            assert_eq!(egs.work_buffer.table.room(), 4);
            crowded += usize::from(finished.last().unwrap().2 > 4);

            // one state past the first depth's: the search stops within a
            // later pass, or after it, and answers a depth that finished
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let limits = super::Limits {
                time: None,
                states: Some(finished[0].2 + 1),
                memory: None,
                clock: None,
                stop: None,
            };
            let solved = egs.solve_within(0, &limits, &mut None).unwrap();
            if !solved.exact {
                cut += 1;
                // the finished pass's value, or that of a move the stopped
                // pass found worth more; either way the depth is the finished
                // pass's
                assert!(
                    finished.iter().any(|&(d, v, _)| d == solved.depth
                        && (Some(v) == solved.value
                            || solved.partway.is_some_and(|stopped| stopped > d))),
                    "[{name}] a state limit answers depth {} with {:?}, which no pass finished",
                    solved.depth,
                    solved.value
                );
            } else {
                assert_eq!(
                    (solved.depth, solved.value),
                    (every.depth, every.value),
                    "[{name}] a state limit never reached answers as no limit"
                );
            }
        }
        assert!(cut > 0, "no state limit cut a solve short");
        assert!(crowded > 0, "no solve needed more than a bucket");
    }

    #[test]
    #[inline]
    fn a_search_with_a_tile_in_the_bag_keeps_one_listener() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());

        // every endgame of the search tells the one listener it was given, so
        // its clock is the search's: at every node, with the endgames before
        // it, and never a finished depth of its own
        let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = heard.clone();
        let limits = super::BagLimits::new(
            &super::Limits::NONE,
            Some(Box::new(move |p: &super::Progress| {
                seen.lock().unwrap().push((p.endgames, p.value));
                Ok(())
            })),
        );
        let positions = all_positions();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut exact = true;
        for (_, pos) in &positions {
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            egs.solve_in_bag_below(0, equity::Equity::INFINITY, &limits, &mut exact)
                .unwrap();
        }
        assert!(exact, "a search with no limits is exact");
        assert_eq!(limits.endgames.get(), positions.len() as u64);
        assert!(limits.progress.take().is_some(), "the listener comes back");
        let heard = heard.lock().unwrap();
        assert!(heard.iter().all(|&(_, value)| value.is_none()));
        let endgames = heard.iter().map(|&(n, _)| n).collect::<Vec<_>>();
        assert!(endgames.windows(2).all(|w| w[0] <= w[1]));
        for n in 0..positions.len() as u64 {
            assert!(endgames.contains(&Some(n)), "endgame {n} told nothing");
        }
    }

    #[test]
    #[inline]
    fn a_solve_times_its_movegens_only_while_something_listens() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let positions = all_positions();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut movegen = std::time::Duration::ZERO;
        for (_, pos) in &positions {
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            egs.solve(0, &mut None).unwrap();
            movegen += egs.work_buffer.dur_movegen;
        }
        assert_eq!(movegen, std::time::Duration::ZERO, "no listener, no clock");
        egs.listening(
            |_: &super::Progress| Ok(()),
            |egs| {
                for (_, pos) in &positions {
                    egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                    egs.solve(0, &mut None).unwrap();
                    movegen += egs.work_buffer.dur_movegen;
                }
            },
        );
        assert!(movegen > std::time::Duration::ZERO, "a listener, the time");
    }

    #[test]
    #[inline]
    fn a_solve_fits_a_small_stack() {
        // a solve recurses a frame a ply, never a frame a move, so it runs on
        // a thread with far less stack than a main thread has (a test's own
        // thread has more, so this one asks for a small one): full racks, as
        // many plies as they hold
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(256 << 10)
                .spawn_scoped(s, || {
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    let mut board = empty_board();
                    put_word(&mut board, 7, 6, &[1, 20]);
                    egs.init(&board, [&[1, 1, 2, 8, 20, 20, 1], &[1, 2, 1, 20, 8, 1, 20]]);
                    egs.solve_within(
                        0,
                        &super::Limits {
                            time: Some(std::time::Duration::from_secs(2)),
                            states: None,
                            memory: None,
                            clock: None,
                            stop: None,
                        },
                        &mut None,
                    )
                    .unwrap();
                })
                .unwrap()
                .join()
                .unwrap()
        });
    }

    #[test]
    #[inline]
    fn a_key_made_move_by_move_is_the_key_made_afresh() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut afresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut moves = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                egs.reset_position();
                let before = egs.work_buffer.key;
                egs.generate(0, mover, false).unwrap();
                let list = std::mem::take(&mut egs.work_buffer.lists[0]);
                for candidate in &list {
                    let movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        ..
                    } = &candidate.play
                    else {
                        unreachable!("a candidate places tiles");
                    };
                    egs.place(mover, &candidate.play);
                    let mut board = pos.board.clone();
                    let mut racks = pos.racks.clone();
                    apply_place(
                        &gc,
                        &mut board,
                        &mut racks[mover as usize],
                        *down,
                        *lane,
                        *idx,
                        word,
                    );
                    afresh.init(&board, [&racks[0][..], &racks[1][..]]);
                    afresh.reset_position();
                    assert_eq!(
                        egs.work_buffer.key, afresh.work_buffer.key,
                        "[{name}] the key after a move"
                    );
                    assert_eq!(egs.work_buffer.racks, afresh.work_buffer.racks);
                    assert_eq!(egs.work_buffer.rack_scores, afresh.work_buffer.rack_scores);
                    egs.unplace(mover, &candidate.play);
                    assert_eq!(
                        egs.work_buffer.key, before,
                        "[{name}] the key after the move is taken back"
                    );
                    assert_eq!(egs.work_buffer.board_tiles, pos.board);
                    moves += 1;
                }
            }
        }
        assert!(moves > 0, "no move was made");
    }

    #[test]
    #[inline]
    fn a_rack_of_seven_of_one_tile_or_six_and_a_blank_is_keyed_like_any_other() {
        // a rack's key is made of a key for each count of each tile it holds,
        // so a rack holding every copy it can of one tile is keyed as any
        // other is: made move by move it is the key made afresh, and racks
        // that differ in one tile key apart
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut afresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let seven_e = vec![5u8; 7];
        let six_e_blank = vec![0u8, 5, 5, 5, 5, 5, 5];
        let six_e = vec![5u8; 6];
        let other = vec![1u8, 20];
        let mut keys = Vec::new();
        let mut moves = 0usize;
        for racks in [
            [seven_e.clone(), other.clone()],
            [six_e_blank.clone(), other.clone()],
            [six_e.clone(), other.clone()],
            [other.clone(), seven_e.clone()],
            [other.clone(), six_e_blank.clone()],
        ] {
            egs.init(&board, [&racks[0][..], &racks[1][..]]);
            egs.reset_position();
            keys.push(egs.work_buffer.key);
            for mover in 0..2u8 {
                egs.init(&board, [&racks[0][..], &racks[1][..]]);
                egs.reset_position();
                let before = egs.work_buffer.key;
                egs.generate(0, mover, false).unwrap();
                let list = std::mem::take(&mut egs.work_buffer.lists[0]);
                for candidate in &list {
                    let movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        ..
                    } = &candidate.play
                    else {
                        unreachable!("a candidate places tiles");
                    };
                    egs.place(mover, &candidate.play);
                    let mut board_after = board.clone();
                    let mut racks_after = racks.clone();
                    apply_place(
                        &gc,
                        &mut board_after,
                        &mut racks_after[mover as usize],
                        *down,
                        *lane,
                        *idx,
                        word,
                    );
                    afresh.init(&board_after, [&racks_after[0][..], &racks_after[1][..]]);
                    afresh.reset_position();
                    assert_eq!(egs.work_buffer.key, afresh.work_buffer.key);
                    assert_eq!(egs.work_buffer.racks, afresh.work_buffer.racks);
                    egs.unplace(mover, &candidate.play);
                    assert_eq!(egs.work_buffer.key, before);
                    moves += 1;
                }
            }
        }
        assert!(moves > 0, "no move was made");
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b, "two positions share a key");
            }
        }
    }

    #[test]
    fn a_reserved_table_answers_as_a_grown_one() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut grown = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut reserved = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let bucket = std::mem::size_of::<[u64; 8]>();
        assert!(reserved.reserve_table(bucket << 10));
        assert_eq!(reserved.work_buffer.table.room(), 4 << 10);
        assert!(
            !reserved.reserve_table(bucket << 9),
            "a smaller table is not taken"
        );
        for (_, pos) in &all_positions() {
            for egs in [&mut grown, &mut reserved] {
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            }
            assert_eq!(
                reserved.solve(0, &mut None).unwrap(),
                grown.solve(0, &mut None).unwrap()
            );
        }
        assert!(
            !reserved.reserve_table(bucket << 12),
            "a table holding positions stays"
        );
    }

    #[test]
    fn a_kept_solver_answers_each_solve_as_a_new_one() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut kept = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut grew = false;
        for _ in 0..2 {
            for (name, pos) in &all_positions() {
                let room = kept.work_buffer.table.room();
                kept.renew_for_another_solve(None);
                assert!(
                    kept.work_buffer.table.room() >= room,
                    "[{name}] the table keeps the size it grew to"
                );
                assert_eq!(kept.work_buffer.table.held, 0, "[{name}]");
                grew |= kept.work_buffer.table.room() > 4;
                kept.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                let mut fresh =
                    EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                fresh.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                assert_eq!(
                    kept.solve(0, &mut None).unwrap(),
                    fresh.solve(0, &mut None).unwrap(),
                    "[{name}] a kept solver answers as a new one"
                );
            }
        }
        assert!(grew, "no solve grew the table");
    }

    #[test]
    fn a_table_too_big_to_hold_is_not_reserved() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        for bytes in [usize::MAX, isize::MAX as usize] {
            assert!(!egs.reserve_table(bytes), "{bytes}");
            assert_eq!(egs.work_buffer.table.room(), 4);
        }
        let bucket = std::mem::size_of::<[u64; 8]>();
        assert!(egs.reserve_table(bucket << 10));
        assert_eq!(egs.work_buffer.table.room(), 4 << 10);
    }

    #[test]
    #[inline]
    fn the_table_keeps_what_it_is_given_and_the_deeper_of_two() {
        let entry = |value: i32, depth: i8, bound: super::Bound| super::Entry {
            value: equity::Equity::new(value),
            play: 7,
            depth,
            bound,
        };
        let mut table = super::Table::new();
        table.generation = 1;
        assert!(table.probe(1).is_none(), "an empty table knows nothing");
        assert!(table.store(1, entry(-2500, 3, super::Bound::Lower)));
        let found = table.probe(1).unwrap();
        assert_eq!(
            (found.value, found.play, found.depth),
            (equity::Equity::new(-2500), 7, 3),
            "an entry comes back as it went in"
        );
        assert!(found.bound == super::Bound::Lower);
        // a shallower bound leaves the deeper value; an exact one takes its
        // place
        assert!(!table.store(1, entry(9000, 2, super::Bound::Upper)));
        assert_eq!(table.probe(1).unwrap().value, equity::Equity::new(-2500));
        assert!(!table.store(1, entry(4000, 1, super::Bound::Exact)));
        assert_eq!(table.probe(1).unwrap().value, equity::Equity::new(4000));
        assert_eq!(table.held, 1);
        // a full bucket gives up its shallowest entry
        for key in 2..=4 {
            assert!(table.store(key, entry(0, 5, super::Bound::Exact)));
        }
        assert!(!table.store(5, entry(0, 5, super::Bound::Exact)));
        assert!(table.probe(1).is_none(), "the shallowest entry made room");
        assert!((2..=5).all(|key| table.probe(key).is_some()));
        // a table twice as big keeps every entry
        assert!(table.grow(2));
        table.finish();
        assert_eq!(table.held, 4);
        assert!((2..=5).all(|key| table.probe(key).is_some()));
        // more buckets than memory can hold are refused, and the table is as
        // it was, not the program stopped
        assert!(!table.grow(usize::MAX));
        assert!(!table.growing());
        assert_eq!((table.buckets.len(), table.held), (2, 4));
        assert!((2..=5).all(|key| table.probe(key).is_some()));
    }

    // a table grown a piece at a time, read and stored into as it grows, as a
    // search does: each position is in it once, with what was last stored of
    // it, and the old buckets are freed at the end
    #[test]
    #[inline]
    fn a_table_growing_a_piece_at_a_time_keeps_each_position_once() {
        let entry = |value: i32, depth: i8, bound: super::Bound| super::Entry {
            value: equity::Equity::new(value),
            play: 7,
            depth,
            bound,
        };
        let key = |i: u64| {
            let mut state = i;
            splitmix64(&mut state)
        };
        let mut table = super::Table::new();
        table.generation = 1;
        assert!(table.grow(4 * super::MOVE_PIECE));
        table.finish();
        let positions = 8 * super::MOVE_PIECE as u64;
        for i in 0..positions {
            table.store(key(i), entry(i as i32, 5, super::Bound::Exact));
        }
        let held = table.held;
        assert!(held > 7 * super::MOVE_PIECE, "few positions were dropped");
        let kept = (0..positions)
            .filter(|&i| table.probe(key(i)).is_some())
            .collect::<Vec<_>>();
        assert_eq!(kept.len(), held);
        // the bigger table is made empty over more than one store, then the
        // old buckets move over more than one
        assert!(table.grow(4 * super::EMPTY_PIECE));
        table.advance();
        assert!(table.growing() && table.old.is_empty());
        while table.old.is_empty() {
            table.advance();
        }
        // while they move: a stored position not yet moved keeps its deeper
        // value, another is read where it is, and a new one is stored
        let last = *kept.last().unwrap();
        assert!(!table.store(key(last), entry(-1000, 3, super::Bound::Lower)));
        assert_eq!(
            table.probe(key(kept[0])).unwrap().value,
            equity::Equity::new(kept[0] as i32)
        );
        assert!(table.store(key(positions), entry(-2000, 1, super::Bound::Upper)));
        table.advance();
        assert!(table.growing(), "the old buckets moved in one store");
        table.finish();
        assert!(table.old.is_empty() && table.old.capacity() == 0);
        assert_eq!(table.buckets.len(), 4 * super::EMPTY_PIECE);
        assert_eq!(table.held, held + 1);
        for &i in &kept {
            assert_eq!(
                table.probe(key(i)).unwrap().value,
                equity::Equity::new(i as i32)
            );
        }
        assert_eq!(
            table.probe(key(positions)).unwrap().value,
            equity::Equity::new(-2000)
        );
        let mut keys = table
            .buckets
            .iter()
            .flat_map(|bucket| {
                (0..4)
                    .filter(|&slot| (bucket[2 * slot + 1] >> 56) & 3 != 0)
                    .map(|slot| bucket[2 * slot])
            })
            .collect::<Vec<_>>();
        assert_eq!(keys.len(), held + 1);
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), held + 1, "a position is in the table twice");
    }

    // a search's stores grow its table at once while it is small, then a piece
    // at each store, each growing done before the next begins, and every
    // position the table holds can be read
    #[test]
    #[inline]
    fn stores_grow_a_big_table_a_piece_at_a_time() {
        let gc = game_config::make_english_game_config();
        let mut work_buffer = super::WorkBuffer::<_, true, true, false>::new(
            movegen::KurniaMoveGenerator::new(&gc),
            None,
        );
        work_buffer.table.generation = 1;
        let entry = super::Entry {
            value: equity::Equity::ZERO,
            play: 7,
            depth: 5,
            bound: super::Bound::Exact,
        };
        let key = |i: u64| {
            let mut state = i;
            splitmix64(&mut state)
        };
        let (mut stores, mut growing, mut small) = (0, 0, 0);
        while work_buffer.table.buckets.len() <= 2 * super::GROW_AT_ONCE && stores < 1 << 20 {
            work_buffer.store(key(stores), entry.clone());
            stores += 1;
            if work_buffer.table.growing() {
                growing += 1;
                small += usize::from(work_buffer.table.buckets.len() < super::GROW_AT_ONCE);
            }
        }
        assert_eq!(work_buffer.table.buckets.len(), 4 * super::GROW_AT_ONCE);
        assert_eq!(small, 0, "a small table grew a piece at a time");
        // growing to twice GROW_AT_ONCE took the store that began it and one a
        // piece after, and growing to four times it has just made its table
        // empty, so no growing began again while one ran
        let (empty, move_) = (super::EMPTY_PIECE, super::MOVE_PIECE);
        let pieces = 2 * super::GROW_AT_ONCE / empty + super::GROW_AT_ONCE / move_;
        assert_eq!(growing, pieces + 4 * super::GROW_AT_ONCE / empty + 1);
        while work_buffer.table.growing() {
            work_buffer.store(key(stores), entry.clone());
            stores += 1;
        }
        let held = work_buffer.table.held;
        assert!(held >= 3 * 2 * super::GROW_AT_ONCE);
        assert_eq!(
            (0..stores)
                .filter(|&i| work_buffer.table.probe(key(i)).is_some())
                .count(),
            held
        );
    }

    // the memory held as a counting allocator counts it: every bucket the
    // table holds, with the rest. The limit lets the table double to 4
    // GROW_AT_ONCE buckets, then grow to 6 of them, a growing that leaves no
    // room. An allocation then stops no solve while the old buckets wait to be
    // moved: a stopped solve stores nothing more, so the growing would never
    // end. One passing what they free stops a solve both while the table grows
    // and after
    #[test]
    #[inline]
    fn the_buckets_a_growing_table_leaves_stop_no_solve() {
        // a limit reads one count here, its bytes moved by what is held, as
        // the count would move under a fixed limit
        const READ: usize = usize::MAX / 2;
        let size = std::mem::size_of::<[u64; 8]>();
        let at_once = super::GROW_AT_ONCE;
        let rest = at_once * size;
        let bytes = rest + (4 + 6) * at_once * size + 1;
        let limit = |held: usize| super::MemoryLimit {
            bytes: bytes + READ - held,
            held: || READ,
            reserved: None,
        };
        let counted = |table: &super::Table| {
            (table.buckets.capacity() + table.next.capacity() + table.old.capacity()) * size
        };
        let entry = super::Entry {
            value: equity::Equity::ZERO,
            play: 7,
            depth: 5,
            bound: super::Bound::Exact,
        };
        let key = |i: u64| {
            let mut state = i;
            splitmix64(&mut state)
        };
        // a store, its growing sized by what is held before it
        let store = |work_buffer: &mut super::WorkBuffer<u128, true, true, false>,
                     stores: &mut u64,
                     rest: usize| {
            work_buffer.memory_limit = Some(limit(counted(&work_buffer.table) + rest));
            work_buffer.store(key(*stores), entry.clone());
            *stores += 1;
        };
        // whether a solve stops with this much held, as a bag search does
        let stops = |work_buffer: &mut super::WorkBuffer<u128, true, true, false>, held: usize| {
            let limit = limit(held);
            work_buffer.memory_limit = Some(limit.clone());
            let bag_limits = super::BagLimits::new(
                &super::Limits {
                    time: None,
                    states: None,
                    memory: Some(limit),
                    clock: None,
                    stop: None,
                },
                None,
            );
            let one = work_buffer.memory_passed();
            assert_eq!(
                one,
                bag_limits.passed(&work_buffer.table),
                "a solve and a bag search disagree"
            );
            one
        };
        let gc = game_config::make_english_game_config();
        let mut work_buffer = super::WorkBuffer::new(movegen::KurniaMoveGenerator::new(&gc), None);
        work_buffer.table.generation = 1;
        let mut stores = 0;
        while work_buffer.table.target != 6 * at_once {
            assert!(stores < 1 << 22, "the table never grew to 6 GROW_AT_ONCE");
            store(&mut work_buffer, &mut stores, rest);
        }
        assert_eq!(work_buffer.table.buckets.len(), 4 * at_once);
        let held = counted(&work_buffer.table) + rest;
        assert!(!limit(held).passed(0), "the growing passed the limit");
        // a bucket's bytes more held: past the limit, counting all
        let rest = rest + size;
        assert!(limit(held + size).passed(0));
        let mut growing = 0;
        while work_buffer.table.growing() {
            let held = counted(&work_buffer.table) + rest;
            assert!(
                !stops(&mut work_buffer, held),
                "the old buckets stopped a solve"
            );
            let leaving = work_buffer.table.leaving();
            assert!(
                stops(&mut work_buffer, held + leaving),
                "passing what leaves stopped no solve"
            );
            store(&mut work_buffer, &mut stores, rest);
            growing += 1;
        }
        assert!(growing > 1, "the growing took one store");
        assert_eq!(work_buffer.table.buckets.len(), 6 * at_once);
        assert_eq!(work_buffer.table.leaving(), 0);
        let held = counted(&work_buffer.table) + rest;
        assert!(!stops(&mut work_buffer, held));
        assert!(
            stops(&mut work_buffer, held + 4 * at_once * size),
            "the rest passing the limit stopped no solve"
        );
    }

    #[test]
    #[inline]
    fn an_entry_a_later_solve_reads_is_kept_before_one_it_does_not() {
        let entry = |depth: i8| super::Entry {
            value: equity::Equity::ZERO,
            play: 7,
            depth,
            bound: super::Bound::Exact,
        };
        // one bucket, filled by a solve: the shallowest entry is 1's
        let mut table = super::Table::new();
        table.generation = 1;
        for key in 1..=4 {
            assert!(table.store(key, entry(key as i8)));
        }
        // a later solve reads 1, then stores 5: 2's, the shallowest it did not
        // read, makes room
        table.generation = 2;
        assert!(table.probe(1).is_some());
        assert!(!table.store(5, entry(9)));
        assert!(table.probe(2).is_none(), "the entry not read made room");
        assert!(
            (1..=5)
                .filter(|&key| key != 2)
                .all(|key| table.probe(key).is_some())
        );
    }

    // a solve in steps, as a wasm32 page runs one: each step a new solver,
    // given the table the steps before kept, stopped once it holds 30
    // positions more. A step never answers from a shallower depth than one
    // before it did, and the steps end with the position's value; also with
    // the table kept to 256 buckets by a memory limit no solve passes, where
    // once it is full each step's entries replace earlier steps'
    #[test]
    #[inline]
    fn a_solve_in_steps_on_a_kept_table_never_answers_shallower() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        for memory in [
            None,
            Some(super::MemoryLimit {
                bytes: 256 * std::mem::size_of::<[u64; 8]>() + 1,
                held: || 0,
                reserved: None,
            }),
        ] {
            let mut stepped = 0;
            for (name, pos) in all_positions() {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                let full = egs.solve(0, &mut None).unwrap();
                let mut kept = None;
                let mut deepest = 0;
                for step in 1.. {
                    assert!(step < 10000, "[{name}] the steps never ended");
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    if let Some(table) = kept.take() {
                        assert!(egs.give_table(table).is_ok());
                    }
                    egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                    let limits = super::Limits {
                        time: None,
                        states: Some(egs.work_buffer.table.held + 30),
                        memory: memory.clone(),
                        clock: None,
                        stop: None,
                    };
                    let solved = egs.solve_within(0, &limits, &mut None).unwrap();
                    kept = Some(egs.take_table());
                    assert!(
                        solved.depth >= deepest,
                        "[{name}] step {step} answered from depth {} after depth {deepest}",
                        solved.depth
                    );
                    deepest = solved.depth;
                    if solved.exact {
                        assert_eq!(solved.value.unwrap(), full, "[{name}]");
                        stepped += usize::from(step > 1);
                        break;
                    }
                }
            }
            assert!(stepped > 0, "no position took more than one step");
        }
    }

    // a solve in steps where each step deepens on from the depth the step
    // before finished, with its value, as a wasm32 page's steps do: no step
    // searches a depth it was given as finished, none answers from a shallower
    // one, and the steps end with the position's value
    #[test]
    #[inline]
    fn a_solve_resumed_past_its_finished_depth_ends_as_one_solve() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut resumed = 0;
        for (name, pos) in all_positions() {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            let full = egs.solve(0, &mut None).unwrap();
            let mut kept = None;
            let mut finished = None;
            for step in 1.. {
                assert!(step < 10000, "[{name}] the steps never ended");
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                if let Some(table) = kept.take() {
                    assert!(egs.give_table(table).is_ok());
                }
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                // the shallowest depth the step searched at any node
                let shallowest = std::sync::Arc::new(std::sync::Mutex::new(i8::MAX));
                let seen = shallowest.clone();
                let heard = move |progress: &super::Progress| {
                    let mut seen = seen.lock().unwrap();
                    *seen = (*seen).min(progress.depth);
                    Ok(())
                };
                let limits = super::Limits {
                    time: None,
                    states: Some(egs.work_buffer.table.held + 30),
                    memory: None,
                    clock: None,
                    stop: None,
                };
                let solved = egs
                    .listening(heard, |egs| match finished {
                        Some(finished) => egs.solve_within_after(0, &limits, finished, &mut None),
                        None => egs.solve_within(0, &limits, &mut None),
                    })
                    .unwrap();
                kept = Some(egs.take_table());
                if let Some((depth, _)) = finished {
                    assert!(
                        *shallowest.lock().unwrap() > depth,
                        "[{name}] step {step} searched depth {} after depth {depth}",
                        *shallowest.lock().unwrap()
                    );
                    assert!(solved.depth >= depth, "[{name}] step {step}");
                    resumed += 1;
                }
                if solved.exact {
                    assert_eq!(solved.value.unwrap(), full, "[{name}]");
                    break;
                }
                finished = Some((solved.depth, solved.value.unwrap()));
            }
        }
        assert!(resumed > 0, "no position took more than one step");
    }

    #[test]
    #[inline]
    fn peg_aggregate_weights_each_outcome_by_how_many_tiles_give_it() {
        let e = equity::Equity::new;
        let (win_pct, expected) =
            super::peg_aggregate(&[(2, e(3000)), (1, e(0)), (1, e(-5000))]).unwrap();
        assert_eq!(win_pct, 0.625);
        assert_eq!(expected, e(250));

        let (win_pct, expected) =
            super::peg_aggregate(&[(1, e(1)), (1, e(0)), (1, e(-1))]).unwrap();
        assert_eq!(win_pct, 0.5);
        assert_eq!(expected, e(0));

        assert_eq!(super::peg_aggregate(&[]).unwrap(), (0.0, e(0)));
    }

    fn players_reference(
        fixed: &mut Reference<'_, kwg::Node24, kwg::Node24>,
        board: &[u8],
        racks: &[Vec<u8>],
        gains: &mut [i32],
        (mover, root): (usize, usize),
        (passes, zeros): (u8, u8),
    ) -> i32 {
        let alphabet = fixed.gc.alphabet();
        let players = racks.len();
        let end = |gains: &[i32], racks: &[Vec<u8>], out: Option<usize>| {
            let left = (racks.iter())
                .map(|rack| alphabet.scaled_rack_score(rack).raw())
                .collect::<Vec<_>>();
            let all = left.iter().sum::<i32>();
            let ends = (0..players)
                .map(|player| {
                    gains[player] - left[player] + if out == Some(player) { all } else { 0 }
                })
                .collect::<Vec<_>>();
            ends[root]
                - (0..players)
                    .filter(|&player| player != root)
                    .map(|player| ends[player])
                    .max()
                    .unwrap()
        };
        let vocab_view = crate::movegen::Vocab::bare(fixed.kwg).with_tables(None);
        let snapshot = movegen::BoardSnapshot::new(board, fixed.gc, &vocab_view, fixed.klv);
        (fixed.mg)
            .gen_moves_raw_all_unsorted(
                &snapshot,
                &racks[mover],
                0,
                movegen::PassPolicy::AsACandidate,
            )
            .unwrap();
        let places = (fixed.mg.plays.iter())
            .filter(|valued| matches!(valued.play, movegen::Play::Place { .. }))
            .map(|valued| valued.play.clone())
            .collect::<Vec<_>>();
        let next = (mover + 1) % players;
        let mut values = Vec::new();
        for play in &places {
            let movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } = play
            else {
                continue;
            };
            let mut nb = board.to_vec();
            let mut nr = racks.to_vec();
            apply_place(fixed.gc, &mut nb, &mut nr[mover], *down, *lane, *idx, word);
            gains[mover] += score.raw();
            values.push(if nr[mover].is_empty() {
                end(gains, &nr, Some(mover))
            } else {
                players_reference(fixed, &nb, &nr, gains, (next, root), (0, 0))
            });
            gains[mover] -= score.raw();
        }
        let (passes, zeros) = (passes + 1, zeros + 1);
        values.push(
            if usize::from(passes) >= players
                || super::scoreless_turns_end(fixed.gc, Some(board), passes, zeros)
            {
                end(gains, racks, None)
            } else {
                players_reference(fixed, board, racks, gains, (next, root), (passes, zeros))
            },
        );
        if mover == root {
            values.into_iter().max().unwrap()
        } else {
            values.into_iter().min().unwrap()
        }
    }

    #[test]
    #[inline]
    fn three_and_four_players_solve_as_a_plain_search_values_them() {
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let cases: [&[&[u8]]; 6] = [
            &[&[1, 2], &[20, 1], &[8, 1]],
            &[&[1, 1, 8], &[2, 20], &[1]],
            &[&[2], &[26], &[1, 20]],
            &[&[8, 19], &[1, 2, 1], &[20, 8]],
            &[&[1], &[2], &[20], &[8, 1]],
            &[&[1, 20], &[2, 1], &[8], &[1, 19]],
        ];
        for players in [3u8, 4] {
            let gc = game_config::Options {
                preset: game_config::Source::Name("english"),
                tiles: None,
                board: None,
                keys: &[("players", &players.to_string())],
            }
            .make_game_config(&|_| Err("no files here".into()))
            .unwrap();
            let arm_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
            let mut mg = movegen::KurniaMoveGenerator::new(&gc);
            let mut fixed = Reference {
                gc: &gc,
                kwg: &kwg,
                klv: &klv,
                mg: &mut mg,
                memo: Default::default(),
            };
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs =
                EndgameSolver::<kwg::Node24, kwg::Node24, false, u128, true, true, false>::new(
                    &gc, &tabled,
                )
                .unwrap();
            for racks in cases
                .iter()
                .filter(|racks| racks.len() == usize::from(players))
            {
                let owned = racks.iter().map(|rack| rack.to_vec()).collect::<Vec<_>>();
                for scoreless in [0u8, 1, 2] {
                    for root in 0..racks.len() {
                        let what = format!("{racks:?} root {root} after {scoreless} passes");
                        let mut gains = vec![0; racks.len()];
                        let expected = players_reference(
                            &mut fixed,
                            &board,
                            &owned,
                            &mut gains,
                            (root, root),
                            (scoreless, scoreless),
                        );
                        egs.init_players_after_scoreless_turns(
                            &board,
                            racks.iter().copied(),
                            u16::from(scoreless),
                            u16::from(scoreless),
                        );
                        let value = egs.solve(root as u8, &mut None).unwrap();
                        assert_eq!(value, equity::Equity::new(expected), "{what}");
                        let firsts = egs
                            .value_first_moves(root as u8, &super::Limits::NONE, &mut None, &[])
                            .unwrap();
                        assert!(firsts.iter().all(|first| first.exact), "{what}");
                        assert_eq!(firsts[0].value, Some(value), "{what}");
                        let mut line = Vec::new();
                        egs.collect_pv(root as u8, &mut line, &mut None).unwrap();
                        assert_eq!(line.first().map(|(v, _)| *v), Some(value), "{what}");
                        assert!(
                            firsts
                                .iter()
                                .any(|first| first.value == Some(value) && first.play == line[0].1),
                            "{what}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[inline]
    fn an_endgame_for_three_players_is_supported() {
        let gc = game_config::Options {
            preset: game_config::Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[("players", "3")],
        }
        .make_game_config(&|_| Err("no files here".into()))
        .unwrap();
        assert!(gc.supports(game_config::Op::Endgame).is_ok());
    }

    #[test]
    #[inline]
    fn a_full_lane_pool_lets_go_of_its_lists_and_keeps_their_buffers() {
        let mut pool = super::LanePool::new();
        pool.deal = super::Deal {
            pool: vec![1, 2, 8],
            mover: vec![1],
            budget: usize::MAX,
        };
        pool.moves.reserve(64);
        pool.lists.push([0, 1, 0]);
        pool.needs.push(1);
        pool.ends.push(1);
        pool.entries.push(0);
        pool.known.push(super::KeyTable::default());
        assert!(pool.keys.insert(7, 0));
        assert!(pool.contents.insert(8, 0));
        assert!(pool.known[0].insert(9, 0));
        let held = pool.bytes();
        pool.let_go(true);
        // every list let go, each buffer kept for the lists made again
        assert_eq!(pool.bytes(), held);
        assert!(pool.moves.is_empty() && pool.lists.is_empty());
        assert!(pool.needs.is_empty() && pool.ends.is_empty() && pool.entries.is_empty());
        assert_eq!(
            (pool.keys.get(7), pool.contents.get(8), pool.known[0].get(9)),
            (None, None, None)
        );
        assert!(pool.keys.insert(7, 3));
        assert_eq!(pool.keys.get(7), Some(3));
        // past the budget they are freed, as they are when not kept
        pool.deal.budget = held - 1;
        pool.let_go(true);
        assert_eq!(pool.bytes(), 0);
        assert!(pool.keys.insert(7, 3));
        pool.deal.budget = usize::MAX;
        pool.let_go(false);
        assert_eq!(pool.bytes(), 0);
        // a walk the budget refuses finds the pool full, and one the memory
        // limit refuses finds no memory, whatever the budget
        let limit = |bytes| {
            Some(super::MemoryLimit {
                bytes,
                held: || 0,
                reserved: None,
            })
        };
        let plays = [movegen::ValuedMove {
            equity: equity::Equity::ZERO,
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
        }];
        let room = |pool: &super::LanePool, bytes| pool.room_for(limit(bytes), &plays, (1, 1));
        assert!(room(&pool, 1 << 40).is_ok());
        pool.deal.budget = 0;
        assert!(room(&pool, 1 << 40).err() == Some(super::PoolRoom::Full));
        assert!(room(&pool, 1).err() == Some(super::PoolRoom::NoMemory));
        pool.deal.budget = usize::MAX;
        assert!(room(&pool, 1).err() == Some(super::PoolRoom::NoMemory));
    }

    // a rack's slots, found once, give each word the places rack_places gives
    // it, by first slots and by last: racks of one to seven tiles (many
    // alike), each word some of their tiles in any order, a blank as any
    // letter, with squares played through between them
    #[test]
    #[inline]
    fn a_racks_slots_place_as_rack_places_does() {
        let mut state = 1u64;
        let mut checked = 0;
        for _ in 0..2000 {
            let len = 1 + (splitmix64(&mut state) % 7) as usize;
            let mut rack = (0..len)
                .map(|_| (splitmix64(&mut state) % 6) as u8)
                .collect::<Vec<_>>();
            rack.sort_unstable();
            let slots = super::RackSlots::of(&rack);
            let mut tiles = rack.clone();
            for i in (1..tiles.len()).rev() {
                let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
                tiles.swap(i, j);
            }
            let take = 1 + (splitmix64(&mut state) % tiles.len() as u64) as usize;
            let mut word = Vec::new();
            for &tile in &tiles[..take] {
                if splitmix64(&mut state).is_multiple_of(3) {
                    word.push(0);
                }
                word.push(if tile == 0 {
                    0x80 | (1 + (splitmix64(&mut state) % 26) as u8)
                } else {
                    tile
                });
            }
            for last in [false, true] {
                assert_eq!(
                    slots.places(&word, last),
                    super::rack_places(&rack, &word, last),
                    "{rack:?} {word:?} {last}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 4000);
    }

    // a solve counts its nodes, every one its listener heard of
    #[test]
    #[inline]
    fn a_solve_counts_its_nodes() {
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let gc = game_config::make_english_game_config();
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let heard = std::sync::Arc::new(std::sync::Mutex::new(0u64));
        let counter = heard.clone();
        let listener = move |p: &super::Progress| {
            if p.value.is_none() {
                *counter.lock().unwrap() += 1;
            }
            Ok(())
        };
        egs.listening(listener, |egs| {
            egs.init(&board, [&[1, 2, 8], &[1, 20]]); // A B H, A T
            egs.solve(0, &mut None).unwrap();
            assert!(egs.searched() > 1, "{} nodes", egs.searched());
            assert_eq!(egs.searched(), *heard.lock().unwrap());
            *heard.lock().unwrap() = 0;
            egs.init(&board, [&[1, 2, 8], &[1, 20]]);
            egs.solve(0, &mut None).unwrap();
            assert_eq!(egs.searched(), *heard.lock().unwrap());
        });
    }

    #[test]
    #[inline]
    fn swap_tables_refuses_a_solver_of_another_game() {
        // swap_tables lends the table to a solver of the same game_config,
        // kwg, and arm_tables and takes it back; any other is refused, and
        // nothing moves
        let gc = game_config::make_english_game_config();
        let other_gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let other_kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let other_arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        egs.init(&board, [&[1, 2], &[8, 20]]); // A B, H T
        egs.solve(0, &mut None).unwrap();
        let held = egs.work_buffer.table.held;
        assert!(held > 0, "the solve left nothing in the table");
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let other_vocab = crate::movegen::Vocab::bare(&other_kwg);
        let tabled_other_kwg = other_vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let tabled_other_tables = vocab.with_tables(Some(std::sync::Arc::clone(&other_arm_tables)));
        for (name, mut other) in [
            (
                "another game_config",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(&other_gc, &tabled).unwrap(),
            ),
            (
                "another kwg",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled_other_kwg).unwrap(),
            ),
            (
                "other arm_tables",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled_other_tables).unwrap(),
            ),
        ] {
            assert!(
                egs.swap_tables(&mut other).is_err(),
                "{name} was lent the table"
            );
            assert_eq!(egs.work_buffer.table.held, held, "{name}: the table moved");
            assert_eq!(other.work_buffer.table.held, 0, "{name}: the table moved");
        }
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut same = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        egs.swap_tables(&mut same).unwrap();
        assert_eq!(same.work_buffer.table.held, held);
        assert_eq!(egs.work_buffer.table.held, 0);
        egs.swap_tables(&mut same).unwrap();
        assert_eq!(egs.work_buffer.table.held, held);
    }

    #[test]
    #[inline]
    fn a_taken_table_goes_back_only_to_a_solver_of_the_same_game() {
        // take_table leaves an empty table and keeps the full one apart; a
        // solver of another game_config, kwg, or arm_tables is refused it,
        // whole, and one of the same takes it and answers on it as before
        let gc = game_config::make_english_game_config();
        let other_gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let other_kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let other_arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        egs.init(&board, [&[1, 2], &[8, 20]]); // A B, H T
        let value = egs.solve(0, &mut None).unwrap();
        let held = egs.work_buffer.table.held;
        assert!(held > 0, "the solve left nothing in the table");
        let mut kept = egs.take_table();
        assert_eq!(egs.work_buffer.table.held, 0, "the table was not taken");
        for (name, mut other) in [
            (
                "another game_config",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(
                    &other_gc,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                )
                .unwrap(),
            ),
            (
                "another kwg",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(
                    &gc,
                    &crate::movegen::Vocab::bare(&other_kwg)
                        .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
                )
                .unwrap(),
            ),
            (
                "other arm_tables",
                EndgameSolver::<kwg::Node24, kwg::Node24>::new(
                    &gc,
                    &crate::movegen::Vocab::bare(&kwg)
                        .with_tables(Some(std::sync::Arc::clone(&other_arm_tables))),
                )
                .unwrap(),
            ),
        ] {
            kept = other.give_table(kept).expect_err(name);
            assert_eq!(
                other.work_buffer.table.held, 0,
                "{name} was given the table"
            );
            assert_eq!(kept.table.held, held, "{name}: the table came back short");
        }
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut same = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        assert!(
            same.give_table(kept).is_ok(),
            "a solver of the same game was refused"
        );
        assert_eq!(same.work_buffer.table.held, held);
        same.init(&board, [&[1, 2], &[8, 20]]);
        assert_eq!(same.solve(0, &mut None).unwrap(), value);
    }

    #[test]
    #[inline]
    fn a_principal_variation_plays_out_to_the_value_it_claims() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());

        let mut ok = 0usize;
        let mut bad = 0usize;
        let mut pv: Vec<(equity::Equity, movegen::Play)> = Vec::new();
        let positions = all_positions();
        for (lean, arm_tables) in &both_arms(&kwg, &gc) {
            for (name, pos) in &positions {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                let v = egs.solve(0, &mut None).unwrap();
                egs.collect_pv(0, &mut pv, &mut None).unwrap();

                let a = gc.alphabet();
                let mut board = pos.board.clone();
                let mut racks = pos.racks.clone();
                let mut mover = 0usize;
                let mut sign = 1.0f32;
                let mut realized = 0.0f32;
                let mut prev_pass = false;
                let mut ended = false;
                for (_eq, play) in &pv {
                    match play {
                        movegen::Play::Place {
                            down,
                            lane,
                            idx,
                            word,
                            score,
                        } => {
                            realized += sign * (score.raw() as f32);
                            apply_place(
                                &gc,
                                &mut board,
                                &mut racks[mover],
                                *down,
                                *lane,
                                *idx,
                                word,
                            );
                            if racks[mover].is_empty() {
                                realized += sign
                                    * (2 * a.scaled_rack_score(&racks[mover ^ 1]).raw()) as f32;
                                ended = true;
                            }
                            prev_pass = false;
                        }
                        movegen::Play::Exchange { .. } => {
                            if prev_pass {
                                realized += sign
                                    * (a.scaled_rack_score(&racks[mover ^ 1]).raw()
                                        - a.scaled_rack_score(&racks[mover]).raw())
                                        as f32;
                                ended = true;
                            }
                            prev_pass = true;
                        }
                    }
                    mover ^= 1;
                    sign = -sign;
                    if ended {
                        break;
                    }
                }
                if super::to_equity(realized) == v {
                    ok += 1;
                } else {
                    bad += 1;
                    println!(
                        "PV-REPLAY MISMATCH [{name}] lean={lean}: solve={} realized={realized} pvlen={}",
                        v.raw(),
                        pv.len()
                    );
                }
            }
        }
        println!("pv-playout: {ok} ok, {bad} mismatches");
        assert_eq!(bad, 0, "PV replay did not reproduce solve()'s value");
    }

    #[test]
    #[inline]
    fn every_principal_variation_is_legal_and_its_value_bounded() {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);

        let mut illegal = 0usize;
        let mut oob = 0usize;
        let mut pv: Vec<(equity::Equity, movegen::Play)> = Vec::new();
        let positions = all_positions();
        for (lean, arm_tables) in &both_arms(&kwg, &gc) {
            for (name, pos) in &positions {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                let v = egs.solve(0, &mut None).unwrap();
                egs.collect_pv(0, &mut pv, &mut None).unwrap();

                let a = gc.alphabet();
                let board_pts: i32 = pos.board.iter().map(|&t| a.scaled_score(t).raw()).sum();
                let rack_pts = a.scaled_rack_score(&pos.racks[0]).raw()
                    + a.scaled_rack_score(&pos.racks[1]).raw();
                let cap = 4 * (board_pts + rack_pts) + 10000;
                if v.raw().abs() > cap {
                    oob += 1;
                    println!("VALUE OOB [{name}] lean={lean}: v={} cap={cap}", v.raw());
                }

                let mut board = pos.board.clone();
                let mut racks = pos.racks.clone();
                let mut mover = 0usize;
                let mut prev_pass = false;
                let mut ended = false;
                for (_eq, play) in &pv {
                    match play {
                        movegen::Play::Place {
                            down,
                            lane,
                            idx,
                            word,
                            ..
                        } => {
                            let vocab_view = crate::movegen::Vocab::bare(&kwg).with_tables(None);
                            let snapshot =
                                movegen::BoardSnapshot::new(&board, &gc, &vocab_view, &klv);
                            mg.gen_moves_raw_all_unsorted(
                                &snapshot,
                                &racks[mover],
                                0,
                                movegen::PassPolicy::AsACandidate,
                            )
                            .unwrap();
                            let found = mg.plays.iter().any(|vm| {
                                if let movegen::Play::Place {
                                    down: d2,
                                    lane: l2,
                                    idx: i2,
                                    word: w2,
                                    ..
                                } = &vm.play
                                {
                                    d2 == down && l2 == lane && i2 == idx && w2[..] == word[..]
                                } else {
                                    false
                                }
                            });
                            if !found {
                                illegal += 1;
                                println!("ILLEGAL PV PLAY [{name}] lean={lean} mover={mover}");
                            }
                            apply_place(
                                &gc,
                                &mut board,
                                &mut racks[mover],
                                *down,
                                *lane,
                                *idx,
                                word,
                            );
                            if racks[mover].is_empty() {
                                ended = true;
                            }
                            prev_pass = false;
                        }
                        movegen::Play::Exchange { .. } => {
                            if prev_pass {
                                ended = true;
                            }
                            prev_pass = true;
                        }
                    }
                    mover ^= 1;
                    if ended {
                        break;
                    }
                }
            }
        }
        println!("properties: {illegal} illegal PV plays, {oob} out-of-bounds values");
        assert_eq!(illegal, 0, "a PV play was not legal");
        assert_eq!(oob, 0, "a solve() value exceeded the scaled bound");
    }

    #[test]
    #[inline]
    fn the_scoreless_turns_key_a_position_apart() {
        // none is no key, so a placement's state keys as the position alone;
        // each count of turns keys apart from the others, and so does a pass
        // to answer
        assert_eq!(
            super::Scoreless::Counted {
                passes: 0,
                zeros: 0
            }
            .key(),
            0
        );
        let mut keys = [(1, 1), (2, 2), (1, 2), (0, 1), (5, 5), (6, 6)]
            .map(|(passes, zeros)| super::Scoreless::Counted { passes, zeros }.key())
            .to_vec();
        keys.push(super::Scoreless::Answering.key());
        for (i, &key) in keys.iter().enumerate() {
            assert_ne!(key, 0);
            assert!(keys[i + 1..].iter().all(|&other| other != key), "{i}");
        }
    }

    // the solver's line from the position for the player to move, after these
    // scoreless turns: its value and its moves, each as the tiles it places (a
    // pass as none)
    #[inline]
    fn line_after_scoreless_turns(
        racks: [&[u8]; 2],
        player_idx: u8,
        passes: u16,
        zeros: u16,
    ) -> (equity::Equity, Vec<Vec<u8>>) {
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        egs.init_after_scoreless_turns(&empty_board(), racks, passes, zeros);
        let value = egs.solve(player_idx, &mut None).unwrap();
        let mut pv = Vec::new();
        egs.collect_pv(player_idx, &mut pv, &mut None).unwrap();
        let line = pv
            .into_iter()
            .map(|(_, play)| match play {
                movegen::Play::Exchange { .. } => Vec::new(),
                movegen::Play::Place { word, .. } => word.to_vec(),
            })
            .collect();
        (value, line)
    }

    #[test]
    #[inline]
    fn after_a_phony_taken_back_an_opponent_who_can_only_pass_does_not_end_the_game() {
        // the phony counted a zero alone (no pass, one zero); B alone plays
        // nothing, AT plays out for 4 and twice the B: the line is the pass,
        // then AT, and the game goes on past the pass
        let (value, line) = line_after_scoreless_turns([&[1, 20], &[2]], 1, 0, 1);
        assert_eq!(value, equity::Equity::new(-10_000));
        assert_eq!(line, vec![vec![], vec![1, 20]]);
    }

    #[test]
    #[inline]
    fn after_a_pass_an_opponent_who_can_only_pass_ends_the_game() {
        // the game's last turn a pass (one pass, one zero), whether a pass or
        // a phony taken back where the config counts it as one: B, playing
        // nothing, passes, which answers it and ends the game, each losing
        // their rack (the A and the T are 2, the B 3)
        let (value, line) = line_after_scoreless_turns([&[1, 20], &[2]], 1, 1, 1);
        assert_eq!(value, equity::Equity::new(-1_000));
        assert_eq!(line, vec![Vec::<u8>::new()]);
    }

    #[test]
    #[inline]
    fn a_pass_at_one_scoreless_turn_short_of_the_end_ends_the_game_at_once() {
        // five zeros before the position and the sixth ends the game (English
        // counts to six): B's pass ends it, each losing their rack (the A and
        // the T are 2, the B 3), before AT can be played; one more pass to the
        // count, and a seventh never comes
        let (value, line) = line_after_scoreless_turns([&[1, 20], &[2]], 1, 5, 5);
        assert_eq!(value, equity::Equity::new(-1_000));
        assert_eq!(line, vec![Vec::<u8>::new()]);
        // with four, the last of them no pass, B's pass leaves AT to be played
        // out: as after the phony
        let (value, line) = line_after_scoreless_turns([&[1, 20], &[2]], 1, 0, 4);
        assert_eq!(value, equity::Equity::new(-10_000));
        assert_eq!(line, vec![vec![], vec![1, 20]]);
    }

    #[test]
    #[inline]
    fn a_forced_pass_uses_no_depth() {
        // the other side's Z fits no word, so its every turn is a forced pass:
        // a two-ply search sees the mover's two B plays (no word takes both)
        // to the end, the full value; a pass costing a ply would stop after
        // the first
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let racks: [&[u8]; 2] = [&[2, 2], &[26]]; // B B, Z
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        egs.init(&board, racks);
        let whole = egs.solve(0, &mut None).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut fresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        fresh.init(&board, racks);
        let two = fresh
            .root_search(0, 2, equity::Equity::NEG_INFINITY, equity::Equity::INFINITY)
            .unwrap();
        assert!(two.complete, "a line was cut short at two plies");
        assert_eq!(two.value, whole);
        // the principal variation goes past the pass to the play out
        let mut line = Vec::new();
        fresh.work_buffer.finished = 2;
        fresh.collect_pv(0, &mut line, &mut None).unwrap();
        assert_eq!(line.len(), 3, "the line: a B, the pass, the other B");
    }

    #[test]
    #[inline]
    fn one_more_ply_can_turn_an_endgame_won_or_lost_and_the_solve_goes_past_it() {
        // a pass short of every line's end values the lines it cuts as if both
        // then passed, so it can call a position won that a deeper look finds
        // lost, or lost that it finds won. Of the positions here, some turn so
        // at the very last depth (a state limit never reached makes every
        // depth finish); the solve deepens on until no line is cut and answers
        // exactly (the reference tests check those values)
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let never = super::Limits {
            time: None,
            states: Some(usize::MAX),
            memory: None,
            clock: None,
            stop: None,
        };
        let mut turned = Vec::new();
        let mut solves = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                let finished = heard.clone();
                let listener = move |p: &super::Progress| {
                    if let Some(value) = p.value {
                        finished.lock().unwrap().push((p.depth, value));
                    }
                    Ok(())
                };
                let solved = egs
                    .listening(listener, |egs| egs.solve_within(mover, &never, &mut None))
                    .unwrap();
                assert!(
                    solved.exact,
                    "[{name}] mover {mover}: a limit never reached is exact"
                );
                let value = solved.value.unwrap();
                let depths = heard.lock().unwrap();
                assert_eq!(
                    depths.last().map(|&(_, v)| v),
                    Some(value),
                    "[{name}] mover {mover}: the last depth is the answer"
                );
                solves += 1;
                // won, drawn, or lost from an even lead
                let verdict = |v: equity::Equity| v.raw().signum();
                if depths.len() >= 2 {
                    let (depth, before) = depths[depths.len() - 2];
                    if verdict(before) != verdict(value) {
                        turned.push((name.clone(), mover, depth, before.raw(), value.raw()));
                    }
                }
            }
        }
        println!(
            "{} of {solves} solves turn at their last depth, e.g. {:?}",
            turned.len(),
            &turned[..turned.len().min(4)]
        );
        assert!(!turned.is_empty(), "no position turns at its last depth");
    }

    #[test]
    #[inline]
    fn an_unlimited_solve_deepens_by_two() {
        // a solve with no limit, or a memory limit alone, finishes depth 1,
        // depth 2, and then every second depth (perhaps an odd one last); a
        // time or state limit makes it finish each depth; the two agree on the
        // value
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        // limits never reached: memory alone, states, and time
        let memory = super::Limits {
            time: None,
            states: None,
            memory: Some(super::MemoryLimit {
                bytes: usize::MAX,
                held: || 0,
                reserved: None,
            }),
            clock: None,
            stop: None,
        };
        let states = super::Limits {
            time: None,
            states: Some(usize::MAX),
            memory: None,
            clock: None,
            stop: None,
        };
        let time = super::Limits {
            time: Some(std::time::Duration::from_secs(3600)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        let mut skipped = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                let mut depths = Vec::new();
                let mut values = Vec::new();
                for limits in [&super::Limits::NONE, &memory, &states, &time] {
                    let vocab = crate::movegen::Vocab::bare(&kwg);
                    let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                    let finished = heard.clone();
                    let listener = move |p: &super::Progress| {
                        if p.value.is_some() {
                            finished.lock().unwrap().push(p.depth);
                        }
                        Ok(())
                    };
                    egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                    let solved =
                        egs.listening(listener, |egs| egs.solve_within(mover, limits, &mut None));
                    values.push(solved.unwrap().value);
                    depths.push(heard.lock().unwrap().clone());
                }
                assert!(
                    values.iter().all(|&v| v == values[0]),
                    "[{name}] the values differ: {values:?}"
                );
                let free = &depths[0];
                assert_eq!(&depths[1], free, "[{name}] a memory limit alone as none");
                for every in &depths[2..] {
                    assert!(
                        every.iter().enumerate().all(|(i, &d)| d as usize == i + 1),
                        "[{name}] with a time or state limit, every depth: {every:?}"
                    );
                }
                for (i, pair) in free.windows(2).enumerate() {
                    let step = pair[1] - pair[0];
                    assert!(
                        if i == 0 {
                            pair == [1, 2]
                        } else {
                            step == 2 || (step == 1 && i + 2 == free.len())
                        },
                        "[{name}] with no limit: {free:?}"
                    );
                }
                skipped += usize::from(free.len() < depths[2].len());
            }
        }
        assert!(skipped > 0, "no solve went deep enough to skip a depth");
    }

    #[test]
    #[inline]
    fn a_solve_to_a_depth_answers_as_the_whole_solve_did_there() {
        // a solve no deeper than a depth makes the passes the whole solve
        // makes up to it and answers the value of the last, not exact, as the
        // whole solve went on past it; from the whole solve's last pass on, it
        // is the whole solve. Under a state limit never reached every depth is
        // a pass; under none, the depths past the second are every other one,
        // and a depth between two of them is no pass of the whole solve
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let never = super::Limits {
            time: None,
            states: Some(usize::MAX),
            memory: None,
            clock: None,
            stop: None,
        };
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let (mut cut, mut whole_again) = (0usize, 0usize);
        for (name, pos) in all_positions() {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            for mover in 0..2u8 {
                for limits in [&never, &super::Limits::NONE] {
                    let mut egs =
                        EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                    egs.init(&pos.board, racks);
                    let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                    let finished = heard.clone();
                    let listener = move |p: &super::Progress| {
                        if let Some(value) = p.value {
                            finished.lock().unwrap().push((p.depth, value));
                        }
                        Ok(())
                    };
                    let whole = (egs
                        .listening(listener, |egs| egs.solve_within(mover, limits, &mut None)))
                    .unwrap();
                    let passes = heard.lock().unwrap().clone();
                    let last = passes.last().unwrap().0;
                    for depth in 1..=last + 1 {
                        let mut egs =
                            EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                        egs.init(&pos.board, racks);
                        let to = egs
                            .solve_within_to_depth(
                                mover,
                                std::num::NonZeroU8::new(depth.cast_unsigned()).unwrap(),
                                limits,
                                &mut None,
                            )
                            .unwrap();
                        let got = (to.value, to.depth, to.exact);
                        let case = format!("[{name}] mover {mover}, to depth {depth}");
                        if depth >= last {
                            assert_eq!(got, (whole.value, whole.depth, whole.exact), "{case}");
                            whole_again += 1;
                        } else if let Some(&(_, value)) = passes.iter().find(|&&(d, _)| d == depth)
                        {
                            assert_eq!(got, (Some(value), depth, false), "{case}");
                            cut += 1;
                        }
                    }
                }
            }
        }
        assert!(cut > 0, "no depth cut a line short");
        assert!(whole_again > 0);
    }

    #[test]
    #[inline]
    fn a_memory_stop_answers_from_a_finished_depth() {
        // a memory limit alone skips the odd depths past the second, so a
        // solve it stops must answer from the deepest finished depth, not the
        // one before the stopped one. Here the memory reads past the limit
        // from a chosen look on: at a table growth, within a pass, or after
        // one
        static LOOKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        use std::sync::atomic::Ordering::Relaxed;
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let limits = super::Limits {
            time: None,
            states: None,
            memory: Some(super::MemoryLimit {
                bytes: usize::MAX / 2,
                held: || {
                    if LOOKS.fetch_add(1, Relaxed) >= FROM.load(Relaxed) {
                        usize::MAX
                    } else {
                        0
                    }
                },
                reserved: None,
            }),
            clock: None,
            stop: None,
        };
        // five-tile racks of a few letters (A B H S T), so passes last long
        // enough to be stopped within: from the first look, in a generation;
        // from the 64th, past the second depth
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let racks = [vec![1u8, 1, 2, 8, 20], vec![1u8, 2, 8, 19, 20]];
        let mut stopped_late = 0usize;
        for from in [1usize, 64] {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let finished = heard.clone();
            let listener = move |p: &super::Progress| {
                if let Some(value) = p.value {
                    finished.lock().unwrap().push((p.depth, value));
                }
                Ok(())
            };
            egs.init(&board, [&racks[0][..], &racks[1][..]]);
            LOOKS.store(0, Relaxed);
            FROM.store(from, Relaxed);
            let solved = egs
                .listening(listener, |egs| egs.solve_within(0, &limits, &mut None))
                .unwrap();
            if solved.exact {
                continue;
            }
            // the depth is the deepest that finished, and the value is that
            // depth's unless the stopped pass found a move worth more
            let heard = heard.lock().unwrap();
            let Some(&(depth, value)) = heard.last() else {
                assert!(
                    solved.out_of_memory_in_moves && solved.depth == 0 && solved.value.is_none(),
                    "from look {from}: stopped before a depth finished, in a generation"
                );
                continue;
            };
            assert!(
                solved.depth == depth
                    && (solved.value == Some(value)
                        || solved.partway.is_some_and(|stopped| stopped > depth)),
                "from look {from}: the answer is the deepest depth that finished: {heard:?}, \
                 answered {:?} at {} (partway {:?})",
                solved.value,
                solved.depth,
                solved.partway
            );
            stopped_late += usize::from(solved.depth >= 2);
        }
        assert!(
            stopped_late > 0,
            "no solve was stopped after its second depth"
        );
    }

    #[test]
    #[inline]
    fn stopping_in_the_second_pass_can_change_the_answer() {
        // a state limit that stops the second pass gives the first pass's best
        // and value, or another move at its two-ply value, which must beat the
        // best's; the line starts with the answer. Fresh solvers check the
        // two-ply values
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let fresh = |pos: &Position| {
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            egs
        };
        let states = |cap: usize| super::Limits {
            time: None,
            states: Some(cap),
            memory: None,
            clock: None,
            stop: None,
        };
        // a placing move's two-ply value, on a fresh solver
        let at_two = |pos: &Position, mover: u8, play: &movegen::Play| {
            let mut egs = fresh(pos);
            egs.reset_position();
            egs.generate(0, mover, false).unwrap();
            let candidate = egs.work_buffer.lists[0]
                .iter()
                .find(|candidate| candidate.play == *play)
                .map(|candidate| (candidate.valuation, candidate.plays_out))
                .unwrap();
            if candidate.1 {
                return candidate.0;
            }
            egs.place(mover, play);
            let reply = egs
                .negamax_eval(
                    1,
                    mover ^ 1,
                    1,
                    equity::Equity::NEG_INFINITY,
                    equity::Equity::INFINITY,
                    super::Scoreless::Counted {
                        passes: 0,
                        zeros: 0,
                    },
                )
                .unwrap();
            candidate.0 - reply.value
        };
        let mut proved = 0usize;
        let mut kept = 0usize;
        let picked = [
            ("one-side-pass (board AT; p0=[B] p1=[B])", 0u8),
            ("rand#0", 1),
            ("rand#7", 1),
            ("rand#117", 1),
        ];
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                if !picked.contains(&(&name[..], mover)) {
                    continue;
                }
                // the depth, the table's size, and the nodes after each pass
                // of a solve nothing stops (a state limit never reached, so
                // every depth)
                let mut egs = fresh(&pos);
                let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                let seen = heard.clone();
                let listener = move |p: &super::Progress| {
                    if p.value.is_some() {
                        seen.lock().unwrap().push((p.depth, p.held, p.nodes));
                    }
                    Ok(())
                };
                let full = egs
                    .listening(listener, |egs| {
                        egs.solve_within(mover, &states(usize::MAX), &mut None)
                    })
                    .unwrap();
                let passes = heard.lock().unwrap().clone();
                assert!(
                    (passes.iter().enumerate()).all(|(i, &(depth, _, _))| depth as usize == i + 1),
                    "[{name}] every depth: {passes:?}"
                );
                let ((h1, nodes), h2) = match passes[..] {
                    [(_, h1, nodes), (_, h2, _), ..] => ((h1, nodes), h2),
                    _ => continue,
                };
                // the first pass finishes whatever the limit, even with the
                // table past it from the solve before
                let again = egs.solve_within(mover, &states(1), &mut None).unwrap();
                assert_eq!(again.value, full.value, "[{name}] the first pass finished");
                // stopped at the second pass's first node: the first pass's
                // best
                let mut egs = fresh(&pos);
                let first = egs.solve_within(mover, &states(h1), &mut None).unwrap();
                assert_eq!(egs.searched(), nodes, "[{name}] no node past the pass");
                let mut line = Vec::new();
                egs.collect_pv(mover, &mut line, &mut None).unwrap();
                let Some((_, best)) = line.first().cloned() else {
                    continue;
                };
                assert!(
                    !first.exact && first.depth == 1,
                    "[{name}] stopped after one ply"
                );
                for cap in h1 + 1..=h2 {
                    let mut egs = fresh(&pos);
                    let held = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                    let saw = held.clone();
                    let listener = move |p: &super::Progress| {
                        if p.value.is_none() {
                            saw.lock().unwrap().push(p.held);
                        }
                        Ok(())
                    };
                    let solved = egs
                        .listening(listener, |egs| {
                            egs.solve_within(mover, &states(cap), &mut None)
                        })
                        .unwrap();
                    // it stops at the first node to see the table at the limit
                    let held = held.lock().unwrap();
                    assert!(
                        held[..held.len() - 1].iter().all(|&h| h < cap),
                        "[{name}] cap {cap}: past the limit"
                    );
                    if solved.exact || solved.depth != 1 {
                        continue;
                    }
                    egs.collect_pv(mover, &mut line, &mut None).unwrap();
                    let (value, play) = line.first().cloned().unwrap();
                    assert_eq!(
                        Some(value),
                        solved.value,
                        "[{name}] the line's value is the answer's"
                    );
                    if play == best {
                        assert_eq!(
                            (solved.value, solved.partway),
                            (first.value, None),
                            "[{name}] the first pass's answer"
                        );
                        kept += 1;
                        continue;
                    }
                    assert_eq!(
                        solved.partway,
                        Some(2),
                        "[{name}] cap {cap}: the pass stopped"
                    );
                    if let (movegen::Play::Place { .. }, movegen::Play::Place { .. }) =
                        (&play, &best)
                    {
                        let proven = at_two(&pos, mover, &play);
                        assert_eq!(
                            Some(proven),
                            solved.value,
                            "[{name}] cap {cap}: the move's value at two plies"
                        );
                        assert!(
                            at_two(&pos, mover, &best) < proven,
                            "[{name}] cap {cap}: above the first pass's best at two plies"
                        );
                        // with the window's floor at that value, the move is
                        // only bounded there, so not proved
                        let mut egs = fresh(&pos);
                        egs.root_search(
                            mover,
                            1,
                            equity::Equity::NEG_INFINITY,
                            equity::Equity::INFINITY,
                        )
                        .unwrap();
                        egs.work_buffer.root_best = egs.work_buffer.pass_best;
                        egs.work_buffer.proven = None;
                        egs.root_search(mover, 2, proven, equity::Equity::INFINITY)
                            .unwrap();
                        assert!(
                            (egs.work_buffer.proven).is_none_or(|(_, value)| value > proven),
                            "[{name}] cap {cap}: a bound proved"
                        );
                    }
                    proved += 1;
                }
            }
        }
        println!("stopped in the second pass: {proved} proved another move, {kept} kept the first");
        assert!(proved > 0 && kept > 0);
    }

    #[test]
    #[inline]
    fn a_proof_needs_the_best_first_and_an_open_window() {
        // after the first pass (its best, the table's move, searched first),
        // the second records a later move that beats it at two plies when the
        // window is open above; not when the first move searched is another
        // one, nor when the window closes just above the first move's value
        // (the later move then fails high: a bound, not a value)
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        // the second pass, at two plies after a first, with the first pass's
        // best as given (or as found), in a window; what the pass recorded
        let second_pass = |pos: &Position,
                           mover: u8,
                           best: Option<u16>,
                           alpha: equity::Equity,
                           beta: equity::Equity| {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            egs.root_search(
                mover,
                1,
                equity::Equity::NEG_INFINITY,
                equity::Equity::INFINITY,
            )
            .unwrap();
            let found = egs.work_buffer.pass_best;
            egs.work_buffer.root_best = best.unwrap_or(found);
            egs.work_buffer.proven = None;
            egs.root_search(mover, 2, alpha, beta).unwrap();
            (found, egs.work_buffer.proven)
        };
        let mut tried = 0usize;
        for (name, pos) in all_positions() {
            for mover in 0..2u8 {
                let (found, open) = second_pass(
                    &pos,
                    mover,
                    None,
                    equity::Equity::NEG_INFINITY,
                    equity::Equity::INFINITY,
                );
                let Some((later, value)) = open else {
                    continue;
                };
                assert_ne!(later, found, "[{name}] a later move, not the first");
                // the first move's two-ply value: a window around it keeps it
                // exact and the later move above it failing high
                let vocab = crate::movegen::Vocab::bare(&kwg);
                let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
                let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
                egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
                egs.root_search(
                    mover,
                    1,
                    equity::Equity::NEG_INFINITY,
                    equity::Equity::INFINITY,
                )
                .unwrap();
                egs.work_buffer.root_best = super::NO_PLAY;
                let first = {
                    egs.reset_position();
                    egs.generate(0, mover, false).unwrap();
                    order_ply(&mut egs, 0, super::NO_PLAY);
                    let candidate = egs.work_buffer.lists[0]
                        .iter()
                        .find(|candidate| candidate.index == found)
                        .unwrap();
                    let (play, valuation, plays_out) = (
                        candidate.play.clone(),
                        candidate.valuation,
                        candidate.plays_out,
                    );
                    if plays_out {
                        valuation
                    } else {
                        egs.place(mover, &play);
                        let reply = egs
                            .negamax_eval(
                                1,
                                mover ^ 1,
                                1,
                                equity::Equity::NEG_INFINITY,
                                equity::Equity::INFINITY,
                                super::Scoreless::Counted {
                                    passes: 0,
                                    zeros: 0,
                                },
                            )
                            .unwrap();
                        valuation - reply.value
                    }
                };
                assert!(
                    value > first,
                    "[{name}] recorded above the first pass's best"
                );
                assert_eq!(
                    second_pass(
                        &pos,
                        mover,
                        Some(super::NO_PLAY),
                        equity::Equity::NEG_INFINITY,
                        equity::Equity::INFINITY
                    )
                    .1,
                    None,
                    "[{name}] the first move searched is not the first pass's best"
                );
                assert_eq!(
                    second_pass(
                        &pos,
                        mover,
                        None,
                        first - super::LEAST_STEP,
                        first + super::LEAST_STEP
                    )
                    .1,
                    None,
                    "[{name}] the later move fails high in a window closing above the first"
                );
                assert!(
                    second_pass(
                        &pos,
                        mover,
                        None,
                        first - super::LEAST_STEP,
                        equity::Equity::INFINITY
                    )
                    .1
                    .is_some_and(|(_, v)| v > first),
                    "[{name}] the window open above records a later move"
                );
                tried += 1;
            }
        }
        println!("a second pass proving a later move: {tried} positions tried");
        assert!(tried > 0);
    }

    // the exact value of a move from the position to solve, its reply searched
    // deeper than any line of these racks, on the solver given (a fresh one)
    #[inline]
    fn move_value(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        mover: u8,
        play: &movegen::Play,
    ) -> equity::Equity {
        egs.reset_position();
        egs.generate(0, mover, false).unwrap();
        let (valuation, after) = match play {
            movegen::Play::Exchange { .. } => (equity::Equity::ZERO, super::Scoreless::Answering),
            movegen::Play::Place { .. } => {
                let candidate = egs.work_buffer.lists[0]
                    .iter()
                    .find(|candidate| candidate.play == *play)
                    .unwrap();
                if candidate.plays_out {
                    return candidate.valuation;
                }
                let counted = super::Scoreless::Counted {
                    passes: 0,
                    zeros: 0,
                };
                (candidate.valuation, counted)
            }
        };
        egs.place(mover, play);
        let reply = egs
            .negamax_eval(
                1,
                mover ^ 1,
                20,
                equity::Equity::NEG_INFINITY,
                equity::Equity::INFINITY,
                after,
            )
            .unwrap();
        assert!(reply.complete, "a line was cut short");
        egs.unplace(mover, play);
        valuation - reply.value
    }

    #[test]
    #[inline]
    fn the_solved_move_is_a_best_one() {
        // with no limit, the move solved_move gives is worth the solve's value
        let gc = game_config::make_english_game_config();
        let kwg_bytes = tiny_kwg_bytes();
        let kwg =
            std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap());
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let fresh = |pos: &Position| {
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            egs.init(&pos.board, [&pos.racks[0][..], &pos.racks[1][..]]);
            egs
        };
        let mut solved = 0usize;
        for (name, pos) in all_positions()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| [95, 135, 197, 205].contains(i))
            .map(|(_, named)| named)
        {
            for mover in 0..2u8 {
                let exact = fresh(&pos).solve(mover, &mut None).unwrap();
                let play = fresh(&pos)
                    .solved_move(mover, &super::Limits::NONE, &mut None)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    move_value(&mut fresh(&pos), mover, &play),
                    exact,
                    "[{name}] mover {mover}: a best move"
                );
                solved += 1;
            }
        }
        assert!(solved > 0);
    }

    // a position with tiles in the bag for solve_peg, the mover first to move,
    // under RandomDraws
    fn bag_position(
        board: &[u8],
        mover_rack: &[u8],
        unseen_tally: &[u8],
        bag_size: usize,
        score_diff: equity::Equity,
    ) -> super::PegBagPosition {
        super::PegBagPosition {
            mover: 0,
            board: board.to_vec(),
            mover_rack: mover_rack.to_vec(),
            unseen_tally: unseen_tally.to_vec(),
            bag_size,
            score_diff,
            scoreless: [0, 0],
            exchanges: [0, 0],
            model: super::PegModel::RandomDraws,
            opponent_known: Vec::new(),
        }
    }

    fn moves_rows(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        progress: &mut super::PegBagProgress,
        result: &super::PegBagResult,
        limits: &super::Limits,
    ) -> Vec<super::PegBagRows> {
        let (splits, _) = progress.splits();
        (result.moves.iter())
            .map(|valued| {
                (egs.peg_bag_rows(progress, &valued.play, 0..splits, limits))
                    .unwrap()
                    .unwrap()
            })
            .collect()
    }

    fn uncut_peg(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        position: super::PegBagPosition,
    ) -> crate::error::Returns<Result<super::PegBagResult, super::PegUnsupported>> {
        let choices = super::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: false,
            mover_unknown: 0,
            roots: super::PegBagRoots::Every,
        };
        let mut progress = super::PegBagProgress::new(&egs.game_config, position, choices)?;
        egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[])
    }

    fn solve_peg_rows(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        position: super::PegBagPosition,
    ) -> (super::PegBagResult, Vec<super::PegBagRows>) {
        let mut progress = super::PegBagProgress::new(
            &egs.game_config,
            position,
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: false,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let result = (egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]))
            .unwrap()
            .unwrap();
        let rows = moves_rows(egs, &mut progress, &result, &super::Limits::NONE);
        (result, rows)
    }

    #[test]
    fn a_bag_search_of_an_empty_bag_is_the_endgame() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0; gc.alphabet().len() as usize];
        for tile in [5, 8, 19] {
            unseen_tally[tile] += 1;
        }
        let mover_rack = [1, 20];
        let position = bag_position(&board, &mover_rack, &unseen_tally, 0, equity::Equity::ZERO);
        let peg = uncut_peg(&mut egs, position).unwrap().unwrap();
        egs.init(&board, [&mover_rack[..], &[5, 8, 19][..]]);
        let value = egs
            .evaluate(0, &super::Limits::NONE, &mut None)
            .unwrap()
            .value
            .unwrap();
        assert_eq!(peg.expected_margin, value);
        assert_eq!(
            peg.win_pct,
            match value.raw().signum() {
                1 => 1.0,
                0 => 0.5,
                _ => 0.0,
            }
        );
    }

    #[test]
    fn a_bag_search_with_cuts_answers_the_same() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0; gc.alphabet().len() as usize];
        for tile in [5, 8, 19, 20, 1] {
            unseen_tally[tile] += 1;
        }
        for (rack, bag) in [(&[1, 20][..], 2), (&[5, 1, 20][..], 3)] {
            for estimates in [false, true] {
                let position = bag_position(&board, rack, &unseen_tally, bag, equity::Equity::ZERO);
                let mut answers = Vec::new();
                for (cuts, threads) in [(false, 1), (true, 1), (true, 3)] {
                    let choices = super::PegBagChoices {
                        part: (0, 1),
                        estimates,
                        cuts,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    };
                    let progress = super::PegBagProgress::new(&gc, position.clone(), choices);
                    let mut progress = progress.unwrap();
                    let result =
                        (egs.resume_peg(&mut progress, &super::Limits::NONE, threads, &[]))
                            .unwrap()
                            .unwrap();
                    answers.push((result.best_move, result.win_pct, result.expected_margin));
                }
                assert!(
                    answers[0] == answers[1] && answers[0] == answers[2],
                    "rack {rack:?} estimates {estimates}"
                );
            }
        }
    }

    #[test]
    fn a_renewed_bag_search_answers_as_a_new_one() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0; gc.alphabet().len() as usize];
        for tile in [5, 8, 19, 20, 1] {
            unseen_tally[tile] += 1;
        }
        let choices = || super::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: true,
            mover_unknown: 0,
            roots: super::PegBagRoots::Every,
        };
        let limited = super::Limits {
            time: None,
            states: None,
            memory: Some(super::MemoryLimit {
                bytes: usize::MAX,
                held: || 0,
                reserved: None,
            }),
            clock: None,
            stop: None,
        };
        let answer = |result: super::PegBagResult| {
            let moves = (result.moves.into_iter())
                .map(|m| (m.play, m.win_pct, m.expected_margin, m.exact, m.cut))
                .collect::<Vec<_>>();
            let best = (result.best_move, result.win_pct, result.expected_margin);
            (best, result.exact, moves)
        };
        for limits in [&super::Limits::NONE, &limited] {
            let mut renewed = None;
            for (rack, bag) in [(&[1, 20][..], 2), (&[5, 1, 20][..], 3), (&[1, 20][..], 2)] {
                let position = bag_position(&board, rack, &unseen_tally, bag, equity::Equity::ZERO);
                let mut fresh = super::PegBagProgress::new(&gc, position.clone(), choices());
                let want = egs.resume_peg(fresh.as_mut().unwrap(), limits, 1, &[]);
                if let Some(progress) = renewed.as_mut() {
                    super::PegBagProgress::renew(progress, &gc, position, choices()).unwrap();
                } else {
                    renewed = Some(super::PegBagProgress::new(&gc, position, choices()).unwrap());
                }
                let got = egs.resume_peg(renewed.as_mut().unwrap(), limits, 1, &[]);
                let (got, want) = (got.unwrap().unwrap(), want.unwrap().unwrap());
                assert!(answer(got) == answer(want), "rack {rack:?}");
            }
        }
    }

    #[test]
    fn a_bag_search_with_an_empty_bag_answers_as_the_endgame() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        for (other, rack) in [
            (&[1u8, 2, 8][..], &[1u8, 20, 8][..]),
            (&[1, 1, 20], &[2, 1, 8]),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in other {
                unseen_tally[tile as usize] += 1;
            }
            own.init_after_scoreless_turns(&board, [rack, other], 0, 0);
            let value = own.solve(0, &mut None).unwrap();
            for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
                for lead in [e(0), e(-3000), e(5000)] {
                    let mut position = bag_position(&board, rack, &unseen_tally, 0, lead);
                    position.model = model.clone();
                    let result = uncut_peg(&mut egs, position).unwrap().unwrap();
                    assert!(result.exact);
                    assert_eq!(result.expected_margin, value + lead);
                }
            }
        }
    }

    #[test]
    fn a_bag_search_over_one_split_answers_the_same_with_cuts() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let mut cut = 0;
        for (unseen, bag_size, rack) in [
            (&[1u8, 2, 8][..], 0, &[1u8, 20, 8][..]),
            (&[1, 1, 20], 0, &[2, 1, 8]),
            (&[1, 1, 1], 1, &[2, 8, 20]),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            for lead in [e(0), e(-3000), e(5000)] {
                let mut position = bag_position(&board, rack, &unseen_tally, bag_size, lead);
                position.model = super::PegModel::InfoSets;
                let uncut = uncut_peg(&mut egs, position.clone()).unwrap().unwrap();
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let result = (egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]))
                    .unwrap()
                    .unwrap();
                assert!(result.exact);
                cut += result.moves.iter().filter(|row| row.cut).count();
                assert!(result.best_move == uncut.best_move);
                assert_eq!(result.win_pct, uncut.win_pct);
                assert_eq!(result.expected_margin, uncut.expected_margin);
            }
        }
        assert!(cut > 0);
    }

    #[test]
    fn a_bag_search_over_many_splits_answers_the_same_with_cuts() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let mut cut = 0;
        for (unseen, rack) in [
            (&[1u8, 2, 8][..], &[1u8, 20, 8][..]),
            (&[1, 1, 20, 8], &[2, 1, 8]),
            (&[2, 8, 20, 20], &[1, 8]),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            for lead in [e(0), e(-3000), e(5000)] {
                let mut position = bag_position(&board, rack, &unseen_tally, 1, lead);
                position.model = super::PegModel::InfoSets;
                let uncut = uncut_peg(&mut egs, position.clone()).unwrap().unwrap();
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let result = (egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]))
                    .unwrap()
                    .unwrap();
                assert!(result.exact);
                cut += result.moves.iter().filter(|row| row.cut).count();
                assert!(result.best_move == uncut.best_move);
                assert_eq!(result.win_pct, uncut.win_pct);
                assert_eq!(result.expected_margin, uncut.expected_margin);
                for row in result.moves.iter().filter(|row| !row.cut) {
                    let same = uncut.moves.iter().find(|other| other.play == row.play);
                    let same = same.unwrap();
                    assert_eq!(row.win_pct, same.win_pct);
                    assert_eq!(row.expected_margin, same.expected_margin);
                }
            }
        }
        assert!(cut > 0);
    }

    #[test]
    fn a_bag_search_marks_its_cut_rows() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0; gc.alphabet().len() as usize];
        for tile in [5, 8, 19, 20, 1] {
            unseen_tally[tile] += 1;
        }
        let position = bag_position(&board, &[5, 1, 20], &unseen_tally, 3, equity::Equity::ZERO);
        let mut rows = |estimates: bool, cuts: bool, limits: &super::Limits| {
            let choices = super::PegBagChoices {
                part: (0, 1),
                estimates,
                cuts,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            };
            let mut progress = super::PegBagProgress::new(&gc, position.clone(), choices).unwrap();
            (egs.resume_peg(&mut progress, limits, 1, &[]))
                .unwrap()
                .unwrap();
            (progress.answer_moves(0..usize::MAX).into_iter())
                .map(|row| {
                    (
                        row.play,
                        row.win_pct,
                        row.expected_margin,
                        row.exact,
                        row.cut,
                    )
                })
                .collect::<Vec<_>>()
        };
        let timed = super::Limits {
            time: Some(std::time::Duration::MAX),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        for estimates in [false, true] {
            for limits in [&super::Limits::NONE, &timed] {
                let cut = rows(estimates, true, limits);
                for (_, _, margin, exact, is_cut) in &cut {
                    assert_eq!(margin.is_none(), *is_cut);
                    assert!(!(*is_cut && *exact));
                }
                let whole = rows(estimates, false, limits);
                assert!(whole.iter().all(|row| !row.4 && row.2.is_some()));
            }
        }
    }

    #[test]
    fn a_bag_search_can_restrict_only_its_first_play() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mover_rack = [1, 20]; // AT
        let mut unseen_tally = vec![0; gc.alphabet().len() as usize];
        for tile in [5, 8, 19, 20] {
            unseen_tally[tile] += 1;
        }
        let position = bag_position(&board, &mover_rack, &unseen_tally, 2, equity::Equity::ZERO);
        let (whole, _) = solve_peg_rows(&mut egs, position.clone());
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        assert!(whole.exact);
        assert!(whole.best_move.as_ref().is_some_and(|play| play != &pass));
        let expected = whole.moves.iter().find(|move_| move_.play == pass).unwrap();

        let mut state = crate::game_state::GameState::new(&gc);
        state.board_tiles.copy_from_slice(&board);
        state.players[0].rack.extend_from_slice(&mover_rack);
        let klv = crate::klv::Klv::<kwg::Node24>::empty().unwrap();
        let roots = super::RootMoves::checked(
            &movegen::BoardSnapshot::new(
                &board,
                &gc,
                &crate::movegen::Vocab::bare(&kwg).with_tables(None),
                &klv,
            ),
            &state,
            vec![pass.clone()],
            &mut crate::play_scorer::PlayScorer::new(),
        )
        .unwrap();
        let choices = super::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: true,
            mover_unknown: 0,
            roots: super::PegBagRoots::Only(roots),
        };
        let mut progress = super::PegBagProgress::new(&gc, position, choices).unwrap();
        let selected = egs
            .resume_peg(&mut progress, &super::Limits::NONE, 1, &[])
            .unwrap()
            .unwrap();
        assert!(selected.exact);
        assert!(selected.best_move == Some(pass.clone()));
        assert_eq!(selected.moves.len(), 1);
        assert!(selected.moves[0].play == pass);
        assert_eq!(Some(selected.expected_margin), expected.expected_margin);
        assert_eq!(selected.win_pct, expected.win_pct);
    }

    // cells for a bag search's moves and splits that cannot be held (a count
    // past counting, or past what can be allocated) are an error, not a failed
    // allocation; those that can, made
    #[test]
    #[inline]
    fn cells_a_bag_search_cannot_hold_are_refused() {
        for n in [None, Some(usize::MAX), Some(isize::MAX as usize / 2)] {
            let message = super::cells_of(n, 0u64).unwrap_err().to_string();
            assert!(message.contains("more than it can hold"), "{message}");
        }
        assert_eq!(super::cells_of(Some(3), 7u8).unwrap(), [7, 7, 7]);
    }

    // a bag search split into n parts, each solved on its own: each move's
    // rows of all the parts together are the whole search's rows, and weighed
    // by their deals give its chance to win and mean margin; so for a part
    // count past the splits too, some parts then given none
    #[test]
    #[inline]
    fn a_bag_search_in_parts_merges_into_the_whole() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        unseen_tally[1] = 2; // A
        unseen_tally[8] = 1; // H
        unseen_tally[19] = 1; // S
        unseen_tally[20] = 2; // T
        let solve = |part: Option<(usize, usize)>| {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let position = bag_position(&board, &[5, 20], &unseen_tally, 2, equity::Equity::ZERO);
            let choices = super::PegBagChoices {
                part: part.unwrap_or((0, 1)),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            };
            let mut progress = super::PegBagProgress::new(&gc, position, choices).unwrap();
            if let Some((k, n)) = part {
                assert_eq!(progress.part_of(), (k, n));
            }
            let result = (egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]))
                .unwrap()
                .unwrap();
            let rows = moves_rows(&mut egs, &mut progress, &result, &super::Limits::NONE);
            (result, rows)
        };
        let (whole, whole_rows) = solve(None);
        assert!(whole.exact);
        let key = |play: &movegen::Play| match play {
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                score,
            } => Some((*down, *lane, *idx, word[..].to_vec(), *score)),
            movegen::Play::Exchange { tiles } => (!tiles.is_empty())
                .then(|| (false, -1, -1, tiles[..].to_vec(), equity::Equity::ZERO)),
        };
        let splits = whole_rows[0].hypotheses.len();
        assert!(splits > 1, "{splits} splits");
        for n in [2, splits + 1] {
            let mut rows = fash::MyHashMap::default();
            for k in 0..n {
                let (part, part_rows) = solve(Some((k, n)));
                assert!(part.exact, "part {k} of {n}");
                for (valued, own) in part.moves.iter().zip(&part_rows) {
                    let at = rows.entry(key(&valued.play)).or_insert_with(Vec::new);
                    for (row, &win) in own.hypotheses.iter().zip(own.wins.iter()) {
                        at.push((row.clone(), win));
                    }
                }
            }
            assert_eq!(rows.len(), whole.moves.len(), "{n} parts");
            for (valued, own) in whole.moves.iter().zip(&whole_rows) {
                let mut merged = rows.remove(&key(&valued.play)).unwrap();
                let mut want = (own.hypotheses.iter().cloned())
                    .zip(own.wins.iter().copied())
                    .collect::<Vec<_>>();
                merged.sort_by(|a, b| a.0.cmp(&b.0));
                want.sort_by(|a, b| a.0.cmp(&b.0));
                assert_eq!(merged.len(), want.len(), "{n} parts");
                let (mut deals, mut won, mut margin) = (0u64, 0.0f64, 0.0f64);
                for ((row, win), (want_row, want_win)) in merged.iter().zip(&want) {
                    assert_eq!(row, want_row, "{n} parts");
                    assert_eq!(win, want_win, "{n} parts");
                    deals += row.1;
                    won += row.1 as f64 * win;
                    margin += row.1 as f64 * f64::from(row.2.raw());
                }
                assert!(
                    (won / deals as f64 - valued.win_pct).abs() < 1e-9,
                    "{n} parts"
                );
                assert!(
                    (margin / deals as f64 - f64::from(valued.expected_margin.unwrap().raw()))
                        .abs()
                        <= 1.0,
                    "{n} parts"
                );
            }
        }
    }

    #[test]
    #[inline]
    fn a_pool_gives_a_rack_no_deal_holds_every_move_the_walk_does() {
        // both B are ours, but the opponent, blind to our tiles, may picture
        // one in the bag and draw it: a rack of B with three unseen tiles,
        // which can play BATH below AT making AH; the pool must give such a
        // rack every move the walk does, which a debug build checks lane by
        // lane, and a few thousand positions reach such racks
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        unseen_tally[1] = 2; // A
        unseen_tally[8] = 1; // H
        unseen_tally[19] = 1; // S
        unseen_tally[20] = 2; // T
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut position = bag_position(&board, &[2, 2], &unseen_tally, 2, equity::Equity::ZERO);
        position.model = super::PegModel::InfoSets;
        let few = super::Limits {
            time: None,
            states: Some(20_000),
            memory: None,
            clock: None,
            stop: None,
        };
        let result = egs
            .solve_peg(
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
                &few,
                1,
                &[],
            )
            .unwrap()
            .unwrap();
        assert!(!result.moves.is_empty());
    }

    #[test]
    #[inline]
    fn a_search_with_seven_in_the_bag_keeps_its_time_through_exchanges() {
        // seven in the bag makes exchanges legal, and a line of exchanges ends
        // on scoreless turns without an endgame, where the search read its
        // clock: once the first move had a value, such a search ran on past
        // its time. Our B has three placements and every other tile, ours and
        // unseen, none, so the first move is valued at once (the opponent
        // holds one tile, the bag the other seven) and the exchanges after it
        // must stop at the time
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [3, 4, 5, 6, 7, 9, 11, 13] {
            unseen_tally[tile] = 1; // C D E F G I K M
        }
        let rack = [2, 10, 17, 22, 23, 24, 26]; // B J Q V W X Z
        let limits = super::Limits {
            time: Some(std::time::Duration::from_millis(16)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let mut position = bag_position(&board, &rack, &unseen_tally, 7, equity::Equity::ZERO);
            position.model = model;
            let t0 = std::time::Instant::now();
            let result = egs
                .solve_peg(
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                    &limits,
                    1,
                    &[],
                )
                .unwrap()
                .unwrap();
            let took = t0.elapsed();
            assert!(
                took < std::time::Duration::from_secs(5),
                "a search of 16 ms took {took:?}"
            );
            assert!(!result.exact);
        }
    }

    #[test]
    #[inline]
    fn a_search_stops_at_its_time_before_its_first_move_has_a_value() {
        // nine in the bag: our B plays one tile and draws one, which leaves
        // eight, so exchanges lie below every move, the first included; a
        // search that waited for its first move's value before any limit could
        // stop it ran on past its time. It stops at the time, answering no
        // move
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [3, 4, 5, 6, 7, 9, 11, 13, 14, 15] {
            unseen_tally[tile] = 1; // C D E F G I K M N O
        }
        let rack = [2, 10, 17, 22, 23, 24, 26]; // B J Q V W X Z
        let limits = super::Limits {
            time: Some(std::time::Duration::from_millis(16)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let mut position = bag_position(&board, &rack, &unseen_tally, 9, equity::Equity::ZERO);
            position.model = model;
            let t0 = std::time::Instant::now();
            let result = egs
                .solve_peg(
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                    &limits,
                    1,
                    &[],
                )
                .unwrap()
                .unwrap();
            let took = t0.elapsed();
            assert!(
                took < std::time::Duration::from_secs(5),
                "a search of 16 ms took {took:?}"
            );
            assert!(!result.exact);
            assert!(result.best_move.is_none());
            assert!(result.moves.is_empty());
        }
    }

    #[test]
    #[inline]
    fn a_search_with_a_tile_in_the_bag_keeps_its_time_through_exchanges() {
        // Spanish's rules: an exchange is legal with one tile in the bag, and
        // twelve scoreless turns end the game, so lines of exchanges, which
        // start no endgame, run long. Our B has three placements and every
        // other tile, ours and unseen, none; the search must stop at its time
        let gc = game_config::Options {
            preset: game_config::Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[("zeros-to-end", "12"), ("exchange-limit", "1")],
        }
        .make_game_config(&|_: &std::path::Path| Err("no files".into()))
        .unwrap();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [3, 4, 5, 6, 7, 9, 11, 13] {
            // C D E F G I K M: the opponent's seven, the bag's one
            unseen_tally[tile] = 1;
        }
        let rack = [2, 10, 17, 22, 23, 24, 26]; // B J Q V W X Z
        let limits = super::Limits {
            time: Some(std::time::Duration::from_millis(16)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let t0 = std::time::Instant::now();
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let mut position = bag_position(&board, &rack, &unseen_tally, 1, equity::Equity::ZERO);
            position.model = model;
            let result = egs
                .solve_peg(
                    position,
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                    &limits,
                    1,
                    &[],
                )
                .unwrap()
                .unwrap();
            assert!(!result.exact);
        }
        let took = t0.elapsed();
        assert!(
            took < std::time::Duration::from_secs(5),
            "a search of 16 ms took {took:?}"
        );
    }

    #[test]
    fn an_exact_bag_pass_can_stop_and_resume() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1, 2, 8] {
            unseen[tile] += 1;
        }
        let position = bag_position(&board, &[1, 2], &unseen, 2, equity::Equity::ZERO);
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let whole = uncut_peg(&mut solver, position.clone()).unwrap().unwrap();
        assert!(whole.exact);
        for threads in [1, 2] {
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: false,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let stopped = solver
                .resume_peg(
                    &mut progress,
                    &super::Limits {
                        time: Some(std::time::Duration::ZERO),
                        states: None,
                        memory: None,
                        clock: None,
                        stop: None,
                    },
                    threads,
                    &[],
                )
                .unwrap()
                .unwrap();
            assert!(!stopped.exact && stopped.moves.is_empty());
            let resumed = solver
                .resume_peg(&mut progress, &super::Limits::NONE, threads, &[])
                .unwrap()
                .unwrap();
            assert!(resumed.exact);
            assert_eq!(resumed.moves.len(), whole.moves.len());
            for (a, b) in resumed.moves.iter().zip(&whole.moves) {
                assert!(a.play == b.play && a.exact && b.exact);
                assert_eq!(a.win_pct, b.win_pct);
                assert_eq!(a.expected_margin, b.expected_margin);
            }
        }
    }

    #[test]
    fn a_bag_search_resumes_the_depth_of_an_interrupted_endgame() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let vocab = movegen::Vocab::bare(&kwg);
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let mut unseen = vec![0; gc.alphabet().len() as usize];
        for tile in [1, 2, 8] {
            unseen[tile] += 1;
        }
        let position = bag_position(&board, &[1, 2], &unseen, 2, equity::Equity::ZERO);
        let new = || EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut full = new();
        let whole = uncut_peg(&mut full, position.clone()).unwrap().unwrap();
        for states in 1..full.work_buffer.table.held {
            let mut solver = new();
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: false,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let limits = super::Limits {
                time: None,
                states: Some(states),
                memory: None,
                clock: None,
                stop: None,
            };
            let partial = solver
                .resume_peg(&mut progress, &limits, 1, &[])
                .unwrap()
                .unwrap();
            if !progress
                .state
                .searched
                .pauses
                .has_pauses
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                continue;
            }
            assert!(!partial.exact);
            let resumed = solver
                .resume_peg(&mut progress, &super::Limits::NONE, 1, &[])
                .unwrap()
                .unwrap();
            assert!(
                solver
                    .kept_sub
                    .as_ref()
                    .as_ref()
                    .unwrap()
                    .own
                    .work_buffer
                    .resumed
                    > 0
            );
            assert!(resumed.exact && resumed.best_move == whole.best_move);
            assert_eq!(resumed.win_pct, whole.win_pct);
            assert_eq!(resumed.expected_margin, whole.expected_margin);
            return;
        }
        panic!("no interrupted depth");
    }

    // a search with tiles in the bag tells its listener, at every node inside
    // it, how many of its root's moves the pass under way has valued, of all,
    // and its line says so: never fewer than it told before, under either
    // model, on one thread or on two; and with one tile in the bag, as the
    // committed model searches it
    #[test]
    #[inline]
    fn a_bag_search_tells_its_listener_how_many_moves_it_has_valued() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for &tile in &[1u8, 2, 8] {
            unseen_tally[tile as usize] += 1; // A B H
        }
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let listened = || {
            let egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let heard = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let seen = heard.clone();
            let listener = move |p: &super::Progress| {
                let line = p.after(std::time::Duration::ZERO).to_string();
                seen.lock().unwrap().push((p.moves, line));
                Ok(())
            };
            (egs, heard, listener)
        };
        // every report's moves, each never fewer than the one before, and the
        // last report's count of moves valued
        let checked = |heard: &[(Option<(usize, usize)>, String)], all: usize| {
            let mut last = 0;
            for (moves, line) in heard {
                let (valued, of) = moves.expect("a report inside the search says its moves");
                assert_eq!(of, all);
                assert!(
                    valued >= last && valued < of,
                    "{valued} of {of} after {last}"
                );
                assert!(
                    line.contains(&format!(", {valued} of {of} moves valued")),
                    "{line}"
                );
                last = valued;
            }
            last
        };
        for (name, model, threads) in [
            ("random draws", super::PegModel::RandomDraws, 1),
            ("info sets", super::PegModel::InfoSets, 1),
            ("random draws", super::PegModel::RandomDraws, 2),
        ] {
            let (mut egs, heard, listener) = listened();
            let mut position =
                bag_position(&board, &[1, 2], &unseen_tally, 2, equity::Equity::ZERO);
            position.model = model;
            let mut progress = super::PegBagProgress::new(
                &gc,
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let result = egs
                .listening(listener, |egs| {
                    egs.resume_peg(&mut progress, &super::Limits::NONE, threads, &[])
                })
                .unwrap()
                .unwrap();
            let last = checked(&heard.lock().unwrap(), result.moves.len());
            // on two threads the other may value every move left before the
            // listening one reports again, so one thread's count alone must
            // have risen past none
            assert!(
                threads > 1 || last > 0,
                "{name}, {threads} threads: the last at {last}"
            );
            // on one thread its progress counts what it searched, and its pass
            // ends with every move valued
            if threads == 1 {
                let (endgames, nodes) = progress.searched();
                assert!(endgames > 0 && nodes > 0, "{name}: {endgames}, {nodes}");
                let all = result.moves.len();
                assert_eq!(progress.moves(), Some((all, all)), "{name}");
            }
        }
        let position = bag_position(&board, &[1, 2], &unseen_tally, 2, equity::Equity::ZERO);
        let (mut egs, _, listener) = listened();
        let mut whole = super::PegBagProgress::new(
            &gc,
            position.clone(),
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let mut progress = super::PegBagProgress::new(
            &gc,
            position,
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let one_state = super::Limits {
            time: None,
            states: Some(1),
            memory: None,
            clock: None,
            stop: None,
        };
        let (whole, resumed) = egs.listening(listener, |egs| {
            let whole = egs
                .resume_peg(&mut whole, &super::Limits::NONE, 1, &[])
                .unwrap()
                .unwrap();
            let stopped = egs
                .resume_peg(&mut progress, &one_state, 1, &[])
                .unwrap()
                .unwrap();
            assert!(!stopped.exact);
            let resumed = egs
                .resume_peg(&mut progress, &super::Limits::NONE, 2, &[])
                .unwrap()
                .unwrap();
            (whole, resumed)
        });
        assert!(resumed.exact);
        assert!(resumed.best_move == whole.best_move);
        assert_eq!(resumed.win_pct, whole.win_pct);
        assert_eq!(resumed.expected_margin, whole.expected_margin);
    }

    // inside the random-draws search a pass answering a pass the line made
    // ends the line, as an empty bag's endgame ends it, whatever the scoreless
    // turns' counts: with no words, a pass inside it values one position (the
    // other's, whose pass ends the game) where counting the six scoreless
    // turns would value five, and the value is the game's end either way
    #[test]
    #[inline]
    fn a_pass_answering_a_pass_inside_a_bag_search_ends_the_line() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut sub = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let valued = super::BagValued::new(1);
        let limits = super::BagLimits::new(&super::Limits::NONE, None);
        let mut search = super::BagSearch {
            gc: &gc,
            graphs: &crate::movegen::Vocab::bare(&kwg)
                .with_tables(Some(std::sync::Arc::clone(&arm_tables))),
            klv: &klv,
            sub: &mut sub,
            mg: &mut mg,
            valued: &valued,
            limits: &limits,
            model: super::PegModel::RandomDraws,
            exact: true,
            hand_overs: &[],
            hand_over: None,
            ply: 0,
            arena: &mut super::BagArena::new(gc.alphabet().len() as usize, 2),
            heap: None,
            mover_unknown: 0,
            challenged_off: false,
            shown: &[],
        };
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut bag = vec![0u8; gc.alphabet().len() as usize];
        bag[1] = 1; // A
        bag[8] = 1; // H
        let mut pos = super::InBag {
            board,
            racks: [vec![2], vec![20]], // B, T
            bag,
            mover: 0,
            passes: 0,
            zeros: 0,
            answering: false,
            exchanges: [0, 0],
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        // the game's end: the mover's B (3 points) against the other's T (1)
        assert_eq!(search.move_value(&mut pos, &pass).unwrap(), -2000.0);
        let positions = (valued.shards.iter())
            .map(|shard| shard.lock().unwrap().nodes.held)
            .sum::<usize>();
        assert_eq!(positions, 1);
    }

    // a bag table keeps all it is given while it can grow, growing before
    // three quarters of it would hold; refused room by the memory limit, a key
    // not in it takes the place of the first entry worth least on its way
    // there, a key's own entry takes its new value, and a key whose first
    // place is empty is not kept
    #[test]
    #[inline]
    fn a_bag_table_keeps_all_while_it_grows_then_gives_up_the_least_worth() {
        fn none_held() -> usize {
            0
        }
        let worth = |&(_, worth): &(u64, u8)| worth;
        let mut table = super::BagTable::default();
        for i in 0..1000 {
            table.keep(super::zobrist(i), (i, (i % 3) as u8), None, worth);
        }
        assert!(table.held == 1000 && 4 * table.held <= 3 * table.entries.len());
        for i in 0..1000 {
            assert_eq!(table.get(super::zobrist(i)), Some(&(i, (i % 3) as u8)));
        }
        assert_eq!(table.get(super::zobrist(1000)), None);
        // eight entries' bytes and one more: room to grow to eight
        let eight = 8 * std::mem::size_of::<Option<(u64, (u64, u8))>>();
        let memory = Some(super::MemoryLimit {
            bytes: eight + 1,
            held: none_held,
            reserved: None,
        });
        let mut table = super::BagTable::default();
        for key in 1..=6 {
            table.keep(key, (key, 0), memory.clone(), worth);
        }
        assert!(table.entries.len() == 8 && table.held == 6);
        // eight entries' bytes alone: the program would hold all of them, so
        // no room to grow, and three hold at most. A key's first place is its
        // top two bits
        let memory = Some(super::MemoryLimit {
            bytes: eight,
            held: none_held,
            reserved: None,
        });
        let mut table = super::BagTable::default();
        for (key, its_worth) in [(1, 2), (2, 0), (3, 1), (4, 2)] {
            table.keep(key, (key, its_worth), memory.clone(), worth);
        }
        assert!(table.entries.len() == 4 && table.held == 3);
        assert_eq!(table.get(2), None);
        for key in [1, 3, 4] {
            assert!(table.get(key).is_some_and(|&(kept, _)| kept == key));
        }
        table.keep(3, (5, 0), memory.clone(), worth);
        assert!(table.held == 3 && table.get(3) == Some(&(5, 0)));
        let last = 3 << 62 | 1;
        table.keep(last, (last, 2), memory, worth);
        assert!(table.held == 3 && table.get(last).is_none());
    }

    #[test]
    #[inline]
    fn a_bag_search_stopped_by_time_holding_its_memory_is_not_out_of_memory() {
        fn all_held() -> usize {
            usize::MAX
        }
        let memory = Some(super::MemoryLimit {
            bytes: 1,
            held: all_held,
            reserved: None,
        });
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1u8, 8, 20, 20] {
            unseen_tally[tile as usize] += 1;
        }
        let (mut by_time, mut by_memory) = (0, 0);
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let mut position =
                bag_position(&board, &[1, 2], &unseen_tally, 3, equity::Equity::ZERO);
            position.model = model;
            // on one thread: more take room for their tasks, which the memory
            // limit refuses before the time is looked at
            for time in [None, Some(std::time::Duration::ZERO)] {
                let limits = super::Limits {
                    time,
                    states: None,
                    memory: memory.clone(),
                    clock: None,
                    stop: None,
                };
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let found = egs
                    .resume_peg(&mut progress, &limits, 1, &[])
                    .unwrap()
                    .unwrap();
                if time.is_some() {
                    assert!(!found.exact && !found.out_of_memory);
                    by_time += 1;
                } else if found.out_of_memory {
                    by_memory += 1;
                }
            }
        }
        assert_eq!(by_time, 2);
        assert!(by_memory > 0, "the memory limit alone stopped no search");
    }

    // past the limit from the start, no table grows
    #[test]
    #[inline]
    fn a_bag_search_holding_a_few_entries_answers_as_one_with_no_limit() {
        fn none_held() -> usize {
            0
        }
        fn all_held() -> usize {
            usize::MAX
        }
        // the bytes each table may grow to, and the solver's too
        const BYTES: usize = 512;
        fn within<T>(table: &super::BagTable<T>) -> bool {
            table.entries.len() * std::mem::size_of::<Option<(u64, T)>>() < BYTES
        }
        let small = super::Limits {
            time: None,
            states: None,
            memory: Some(super::MemoryLimit {
                bytes: BYTES,
                held: none_held,
                reserved: None,
            }),
            clock: None,
            stop: None,
        };
        let past = super::Limits {
            time: None,
            states: None,
            memory: Some(super::MemoryLimit {
                bytes: BYTES,
                held: all_held,
                reserved: None,
            }),
            clock: None,
            stop: None,
        };
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (mut gave_up, mut checked, mut refused) = (0, 0, 0);
        let model = super::PegModel::RandomDraws;
        let (unseen, bag_size) = (&[1u8, 2, 8][..], 2);
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for &tile in unseen {
            unseen_tally[tile as usize] += 1;
        }
        let [x, y] = [1u8, 1]; // AA
        let mut position = bag_position(
            &board,
            &[x, y],
            &unseen_tally,
            bag_size,
            equity::Equity::ZERO,
        );
        position.model = model;
        let mut progress = super::PegBagProgress::new(
            &gc,
            position.clone(),
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let full = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let full = full.unwrap().unwrap();
        let full_rows = moves_rows(&mut egs, &mut progress, &full, &super::Limits::NONE);
        let kept = |progress: &super::PegBagProgress| {
            (progress.state.searched.shards.iter())
                .map(|shard| {
                    let shard = shard.lock().unwrap();
                    shard.nodes.held + shard.infos.held
                })
                .sum::<usize>()
        };
        let kept_full = kept(&progress);
        let arenas = std::mem::take(&mut progress.arenas);
        {
            let threads = 1;
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            progress.arenas = arenas;
            let held = egs
                .resume_peg(&mut progress, &small, threads, &[])
                .unwrap()
                .unwrap();
            if held.out_of_memory {
                assert!(!held.exact, "{unseen:?} {x} {y} {threads}");
                refused += 1;
            } else {
                assert!(
                    held.exact
                        && held.best_move == full.best_move
                        && held.win_pct == full.win_pct
                        && held.expected_margin == full.expected_margin
                        && moves_rows(&mut egs, &mut progress, &held, &super::Limits::NONE)[0]
                            == full_rows[0],
                    "{unseen:?} {x} {y} {threads}"
                );
            }
            for shard in progress.state.searched.shards.iter() {
                let shard = shard.lock().unwrap();
                assert!(within(&shard.nodes) && within(&shard.infos));
                assert!(within(&shard.endgames));
            }
            if kept(&progress) < kept_full {
                gave_up += 1;
            }
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let stopped = egs
                .resume_peg(&mut progress, &past, threads, &[])
                .unwrap()
                .unwrap();
            // with no other limit, only the memory stops it: stopped, it says
            // so and is not exact; ended exact, it was not out of memory
            if stopped.out_of_memory {
                assert!(!stopped.exact, "{unseen:?} {x} {y} {threads}");
            } else {
                assert!(stopped.exact, "{unseen:?} {x} {y} {threads}");
            }
            for shard in progress.state.searched.shards.iter() {
                let shard = shard.lock().unwrap();
                assert!(shard.nodes.entries.len() == 4);
                assert!(shard.infos.entries.len() == 4);
                assert!(shard.endgames.entries.len() == 4);
            }
        }
        checked += 1;
        assert!(gave_up > 0, "no table gave up what it kept");
        assert!(refused < checked, "every search was refused room");
    }

    // where the config ends the game at one pass, the first pass ends it in
    // each search, answering none: the mover's Q, which no word takes, can
    // only pass, and the game's end loses it against the other's rack. Under
    // the english rules the other moves next instead
    #[test]
    #[inline]
    fn a_pass_ends_the_game_where_the_config_ends_it_at_one_pass() {
        let english = game_config::make_english_game_config();
        let mut one_pass = english.clone();
        let game_config::GameConfig::Static(rules) = &mut one_pass;
        rules.num_passes_to_end = 1;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (q, a, h, t) = (17u8, 1u8, 8u8, 20u8);
        let mut unseen_tally = vec![0u8; english.alphabet().len() as usize];
        for tile in [a, h, t] {
            unseen_tally[tile as usize] += 1;
        }
        for (gc, ends) in [(&one_pass, true), (&english, false)] {
            let arm_tables =
                std::sync::Arc::new(anagrams::ArmTables::build(&kwg, gc, false).unwrap());
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(gc, &tabled).unwrap();
            // the Q against the other's A with an empty bag
            egs.init(&board, [&[q][..], &[a][..]]);
            let empty = egs.solve(0, &mut None).unwrap();
            assert_eq!(empty == e(-9000), ends);
            // two in the bag, the other holding one of the A, H, and T (1, 4,
            // and 1)
            for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
                let mut position = bag_position(&board, &[q], &unseen_tally, 2, e(0));
                position.model = model;
                let result = egs
                    .solve_peg(
                        position,
                        super::PegBagChoices {
                            part: (0, 1),
                            estimates: false,
                            cuts: true,
                            mover_unknown: 0,
                            roots: super::PegBagRoots::Every,
                        },
                        &super::Limits::NONE,
                        1,
                        &[],
                    )
                    .unwrap()
                    .unwrap();
                assert!(result.exact);
                assert_eq!(result.expected_margin == e(-8000), ends);
            }
        }
    }

    // where the game's last turn was a pass, the mover's pass answers it and
    // ends the game in each search: the mover's Q, which no word takes, can
    // only pass, and the game's end loses it against the other's rack. With no
    // pass last, the other moves next instead
    #[test]
    #[inline]
    fn a_pass_answering_the_games_last_pass_ends_it() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (q, a, h, t) = (17u8, 1u8, 8u8, 20u8);
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [a, h, t] {
            unseen_tally[tile as usize] += 1;
        }
        for (passes, ends) in [(1u16, true), (0, false)] {
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            // the Q against the other's A with an empty bag
            egs.init_after_scoreless_turns(&board, [&[q][..], &[a][..]], passes, 1);
            let empty = egs.solve(0, &mut None).unwrap();
            assert_eq!(empty == e(-9000), ends);
            // two in the bag, the other holding one of the A, H, and T (1, 4,
            // and 1)
            for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
                let mut position = bag_position(&board, &[q], &unseen_tally, 2, e(0));
                position.scoreless = [passes, 1];
                position.model = model;
                let result = egs
                    .solve_peg(
                        position,
                        super::PegBagChoices {
                            part: (0, 1),
                            estimates: false,
                            cuts: true,
                            mover_unknown: 0,
                            roots: super::PegBagRoots::Every,
                        },
                        &super::Limits::NONE,
                        1,
                        &[],
                    )
                    .unwrap()
                    .unwrap();
                assert!(result.exact);
                assert_eq!(result.expected_margin == e(-8000), ends);
            }
        }
        // a game said to have had more passes in a row than the config lets
        // happen, as a caller playing other rules may say, solves all the
        // same, the mover's pass ending it at once: four passes end the game
        // here, five are said
        let mut four_passes = gc.clone();
        let game_config::GameConfig::Static(rules) = &mut four_passes;
        rules.num_passes_to_end = 4;
        let arm_tables =
            std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &four_passes, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs =
            EndgameSolver::<kwg::Node24, kwg::Node24>::new(&four_passes, &tabled).unwrap();
        egs.init_after_scoreless_turns(&board, [&[q][..], &[a][..]], 5, 5);
        assert_eq!(egs.solve(0, &mut None).unwrap(), e(-9000));
        let mut position = bag_position(&board, &[q], &unseen_tally, 2, e(0));
        position.scoreless = [5, 5];
        let result = egs
            .solve_peg(
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
                &super::Limits::NONE,
                1,
                &[],
            )
            .unwrap()
            .unwrap();
        assert_eq!(result.expected_margin, e(-8000));
    }

    #[test]
    fn a_bag_search_keeps_the_mean_when_a_split_margin_is_out_of_range() {
        let mut gc = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut gc;
        rules.num_passes_to_end = 1;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let board = empty_board();
        let mut unseen = vec![0; gc.alphabet().len() as usize];
        unseen[8] = 1;
        unseen[20] = 1;
        let lead = 2_147_483_000;
        let e = equity::Equity::new;
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            for (lead, outcomes, win) in [
                (3000, [1000, 4000], 1.0),
                (lead, [lead - 2000, i32::MAX], 1.0),
                (-lead, [i32::MIN, -lead + 1000], 0.0),
            ] {
                let mut position = bag_position(&board, &[2], &unseen, 1, e(lead));
                position.model = model.clone();
                let (result, rows) = solve_peg_rows(&mut egs, position);
                assert!(result.exact);
                assert_eq!(result.win_pct, win);
                assert_eq!(result.expected_margin, e(lead - 500));
                assert_eq!(rows.len(), 1);
                let mut hypotheses = rows[0].hypotheses.clone();
                hypotheses.sort_unstable();
                assert_eq!(
                    hypotheses,
                    [(vec![8], 1, e(outcomes[0])), (vec![20], 1, e(outcomes[1]))]
                );
                assert!(rows[0].draws.iter().all(Vec::is_empty));
            }
        }
    }

    #[test]
    #[inline]
    fn a_bag_search_where_nobody_can_place_passes_to_the_end() {
        // no words: every move is a pass, and each player loses their rack
        // when the game ends (the search's line at the pass that answers one
        // inside it, the game at the sixth scoreless turn, both its end
        // alike). The mover's B (3 points) against the opponent's one tile: A
        // or T (1) loses by 2, H (4) wins by 1, each split weighed by the
        // deals that give it
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        for (unseen, hyps, win_pct, margin) in [
            (
                &[1u8, 8, 20][..],
                vec![
                    (vec![8, 20], 1, e(-2000)),
                    (vec![1, 20], 1, e(1000)),
                    (vec![1, 8], 1, e(-2000)),
                ],
                1.0 / 3.0,
                e(-1000),
            ),
            (
                &[1, 1, 8],
                vec![(vec![1, 8], 2, e(-2000)), (vec![1, 1], 1, e(1000))],
                1.0 / 3.0,
                e(-1000),
            ),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            let (result, rows) =
                solve_peg_rows(&mut egs, bag_position(&board, &[2], &unseen_tally, 2, e(0)));
            assert!(result.exact);
            assert!(
                matches!(&result.best_move, Some(movegen::Play::Exchange { tiles }) if tiles.is_empty())
            );
            assert_eq!(result.moves.len(), 1);
            let mut got = rows[0].hypotheses.clone();
            got.sort_unstable();
            let mut want = hyps.clone();
            want.sort_unstable();
            assert_eq!(got, want, "{unseen:?}");
            assert!((result.win_pct - win_pct).abs() < 1e-9, "{unseen:?}");
            assert_eq!(result.expected_margin, margin, "{unseen:?}");
        }
    }

    #[test]
    #[inline]
    fn a_placement_with_tiles_in_the_bag_is_valued_over_its_splits_and_draws() {
        // each placement's share of wins and mean margin, found again apart
        // from the search: over each split of the unseen tiles and each draw
        // of the bag, the endgame once the draw empties the bag, else the
        // one-in-bag value of the tile left, each solved on its own, weighed
        // by the deals; a bag holding a tile twice weighs its draws unequally
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let mut fixed = Reference {
            gc: &gc,
            kwg: &kwg,
            klv: &klv,
            mg: &mut mg,
            memo: Default::default(),
        };
        let mut known = fash::MyHashMap::default();
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        // AA
        let (mover_rack, score_diff, bag_size) = (&[1u8, 1][..], e(2000), 2);
        let (mut placements, mut drawn_one, mut drawn_two, mut unequal) = (0, 0, 0, 0);
        for unseen in [&[1u8, 2, 8][..], &[1, 8, 20, 20]] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            let opp_len = unseen.len() - bag_size;
            let (result, rows) = solve_peg_rows(
                &mut egs,
                bag_position(&board, mover_rack, &unseen_tally, bag_size, score_diff),
            );
            assert!(result.exact);
            let lead = f64::from(score_diff.raw());
            for (
                super::PegBagMove {
                    play,
                    win_pct: win,
                    expected_margin: margin,
                    ..
                },
                super::PegBagRows {
                    draws: own_draws, ..
                },
            ) in result.moves.iter().zip(&rows)
            {
                let movegen::Play::Place {
                    down,
                    lane,
                    idx,
                    word,
                    score,
                } = play
                else {
                    continue;
                };
                let n = word.iter().filter(|&&tile| tile != 0).count();
                if n + 1 < bag_size {
                    continue;
                }
                let n = n.min(bag_size);
                let mut placed = board.clone();
                let mut kept = mover_rack.to_vec();
                let strider = gc.board_layout().dim().lane(*down, *lane);
                for (i, &tile) in (*idx..).zip(word.iter()) {
                    if tile != 0 {
                        placed[strider.at_in_lane(i)] = tile;
                        let p = kept.iter().position(|&t| t == tile).unwrap();
                        kept.remove(p);
                    }
                }
                let (mut sum, mut wins, mut total) = (0.0f64, 0.0f64, 0u64);
                // each split's draws, in the order the reference walks them,
                // its own
                let mut split_at = 0usize;
                super::each_split(
                    &unseen_tally,
                    opp_len,
                    &mut super::SplitWalk::new(),
                    &mut |opp, bag, ways| {
                        let split_draws = &own_draws[split_at];
                        split_at += 1;
                        let mut draw_at = 0usize;
                        let opp_rack = (0u8..)
                            .zip(opp)
                            .flat_map(|(t, &c)| std::iter::repeat_n(t, c as usize))
                            .collect::<Vec<_>>();
                        super::each_split(
                            bag,
                            n,
                            &mut super::SplitWalk::new(),
                            &mut |drawn, left, draws| {
                                let mut rack = kept.clone();
                                for (t, &c) in (0u8..).zip(drawn) {
                                    rack.extend(std::iter::repeat_n(t, c as usize));
                                }
                                own.init(&placed, [&rack, &opp_rack]);
                                let theirs = match left.iter().position(|&c| c != 0) {
                                    None => {
                                        drawn_two += 1;
                                        own.solve(1, &mut None).unwrap()
                                    }
                                    Some(_) => {
                                        drawn_one += 1;
                                        let pos = super::InBag {
                                            board: placed.clone(),
                                            racks: [rack, opp_rack.clone()],
                                            bag: left.to_vec(),
                                            mover: 1,
                                            ..Default::default()
                                        };
                                        super::to_equity(exhaustive_bag_reference(
                                            &mut fixed, &mut known, &pos,
                                        )
                                            as f32)
                                    }
                                };
                                if draws > 1 {
                                    unequal += 1;
                                }
                                let value = f64::from(score.raw()) - f64::from(theirs.raw()) + lead;
                                let drawn_here = &split_draws[draw_at];
                                draw_at += 1;
                                assert_eq!(drawn_here.ways, draws);
                                assert!((f64::from(drawn_here.margin.raw()) - value).abs() <= 1.0);
                                assert_eq!(drawn_here.win, super::beats(value, 0.0));
                                let w = (ways * draws) as f64;
                                sum += w * value;
                                wins += w * super::beats(value, 0.0);
                                total += ways * draws;
                            },
                        );
                        assert_eq!(draw_at, split_draws.len());
                    },
                );
                assert_eq!(split_at, own_draws.len());
                let case = (
                    unseen, bag_size, mover_rack, score_diff, *down, *lane, *idx, *score,
                );
                assert!(
                    (f64::from(margin.unwrap().raw()) - sum / total as f64).abs() <= 1.0,
                    "{case:?}: {margin:?} against {}",
                    sum / total as f64
                );
                assert!((win - wins / total as f64).abs() < 1e-9, "{case:?}");
                placements += 1;
            }
        }
        assert!(
            placements > 0 && drawn_one > 0 && drawn_two > 0 && unequal > 0,
            "{placements} placements, {drawn_one} draws leaving one tile, {drawn_two} leaving \
             none, {unequal} draws weighed more than once"
        );
    }

    // a reference search with tiles in the bag: the game, its tables, the
    // generator, a solver for the endgames once the bag is empty, and what it
    // has valued, by key
    struct BagReference<'r, 's, N: kwg::Node, L: kwg::Node, V> {
        gc: &'s game_config::GameConfig,
        kwg: &'s std::sync::Arc<kwg::Kwg<N>>,
        arm_tables: &'s std::sync::Arc<anagrams::ArmTables>,
        klv: &'s klv::Klv<L>,
        mg: &'r mut movegen::KurniaMoveGenerator,
        own: &'r mut EndgameSolver<'s, N, L>,
        known: fash::MyHashMap<u64, V>,
    }

    // the value to its mover of a position with tiles in the bag found with
    // nothing ruled out: every move valued (bag_reference_move), the most
    // kept; a position whose bag is empty is the endgame's, each other one
    // valued once
    fn bag_reference<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, f64>,
        pos: &super::InBag,
    ) -> f64 {
        if pos.bag_len() == 0 {
            let racks = [&pos.racks[0][..], &pos.racks[1][..]];
            let (passes, zeros) = (u16::from(pos.passes), u16::from(pos.zeros));
            r.own
                .init_after_scoreless_turns(&pos.board, racks, passes, zeros);
            return f64::from(r.own.solve(pos.mover, &mut None).unwrap().raw());
        }
        let key = pos.key();
        if let Some(&value) = r.known.get(&key) {
            return value;
        }
        let mut value = f64::NEG_INFINITY;
        let mut lists = super::PlyLists::default();
        super::in_bag_moves::<false, _, _, _, true, true>(
            r.gc,
            &crate::movegen::Vocab::bare(r.kwg)
                .with_tables(Some(std::sync::Arc::clone(r.arm_tables))),
            r.klv,
            r.mg,
            pos,
            (
                &mut lists,
                &super::BagLimits::new(&super::Limits::NONE, None),
            ),
        )
        .unwrap();
        for play in lists.moves {
            value = value.max(bag_reference_move(r, pos, &play));
        }
        r.known.insert(key, value);
        value
    }

    // first_draw and next_draw walk every draw each_split gives, in its order
    // and with its deals, for pools with gaps, repeats, and too few tiles
    #[test]
    fn draws_walk_as_each_split_splits() {
        let pools: [&[u8]; 6] = [&[], &[0, 0], &[1], &[2, 0, 3, 1], &[0, 4, 1, 0, 2], &[1, 1]];
        for pool in pools {
            for n in 0..=pool.iter().map(|&count| count as usize).sum::<usize>() + 1 {
                let mut split = Vec::new();
                super::each_split(
                    pool,
                    n,
                    &mut super::SplitWalk::new(),
                    &mut |drawn, _, ways| split.push((drawn.to_vec(), ways)),
                );
                let mut walked = Vec::new();
                let mut drawn = vec![0u8; pool.len()];
                let mut more = super::first_draw(pool, n, &mut drawn);
                while more {
                    walked.push((drawn.clone(), super::draw_ways(pool, &drawn)));
                    more = super::next_draw(pool, &mut drawn);
                }
                assert_eq!(walked, split, "pool {pool:?}, n {n}");
            }
        }
    }

    // a tile the mover knows is on the opponent's rack is on it in every
    // split; the rest of that rack is split from the rest of the unseen, each
    // split weighed by its own deals
    #[test]
    fn a_tile_known_on_the_opponents_rack_is_in_every_split() {
        let gc = game_config::make_english_game_config();
        let dim = gc.board_layout().dim();
        let board = vec![0u8; dim.rows as usize * dim.cols as usize];
        let mut unseen = vec![0u8; gc.alphabet().len() as usize];
        (unseen[1], unseen[2], unseen[3]) = (2, 1, 1);
        let mut position = bag_position(&board, &[5; 7], &unseen, 2, equity::Equity::new(0));
        let whole = super::PegBagProgress::<false>::new(
            &gc,
            position.clone(),
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        );
        assert_eq!(whole.unwrap().splits(), (4, 6));
        position.opponent_known = vec![2];
        let known = super::PegBagProgress::<false>::new(
            &gc,
            position,
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        assert_eq!(known.splits(), (2, 3));
        assert!(known.splits.iter().all(|(rack, _, _)| rack.contains(&2)));
    }

    // the position after its mover places play, before they draw, a copy
    #[inline]
    fn placed(
        pos: &super::InBag,
        gc: &game_config::GameConfig,
        play: &movegen::Play,
    ) -> super::InBag {
        let mut next = pos.clone();
        next.place(gc, play);
        next
    }

    // a move's value to its mover, as bag_reference finds it: a placement's
    // score less the next mover's value over each draw, weighed by the deals;
    // a pass the game's end or less the next mover's value
    fn bag_reference_move<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, f64>,
        pos: &super::InBag,
        play: &movegen::Play,
    ) -> f64 {
        let gc = r.gc;
        match play {
            movegen::Play::Place { word, score, .. } => {
                let placed = placed(pos, gc, play);
                let n = (word.iter().filter(|&&tile| tile != 0).count()).min(pos.bag_len());
                let (mut sum, mut total) = (0.0, 0u64);
                let mut draws = Vec::new();
                super::each_split(
                    &pos.bag,
                    n,
                    &mut super::SplitWalk::new(),
                    &mut |drawn, _, ways| draws.push((drawn.to_vec(), ways)),
                );
                for (drawn, ways) in draws {
                    let mut next = placed.clone();
                    next.draw(&drawn);
                    next.next_turn();
                    let theirs = bag_reference(r, &next);
                    sum += ways as f64 * theirs;
                    total += ways;
                }
                f64::from(score.raw()) - sum / total as f64
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                // a pass answering a pass ends the game, as one bringing the
                // scoreless turns to the config's count does
                let mut next = pos.clone();
                next.passes = pos.passes.saturating_add(1);
                next.zeros = pos.zeros.saturating_add(1);
                next.answering = true;
                if pos.answering
                    || super::scoreless_turns_end(gc, Some(&pos.board), next.passes, next.zeros)
                {
                    return pos.racks_lost(gc);
                }
                next.next_turn();
                -bag_reference(r, &next)
            }
            movegen::Play::Exchange { .. } => unreachable!("too few in the bag to exchange"),
        }
    }

    // a move's value to its mover as a pass of this depth whose passes
    // estimate finds it, ply moves below the root: as bag_reference_move, but
    // a line that still leaves tiles in the bag at the pass's last ply is
    // valued by what it scores
    fn bag_reference_move_to<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, f64>,
        pos: &super::InBag,
        play: &movegen::Play,
        ply: usize,
        depth: usize,
    ) -> f64 {
        let gc = r.gc;
        let horizon = ply + 1 >= depth;
        match play {
            movegen::Play::Place { word, score, .. } => {
                let placed = placed(pos, gc, play);
                let n = word.iter().filter(|&&tile| tile != 0).count();
                if n < pos.bag_len() && horizon {
                    return f64::from(score.raw());
                }
                let (mut sum, mut total) = (0.0, 0u64);
                let mut draws = Vec::new();
                super::each_split(
                    &pos.bag,
                    n.min(pos.bag_len()),
                    &mut super::SplitWalk::new(),
                    &mut |drawn, _, ways| draws.push((drawn.to_vec(), ways)),
                );
                for (drawn, ways) in draws {
                    let mut next = placed.clone();
                    next.draw(&drawn);
                    next.next_turn();
                    let theirs = if next.bag_len() == 0 {
                        bag_reference(r, &next)
                    } else {
                        bag_reference_to(r, &next, ply + 1, depth)
                    };
                    sum += ways as f64 * theirs;
                    total += ways;
                }
                f64::from(score.raw()) - sum / total as f64
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                if pos.a_pass_ends(gc) {
                    return pos.racks_lost(gc);
                }
                if horizon {
                    return 0.0;
                }
                let mut next = pos.clone();
                next.pass();
                next.next_turn();
                -bag_reference_to(r, &next, ply + 1, depth)
            }
            movegen::Play::Exchange { .. } => unreachable!("too few in the bag to exchange"),
        }
    }

    // a position's value to its mover as bag_reference_move_to finds its moves
    fn bag_reference_to<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, f64>,
        pos: &super::InBag,
        ply: usize,
        depth: usize,
    ) -> f64 {
        let mut lists = super::PlyLists::default();
        super::in_bag_moves::<false, _, _, _, true, true>(
            r.gc,
            &crate::movegen::Vocab::bare(r.kwg)
                .with_tables(Some(std::sync::Arc::clone(r.arm_tables))),
            r.klv,
            r.mg,
            pos,
            (
                &mut lists,
                &super::BagLimits::new(&super::Limits::NONE, None),
            ),
        )
        .unwrap();
        (lists.moves.iter())
            .map(|play| bag_reference_move_to(r, pos, play, ply, depth))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    #[test]
    #[inline]
    fn a_bag_search_values_each_move_as_a_search_that_rules_nothing_out() {
        // every move's mean margin with two in the bag, against
        // bag_reference's over the same splits: whatever the search rules out
        // unvalued never changes a value. Passes and one-tile placements leave
        // tiles in the bag to the next mover
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (mut checked, mut leaving) = (0, 0);
        let (unseen, bag_size) = (&[1u8, 2, 8][..], 2);
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for &tile in unseen {
            unseen_tally[tile as usize] += 1;
        }
        let [x, y] = [1u8, 2]; // AB
        let position = bag_position(&board, &[x, y], &unseen_tally, bag_size, e(1000));
        let result = uncut_peg(&mut egs, position.clone()).unwrap().unwrap();
        assert!(result.exact);
        let progress = super::PegBagProgress::<false>::new(
            &gc,
            position.clone(),
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: false,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let mut reference = BagReference {
            gc: &gc,
            kwg: &kwg,
            arm_tables: &arm_tables,
            klv: &klv,
            mg: &mut mg,
            own: &mut own,
            known: fash::MyHashMap::default(),
        };
        for super::PegBagMove {
            play,
            expected_margin: margin,
            ..
        } in &result.moves
        {
            let (mut sum, mut total) = (0.0, 0u64);
            for (opp_rack, bag, ways) in &progress.splits {
                let pos = super::InBag {
                    board: board.clone(),
                    racks: [progress.position.mover_rack.clone(), opp_rack.clone()],
                    bag: bag.clone(),
                    mover: 0,
                    passes: 0,
                    zeros: 0,
                    answering: false,
                    exchanges: [0, 0],
                };
                let value = bag_reference_move(&mut reference, &pos, play);
                sum += *ways as f64 * (value + 1000.0);
                total += ways;
            }
            let want = sum / total as f64;
            let case = (unseen, bag_size, x, y);
            assert!(
                (f64::from(margin.unwrap().raw()) - want).abs() <= 1.0,
                "{case:?}: {margin:?} against {want}"
            );
            if match play {
                movegen::Play::Place { word, .. } => {
                    word.iter().filter(|&&tile| tile != 0).count() < bag_size
                }
                movegen::Play::Exchange { .. } => true,
            } {
                leaving += 1;
            }
            checked += 1;
        }
        assert!(
            checked > 0 && leaving > 0,
            "{checked} moves, {leaving} leaving the bag"
        );
    }

    // what the player to move at info gets under InfoSets, found with nothing
    // ruled out: every move's mean over every split (info_reference_split),
    // the best kept, the chance to win first; each info set valued once
    fn info_reference<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, (f64, f64)>,
        info: &super::InfoSet,
    ) -> (f64, f64) {
        if let Some(&value) = r.known.get(&info.key()) {
            return value;
        }
        let made = info.exchanges[info.mover as usize];
        let mut moves = Vec::new();
        super::moves_of::<false, _, _, _, true, true>(
            r.mg,
            &movegen::BoardSnapshot::new(
                &info.board,
                r.gc,
                &crate::movegen::Vocab::bare(r.kwg)
                    .with_tables(Some(std::sync::Arc::clone(r.arm_tables))),
                r.klv,
            ),
            &info.rack,
            made,
            info.bag_len,
            (&mut moves, &mut Vec::new()),
            &super::BagLimits::new(&super::Limits::NONE, None),
        )
        .unwrap();
        // the splits, as each_split gives them, the known tiles on the rack
        let unseen = info
            .unseen
            .iter()
            .map(|&count| count as usize)
            .sum::<usize>();
        let mut splits = Vec::new();
        super::each_split(
            &info.unseen,
            unseen - info.bag_len,
            &mut super::SplitWalk::new(),
            &mut |rack, bag, ways| {
                let mut rack = super::tiles_of(rack);
                rack.extend_from_slice(&info.known);
                rack.sort_unstable();
                splits.push((rack, bag.to_vec(), ways));
            },
        );
        let total = splits.iter().map(|&(_, _, ways)| ways).sum::<u64>() as f64;
        let mut best = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for play in &moves {
            let (mut win, mut margin) = (0.0, 0.0);
            for (other, bag, ways) in &splits {
                let (w, m) = info_reference_split(r, info, play, (other, bag), false);
                win += *ways as f64 * w;
                margin += *ways as f64 * m;
            }
            let (win, margin) = (win / total, margin / total);
            if win > best.0 || (win == best.0 && margin > best.1) {
                best = (win, margin);
            }
        }
        r.known.insert(info.key(), best);
        best
    }

    // a move's chance to win and margin at info in one split, as
    // info_reference finds it: the endgame once the bag empties, else the
    // other's own view after the move, turned to the mover's; a pass that is a
    // move challenged off counted as GameState::challenged_off counts it
    fn info_reference_split<N: kwg::Node, L: kwg::Node>(
        r: &mut BagReference<'_, '_, N, L, (f64, f64)>,
        info: &super::InfoSet,
        play: &movegen::Play,
        (other, bag): (&[u8], &[u8]),
        off: bool,
    ) -> (f64, f64) {
        let gc = r.gc;
        let lead = f64::from(info.lead);
        let mut pos = super::InBag::default();
        let limits = super::BagLimits::new(&super::Limits::NONE, None);
        info.at(&limits, other, bag, &mut pos).unwrap();
        // what the other sees: their rack, and the mover's given tiles with
        // the bag's, those of the shown not placed known on the mover's rack
        let theirs =
            |board: &[u8], mine: &[u8], bag_len: usize, scoreless: [u8; 2], answering, lead| {
                let mut unseen = bag.to_vec();
                for &tile in mine {
                    unseen[tile as usize] += 1;
                }
                // the shown less each tile placed (the rack's less what is
                // left)
                let mut known = info.shown.clone();
                let mut left = mine.to_vec();
                for &tile in &info.rack {
                    match left.iter().position(|&t| t == tile) {
                        Some(at) => {
                            left.remove(at);
                        }
                        None => {
                            if let Some(at) = known.iter().position(|&t| t == tile) {
                                known.remove(at);
                            }
                        }
                    }
                }
                for &tile in &known {
                    unseen[tile as usize] -= 1;
                }
                super::InfoSet {
                    board: board.to_vec(),
                    rack: other.to_vec(),
                    unseen,
                    known,
                    shown: info.known.clone(),
                    bag_len,
                    mover: info.mover ^ 1,
                    passes: scoreless[0],
                    zeros: scoreless[1],
                    answering,
                    exchanges: info.exchanges,
                    lead,
                }
            };
        match play {
            movegen::Play::Place { word, score, .. } => {
                let n = word.iter().filter(|&&tile| tile != 0).count();
                let placed = placed(&pos, gc, play);
                if n >= info.bag_len {
                    let mut racks = placed.racks.clone();
                    for (tile, &count) in (0u8..).zip(bag) {
                        racks[info.mover as usize]
                            .extend(std::iter::repeat_n(tile, count as usize));
                    }
                    let ev = if racks[info.mover as usize].is_empty() {
                        let theirs = &racks[(info.mover ^ 1) as usize];
                        f64::from(-2 * gc.alphabet().scaled_rack_score(theirs).raw())
                    } else {
                        r.own.init(&placed.board, [&racks[0], &racks[1]]);
                        f64::from(r.own.solve(info.mover ^ 1, &mut None).unwrap().raw())
                    };
                    let margin = f64::from(score.raw()) - ev;
                    return (super::beats(lead + margin, 0.0), margin);
                }
                let next = theirs(
                    &placed.board,
                    &placed.racks[info.mover as usize],
                    info.bag_len - n,
                    [0, 0],
                    false,
                    -(info.lead + score.raw()),
                );
                let (w, m) = info_reference(r, &next);
                (1.0 - w, f64::from(score.raw()) - m)
            }
            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                let pass = !off || gc.challenges_are_passes();
                let passes = if pass { info.passes + 1 } else { 0 };
                let scoreless = [passes, info.zeros + 1];
                if (pass && info.answering)
                    || super::scoreless_turns_end(gc, Some(&info.board), scoreless[0], scoreless[1])
                {
                    let lost = pos.racks_lost(gc);
                    return (super::beats(lead + lost, 0.0), lost);
                }
                let next = theirs(
                    &info.board,
                    &info.rack,
                    info.bag_len,
                    scoreless,
                    pass,
                    -info.lead,
                );
                let (w, m) = info_reference(r, &next);
                (1.0 - w, -m)
            }
            movegen::Play::Exchange { .. } => unreachable!("too few in the bag to exchange"),
        }
    }

    #[test]
    fn a_search_over_one_split_values_each_move_as_one_that_keeps_nothing() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]);
        let mut checked = 0;
        for (other, rack) in [
            (&[1u8, 2, 8][..], &[1u8, 20, 8][..]),
            (&[1, 1, 20], &[2, 1, 8]),
            (&[2, 8, 20], &[1, 1, 8]),
            (&[1, 2, 8], &[2, 8]),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in other {
                unseen_tally[tile as usize] += 1;
            }
            for lead in [e(0), e(-3000), e(5000)] {
                let mut position = bag_position(&board, rack, &unseen_tally, 0, lead);
                position.model = super::PegModel::InfoSets;
                let result = uncut_peg(&mut egs, position.clone()).unwrap().unwrap();
                assert!(result.exact);
                let mut reference = BagReference {
                    gc: &gc,
                    kwg: &kwg,
                    arm_tables: &arm_tables,
                    klv: &klv,
                    mg: &mut mg,
                    own: &mut own,
                    known: fash::MyHashMap::default(),
                };
                let mut sorted = rack.to_vec();
                sorted.sort_unstable();
                let pos = super::InBag {
                    board: board.clone(),
                    racks: [sorted, other.to_vec()],
                    bag: vec![0; gc.alphabet().len() as usize],
                    mover: 0,
                    passes: 0,
                    zeros: 0,
                    answering: false,
                    exchanges: [0, 0],
                };
                let mut info = super::InfoSet::default();
                let limits = super::BagLimits::new(&super::Limits::NONE, None);
                info.of(&limits, &pos, lead.raw(), &[]).unwrap();
                for row in &result.moves {
                    let (w, m) = info_reference_split(
                        &mut reference,
                        &info,
                        &row.play,
                        (other, &pos.bag),
                        false,
                    );
                    assert_eq!(row.win_pct, w);
                    assert_eq!(row.expected_margin, Some(e(m as i32 + lead.raw())));
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    #[inline]
    fn a_search_over_what_each_player_knows_values_each_move_as_one_that_keeps_nothing() {
        // every move's chance to win and mean margin under InfoSets against
        // info_reference's over the same splits (the bag holding two tiles or
        // three): neither the search's table, its tried-first moves, nor the
        // moves it stops early change a value. A move that leaves tiles in the
        // bag hands the other a blind choice over splits of their own
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (mut checked, mut leaving) = (0, 0);
        // the unseen tiles, the bag's size, and the rack (A B H T as 1 2 8 20)
        for (unseen, bag_size, [x, y]) in [
            (&[1u8, 2, 8][..], 2, [1u8, 1]),
            (&[1, 8, 20, 20], 2, [2, 2]),
            (&[2, 8, 20, 20], 3, [1, 8]),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            let lead = e(1000);
            let mut position = bag_position(&board, &[x, y], &unseen_tally, bag_size, lead);
            position.model = super::PegModel::InfoSets;
            let (result, rows) = solve_peg_rows(&mut egs, position.clone());
            assert!(result.exact);
            let progress = super::PegBagProgress::<false>::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: false,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let mut reference = BagReference {
                gc: &gc,
                kwg: &kwg,
                arm_tables: &arm_tables,
                klv: &klv,
                mg: &mut mg,
                own: &mut own,
                known: fash::MyHashMap::default(),
            };
            for (
                super::PegBagMove {
                    play,
                    win_pct: win,
                    expected_margin: margin,
                    ..
                },
                super::PegBagRows {
                    hypotheses,
                    wins,
                    draws,
                },
            ) in result.moves.iter().zip(&rows)
            {
                // each split's own row and chance, as the reference values
                // that split; no draws at the root in this model, the mover's
                // draw unseen by the other
                assert_eq!(draws.len(), progress.splits.len());
                assert!(draws.iter().all(Vec::is_empty));
                assert_eq!(hypotheses.len(), progress.splits.len());
                assert_eq!(wins.len(), progress.splits.len());
                let (mut want_win, mut want_margin, mut total) = (0.0, 0.0, 0u64);
                for (split_at, (opp_rack, bag, ways)) in progress.splits.iter().enumerate() {
                    let pos = super::InBag {
                        board: board.clone(),
                        racks: [progress.position.mover_rack.clone(), opp_rack.clone()],
                        bag: bag.clone(),
                        mover: 0,
                        passes: 0,
                        zeros: 0,
                        answering: false,
                        exchanges: [0, 0],
                    };
                    let mut info = super::InfoSet::default();
                    let limits = super::BagLimits::new(&super::Limits::NONE, None);
                    info.of(&limits, &pos, lead.raw(), &[]).unwrap();
                    let (w, m) =
                        info_reference_split(&mut reference, &info, play, (opp_rack, bag), false);
                    want_win += *ways as f64 * w;
                    want_margin += *ways as f64 * (m + f64::from(lead.raw()));
                    total += ways;
                    assert!((wins[split_at] - w).abs() < 1e-9, "split {split_at}");
                    assert_eq!(hypotheses[split_at].1, *ways);
                    assert!(
                        (f64::from(hypotheses[split_at].2.raw()) - (m + f64::from(lead.raw())))
                            .abs()
                            <= 1.0,
                        "split {split_at}"
                    );
                }
                let (want_win, want_margin) = (want_win / total as f64, want_margin / total as f64);
                let case = (unseen, bag_size, x, y);
                assert!(
                    (win - want_win).abs() < 1e-9,
                    "{case:?}: {win} against {want_win}"
                );
                assert!(
                    (f64::from(margin.unwrap().raw()) - want_margin).abs() <= 1.0,
                    "{case:?}: {margin:?} against {want_margin}"
                );
                if match play {
                    movegen::Play::Place { word, .. } => {
                        word.iter().filter(|&&tile| tile != 0).count() < bag_size
                    }
                    movegen::Play::Exchange { .. } => true,
                } {
                    leaving += 1;
                }
                checked += 1;
            }
        }
        assert!(
            checked == 36 && leaving == 30,
            "{checked} moves, {leaving} leaving the bag"
        );
    }

    #[test]
    #[inline]
    fn a_bag_search_exchanges_and_draws_at_random() {
        // no words, exchanges legal with a tile in the bag; two passes in a
        // row or three scoreless turns end the game, each player losing their
        // rack. Worked by hand: our B (3) against one of A, H, T (1, 4, 1),
        // the other two in the bag. Every turn is scoreless, so the third ends
        // it; the last mover passes unless the bag's mean is less than their
        // tile. Their A: our pass loses 2 (they pass back); our exchange of B
        // draws H or T. On H they pass and we exchange again, losing 1 on
        // average; on T all pass, for 0; so -0.5. Their H: our pass loses 1.5
        // (they exchange); our exchange wins 1. Their T: as their A. So the
        // exchange has mean 0 and wins half the deals (ties half); the pass
        // has mean -11/6 and wins 1/12
        let gc = game_config::make_exchange_test_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1, 8, 20] {
            unseen_tally[tile] += 1;
        }
        let (result, rows) =
            solve_peg_rows(&mut egs, bag_position(&board, &[2], &unseen_tally, 2, e(0)));
        assert!(result.exact);
        assert!(
            matches!(&result.best_move, Some(movegen::Play::Exchange { tiles }) if tiles[..] == [2])
        );
        assert!((result.win_pct - 0.5).abs() < 1e-9);
        assert_eq!(result.expected_margin, e(0));
        let mut hyps = rows[0].hypotheses.clone();
        hyps.sort_unstable();
        assert_eq!(
            hyps,
            vec![
                (vec![1, 8], 1, e(-500)),
                (vec![1, 20], 1, e(1000)),
                (vec![8, 20], 1, e(-500)),
            ]
        );
        assert_eq!(result.moves.len(), 2);
        let super::PegBagMove {
            play: pass,
            win_pct: win,
            expected_margin: margin,
            ..
        } = &result.moves[1];
        assert!(matches!(pass, movegen::Play::Exchange { tiles } if tiles.is_empty()));
        assert!((win - 1.0 / 12.0).abs() < 1e-9);
        assert_eq!(*margin, Some(e(-1833)));
    }

    #[test]
    #[inline]
    fn a_bag_search_under_limits_answers_as_an_unlimited_one_or_says_it_was_cut() {
        // deepening limits that never stop it answer as no limit does; limits
        // that stop it answer inexactly or, exact, alike; and a stopped search
        // resumed with no limit answers as one never stopped
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let deepening = super::Limits {
            time: Some(std::time::Duration::from_secs(3600)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        let one_state = super::Limits {
            time: None,
            states: Some(1),
            memory: None,
            clock: None,
            stop: None,
        };
        let no_time = super::Limits {
            time: Some(std::time::Duration::ZERO),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        type Answer = (super::PegBagResult, Vec<super::PegBagRows>);
        let same = |a: &Answer, b: &Answer| {
            a.0.best_move == b.0.best_move
                && a.0.win_pct == b.0.win_pct
                && a.0.expected_margin == b.0.expected_margin
                && a.1.first() == b.1.first()
        };
        let mut cut = 0;
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        unseen_tally[1] = 1; // A
        unseen_tally[8] = 1; // H
        unseen_tally[20] = 2; // T
        let position = bag_position(&board, &[2, 2], &unseen_tally, 3, e(0));
        let full = solve_peg_rows(&mut egs, position.clone());
        assert!(full.0.exact && full.0.depth == super::COMPLETE);
        let mut progress = super::PegBagProgress::new(
            &gc,
            position.clone(),
            super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            },
        )
        .unwrap();
        let deep = egs.resume_peg(&mut progress, &deepening, 1, &[]);
        let deep = deep.unwrap().unwrap();
        let deep_rows = moves_rows(&mut egs, &mut progress, &deep, &deepening);
        let deep = (deep, deep_rows);
        assert!(deep.0.exact && same(&deep, &full));
        // on one thread or on three, each with its own share of the moves: the
        // same answers
        for threads in [1, 3] {
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let on_threads = egs
                .resume_peg(&mut progress, &super::Limits::NONE, threads, &[])
                .unwrap()
                .unwrap();
            let rows = moves_rows(&mut egs, &mut progress, &on_threads, &super::Limits::NONE);
            let on_threads = (on_threads, rows);
            assert!(on_threads.0.exact && same(&on_threads, &full));
            assert!(on_threads.0.moves.len() == full.0.moves.len());
            for limits in [&one_state, &no_time] {
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: false,
                        cuts: true,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let stopped = egs
                    .resume_peg(&mut progress, limits, threads, &[])
                    .unwrap()
                    .unwrap();
                if stopped.exact {
                    let rows = moves_rows(&mut egs, &mut progress, &stopped, &super::Limits::NONE);
                    let stopped = (stopped, rows);
                    assert!(same(&stopped, &full), "{threads}");
                } else {
                    cut += 1;
                }
                let resumed = egs
                    .resume_peg(&mut progress, &super::Limits::NONE, threads, &[])
                    .unwrap()
                    .unwrap();
                let rows = moves_rows(&mut egs, &mut progress, &resumed, &super::Limits::NONE);
                let resumed = (resumed, rows);
                assert!(resumed.0.exact && same(&resumed, &full), "{threads}");
            }
        }
        assert!(cut > 0, "no limit cut a search short");
    }

    #[test]
    #[inline]
    fn a_bag_answers_moves_in_a_range_are_that_slice_of_them_all() {
        // stopped at each table size, and not stopped: each range of the
        // answer's moves is that slice of them all, best first
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1u8, 8, 20, 20] {
            unseen_tally[tile as usize] += 1;
        }
        let position = bag_position(&board, &[1, 2], &unseen_tally, 3, equity::Equity::ZERO);
        let (mut cut, mut ranged) = (0, 0);
        for states in (1..8000).step_by(1999).map(Some).chain([None]) {
            let limits = super::Limits {
                time: Some(std::time::Duration::from_secs(3600)),
                states,
                memory: None,
                clock: None,
                stop: None,
            };
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let mut progress = super::PegBagProgress::new(
                &gc,
                position.clone(),
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: false,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let best = egs.resume_peg_best(&mut progress, &limits, 1, &[]);
            let best = best.unwrap().unwrap();
            assert!(best.moves.is_empty());
            let all = progress.answer_moves(0..usize::MAX);
            assert_eq!(all.len(), progress.answer_total());
            assert!(best.best_move == all.first().map(|first| first.play.clone()));
            assert!(all.windows(2).all(|pair| {
                let (x, y) = (&pair[0], &pair[1]);
                x.win_pct > y.win_pct
                    || (x.win_pct == y.win_pct && x.expected_margin >= y.expected_margin)
            }));
            assert!(states.is_some() || best.exact);
            cut += usize::from(!best.exact && all.len() > 2);
            if !best.exact {
                assert_eq!(best.depth, 0);
            }
            for from in 0..=all.len() + 1 {
                for to in from..=all.len() + 1 {
                    let some = progress.answer_moves(from..to);
                    let (from, to) = (from.min(all.len()), to.min(all.len()));
                    assert_eq!(some.len(), to - from);
                    assert!(some.iter().zip(&all[from..to]).all(|(x, y)| {
                        x.play == y.play
                            && x.win_pct == y.win_pct
                            && x.expected_margin == y.expected_margin
                            && x.exact == y.exact
                    }));
                    ranged += usize::from(to - from > 1 && to - from < all.len());
                }
            }
            for (place, listed) in all.iter().enumerate() {
                assert_eq!(progress.answer_place(&listed.play), Some(place));
            }
        }
        assert!(cut > 0 && ranged > 0, "{cut} {ranged}");
    }

    // whether two answers of a bag search are alike in everything but their
    // depth: the move, the values, the splits and their draws, and every move
    // listed with its own
    fn bag_answers_alike(
        (a, a_rows): (&super::PegBagResult, &[super::PegBagRows]),
        (b, b_rows): (&super::PegBagResult, &[super::PegBagRows]),
    ) -> bool {
        a.best_move == b.best_move
            && a.win_pct == b.win_pct
            && a.expected_margin == b.expected_margin
            && a.exact == b.exact
            && a.moves.len() == b.moves.len()
            && a.moves.iter().zip(&b.moves).all(|(x, y)| {
                x.play == y.play
                    && x.win_pct == y.win_pct
                    && x.expected_margin == y.expected_margin
                    && x.exact == y.exact
            })
            && a_rows == b_rows
    }

    #[test]
    #[inline]
    fn a_bag_search_values_exchanging_its_last_tile() {
        let mut english = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules) = &mut english;
        rules.exchange_tile_limit = 1;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        for gc in [english, game_config::make_spanish_game_config()] {
            let alphabet = gc.alphabet();
            let tile = |letter| {
                (0..alphabet.len())
                    .find(|&tile| alphabet.of_rack(tile) == Some(letter))
                    .unwrap()
            };
            let (a, b, h) = (tile("A"), tile("B"), tile("H"));
            let mut board = empty_board();
            let center = board.len() / 2;
            board[center] = a;
            let mut unseen_tally = vec![0; alphabet.len() as usize];
            unseen_tally[a as usize] = 1;
            unseen_tally[b as usize] = 1;
            let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
            let vocab = movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
                let e = equity::Equity::new;
                let mut position = bag_position(&board, &[h], &unseen_tally, 1, e(0));
                position.model = model.clone();
                let end = u16::from(gc.num_zeros_to_end());
                position.scoreless = [0, end - 1];
                let (last, rows) = solve_peg_rows(&mut egs, position.clone());
                assert!(last.exact);
                assert!(
                    matches!(last.best_move, Some(movegen::Play::Exchange { tiles }) if tiles[..] == [h])
                );
                assert_eq!((last.win_pct, last.expected_margin), (0.5, e(0)));
                assert_eq!(last.moves.len(), 2);
                let mut splits = rows[0].hypotheses.clone();
                splits.sort_unstable();
                assert_eq!(splits, [(vec![a], 1, e(2000)), (vec![b], 1, e(-2000))]);

                position.scoreless = [0, end - 2];
                let earlier = uncut_peg(&mut egs, position).unwrap().unwrap();
                assert!(earlier.exact);
                assert_eq!(earlier.moves.len(), 2);
                match model {
                    super::PegModel::RandomDraws => {
                        assert_eq!((earlier.win_pct, earlier.expected_margin), (0.5, e(0)));
                    }
                    super::PegModel::InfoSets => {
                        assert_eq!((earlier.win_pct, earlier.expected_margin), (0.25, e(-1250)));
                    }
                }
            }
        }
    }

    #[test]
    fn a_bag_search_resumes_a_long_finite_exchange_line() {
        fn held_depth(progress: &super::PegBagProgress) -> usize {
            progress
                .state
                .searched
                .heap_pauses
                .slots
                .lock()
                .unwrap()
                .iter()
                .filter_map(|slot| match slot {
                    super::BagWorkSlot::Paused(_, heap) => Some(heap.stack.len()),
                    _ => None,
                })
                .max()
                .unwrap_or(0)
        }

        let mut gc = game_config::make_exchange_test_game_config();
        let game_config::GameConfig::Static(rules) = &mut gc;
        rules.rack_size = 1;
        rules.num_passes_to_end = 1;
        rules.num_zeros_to_end = 1;
        rules.exchanges_are_zeros = false;
        rules.exchanges_allowed_per_player = i16::MAX - 1;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let vocab = movegen::Vocab::bare(&kwg);
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut board = empty_board();
        put_word(&mut board, 7, 7, &[1]);
        let mut unseen = vec![0; gc.alphabet().len() as usize];
        unseen[1] = 2;
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let limits = super::Limits {
            time: Some(std::time::Duration::from_millis(5)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let mut position = bag_position(&board, &[1], &unseen, 1, equity::Equity::ZERO);
            position.model = model;
            let mut progress = super::PegBagProgress::new(
                &gc,
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: false,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let mut depth = 1;
            let mut advances = 0;
            for _ in 0..12 {
                let stopped = solver
                    .resume_peg(&mut progress, &limits, 1, &[])
                    .unwrap()
                    .unwrap();
                assert!(!stopped.exact);
                let reached = held_depth(&progress);
                if reached > depth {
                    depth = reached;
                    advances += 1;
                    if advances == 2 {
                        break;
                    }
                }
            }
            assert_eq!(advances, 2);
            let full = solver
                .resume_peg(&mut progress, &super::Limits::NONE, 1, &[])
                .unwrap()
                .unwrap();
            assert!(full.exact);
            assert_eq!(full.win_pct, 0.5);
            assert_eq!(full.expected_margin, equity::Equity::ZERO);
            assert_eq!(full.moves.len(), 2);
            let mut fresh = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let memory = super::Limits {
                memory: Some(super::MemoryLimit {
                    bytes: 1,
                    held: || usize::MAX,
                    reserved: None,
                }),
                time: None,
                states: None,
                clock: None,
                stop: None,
            };
            let read = fresh
                .resume_peg_best(&mut progress, &memory, 2, &[])
                .unwrap()
                .unwrap();
            assert!(read.exact && !read.out_of_memory);
            assert_eq!(read.expected_margin, full.expected_margin);
            assert_eq!(read.win_pct, full.win_pct);
        }
    }

    #[test]
    fn a_bag_search_takes_a_selected_exchange_with_a_finite_allowance() {
        let mut gc = game_config::make_exchange_test_game_config();
        let game_config::GameConfig::Static(rules) = &mut gc;
        rules.exchanges_are_zeros = false;
        rules.exchanges_allowed_per_player = 1;
        let mut endless = gc.clone();
        let game_config::GameConfig::Static(rules) = &mut endless;
        rules.exchanges_allowed_per_player = i16::MAX;
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(b"\x00\x00\x40\x00".to_vec(), false).unwrap(),
        );
        let vocab = movegen::Vocab::bare(&kwg);
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::None);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut state = crate::game_state::GameState::new(&gc);
        let center = state.board_tiles.len() / 2;
        state.board_tiles[center] = 1;
        state.players[0].rack.push(8);
        state.bag.set_from_iter([1]);
        let exchange = movegen::Play::Exchange {
            tiles: [8][..].into(),
        };
        let mut unseen = vec![0; gc.alphabet().len() as usize];
        unseen[1] = 2;
        let mut solver = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut endless_solver =
            EndgameSolver::<kwg::Node24, kwg::Node24>::new(&endless, &tabled).unwrap();
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let mut position = bag_position(
                &state.board_tiles,
                &state.players[0].rack,
                &unseen,
                state.bag.len(),
                equity::Equity::ZERO,
            );
            position.model = model;
            assert!(matches!(
                endless_solver
                    .solve_peg(
                        position.clone(),
                        super::PegBagChoices {
                            part: (0, 1),
                            estimates: false,
                            cuts: true,
                            mover_unknown: 0,
                            roots: super::PegBagRoots::Every
                        },
                        &super::Limits::NONE,
                        1,
                        &[]
                    )
                    .unwrap(),
                Err(super::PegUnsupported::ExchangeWithoutForcedEnd)
            ));
            let roots = super::RootMoves::checked(
                &movegen::BoardSnapshot::new(&state.board_tiles, &gc, &vocab, &klv),
                &state,
                vec![exchange.clone()],
                &mut crate::play_scorer::PlayScorer::new(),
            )
            .unwrap();
            let choices = super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: true,
                mover_unknown: 0,
                roots: super::PegBagRoots::Only(roots),
            };
            let mut progress = super::PegBagProgress::new(&gc, position, choices).unwrap();
            let result = solver
                .resume_peg(&mut progress, &super::Limits::NONE, 1, &[])
                .unwrap()
                .unwrap();
            assert!(result.exact && result.best_move.as_ref() == Some(&exchange));
            assert_eq!(result.moves.len(), 1);
        }
    }

    #[test]
    #[inline]
    fn a_bag_search_whose_passes_estimate_ends_as_one_that_does_not() {
        // with no limit, a search whose passes estimate deepens until every
        // line reaches the bag's end, and then answers exactly as one that
        // does not estimate, under either model and on one thread or three
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let e = equity::Equity::new;
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (random, info) = (super::PegModel::RandomDraws, super::PegModel::InfoSets);
        let mut refined = 0;
        for (unseen, bag_size, model, [x, y], threads) in [
            (&[1u8, 2, 8][..], 2, random.clone(), [1u8, 8], 1), // AH
            (&[1, 2, 8], 2, info.clone(), [1, 2], 3),           // AB
            (&[1, 8, 20, 20], 3, random, [1, 20], 1),           // AT
            (&[1, 8, 20, 20], 3, info, [2, 2], 1),              // BB
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            let mut position = bag_position(&board, &[x, y], &unseen_tally, bag_size, e(0));
            position.model = model;
            let (full, full_rows) = solve_peg_rows(&mut egs, position.clone());
            assert!(full.exact && full.depth == super::COMPLETE);
            {
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: true,
                        cuts: false,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let estimated = egs
                    .resume_peg(&mut progress, &super::Limits::NONE, threads, &[])
                    .unwrap()
                    .unwrap();
                let rows = moves_rows(&mut egs, &mut progress, &estimated, &super::Limits::NONE);
                assert!(
                    bag_answers_alike((&estimated, &rows), (&full, &full_rows)),
                    "{unseen:?} {x} {y} {threads}"
                );
                assert!(estimated.depth != super::COMPLETE);
                if estimated.depth > 1 {
                    refined += 1;
                }
            }
        }
        assert!(refined > 0, "no search needed a pass after its first");
    }

    // each move's play, chance to win, and mean margin (millipoints), from the
    // answer of the pass of this depth (the least state limit stopping there),
    // or of the whole search with no limit; none where no state limit stops
    // the search at that pass
    fn moves_of_pass(
        egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
        position: &super::PegBagPosition,
        choices: &impl Fn() -> super::PegBagChoices,
        depth: i8,
    ) -> Option<Vec<(movegen::Play, f64, f64)>> {
        let gc = &egs.game_config.clone();
        let mut solve = |limits: &super::Limits| {
            let mut progress = super::PegBagProgress::new(gc, position.clone(), choices()).unwrap();
            let result = (egs.resume_peg(&mut progress, limits, 1, &[]))
                .unwrap()
                .unwrap();
            if depth == super::COMPLETE {
                let rows = moves_rows(egs, &mut progress, &result, limits);
                assert_eq!(rows.len(), result.moves.len());
            }
            result
        };
        let result = if depth == super::COMPLETE {
            solve(&super::Limits::NONE)
        } else {
            (1..40).find_map(|step| {
                let result = solve(&super::Limits {
                    time: None,
                    states: Some(10 * step * step),
                    memory: None,
                    clock: None,
                    stop: None,
                });
                (result.depth == depth).then_some(result)
            })?
        };
        Some(
            (result.moves.into_iter())
                .map(|valued| {
                    let margin = f64::from(valued.expected_margin.unwrap().raw());
                    (valued.play, valued.win_pct, margin)
                })
                .collect(),
        )
    }

    #[test]
    #[inline]
    fn a_movers_unknown_tiles_value_each_move_as_the_searches_dealt_them() {
        // a move of a mover holding tiles no one knows is worth the mean, over
        // each deal of those tiles weighed by the deals giving it, of what it
        // is worth to a mover holding them, under either model, whole or
        // estimating to the end of its first or second pass
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let (mut compared, mut passes) = (0, 0);
        for (unseen, bag_size, rack, unknown) in [
            (&[1u8, 2, 8][..], 2, &[1u8, 20][..], 1), // A B H; A T
            (&[1, 8, 20, 20], 3, &[2, 2], 1),         // A H T T; B B
            (&[1, 2, 8, 20], 3, &[1], 2),             // A B H T; A
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            let mut deals = Vec::new();
            super::each_split(
                &unseen_tally,
                unknown,
                &mut super::SplitWalk::new(),
                &mut |drawn, _, ways| deals.push((drawn.to_vec(), ways)),
            );
            let total = deals.iter().map(|&(_, ways)| ways).sum::<u64>() as f64;
            for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
                for (estimates, depth) in [(false, super::COMPLETE), (true, 1), (true, 2)] {
                    let choices = |mover_unknown| {
                        move || super::PegBagChoices {
                            part: (0, 1),
                            estimates,
                            cuts: false,
                            mover_unknown,
                            roots: super::PegBagRoots::Every,
                        }
                    };
                    let mut position =
                        bag_position(&board, rack, &unseen_tally, bag_size, equity::Equity::ZERO);
                    position.model = model.clone();
                    let Some(got) = moves_of_pass(&mut egs, &position, &choices(unknown), depth)
                    else {
                        continue;
                    };
                    let mut dealt = Vec::new();
                    for (drawn, ways) in &deals {
                        let mut held = position.clone();
                        held.mover_rack.extend(super::tiles_of(drawn));
                        for (count, &d) in held.unseen_tally.iter_mut().zip(drawn) {
                            *count -= d;
                        }
                        held.bag_size -= unknown;
                        let Some(moves) = moves_of_pass(&mut egs, &held, &choices(0), depth) else {
                            break;
                        };
                        dealt.push((moves, *ways));
                    }
                    if dealt.len() < deals.len() {
                        continue;
                    }
                    let case = (
                        unseen,
                        rack,
                        unknown,
                        model == super::PegModel::InfoSets,
                        depth,
                    );
                    assert!(!got.is_empty(), "{case:?}");
                    for (play, win, margin) in &got {
                        let (mut w, mut m) = (0.0, 0.0);
                        for (moves, ways) in &dealt {
                            let (_, held_win, held_margin) =
                                (moves.iter()).find(|(held, ..)| held == play).unwrap();
                            w += *ways as f64 * held_win;
                            m += *ways as f64 * held_margin;
                        }
                        let (w, m) = (w / total, m / total);
                        assert!((win - w).abs() <= 1e-9, "{case:?}: win {win} against {w}");
                        assert!((margin - m).abs() <= 1.0, "{case:?}: {margin} against {m}");
                    }
                    compared += 1;
                    if depth != super::COMPLETE {
                        passes += 1;
                    }
                }
            }
        }
        assert!(
            compared >= 6 && passes > 0,
            "{compared} compared, {passes} passes"
        );
    }

    #[test]
    #[inline]
    fn a_move_challenged_off_shows_its_tiles_to_the_other() {
        // a move challenged off is a pass whose tiles the other then knows are
        // on the mover's rack. Under InfoSets that is worth what the reference
        // finds a pass worth with those tiles known to the other, which a
        // plain pass is not where it matters; with the mover's unknown tiles,
        // the mean of the searches dealt them; under RandomDraws, where both
        // racks are known after the first move, what a plain pass is worth
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let solve = |egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>,
                     position: &super::PegBagPosition,
                     (play, unknown): (&movegen::Play, usize)| {
            let choices = super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: false,
                mover_unknown: unknown,
                roots: super::PegBagRoots::Played(play.clone(), true),
            };
            let mut progress = super::PegBagProgress::new(&gc, position.clone(), choices).unwrap();
            let result = (egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]))
                .unwrap()
                .unwrap();
            assert!(result.exact && result.moves.len() == 1);
            let valued = &result.moves[0];
            let margin = f64::from(valued.expected_margin.unwrap().raw());
            ((valued.win_pct, margin), progress)
        };
        let mut differs = 0;
        for (unseen, bag_size, rack, phony) in [
            (&[1u8, 2, 8][..], 2, &[1u8, 20][..], &[1u8][..]), // A B H; A T, A
            (&[1, 2, 8], 2, &[1, 20], &[1, 20]),               // A T
            (&[1, 8, 20, 20], 3, &[2, 2], &[2]),               // A H TT; BB, B
            (&[1, 2, 8, 20], 3, &[1, 8], &[8]),                // A B HT; AH, H
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile as usize] += 1;
            }
            // the phony, its tiles in the top row
            let shown = movegen::Play::Place {
                down: false,
                lane: 0,
                idx: 0,
                word: phony.into(),
                score: equity::Equity::ZERO,
            };
            let mut position =
                bag_position(&board, rack, &unseen_tally, bag_size, equity::Equity::ZERO);
            position.model = super::PegModel::RandomDraws;
            let (random_phony, _) = solve(&mut egs, &position, (&shown, 0));
            let (random_pass, _) = solve(&mut egs, &position, (&pass, 0));
            assert_eq!(random_phony, random_pass, "{rack:?} {phony:?}");
            position.model = super::PegModel::InfoSets;
            let ((win, margin), progress) = solve(&mut egs, &position, (&shown, 0));
            let (plain, _) = solve(&mut egs, &position, (&pass, 0));
            let mut reference = BagReference {
                gc: &gc,
                kwg: &kwg,
                arm_tables: &arm_tables,
                klv: &klv,
                mg: &mut mg,
                own: &mut own,
                known: fash::MyHashMap::default(),
            };
            let limits = super::BagLimits::new(&super::Limits::NONE, None);
            let (mut w, mut m, mut total) = (0.0, 0.0, 0.0);
            let mut sorted = phony.to_vec();
            sorted.sort_unstable();
            for (other, bag, ways) in &progress.splits {
                let pos = super::InBag {
                    board: board.clone(),
                    racks: [progress.position.mover_rack.clone(), other.clone()],
                    bag: bag.clone(),
                    mover: 0,
                    passes: 0,
                    zeros: 0,
                    answering: false,
                    exchanges: [0, 0],
                };
                let mut info = super::InfoSet::default();
                info.of(&limits, &pos, 0, &sorted).unwrap();
                let (sw, sm) =
                    info_reference_split(&mut reference, &info, &pass, (other, bag), true);
                w += *ways as f64 * sw;
                m += *ways as f64 * sm;
                total += *ways as f64;
            }
            let case = (rack, phony);
            assert!(
                (win - w / total).abs() <= 1e-9,
                "{case:?}: {win} against {}",
                w / total
            );
            assert!(
                (margin - m / total).abs() <= 1.0,
                "{case:?}: {margin} against {}",
                m / total
            );
            if (win, margin) != plain {
                differs += 1;
            }
            // with one of the mover's tiles unknown: the mean of the searches
            // dealt it, weighed by the deals giving each
            let (unknown, _) = solve(&mut egs, &position, (&shown, 1));
            let mut deals = Vec::new();
            super::each_split(
                &unseen_tally,
                1,
                &mut super::SplitWalk::new(),
                &mut |drawn, _, ways| deals.push((drawn.to_vec(), ways)),
            );
            let (mut w, mut m, mut total) = (0.0, 0.0, 0.0);
            for (drawn, ways) in &deals {
                let mut held = position.clone();
                held.mover_rack.extend(super::tiles_of(drawn));
                for (count, &d) in held.unseen_tally.iter_mut().zip(drawn) {
                    *count -= d;
                }
                held.bag_size -= 1;
                let ((dw, dm), _) = solve(&mut egs, &held, (&shown, 0));
                w += *ways as f64 * dw;
                m += *ways as f64 * dm;
                total += *ways as f64;
            }
            assert!((unknown.0 - w / total).abs() <= 1e-9, "{case:?}: dealt");
            assert!((unknown.1 - m / total).abs() <= 1.0, "{case:?}: dealt");
        }
        assert!(differs > 0, "no phony's tiles mattered");
    }

    #[test]
    #[inline]
    fn a_movers_unknown_tiles_search_alike_cut_or_in_parts() {
        // cuts keep the best and its value; three threads value each move as
        // one does; two parts' moves, merged by their deals, are the whole
        // search's
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1, 8, 20, 20] {
            unseen_tally[tile] += 1; // A H T T
        }
        for model in [super::PegModel::InfoSets, super::PegModel::RandomDraws] {
            let mut position =
                bag_position(&board, &[2, 2], &unseen_tally, 3, equity::Equity::ZERO);
            position.model = model;
            let solve =
                |egs: &mut EndgameSolver<'_, kwg::Node24, kwg::Node24>, part, cuts, threads| {
                    let choices = super::PegBagChoices {
                        part,
                        estimates: false,
                        cuts,
                        mover_unknown: 1,
                        roots: super::PegBagRoots::Every,
                    };
                    let mut progress =
                        super::PegBagProgress::new(&gc, position.clone(), choices).unwrap();
                    let result =
                        (egs.resume_peg(&mut progress, &super::Limits::NONE, threads, &[]))
                            .unwrap()
                            .unwrap();
                    (result, progress.splits().1)
                };
            let (whole, _) = solve(&mut egs, (0, 1), false, 1);
            let (cut, _) = solve(&mut egs, (0, 1), true, 1);
            let (threaded, _) = solve(&mut egs, (0, 1), false, 3);
            assert_eq!(threaded.moves.len(), whole.moves.len());
            for (one, three) in whole.moves.iter().zip(&threaded.moves) {
                assert!(one.play == three.play);
                assert_eq!(one.win_pct, three.win_pct);
                assert_eq!(one.expected_margin, three.expected_margin);
            }
            assert!(whole.exact && cut.exact);
            assert!(cut.best_move == whole.best_move);
            assert_eq!(cut.win_pct, whole.win_pct);
            assert_eq!(cut.expected_margin, whole.expected_margin);
            let parts = [
                solve(&mut egs, (0, 2), false, 1),
                solve(&mut egs, (1, 2), false, 1),
            ];
            let deals = parts.iter().map(|&(_, deals)| deals).sum::<u64>() as f64;
            for valued in &whole.moves {
                let (mut win, mut margin) = (0.0, 0.0);
                for (part, deals) in &parts {
                    let found = (part.moves.iter()).find(|moved| moved.play == valued.play);
                    let found = found.unwrap();
                    win += *deals as f64 * found.win_pct;
                    margin += *deals as f64 * f64::from(found.expected_margin.unwrap().raw());
                }
                let want = f64::from(valued.expected_margin.unwrap().raw());
                assert!((valued.win_pct - win / deals).abs() <= 1e-9);
                assert!((want - margin / deals).abs() <= 1.0);
            }
        }
    }

    #[test]
    #[inline]
    fn a_bag_search_whose_passes_estimate_values_every_move_before_its_limit() {
        // seven and nine in the bag: exchanges lie below the moves (at nine
        // below every one), so a search that does not estimate leaves moves
        // unvalued at a tight limit (at nine all of them). Estimating, its
        // first pass values every move by its equity, exchanges too, and the
        // answer says it is not exact
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let rack = [2, 10, 17, 22, 23, 24, 26]; // B J Q V W X Z
        let limits = super::Limits {
            time: Some(std::time::Duration::from_millis(100)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        let mut checked = 0;
        for (unseen, bag_size, model) in [
            // C D E F G I K M
            (
                &[3usize, 4, 5, 6, 7, 9, 11, 13][..],
                7,
                super::PegModel::InfoSets,
            ),
            // and N O
            (
                &[3, 4, 5, 6, 7, 9, 11, 13, 14, 15][..],
                9,
                super::PegModel::RandomDraws,
            ),
        ] {
            let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
            for &tile in unseen {
                unseen_tally[tile] = 1;
            }
            let threads = 1;
            let vocab = crate::movegen::Vocab::bare(&kwg);
            let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
            let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
            let mut position =
                bag_position(&board, &rack, &unseen_tally, bag_size, equity::Equity::ZERO);
            position.model = model;
            let mut progress = super::PegBagProgress::new(
                &gc,
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: true,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
            )
            .unwrap();
            let t0 = std::time::Instant::now();
            let result = egs
                .resume_peg(&mut progress, &limits, threads, &[])
                .unwrap()
                .unwrap();
            let took = t0.elapsed();
            assert!(
                took < std::time::Duration::from_secs(5),
                "a search of 100 ms took {took:?}"
            );
            let (_, moves) = progress.moves().unwrap();
            assert!(moves > 100, "{moves} moves: the exchanges missing");
            assert_eq!(result.moves.len(), moves, "{bag_size} {threads}");
            assert!(result.best_move.is_some());
            assert!(!result.exact);
            assert!(result.depth >= 1 && result.depth != super::COMPLETE);
            assert!(result.moves.iter().all(|valued| !valued.exact));
            assert!(result.moves.iter().any(|valued| matches!(
                &valued.play,
                movegen::Play::Exchange { tiles } if !tiles.is_empty()
            )));
            checked += 1;
        }
        assert_eq!(checked, 2);
        // with two in the bag, cut by a state limit after its second pass:
        // each move's value is the reference's to that depth, a placement that
        // empties the bag below the root valued by its endgame
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut own = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let mut mg = movegen::KurniaMoveGenerator::new(&gc);
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1, 2, 8] {
            unseen_tally[tile] = 1; // A B H
        }
        let position = bag_position(&board, &[1, 1], &unseen_tally, 2, equity::Equity::ZERO);
        // the least state limit whose answer is of the second pass
        let (result, progress) = (1..40)
            .find_map(|step| {
                let mut progress = super::PegBagProgress::new(
                    &gc,
                    position.clone(),
                    super::PegBagChoices {
                        part: (0, 1),
                        estimates: true,
                        cuts: false,
                        mover_unknown: 0,
                        roots: super::PegBagRoots::Every,
                    },
                )
                .unwrap();
                let limits = super::Limits {
                    time: None,
                    states: Some(10 * step * step),
                    memory: None,
                    clock: None,
                    stop: None,
                };
                let result = egs
                    .resume_peg(&mut progress, &limits, 1, &[])
                    .unwrap()
                    .unwrap();
                (result.depth == 2).then_some((result, progress))
            })
            .unwrap();
        let mut reference = BagReference {
            gc: &gc,
            kwg: &kwg,
            arm_tables: &arm_tables,
            klv: &klv,
            mg: &mut mg,
            own: &mut own,
            known: fash::MyHashMap::default(),
        };
        for valued in &result.moves {
            let (mut sum, mut total) = (0.0, 0u64);
            for (opp_rack, bag, ways) in &progress.splits {
                let pos = super::InBag {
                    board: board.clone(),
                    racks: [progress.position.mover_rack.clone(), opp_rack.clone()],
                    bag: bag.clone(),
                    mover: 0,
                    passes: 0,
                    zeros: 0,
                    answering: false,
                    exchanges: [0, 0],
                };
                sum +=
                    *ways as f64 * bag_reference_move_to(&mut reference, &pos, &valued.play, 0, 2);
                total += ways;
            }
            let want = sum / total as f64;
            let margin = f64::from(valued.expected_margin.unwrap().raw());
            assert!((margin - want).abs() <= 1.0, "{margin} against {want}");
        }
    }

    #[test]
    fn a_bag_search_refused_memory_past_its_state_limit_is_not_out_of_memory() {
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1u8, 8, 20, 20] {
            unseen_tally[tile as usize] += 1;
        }
        let position = bag_position(&board, &[1, 2], &unseen_tally, 3, equity::Equity::ZERO);
        let limits = super::Limits {
            states: Some(0),
            memory: Some(super::MemoryLimit {
                bytes: 1,
                held: || usize::MAX,
                reserved: None,
            }),
            time: None,
            clock: None,
            stop: None,
        };
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let result = egs
            .solve_peg(
                position,
                super::PegBagChoices {
                    part: (0, 1),
                    estimates: false,
                    cuts: true,
                    mover_unknown: 0,
                    roots: super::PegBagRoots::Every,
                },
                &limits,
                1,
                &[],
            )
            .unwrap()
            .unwrap();
        assert!(!result.out_of_memory);
    }

    #[test]
    fn a_bag_search_with_cuts_values_again_past_a_pause() {
        use super::PegBagChange as C;
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1u8, 2, 8] {
            unseen_tally[tile as usize] += 1;
        }
        let position = bag_position(&board, &[1, 1], &unseen_tally, 2, equity::Equity::ZERO);
        let choices = super::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: true,
            mover_unknown: 0,
            roots: super::PegBagRoots::Every,
        };
        let mut progress = super::PegBagProgress::new(&gc, position.clone(), choices).unwrap();
        let full = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let full = full.unwrap().unwrap();
        let first = full.moves[0].play.clone();
        let choices = super::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: true,
            mover_unknown: 0,
            roots: super::PegBagRoots::Every,
        };
        let mut progress = super::PegBagProgress::new(&gc, position, choices).unwrap();
        let cut = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let cut = cut.unwrap().unwrap();
        assert!(cut.best_move == full.best_move && cut.win_pct == full.win_pct);
        progress.change(&first, C::Pause);
        let paused = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let paused = paused.unwrap().unwrap();
        assert!(paused.best_move.as_ref() == Some(&full.moves[1].play));
        assert_eq!(paused.win_pct, full.moves[1].win_pct);
        assert_eq!(Some(paused.expected_margin), full.moves[1].expected_margin);
        progress.change(&first, C::Resume);
        let resumed = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let resumed = resumed.unwrap().unwrap();
        assert!(resumed.best_move == full.best_move && resumed.win_pct == full.win_pct);
    }

    #[test]
    fn a_bag_search_takes_a_sims_changes_to_its_moves() {
        use super::{PegBagChange as C, PegBagStanding as S};
        let gc = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(tiny_kwg_bytes().to_vec(), false).unwrap(),
        );
        let arm_tables = std::sync::Arc::new(anagrams::ArmTables::build(&kwg, &gc, false).unwrap());
        let vocab = crate::movegen::Vocab::bare(&kwg);
        let tabled = vocab.with_tables(Some(std::sync::Arc::clone(&arm_tables)));
        let mut egs = EndgameSolver::<kwg::Node24, kwg::Node24>::new(&gc, &tabled).unwrap();
        let mut board = empty_board();
        put_word(&mut board, 7, 6, &[1, 20]); // AT
        let mut unseen_tally = vec![0u8; gc.alphabet().len() as usize];
        for tile in [1u8, 2, 8] {
            unseen_tally[tile as usize] += 1;
        }
        let position = bag_position(&board, &[1, 1], &unseen_tally, 2, equity::Equity::ZERO);
        let fresh = || {
            let choices = super::PegBagChoices {
                part: (0, 1),
                estimates: false,
                cuts: false,
                mover_unknown: 0,
                roots: super::PegBagRoots::Every,
            };
            super::PegBagProgress::new(&gc, position.clone(), choices)
        };
        let rows = |moves: &[super::PegBagMove]| {
            (moves.iter())
                .map(|m| (m.play.clone(), m.win_pct, m.expected_margin, m.exact))
                .collect::<Vec<_>>()
        };
        let one_state = super::Limits {
            time: None,
            states: Some(1),
            memory: None,
            clock: None,
            stop: None,
        };
        let mut progress = fresh().unwrap();
        let full = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let full = full.unwrap().unwrap();
        assert!(full.exact && full.moves.len() >= 3);
        let (first, second) = (full.moves[0].play.clone(), full.moves[1].play.clone());
        let mut progress = fresh().unwrap();
        assert!(matches!(progress.change(&first, C::Pause), S::Running));
        assert!(matches!(progress.change(&first, C::Resume), S::Paused));
        let same = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let same = same.unwrap().unwrap();
        assert!(same.best_move == full.best_move && rows(&same.moves) == rows(&full.moves));
        let mut progress = fresh().unwrap();
        let stopped = egs
            .resume_peg(&mut progress, &one_state, 1, &[])
            .unwrap()
            .unwrap();
        assert!(!stopped.exact);
        assert!(matches!(progress.change(&first, C::Pause), S::Running));
        assert!(matches!(progress.change(&first, C::Pause), S::Paused));
        let paused = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let paused = paused.unwrap().unwrap();
        assert!(paused.best_move.as_ref() == Some(&second));
        assert_eq!(paused.win_pct, full.moves[1].win_pct);
        assert_eq!(Some(paused.expected_margin), full.moves[1].expected_margin);
        let at = paused.moves.iter().position(|m| m.play == first);
        assert!(at.is_none_or(|at| at + 1 == paused.moves.len()));
        assert!(matches!(progress.change(&first, C::Resume), S::Paused));
        assert!(!progress.is_done());
        let resumed = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let resumed = resumed.unwrap().unwrap();
        assert!(resumed.best_move == full.best_move);
        assert!(rows(&resumed.moves) == rows(&full.moves));
        progress.change(&first, C::Pause);
        let listed = progress.answer_moves(0..usize::MAX);
        assert!(rows(&listed[..1]) == rows(&full.moves[1..2]));
        assert!(rows(&listed[listed.len() - 1..]) == rows(&full.moves[..1]));
        progress.change(&first, C::Resume);
        let resumed = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let resumed = resumed.unwrap().unwrap();
        assert!(resumed.best_move == full.best_move);
        assert!(rows(&resumed.moves) == rows(&full.moves));
        assert!(matches!(progress.change(&second, C::Remove), S::Running));
        assert!(matches!(progress.change(&second, C::Pause), S::Absent));
        let removed = progress.answer_moves(0..usize::MAX);
        assert!(removed.len() + 1 == full.moves.len());
        assert!(removed.iter().all(|m| m.play != second));
        assert!(matches!(progress.change(&second, C::Add), S::Absent));
        assert!(!progress.is_done());
        let added = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        let added = added.unwrap().unwrap();
        assert!(added.best_move == full.best_move && rows(&added.moves) == rows(&full.moves));
        let mut threads = fresh().unwrap();
        threads.change(&first, C::Pause);
        let two = egs.resume_peg(&mut threads, &super::Limits::NONE, 2, &[]);
        assert!(two.unwrap().unwrap().best_move.as_ref() == Some(&second));
        let pass = movegen::Play::Exchange {
            tiles: [1u8; 7][..].into(),
        };
        assert!(matches!(progress.change(&pass, C::Add), S::Absent));
        for m in &full.moves {
            progress.change(&m.play, C::Pause);
        }
        let held = egs.resume_peg(&mut progress, &super::Limits::NONE, 1, &[]);
        assert!(held.unwrap().unwrap().best_move.is_some());
    }
}
