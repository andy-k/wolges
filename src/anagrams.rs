// Copyright (C) 2020-2026 Andy Kurnia.

use super::{alphagram, error, game_config, kwg};

const FILTER_BLOCK_BITS: usize = crate::CACHE_LINE_BYTES * u8::BITS as usize;
const FILTER_BLOCK_WORDS: usize = FILTER_BLOCK_BITS / u64::BITS as usize;
const FILTER_BLOCK_SHIFT: u32 = FILTER_BLOCK_BITS.trailing_zeros();
// two probes a key: fewer cost more in false hits, more cost more to probe
const FILTER_PROBES: usize = 2;
// the bits a filter spends on each key; the blank filter gets fewer, since
// only a rack with a blank reads it
const KEY_FILTER_BITS: usize = 32;
const BLANK_FILTER_BITS: usize = 16;

// the filters' hash is the high half of key * KEY_MUL (mod 2^128): three
// multiplies side by side, where a mix chains two through six shifts and xors.
// A key fixes its length, so the length takes no part. KEY_MUL is Fibonacci
// hashing's multiplier at 128 bits, floor(2^128 * (sqrt(5) - 1) / 2) =
// 0x9e3779b97f4a7c15f39cc0605cedc834, made odd by or-ing 1: its top 64 bits
// are the 64-bit multiplier described at
// https://en.wikipedia.org/wiki/Hash_function#Fibonacci_hashing
const KEY_MUL: u128 = 0x9e3779b97f4a7c15f39cc0605cedc835;

// a key's part: the filters hash it, and the part of a sum of keys is the sum
// of their parts (mod 2^128), so a caller adding keys may add their parts
#[inline(always)]
pub fn key_part(key: u128) -> u128 {
    key.wrapping_mul(KEY_MUL)
}

#[inline(always)]
fn filter_hash(part: u128) -> u64 {
    (part >> 64) as u64
}

// a key's hash for a table that picks its slot by the low bits: the filters'
// hash with its bytes swapped, so the low byte is the product's top byte,
// which every bit of the key reaches
#[inline(always)]
pub fn key_hash(key: u128) -> u64 {
    part_hash(key_part(key))
}

// key_hash of the key whose part this is
#[inline(always)]
pub fn part_hash(part: u128) -> u64 {
    filter_hash(part).swap_bytes()
}

#[inline(always)]
fn filter_blocks(keys: usize, bits: usize) -> usize {
    (keys * bits).div_ceil(FILTER_BLOCK_BITS)
}

// the block a hash picks, by multiply-shift, so any count of blocks will do
#[inline(always)]
fn filter_block(h: u64, blocks: usize) -> usize {
    (((h >> 32) * blocks as u64) >> 32) as usize
}

#[inline(always)]
fn filter_bytes(keys: usize, bits: usize) -> usize {
    if keys == 0 {
        return 0;
    }
    filter_blocks(keys, bits) * FILTER_BLOCK_WORDS * std::mem::size_of::<u64>()
}

// the most tiles a play's word holds: no window is longer than the board, and
// a rack's tiles alone spell no longer
#[inline(always)]
fn longest_play(game_config: &game_config::GameConfig) -> u8 {
    let dim = game_config.board_layout().dim();
    (dim.rows.max(dim.cols) as u8).max(game_config.rack_size())
}

// the bytes std's hash table of this capacity allocates: its slots, a power of
// two keeping an eighth free (a quarter below eight), padded to where the
// control bytes start, then a control byte a slot and a group's worth more
// (16, the widest group)
#[inline(always)]
fn table_bytes<T>(capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let slots = if capacity < 4 {
        4
    } else if capacity < 8 {
        8
    } else {
        (capacity * 8 / 7).next_power_of_two()
    };
    (slots * std::mem::size_of::<T>()).next_multiple_of(std::mem::align_of::<T>().max(16))
        + slots
        + 16
}

// what a build holds at once, refused before the allocation that would take it
// past max, and the scratch it works in
struct Ledger {
    budget: Budget,
    scratch: ArmScratch,
}

struct Budget {
    live: usize,
    max: usize,
    refused: bool,
}

// an Anagrams build's scratch: its keyed words, the counts by length, the word
// offsets, the blank pairs, and the buffers of its graph walks. On a rebuild
// it also keeps the previous tables and their layout.
#[derive(Default)]
pub struct ArmScratch {
    keyed: Vec<(u8, KeyBytes, u32)>,
    keys_of: Vec<usize>,
    pairs_of: Vec<usize>,
    at: Vec<u32>,
    pairs: Vec<(KeyBytes, u32, u8)>,
    merge_pairs: Vec<(KeyBytes, u32, u8)>,
    word: Vec<u8>,
    counts: Vec<u32>,
    marks: Vec<u8>,
    outs: AnagramsLists,
    layout: Option<alphagram::KeyLayout>,
    keep: bool, // build buffers kept for a rebuild, else freed
}

// the lists of an Anagrams, kept between builds
#[derive(Default)]
struct AnagramsLists {
    arena: Vec<u8>,
    groups: Vec<Table<u32>>,
    blanked: Vec<Table<u32>>,
    answer_ats: Vec<u32>,
    answer_tiles: Vec<u8>,
    filter: Vec<u64>,
    blank_filter: Vec<u64>,
}

impl Ledger {
    #[inline(always)]
    fn up_to(max: usize) -> Self {
        Self {
            budget: Budget {
                live: 0,
                max,
                refused: false,
            },
            scratch: ArmScratch::default(),
        }
    }

    #[inline(always)]
    fn take(&mut self, bytes: usize) -> Option<()> {
        self.budget.take(bytes)
    }

    #[inline(always)]
    fn give(&mut self, bytes: usize) {
        self.budget.give(bytes)
    }
}

impl Budget {
    #[inline(always)]
    fn take(&mut self, bytes: usize) -> Option<()> {
        match self.live.checked_add(bytes) {
            Some(live) if live <= self.max => {
                self.live = live;
                Some(())
            }
            _ => {
                self.refused = true;
                None
            }
        }
    }

    #[inline(always)]
    fn give(&mut self, bytes: usize) {
        self.live -= bytes;
    }
}

// a key layout holds two bytes a tile, after a third while it is made
#[inline(always)]
fn layout_for_config(
    game_config: &game_config::GameConfig,
    ledger: &mut Ledger,
) -> Option<alphagram::KeyLayout> {
    let tiles = game_config.alphabet().len() as usize;
    ledger.take(3 * tiles)?;
    let dim = game_config.board_layout().dim();
    let side = dim.rows.max(dim.cols) as u8;
    // the tables before's layout, where it is this one
    let layout = match (ledger.scratch.layout.take())
        .filter(|layout| layout.is_of(game_config.alphabet(), side))
    {
        Some(layout) => Some(layout),
        None => alphagram::KeyLayout::of(game_config.alphabet(), side),
    };
    ledger.give(tiles);
    layout
}

// how a table's words are keyed while it is built, and what it keeps of the
// keys: a packed layout, or nibbles (for a square board of one side, keeping
// the game's layout, whose counts are the nibbles' counts)
trait KeyBuild {
    fn key_of(&self, word: &[u8]) -> Option<u128>;
    fn count_in(&self, key: u128, tile: u8) -> u8;
    fn last_tile(&self) -> error::Returns<u8>;

    #[inline(always)]
    fn tiles_in(&self, key: u128, last_tile: u8) -> impl Iterator<Item = u8> + '_ {
        (1..=last_tile).filter(move |&tile| self.count_in(key, tile) > 0)
    }

    fn place_value(&self, tile: u8) -> u128;
    fn kept(self) -> (alphagram::KeyLayout, u8);
}

impl KeyBuild for alphagram::KeyLayout {
    #[inline(always)]
    fn key_of(&self, word: &[u8]) -> Option<u128> {
        alphagram::KeyLayout::key_of(self, word)
    }

    #[inline(always)]
    fn count_in(&self, key: u128, tile: u8) -> u8 {
        alphagram::KeyLayout::count_in(self, key, tile)
    }

    #[inline(always)]
    fn last_tile(&self) -> error::Returns<u8> {
        alphagram::KeyLayout::last_tile(self)
    }

    #[inline(always)]
    fn place_value(&self, tile: u8) -> u128 {
        alphagram::KeyLayout::place_value(self, tile)
    }

    #[inline(always)]
    fn kept(self) -> (alphagram::KeyLayout, u8) {
        (self, 0)
    }
}

// keys by nibbles: each tile counted up to the game's layout's most of it, for
// a square board of side
struct NibbleKeys {
    layout: alphagram::KeyLayout,
    side: u8,
}

impl KeyBuild for NibbleKeys {
    #[inline(always)]
    fn key_of(&self, word: &[u8]) -> Option<u128> {
        alphagram::Nibble::key_of(self.layout.max_counts(), word)
    }

    #[inline(always)]
    fn count_in(&self, key: u128, tile: u8) -> u8 {
        alphagram::KeyPlaces::count_in(&alphagram::Nibble, key, tile)
    }

    #[inline(always)]
    fn last_tile(&self) -> error::Returns<u8> {
        self.layout.last_tile()
    }

    #[inline(always)]
    fn place_value(&self, tile: u8) -> u128 {
        alphagram::KeyPlaces::place_value(&alphagram::Nibble, tile)
    }

    #[inline(always)]
    fn kept(self) -> (alphagram::KeyLayout, u8) {
        (self.layout, self.side)
    }
}

// one arena, sorted by length, then alphagram, then word
pub struct Anagrams {
    layout: alphagram::KeyLayout,
    max_word_len: u8,
    nibble_side: u8, // the board side of nibble keys, else 0
    arena: Vec<u8>,
    groups: Vec<Table<u32>>,
    blanked: Vec<Table<u32>>,
    answer_ats: Vec<u32>,
    answer_tiles: Vec<u8>,
    filter: Vec<u64>,
    filter_block_count: usize,
    blank_filter: Vec<u64>,
    blank_filter_block_count: usize,
}

// in the tile of a blank's last answer for a key; no tile has it
const LAST: u8 = 0x80;

#[derive(Default)]
struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }

    #[inline(always)]
    fn write_u128(&mut self, v: u128) {
        self.0 ^= key_hash(v);
    }
}

// a key as the tables keep it: a u128's bytes, so no record holding one is
// padded to 16-byte alignment; equal, ordered and hashed as that u128
#[derive(Clone, PartialEq, Eq)]
struct KeyBytes([u8; 16]);

impl KeyBytes {
    #[inline(always)]
    fn of(key: u128) -> Self {
        Self(key.to_ne_bytes())
    }

    #[inline(always)]
    fn key(&self) -> u128 {
        u128::from_ne_bytes(self.0)
    }
}

impl Ord for KeyBytes {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}

impl PartialOrd for KeyBytes {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::hash::Hash for KeyBytes {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u128(self.key());
    }
}

fn compare_blank_pairs(a: &(KeyBytes, u32, u8), b: &(KeyBytes, u32, u8)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
}

fn sort_blank_pairs(
    pairs: &mut Vec<(KeyBytes, u32, u8)>,
    merge: &mut Vec<(KeyBytes, u32, u8)>,
    parallel: bool,
) {
    let middle = pairs.len() / 2;
    if !parallel || middle < 2 {
        pairs.sort_unstable_by(compare_blank_pairs);
        return;
    }
    let (left, right) = pairs.split_at_mut(middle);
    let sorted = std::thread::scope(|scope| {
        if std::thread::Builder::new()
            .spawn_scoped(scope, || left.sort_unstable_by(compare_blank_pairs))
            .is_err()
        {
            return false;
        }
        right.sort_unstable_by(compare_blank_pairs);
        true
    });
    if !sorted {
        pairs.sort_unstable_by(compare_blank_pairs);
        return;
    }
    merge.clear();
    merge.reserve(left.len() + right.len());
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        if compare_blank_pairs(&left[i], &right[j]).is_le() {
            merge.push(left[i].clone());
            i += 1;
        } else {
            merge.push(right[j].clone());
            j += 1;
        }
    }
    merge.extend_from_slice(&left[i..]);
    merge.extend_from_slice(&right[j..]);
    std::mem::swap(pairs, merge);
}

type Table<V> = std::collections::HashMap<KeyBytes, V, std::hash::BuildHasherDefault<KeyHasher>>;

impl Anagrams {
    // one-word rules only: its table holds the graph's words, though a
    // woadwage or jumbled woadwage game's caller may build it; ArmTables
    // builds none for either
    #[inline(always)]
    pub fn build_for_config<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
    ) -> error::Returns<Option<Self>> {
        Self::build_for_config_within(g, game_config, &mut Ledger::up_to(usize::MAX))
    }

    #[inline(always)]
    fn build_for_config_within<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        ledger: &mut Ledger,
    ) -> error::Returns<Option<Self>> {
        match layout_for_config(game_config, ledger) {
            Some(layout) => Self::build_within(g, layout, longest_play(game_config), ledger),
            None => Ok(None),
        }
    }

    // one-word rules only: its table holds the graph's words, so its caller
    // never builds it for a woadwage game
    pub fn build<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        layout: alphagram::KeyLayout,
        longest: u8,
    ) -> error::Returns<Option<Self>> {
        Self::build_within(g, layout, longest, &mut Ledger::up_to(usize::MAX))
    }

    fn build_within<N: kwg::Node, K: KeyBuild>(
        g: &kwg::Kwg<N>,
        layout: K,
        longest: u8,
        ledger: &mut Ledger,
    ) -> error::Returns<Option<Self>> {
        let last_tile = layout.last_tile()?;
        Ok(match dawg_words(g, ledger)? {
            Some(words) => Self::build_counted(g, layout, last_tile, longest, words, ledger),
            None => None,
        })
    }

    // g's dawg holds this many words and no loop; built in the ledger's
    // scratch (the lists and tables of the tables built before, if any, their
    // memory reused)
    fn build_counted<N: kwg::Node, K: KeyBuild>(
        g: &kwg::Kwg<N>,
        layout: K,
        last_tile: u8,
        longest: u8,
        words: usize,
        ledger: &mut Ledger,
    ) -> Option<Self> {
        let Ledger { budget, scratch } = ledger;
        let ArmScratch {
            keyed,
            keys_of,
            pairs_of,
            at,
            pairs,
            merge_pairs,
            word,
            outs,
            keep,
            ..
        } = scratch;
        let keep = *keep;
        // a capped build returns each released buffer's bytes to its budget.
        let reuse_scratch = keep || budget.max == usize::MAX;
        // each word the layout keys, by length, key, then its place among the
        // words walked, none longer than longest
        budget.take(words * std::mem::size_of::<(u8, KeyBytes, u32)>())?;
        keyed.clear();
        keyed.reserve_exact(words);
        let mut index = 0u32;
        budget.take(longest as usize)?;
        word.reserve_exact(longest as usize);
        for_each_word(g, longest as usize, word, &mut |w| {
            if let Some(key) = layout.key_of(w) {
                keyed.push((w.len() as u8, KeyBytes::of(key), index));
            }
            index += 1;
        });
        if !reuse_scratch {
            drop(std::mem::take(word));
        }
        budget.give(longest as usize);
        keyed.sort_unstable();

        // every table and buffer below is made at its size: the keys of each
        // length, and the pairs a blank makes of them, one per tile of a key
        let lengths = keyed.last().map_or(0, |k| k.0 as usize) + 1;
        budget.take(2 * lengths * std::mem::size_of::<usize>())?;
        keys_of.clear();
        keys_of.reserve_exact(lengths);
        keys_of.resize(lengths, 0);
        pairs_of.clear();
        pairs_of.reserve_exact(lengths);
        pairs_of.resize(lengths, 0);
        for group in keyed.chunk_by(|a, b| (a.0, &a.1) == (b.0, &b.1)) {
            keys_of[group[0].0 as usize] += 1;
            pairs_of[group[0].0 as usize] += layout.tiles_in(group[0].1.key(), last_tile).count();
        }

        // where each word's letters go in the arena, by index; u32::MAX for a
        // word left out
        budget.take(index as usize * std::mem::size_of::<u32>())?;
        at.clear();
        at.reserve_exact(index as usize);
        at.resize(index as usize, u32::MAX);
        let mut letters = 0usize;
        budget.take(2 * lengths * std::mem::size_of::<Table<u32>>())?;
        // each length's pair of tables keeps its own memory on a rebuild
        let mut groups = std::mem::take(&mut outs.groups);
        let mut blanked = std::mem::take(&mut outs.blanked);
        groups.reserve_exact(lengths.saturating_sub(groups.len()));
        blanked.reserve_exact(lengths.saturating_sub(blanked.len()));
        groups.resize_with(lengths, Table::default);
        blanked.resize_with(lengths, Table::default);
        let all_pairs = pairs_of.iter().sum::<usize>();
        budget.take(all_pairs * (std::mem::size_of::<u32>() + std::mem::size_of::<u8>()))?;
        let mut answer_ats = std::mem::take(&mut outs.answer_ats);
        let mut answer_tiles = std::mem::take(&mut outs.answer_tiles);
        answer_ats.clear();
        answer_ats.reserve_exact(all_pairs);
        answer_tiles.clear();
        answer_tiles.reserve_exact(all_pairs);
        let mut runs = keyed.chunk_by(|a, b| a.0 == b.0).peekable();
        let parallel_sort = !cfg!(target_family = "wasm")
            && budget.max == usize::MAX
            && crate::parallelism::available() > 1;
        for len in 0..lengths {
            budget.take(table_bytes::<(KeyBytes, u32)>(keys_of[len]))?;
            let table = &mut groups[len];
            table.clear();
            table.reserve(keys_of[len]);
            let pair_bytes = pairs_of[len] * std::mem::size_of::<(KeyBytes, u32, u8)>();
            budget.take(pair_bytes)?;
            pairs.clear();
            pairs.reserve_exact(pairs_of[len]);
            if let Some(run) = runs.next_if(|run| run[0].0 as usize == len) {
                for group in run.chunk_by(|a, b| a.1 == b.1) {
                    let key = group[0].1.key();
                    let group_at = u32::try_from(letters).ok()?;
                    for &(_, _, index) in group {
                        at[index as usize] = u32::try_from(letters).ok()?;
                        letters += len;
                    }
                    // the group's words end at an END
                    letters += 1;
                    table.insert(group[0].1.clone(), group_at);
                    for tile in layout.tiles_in(key, last_tile) {
                        pairs.push((KeyBytes::of(key - layout.place_value(tile)), group_at, tile));
                    }
                }
            }

            // within a group, removing each tile gives a different key.
            // a length's pairs, emptied before the next length's are made
            sort_blank_pairs(pairs, merge_pairs, parallel_sort);
            let blank_keys = pairs.chunk_by(|a, b| a.0 == b.0).count();
            budget.take(table_bytes::<(KeyBytes, u32)>(blank_keys))?;
            let table = &mut blanked[len];
            table.clear();
            table.reserve(blank_keys);
            for group in pairs.chunk_by(|a, b| a.0 == b.0) {
                table.insert(group[0].0.clone(), u32::try_from(answer_ats.len()).ok()?);
                answer_ats.extend(group.iter().map(|&(_, at, _)| at));
                answer_tiles.extend(group.iter().map(|&(_, _, tile)| tile));
                if let Some(last) = answer_tiles.last_mut() {
                    *last |= LAST;
                }
            }
            pairs.clear();
            if !reuse_scratch {
                drop(std::mem::take(pairs));
            }
            budget.give(pair_bytes);
        }
        keyed.clear();
        merge_pairs.clear();
        if !keep {
            if reuse_scratch {
                drop(std::mem::take(pairs));
            }
            drop(std::mem::take(merge_pairs));
            drop(std::mem::take(keyed));
        }
        budget.give(words * std::mem::size_of::<(u8, KeyBytes, u32)>());

        // every offset into the arena, a group's above all, below u32::MAX
        // (movegen marks a group not looked up yet by it)
        if u32::try_from(letters).is_err() {
            return None;
        }
        budget.take(letters)?;
        let mut arena = std::mem::take(&mut outs.arena);
        arena.clear();
        arena.reserve_exact(letters);
        arena.resize(letters, alphagram::END);
        let mut index = 0usize;
        budget.take(longest as usize)?;
        word.reserve_exact(longest as usize);
        for_each_word(g, longest as usize, word, &mut |w| {
            if at[index] != u32::MAX {
                arena[at[index] as usize..][..w.len()].copy_from_slice(w);
            }
            index += 1;
        });
        if !keep {
            drop(std::mem::take(word));
        }
        budget.give(longest as usize);
        at.clear();
        if !keep {
            drop(std::mem::take(at));
        }
        budget.give(index * std::mem::size_of::<u32>());

        let key_count = groups.iter().map(|t| t.len()).sum::<usize>();
        budget.take(filter_bytes(key_count, KEY_FILTER_BITS))?;
        let mut filter = std::mem::take(&mut outs.filter);
        let filter_block_count = Self::filter_of(&groups, key_count, KEY_FILTER_BITS, &mut filter);
        let blank_key_count = blanked.iter().map(|t| t.len()).sum::<usize>();
        budget.take(filter_bytes(blank_key_count, BLANK_FILTER_BITS))?;
        let mut blank_filter = std::mem::take(&mut outs.blank_filter);
        let blank_filter_block_count = Self::filter_of(
            &blanked,
            blank_key_count,
            BLANK_FILTER_BITS,
            &mut blank_filter,
        );
        let (layout, nibble_side) = layout.kept();
        Some(Anagrams {
            layout,
            max_word_len: longest,
            nibble_side,
            filter,
            filter_block_count,
            blank_filter,
            blank_filter_block_count,
            arena,
            groups,
            blanked,
            answer_ats,
            answer_tiles,
        })
    }

    #[inline(always)]
    fn filter_may_hold(&self, part: u128) -> bool {
        Self::filter_may_hold_in(&self.filter, self.filter_block_count, part)
    }

    #[inline(always)]
    fn blank_filter_may_hold(&self, part: u128) -> bool {
        Self::filter_may_hold_in(&self.blank_filter, self.blank_filter_block_count, part)
    }

    #[inline(always)]
    fn filter_may_hold_in(filter: &[u64], blocks: usize, part: u128) -> bool {
        if filter.is_empty() {
            return true;
        }
        let h = filter_hash(part);
        let base = filter_block(h, blocks) * FILTER_BLOCK_WORDS;
        let mut probe = h;
        for _ in 0..FILTER_PROBES {
            let bit = probe as usize & (FILTER_BLOCK_BITS - 1);
            if filter[base + (bit >> 6)] >> (bit & 63) & 1 == 0 {
                return false;
            }
            probe >>= FILTER_BLOCK_SHIFT;
        }
        true
    }

    // the filter of the groups' keys, into filter (its memory kept), and its
    // blocks
    #[inline(always)]
    fn filter_of<V>(groups: &[Table<V>], keys: usize, bits: usize, filter: &mut Vec<u64>) -> usize {
        filter.clear();
        if keys == 0 {
            return 0;
        }
        let blocks = filter_blocks(keys, bits);
        filter.reserve_exact(blocks * FILTER_BLOCK_WORDS);
        filter.resize(blocks * FILTER_BLOCK_WORDS, 0);
        for table in groups {
            for key in table.keys() {
                let h = filter_hash(key_part(key.key()));
                let base = filter_block(h, blocks) * FILTER_BLOCK_WORDS;
                let mut probe = h;
                for _ in 0..FILTER_PROBES {
                    let bit = probe as usize & (FILTER_BLOCK_BITS - 1);
                    filter[base + (bit >> 6)] |= 1u64 << (bit & 63);
                    probe >>= FILTER_BLOCK_SHIFT;
                }
            }
        }
        blocks
    }

    #[inline(always)]
    pub fn words_of(&self, len: u8, at: u32) -> alphagram::Words<'_> {
        alphagram::Words {
            words: &self.arena[at as usize..],
            len,
        }
    }

    // the bytes it holds
    #[inline(always)]
    fn bytes(&self) -> usize {
        fn tables<V>(tables: &[Table<V>]) -> usize {
            std::mem::size_of_val(tables)
                + tables
                    .iter()
                    .map(|table| table_bytes::<(KeyBytes, V)>(table.capacity()))
                    .sum::<usize>()
        }
        self.arena.len()
            + tables(&self.groups)
            + tables(&self.blanked)
            + std::mem::size_of_val(&*self.answer_ats)
            + std::mem::size_of_val(&*self.answer_tiles)
            + std::mem::size_of_val(&*self.filter)
            + std::mem::size_of_val(&*self.blank_filter)
    }
}

impl Anagrams {
    #[inline(always)]
    pub fn layout(&self) -> &alphagram::KeyLayout {
        &self.layout
    }

    // the side of the square board these are played on, keyed by nibbles; none
    // for tables keyed by their layout
    #[inline(always)]
    pub fn nibble_side(&self) -> Option<u8> {
        (self.nibble_side != 0).then_some(self.nibble_side)
    }

    // they hold every word a game of this config can play, keyed as it keys
    #[inline(always)]
    pub fn fit(&self, game_config: &game_config::GameConfig) -> bool {
        let dim = game_config.board_layout().dim();
        self.layout
            .matches(game_config.alphabet(), dim.rows.max(dim.cols) as u8)
            && self.max_word_len >= longest_play(game_config)
    }

    #[inline(always)]
    pub fn words(&self, key: alphagram::Key, len: u8) -> Option<alphagram::Words<'_>> {
        if !self.filter_may_hold(key_part(key.0)) {
            return None;
        }
        Some(self.words_of(
            len,
            *self.groups.get(len as usize)?.get(&KeyBytes::of(key.0))?,
        ))
    }

    #[inline(always)]
    pub fn group_at(&self, key: alphagram::Key, len: u8) -> Option<u32> {
        if !self.filter_may_hold(key_part(key.0)) {
            return None;
        }
        self.group_at_held(key, len)
    }

    // the key filter's answer with every probe read and and-ed, no branch on
    // each, for a caller probing a run of keys at once
    #[inline(always)]
    pub fn may_hold(&self, key: alphagram::Key) -> bool {
        self.may_hold_part(key_part(key.0))
    }

    // may_hold of the key whose part (key_part) this is
    #[inline(always)]
    pub fn may_hold_part(&self, part: u128) -> bool {
        Self::probe_all(&self.filter, self.filter_block_count, part)
    }

    // the blank filter's answer as may_hold_part's: some tile added to the key
    // whose part this is may key a word
    #[inline(always)]
    pub fn blank_may_hold_part(&self, part: u128) -> bool {
        Self::probe_all(&self.blank_filter, self.blank_filter_block_count, part)
    }

    // a filter's answer with every probe read and and-ed, no branch on each
    #[inline(always)]
    fn probe_all(filter: &[u64], blocks: usize, part: u128) -> bool {
        if filter.is_empty() {
            return true;
        }
        let h = filter_hash(part);
        let base = filter_block(h, blocks) * FILTER_BLOCK_WORDS;
        let block = &filter[base..base + FILTER_BLOCK_WORDS];
        let mut probe = h;
        let mut all = 1u64;
        for _ in 0..FILTER_PROBES {
            let bit = probe as usize & (FILTER_BLOCK_BITS - 1);
            all &= block[bit >> 6] >> (bit & 63);
            probe >>= FILTER_BLOCK_SHIFT;
        }
        all & 1 != 0
    }

    // group_at for a key may_hold has passed: the table alone
    #[inline(always)]
    pub fn group_at_held(&self, key: alphagram::Key, len: u8) -> Option<u32> {
        self.groups
            .get(len as usize)?
            .get(&KeyBytes::of(key.0))
            .copied()
    }

    #[inline(always)]
    pub fn words_at(&self, at: alphagram::WordsAt) -> alphagram::Words<'_> {
        self.words_of(at.len, at.at)
    }

    #[inline(always)]
    pub fn blank_groups<F: FnMut(u8, alphagram::WordsAt)>(
        &self,
        key: alphagram::Key,
        len: u8,
        ok: u64,
        mut f: F,
    ) {
        if !self.blank_filter_may_hold(key_part(key.0)) {
            return;
        }
        let Some(table) = self.blanked.get(len as usize) else {
            return;
        };
        let Some(&run) = table.get(&KeyBytes::of(key.0)) else {
            return;
        };
        let run = run as usize;
        for (&marked, &at) in self.answer_tiles[run..].iter().zip(&self.answer_ats[run..]) {
            let tile = marked & !LAST;
            if ok >> tile & 1 != 0 {
                f(tile, alphagram::WordsAt { at, len });
            }
            if marked & LAST != 0 {
                break;
            }
        }
    }
}

pub struct RackLengths {
    layout: alphagram::KeyLayout,
    present: std::collections::HashSet<u128, std::hash::BuildHasherDefault<KeyHasher>>,
    run_letters: kwg::RunBits, // the graph's (Kwg::run_bits_if), if kept
}

impl RackLengths {
    // one-word rules only: its table holds the graph's words, though a
    // woadwage or jumbled woadwage game's caller may build it; ArmTables
    // builds none for either
    #[inline(always)]
    pub fn build_for_config<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
    ) -> error::Returns<Option<Self>> {
        Self::build_for_config_within(g, game_config, &mut Ledger::up_to(usize::MAX))
    }

    #[inline(always)]
    fn build_for_config_within<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        ledger: &mut Ledger,
    ) -> error::Returns<Option<Self>> {
        match layout_for_config(game_config, ledger) {
            Some(layout) => Self::build_within(g, layout, game_config.rack_size() as usize, ledger),
            None => Ok(None),
        }
    }

    fn build_within<N: kwg::Node>(
        g: &kwg::Kwg<N>,
        layout: alphagram::KeyLayout,
        max_tiles: usize,
        ledger: &mut Ledger,
    ) -> error::Returns<Option<Self>> {
        if refuse_a_loop(g, ledger)?.is_none() || ledger.take(max_tiles).is_none() {
            return Ok(None);
        }
        let mut present =
            std::collections::HashSet::<u128, std::hash::BuildHasherDefault<KeyHasher>>::default();
        let mut room = true;
        let mut word = std::mem::take(&mut ledger.scratch.word);
        word.reserve_exact(max_tiles);
        for_each_word(g, max_tiles, &mut word, &mut |w| {
            let Some(key) = layout.key_of(w) else {
                return;
            };
            // an insert into a full set moves it to one twice the size, both
            // held while it moves
            let full = room && present.len() == present.capacity();
            if full {
                room = ledger
                    .take(table_bytes::<u128>(present.capacity() + 1))
                    .is_some();
            }
            if room {
                let old = table_bytes::<u128>(present.capacity());
                present.insert(key);
                if full {
                    ledger.give(old);
                }
            }
        });
        if ledger.scratch.keep {
            ledger.scratch.word = word;
        } else {
            drop(word);
        }
        ledger.give(max_tiles);
        if !room {
            return Ok(None);
        }
        let run_letters = g.run_bits_if(|bytes| ledger.take(bytes).is_some());
        Ok(Some(Self {
            layout,
            present,
            run_letters,
        }))
    }

    #[inline(always)]
    pub fn layout(&self) -> &alphagram::KeyLayout {
        &self.layout
    }

    #[inline(always)]
    pub fn contains(&self, key: u128) -> bool {
        self.present.contains(&key)
    }

    // by node, the tiles from it to the end of its run
    // (kwg::Kwg::run_letter_bits), kept when the graph's runs ascend: the lean
    // arm's walk then goes straight to a tile's node
    #[inline(always)]
    pub fn run_letter_bits(&self) -> Option<&[u64]> {
        self.run_letters.bits()
    }

    // the graph's run letters, kept or not, for its solvers to share
    #[inline(always)]
    pub fn run_letters(&self) -> &kwg::RunBits {
        &self.run_letters
    }

    // the bytes it holds
    #[inline(always)]
    fn bytes(&self) -> usize {
        table_bytes::<u128>(self.present.capacity())
            + (self.run_letters.bits()).map_or(0, |bits| kwg::RunBits::bytes_for(bits.len()))
    }
}

// what the generator reads beside the word graph: the anagrams, or on the lean
// arm the rack lengths alone
pub enum ArmTables {
    Anagrams(Anagrams),
    RackLengths(RackLengths),
    None,
}

// the board sides nibble keys are compiled for: one, a square board of 15
// (KurniaMoveGenerator::gen_moves_tables). None for 21: a super game's counts
// of a tile reach past 15 where its tiles and blanks run to 16 or more, as
// english's do, so its keys cannot be nibbles, and the super games that would
// fit (catalan, german) are too few to pay for an instance of their own.
const NIBBLE_SIDES: [u8; 1] = [15];

impl ArmTables {
    // the tables of the arm the game config is detected for: with lean or for
    // a jumbled game, the lean arm's; else tables keyed by nibbles where they
    // fit the game (a classic game on a square board of a side in
    // NIBBLE_SIDES), else by their layout; else none (the lean arm). A
    // woadwage game, jumbled or not, has none: a joined pair is in no table of
    // the graph's words
    #[inline]
    pub fn build<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        lean: bool,
    ) -> error::Returns<Self> {
        Self::build_in(kwg, game_config, lean, &mut Ledger::up_to(usize::MAX))
    }

    // the same tables, built in place of these, in their memory and the
    // scratch's (kept by the caller from one build to the next); none (the
    // lean arm) if building them would hold more than max_bytes at once
    #[inline]
    pub fn rebuild<N: kwg::Node>(
        &mut self,
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        lean: bool,
        scratch: &mut ArmScratch,
        max_bytes: usize,
    ) -> error::Returns<()> {
        if let Self::Anagrams(old) = std::mem::replace(self, Self::None) {
            let outs = &mut scratch.outs;
            scratch.layout = Some(old.layout);
            outs.arena = old.arena;
            outs.groups = old.groups;
            outs.blanked = old.blanked;
            outs.answer_ats = old.answer_ats;
            outs.answer_tiles = old.answer_tiles;
            outs.filter = old.filter;
            outs.blank_filter = old.blank_filter;
        }
        let mut ledger = Ledger::up_to(max_bytes);
        ledger.scratch = std::mem::take(scratch);
        ledger.scratch.keep = true;
        let built = Self::build_in(kwg, game_config, lean, &mut ledger);
        *scratch = ledger.scratch;
        let built = built?;
        if !ledger.budget.refused {
            *self = built;
        }
        Ok(())
    }

    // the tables, or none if building them would hold more than max_bytes at
    // once; a build is stopped before the allocation that would pass it
    #[inline]
    pub fn build_within<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        lean: bool,
        max_bytes: usize,
    ) -> error::Returns<Option<Self>> {
        let mut ledger = Ledger::up_to(max_bytes);
        let tables = Self::build_in(kwg, game_config, lean, &mut ledger)?;
        Ok((!ledger.budget.refused).then_some(tables))
    }

    #[inline]
    fn build_in<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        lean: bool,
        ledger: &mut Ledger,
    ) -> error::Returns<Self> {
        // a jumbled game is the lean arm's, whose walk beats the tables there
        let jumbled = match game_config.game_rules() {
            game_config::GameRules::Classic => false,
            game_config::GameRules::Jumbled => true,
            game_config::GameRules::Woadwage | game_config::GameRules::JumbledWoadwage => {
                return Ok(Self::None);
            }
        };
        if lean || jumbled {
            return Ok(
                RackLengths::build_for_config_within(kwg, game_config, ledger)?
                    .map_or(Self::None, Self::RackLengths),
            );
        }
        match Self::nibbles_in(kwg, game_config, ledger)? {
            Some(tables) => Ok(tables),
            None => Self::layout_in(kwg, game_config, ledger),
        }
    }

    // tables keyed by their layout, or none, even where nibbles fit the game
    // (for the tests that set them against nibble keys)
    #[cfg(test)]
    #[inline]
    pub(crate) fn build_by_layout<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
    ) -> error::Returns<Self> {
        let mut ledger = Ledger::up_to(usize::MAX);
        // a jumbled game is the lean arm's, whatever arm is asked for
        match game_config.game_rules() {
            game_config::GameRules::Classic => {}
            game_config::GameRules::Jumbled
            | game_config::GameRules::JumbledWoadwage
            | game_config::GameRules::Woadwage => {
                return Self::build_in(kwg, game_config, true, &mut ledger);
            }
        }
        Self::layout_in(kwg, game_config, &mut ledger)
    }

    #[inline]
    fn layout_in<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        ledger: &mut Ledger,
    ) -> error::Returns<Self> {
        Ok(Anagrams::build_for_config_within(kwg, game_config, ledger)?
            .map_or(Self::None, Self::Anagrams))
    }

    // the tables keyed by nibbles, where they fit the game (a classic one,
    // build_in having given a jumbled game the lean arm's): nibbles, which a
    // game of at most 32 tiles fits on a board of 15 (no word there holds more
    // than 15 of a tile)
    #[inline]
    fn nibbles_in<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        game_config: &game_config::GameConfig,
        ledger: &mut Ledger,
    ) -> error::Returns<Option<Self>> {
        let dim = game_config.board_layout().dim();
        let Ok(side) = u8::try_from(dim.rows) else {
            return Ok(None);
        };
        if dim.rows != dim.cols
            || !NIBBLE_SIDES.contains(&side)
            || game_config.alphabet().len() as usize > alphagram::Nibble::TILES
        {
            return Ok(None);
        }
        let Some(layout) = layout_for_config(game_config, ledger) else {
            return Ok(None);
        };
        Ok(Anagrams::build_within(
            kwg,
            NibbleKeys { layout, side },
            longest_play(game_config),
            ledger,
        )?
        .map(Self::Anagrams))
    }

    #[inline(always)]
    pub fn anagrams(&self) -> Option<&Anagrams> {
        match self {
            Self::Anagrams(anagrams) => Some(anagrams),
            Self::RackLengths(_) | Self::None => None,
        }
    }

    #[inline(always)]
    pub fn rack_lengths(&self) -> Option<&RackLengths> {
        match self {
            Self::RackLengths(rack_lengths) => Some(rack_lengths),
            Self::Anagrams(_) | Self::None => None,
        }
    }

    // the bytes the tables hold
    #[inline(always)]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Anagrams(anagrams) => anagrams.bytes(),
            Self::RackLengths(rack_lengths) => rack_lengths.bytes(),
            Self::None => 0,
        }
    }
}

// the words in g's dawg, by a count that refuses a graph that loops; the count
// holds at most 4 bytes a node (a bit a node, then 4 bytes a dawg node)
#[inline(always)]
fn dawg_words<N: kwg::Node>(g: &kwg::Kwg<N>, ledger: &mut Ledger) -> error::Returns<Option<usize>> {
    let held = 4 * g.0.len();
    if ledger.take(held).is_none() {
        return Ok(None);
    }
    let ArmScratch {
        counts,
        marks,
        keep,
        ..
    } = &mut ledger.scratch;
    g.count_dawg_words_into(marks, counts)?;
    let words = match g.node_in_run(0).arc_index() {
        root if root > 0 => counts[root as usize] as usize,
        _ => 0,
    };
    if !*keep {
        (*counts, *marks) = (Vec::new(), Vec::new());
    }
    ledger.give(held);
    Ok(Some(words))
}

// g's dawg refused if it loops, by a walk that marks each node while what
// follows it is walked: a byte a node, where the lean arm needs no word count
fn refuse_a_loop<N: kwg::Node>(g: &kwg::Kwg<N>, ledger: &mut Ledger) -> error::Returns<Option<()>> {
    // each run from where it is entered, its nodes on the path (1) until it
    // ends (2); a run left for an arc of it waits in a list
    fn visit<N: kwg::Node>(g: &kwg::Kwg<N>, root: i32, state: &mut [u8]) -> error::Returns<()> {
        let looped = |to| Err(format!("the word graph loops back to node {to}").into());
        let mut waiting = Vec::new();
        let (mut from, mut p) = (root, root);
        loop {
            state[p as usize] = 1;
            let arc = g.node_in_run(p).arc_index();
            if arc > 0 {
                match state[arc as usize] {
                    0 => {
                        waiting.push((from, p));
                        (from, p) = (arc, arc);
                        continue;
                    }
                    1 => return looped(arc),
                    _ => {}
                }
            }
            // past every run that ends here
            while g.node_in_run(p).is_end() || state[p as usize + 1] != 0 {
                if !g.node_in_run(p).is_end() && state[p as usize + 1] == 1 {
                    return looped(p + 1);
                }
                state[from as usize..=p as usize].fill(2);
                match waiting.pop() {
                    Some(run) => (from, p) = run,
                    None => return Ok(()),
                }
            }
            p += 1;
        }
    }
    if ledger.take(g.0.len()).is_none() {
        return Ok(None);
    }
    let mut state = vec![0u8; g.0.len()];
    let root = g.node_in_run(0).arc_index();
    if root > 0 {
        visit(g, root, &mut state)?;
    }
    drop(state);
    ledger.give(g.0.len());
    Ok(Some(()))
}

// each word of g's dawg of at most max_len tiles, in the graph's order; g was
// counted first, so it does not loop
fn for_each_word<N: kwg::Node, F: FnMut(&[u8])>(
    g: &kwg::Kwg<N>,
    max_len: usize,
    w: &mut Vec<u8>,
    f: &mut F,
) {
    fn walk<N: kwg::Node, F: FnMut(&[u8])>(
        g: &kwg::Kwg<N>,
        mut p: i32,
        max_len: usize,
        w: &mut Vec<u8>,
        f: &mut F,
    ) {
        loop {
            let node = g.node_in_run(p);
            w.push(node.tile());
            if node.accepts() {
                f(w);
            }
            if node.arc_index() > 0 && w.len() < max_len {
                walk(g, node.arc_index(), max_len, w, f);
            }
            w.pop();
            if node.is_end() {
                break;
            }
            p += 1;
        }
    }
    let root = g.node_in_run(0).arc_index();
    if root > 0 && max_len > 0 {
        w.clear();
        walk(g, root, max_len, w, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline]
    fn three_letter_words() -> Vec<Vec<u8>> {
        let mut words = Vec::new();
        for a in 1u8..=5 {
            for b in 1u8..=5 {
                for c in 1u8..=5 {
                    if a + b + c != 9 {
                        words.push(vec![a, b, c]);
                    }
                }
            }
        }
        words
    }

    #[inline]
    fn test_layout() -> alphagram::KeyLayout {
        layout_for_config(
            &crate::game_config::make_english_game_config(),
            &mut Ledger::up_to(usize::MAX),
        )
        .unwrap()
    }

    #[inline]
    fn graph_of(words: &[Vec<u8>]) -> kwg::Kwg<kwg::Node24> {
        let mut words = words.to_vec();
        words.sort_unstable();
        let words = words
            .iter()
            .map(|w| w[..].into())
            .collect::<Vec<crate::bites::Bites>>();
        let bytes = crate::build::build(
            crate::build::BuildContent::Gaddawg,
            crate::build::BuildLayout::Wolges,
            crate::build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap()
    }

    #[inline(always)]
    fn built(words: &[Vec<u8>]) -> Anagrams {
        let longest = longest_play(&crate::game_config::make_english_game_config());
        Anagrams::build(&graph_of(words), test_layout(), longest)
            .unwrap()
            .unwrap()
    }

    #[inline]
    fn from_the_list(words: &[Vec<u8>], layout: &alphagram::KeyLayout, key: u128) -> Vec<Vec<u8>> {
        let mut want = words
            .iter()
            .filter(|w| layout.key_of(w) == Some(key))
            .map(|w| w.to_vec())
            .collect::<Vec<_>>();
        want.sort_unstable();
        want
    }

    #[inline]
    fn sorted(found: Option<alphagram::Words<'_>>) -> Vec<Vec<u8>> {
        let mut got = found
            .map(|w| w.iter().map(|w| w.to_vec()).collect::<Vec<_>>())
            .unwrap_or_default();
        got.sort_unstable();
        got
    }

    #[test]
    #[inline]
    fn nothing_the_tables_hold_is_refused_before_they_are_read() {
        let words = three_letter_words();
        let held = built(&words);
        let layout = test_layout();
        for word in &words {
            let key = layout.key_of(word).unwrap();
            assert!(
                held.filter_may_hold(key_part(key)),
                "{word:?} is in the tables and was refused",
            );
        }
        let absent = layout.key_of(&[9, 9, 9]).unwrap();
        assert!(held.words(alphagram::Fitted(absent), 3).is_none());
        assert!(held.words(alphagram::Fitted(absent), 7).is_none());
    }

    #[test]
    #[inline]
    fn a_key_answers_with_every_word_that_spells_it() {
        let words = three_letter_words();
        let held = built(&words);
        let layout = test_layout();
        let key = alphagram::Fitted(layout.key_of(&[1, 2, 3]).unwrap());
        assert_eq!(
            sorted(held.words(key.clone(), 3)),
            vec![
                vec![1u8, 2, 3],
                vec![1, 3, 2],
                vec![2, 1, 3],
                vec![2, 3, 1],
                vec![3, 1, 2],
                vec![3, 2, 1],
            ],
        );
        assert!(held.words(key.clone(), 4).is_none());
        assert!(held.words(key, 99).is_none());
    }

    #[test]
    #[inline]
    fn every_word_comes_back_for_the_key_it_spells() {
        let words = three_letter_words();
        let held = built(&words);
        let layout = test_layout();
        let mut hits = 0;
        let mut misses = 0;
        for a in 1u8..=6 {
            for b in 1u8..=6 {
                for c in 1u8..=6 {
                    let raw = layout.key_of(&[a, b, c]).unwrap();
                    let got = sorted(held.words(alphagram::Fitted(raw), 3));
                    assert_eq!(got, from_the_list(&words, &layout, raw), "{a} {b} {c}");
                    if got.is_empty() {
                        misses += 1;
                    } else {
                        hits += 1;
                    }
                }
            }
        }
        assert!(hits > 0 && misses > 0, "{hits} hit, {misses} missed");
    }

    #[test]
    #[inline]
    fn a_blank_hands_back_the_words_a_mask_would_have_found() {
        let words = three_letter_words();
        let held = built(&words);
        let layout = test_layout();
        let mut found = 0;
        for a in 1u8..=6 {
            for b in 1u8..=6 {
                let key = alphagram::Fitted(layout.key_of(&[a, b]).unwrap());
                let mut got = Vec::new();
                held.blank_groups(key.clone(), 3, u64::MAX, |_, at| {
                    got.push(sorted(Some(held.words_at(at))));
                });
                let mut want = Vec::new();
                for tile in 1u8..=6 {
                    let spelled = from_the_list(&words, &layout, key.0 + layout.place_value(tile));
                    if !spelled.is_empty() {
                        want.push(spelled);
                    }
                }
                assert_eq!(got, want, "{a} {b}");
                found += got.len();
            }
        }
        assert!(found > 0, "nothing was found");
    }

    #[test]
    #[inline]
    fn a_blank_that_doubles_a_letter_is_subtracted_back_out() {
        let words = [vec![1u8, 1, 2], vec![1, 2, 1], vec![2, 1, 1]];
        let held = built(&words);
        let layout = test_layout();
        let key = alphagram::Fitted(layout.key_of(&[1, 2]).unwrap());
        let mut got = Vec::new();
        let mut letters = Vec::new();
        held.blank_groups(key, 3, u64::MAX, |tile, at| {
            letters.push(tile);
            got.push(sorted(Some(held.words_at(at))));
        });
        assert_eq!(letters, [1]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].len(), 3);
    }

    #[test]
    #[inline]
    fn a_word_the_layout_cannot_key_is_left_out_rather_than_kept() {
        let mut counts = vec![0; usize::from(u8::MAX) + 2];
        counts[1] = 1;
        let wide = alphagram::KeyLayout::of_max_counts(&counts).unwrap();
        assert!(wide.tiles_in(wide.place_value(1)).is_err());
        counts.pop();
        let layout = alphagram::KeyLayout::of_max_counts(&counts).unwrap();
        assert_eq!(
            layout
                .tiles_in(layout.place_value(1))
                .unwrap()
                .collect::<Vec<_>>(),
            [1],
        );
        let layout = test_layout();
        let twelve = vec![1u8; 12];
        let words = [vec![1u8, 2], twelve.clone()];
        let held = built(&words);
        assert!(layout.key_of(&twelve).is_none());
        let key = alphagram::Fitted(layout.key_of(&[1, 2]).unwrap());
        assert_eq!(sorted(held.words(key, 2)), vec![vec![1u8, 2]]);
    }

    #[test]
    #[inline]
    fn a_word_longer_than_any_play_is_left_out() {
        let gc = crate::game_config::make_english_game_config();
        let layout = test_layout();
        let sixteen = (1u8..=16).collect::<Vec<_>>();
        let g = graph_of(&[vec![1u8, 2], sixteen.clone()]);
        let key = alphagram::Fitted(layout.key_of(&sixteen).unwrap());
        let kept = |longest| {
            let held = Anagrams::build(&g, layout.clone(), longest)
                .unwrap()
                .unwrap();
            held.words(key.clone(), 16).is_some()
        };
        assert_eq!(longest_play(&gc), 15);
        assert!(!kept(15));
        assert!(kept(16));
    }

    #[test]
    #[inline]
    fn tables_fit_only_a_game_whose_plays_they_hold() {
        let gc = crate::game_config::make_english_game_config();
        let g = graph_of(&three_letter_words());
        let longest = longest_play(&gc);
        let fit = |longest| {
            Anagrams::build(&g, test_layout(), longest)
                .unwrap()
                .unwrap()
                .fit(&gc)
        };
        assert!(fit(longest));
        assert!(!fit(longest - 1));
        let wide = crate::game_config::make_super_english_game_config();
        let held = Anagrams::build_for_config(&g, &gc).unwrap().unwrap();
        assert!(!held.fit(&wide));
    }

    #[test]
    #[inline]
    fn either_keying_finds_the_same_words() {
        // tables keyed by nibbles hand back for a set of tiles the words
        // tables keyed by the layout do
        let gc = crate::game_config::make_english_game_config();
        let words = three_letter_words();
        let layout = test_layout();
        let by_layout = built(&words);
        let by_nibbles = Anagrams::build_within(
            &graph_of(&words),
            NibbleKeys {
                layout: test_layout(),
                side: 15,
            },
            longest_play(&gc),
            &mut Ledger::up_to(usize::MAX),
        )
        .unwrap()
        .unwrap();
        assert_eq!(by_nibbles.nibble_side(), Some(15));
        assert_eq!(by_layout.nibble_side(), None);
        assert!(by_nibbles.fit(&gc) && by_layout.fit(&gc));
        let mut found = 0;
        for a in 1u8..=6 {
            for b in 1u8..=6 {
                for c in 1u8..=6 {
                    let tiles = [a, b, c];
                    let by_nibble_key = alphagram::Fitted(
                        alphagram::Nibble::key_of(layout.max_counts(), &tiles).unwrap(),
                    );
                    let by_layout_key = alphagram::Fitted(layout.key_of(&tiles).unwrap());
                    let got = sorted(by_nibbles.words(by_nibble_key, 3));
                    assert_eq!(
                        got,
                        sorted(by_layout.words(by_layout_key, 3)),
                        "{a} {b} {c}"
                    );
                    found += got.len();
                }
            }
        }
        assert!(found > 0, "nothing was found");
    }

    #[test]
    #[inline]
    fn a_word_graph_that_loops_builds_no_tables() {
        use kwg::Node;
        let gc = crate::game_config::make_english_game_config();
        let words: Vec<crate::bites::Bites> =
            // SEAT, TEA
            vec![[19u8, 5, 1, 20][..].into(), [20u8, 5, 1][..].into()];
        let bytes = crate::build::build(
            crate::build::BuildContent::Gaddawg,
            crate::build::BuildLayout::Wolges,
            crate::build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap();
        for lean in [false, true] {
            assert!(ArmTables::build(&kwg, &gc, lean).is_ok());
        }
        // the S that starts the dawg's first run now leads back to that run
        let dawg_root = kwg.node_in_run(0).arc_index() as usize;
        let at = dawg_root * 4;
        let mut looping = bytes.to_vec();
        let node = kwg::read_le_u32(&looping, at);
        looping[at..at + 4].copy_from_slice(&((node & !0x3fffff) | dawg_root as u32).to_le_bytes());
        let kwg = kwg::kbwg_from_bytes_alloc(looping.to_vec(), false).unwrap();
        for lean in [false, true] {
            assert!(ArmTables::build(&kwg, &gc, lean).is_err());
        }
    }

    #[test]
    fn rebuilding_tables_keeps_their_memory_by_kind_and_length() {
        let mut words = three_letter_words();
        words.extend([vec![1, 2], vec![1, 2, 3, 4, 5]]);
        let graph = graph_of(&words);
        let game = crate::game_config::make_english_game_config();
        let mut tables = ArmTables::build(&graph, &game, false).unwrap();
        let bytes = tables.bytes();
        let mut scratch = ArmScratch::default();
        for _ in 0..3 {
            (tables.rebuild(&graph, &game, false, &mut scratch, usize::MAX)).unwrap();
            assert_eq!(tables.bytes(), bytes);
        }
    }

    #[test]
    #[inline]
    fn the_tables_count_the_bytes_they_hold() {
        let gc = crate::game_config::make_english_game_config();
        let words = three_letter_words()
            .iter()
            .map(|w| w[..].into())
            .collect::<Vec<crate::bites::Bites>>();
        let bytes = crate::build::build(
            crate::build::BuildContent::Gaddawg,
            crate::build::BuildLayout::Wolges,
            crate::build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap();
        let anagrams = ArmTables::build(&kwg, &gc, false).unwrap().bytes();
        let lean = ArmTables::build(&kwg, &gc, true).unwrap().bytes();
        // the anagrams hold every word's letters beside its keys, the lean arm
        // the keys alone
        assert!(anagrams > words.len() * 3, "{anagrams}");
        assert!(0 < lean && lean < anagrams, "{lean} {anagrams}");
        let none = ArmTables::None;
        assert_eq!(none.bytes(), 0);
    }
}
