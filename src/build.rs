// Copyright (C) 2020-2027 Andy Kurnia.

use super::infer::{PAUSE_AFTER, Pause, paused_after, sort_in_parts};
use super::{bites, endgame, error, game_config, kwg};

// how a build's lists grow: room in list for more items, or refused
trait Growth: Clone {
    type Refused: std::error::Error + Send + Sync + 'static;
    const LIMITS: bool; // whether a limit is kept to, by no more than is used
    fn room<T>(self, list: &mut Vec<T>, more: usize) -> Result<(), Self::Refused>;

    // the room of a push: a limit's asked at each; no limit's was asked ahead
    #[inline(always)]
    fn at_push<T>(self, list: &mut Vec<T>, more: usize) -> Result<(), Self::Refused> {
        match Self::LIMITS {
            true => self.room(list, more),
            false => Ok(()),
        }
    }

    // the most room of many pushes to come, asked where at_push asks none
    #[inline(always)]
    fn ahead<T>(self, list: &mut Vec<T>, most: usize) -> Result<(), Self::Refused> {
        match Self::LIMITS {
            true => Ok(()),
            false => self.room(list, most),
        }
    }
}

// no limit but the allocator's own: each list grows as std grows it when
// pushed to, but for a growth refused, which is an error and not the program's
// end
#[derive(Clone)]
struct NoLimit;

impl Growth for NoLimit {
    type Refused = endgame::Refused;
    const LIMITS: bool = false;

    #[inline(always)]
    fn room<T>(self, list: &mut Vec<T>, more: usize) -> Result<(), Self::Refused> {
        endgame::room_in(None, list, more)
    }
}

// a memory limit: a list grows only where the limit has room
// (endgame::room_in)
impl Growth for &endgame::MemoryLimit {
    type Refused = endgame::Refused;
    const LIMITS: bool = true;

    #[inline(always)]
    fn room<T>(self, list: &mut Vec<T>, more: usize) -> Result<(), Self::Refused> {
        endgame::room_in(Some(self), list, more)
    }
}

// how many words, and how many lists of states, room is asked for at a time
const WORDS_AHEAD: usize = 1 << 10;
const LISTS_AHEAD: usize = 1 << 8;

// a build that goes on in parts: its stage, how far that is, and what its
// stages leave for the next that the builder does not hold
pub struct BuildPart {
    stage: Stage,
    at: usize,
    dawg_start_state: u32,
    gaddag_start_state: u32,
    num_written: u32,
    longest: usize,    // the tiles of the longest word, once room is asked by it
    next: Option<u32>, // the list a walk stopped before, its stack kept
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Stage {
    Alphagrams,
    SortAlphagrams,
    Begin,
    Dawg,
    Drowwords,
    SortDrowwords,
    Gaddag,
    Reorder,
    Heads,
    FirstHeads,
    ToEnd,
    Ways,
    InDawg,
    Order,
    SortOrder,
    Place,
    Write,
    Done,
}

impl BuildPart {
    pub fn begin() -> Self {
        Self {
            stage: Stage::Alphagrams,
            at: 0,
            dawg_start_state: 0,
            gaddag_start_state: 0,
            num_written: 0,
            longest: 0,
            next: None,
        }
    }

    // about how much of the build is done, from 0 to 1
    pub fn walked(&self) -> f64 {
        f64::from(self.stage as u8) / f64::from(Stage::Done as u8)
    }

    fn to(&mut self, stage: Stage) {
        self.stage = stage;
        self.at = 0;
    }
}

// each of len items, from the at-th on, a few at a time, till told to pause:
// whether all are done
#[inline(always)]
fn in_parts(
    (at, pause): (&mut usize, Option<Pause<'_>>),
    len: usize,
    mut each: impl FnMut(std::ops::Range<usize>) -> error::Returns<()>,
) -> error::Returns<bool> {
    while *at < len {
        let end = match pause {
            None => len,
            Some(_) => len.min(*at + PAUSE_AFTER),
        };
        each(*at..end)?;
        *at = end;
        if pause.is_some_and(|pause| pause()) {
            return Ok(false);
        }
    }
    Ok(true)
}

// Unconfirmed entries.
// Memory wastage notes:
// - Arc index would be 22 bits max.
// - Could have used u32 instead of this 8-byte struct.
struct Transition {
    tile: u8,
    accepts: bool,
    arc_index: u32, // Refers to states.
}

struct TransitionStack<'a> {
    transitions: &'a mut Vec<Transition>,
    indexes: &'a mut Vec<usize>,
}

impl TransitionStack<'_> {
    #[inline(always)]
    fn push<G: Growth>(&mut self, tile: &u8, growth: G) -> Result<(), G::Refused> {
        growth.clone().at_push(self.transitions, 1)?;
        growth.at_push(self.indexes, 1)?;
        self.transitions.push(Transition {
            tile: *tile,
            accepts: false,
            arc_index: 0, // Filled up later.
        });
        self.indexes.push(self.transitions.len());
        Ok(())
    }

    #[inline(always)]
    fn pop<G: Growth>(&mut self, state_maker: &mut StateMaker<'_, G>) -> error::Returns<()> {
        let start_of_batch = self.indexes.pop().unwrap();
        let new_arc_index = state_maker.make_state(&self.transitions[start_of_batch..])?;
        self.transitions[start_of_batch - 1].arc_index = new_arc_index;
        self.transitions.truncate(start_of_batch);
        Ok(())
    }
}

// Deduplicated entries.
// Memory wastage notes:
// - Each index would be 22 bits max.
// - Could have used u64 or a 7-byte thing instead of this 12-byte struct.
#[derive(Clone, Default, Eq, PartialEq)]
struct State {
    tile: u8,
    accepts: bool,
    arc_index: u32,  // Refers to states.
    next_index: u32, // Refers to states.
}

// what a Finder finds things by: a value and its hash
trait FinderKey: Clone + Default + Eq {
    fn hash_key(&self) -> u64;
}

impl FinderKey for State {
    #[inline(always)]
    fn hash_key(&self) -> u64 {
        (u64::from(self.arc_index) | (u64::from(self.next_index) << 32))
            ^ ((u64::from(self.tile) << 1) | u64::from(self.accepts)).rotate_right(8)
    }
}

impl FinderKey for u64 {
    #[inline(always)]
    fn hash_key(&self) -> u64 {
        *self
    }
}

// a key and its index, or an empty slot (index !0)
#[derive(Clone)]
struct FinderSlot<K> {
    key: K,
    index: u32,
}

// the keys found so far, each with its index: an open-addressing table, probed
// linearly, of a power of two slots kept at most three quarters full, each
// slot holding its key so that a probe reads no other memory
#[derive(Default)]
struct Finder<K> {
    slots: Vec<FinderSlot<K>>,
    spare: Vec<FinderSlot<K>>, // what a growth rehashes into
    len: usize,
    shift: u32, // a hash's top bits pick its slot: 64 - log2(slots.len())
}

// the states made so far, by their content
type StatesFinder = Finder<State>;

impl<K: FinderKey> Finder<K> {
    // Fibonacci hashing's multiplier, 2^64 divided by the golden ratio
    // (https://en.wikipedia.org/wiki/Hash_function#Fibonacci_hashing)
    const MULTIPLIER: u64 = 0x9e3779b97f4a7c15;
    // the most of its slots it fills: a probe reads about 1 / (1 - load)
    // slots, held in a cache line or two
    const LOAD: (usize, usize) = (3, 4);

    // empty, with room for this many keys before it grows (len, until then,
    // is the last fill's), its slots taken by growth
    #[inline(always)]
    fn clear<G: Growth>(&mut self, expected_len: usize, growth: G) -> Result<(), G::Refused> {
        let num_slots = (expected_len.max(1) * Self::LOAD.1)
            .div_ceil(Self::LOAD.0)
            .next_power_of_two();
        self.slots.clear();
        growth.room(&mut self.slots, num_slots)?;
        self.slots.resize(
            num_slots,
            FinderSlot {
                key: K::default(),
                index: !0,
            },
        );
        self.len = 0;
        self.shift = u64::BITS - num_slots.trailing_zeros();
        Ok(())
    }

    #[inline(always)]
    fn slot_of(shift: u32, key: &K) -> usize {
        (key.hash_key().wrapping_mul(Self::MULTIPLIER) >> shift) as usize
    }

    // the index of the key like this one, else new_index, now its index; the
    // growth after it is taken by growth (refused, the key is in, and the
    // table is fuller than it keeps itself)
    #[inline(always)]
    fn find_or_insert<G: Growth>(
        &mut self,
        key: &K,
        new_index: u32,
        growth: G,
    ) -> Result<u32, G::Refused> {
        let mask = self.slots.len() - 1;
        let mut i = Self::slot_of(self.shift, key);
        loop {
            let slot = &self.slots[i];
            if slot.index == !0 {
                break;
            }
            if slot.key == *key {
                return Ok(slot.index);
            }
            i = (i + 1) & mask;
        }
        self.slots[i] = FinderSlot {
            key: key.clone(),
            index: new_index,
        };
        self.len += 1;
        if self.len * Self::LOAD.1 > self.slots.len() * Self::LOAD.0 {
            self.grow(growth)?;
        }
        Ok(new_index)
    }

    // twice the slots, every key rehashed into them, taken by growth (refused,
    // the table is as it was); the spare is empty, as the last growth drained
    // it
    #[cold]
    fn grow<G: Growth>(&mut self, growth: G) -> Result<(), G::Refused> {
        let num_slots = self.slots.len() * 2;
        growth.room(&mut self.spare, num_slots)?;
        std::mem::swap(&mut self.slots, &mut self.spare);
        self.slots.clear();
        self.slots.resize(
            num_slots,
            FinderSlot {
                key: K::default(),
                index: !0,
            },
        );
        self.shift -= 1;
        let mask = num_slots - 1;
        for slot in self.spare.drain(..) {
            if slot.index == !0 {
                continue;
            }
            let mut i = Self::slot_of(self.shift, &slot.key);
            while self.slots[i].index != !0 {
                i = (i + 1) & mask;
            }
            self.slots[i] = slot;
        }
        Ok(())
    }
}

// for each i > 0, states[i].arc_index < i and states[i].next_index < i.
// this ensures states is already a topologically sorted DAG.
struct StateMaker<'a, G> {
    states: &'a mut Vec<State>,
    states_finder: &'a mut StatesFinder,
    growth: G, // how every list grows
}

impl<G: Growth> StateMaker<'_, G> {
    #[inline(always)]
    fn make_state(&mut self, node_transitions: &[Transition]) -> error::Returns<u32> {
        let mut ret = 0;
        for node_transition in node_transitions.iter().rev() {
            let state = State {
                tile: node_transition.tile,
                accepts: node_transition.accepts,
                arc_index: node_transition.arc_index,
                next_index: ret,
            };
            let new_ret = u32::try_from(self.states.len())?;
            if new_ret == u32::MAX {
                return Err("too many word graph states".into());
            }
            self.growth.clone().at_push(self.states, 1)?;
            ret = self
                .states_finder
                .find_or_insert(&state, new_ret, self.growth.clone())?;
            if ret == new_ret {
                self.states.push(state);
            }
        }
        Ok(ret)
    }

    // the room words from some.start on may take, some words at a time, where
    // no push asks for its own: the first word past them. Given the lists
    // alone, so that what holds them stays in registers
    #[cold]
    fn room_ahead(
        growth: G,
        states: &mut Vec<State>,
        (transitions, indexes): (&mut Vec<Transition>, &mut Vec<usize>),
        (some, longest): (std::ops::Range<usize>, usize),
    ) -> Result<usize, G::Refused> {
        if G::LIMITS {
            return Ok(some.end);
        }
        let end = some.end.min(some.start + WORDS_AHEAD);
        let tiles = (end - some.start) * longest;
        // a transition, held or to come, makes a state at most
        growth.clone().ahead(states, transitions.len() + tiles)?;
        growth.clone().ahead(transitions, tiles)?;
        growth.ahead(indexes, tiles)?;
        Ok(end)
    }

    // make_dawg's words numbered some
    #[inline(always)]
    fn add_words<W: MachineWords + ?Sized>(
        &mut self,
        transition_stack: &mut TransitionStack<'_>,
        sorted_machine_words: &W,
        (dawg_start_state, is_gaddag_phase): (u32, bool),
        some: std::ops::Range<usize>,
    ) -> error::Returns<()> {
        // each list's address held here, not read again for each state
        let mut maker = StateMaker {
            states: &mut *self.states,
            states_finder: &mut *self.states_finder,
            growth: self.growth.clone(),
        };
        let mut stack = TransitionStack {
            transitions: &mut *transition_stack.transitions,
            indexes: &mut *transition_stack.indexes,
        };
        for machine_word_index in some {
            let this_word = sorted_machine_words.word(machine_word_index);
            let this_word_len = this_word.len();
            let mut prefix_len = 0;
            if machine_word_index > 0 {
                let prev_word = sorted_machine_words.word(machine_word_index - 1);
                let prev_word_len = stack.indexes.len(); // this can be one less than prev_word.len() for gaddag
                let min_word_len = this_word_len.min(prev_word_len);
                while prefix_len < min_word_len && prev_word[prefix_len] == this_word[prefix_len] {
                    prefix_len += 1;
                }
                for _ in prefix_len..prev_word_len {
                    stack.pop(&mut maker)?;
                }
            }
            for tile in &this_word[prefix_len..this_word_len] {
                stack.push(tile, maker.growth.clone())?;
            }
            let transitions_len = stack.transitions.len();
            if is_gaddag_phase && this_word[this_word_len - 1] == 0 {
                stack.indexes.pop().unwrap();
                stack.transitions[transitions_len - 1].arc_index = sorted_machine_words
                    .turnaround_target(machine_word_index, maker.states, dawg_start_state);
            } else {
                stack.transitions[transitions_len - 1].accepts = true;
            }
        }
        Ok(())
    }

    // transition_stack is the builder's, emptied before the first word; none
    // when told to pause
    #[inline(always)]
    fn make_dawg<W: MachineWords + ?Sized>(
        &mut self,
        transition_stack: &mut TransitionStack<'_>,
        sorted_machine_words: &W,
        (dawg_start_state, longest): (u32, usize),
        is_gaddag_phase: bool,
        (at, pause): (&mut usize, Option<Pause<'_>>),
    ) -> error::Returns<Option<u32>> {
        if *at == 0 {
            transition_stack.transitions.clear();
            transition_stack.indexes.clear();
        }
        let phase = (dawg_start_state, is_gaddag_phase);
        let num_words = sorted_machine_words.num_words();
        while *at < num_words {
            let rest = (*at..num_words, longest);
            let TransitionStack {
                transitions,
                indexes,
            } = &mut *transition_stack;
            let held = (&mut **transitions, &mut **indexes);
            let growth = self.growth.clone();
            let to = Self::room_ahead(growth, self.states, held, rest)?;
            if !in_parts((&mut *at, pause), to, |some| {
                self.add_words(transition_stack, sorted_machine_words, phase, some)
            })? {
                return Ok(None);
            }
        }
        for _ in 0..transition_stack.indexes.len() {
            transition_stack.pop(self)?;
        }
        self.make_state(&transition_stack.transitions[..]).map(Some)
    }
}

// the dawg's node a word leads to, its tiles followed from dawg_start_state
#[inline(always)]
fn dawg_target(states: &[State], dawg_start_state: u32, word: impl Iterator<Item = u8>) -> u32 {
    let mut p = dawg_start_state;
    for sought_tile in word {
        loop {
            if states[p as usize].tile == sought_tile {
                p = states[p as usize].arc_index;
                break;
            }
            p = states[p as usize].next_index;
        }
    }
    p
}

// words in ascending order, as make_dawg reads them
trait MachineWords {
    fn num_words(&self) -> usize;
    fn word(&self, index: usize) -> &[u8];
    // for a word that ends at a turnaround (tile 0), the dawg's node of the
    // tiles before it, reversed: gaddag["AC@"] points to dawg["CA"]
    fn turnaround_target(&self, index: usize, states: &[State], dawg_start_state: u32) -> u32;
}

impl MachineWords for [bites::Bites] {
    #[inline(always)]
    fn num_words(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn word(&self, index: usize) -> &[u8] {
        &self[index]
    }

    #[inline(always)]
    fn turnaround_target(&self, index: usize, states: &[State], dawg_start_state: u32) -> u32 {
        let word = &self[index];
        dawg_target(
            states,
            dawg_start_state,
            word[..word.len() - 1].iter().rev().copied(),
        )
    }
}

// a packed word: where its tiles start in the words' tiles, how many there
// are, and its first tiles as a number that orders as they do
#[derive(Clone)]
struct PackedWord {
    key: u64, // the first 8 tiles, big-endian, 0 past the last
    start: u32,
    len: u32,
    turnaround_target: u32, // for one that ends at a turnaround
}

// words, as the drowwords or the alphagrams of a word list, their tiles one
// after another, so that none is a value of its own
#[derive(Default)]
struct PackedWords {
    tiles: Vec<u8>,
    words: Vec<PackedWord>,
    path: Vec<u32>, // the dawg's node reached by each prefix of path_tiles
    path_tiles: Vec<u8>,
}

impl MachineWords for PackedWords {
    #[inline(always)]
    fn num_words(&self) -> usize {
        self.words.len()
    }

    #[inline(always)]
    fn word(&self, index: usize) -> &[u8] {
        let word = self.words[index].clone();
        &self.tiles[word.start as usize..(word.start + word.len) as usize]
    }

    #[inline(always)]
    fn turnaround_target(&self, index: usize, _: &[State], _: u32) -> u32 {
        self.words[index].turnaround_target
    }
}

impl PackedWords {
    // the word of the tiles just pushed, from start on, its room taken by
    // growth
    #[inline(always)]
    fn end_word<G: Growth>(
        &mut self,
        start: usize,
        turnaround_target: u32,
        growth: G,
    ) -> error::Returns<()> {
        let start_u32 = u32::try_from(start)?;
        let end = u32::try_from(self.tiles.len())?;
        let len = end
            .checked_sub(start_u32)
            .ok_or("packed word starts past its tiles")?;
        growth.at_push(&mut self.words, 1)?;
        let tiles = &self.tiles[start..];
        let mut key = [0u8; 8];
        let num_key_tiles = tiles.len().min(key.len());
        key[..num_key_tiles].copy_from_slice(&tiles[..num_key_tiles]);
        self.words.push(PackedWord {
            key: u64::from_be_bytes(key),
            start: start_u32,
            len,
            turnaround_target,
        });
        Ok(())
    }

    // in ascending order of their tiles: by key, and by the tiles past it when
    // two keys tie (as when one word is the other and a 0 past it)
    #[inline(always)]
    fn sort(&mut self, part: (&mut usize, Option<Pause<'_>>)) -> bool {
        let tiles = &self.tiles[..];
        sort_in_parts(
            &mut self.words,
            |a, b| {
                a.key.cmp(&b.key).then_with(|| {
                    tiles[a.start as usize..(a.start + a.len) as usize]
                        .cmp(&tiles[b.start as usize..(b.start + b.len) as usize])
                })
            },
            part,
        )
    }

    // each word once, once they are sorted
    #[inline(always)]
    fn dedup(&mut self) {
        let tiles = &self.tiles[..];
        self.words.dedup_by(|a, b| {
            a.key == b.key
                && tiles[a.start as usize..(a.start + a.len) as usize]
                    == tiles[b.start as usize..(b.start + b.len) as usize]
        });
    }
}

// machine_drowwords, the builder's, emptied before the first word, not yet
// sorted; each turnaround's target in the dawg made of machine_words (states,
// from dawg_start_state) is found from the nodes of the prefix this word
// shares with the last one walked. Each list grows by growth. Whether every
// word is done, or it was told to pause
#[inline]
fn gen_machine_drowwords<W: MachineWords + ?Sized, G: Growth>(
    machine_words: &W,
    states: &[State],
    (dawg_start_state, longest): (u32, usize),
    machine_drowwords: &mut PackedWords,
    growth: G,
    (at, pause): (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    if *at == 0 {
        machine_drowwords.tiles.clear();
        machine_drowwords.words.clear();
        machine_drowwords.path.clear();
        growth.clone().room(&mut machine_drowwords.path, 1)?;
        machine_drowwords.path.push(dawg_start_state);
        machine_drowwords.path_tiles.clear();
    }
    let num_words = machine_words.num_words();
    while *at < num_words {
        let to = num_words.min(*at + WORDS_AHEAD);
        // as many of a word as it has tiles, none longer than it
        let most = (to - *at) * longest;
        let PackedWords {
            tiles,
            words,
            path,
            path_tiles,
        } = &mut *machine_drowwords;
        growth.clone().ahead(tiles, most * longest)?;
        growth.clone().ahead(words, most)?;
        growth.clone().ahead(path, longest)?;
        growth.clone().ahead(path_tiles, longest)?;
        let from = (&mut *at, pause);
        let lists = (&mut *machine_drowwords, growth.clone());
        if !add_drowwords(machine_words, states, lists, (from, to))? {
            return Ok(false);
        }
    }
    Ok(true)
}

// gen_machine_drowwords's words up to to, once the room of each push is there
// or is asked for at it
#[inline(always)]
fn add_drowwords<W: MachineWords + ?Sized, G: Growth>(
    machine_words: &W,
    states: &[State],
    (machine_drowwords, growth): (&mut PackedWords, G),
    (from, to): ((&mut usize, Option<Pause<'_>>), usize),
) -> error::Returns<bool> {
    in_parts(from, to, |some| {
        for machine_word_index in some {
            let this_word = machine_words.word(machine_word_index);
            let this_word_len = this_word.len();
            let mut prefix_len = 0;
            if machine_word_index > 0 {
                let prev_word = machine_words.word(machine_word_index - 1);
                let prev_word_len = prev_word.len();
                // - 1 because CAR -> CARE means we still need to emit RAC@.
                let max_prefix_len = this_word_len.min(prev_word_len - 1);
                while prefix_len < max_prefix_len && prev_word[prefix_len] == this_word[prefix_len]
                {
                    prefix_len += 1;
                }
            }
            // CARE = ERAC, RAC@, AC@, C@
            let start = machine_drowwords.tiles.len();
            growth
                .clone()
                .at_push(&mut machine_drowwords.tiles, this_word_len)?;
            machine_drowwords
                .tiles
                .extend(this_word.iter().rev().copied());
            machine_drowwords.end_word(start, 0, growth.clone())?;
            let num_prefixes = this_word_len - prefix_len;
            if num_prefixes >= 2 {
                // the walk keeps the prefix it shares with this word, and goes
                // on to the prefix one tile short of it
                let PackedWords {
                    path, path_tiles, ..
                } = machine_drowwords;
                let mut num_kept = 0;
                let max_kept = path_tiles.len().min(this_word_len - 1);
                while num_kept < max_kept && path_tiles[num_kept] == this_word[num_kept] {
                    num_kept += 1;
                }
                path.truncate(num_kept + 1);
                path_tiles.truncate(num_kept);
                growth.clone().at_push(path, this_word_len - 1 - num_kept)?;
                growth
                    .clone()
                    .at_push(path_tiles, this_word_len - 1 - num_kept)?;
                for &tile in &this_word[num_kept..this_word_len - 1] {
                    let p = *path.last().unwrap();
                    path.push(dawg_target(states, p, std::iter::once(tile)));
                    path_tiles.push(tile);
                }
            }
            for drow_prefix_len in 1..num_prefixes {
                let start = machine_drowwords.tiles.len();
                let target_len = this_word_len - drow_prefix_len;
                growth
                    .clone()
                    .at_push(&mut machine_drowwords.tiles, target_len + 1)?;
                machine_drowwords
                    .tiles
                    .extend(this_word[..target_len].iter().rev().copied());
                machine_drowwords.tiles.push(0); // the '@'
                let turnaround_target = machine_drowwords.path[target_len];
                machine_drowwords.end_word(start, turnaround_target, growth.clone())?;
            }
        }
        Ok(())
    })
}

// AlphaDawg is DawgOnly on make_alphagrams(machine_words).
#[inline]
pub fn make_alphagrams(machine_words: &[bites::Bites]) -> error::Returns<Box<[bites::Bites]>> {
    let mut machine_dorws = PackedWords::default();
    fill_packed_alphagrams(machine_words, &mut machine_dorws, NoLimit, (&mut 0, None))?;
    machine_dorws.sort((&mut 0, None));
    machine_dorws.dedup();
    Ok((0..machine_dorws.num_words())
        .map(|index| machine_dorws.word(index).into())
        .collect())
}

// make_alphagrams packed into machine_dorws, the builder's, emptied before the
// first, not yet sorted, each list grown by growth; whether all are done, or
// it was told to pause
#[inline]
fn fill_packed_alphagrams<G: Growth>(
    machine_words: &[bites::Bites],
    machine_dorws: &mut PackedWords,
    growth: G,
    part: (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    if *part.0 == 0 {
        machine_dorws.tiles.clear();
        machine_dorws.words.clear();
    }
    in_parts(part, machine_words.len(), |some| {
        for this_word in &machine_words[some] {
            let start = machine_dorws.tiles.len();
            growth
                .clone()
                .room(&mut machine_dorws.tiles, this_word.len())?;
            growth.clone().ahead(&mut machine_dorws.words, 1)?;
            machine_dorws.tiles.extend_from_slice(this_word);
            machine_dorws.tiles[start..].sort_unstable();
            machine_dorws.end_word(start, 0, growth.clone())?;
        }
        Ok(())
    })
}

// build formats

pub enum BuildContent {
    DawgOnly,
    Gaddawg,
}

pub enum BuildLayout {
    Legacy,       // tiny, slow to movegen, leaf-first order. used to be the default.
    Magpie, // big, fast to movegen, BFS order, no tail dedup, easy to read. https://github.com/jvc56/MAGPIE/
    MagpieMerged, // tiny, slow to movegen, BFS order.
    Experimental, // small, fast to movegen, frequent-first order, may put dawg behind gaddag.
    Wolges, // small, faster to movegen, dawg-first then frequent-first. recommended default.
}

pub enum BuildOrder {
    Sorted,
    Reordered,
}

// zero-cost type-safety
struct IsEnd(bool);
struct Accepts(bool);

// Each block has 16 entries (hardcoded).
// 16 entries of u32 make 64 bytes, which is a common cache line size.
// 0 <= block_len[i] <= 16, from (i << 4) the first block_len[i] are occupied.
// If block_len[i] < 16, blocks_with_len[block_len[i]] stack includes i.
struct StateDefraggerExperimentalParams<'a> {
    block_len: &'a mut Vec<u8>,
    blocks_with_len: &'a mut [Vec<u32>; 16],
}

impl StateDefraggerExperimentalParams<'_> {
    // every block gone, each stack kept for the next build
    #[inline(always)]
    fn clear(&mut self) {
        self.block_len.clear();
        self.blocks_with_len.iter_mut().for_each(Vec::clear);
    }
}

struct StatesDefragger<'a, G: Growth> {
    states: &'a [State],
    head_indexes: &'a [u32],
    to_end_lens: &'a [u32], // using u8 costs runtime.
    destination: &'a mut Vec<u32>,
    num_written: u32,
    stack: &'a mut Vec<(u32, u32, u32)>, // walk_lists: head, next arc, entered
    growth: G,                           // how the walk's lists grow
    refused: Option<G::Refused>,         // one refused: it places no more
    too_many_nodes: bool,
    pause: Option<Pause<'a>>,
    next: Option<u32>,  // where a walk was told to pause: the list it goes on to
    walked: usize,      // lists gone through
    lists_ahead: usize, // lists whose blocks have room, where no push asks
}

impl<G: Growth> StatesDefragger<'_, G> {
    // whether each stack of blocks has room for a list's, two at most: asked
    // for some lists at a time where no push asks for its own
    #[inline(always)]
    fn room_for_blocks(&mut self, stacks: &mut [Vec<u32>; 16]) -> bool {
        if G::LIMITS {
            return stacks.iter_mut().all(|stack| self.room(stack, 2));
        }
        if self.lists_ahead == 0 && !self.room_for_lists(stacks) {
            return false;
        }
        self.lists_ahead -= 1;
        true
    }

    #[cold]
    fn room_for_lists(&mut self, stacks: &mut [Vec<u32>; 16]) -> bool {
        self.lists_ahead = LISTS_AHEAD;
        (stacks.iter_mut()).all(|stack| self.room(stack, 2 * LISTS_AHEAD))
    }

    // whether list has room for more, its growth taken by growth; once one is
    // refused, none is
    #[inline(always)]
    fn room<T>(&mut self, list: &mut Vec<T>, more: usize) -> bool {
        if self.refused.is_none() {
            self.refused = self.growth.clone().room(list, more).err();
        }
        self.refused.is_none()
    }
}

impl<G: Growth> StatesDefragger<'_, G> {
    // walks the lists reached from p's list, each from its head: enter on
    // first reaching a list, leave once every list its arcs reach is left
    // (leave gets what enter returned), the order of a recursion into each
    // arc. A list that is another's tail is reached at that one's head, whose
    // other arcs lead anywhere, so that recursion's depth grows with the word
    // list, past a Windows main thread's 1 MB: the walk keeps its own stack.
    #[inline(always)]
    fn walk_lists(
        &mut self,
        mut p: u32,
        mut enter: impl FnMut(&mut Self, u32) -> u32,
        mut leave: impl FnMut(&mut Self, u32, u32),
    ) {
        // a list's head, its next arc to follow, what enter returned
        let pauses = self.pause.is_some();
        // left there by a walk that paused, whether or not this one may
        match self.next.take() {
            Some(next) => p = next,
            None => self.stack.clear(),
        }
        loop {
            if pauses {
                self.walked += 1;
                if paused_after(self.walked, self.pause) {
                    self.next = Some(p);
                    return;
                }
            }
            p = self.head_indexes[p as usize];
            if self.destination[p as usize] == 0 {
                // temp value to break self-cycles.
                self.destination[p as usize] = !0;
                let entered = enter(self, p);
                if self.too_many_nodes {
                    return;
                }
                if self.refused.is_none() {
                    self.refused = self.growth.clone().room(self.stack, 1).err();
                }
                if self.refused.is_some() {
                    return;
                }
                self.stack.push((p, p, entered));
            }
            loop {
                let Some(top) = self.stack.last_mut() else {
                    return;
                };
                let q = top.1;
                if q == 0 {
                    let (head, _, entered) = *top;
                    self.stack.pop();
                    leave(self, head, entered);
                    continue;
                }
                top.1 = self.states[q as usize].next_index;
                p = self.states[q as usize].arc_index;
                if p != 0 {
                    break;
                }
            }
        }
    }

    // the list at write_p goes from initial_num_written on, up to its first
    // node already placed
    #[inline(always)]
    fn place(&mut self, mut write_p: u32, initial_num_written: u32) {
        let num = self.to_end_lens[write_p as usize];
        self.destination[write_p as usize] = 0;
        for ofs in 0..num {
            // prefer earlier index, so dawg part does not point to gaddag part
            if self.destination[write_p as usize] != 0 {
                break;
            }
            self.destination[write_p as usize] = initial_num_written + ofs;
            write_p = self.states[write_p as usize].next_index;
        }
    }

    #[inline]
    fn defrag_legacy(&mut self, p: u32) {
        self.walk_lists(
            p,
            |_, _| 0,
            |this, p, _| {
                let num = this.to_end_lens[p as usize];
                let initial_num_written = this.num_written;
                this.place(p, initial_num_written);
                // Always += num even if some nodes are necessarily duplicated due to sharing by different prev_nodes.
                this.num_written += num;
            },
        );
    }

    // the lists begun wait in a list with their next arc to follow
    fn defrag_magpie(&mut self, p: u32) {
        let mut waiting = Vec::new();
        let mut list = p;
        loop {
            if self.destination[list as usize] == 0 {
                self.destination[list as usize] = self.num_written;
                // non-legacy mode reserves the space first.
                self.num_written += self.to_end_lens[list as usize];
                waiting.push(list);
            }
            loop {
                let Some(p) = waiting.last_mut() else {
                    return;
                };
                if *p == 0 {
                    waiting.pop();
                    continue;
                }
                let state = &self.states[*p as usize];
                *p = state.next_index;
                if state.arc_index != 0 {
                    list = state.arc_index;
                    break;
                }
            }
        }
    }

    #[inline]
    fn defrag_magpie_merged(&mut self, p: u32) {
        self.walk_lists(
            p,
            |this, p| {
                let initial_num_written = this.num_written;
                // non-legacy mode reserves the space first.
                this.num_written += this.to_end_lens[p as usize];
                initial_num_written
            },
            // non-legacy mode already reserves the space.
            Self::place,
        );
    }

    #[inline]
    fn defrag_cache_friendly(&mut self, params: &mut StateDefraggerExperimentalParams<'_>, p: u32) {
        self.walk_lists(
            p,
            |this, p| {
                // non-legacy mode reserves the space first.
                let num = this.to_end_lens[p as usize];
                // room for every push below: a block a 16 of num, one more to
                // align, and one for the rest, and a stack entry each
                let most = num as usize / 16 + 2;
                if params
                    .block_len
                    .len()
                    .checked_add(most)
                    .is_none_or(|n| n > (u32::MAX / 16) as usize)
                {
                    this.too_many_nodes = true;
                    return 0;
                }
                if !this.room(params.block_len, most)
                    || !this.room_for_blocks(params.blocks_with_len)
                {
                    return 0;
                }
                // choose a cache-friendly page to place these.
                let mut num_blocks = params.block_len.len() as u32;
                let initial_num_written;
                if num > 16 {
                    // always even-align for 128 byte cache line machines.
                    if num_blocks & 1 == 1 {
                        params.blocks_with_len[0].push(num_blocks);
                        params.block_len.push(0);
                        num_blocks += 1;
                    }
                    initial_num_written = num_blocks << 4;
                    let mut num = num; // shadow the variable
                    while num > 16 {
                        params.block_len.push(16);
                        num -= 16;
                    }
                    // this can be between 1 to 16.
                    if num < 16 {
                        params.blocks_with_len[num as usize].push(params.block_len.len() as u32);
                    }
                    params.block_len.push(num as u8);
                } else {
                    // 1 <= num <= 16
                    let mut required_gap = 16 - num; // 0 <= required_gap <= 15
                    loop {
                        // if found, use it
                        if let Some(place) = params.blocks_with_len[required_gap as usize].pop() {
                            // use | instead of + because it cannot overflow
                            initial_num_written = (place << 4) | required_gap;
                            // repurpose this variable.
                            required_gap += num; // 1 <= required_gap <= 16
                            if required_gap < 16 {
                                params.blocks_with_len[required_gap as usize].push(place);
                            }
                            params.block_len[place as usize] = required_gap as u8;
                            break;
                        }
                        // if 0, add new row.
                        if required_gap == 0 {
                            initial_num_written = num_blocks << 4;
                            if num < 16 {
                                params.blocks_with_len[num as usize].push(num_blocks);
                            }
                            params.block_len.push(num as u8);
                            break;
                        }
                        // if not, -1 then try again
                        required_gap -= 1;
                    }
                }
                initial_num_written
            },
            // non-legacy mode already reserves the space.
            Self::place,
        );
    }

    // into order, the builder's, emptied here: every state but the sink, those
    // in_front says first, then those with more ways, then longer to the end
    // of their list, then in index order. Each is a key of these as numbers
    // that ascend in that order, the index its low bits, so that the sort
    // compares keys and reads nothing else
    #[inline(always)]
    fn order_by_ways(
        &mut self,
        num_ways: &[u32],
        in_front: impl Fn(usize) -> bool,
        order: &mut Vec<u128>,
    ) {
        order.clear();
        if !self.room(order, self.states.len()) {
            return;
        }
        self.keys_by_ways(num_ways, in_front, 1..self.states.len(), order);
        order.sort_unstable();
    }

    // the keys of some states, put after order's
    #[inline(always)]
    fn keys_by_ways(
        &self,
        num_ways: &[u32],
        in_front: impl Fn(usize) -> bool,
        some: std::ops::Range<usize>,
        order: &mut Vec<u128>,
    ) {
        order.extend(some.map(|p| {
            let field = u32::BITS;
            (u128::from(!in_front(p)) << (field * 3))
                | (u128::from(!num_ways[p]) << (field * 2))
                | (u128::from(!self.to_end_lens[p]) << field)
                | p as u128
        }));
    }

    #[inline(always)]
    fn ordered_state_index(key: u128) -> u32 {
        key as u32
    }

    // order and params are the builder's, emptied here
    #[inline]
    fn build_experimental(
        &mut self,
        num_ways: &[u32],
        top_indexes: &[u32],
        order: &mut Vec<u128>,
        params: &mut StateDefraggerExperimentalParams<'_>,
    ) {
        self.order_by_ways(num_ways, |_| false, order);

        params.clear();
        // num_written is either 1 or 2, both are < 16.
        params.block_len.push(self.num_written as u8);
        params.blocks_with_len[self.num_written as usize].push(0u32);
        for &key in order.iter() {
            self.defrag_cache_friendly(
                params,
                top_indexes[Self::ordered_state_index(key) as usize],
            );
            if self.too_many_nodes {
                return;
            }
        }
        self.num_written = ((params.block_len.len() as u32 - 1) << 4)
            + u32::from(*params.block_len.last().unwrap());
    }

    // the stages from InDawg to Place; order, used_in_dawg, and params are the
    // builder's, emptied here. Whether all are done, or it was told to pause
    #[inline]
    fn build_wolges(
        &mut self,
        num_ways: &[u32],
        build_content: &BuildContent,
        part: &mut BuildPart,
        order: &mut Vec<u128>,
        used_in_dawg: &mut Vec<bool>,
        params: &mut StateDefraggerExperimentalParams<'_>,
    ) -> error::Returns<bool> {
        let (pause, states) = (self.pause, self.states);
        let gaddawg = matches!(build_content, BuildContent::Gaddawg);
        if part.stage == Stage::InDawg {
            // with a dawg alone, all nodes are dawg nodes.
            if gaddawg {
                // Check which nodes are used in dawg.
                let first = part.dawg_start_state as usize + 1;
                if part.at == 0 {
                    used_in_dawg.clear();
                    if !self.room(used_in_dawg, states.len()) {
                        return Ok(true);
                    }
                    used_in_dawg.resize(states.len(), false);
                    used_in_dawg[..first]
                        .iter_mut()
                        .skip(1)
                        .for_each(|m| *m = true);
                }
                if !in_parts((&mut part.at, pause), states.len() - first, |some| {
                    for p in first + some.start..first + some.end {
                        if used_in_dawg[states[p].next_index as usize] {
                            used_in_dawg[p] = true
                        }
                    }
                    Ok(())
                })? {
                    return Ok(false);
                }
            }
            part.to(Stage::Order);
        }
        if part.stage == Stage::Order {
            if part.at == 0 {
                order.clear();
                if !self.room(order, states.len()) {
                    return Ok(true);
                }
            }
            if !in_parts((&mut part.at, pause), states.len() - 1, |some| {
                let some = some.start + 1..some.end + 1;
                match gaddawg {
                    true => self.keys_by_ways(num_ways, |p| used_in_dawg[p], some, order),
                    false => self.keys_by_ways(num_ways, |_| false, some, order),
                }
                Ok(())
            })? {
                return Ok(false);
            }
            part.to(Stage::SortOrder);
        }
        if part.stage == Stage::SortOrder {
            if !sort_in_parts(order, u128::cmp, (&mut part.at, pause)) {
                return Ok(false);
            }
            params.clear();
            if !self.room(params.block_len, 1)
                || !self.room(&mut params.blocks_with_len[self.num_written as usize], 1)
            {
                return Ok(true);
            }
            // num_written is either 1 or 2, both are < 16.
            params.block_len.push(self.num_written as u8);
            params.blocks_with_len[self.num_written as usize].push(0u32);
            part.to(Stage::Place);
        }
        self.next = part.next.take();
        let mut goes_on = self.next.is_some();
        for (at, &key) in order.iter().enumerate().skip(part.at) {
            let p = Self::ordered_state_index(key);
            let head = self.head_indexes[p as usize];
            if self.destination[head as usize] != 0 && !goes_on {
                continue;
            }
            goes_on = false;
            self.defrag_cache_friendly(params, p);
            if self.refused.is_some() || self.too_many_nodes {
                return Ok(true);
            }
            if pause.is_some() && self.next.is_some() {
                (part.at, part.next) = (at, self.next.take());
                return Ok(false);
            }
        }
        self.num_written = ((params.block_len.len() as u32 - 1) << 4)
            + u32::from(*params.block_len.last().unwrap());
        Ok(true)
    }

    // encoding: little endian of
    // (Node22)
    // bits 0-21 = pointer & 0x3fffff
    // bit 22 = end
    // bit 23 = is_terminal
    // bits 24-31 = char
    // (Node24)
    // bits 0-5 = char & 0x3f
    // bit 6 = end
    // bit 7 = is_terminal
    // bits 8-31 = pointer & 0xffffff
    #[inline(always)]
    fn write_node<const VARIANT: u8>(
        &self,
        out: &mut [u8],
        arc_index: u32,
        is_end: IsEnd,
        accepts: Accepts,
        tile: u8,
    ) {
        let defragged_arc_index = self.destination[arc_index as usize];
        match VARIANT {
            1 => {
                out[0] = defragged_arc_index as u8;
                out[1] = (defragged_arc_index >> 8) as u8;
                out[2] = (((defragged_arc_index >> 16) & 0x3f) as u8)
                    | (u8::from(is_end.0) << 6)
                    | (u8::from(accepts.0) << 7);
                out[3] = tile;
            }
            2 => {
                out[0] = (tile & 0x3f) | (u8::from(is_end.0) << 6) | (u8::from(accepts.0) << 7);
                out[1] = defragged_arc_index as u8;
                out[2] = (defragged_arc_index >> 8) as u8;
                out[3] = (defragged_arc_index >> 16) as u8;
            }
            _ => unimplemented!(),
        }
    }

    // into ret, the builder's, emptied before the first state; whether every
    // state is done, or it was told to pause
    #[inline]
    fn to_vec<const VARIANT: u8>(
        &self,
        build_content: &BuildContent,
        dawg_start_state: u32,
        gaddag_start_state: u32,
        ret: &mut Vec<u8>,
        at: &mut usize,
    ) -> error::Returns<bool> {
        if *at == 0 {
            self.write_starts::<VARIANT>(build_content, dawg_start_state, gaddag_start_state, ret);
        }
        in_parts((at, self.pause), self.states.len() - 1, |some| {
            for mut p in some.start + 1..some.end + 1 {
                let mut dp = self.destination[p] as usize;
                if dp == 0 {
                    continue;
                }
                dp *= 4;
                loop {
                    let np = self.states[p].next_index;
                    self.write_node::<VARIANT>(
                        &mut ret[dp..],
                        self.states[p].arc_index,
                        IsEnd(np == 0),
                        Accepts(self.states[p].accepts),
                        self.states[p].tile,
                    );
                    dp += 4;
                    // a next state placed right after this one is written in
                    // its own turn, with those after it
                    if np == 0 || self.destination[np as usize] as usize * 4 == dp {
                        break;
                    }
                    p = np as usize;
                }
            }
            Ok(())
        })
    }

    #[inline(always)]
    fn write_starts<const VARIANT: u8>(
        &self,
        build_content: &BuildContent,
        dawg_start_state: u32,
        gaddag_start_state: u32,
        ret: &mut Vec<u8>,
    ) {
        ret.clear();
        ret.resize((self.num_written as usize) * 4, 0);
        self.write_node::<VARIANT>(
            &mut ret[0..],
            dawg_start_state,
            IsEnd(true),
            Accepts(false),
            0,
        );
        match build_content {
            BuildContent::DawgOnly => {}
            BuildContent::Gaddawg => {
                self.write_node::<VARIANT>(
                    &mut ret[4..],
                    gaddag_start_state,
                    IsEnd(true),
                    Accepts(false),
                    0,
                );
            }
        }
    }
}

// each gen_* below fills its output, the builder's, emptied first; whether it
// is full, or it was told to pause
#[inline]
fn gen_head_indexes<G: Growth>(
    states: &[State],
    head_indexes: &mut Vec<u32>,
    growth: G,
    part: (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let states_len = states.len();
    if *part.0 == 0 {
        head_indexes.clear();
        growth.room(head_indexes, states_len)?;
        head_indexes.extend(0..u32::try_from(states_len)?);
    }

    // point to immediate prev.
    in_parts(part, states_len - 1, |some| {
        for p in (states_len - some.end..states_len - some.start).rev() {
            head_indexes[states[p].next_index as usize] = u32::try_from(p)?;
        }
        Ok(())
    })
    // head_indexes[0] is garbage, does not matter.
}

// gen_head_indexes', adjusted to point to prev heads instead.
#[inline]
fn follow_head_indexes(
    head_indexes: &mut [u32],
    part: (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let states_len = head_indexes.len();
    in_parts(part, states_len - 1, |some| {
        for p in (states_len - some.end..states_len - some.start).rev() {
            head_indexes[p] = head_indexes[head_indexes[p] as usize];
        }
        Ok(())
    })
}

#[inline]
fn gen_to_end_lens<G: Growth>(
    states: &[State],
    to_end_lens: &mut Vec<u32>,
    growth: G,
    part: (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let states_len = states.len();
    if *part.0 == 0 {
        to_end_lens.clear();
        growth.room(to_end_lens, states_len)?;
        to_end_lens.resize(states_len, 1);
    }

    in_parts(part, states_len - 1, |some| {
        for p in some.start + 1..some.end + 1 {
            let next = states[p].next_index;
            if next != 0 {
                to_end_lens[p] += to_end_lens[next as usize];
            }
        }
        Ok(())
    })
}

#[inline]
fn gen_num_ways<G: Growth>(
    states: &[State],
    build_content: &BuildContent,
    dawg_start_state: u32,
    gaddag_start_state: u32,
    num_ways: &mut Vec<u32>,
    growth: G,
    part: (&mut usize, Option<Pause<'_>>),
) -> error::Returns<bool> {
    let states_len = states.len();
    if *part.0 == 0 {
        num_ways.clear();
        growth.room(num_ways, states_len)?;
        num_ways.resize(states_len, 0);

        num_ways[dawg_start_state as usize] = 1;
        match build_content {
            BuildContent::DawgOnly => {}
            BuildContent::Gaddawg => {
                num_ways[gaddag_start_state as usize] = 1;
            }
        }
    }
    in_parts(part, states_len - 1, |some| {
        for p in (states_len - some.end..states_len - some.start).rev() {
            let this_num_ways = num_ways[p];
            let state = &states[p];
            for p_dest in [state.next_index, state.arc_index] {
                let v = &mut num_ways[p_dest as usize];
                *v = v.saturating_add(this_num_ways);
            }
        }
        Ok(())
    })
}

#[inline]
fn gen_top_indexes(
    states: &[State],
    head_indexes: &[u32],
    top_indexes: &mut Vec<u32>,
) -> error::Returns<()> {
    let states_len = states.len();
    top_indexes.clear();
    top_indexes.resize(states_len, 0);

    for (p, p_dest) in states
        .iter()
        .map(|x| x.arc_index as usize)
        .enumerate()
        .take(states_len)
        .skip(1)
    {
        top_indexes[p_dest] = u32::try_from(p)? | -i32::from(top_indexes[p_dest] != 0) as u32;
    }
    // [p] = 0 (no parent), parent_index, or !0 if > 1 parents.
    // if not unique, set [p] = p.
    for (p, top_index) in top_indexes.iter_mut().enumerate().take(states_len) {
        if *top_index == 0 || *top_index == !0 {
            *top_index = u32::try_from(p)?;
        }
    }
    // adjust to point to prev tops's heads instead.
    for p in (1..states_len).rev() {
        top_indexes[p] = head_indexes[top_indexes[top_indexes[p] as usize] as usize];
    }
    Ok(())
}

#[inline]
fn is_sublist(states: &[State], mut a: u32, mut b: u32) -> bool {
    while a != 0 {
        let a_state = &states[a as usize];
        loop {
            if b == 0 {
                return false;
            }
            let b_state = &states[b as usize];
            if b_state.tile > a_state.tile {
                return false;
            }
            b = b_state.next_index;
            if b_state.tile == a_state.tile {
                if b_state.accepts != a_state.accepts || b_state.arc_index != a_state.arc_index {
                    return false;
                }
                break;
            }
        }
        a = a_state.next_index;
    }
    true
}

// what reorder_states fills, kept by the builder from one build to the next
#[derive(Default)]
struct ReorderBuffers {
    new_states: Vec<State>,
    to_end_lens: Vec<u32>,
    is_head: Vec<bool>,
    has_dawg: Vec<bool>,
    in_dawg: Vec<bool>,
    movable: Vec<u32>,
    entry_indexes: Finder<u64>,
    entry_counts: Vec<u32>,
    element_entries: Vec<u32>, // each movable list's entries, in list order
    postings_starts: Vec<u32>,
    postings: Vec<u32>,
    postings_fill: Vec<u32>,
    rarest_entries: Vec<u32>,
    by_len: Vec<u64>, // each a movable list's key: see reorder_states
    tails: Vec<u32>,
    tried: Vec<u32>,
    path: Vec<(u32, u32, u32)>,
    order_starts: Vec<u32>,
    order_cells: Vec<u32>,
    new_heads: Vec<u32>,
}

// the states reordered into buffers.new_states, with states_finder and
// transitions, the builder's, emptied here; gives the new start states
#[inline]
fn reorder_states(
    states: &[State],
    build_content: &BuildContent,
    dawg_start_state: u32,
    gaddag_start_state: u32,
    buffers: &mut ReorderBuffers,
    states_finder: &mut StatesFinder,
    transitions: &mut Vec<Transition>,
) -> error::Returns<(u32, u32)> {
    #[inline(always)]
    fn entry_key(state: &State) -> u64 {
        (u64::from(state.arc_index) << 9) | (u64::from(state.accepts) << 8) | u64::from(state.tile)
    }

    let ReorderBuffers {
        new_states,
        to_end_lens,
        is_head,
        has_dawg,
        in_dawg,
        movable,
        entry_indexes,
        entry_counts,
        element_entries,
        postings_starts,
        postings,
        postings_fill,
        rarest_entries,
        by_len,
        tails,
        tried,
        path,
        order_starts,
        order_cells,
        new_heads,
    } = buffers;

    let states_len = states.len();
    gen_to_end_lens(states, to_end_lens, NoLimit, (&mut 0, None))?;

    is_head.clear();
    is_head.resize(states_len, false);
    for state in states.iter().skip(1) {
        is_head[state.arc_index as usize] = true;
    }
    for root in [dawg_start_state, gaddag_start_state] {
        is_head[root as usize] = true;
    }
    is_head[0] = false;

    has_dawg.clear();
    has_dawg.resize(states_len, false);
    if let BuildContent::Gaddawg = build_content {
        in_dawg.clear();
        in_dawg.resize(states_len, false);
        in_dawg[dawg_start_state as usize] = true;
        for p in (1..states_len).rev() {
            if in_dawg[p] {
                in_dawg[states[p].arc_index as usize] = true;
                in_dawg[states[p].next_index as usize] = true;
            }
        }
        for p in 1..states_len {
            has_dawg[p] = in_dawg[p] || has_dawg[states[p].next_index as usize];
        }
    }

    movable.clear();
    for p in 1..states_len {
        if is_head[p] && !has_dawg[p] {
            movable.push(u32::try_from(p)?);
        }
    }

    // room for an entry a list, or for as many as the last reorder found
    entry_indexes.clear(movable.len().max(entry_indexes.len), NoLimit)?;
    entry_counts.clear();
    element_entries.clear();
    for &head in movable.iter() {
        let mut p = head;
        while p != 0 {
            let num_entries = u32::try_from(entry_counts.len())?;
            let entry_index = entry_indexes.find_or_insert(
                &entry_key(&states[p as usize]),
                num_entries,
                NoLimit,
            )?;
            if entry_index == num_entries {
                entry_counts.push(0);
            }
            let count = &mut entry_counts[entry_index as usize];
            *count = u32::checked_add(*count, 1).ok_or("too many graph postings")?;
            element_entries.push(entry_index);
            p = states[p as usize].next_index;
        }
    }
    postings_starts.clear();
    let mut num_postings = 0u32;
    for &entry_count in entry_counts.iter() {
        postings_starts.push(num_postings);
        num_postings = num_postings
            .checked_add(entry_count)
            .ok_or("too many graph postings")?;
    }
    postings_starts.push(num_postings);
    postings.clear();
    postings.resize(num_postings as usize, 0);
    postings_fill.clone_from(postings_starts);
    rarest_entries.clear();
    let mut element_entries = element_entries.iter();
    for (i, &head) in movable.iter().enumerate() {
        let mut rarest_entry = 0;
        let mut rarest_count = !0;
        let mut p = head;
        while p != 0 {
            let entry_index = *element_entries.next().unwrap();
            postings[postings_fill[entry_index as usize] as usize] = u32::try_from(i)?;
            postings_fill[entry_index as usize] += 1;
            let entry_count = entry_counts[entry_index as usize];
            if entry_count < rarest_count {
                rarest_count = entry_count;
                rarest_entry = entry_index;
            }
            p = states[p as usize].next_index;
        }
        rarest_entries.push(rarest_entry);
    }

    // the movable lists, longest first, then by head: as movable ascends by
    // head, each is a key of its length's complement and its index, which the
    // sort compares alone
    by_len.clear();
    by_len.extend(
        movable
            .iter()
            .enumerate()
            .map(|(i, &head)| (u64::from(!to_end_lens[head as usize]) << u32::BITS) | i as u64),
    );
    by_len.sort_unstable();

    struct Absorber<'a> {
        states: &'a [State],
        movable: &'a [u32],
        to_end_lens: &'a [u32],
        postings: &'a [u32],
        postings_starts: &'a [u32],
        rarest_entries: &'a [u32],
        tried: &'a mut [u32], // stamped with the list being placed
        stamp: u32,
        path: &'a mut Vec<(u32, u32, u32)>, // list, next posting, host awaited
    }
    impl Absorber<'_> {
        // finds list i a host whose tail is free, or one whose tail can move
        // on to a host of its own the same way, and so on. That path is kept
        // on a stack here, not the call stack, since it can be as long as
        // there are lists; it is tried in the order a recursion would try it.
        fn absorb(&mut self, tails: &mut [u32], i: u32) {
            let (states, movable, to_end_lens) = (self.states, self.movable, self.to_end_lens);
            let (postings, postings_starts) = (self.postings, self.postings_starts);
            let rarest_entries = self.rarest_entries;
            self.path.clear();
            self.path
                .push((i, postings_starts[rarest_entries[i as usize] as usize], !0));
            while let Some((i, k, host_waited_on)) = self.path.last_mut() {
                let head = movable[*i as usize];
                let len = to_end_lens[head as usize];
                let postings_end = postings_starts[rarest_entries[*i as usize] as usize + 1];
                *host_waited_on = !0;
                while *k < postings_end {
                    let j = postings[*k as usize];
                    *k += 1;
                    if j == *i || self.tried[j as usize] == self.stamp {
                        continue;
                    }
                    let host = movable[j as usize];
                    if to_end_lens[host as usize] <= len || !is_sublist(states, head, host) {
                        continue;
                    }
                    self.tried[j as usize] = self.stamp;
                    *host_waited_on = j;
                    break;
                }
                let j = *host_waited_on;
                if j == !0 {
                    self.path.pop();
                    continue;
                }
                let tail = tails[j as usize];
                if tail == !0 {
                    for &(i, _, j) in self.path.iter() {
                        tails[j as usize] = i;
                    }
                    return;
                }
                self.path.push((
                    tail,
                    postings_starts[rarest_entries[tail as usize] as usize],
                    !0,
                ));
            }
        }
    }
    tails.clear();
    tails.resize(movable.len(), !0);
    tried.clear();
    tried.resize(movable.len(), !0);
    let mut absorber = Absorber {
        states,
        movable,
        to_end_lens,
        postings,
        postings_starts,
        rarest_entries,
        tried,
        stamp: 0,
        path,
    };
    for &key in by_len.iter() {
        let i = key as u32;
        absorber.stamp = i;
        absorber.absorb(tails, i);
    }

    order_starts.clear();
    order_starts.resize(states_len, 0); // 0 = keep the order it has.
    order_cells.clear();
    order_cells.push(0); // index 0 stands for "no order of its own".
    for &key in by_len.iter().rev() {
        let i = key as u32;
        let tail = tails[i as usize];
        if tail == !0 {
            continue;
        }
        let head = movable[i as usize];
        let tail_head = movable[tail as usize];
        order_starts[head as usize] = u32::try_from(order_cells.len())?;
        let mut p = head;
        let mut q = tail_head;
        while p != 0 {
            let p_state = &states[p as usize];
            while q != 0 && states[q as usize].tile < p_state.tile {
                q = states[q as usize].next_index;
            }
            if q != 0 && states[q as usize].tile == p_state.tile {
                q = states[q as usize].next_index;
            } else {
                order_cells.push(p);
            }
            p = p_state.next_index;
        }
        let tail_order_start = order_starts[tail_head as usize] as usize;
        if tail_order_start != 0 {
            order_cells.extend_from_within(
                tail_order_start..tail_order_start + to_end_lens[tail_head as usize] as usize,
            );
        } else {
            let mut p = tail_head;
            while p != 0 {
                order_cells.push(p);
                p = states[p as usize].next_index;
            }
        }
    }

    new_states.clear();
    new_states.reserve(states_len);
    new_states.push(states[0].clone());
    states_finder.clear(states_len, NoLimit)?;
    states_finder.find_or_insert(&states[0], 0, NoLimit)?;
    let mut state_maker = StateMaker {
        states: new_states,
        states_finder,
        growth: NoLimit,
    };
    new_heads.clear();
    new_heads.resize(states_len, 0);
    for p in 1..states_len {
        if !is_head[p] {
            continue;
        }
        transitions.clear();
        let order_start = order_starts[p] as usize;
        if order_start != 0 {
            for &cell in order_cells[order_start..order_start + to_end_lens[p] as usize].iter() {
                let state = &states[cell as usize];
                transitions.push(Transition {
                    tile: state.tile,
                    accepts: state.accepts,
                    arc_index: new_heads[state.arc_index as usize],
                });
            }
        } else {
            let mut q = u32::try_from(p)?;
            while q != 0 {
                let state = &states[q as usize];
                transitions.push(Transition {
                    tile: state.tile,
                    accepts: state.accepts,
                    arc_index: new_heads[state.arc_index as usize],
                });
                q = state.next_index;
            }
        }
        new_heads[p] = state_maker.make_state(transitions)?;
    }

    Ok((
        new_heads[dawg_start_state as usize],
        new_heads[gaddag_start_state as usize],
    ))
}

// a word graph builder: every buffer a build fills, kept from one build to the
// next, so that a builder used again, as for a graph pruned for each board,
// allocates only what a bigger graph needs. Each build gives the graph's
// bytes, held until the next
#[derive(Default)]
pub struct Builder {
    states: Vec<State>,
    states_finder: StatesFinder,
    transitions: Vec<Transition>,
    indexes: Vec<usize>,
    machine_drowwords: PackedWords,
    alphagrams: PackedWords,
    reorder: ReorderBuffers,
    head_indexes: Vec<u32>,
    to_end_lens: Vec<u32>,
    destination: Vec<u32>,
    num_ways: Vec<u32>,
    top_indexes: Vec<u32>,
    used_in_dawg: Vec<bool>,
    order: Vec<u128>, // the defrag's, as order_by_ways gives it
    stack: Vec<(u32, u32, u32)>,
    block_len: Vec<u8>,
    blocks_with_len: [Vec<u32>; 16],
    out: Vec<u8>,
}

impl Builder {
    #[inline(always)]
    pub fn build(
        &mut self,
        build_content: BuildContent,
        build_layout: BuildLayout,
        build_order: BuildOrder,
        machine_words: &[bites::Bites],
    ) -> error::Returns<&[u8]> {
        self.do_build::<1, _, _>(
            build_content,
            build_layout,
            build_order,
            machine_words,
            NoLimit,
        )?;
        Ok(&self.out)
    }

    #[inline(always)]
    pub fn build_big(
        &mut self,
        build_content: BuildContent,
        build_layout: BuildLayout,
        build_order: BuildOrder,
        machine_words: &[bites::Bites],
    ) -> error::Returns<&[u8]> {
        self.do_build::<2, _, _>(
            build_content,
            build_layout,
            build_order,
            machine_words,
            NoLimit,
        )?;
        Ok(&self.out)
    }

    // as build_for_game
    #[inline]
    pub fn build_for_game(
        &mut self,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
    ) -> error::Returns<&[u8]> {
        self.build_for_game_by(game_config, machine_words, NoLimit)
    }

    // build_for_game, every growth of the build's own taken only within
    // memory, if given: refused, the error is an endgame::Refused
    #[inline]
    pub fn build_for_game_within(
        &mut self,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
        memory: Option<&endgame::MemoryLimit>,
    ) -> error::Returns<&[u8]> {
        match memory {
            None => self.build_for_game_by(game_config, machine_words, NoLimit),
            Some(memory) => self.build_for_game_by(game_config, machine_words, memory),
        }
    }

    // build_for_game_within in parts, each going on from part till told to
    // pause: whether the graph is built (built gives it). The words are the
    // same each time, and nothing else is built between
    pub fn build_for_game_on(
        &mut self,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
        memory: Option<&endgame::MemoryLimit>,
        part: (&mut BuildPart, Option<Pause<'_>>),
    ) -> error::Returns<bool> {
        match memory {
            None => self.build_for_game_part(game_config, machine_words, NoLimit, part),
            Some(memory) => self.build_for_game_part(game_config, machine_words, memory, part),
        }
    }

    // the last graph built
    #[inline(always)]
    pub fn built(&self) -> &[u8] {
        &self.out
    }

    // build_for_game, each list grown by growth
    #[inline]
    fn build_for_game_by<G: Growth>(
        &mut self,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
        growth: G,
    ) -> error::Returns<&[u8]> {
        let mut part = BuildPart::begin();
        self.build_for_game_part(game_config, machine_words, growth, (&mut part, None))?;
        Ok(&self.out)
    }

    #[inline]
    fn build_for_game_part<G: Growth>(
        &mut self,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
        growth: G,
        part: (&mut BuildPart, Option<Pause<'_>>),
    ) -> error::Returns<bool> {
        // kept apart for a page's first call
        let build = match game_config.game_rules() {
            game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                Self::build_gaddawg_part::<G> as fn(_, _, _, _) -> _
            }
            game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                Self::build_alphagrams_part::<G> as _
            }
        };
        build(self, machine_words, growth, part)
    }

    fn build_gaddawg_part<G: Growth>(
        &mut self,
        machine_words: &[bites::Bites],
        growth: G,
        part: (&mut BuildPart, Option<Pause<'_>>),
    ) -> error::Returns<bool> {
        self.build_part::<2, _, _>(
            &BuildContent::Gaddawg,
            &BuildLayout::Wolges,
            &BuildOrder::Sorted,
            machine_words,
            growth,
            part,
        )
    }

    #[inline]
    pub(crate) fn build_alphagrams_within(
        &mut self,
        machine_words: &[bites::Bites],
        memory: Option<&endgame::MemoryLimit>,
    ) -> error::Returns<&[u8]> {
        let mut part = BuildPart::begin();
        match memory {
            None => self.build_alphagrams_part(machine_words, NoLimit, (&mut part, None)),
            Some(memory) => self.build_alphagrams_part(machine_words, memory, (&mut part, None)),
        }?;
        Ok(&self.out)
    }

    #[inline]
    fn build_alphagrams_part<G: Growth>(
        &mut self,
        machine_words: &[bites::Bites],
        growth: G,
        (part, pause): (&mut BuildPart, Option<Pause<'_>>),
    ) -> error::Returns<bool> {
        if part.stage == Stage::Alphagrams {
            let alphagrams = &mut self.alphagrams;
            let from = (&mut part.at, pause);
            if !fill_packed_alphagrams(machine_words, alphagrams, growth.clone(), from)? {
                return Ok(false);
            }
            part.to(Stage::SortAlphagrams);
        }
        if part.stage == Stage::SortAlphagrams {
            if !self.alphagrams.sort((&mut part.at, pause)) {
                return Ok(false);
            }
            self.alphagrams.dedup();
            part.to(Stage::Begin);
        }
        // lent to the build, then put back for the next
        let alphagrams = std::mem::take(&mut self.alphagrams);
        let built = self.build_part::<2, _, _>(
            &BuildContent::DawgOnly,
            &BuildLayout::Wolges,
            &BuildOrder::Sorted,
            &alphagrams,
            growth,
            (part, pause),
        );
        self.alphagrams = alphagrams;
        built
    }

    // machine_words must be sorted and unique. Every list grows by growth (a
    // reordered build's, never asked of a limited one, aside)
    #[inline]
    fn do_build<const VARIANT: u8, W: MachineWords + ?Sized, G: Growth>(
        &mut self,
        build_content: BuildContent,
        build_layout: BuildLayout,
        build_order: BuildOrder,
        machine_words: &W,
        growth: G,
    ) -> error::Returns<()> {
        let mut part = BuildPart::begin();
        self.build_part::<VARIANT, _, _>(
            &build_content,
            &build_layout,
            &build_order,
            machine_words,
            growth,
            (&mut part, None),
        )?;
        Ok(())
    }

    // do_build in parts, each going on from part till told to pause: whether
    // the graph is built. Only BuildOrder::Sorted and BuildLayout::Wolges stop
    // within every stage
    #[inline]
    fn build_part<const VARIANT: u8, W: MachineWords + ?Sized, G: Growth>(
        &mut self,
        build_content: &BuildContent,
        build_layout: &BuildLayout,
        build_order: &BuildOrder,
        machine_words: &W,
        growth: G,
        (part, pause): (&mut BuildPart, Option<Pause<'_>>),
    ) -> error::Returns<bool> {
        let Self {
            states,
            states_finder,
            transitions,
            indexes,
            machine_drowwords,
            alphagrams: _,
            reorder,
            head_indexes,
            to_end_lens,
            destination,
            num_ways,
            top_indexes,
            used_in_dawg,
            order,
            stack,
            block_len,
            blocks_with_len,
            out,
        } = self;

        if part.stage <= Stage::Begin {
            // a word ends on an accepting arc, so an empty word has nowhere to
            // end; sorted, it can only come first
            if machine_words.num_words() > 0 && machine_words.word(0).is_empty() {
                return_error!("a word graph cannot hold an empty word".into());
            }
            // The sink state always exists.
            states.clear();
            growth.clone().room(states, 1)?;
            states.push(State {
                tile: 0,
                accepts: false,
                arc_index: 0,
                next_index: 0,
            });

            // room for a state a word, or for as many as the last build made
            states_finder.clear(
                machine_words.num_words().max(states_finder.len),
                growth.clone(),
            )?;
            states_finder.find_or_insert(&states[0], 0, growth.clone())?;
            if !G::LIMITS {
                let words = (0..machine_words.num_words()).map(|i| machine_words.word(i));
                part.longest = words.map(<[u8]>::len).max().unwrap_or(0);
            }
            part.to(Stage::Dawg);
        }
        if part.stage <= Stage::Gaddag {
            let mut state_maker = StateMaker {
                states,
                states_finder,
                growth: growth.clone(),
            };
            let mut transition_stack = TransitionStack {
                transitions,
                indexes,
            };
            if part.stage == Stage::Dawg {
                let Some(made) = state_maker.make_dawg(
                    &mut transition_stack,
                    machine_words,
                    (0, part.longest),
                    false,
                    (&mut part.at, pause),
                )?
                else {
                    return Ok(false);
                };
                part.dawg_start_state = made;
                part.gaddag_start_state = 0;
                part.to(match build_content {
                    BuildContent::DawgOnly => Stage::Reorder,
                    BuildContent::Gaddawg => Stage::Drowwords,
                });
            }
            if part.stage == Stage::Drowwords {
                if !gen_machine_drowwords(
                    machine_words,
                    state_maker.states,
                    (part.dawg_start_state, part.longest),
                    machine_drowwords,
                    growth.clone(),
                    (&mut part.at, pause),
                )? {
                    return Ok(false);
                }
                part.to(Stage::SortDrowwords);
            }
            if part.stage == Stage::SortDrowwords {
                if !machine_drowwords.sort((&mut part.at, pause)) {
                    return Ok(false);
                }
                part.to(Stage::Gaddag);
            }
            if part.stage == Stage::Gaddag {
                let Some(made) = state_maker.make_dawg(
                    &mut transition_stack,
                    machine_drowwords,
                    (part.dawg_start_state, part.longest),
                    true,
                    (&mut part.at, pause),
                )?
                else {
                    return Ok(false);
                };
                part.gaddag_start_state = made;
                part.to(Stage::Reorder);
            }
        }

        if part.stage == Stage::Reorder {
            if matches!(build_order, BuildOrder::Reordered) {
                (part.dawg_start_state, part.gaddag_start_state) = reorder_states(
                    states,
                    build_content,
                    part.dawg_start_state,
                    part.gaddag_start_state,
                    reorder,
                    states_finder,
                    transitions,
                )?;
            }
            part.to(Stage::Heads);
        }
        let states = match build_order {
            BuildOrder::Sorted => &states[..],
            BuildOrder::Reordered => &reorder.new_states[..],
        };
        let (dawg_start_state, gaddag_start_state) =
            (part.dawg_start_state, part.gaddag_start_state);

        if part.stage == Stage::Heads {
            match build_layout {
                BuildLayout::Legacy
                | BuildLayout::MagpieMerged
                | BuildLayout::Experimental
                | BuildLayout::Wolges => {
                    let from = (&mut part.at, pause);
                    if !gen_head_indexes(states, head_indexes, growth.clone(), from)? {
                        return Ok(false);
                    }
                }
                BuildLayout::Magpie => head_indexes.clear(),
            }
            part.to(Stage::FirstHeads);
        }
        if part.stage == Stage::FirstHeads {
            if !head_indexes.is_empty()
                && !follow_head_indexes(head_indexes, (&mut part.at, pause))?
            {
                return Ok(false);
            }
            part.to(Stage::ToEnd);
        }
        if part.stage == Stage::ToEnd {
            let from = (&mut part.at, pause);
            if !gen_to_end_lens(states, to_end_lens, growth.clone(), from)? {
                return Ok(false);
            }
            destination.clear();
            growth.clone().room(destination, states.len())?;
            destination.resize(states.len(), 0);
            destination[0] = !0; // useful for empty lexicon
            part.num_written = match build_content {
                BuildContent::DawgOnly => 1,
                BuildContent::Gaddawg => 2,
            };
            part.to(Stage::Ways);
        }
        if part.stage == Stage::Ways {
            if matches!(
                build_layout,
                BuildLayout::Experimental | BuildLayout::Wolges
            ) && !gen_num_ways(
                states,
                build_content,
                dawg_start_state,
                gaddag_start_state,
                num_ways,
                growth.clone(),
                (&mut part.at, pause),
            )? {
                return Ok(false);
            }
            part.to(Stage::InDawg);
        }
        let mut states_defragger = StatesDefragger {
            states,
            head_indexes,
            to_end_lens,
            destination,
            num_written: part.num_written,
            stack,
            growth: growth.clone(),
            refused: None,
            too_many_nodes: false,
            pause,
            next: None,
            walked: 0,
            lists_ahead: 0,
        };
        if part.stage < Stage::Write {
            let mut params = StateDefraggerExperimentalParams {
                block_len,
                blocks_with_len,
            };
            match build_layout {
                BuildLayout::Legacy => states_defragger.defrag_legacy(dawg_start_state),
                BuildLayout::Magpie => states_defragger.defrag_magpie(dawg_start_state),
                BuildLayout::MagpieMerged => {
                    states_defragger.defrag_magpie_merged(dawg_start_state)
                }
                BuildLayout::Experimental => {
                    gen_top_indexes(states, states_defragger.head_indexes, top_indexes)?;
                    states_defragger.build_experimental(num_ways, top_indexes, order, &mut params)
                }
                BuildLayout::Wolges => {
                    if !states_defragger.build_wolges(
                        num_ways,
                        build_content,
                        part,
                        order,
                        used_in_dawg,
                        &mut params,
                    )? {
                        return Ok(false);
                    }
                }
            }
            match build_content {
                BuildContent::DawgOnly => {}
                BuildContent::Gaddawg => match build_layout {
                    BuildLayout::Legacy => states_defragger.defrag_legacy(gaddag_start_state),
                    BuildLayout::Magpie => states_defragger.defrag_magpie(gaddag_start_state),
                    BuildLayout::MagpieMerged => {
                        states_defragger.defrag_magpie_merged(gaddag_start_state)
                    }
                    BuildLayout::Experimental | BuildLayout::Wolges => {}
                },
            }
            states_defragger.destination[0] = 0; // useful for empty lexicon
            if states_defragger.too_many_nodes {
                return Err("too many word graph nodes".into());
            }
            if let Some(refused) = states_defragger.refused.take() {
                return Err(refused.into());
            }

            if states_defragger.num_written
                > match VARIANT {
                    1 => 0x400000,
                    2 => 0x1000000,
                    _ => 0,
                }
            {
                // the format can only have 0x400000 elements, each has 4 bytes
                return_error!(format!(
                    "this format cannot have {} {}",
                    states_defragger.num_written,
                    crate::text::plural(&states_defragger.num_written, "node", "nodes")
                ));
            }

            out.clear();
            growth.room(out, (states_defragger.num_written as usize) * 4)?;
            part.num_written = states_defragger.num_written;
            part.to(Stage::Write);
        }
        if part.stage == Stage::Write {
            if !states_defragger.to_vec::<VARIANT>(
                build_content,
                dawg_start_state,
                gaddag_start_state,
                out,
                &mut part.at,
            )? {
                return Ok(false);
            }
            part.to(Stage::Done);
        }
        Ok(true)
    }
}

#[inline(always)]
pub fn build(
    build_content: BuildContent,
    build_layout: BuildLayout,
    build_order: BuildOrder,
    machine_words: &[bites::Bites],
) -> error::Returns<bites::Bites> {
    Ok(Builder::default()
        .build(build_content, build_layout, build_order, machine_words)?
        .into())
}

#[inline(always)]
pub fn build_big(
    build_content: BuildContent,
    build_layout: BuildLayout,
    build_order: BuildOrder,
    machine_words: &[bites::Bites],
) -> error::Returns<bites::Bites> {
    Ok(Builder::default()
        .build_big(build_content, build_layout, build_order, machine_words)?
        .into())
}

// the graph a game of this config generates on, of these words in ascending
// order: a gaddawg under classic rules, under jumbled ones a dawg of their
// alphagrams
#[inline]
pub fn build_for_game(
    game_config: &game_config::GameConfig,
    machine_words: &[bites::Bites],
) -> error::Returns<bites::Bites> {
    Ok(Builder::default()
        .build_for_game(game_config, machine_words)?
        .into())
}

// a graph build_for_game made, loaded: its runs ascend (kwg::Kwg::runs_ascend)
// by how it is built, as make_dawg lays each state's arcs out in the order of
// the sorted words, and the gaddag's are of words sorted too, so its run
// letters are found with no scan to check that they do
pub struct GameGraph {
    graph: kwg::RunGraph<kwg::Node24>,
}

impl GameGraph {
    #[inline(always)]
    pub fn kwg(&self) -> &std::sync::Arc<kwg::Kwg<kwg::Node24>> {
        self.graph.kwg()
    }

    // the graph's run letters (kwg::Kwg::run_letters), found as it was made
    // with no scan, its runs ascending
    #[inline(always)]
    pub fn run_letters(&self) -> kwg::RunLetters<'_> {
        self.graph.run_letters()
    }
}

impl Default for GameGraph {
    // no nodes, to be read only once refill_graph_for_game has filled it
    #[inline(always)]
    fn default() -> Self {
        Self {
            graph: kwg::RunGraph::empty(),
        }
    }
}

impl Builder {
    // graph made again in place as build_for_game's graph, its nodes where
    // they were (kwg::Kwg::refill_from_bytes), and its run letters found again
    #[inline]
    pub fn refill_graph_for_game(
        &mut self,
        graph: &mut GameGraph,
        game_config: &game_config::GameConfig,
        machine_words: &[bites::Bites],
    ) -> error::Returns<()> {
        (graph.graph).refill_ascending(self.build_for_game(game_config, machine_words)?)
    }
}

// build_for_game's graph, loaded
#[inline]
pub fn graph_for_game(
    game_config: &game_config::GameConfig,
    machine_words: &[bites::Bites],
) -> error::Returns<GameGraph> {
    let kwg = kwg::Kwg::from_bytes_alloc(&build_for_game(game_config, machine_words)?)?;
    Ok(GameGraph {
        graph: kwg::RunGraph::ascending(kwg),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet;
    use crate::kwg::{self, Node};

    #[test]
    #[inline]
    fn a_game_graph_matches_the_game_rules() {
        let classic = game_config::make_english_game_config();
        let jumbled = game_config::make_jumbled_english_game_config();
        let reader = alphabet::AlphabetReader::new_for_words(classic.alphabet());
        let mut buf = Vec::new();
        reader.set_word("DOG", &mut buf).unwrap();
        let word: bites::Bites = buf[..].into();
        let mut sorted_buf = buf.clone();
        sorted_buf.sort_unstable();
        let sorted: bites::Bites = sorted_buf[..].into();

        assert_ne!(word, sorted);
        let words = [word.clone()];

        let present = |kwg: &kwg::Kwg<kwg::Node24>, w: &[u8]| {
            let counts = kwg.count_dawg_words_alloc().unwrap();
            kwg.get_word_index(&counts, kwg.node_in_run(0).arc_index(), w)
                .unwrap()
                != !0
        };

        let classic_kwg =
            kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&build_for_game(&classic, &words).unwrap())
                .unwrap();

        assert!(present(&classic_kwg, &word));
        assert!(!present(&classic_kwg, &sorted));

        let jumbled_kwg =
            kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&build_for_game(&jumbled, &words).unwrap())
                .unwrap();

        assert!(present(&jumbled_kwg, &sorted));
        assert!(!present(&jumbled_kwg, &word));
    }

    fn collect_dawg_words<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        p: i32,
        word: &mut Vec<u8>,
        out: &mut Vec<bites::Bites>,
    ) {
        if p <= 0 {
            return;
        }
        let mut i = p;
        loop {
            let node = kwg.node_in_run(i);
            word.push(node.tile());
            if node.accepts() {
                out.push(word[..].into());
            }
            if node.arc_index() != 0 {
                collect_dawg_words(kwg, node.arc_index(), word, out);
            }
            word.pop();
            if node.is_end() {
                break;
            }
            i += 1;
        }
    }

    fn collect_gaddag_words<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        p: i32,
        rev: &mut Vec<u8>,
        out: &mut Vec<bites::Bites>,
    ) {
        let mut i = p;
        loop {
            let node = kwg.node_in_run(i);
            if node.tile() == 0 {
                let mut suffixes = Vec::new();
                collect_dawg_words(kwg, node.arc_index(), &mut Vec::new(), &mut suffixes);
                for suffix in suffixes.iter() {
                    let mut word = rev.clone();
                    word.reverse();
                    word.extend_from_slice(suffix);
                    out.push(word[..].into());
                }
            } else {
                rev.push(node.tile());
                if node.accepts() {
                    let mut word = rev.clone();
                    word.reverse();
                    out.push(word[..].into());
                }
                if node.arc_index() != 0 {
                    collect_gaddag_words(kwg, node.arc_index(), rev, out);
                }
                rev.pop();
            }
            if node.is_end() {
                break;
            }
            i += 1;
        }
    }

    fn collect_dawg_tiles<N: kwg::Node>(
        kwg: &kwg::Kwg<N>,
        p: i32,
        seen: &mut [bool],
        out: &mut Vec<u8>,
    ) {
        if p <= 0 || seen[p as usize] {
            return;
        }
        let mut i = p;
        loop {
            seen[i as usize] = true;
            let node = kwg.node_in_run(i);
            out.push(node.tile());
            if node.arc_index() != 0 {
                collect_dawg_tiles(kwg, node.arc_index(), seen, out);
            }
            if node.is_end() {
                break;
            }
            i += 1;
        }
    }

    #[inline]
    fn build_kwg(
        layout: BuildLayout,
        order: BuildOrder,
        words: &[&str],
    ) -> (Vec<bites::Bites>, kwg::Kwg<kwg::Node22>) {
        let machine_words: Vec<bites::Bites> = words
            .iter()
            .map(|w| w.bytes().collect::<Vec<u8>>()[..].into())
            .collect();
        let bytes = build(BuildContent::Gaddawg, layout, order, &machine_words).unwrap();
        (
            machine_words,
            kwg::Kwg::<kwg::Node22>::from_bytes_alloc(&bytes).unwrap(),
        )
    }

    #[inline(always)]
    fn round_trip_dawg(layout: BuildLayout, words: &[&str]) {
        round_trip_ordered(layout, BuildOrder::Sorted, words);
    }

    #[inline]
    fn round_trip_ordered(layout: BuildLayout, order: BuildOrder, words: &[&str]) {
        let (machine_words, kwg) = build_kwg(layout, order, words);
        let mut expected = machine_words.clone();
        expected.sort_unstable();
        expected.dedup();

        let mut got = Vec::new();
        collect_dawg_words(
            &kwg,
            kwg.node_in_run(0).arc_index(),
            &mut Vec::new(),
            &mut got,
        );
        got.sort_unstable();
        assert_eq!(got, expected);

        let mut got_gaddag = Vec::new();
        if kwg.node_in_run(1).arc_index() != 0 {
            collect_gaddag_words(
                &kwg,
                kwg.node_in_run(1).arc_index(),
                &mut Vec::new(),
                &mut got_gaddag,
            );
        }
        got_gaddag.sort_unstable();
        got_gaddag.dedup();
        assert_eq!(got_gaddag, expected);
    }

    static WORD_LIST: &[&str] = &[
        "AA", "AAH", "AAHED", "AAL", "AALS", "AAS", "AB", "ABA", "ABAC", "ABS", "ABY", "CAB",
        "CAD", "CAT", "CATS", "ZAP", "ZAPS", "ZED", "ZOO",
    ];

    static LONGER_WORD_LIST: &[&str] = &[
        "AE", "AH", "AI", "AL", "AN", "AR", "AS", "AT", "EAR", "EAT", "ERA", "ETA", "HAE", "HAT",
        "HEAR", "HEART", "HEAT", "HEATER", "HER", "HERS", "LEA", "LEAN", "LEARN", "LEARNS",
        "LEAST", "NEAR", "NEAT", "RAT", "RATE", "REAL", "SEAT", "SHEAR", "STEAL", "TEA", "TEAL",
        "TEAR", "TEARS", "THE", "THEN", "THERE", "TREAT",
    ];

    #[test]
    #[inline(always)]
    fn round_trip_wolges() {
        round_trip_dawg(BuildLayout::Wolges, WORD_LIST);
    }

    #[test]
    #[inline(always)]
    fn round_trip_legacy() {
        round_trip_dawg(BuildLayout::Legacy, WORD_LIST);
    }

    #[test]
    #[inline(always)]
    fn round_trip_empty() {
        round_trip_dawg(BuildLayout::Wolges, &[]);
    }

    #[test]
    #[inline(always)]
    fn round_trip_single() {
        round_trip_dawg(BuildLayout::Wolges, &["HELLO"]);
    }

    #[test]
    #[inline]
    fn empty_graph_constants_are_what_the_builder_writes() {
        let graph = kwg::Kwg::<kwg::Node22>::from_bytes_alloc(kwg::EMPTY_KWG_BYTES).unwrap();
        assert!(graph.get_word_index(&[0, 0], -1, &[1]).is_err());
        assert!(
            graph
                .get_word_index_of(&[0, 0], 2, &mut [1].into_iter())
                .is_err()
        );
        let kwg = kwg::Kwg::<kwg::Node22>::from_bytes_alloc(kwg::EMPTY_KWG_BYTES).unwrap();
        let tally = vec![0; usize::from(u8::MAX) + 1];
        assert!(kwg.accepts_alpha(&tally).is_err());
        assert!(kwg.compute_alpha_cross_set(&tally).is_err());
        assert_eq!(
            &build(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &[]
            )
            .unwrap()[..],
            kwg::EMPTY_KWG_BYTES,
        );
        assert_eq!(
            &build_big(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &[]
            )
            .unwrap()[..],
            kwg::EMPTY_KBWG_BYTES,
        );
    }

    #[test]
    #[inline]
    fn empty_leaves_constant_is_what_the_format_says() {
        let dawg = build(
            BuildContent::DawgOnly,
            BuildLayout::Wolges,
            BuildOrder::Sorted,
            &[],
        )
        .unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&((dawg.len() / 4) as u32).to_le_bytes());
        expected.extend_from_slice(&dawg);
        expected.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(expected, crate::klv::EMPTY_KLV_BYTES);

        let klv =
            crate::klv::Klv::<kwg::Node22>::from_bytes_alloc(crate::klv::EMPTY_KLV_BYTES).unwrap();
        assert_eq!(klv.leave_value_from_tally(&[0, 1]).raw(), 0);
    }

    #[inline]
    fn shipped_alphabets() -> Vec<(&'static str, alphabet::Alphabet)> {
        vec![
            ("catalan", alphabet::make_catalan_alphabet()),
            ("super_catalan", alphabet::make_super_catalan_alphabet()),
            ("decimal", alphabet::make_decimal_alphabet()),
            ("dutch", alphabet::make_dutch_alphabet()),
            ("english", alphabet::make_english_alphabet()),
            ("french", alphabet::make_french_alphabet()),
            ("german", alphabet::make_german_alphabet()),
            ("super_german", alphabet::make_super_german_alphabet()),
            ("hex", alphabet::make_hex_alphabet()),
            (
                "hong_kong_english",
                alphabet::make_hong_kong_english_alphabet(),
            ),
            ("italian", alphabet::make_italian_alphabet()),
            ("norwegian", alphabet::make_norwegian_alphabet()),
            ("polish", alphabet::make_polish_alphabet()),
            ("slovene", alphabet::make_slovene_alphabet()),
            ("spanish", alphabet::make_spanish_alphabet()),
            ("super_english", alphabet::make_super_english_alphabet()),
            ("swedish", alphabet::make_swedish_alphabet()),
        ]
    }

    #[inline]
    fn words_over_tiles(len: u8) -> Vec<bites::Bites> {
        let last = len - 1;
        let mut words = Vec::new();
        for tile in 1..len {
            words.push(vec![tile, tile][..].into());
            words.push(vec![tile, last][..].into());
            words.push(vec![last, tile][..].into());
            words.push(vec![1, tile, last][..].into());
            words.push(vec![tile, tile, tile, last, 1][..].into());
        }
        words.sort_unstable();
        words.dedup();
        words
    }

    #[inline]
    fn words_in_graph<N: kwg::Node>(bytes: &[u8]) -> Vec<bites::Bites> {
        let kwg = kwg::Kwg::<N>::from_bytes_alloc(bytes).unwrap();
        let mut got = Vec::new();
        collect_dawg_words(
            &kwg,
            kwg.node_in_run(0).arc_index(),
            &mut Vec::new(),
            &mut got,
        );
        got.sort_unstable();
        got
    }

    #[test]
    #[inline]
    fn every_graph_holds_every_shipped_alphabet() {
        for (name, alphabet) in shipped_alphabets() {
            let len = alphabet.len();
            assert!(len >= 2, "{name}: an alphabet is a blank and some tiles");
            let words = words_over_tiles(len);

            let bytes = build(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &words,
            )
            .unwrap_or_else(|e| panic!("{name}: kwg refused {len} tiles: {e}"));
            assert_eq!(words_in_graph::<kwg::Node22>(&bytes), words, "{name}: kwg");

            let bytes = build(
                BuildContent::DawgOnly,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &words,
            )
            .unwrap_or_else(|e| panic!("{name}: dawg refused {len} tiles: {e}"));
            assert_eq!(words_in_graph::<kwg::Node22>(&bytes), words, "{name}: dawg");

            let bytes = build_big(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &words,
            )
            .unwrap_or_else(|e| panic!("{name}: kbwg refused {len} tiles: {e}"));
            assert_eq!(words_in_graph::<kwg::Node24>(&bytes), words, "{name}: kbwg");

            let alphagrams = make_alphagrams(&words).unwrap();
            let bytes = build(
                BuildContent::DawgOnly,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &alphagrams,
            )
            .unwrap_or_else(|e| panic!("{name}: kad refused {len} tiles: {e}"));
            assert_eq!(
                words_in_graph::<kwg::Node22>(&bytes),
                alphagrams.to_vec(),
                "{name}: kad",
            );
        }
    }

    #[test]
    #[inline]
    fn the_matrix_holds_a_full_sixty_four_tile_alphabet() {
        let widest = shipped_alphabets()
            .iter()
            .map(|(_, alphabet)| alphabet.len())
            .max();
        assert_eq!(
            widest,
            Some(64),
            "no shipped alphabet fills the tile field, so nothing here tests it",
        );
    }

    #[test]
    #[inline]
    fn the_matrix_holds_every_alphabet_the_crate_ships() {
        // cargo runs each test from its package's root
        let dir = std::path::Path::new("src").join("alphabets");
        let mut on_disk = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", crate::error::ShellWord(&dir)))
            .map(|entry| {
                entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .trim_end_matches(".txt")
                    .to_string()
            })
            .collect::<Vec<_>>();
        on_disk.sort_unstable();
        let mut in_matrix = shipped_alphabets()
            .iter()
            .map(|(name, _)| name.to_string())
            .collect::<Vec<_>>();
        in_matrix.sort_unstable();
        assert_eq!(in_matrix, on_disk, "the matrix and the crate disagree");
    }

    #[test]
    #[inline]
    fn round_trip_reordered() {
        round_trip_ordered(BuildLayout::Wolges, BuildOrder::Reordered, WORD_LIST);
        round_trip_ordered(BuildLayout::Legacy, BuildOrder::Reordered, WORD_LIST);
        round_trip_ordered(BuildLayout::MagpieMerged, BuildOrder::Reordered, WORD_LIST);
        round_trip_ordered(BuildLayout::Wolges, BuildOrder::Reordered, &[]);
        round_trip_ordered(BuildLayout::Wolges, BuildOrder::Reordered, &["HELLO"]);
    }

    #[test]
    #[inline]
    fn a_game_graph_runs_ascend_and_has_its_run_letters() {
        for game_config in [
            game_config::make_english_game_config(),
            game_config::make_jumbled_english_game_config(),
        ] {
            let reader = alphabet::AlphabetReader::new_for_words(game_config.alphabet());
            let mut buf = Vec::new();
            let mut words = (LONGER_WORD_LIST.iter())
                .map(|word| {
                    reader.set_word(word, &mut buf).unwrap();
                    bites::Bites::from(&buf[..])
                })
                .collect::<Vec<_>>();
            words.sort_unstable();
            words.dedup();
            let graph = graph_for_game(&game_config, &words).unwrap();
            assert!(graph.kwg().runs_ascend());
            let found = graph.kwg().run_letters();
            assert_eq!(
                graph.run_letters().of(graph.kwg()).unwrap(),
                found.of(graph.kwg()).unwrap()
            );
        }
    }

    #[test]
    #[inline]
    fn reordered_gaddawg_keeps_its_dawg() {
        let (_, sorted) = build_kwg(BuildLayout::Wolges, BuildOrder::Sorted, LONGER_WORD_LIST);
        let (_, reordered) =
            build_kwg(BuildLayout::Wolges, BuildOrder::Reordered, LONGER_WORD_LIST);

        let mut sorted_tiles = Vec::new();
        collect_dawg_tiles(
            &sorted,
            sorted.node_in_run(0).arc_index(),
            &mut vec![false; sorted.0.len()],
            &mut sorted_tiles,
        );
        let mut reordered_tiles = Vec::new();
        collect_dawg_tiles(
            &reordered,
            reordered.node_in_run(0).arc_index(),
            &mut vec![false; reordered.0.len()],
            &mut reordered_tiles,
        );
        assert_eq!(sorted_tiles, reordered_tiles);

        let mut num_descents = 0;
        for i in 1..reordered.0.len() - 1 {
            if !reordered.node_in_run(i as i32).is_end()
                && reordered.node_in_run(i as i32).tile()
                    > reordered.node_in_run(i as i32 + 1).tile()
            {
                num_descents += 1;
            }
        }
        assert!(num_descents > 0, "nothing was reordered");

        let mut num_moved_turnarounds = 0;
        for i in 2..reordered.0.len() {
            num_moved_turnarounds += usize::from(
                reordered.node_in_run(i as i32).tile() == 0
                    && !reordered.node_in_run(i as i32 - 1).is_end(),
            );
        }
        assert!(
            num_moved_turnarounds > 0,
            "no turnaround tile moved off the front of its list"
        );
    }

    #[test]
    #[inline]
    fn reordered_dawg_only_round_trips() {
        let machine_words: Vec<bites::Bites> = WORD_LIST
            .iter()
            .map(|w| w.bytes().collect::<Vec<u8>>()[..].into())
            .collect();
        let bytes = build(
            BuildContent::DawgOnly,
            BuildLayout::Wolges,
            BuildOrder::Reordered,
            &machine_words,
        )
        .unwrap();
        let kwg = kwg::Kwg::<kwg::Node22>::from_bytes_alloc(&bytes).unwrap();
        let mut got = Vec::new();
        collect_dawg_words(
            &kwg,
            kwg.node_in_run(0).arc_index(),
            &mut Vec::new(),
            &mut got,
        );
        got.sort_unstable();
        let mut expected = machine_words.clone();
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(got, expected);
    }

    #[test]
    #[inline]
    fn a_reordered_graph_builds_on_a_small_stack() {
        use rand::prelude::*;
        // random words: reordered, their lists share tails in chains that grow
        // with the word list, which a recursion would follow a frame a list
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        let mut words = Vec::<bites::Bites>::new();
        for _ in 0..50000 {
            let len = rng.random_range(2..=12);
            words.push(
                (0..len)
                    .map(|_| rng.random_range(1..=26))
                    .collect::<Vec<u8>>()[..]
                    .into(),
            );
        }
        words.sort_unstable();
        words.dedup();
        let bytes = std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(64 << 10)
                .spawn_scoped(s, || {
                    build(
                        BuildContent::Gaddawg,
                        BuildLayout::Wolges,
                        BuildOrder::Reordered,
                        &words,
                    )
                })
                .unwrap()
                .join()
                .unwrap()
        })
        .unwrap();
        assert_eq!(words_in_graph::<kwg::Node22>(&bytes), words);
    }

    fn word_pairs() -> Vec<bites::Bites> {
        let list = WORD_LIST
            .iter()
            .chain(LONGER_WORD_LIST)
            .map(|w| w.bytes().map(|b| b - b'A' + 1).collect::<Vec<u8>>())
            .collect::<Vec<_>>();
        let mut words = Vec::<bites::Bites>::new();
        for a in &list {
            for b in &list {
                words.push([&a[..], &b[..]].concat()[..].into());
            }
        }
        words.sort_unstable();
        words.dedup();
        words
    }

    #[test]
    #[inline]
    fn graphs_of_word_pairs_hash_as_pinned() {
        use std::hash::Hasher;
        let words = word_pairs();
        let hashes = [
            build(
                BuildContent::DawgOnly,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &words,
            ),
            build(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Sorted,
                &words,
            ),
            build(
                BuildContent::Gaddawg,
                BuildLayout::Wolges,
                BuildOrder::Reordered,
                &words,
            ),
            build_for_game(&game_config::make_english_game_config(), &words),
            build_for_game(&game_config::make_jumbled_english_game_config(), &words),
        ]
        .map(|bytes| {
            let mut hasher = crate::fash::MyHasher::default();
            hasher.write(&bytes.unwrap());
            hasher.finish()
        });
        assert_eq!(
            hashes,
            [
                6113513263242737051,
                16116124469270485207,
                1825394811499112395,
                379301228445512350,
                10870389926830995832
            ]
        );
    }

    #[test]
    #[inline]
    fn an_empty_word_is_refused_not_a_panic() {
        // a leave file's ",1.5" reaches here as an empty leave
        let machine_words: Vec<bites::Bites> = vec![[0u8; 0][..].into(), [1u8, 2][..].into()];
        for content in [BuildContent::DawgOnly, BuildContent::Gaddawg] {
            assert!(
                build(
                    content,
                    BuildLayout::Wolges,
                    BuildOrder::Sorted,
                    &machine_words,
                )
                .is_err()
            );
        }
    }

    // a game graph built under a memory limit, classic and jumbled, is the one
    // built with none, or refused; a limit of a byte refuses it, one of every
    // byte never does, and one between refuses some growth past the first
    #[test]
    #[inline]
    fn a_game_graph_under_a_limit_is_the_graph_or_refused() {
        let machine_words: Vec<bites::Bites> = WORD_LIST
            .iter()
            .map(|w| w.bytes().collect::<Vec<u8>>()[..].into())
            .collect();
        let held = || 0;
        for game_config in [
            game_config::make_english_game_config(),
            game_config::make_jumbled_english_game_config(),
        ] {
            let mut builder = Builder::default();
            let every = builder
                .build_for_game(&game_config, &machine_words)
                .unwrap()
                .to_vec();
            let mut refused = Vec::new();
            for bytes in [1, 256, 4096, 65536, usize::MAX] {
                let memory = endgame::MemoryLimit {
                    bytes,
                    held,
                    reserved: None,
                };
                match Builder::default().build_for_game_within(
                    &game_config,
                    &machine_words,
                    Some(&memory),
                ) {
                    Ok(built) => assert_eq!(built, &every[..], "{bytes}"),
                    Err(e) => assert!(e.is::<endgame::Refused>(), "{bytes}: {e}"),
                }
                refused.push(
                    Builder::default()
                        .build_for_game_within(&game_config, &machine_words, Some(&memory))
                        .is_err(),
                );
            }
            assert!(
                refused[0] && refused[1] && !refused[refused.len() - 1],
                "{refused:?}"
            );
        }
    }
}
