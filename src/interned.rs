// Copyright (C) 2020-2027 Andy Kurnia.

use super::fash;

// byte strings, each held once, end to end in one buffer and numbered as they
// come, found by their bytes through an open-addressed table of their numbers,
// so that no string is a heap object of its own; cleared, it keeps its room
pub struct Interned {
    bytes: Vec<u8>,
    ends: Vec<usize>, // where each string's bytes end
    slots: Vec<u32>,  // a string's number + 1 (0: none), a power of 2 of them
    was: Vec<u32>,    // the slots before they grew, till all it holds is moved
    moved: usize,     // how many of its strings are
}

#[inline(always)]
fn hashed(key: &[u8]) -> usize {
    use std::hash::Hasher as _;
    let mut hasher = fash::MyHasher::default();
    hasher.write_usize(key.len());
    hasher.write(key);
    hasher.finish() as usize
}

impl Interned {
    #[inline]
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            ends: Vec::new(),
            slots: Vec::new(),
            was: Vec::new(),
            moved: 0,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    // the string numbered id
    #[inline(always)]
    pub fn get(&self, id: usize) -> &[u8] {
        let start = id.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.bytes[start..self.ends[id]]
    }

    #[inline]
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.ends.clear();
        self.slots.fill(0);
        self.was = Vec::new();
    }

    // emptied, with no slots, each list's room let go
    #[inline]
    pub fn shrink(&mut self) {
        self.bytes.clear();
        self.bytes.shrink_to_fit();
        self.ends.clear();
        self.ends.shrink_to_fit();
        self.slots.clear();
        self.slots.shrink_to_fit();
        self.was = Vec::new();
    }

    // the slot holding key's number, or the empty one it would take, by its
    // hash
    #[inline(always)]
    fn slot(&self, slots: &[u32], key: &[u8], hash: usize) -> usize {
        let mask = slots.len() - 1;
        let mut at = hash & mask;
        loop {
            match slots[at] {
                0 => return at,
                n if self.get(n as usize - 1) == key => return at,
                _ => at = (at + 1) & mask,
            }
        }
    }

    // key's number, if it is held
    #[inline(always)]
    pub fn find(&self, key: &[u8]) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let hash = hashed(key);
        (self.slots[self.slot(&self.slots, key, hash)].checked_sub(1))
            .or_else(|| self.find_unmoved(key, hash))
    }

    #[inline(always)]
    fn find_unmoved(&self, key: &[u8], hash: usize) -> Option<u32> {
        if self.was.is_empty() {
            return None;
        }
        self.was[self.slot(&self.was, key, hash)].checked_sub(1)
    }

    // the next few strings of the slots before they grew: all of them are
    // moved long before the slots grow again
    fn move_some(&mut self) {
        let mask = self.slots.len() - 1;
        let held = self.was.len() / 2;
        let to = held.min(self.moved + 4);
        for id in self.moved..to {
            let mut at = hashed(self.get(id)) & mask;
            while self.slots[at] != 0 {
                at = (at + 1) & mask;
            }
            self.slots[at] = id as u32 + 1;
        }
        self.moved = to;
        if to == held {
            self.was = Vec::new();
        }
    }

    // slots for so many strings, all it holds put in them at once; none on a
    // refused growth
    fn regrow(&mut self, strings: usize) -> Option<()> {
        let mut slots = Vec::new();
        let len = strings.checked_mul(2)?.checked_next_power_of_two()?;
        slots.try_reserve_exact(len).ok()?;
        slots.resize(len, 0);
        for (n, id) in (1..).zip(0..self.len()) {
            let mut at = hashed(self.get(id)) & (len - 1);
            while slots[at] != 0 {
                at = (at + 1) & (len - 1);
            }
            slots[at] = n;
        }
        self.slots = slots;
        self.was = Vec::new();
        Some(())
    }

    // room for so many strings more, of so many bytes in all, so that adding
    // them regrows nothing; none on a refused growth
    pub fn reserve(&mut self, strings: usize, bytes: usize) -> Option<()> {
        self.bytes.try_reserve_exact(bytes).ok()?;
        self.ends.try_reserve_exact(strings).ok()?;
        let strings = self.len().checked_add(strings)?;
        match strings.saturating_mul(2) > self.slots.len() {
            true => self.regrow(strings),
            false => Some(()),
        }
    }

    // key's number, and whether it is new; none on a refused growth. The table
    // is regrown before it is more than half full
    #[inline]
    pub fn add(&mut self, key: &[u8]) -> Option<(u32, bool)> {
        let hash = hashed(key);
        let mut free = None;
        if !self.slots.is_empty() {
            let at = self.slot(&self.slots, key, hash);
            let held = self.slots[at].checked_sub(1);
            if let Some(id) = held.or_else(|| self.find_unmoved(key, hash)) {
                return Some((id, false));
            }
            free = Some(at);
        }
        if 2 * (self.len() + 1) > self.slots.len() {
            let mut slots = Vec::new();
            let len = (2 * (self.len() + 1)).next_power_of_two();
            slots.try_reserve_exact(len).ok()?;
            slots.resize(len, 0);
            self.was = std::mem::replace(&mut self.slots, slots);
            self.moved = 0;
            free = None;
        }
        if !self.was.is_empty() {
            self.move_some();
            free = None;
        }
        self.bytes.try_reserve(key.len()).ok()?;
        self.ends.try_reserve(1).ok()?;
        let at = free.unwrap_or_else(|| self.slot(&self.slots, key, hash));
        self.bytes.extend_from_slice(key);
        self.ends.push(self.bytes.len());
        self.slots[at] = self.ends.len() as u32;
        Some((self.ends.len() as u32 - 1, true))
    }
}

impl Default for Interned {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // strings numbered as they first come, each found again by its bytes, and
    // none found once cleared, the numbers then given anew
    #[test]
    fn each_string_is_held_once_by_its_number() {
        let mut interned = Interned::new();
        assert_eq!(interned.find(b"cat"), None);
        let words: [&[u8]; 4] = [b"cat", b"", b"cats", b"at"];
        for (n, word) in (0..).zip(words) {
            assert_eq!(interned.add(word), Some((n, true)));
        }
        for (n, word) in (0..).zip(words) {
            assert_eq!(interned.add(word), Some((n, false)));
            assert_eq!(interned.find(word), Some(n));
            assert_eq!(interned.get(n as usize), word);
        }
        assert_eq!(interned.len(), words.len());
        interned.clear();
        assert!(interned.is_empty());
        assert_eq!(interned.find(b"cat"), None);
        assert_eq!(interned.add(b"at"), Some((0, true)));
    }

    // while the slots grow, a string is found whether it is moved yet or not,
    // room taken on the way or not
    #[test]
    fn strings_are_found_while_the_slots_grow() {
        let mut interned = Interned::new();
        for round in 0..3 {
            for n in 0..600u32 {
                if round == 2 && n % 90 == 70 {
                    interned.reserve(100, 400).unwrap();
                }
                assert_eq!(interned.add(&n.to_le_bytes()), Some((n, true)));
                for m in 0..600u32 {
                    let held = (m <= n).then_some(m);
                    assert_eq!(interned.find(&m.to_le_bytes()), held, "{round} {n}");
                }
            }
            interned.clear();
        }
    }
}
