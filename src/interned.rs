// Copyright (C) 2020-2026 Andy Kurnia.

use super::fash;

// byte strings, each held once, end to end in one buffer and numbered as they
// come, found by their bytes through an open-addressed table of their numbers,
// so that no string is a heap object of its own; cleared, it keeps its room
pub struct Interned {
    bytes: Vec<u8>,
    ends: Vec<usize>, // where each string's bytes end
    slots: Vec<u32>,  // a string's number + 1 (0: none), a power of 2 of them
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
    }

    // the slot holding key's number, or the empty one it would take
    #[inline(always)]
    fn slot(&self, key: &[u8]) -> usize {
        let mask = self.slots.len() - 1;
        let mut at = hashed(key) & mask;
        loop {
            match self.slots[at] {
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
        self.slots[self.slot(key)].checked_sub(1)
    }

    // slots for so many strings; none on a refused growth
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
        if let Some(id) = self.find(key) {
            return Some((id, false));
        }
        if 2 * (self.len() + 1) > self.slots.len() {
            self.regrow(self.len() + 1)?;
        }
        self.bytes.try_reserve(key.len()).ok()?;
        self.ends.try_reserve(1).ok()?;
        let at = self.slot(key);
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
}
