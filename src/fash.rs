// Copyright (C) 2020-2026 Andy Kurnia.

// Fast insecure non-cryptographic hash.

// each byte b: h = h * 3467 + !b, so n bytes at once are h * 3467^n plus each
// byte's term times its power, the same hash however the bytes come
const POWERS: [u64; 17] = {
    let mut p = [1u64; 17];
    let mut i = 1;
    while i < p.len() {
        p[i] = p[i - 1].wrapping_mul(3467);
        i += 1;
    }
    p
};

// the terms of 8 zero bytes
const ZEROS: u64 = {
    let mut z = 0u64;
    let mut i = 0;
    while i < 8 {
        z = z.wrapping_add(255u64.wrapping_mul(POWERS[i]));
        i += 1;
    }
    z
};

// MurmurHash3's first 64-bit finalizer constant, public domain:
// https://github.com/aappleby/smhasher/blob/master/src/MurmurHash3.cpp
const MUL: u64 = 0xff51afd7ed558ccd;

#[derive(Default)]
pub struct MyHasher(u64);

impl MyHasher {
    #[inline(always)]
    fn take<const N: usize>(&mut self, bytes: [u8; N]) {
        let mut h = self.0.wrapping_mul(POWERS[N]);
        for (i, &b) in bytes.iter().enumerate() {
            h = h.wrapping_add(u64::from(!b).wrapping_mul(POWERS[N - 1 - i]));
        }
        self.0 = h;
    }
}

impl std::hash::Hasher for MyHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let product = u128::from(self.0) * u128::from(MUL);
        product as u64 ^ (product >> 64) as u64
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for &word in words {
            if word == [0; 8] {
                self.0 = self.0.wrapping_mul(POWERS[8]).wrapping_add(ZEROS);
            } else {
                self.take(word);
            }
        }
        for &b in rest {
            self.take([b]);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, v: u8) {
        self.take([v]);
    }

    #[inline(always)]
    fn write_u16(&mut self, v: u16) {
        self.take(v.to_le_bytes());
    }

    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.take(v.to_le_bytes());
    }

    #[inline(always)]
    fn write_u64(&mut self, v: u64) {
        self.take(v.to_le_bytes());
    }

    #[inline(always)]
    fn write_u128(&mut self, v: u128) {
        self.take(v.to_le_bytes());
    }

    #[inline(always)]
    fn write_usize(&mut self, v: usize) {
        self.take(v.to_le_bytes());
    }
}

pub type MyHasherDefault = std::hash::BuildHasherDefault<MyHasher>;
pub type MyHashMap<K, V> = std::collections::HashMap<K, V, MyHasherDefault>;
pub type MyHashSet<T> = std::collections::HashSet<T, MyHasherDefault>;
