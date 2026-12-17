// Copyright (C) 2020-2026 Andy Kurnia.

// numbered streams of one seed, which the leave, lab, and shell programs use

use rand::SeedableRng;

// numbered streams of one seed: what a run's kth game draws depends on the
// seed and k alone, whichever thread plays it.
pub trait Streams: SeedableRng {
    fn from_stream(seed: u64, stream: u64) -> Self;
}

impl Streams for rand::rngs::ChaCha20Rng {
    // set_stream starts the stream at its first word.
    #[inline(always)]
    fn from_stream(seed: u64, stream: u64) -> Self {
        let mut rng = Self::seed_from_u64(seed);
        rng.set_stream(stream);
        rng
    }
}

impl Streams for rand_xoshiro::Xoshiro256PlusPlus {
    // xoshiro has no streams, so each one seeds from a mix of the seed and its
    // number.
    #[inline(always)]
    fn from_stream(seed: u64, stream: u64) -> Self {
        Self::seed_from_u64(census_mix64(seed) ^ stream)
    }
}

// https://doi.org/10.1145/2714064.2660195
// https://prng.di.unimi.it/splitmix64.c
#[inline]
pub const fn census_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
