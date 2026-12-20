// Copyright (C) 2020-2026 Andy Kurnia.

// a seed as typed, and numbered streams of one seed, which the library and
// every program that seeds a generator use

use rand::{SeedableRng, TryRng as _};

// a generator's seed as typed: a decimal number up to 2^64 - 1, seeding as
// seed_from_u64 does (Short), or 0xHEX, HEX two hex digits for each byte of
// the generator's whole seed, first byte first, seeding as from_seed does
// (Long). Shown as typed, never converted from one to the other.
#[derive(PartialEq)]
pub enum Seed<R: SeedableRng> {
    Short(u64),
    Long(R::Seed),
}

// by hand: a derive would ask R: Clone, which a generator need not be
impl<R: SeedableRng> Clone for Seed<R> {
    fn clone(&self) -> Self {
        match self {
            Self::Short(seed) => Self::Short(*seed),
            Self::Long(bytes) => Self::Long(bytes.clone()),
        }
    }
}

impl<R: SeedableRng> std::fmt::Display for Seed<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short(seed) => write!(f, "{seed}"),
            Self::Long(bytes) => {
                f.write_str("0x")?;
                for byte in bytes.as_ref() {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
        }
    }
}

impl<R: SeedableRng> std::str::FromStr for Seed<R> {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut bytes = R::Seed::default();
        let digits = Self::hex_digits();
        let Some(hex) = s.strip_prefix("0x") else {
            return (s.parse().map(Self::Short))
                .map_err(|_| format!("a seed is {}", Self::forms()));
        };
        if hex.len() != digits || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!(
                "a seed starting 0x takes {digits} hex {}, not {hex}",
                crate::text::plural(&digits, "digit", "digits"),
                hex = crate::error::Quoted(&hex)
            ));
        }
        for (byte, pair) in bytes.as_mut().iter_mut().zip(hex.as_bytes().chunks(2)) {
            let pair = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
            *byte = u8::from_str_radix(pair, 16).map_err(|e| e.to_string())?;
        }
        Ok(Self::Long(bytes))
    }
}

impl<R: SeedableRng> Seed<R> {
    // the hex digits of a Long seed: two for each byte of the generator's seed
    fn hex_digits() -> usize {
        2 * R::Seed::default().as_ref().len()
    }

    // what a seed may be, as it is read, for every help of what takes one
    pub fn forms() -> String {
        format!(
            "a number from 0 to {}, or 0x and {} hex {} for all of the generator's bits",
            u64::MAX,
            Self::hex_digits(),
            crate::text::plural(&Self::hex_digits(), "digit", "digits")
        )
    }

    // the help of what takes a seed: what it says, then what a seed may be
    pub fn help(what: &str) -> String {
        format!("{what}; SEED: {}", Self::forms())
    }

    // a seed of the generator's whole width, drawn from the system
    pub fn random() -> Result<Self, rand::rngs::SysError> {
        let mut bytes = R::Seed::default();
        rand::rngs::SysRng.try_fill_bytes(bytes.as_mut())?;
        Ok(Self::Long(bytes))
    }

    // the given seed, else one drawn from the system
    pub fn or_random(seed: Option<&Self>) -> Result<Self, rand::rngs::SysError> {
        match seed {
            Some(seed) => Ok(seed.clone()),
            None => Self::random(),
        }
    }

    // the same seed for another generator of seeds alike
    pub fn cast<S: SeedableRng<Seed = R::Seed>>(&self) -> Seed<S> {
        match self {
            Self::Short(seed) => Seed::Short(*seed),
            Self::Long(bytes) => Seed::Long(bytes.clone()),
        }
    }

    // the generator the seed seeds
    pub fn rng(&self) -> R {
        match self {
            Self::Short(seed) => R::seed_from_u64(*seed),
            Self::Long(bytes) => R::from_seed(bytes.clone()),
        }
    }

    // the seed k on: a Short one plus k, a Long one with k added to its first
    // 64 bits (little-endian, wrapping)
    pub fn wrapping_add(&self, k: u64) -> Self {
        match self {
            Self::Short(seed) => Self::Short(seed.wrapping_add(k)),
            Self::Long(bytes) => {
                let mut bytes = bytes.clone();
                map_words(bytes.as_mut(), |i, word| {
                    if i == 0 { word.wrapping_add(k) } else { word }
                });
                Self::Long(bytes)
            }
        }
    }

    // the seed mixed: a Short one by census_mix64, a Long one by census_mix64
    // on each of its 64-bit words
    pub fn mixed(&self) -> Self {
        match self {
            Self::Short(seed) => Self::Short(census_mix64(*seed)),
            Self::Long(bytes) => {
                let mut bytes = bytes.clone();
                map_words(bytes.as_mut(), |_, word| census_mix64(word));
                Self::Long(bytes)
            }
        }
    }

    // the seed as 64 bits, for what takes no wider seed: a Short one mixed by
    // census_mix64, a Long one's words each mixed into the ones before it
    pub(crate) fn mix64(&self) -> u64 {
        match self {
            Self::Short(seed) => census_mix64(*seed),
            Self::Long(bytes) => (bytes.as_ref().as_chunks::<WORD>().0.iter())
                .map(|&chunk| u64::from_le_bytes(chunk))
                .fold(0, |mix, word| census_mix64(mix ^ word)),
        }
    }
}

// each whole 64-bit little-endian word of bytes replaced by f of its index and
// itself (any bytes past the last whole word kept)
fn map_words(bytes: &mut [u8], mut f: impl FnMut(usize, u64) -> u64) {
    for (i, chunk) in bytes.as_chunks_mut::<WORD>().0.iter_mut().enumerate() {
        *chunk = f(i, u64::from_le_bytes(*chunk)).to_le_bytes();
    }
}

// the bytes of a 64-bit word
const WORD: usize = size_of::<u64>();

// numbered streams of one seed: what a run's kth game draws depends on the
// seed and k alone, whichever thread plays it.
pub trait Streams: SeedableRng {
    fn from_stream(seed: &Seed<Self>, stream: u64) -> Self;
}

impl Streams for rand::rngs::ChaCha20Rng {
    // set_stream starts the stream at its first word.
    #[inline(always)]
    fn from_stream(seed: &Seed<Self>, stream: u64) -> Self {
        let mut rng = seed.rng();
        rng.set_stream(stream);
        rng
    }
}

impl Streams for rand_xoshiro::Xoshiro256PlusPlus {
    // xoshiro has no streams, so each one seeds from a mix of the seed and its
    // number: a Short seed's mix with the number, seeded as seed_from_u64; a
    // Long one's words each mixed, the number in the first, as from_seed
    #[inline(always)]
    fn from_stream(seed: &Seed<Self>, stream: u64) -> Self {
        match seed {
            Seed::Short(seed) => Self::seed_from_u64(census_mix64(*seed) ^ stream),
            Seed::Long(bytes) => {
                let mut bytes = *bytes;
                map_words(&mut bytes, |i, word| {
                    let word = census_mix64(word);
                    if i == 0 { word ^ stream } else { word }
                });
                Self::from_seed(bytes)
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng as _;

    type Xoshiro = rand_xoshiro::Xoshiro256PlusPlus;
    type ChaCha = rand::rngs::ChaCha20Rng;

    // the seed 00 01 02 ..., as many bytes as the generator's seed holds
    fn counting<R: SeedableRng>() -> R::Seed {
        let mut bytes = R::Seed::default();
        for (i, byte) in bytes.as_mut().iter_mut().enumerate() {
            *byte = i as u8;
        }
        bytes
    }

    // the bytes in hex, two digits each
    fn hex_of(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    // a decimal number is a Short seed, seeding as seed_from_u64; 0xHEX, two
    // hex digits a byte, is a Long one, seeding as from_seed of those bytes;
    // each shown as typed
    #[test]
    fn a_seed_is_a_decimal_number_or_0x_and_every_byte_in_hex() {
        let short = "42".parse::<Seed<Xoshiro>>().unwrap();
        assert!(short == Seed::Short(42));
        assert_eq!(short.to_string(), "42");
        let first = Xoshiro::seed_from_u64(42).next_u64();
        assert_eq!(short.rng().next_u64(), first);
        let max = u64::MAX.to_string();
        assert!(max.parse::<Seed<Xoshiro>>() == Ok(Seed::Short(u64::MAX)));
        let hex = format!("0x{}", hex_of(&counting::<Xoshiro>()));
        assert_eq!(hex.len(), 2 + 64);
        let long = hex.parse::<Seed<Xoshiro>>().unwrap();
        assert!(long == Seed::Long(counting::<Xoshiro>()));
        assert_eq!(long.to_string(), hex);
        let from_bytes = Xoshiro::from_seed(counting::<Xoshiro>()).next_u64();
        assert_eq!(long.rng().next_u64(), from_bytes);
        let upper = format!("0x{}", hex[2..].to_uppercase());
        assert!(upper.parse() == Ok(long));
    }

    // no other seed is taken, each refusal saying what a seed is
    #[test]
    fn a_seed_of_another_form_is_refused() {
        let hex = hex_of(&counting::<Xoshiro>());
        for bad in [
            String::new(),
            "-1".to_string(),
            "1.5".to_string(),
            "18446744073709551616".to_string(),
            "0x".to_string(),
            "0x2a".to_string(),
            format!("0x{}", &hex[2..]),
            format!("0x{hex}00"),
            format!("0x{hex}0"),
            format!("0x{}g", &hex[1..]),
            format!("0X{hex}"),
            format!("0x+{}", &hex[1..]),
        ] {
            let e = bad.parse::<Seed<Xoshiro>>().err().unwrap();
            assert!(e.contains("64 hex digits"), "{bad}: {e}");
        }
    }

    // two Long seeds apart only in their last byte seed generators apart
    #[test]
    fn every_byte_of_a_long_seed_counts() {
        let mut bytes = counting::<Xoshiro>();
        let a = Seed::<Xoshiro>::Long(bytes);
        bytes[bytes.len() - 1] ^= 1;
        let b = Seed::<Xoshiro>::Long(bytes);
        assert_ne!(
            Xoshiro::from_stream(&a, 1).next_u64(),
            Xoshiro::from_stream(&b, 1).next_u64()
        );
        assert_ne!(a.mix64(), b.mix64());
    }

    // a Short seed's streams are what they were before Long seeds; a Long
    // seed's are ChaCha's own streams, and xoshiro's words mixed, the stream
    // in the first; each stream apart from the others and from the seed's own
    #[test]
    fn streams_of_a_short_seed_stay_and_those_of_a_long_one_differ() {
        let short = Seed::<Xoshiro>::Short(7);
        let before = Xoshiro::seed_from_u64(census_mix64(7) ^ 3).next_u64();
        assert_eq!(Xoshiro::from_stream(&short, 3).next_u64(), before);
        let long = Seed::<Xoshiro>::Long(counting::<Xoshiro>());
        let mut mixed = counting::<Xoshiro>();
        map_words(&mut mixed, |i, word| {
            let word = census_mix64(word);
            if i == 0 { word ^ 3 } else { word }
        });
        let want = Xoshiro::from_seed(mixed).next_u64();
        assert_eq!(Xoshiro::from_stream(&long, 3).next_u64(), want);
        let drawn = (0..4)
            .map(|k| Xoshiro::from_stream(&long, k).next_u64())
            .chain([long.rng().next_u64()])
            .collect::<crate::fash::MyHashSet<_>>();
        assert_eq!(drawn.len(), 5);
        let chacha = Seed::<ChaCha>::Long(counting::<ChaCha>());
        let mut want = ChaCha::from_seed(counting::<ChaCha>());
        want.set_stream(3);
        assert_eq!(ChaCha::from_stream(&chacha, 3).next_u64(), want.next_u64());
        let short = Seed::<ChaCha>::Short(7);
        let mut want = ChaCha::seed_from_u64(7);
        want.set_stream(3);
        assert_eq!(ChaCha::from_stream(&short, 3).next_u64(), want.next_u64());
    }

    // a Short seed adds and mixes as its number; a Long one adds to its first
    // word
    #[test]
    fn a_short_seed_adds_and_mixes_as_its_number() {
        let short = Seed::<Xoshiro>::Short(u64::MAX);
        assert!(short.wrapping_add(2) == Seed::Short(1));
        assert!(short.mixed() == Seed::Short(census_mix64(u64::MAX)));
        assert_eq!(short.mix64(), census_mix64(u64::MAX));
        let long = Seed::<Xoshiro>::Long(counting::<Xoshiro>());
        let mut added = counting::<Xoshiro>();
        added[0] = added[0].wrapping_add(5);
        assert!(long.wrapping_add(5) == Seed::Long(added));
    }
}
