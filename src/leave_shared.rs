// Copyright (C) 2020-2026 Andy Kurnia.

// what the leave and lab programs both use

use crate::run_line::{self, note_input, read_input, run_line};
use rand::prelude::*;
use wolges::{error, game_config, klv, kwg};

// the generator the tasks draw with. another can take its place if it
// implements Streams and CopyState.
pub type GameRng = rand_xoshiro::Xoshiro256PlusPlus;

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

pub static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// the given seed, else one drawn from the system
#[inline]
pub fn seed_or_random(seed: Option<u64>) -> error::Returns<u64> {
    Ok(match seed {
        Some(seed) => seed,
        None => GameRng::try_from_rng(&mut rand::rngs::SysRng)?.next_u64(),
    })
}

// when using "-" as output filename, print things to stderr.
#[inline]
pub fn boxed_stdout_or_stderr() -> Box<dyn std::io::Write> {
    if USED_STDOUT.load(std::sync::atomic::Ordering::Relaxed) {
        Box::new(std::io::stderr()) as Box<dyn std::io::Write>
    } else {
        Box::new(std::io::stdout())
    }
}

struct DigestReader<R: std::io::Read> {
    path: String,
    inner: R,
    len: usize,
    digest: Option<wolges::digest::Digest>,
}

impl<R: std::io::Read> std::io::Read for DigestReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if let Some(digest) = &mut self.digest {
            digest.write(&buf[..n]);
        }
        self.len += n;
        Ok(n)
    }
}

impl<R: std::io::Read> Drop for DigestReader<R> {
    fn drop(&mut self) {
        note_input(&self.path, self.len, self.digest.as_ref());
    }
}

#[inline]
fn digest_reader<R: std::io::Read + 'static>(path: &str, inner: R) -> Box<dyn std::io::Read> {
    Box::new(DigestReader {
        path: path.to_owned(),
        inner,
        len: 0,
        digest: run_line::digests().then(wolges::digest::Digest::default),
    })
}

// support "-" to mean stdin.
#[inline]
pub fn make_reader(filename: &str) -> Result<Box<dyn std::io::Read>, std::io::Error> {
    Ok(if filename == "-" {
        digest_reader(filename, std::io::stdin())
    } else {
        digest_reader(filename, std::fs::File::open(filename)?)
    })
}

// slower than std::fs::read because it cannot preallocate the correct size.
fn read_to_end(reader: &mut Box<dyn std::io::Read>) -> Result<Vec<u8>, std::io::Error> {
    let mut v = Vec::new();
    reader.read_to_end(&mut v)?;
    Ok(v)
}

#[inline]
fn refuse_a_wider_graph<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    game_config: &game_config::GameConfig,
    kwg_path: &str,
) -> error::Returns<()> {
    let alphabet_len = game_config.alphabet().len();
    if kwg.fits_alphabet(alphabet_len) {
        return Ok(());
    }
    wolges::return_error!(format!(
        "{kwg_path} has tiles past this game's {alphabet_len}",
    ));
}

#[inline]
pub fn read_kwg(
    game_config: &game_config::GameConfig,
    path: &str,
    kbwg: bool,
) -> error::Returns<kwg::Kwg<kwg::Node24>> {
    let kwg = kwg::kbwg_from_bytes_alloc(read_to_end(&mut make_reader(path)?)?, kbwg)?;
    refuse_a_wider_graph(&kwg, game_config, path)?;
    Ok(kwg)
}

#[inline]
pub fn read_klv(
    game_config: &game_config::GameConfig,
    path: &str,
) -> error::Returns<klv::Klv<kwg::Node24>> {
    let klv = if path == "-" {
        klv::Klv::<kwg::Node24>::empty()?
    } else {
        klv::kbwg_from_bytes_alloc(read_input(path)?)?
    };
    game_config.check_klv(&klv)?;
    Ok(klv)
}

pub fn write_run_line(args: &[std::ffi::OsString]) -> error::Returns<()> {
    writeln!(boxed_stdout_or_stderr(), "{}", run_line(args))?;
    Ok(())
}

#[inline(always)]
pub fn checked_rounded_millipoints(value: f64) -> error::Returns<i32> {
    let value = value.round();
    if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value) {
        Ok(value as i32)
    } else {
        Err(format!("{value} millipoints does not fit in i32").into())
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
