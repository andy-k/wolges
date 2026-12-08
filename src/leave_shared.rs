// Copyright (C) 2020-2026 Andy Kurnia.

// what the leave and lab programs both use

use crate::run_line::{self, note_input, read_input, run_line};
use rand::prelude::*;
use wolges::{census, error, game_config, klv, kwg, move_picker, movegen};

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

#[derive(Clone, clap::ValueEnum)]
pub enum SeatPicker {
    Hasty,
    Dynamic,
    Simmer,
    SimmerDynamicRoot, // a simmer whose field is ranked by dynamic leaves
    Deft,
}

#[inline]
pub fn picker_name(picker: SeatPicker) -> &'static str {
    match picker {
        SeatPicker::Hasty => "hasty",
        SeatPicker::Dynamic => "dynamic",
        SeatPicker::Simmer => "simmer",
        SeatPicker::SimmerDynamicRoot => "simmer-dynamic-root",
        SeatPicker::Deft => "deft",
    }
}

#[inline]
pub fn full_rack_values<L: kwg::Node>(
    lat: &census::MultisetLattice,
    klv: &klv::Klv<L>,
) -> error::Returns<Vec<i32>> {
    let mut full_v = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(lat, &mut full_v, klv);
    Ok(full_v)
}

pub struct SeatParams<'a> {
    pub dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>,
    pub simmer_params: move_picker::SimmerParams<'a>,
    pub turn_time: Option<std::time::Duration>,
    pub deft_window: i32,
    pub positional: Option<move_picker::PositionalTerm>,
}

#[inline]
pub fn seat_picker<
    'a,
    N: kwg::Node + Send + Sync + 'static,
    L: kwg::Node + Send + Sync + 'static,
>(
    picker: SeatPicker,
    game_config: &'a std::sync::Arc<game_config::GameConfig>,
    vocab: &'a wolges::movegen::Vocab<'a, N>,
    klv: &'a std::sync::Arc<klv::Klv<L>>,
    SeatParams {
        dynamic_leaves,
        simmer_params,
        turn_time,
        deft_window,
        positional,
    }: SeatParams<'a>,
) -> move_picker::MovePicker<'a, N, L> {
    match (picker.clone(), positional) {
        (SeatPicker::Hasty, None) => move_picker::MovePicker::Hasty,
        (SeatPicker::Hasty, Some(term)) => {
            move_picker::MovePicker::Positional(Box::new(move_picker::Positional::new(None, term)))
        }
        (SeatPicker::Deft, positional) => {
            move_picker::MovePicker::Deft(move_picker::Deft::new(deft_window, positional))
        }
        (SeatPicker::Dynamic, None) => move_picker::MovePicker::Dynamic(dynamic_leaves.unwrap()),
        (SeatPicker::Dynamic, Some(term)) => move_picker::MovePicker::Positional(Box::new(
            move_picker::Positional::new(Some(dynamic_leaves.unwrap()), term),
        )),
        // reseeded before each of its turns, so its first generator is fixed
        // rather than drawn from the system
        (SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot, positional) => {
            let simmer = move_picker::Simmer::with_rng(
                game_config,
                vocab,
                klv,
                simmer_params,
                wolges::simmer::DefaultRng::seed_from_u64(0),
            );
            let simmer = match picker {
                SeatPicker::SimmerDynamicRoot => simmer.with_dynamic_root(dynamic_leaves.unwrap()),
                _ => simmer,
            };
            let simmer = match turn_time {
                Some(time) => simmer.with_turn_time(time),
                None => simmer,
            };
            let simmer = match positional {
                Some(term) => simmer.with_positional(term),
                None => simmer,
            };
            move_picker::MovePicker::Simmer(Box::new(simmer))
        }
    }
}

// a bulk tool's generator (autoplay's and gilles's), its max_gen 1 plays made
// by the fastest walk its arm has: on the default arm the inline buffers for a
// 225- or 441-square board (as CompareMoveGenerator, harvest-boards's), else
// the general generator; on the lean arm the lean walk made at compile time.
// Each play the one the general generator makes (the arms' plays are the same,
// harvest-boards --digest)
pub struct BulkGenerator {
    lean: bool,
    general: movegen::KurniaMoveGenerator,
    inline_15: Option<movegen::InlineGenerator<225>>,
    inline_21: Option<movegen::InlineGenerator<441>>,
}

impl BulkGenerator {
    pub fn new(game_config: &game_config::GameConfig, lean: bool) -> Self {
        Self {
            lean,
            general: movegen::KurniaMoveGenerator::new(game_config),
            inline_15: (!lean)
                .then(|| movegen::InlineGenerator::try_new(game_config).ok())
                .flatten(),
            inline_21: (!lean)
                .then(|| movegen::InlineGenerator::try_new(game_config).ok())
                .flatten(),
        }
    }

    #[inline]
    pub fn gen_moves_unfiltered<N: kwg::Node, L: kwg::Node>(
        &mut self,
        params: &movegen::GenMovesParams<'_, N, L>,
    ) -> error::Returns<()> {
        if self.lean {
            self.general.gen_moves_unfiltered_lean(params)?;
        } else if let Some(g) = &mut self.inline_15 {
            g.gen_moves_unfiltered(params)?;
        } else if let Some(g) = &mut self.inline_21 {
            g.gen_moves_unfiltered(params)?;
        } else {
            self.general.gen_moves_unfiltered(params)?;
        }
        Ok(())
    }

    // the plays the last generation made
    #[inline(always)]
    pub fn plays(&self) -> &[movegen::ValuedMove] {
        match (self.lean, &self.inline_15, &self.inline_21) {
            (false, Some(g), _) => &g.plays,
            (false, None, Some(g)) => &g.plays,
            _ => &self.general.plays,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wolges::{bites, build, game_state};

    #[test]
    fn a_bulk_generator_plays_as_the_general_generator_does_on_either_arm() {
        // three whole games on the standard board with a few words: each turn
        // the bulk generator's play (the inline buffers on the default arm,
        // the lean walk made at compile time on the lean arm) is the general
        // generator's, on the same arm
        let game_config = game_config::make_english_game_config();
        let mut words = [
            "AE", "AI", "AN", "AR", "AS", "AT", "EA", "EN", "ER", "ES", "ET", "IN", "IS", "IT",
            "NA", "NE", "NO", "ON", "OR", "OS", "RE", "SO", "TA", "TE", "TI", "TO", "ANT", "ATE",
            "EAT", "EON", "ERA", "ETA", "ION", "ITS", "NET", "NIT", "NOR", "NOT", "ONE", "ORE",
            "RAN", "RAT", "ROE", "SAT", "SEA", "SET", "SIT", "TAN", "TEA", "TEN", "TIE", "TIN",
            "TOE", "TON", "NOTE", "RAIN", "RATE", "REST", "SEAT", "STAR", "TEAR", "TONE", "STONE",
            "TEARS",
        ]
        .iter()
        .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(
                build::build(
                    build::BuildContent::Gaddawg,
                    build::BuildLayout::Wolges,
                    build::BuildOrder::Sorted,
                    &words,
                )
                .unwrap()
                .to_vec(),
                false,
            )
            .unwrap(),
        );
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        for lean in [false, true] {
            let graphs = wolges::movegen::Vocab::new(
                &game_config,
                &kwg,
                if lean {
                    wolges::movegen::Tables::RackLengths
                } else {
                    wolges::movegen::Tables::Anagrams
                },
            )
            .unwrap();
            let mut bulk = BulkGenerator::new(&game_config, lean);
            assert_eq!(bulk.inline_15.is_some(), !lean);
            let mut general = movegen::KurniaMoveGenerator::new(&game_config);
            let mut turns = 0;
            for seed in 0..3u64 {
                let mut rng = GameRng::seed_from_u64(seed);
                let mut game_state = game_state::GameState::new(&game_config);
                game_state.reset_and_draw_tiles(&game_config, &mut rng);
                let mut final_scores = vec![0; 2];
                loop {
                    let board_snapshot = movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        &game_config,
                        &graphs,
                        &klv,
                    );
                    let params = movegen::GenMovesParams {
                        board_snapshot: &board_snapshot,
                        rack: &game_state.current_player().rack,
                        max_gen: 1,
                        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                        dynamic_leaves: None,
                    };
                    bulk.gen_moves_unfiltered(&params).unwrap();
                    general.gen_moves_unfiltered(&params).unwrap();
                    let play = general.plays[0].play.clone();
                    assert!(bulk.plays()[0].play == play, "{lean} {seed} {turns}");
                    assert!(
                        bulk.plays()[0].equity == general.plays[0].equity,
                        "{lean} {seed} {turns}"
                    );
                    turns += 1;
                    game_state.play(&game_config, &mut rng, &play).unwrap();
                    match game_state
                        .check_game_ended(&game_config, &mut final_scores)
                        .unwrap()
                    {
                        game_state::CheckGameEnded::NotEnded => game_state.next_turn().unwrap(),
                        _ => break,
                    }
                }
            }
            assert!(turns > 30, "{lean} {turns}");
        }
    }
}
