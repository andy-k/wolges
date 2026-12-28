// Copyright (C) 2020-2026 Andy Kurnia.

// what the leave and lab programs both use

use super::{error, game_config, game_state, klv, kwg, movegen, streams, whole_file};
use std::io::Write as _;

// the generator the tasks draw with. another can take its place if it
// implements Streams and CopyState.
pub type GameRng = rand_xoshiro::Xoshiro256PlusPlus;

pub static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// support "-" to mean stdout.
#[inline]
pub fn use_writer(filename: &str) {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
pub fn make_writer(filename: &str) -> std::io::Result<whole_file::Output> {
    use_writer(filename);
    whole_file::Output::create(filename)
}

// path written whole by write through the library's writer, which refuses a
// file there already (an error of kind AlreadyExists)
#[inline]
fn write_whole_new(
    path: &str,
    write: &mut impl FnMut(&mut dyn std::io::Write) -> error::Returns<()>,
) -> error::Returns<()> {
    whole_file::write_whole(path, false, |file| write(file))
}

// whether a write failed for a file there already
#[inline]
fn already_exists(e: &error::BoxAnyError) -> bool {
    (e.downcast_ref::<std::io::Error>())
        .is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists)
}

// "-" is stdout; else desired, or the first free numbered name beside it
#[inline]
pub fn write_whole(desired: &str, bytes: &[u8]) -> error::Returns<String> {
    write_whole_by(desired, |out| Ok(out.write_all(bytes)?))
}

// write_whole, what write writes in place of bytes
#[inline]
pub fn write_whole_by(
    desired: &str,
    mut write: impl FnMut(&mut dyn std::io::Write) -> error::Returns<()>,
) -> error::Returns<String> {
    if desired == "-" {
        let mut out = make_writer(desired)?;
        write(&mut out)?;
        out.done()?;
        return Ok(desired.to_owned());
    }
    write_whole_claimed_by(desired, write)
}

#[inline]
fn write_whole_claimed_by(
    desired: &str,
    mut write: impl FnMut(&mut dyn std::io::Write) -> error::Returns<()>,
) -> error::Returns<String> {
    for n in 0u32.. {
        let path = numbered_output_path(desired, n);
        match write_whole_new(&path, &mut write) {
            Ok(()) => {
                if n != 0 {
                    writeln!(
                        boxed_stdout_or_stderr(),
                        "warning: {} already exists; writing {} instead",
                        error::ShellWord(desired),
                        error::ShellWord(&path)
                    )?;
                }
                return Ok(path);
            }
            Err(e) if already_exists(&e) => continue,
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

// a run's seed, as typed, or drawn whole from the system
pub type RunSeed = streams::Seed<GameRng>;

// the given seed, else one drawn from the system
#[inline]
pub fn seed_or_random(seed: Option<&RunSeed>) -> error::Returns<RunSeed> {
    Ok(RunSeed::or_random(seed)?)
}

#[inline]
pub fn run_stamp() -> String {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = (d.as_secs() << 16) | (u64::from(d.subsec_nanos()) * 65536 / 1000000000);
    format!("{ticks:012x}")
}

#[inline]
fn numbered_output_path(desired: &str, n: u32) -> String {
    if n == 0 {
        return desired.to_owned();
    }
    let dot = desired.rfind('.').unwrap_or(desired.len());
    let (stem, ext) = (&desired[..dot], &desired[dot..]);
    format!("{stem}_{n}{ext}")
}

// desired, or the first free numbered name beside it, made empty and kept as a
// run's log: written in place a row at a time as the run goes, not whole
// (whole_file), so that what a long run found is there as it goes, kept on
// purpose
#[inline]
pub fn claim_output_path(desired: &str) -> std::io::Result<String> {
    for n in 0u32.. {
        let path = numbered_output_path(desired, n);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => {
                if n != 0 {
                    writeln!(
                        boxed_stdout_or_stderr(),
                        "warning: {} already exists; writing {} instead",
                        error::ShellWord(desired),
                        error::ShellWord(&path)
                    )?;
                }
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    unreachable!()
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

// support "-" to mean stdin.
#[inline]
pub fn make_reader(filename: &str) -> Result<Box<dyn std::io::Read>, std::io::Error> {
    Ok(if filename == "-" {
        Box::new(std::io::stdin())
    } else {
        Box::new(std::fs::File::open(filename)?)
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
    crate::return_error!(format!(
        "{} has tiles past this game's {alphabet_len}",
        error::ShellWord(kwg_path),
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
    // the graph these rules generate on, made of it if it is of another kind
    movegen::into_graph_for_rules(game_config, kwg)
}

#[inline]
pub fn read_klv(
    game_config: &game_config::GameConfig,
    path: &str,
) -> error::Returns<klv::Klv<kwg::Node24>> {
    let klv = if path == "-" {
        klv::Klv::<kwg::Node24>::empty()?
    } else {
        klv::kbwg_from_bytes_alloc(whole_file::read_whole(path)?)?
    };
    game_config.check_klv(&klv)?;
    Ok(klv)
}

// whether the lexicon holds the word; a jumbled lexicon holds alphagrams.
#[inline]
pub fn lexicon_holds<N: kwg::Node>(kwg: &kwg::Kwg<N>, jumbled: bool, word: &mut [u8]) -> bool {
    if jumbled {
        word.sort_unstable();
    }
    let mut p = 0;
    for &tile in word.iter() {
        p = kwg.seek(p, tile);
        if p <= 0 {
            return false;
        }
    }
    kwg.0[(p).cast_unsigned() as usize].accepts()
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

pub struct CompareMoveGenerator<const LEAN: bool> {
    pub general: movegen::KurniaMoveGenerator,
    pub inline_15: Option<movegen::InlineGenerator<225>>,
    pub inline_21: Option<movegen::InlineGenerator<441>>,
}

impl<const LEAN: bool> CompareMoveGenerator<LEAN> {
    pub fn new(game_config: &game_config::GameConfig) -> Self {
        Self {
            general: movegen::KurniaMoveGenerator::new(game_config),
            inline_15: (!LEAN)
                .then(|| movegen::InlineGenerator::try_new(game_config).ok())
                .flatten(),
            inline_21: (!LEAN)
                .then(|| movegen::InlineGenerator::try_new(game_config).ok())
                .flatten(),
        }
    }

    #[inline]
    pub fn best<N: kwg::Node, L: kwg::Node>(
        &mut self,
        params: &movegen::GenMovesParams<'_, N, L>,
    ) -> error::Returns<&movegen::Play> {
        let plays = if LEAN {
            self.general.gen_moves_unfiltered_lean(params)?;
            &self.general.plays
        } else if let Some(g) = &mut self.inline_15 {
            g.gen_moves_unfiltered(params)?;
            &g.plays
        } else if let Some(g) = &mut self.inline_21 {
            g.gen_moves_unfiltered(params)?;
            &g.plays
        } else {
            self.general.gen_moves_unfiltered(params)?;
            &self.general.plays
        };
        Ok(&plays[0].play)
    }

    #[inline]
    pub fn best_for_two<N: kwg::Node, L: kwg::Node>(
        &mut self,
        params: &movegen::GenMovesParams<'_, N, L>,
        tables: klv::LeavePair<'_, L>,
        pair: &mut movegen::PairedHasty,
    ) -> error::Returns<[movegen::Play; 2]> {
        if let Some(g) = &mut self.inline_15 {
            g.gen_best_moves_for_two_leaves(params, tables, pair, false)
        } else if let Some(g) = &mut self.inline_21 {
            g.gen_best_moves_for_two_leaves(params, tables, pair, false)
        } else {
            self.general
                .gen_best_moves_for_two_leaves(params, tables, pair, LEAN)
        }
    }
}

#[inline(always)]
pub fn compare_hasty_params<'a, N: kwg::Node, L: kwg::Node>(
    board_snapshot: &'a movegen::BoardSnapshot<'a, N, L>,
    player: &'a game_state::GamePlayer,
) -> movegen::GenMovesParams<'a, N, L> {
    movegen::GenMovesParams {
        board_snapshot,
        rack: &player.rack,
        max_gen: 1,
        num_exchanges_by_this_player: player.num_exchanges,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bites, build};
    use rand::prelude::*;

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
        for (game_config, lean) in [
            (&game_config, false),
            (&game_config, true),
            (&game_config::make_super_english_game_config(), false),
        ] {
            let graphs = crate::movegen::Vocab::new(
                game_config,
                &kwg,
                if lean {
                    crate::movegen::Tables::RackLengths
                } else {
                    crate::movegen::Tables::Anagrams
                },
            )
            .unwrap();
            let mut bulk = BulkGenerator::new(game_config, lean);
            let inline = [bulk.inline_15.is_some(), bulk.inline_21.is_some()];
            let squares = game_config.board_layout().dim().rows == 15;
            assert_eq!(inline, [!lean && squares, !lean && !squares]);
            let mut general = movegen::KurniaMoveGenerator::new(game_config);
            let mut turns = 0;
            for seed in 0..3u64 {
                let mut rng = GameRng::seed_from_u64(seed);
                let mut game_state = game_state::GameState::new(game_config);
                game_state.reset_and_draw_tiles(game_config, &mut rng);
                let mut final_scores = vec![0; 2];
                loop {
                    let board_snapshot = movegen::BoardSnapshot::new(
                        &game_state.board_tiles,
                        game_config,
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
                    game_state.play(game_config, &mut rng, &play).unwrap();
                    match game_state
                        .check_game_ended(game_config, &mut final_scores)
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

    fn write_whole_dir(name: &str) -> String {
        let dir = format!(
            "{}/target/write_whole-{}-{name}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_whole_steps_past_an_empty_target() {
        let dir = write_whole_dir("empty");
        let path = format!("{dir}/out");
        std::fs::write(&path, b"").unwrap();
        let got = write_whole(&path, b"abc").unwrap();
        assert_eq!(got, format!("{dir}/out_1"));
        assert_eq!(std::fs::read(&got).unwrap(), b"abc");
        assert_eq!(std::fs::read(&path).unwrap(), b"");
        std::fs::remove_file(&got).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // a file of another name beside the target, a stale part of an older
    // writer's, is left alone, and the target is written
    #[test]
    fn write_whole_leaves_a_stale_part_alone() {
        let dir = write_whole_dir("stale");
        let path = format!("{dir}/out");
        let part = format!("{path}.part");
        std::fs::write(&part, b"old").unwrap();
        let got = write_whole(&path, b"abc").unwrap();
        assert_eq!(got, path);
        assert_eq!(std::fs::read(&got).unwrap(), b"abc");
        assert_eq!(std::fs::read(&part).unwrap(), b"old");
        std::fs::remove_file(&got).unwrap();
        std::fs::remove_file(&part).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn write_whole_leaves_only_the_whole_target() {
        let dir = write_whole_dir("whole");
        let path = format!("{dir}/out");
        assert_eq!(write_whole(&path, b"abc").unwrap(), path);
        assert_eq!(std::fs::read(&path).unwrap(), b"abc");
        let names = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(names, 1);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn write_whole_steps_past_each_target_there() {
        let dir = write_whole_dir("claimed");
        let path = format!("{dir}/out.bin");
        let taken = format!("{dir}/out_1.bin");
        std::fs::write(&path, b"").unwrap();
        std::fs::write(&taken, b"old").unwrap();
        let got = write_whole(&path, b"abc").unwrap();
        assert_eq!(got, format!("{dir}/out_2.bin"));
        assert_eq!(std::fs::read(&got).unwrap(), b"abc");
        assert_eq!(std::fs::read(&path).unwrap(), b"");
        assert_eq!(std::fs::read(&taken).unwrap(), b"old");
        std::fs::remove_file(&got).unwrap();
        std::fs::remove_file(&taken).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
