// Copyright (C) 2020-2027 Andy Kurnia.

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
    graph_of(
        game_config,
        path,
        read_to_end(&mut make_reader(path)?)?,
        kbwg,
    )
}

// a word graph's bytes, read from path, as the graph the rules generate on
pub fn graph_of(
    game_config: &game_config::GameConfig,
    path: &str,
    bytes: Vec<u8>,
    kbwg: bool,
) -> error::Returns<kwg::Kwg<kwg::Node24>> {
    let kwg = kwg::kbwg_from_bytes_alloc(bytes, kbwg)?;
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

// the games of a run that never ended, which it leaves out and goes on
pub struct Endless(std::sync::atomic::AtomicU64);

impl Endless {
    pub fn none() -> Self {
        Self(std::sync::atomic::AtomicU64::new(0))
    }

    // what was played of the game, or none, said and counted, if it never ends
    #[inline(always)]
    pub fn unless<T>(
        &self,
        what: &str,
        number: u64,
        played: error::Returns<T>,
    ) -> error::Returns<Option<T>> {
        match played {
            Ok(played) => Ok(Some(played)),
            Err(e) => self.count(what, number, e).map(|()| None),
        }
    }

    #[cold]
    fn count(&self, what: &str, number: u64, e: error::BoxAnyError) -> error::Returns<()> {
        if !e.is::<game_state::NeverEnds>() {
            return Err(e);
        }
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        writeln!(boxed_stdout_or_stderr(), "{what} {number} left out: {e}").ok();
        Ok(())
    }

    // how many were left out, if any
    pub fn report(&self, one: &str, many: &str) -> std::io::Result<()> {
        match self.0.load(std::sync::atomic::Ordering::Relaxed) {
            0 => Ok(()),
            n => writeln!(
                boxed_stdout_or_stderr(),
                "{n} {} left out, with a game that never ended",
                crate::text::plural(&n, one, many)
            ),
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
