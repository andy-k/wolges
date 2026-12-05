// Copyright (C) 2020-2026 Andy Kurnia.

use rand::prelude::*;
use std::fmt::Write;
use std::io::Write as _;
use std::str::FromStr;
use wolges::glance::{Glance, board_after, glance_at, premium_reaches, reach_into};
use wolges::infer::{
    BoardPhase, Carried, Held, InferSheet, LnBinom, MoveTiles, SpellPool, SpellTables,
    WeighScratch, bag_size, build_sheet_spell_once, each_tally_of_size, equity_fuzz,
    fuzz_ln_weight, infer_sheet_for, move_tiles_and_value, weigh_by_fuzz, weigh_racks,
};
use wolges::simmer::CopyState;
use wolges::{
    alphabet, bites, board_layout, build, census, display, equity, error, fash, game_config,
    game_state, klv, kwg, move_filter, move_picker, movegen, play_scorer, prob, racks, stats, text,
    win_pct,
};

mod game_args;
mod run_line;
use run_line::{note_input, read_input, run_line};

static BASE62: &[u8; 62] = b"\
0123456789\
ABCDEFGHIJKLMNOPQRSTUVWXYZ\
abcdefghijklmnopqrstuvwxyz\
";

// the generator the tasks draw with. another can take its place if it
// implements Streams and CopyState.
type GameRng = rand_xoshiro::Xoshiro256PlusPlus;

// numbered streams of one seed: what a run's kth game draws depends on the seed
// and k alone, whichever thread plays it.
trait Streams: SeedableRng {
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

static USED_STDOUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// support "-" to mean stdout.
#[inline]
fn use_writer(filename: &str) {
    if filename == "-" {
        USED_STDOUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn make_writer(filename: &str) -> Result<Box<dyn std::io::Write>, std::io::Error> {
    use_writer(filename);
    Ok(if filename == "-" {
        Box::new(std::io::stdout())
    } else {
        Box::new(std::fs::File::create(filename)?)
    })
}

#[inline]
fn census_snapshot_name(path: &str) -> Option<(String, usize)> {
    let name = std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    name.strip_prefix("census-gen-")
        .and_then(|r| r.strip_suffix(".klv2"))
        .and_then(|r| r.split_once('-'))
        .filter(|(rid, _)| u64::from_str_radix(rid, 16).is_ok())
        .and_then(|(rid, gg)| Some((rid.to_owned(), gg.parse::<usize>().ok()?)))
}

#[inline]
fn continued_seed(seed: Option<u64>, state_seed: u64) -> u64 {
    seed.unwrap_or(state_seed)
}

#[inline]
fn part_path(path: &str) -> String {
    format!("{path}.part")
}

#[inline]
fn write_whole_new(path: &str, bytes: &[u8]) -> std::io::Result<()> {
    let part = part_path(path);
    {
        // closed at the end of this block, before the link
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    if let Err(e) = std::fs::hard_link(&part, path) {
        std::fs::remove_file(&part)?;
        return Err(e);
    }
    std::fs::remove_file(&part)?;
    let parent = match std::path::Path::new(path).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => std::path::Path::new("."),
    };
    if let Ok(dir) = std::fs::File::open(parent) {
        dir.sync_all()?;
    }
    Ok(())
}

// "-" is stdout; else desired, or the first free numbered name beside it
#[inline]
fn write_whole(desired: &str, bytes: &[u8]) -> error::Returns<String> {
    if desired == "-" {
        make_writer(desired)?.write_all(bytes)?;
        return Ok(desired.to_owned());
    }
    write_whole_claimed(desired, bytes)
}

#[inline]
fn write_whole_claimed(desired: &str, bytes: &[u8]) -> error::Returns<String> {
    for n in 0u32.. {
        let path = numbered_output_path(desired, n);
        match write_whole_new(&path, bytes) {
            Ok(()) => {
                if n != 0 {
                    writeln!(
                        boxed_stdout_or_stderr(),
                        "warning: {desired} already exists; writing {path} instead"
                    )?;
                }
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    unreachable!()
}

// the given seed, else one drawn from the system
#[inline]
fn seed_or_random(seed: Option<u64>) -> error::Returns<u64> {
    Ok(match seed {
        Some(seed) => seed,
        None => GameRng::try_from_rng(&mut rand::rngs::SysRng)?.next_u64(),
    })
}

#[inline]
fn run_stamp() -> String {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = (d.as_secs() << 16) | (u64::from(d.subsec_nanos()) * 65536 / 1_000_000_000);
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

#[inline]
fn claim_output_path(desired: &str) -> std::io::Result<String> {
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
                        "warning: {desired} already exists; writing {path} instead"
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
fn boxed_stdout_or_stderr() -> Box<dyn std::io::Write> {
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
fn make_reader(filename: &str) -> Result<Box<dyn std::io::Read>, std::io::Error> {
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
fn read_kwg(
    game_config: &game_config::GameConfig,
    path: &str,
    kbwg: bool,
) -> error::Returns<kwg::Kwg<kwg::Node24>> {
    let kwg = kwg::kbwg_from_bytes_alloc(read_to_end(&mut make_reader(path)?)?, kbwg)?;
    refuse_a_wider_graph(&kwg, game_config, path)?;
    Ok(kwg)
}

#[inline]
fn read_klv(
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

type KlvPair = (
    std::sync::Arc<klv::Klv<kwg::Node24>>,
    std::sync::Arc<klv::Klv<kwg::Node24>>,
);

#[inline]
fn read_klv_pair(
    game_config: &game_config::GameConfig,
    path0: &str,
    path1: &str,
) -> error::Returns<KlvPair> {
    let klv0 = std::sync::Arc::new(read_klv(game_config, path0)?);
    let klv1 = if path1 == path0 {
        std::sync::Arc::clone(&klv0)
    } else {
        std::sync::Arc::new(read_klv(game_config, path1)?)
    };
    Ok((klv0, klv1))
}

// as read_klv_pair, and with a rack table (a file of RackTable's) for each
// seat that names one, racks0 seat 0's and racks1 seat 1's. Seats that read
// the same leaves with the same table (or none) share them, as read_klv_pair
// shares leaves
#[inline]
fn read_klv_pair_with_racks(
    game_config: &game_config::GameConfig,
    path0: &str,
    path1: &str,
    racks0: Option<&str>,
    racks1: Option<&str>,
) -> error::Returns<KlvPair> {
    if racks0.is_none() && racks1.is_none() {
        return read_klv_pair(game_config, path0, path1);
    }
    let klv0 = std::sync::Arc::new(read_klv_with_racks(game_config, path0, racks0)?);
    let klv1 = if path1 == path0 && racks1 == racks0 {
        std::sync::Arc::clone(&klv0)
    } else {
        std::sync::Arc::new(read_klv_with_racks(game_config, path1, racks1)?)
    };
    Ok((klv0, klv1))
}

#[inline]
fn read_klv_with_racks(
    game_config: &game_config::GameConfig,
    path: &str,
    racks: Option<&str>,
) -> error::Returns<klv::Klv<kwg::Node24>> {
    let klv = read_klv(game_config, path)?;
    Ok(match racks {
        None => klv,
        Some(racks) => klv.with_racks(racks::RackTable::from_bytes_alloc(
            game_config,
            read_input(racks)?,
        )?),
    })
}

#[derive(clap::Args)]
struct SelfPlay {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(default_value = "-", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(default_value_t = 1_000_000)]
    games: u64,
    #[arg(
        default_value_t = 0,
        help = "keep playing until every rack has this many samples (summarizing tasks only)"
    )]
    min_samples: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        value_name = "SUMMARY",
        help = "start from this summary's samples, which count toward min_samples and are written out with the new ones; give the run a seed of its own (summarizing tasks only)"
    )]
    resume: Option<String>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: both seats', each but where --racks0 or --racks1 names its own"
    )]
    racks: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: seat 0's (player 1's)"
    )]
    racks0: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: seat 1's (player 2's)"
    )]
    racks1: Option<String>,
    #[arg(long, help = "print no progress")]
    quiet: bool,
    #[arg(
        long,
        help = "write no games-log-... file, a line a game; the progress lines still count the games"
    )]
    no_games_log: bool,
}

#[derive(clap::Args)]
struct Gilles {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(default_value = "-", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(default_value_t = 1_000_000)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "after the games, value the racks still short of this many samples on further games' snapshots until none is"
    )]
    min_samples: u64,
    #[arg(
        long,
        value_name = "SUMMARY",
        help = "start from this summary's samples, which count toward --min-samples and are written out with the new ones; give the run a seed of its own"
    )]
    resume: Option<String>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: both seats', each but where --racks0 or --racks1 names its own"
    )]
    racks: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: seat 0's (player 1's)"
    )]
    racks0: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "the rack table the seats' leaves make (leave racks), read for each full rack in place of walking the leaves: seat 1's (player 2's)"
    )]
    racks1: Option<String>,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Census {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(default_value = "-", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(
        default_value = "500",
        help = "boards per generation, such as 3x256,2048"
    )]
    boards: String,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        value_name = "SNAPSHOT",
        help = "continue from this census-gen-<stamp>-<generation>.klv2"
    )]
    resume: Option<String>,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "keep the last generation sampling boards until every full rack the tiles can deal is valued on N boards"
    )]
    min_boards: u64,
    #[arg(
        long,
        help = "also write where the census stands after its generations as census-state-<stamp>.bin, which --continue reads"
    )]
    keep_state: bool,
    #[arg(
        long = "continue",
        value_name = "STATE",
        conflicts_with = "resume",
        help = "run the generations given after those of the census that wrote this census-state-<stamp>.bin, with its leaves and its seed unless one is given, as if they had ended its own: continuing 3x256,2048 with 2x100 runs what 3x256,2048,2x100 runs"
    )]
    continue_state: Option<String>,
    #[arg(
        long,
        help = "also write the full-length leaves (what dynamic leaves read)"
    )]
    full: bool,
    #[arg(
        long,
        help = "weight racks by draws after setting aside the kept leave"
    )]
    completion_weights: bool,
    #[arg(
        long,
        help = "subtract each board's fresh-rack mean before averaging leaves"
    )]
    per_board_centering: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Racks {
    #[arg(help = "the leaves")]
    klv: String,
    #[arg(help = "the file to write, about 1.6 GB for an English bag of 100 and racks of 7")]
    out: String,
}

#[derive(clap::Args)]
struct Compare {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "player 1's leaves (- for none)")]
    klv0: String,
    #[arg(default_value = "-", help = "player 2's leaves (- for none)")]
    klv1: String,
    #[arg(default_value_t = 10_000)]
    pairs: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(
        long,
        value_name = "FILE",
        help = "read a full rack's leaves and subracks' order from this file the racks task wrote from the seats' leaves: both seats'"
    )]
    racks: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "read a full rack's leaves and subracks' order from this file the racks task wrote from the seats' leaves: seat 0's (player 1's)"
    )]
    racks0: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "read a full rack's leaves and subracks' order from this file the racks task wrote from the seats' leaves: seat 1's (player 2's)"
    )]
    racks1: Option<String>,
    #[arg(
        long,
        value_enum,
        default_value_t = SeatPicker::Hasty,
        help = "how seat p0 picks its moves"
    )]
    p0_picker: SeatPicker,
    #[arg(
        long,
        value_enum,
        default_value_t = SeatPicker::Hasty,
        help = "how seat p1 picks its moves"
    )]
    p1_picker: SeatPicker,
    #[arg(
        long,
        value_name = "TABLE",
        help = "seat p0 reads unfinished games' win chances from this win% table"
    )]
    p0_win_pct: Option<String>,
    #[arg(
        long,
        value_name = "TABLE",
        help = "seat p1 reads unfinished games' win chances from this win% table"
    )]
    p1_win_pct: Option<String>,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_NUM_SIM_PLIES as u8,
        help = "the moves seat p0's simmer plays out after each candidate"
    )]
    p0_plies: u8,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_NUM_SIM_PLIES as u8,
        help = "the moves seat p1's simmer plays out after each candidate"
    )]
    p1_plies: u8,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS,
        help = "the rollouts seat p0's simmer makes for each move it picks"
    )]
    p0_iters: u64,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS,
        help = "the rollouts seat p1's simmer makes for each move it picks"
    )]
    p1_iters: u64,
    #[arg(
        long,
        help = "the time seat p0's simmer may take for each move it picks, in ms"
    )]
    p0_time_ms: Option<std::num::NonZeroU64>,
    #[arg(
        long,
        help = "the time seat p1's simmer may take for each move it picks, in ms"
    )]
    p1_time_ms: Option<std::num::NonZeroU64>,
    #[arg(
        long,
        help = "seat p0's simmer infers with the fuzz fitted for the bag the opponent's move was made from"
    )]
    p0_fuzz_by_bag: bool,
    #[arg(
        long,
        help = "seat p1's simmer infers with the fuzz fitted for the bag the opponent's move was made from"
    )]
    p1_fuzz_by_bag: bool,
    #[arg(
        long,
        help = "seat p0's simmer values its rollouts' leaves by drawing from the tiles unseen at its decision (needs a --full table)"
    )]
    p0_rollout_pool: bool,
    #[arg(
        long,
        help = "seat p1's simmer values its rollouts' leaves by drawing from the tiles unseen at its decision (needs a --full table)"
    )]
    p1_rollout_pool: bool,
    #[arg(
        long,
        help = "seat p0 values each move that empties the bag over every draw, less the opponent's best out play then"
    )]
    p0_preempty: bool,
    #[arg(
        long,
        help = "seat p1 values each move that empties the bag over every draw, less the opponent's best out play then"
    )]
    p1_preempty: bool,
    #[arg(
        long,
        help = "use the pre-empty pick for seat p0's final simmer pick too"
    )]
    p0_preempty_final: bool,
    #[arg(
        long,
        help = "use the pre-empty pick for seat p1's final simmer pick too"
    )]
    p1_preempty_final: bool,
    #[arg(
        long,
        value_name = "POINTS",
        help = "seat p0, when deft, takes among its moves within POINTS of its best the one leaving the fewest bingo lanes [default: 1]"
    )]
    p0_window: Option<f64>,
    #[arg(
        long,
        value_name = "POINTS",
        help = "seat p1, when deft, takes among its moves within POINTS of its best the one leaving the fewest bingo lanes [default: 1]"
    )]
    p1_window: Option<f64>,
    #[arg(
        long,
        value_name = "FILE",
        help = "seat p0 adds to each of its moves' equity the positional term of this values file"
    )]
    p0_positional: Option<String>,
    #[arg(
        long,
        value_name = "FILE",
        help = "seat p1 adds to each of its moves' equity the positional term of this values file"
    )]
    p1_positional: Option<String>,
    #[arg(
        long,
        value_enum,
        value_name = "PICKER",
        help = "seat p0 picks its moves as this picker would once the bag is empty [default: as its own]"
    )]
    p0_endgame: Option<EndPicker>,
    #[arg(
        long,
        value_enum,
        value_name = "PICKER",
        help = "seat p1 picks its moves as this picker would once the bag is empty [default: as its own]"
    )]
    p1_endgame: Option<EndPicker>,
    #[arg(long, default_value = "1", help = "rollout threads a seat")]
    sim_threads: std::num::NonZeroUsize,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct SimStudyCheck {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    klv: String,
    #[arg(default_value_t = 64)]
    iters: u64,
    #[arg(default_value_t = 1)]
    seed: u64,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct HarvestBoards {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    leave: String,
    #[arg(help = "the fen file to write")]
    out: String,
    #[arg(default_value_t = 100)]
    games: u64,
    #[arg(default_value_t = 1)]
    seed: u64,
    #[arg(
        default_value_t = 0,
        help = "also write every kth ply's board (0: each finished board only)"
    )]
    stride: u32,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(
        long,
        value_name = "FILE",
        help = "read a full rack's leaves and subracks' order from this file the racks task wrote from the leaves"
    )]
    racks: Option<String>,
    #[arg(
        long,
        help = "write no fens, only one line: the boards, games, plies (all, then game by game), and the FNV-1a 64 of the fens"
    )]
    digest: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct CensusBoard {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(help = "the board, as a fen")]
    board: String,
    #[arg(required = true, help = "the racks, such as AEINRST")]
    racks: Vec<String>,
}

#[derive(clap::Args)]
struct Infer {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(help = "the board before the move, as a fen")]
    board: String,
    #[arg(
        help = "the move: \"8H QI\" (across from row 8, column H) or \"H8 Q.I\" (down), with . for a tile already on the board and lowercase for a blank; \"exch 3\"; or \"pass\""
    )]
    play: String,
    #[arg(
        long,
        help = "the rack of the player who watched the move, such as AEINRST: none of its tiles is the mover's"
    )]
    rack: Option<String>,
    #[arg(
        long,
        help = "how many points of equity below its best play make a rack e (2.718) times less likely to have made the move; 0 keeps only the racks closest to their best"
    )]
    fuzz: f64,
    #[arg(long, default_value_t = 20, help = "how many racks to list")]
    racks: usize,
}

#[derive(clap::Args)]
struct InferFit {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    klv: String,
    #[arg(default_value_t = 100)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        value_enum,
        default_value_t = SeatPicker::Simmer,
        help = "how the mover picks its moves"
    )]
    mover: SeatPicker,
    #[arg(long, default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS, help = "rollouts a move")]
    iters: u64,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Dynaleaves {
    #[arg(help = "a --full leave table")]
    klv: String,
    #[arg(help = "the rack, such as AEINRST")]
    rack: String,
    #[arg(help = "the board, as a fen")]
    board: String,
}

#[derive(clap::Args)]
struct BoardStats {
    #[arg(help = "the fen file (- for stdin)")]
    boards: String,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Openness {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(help = "the fen file, one board a line")]
    boards: String,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct OpennessMoves {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    klv: String,
    #[arg(default_value_t = 50)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(
        long,
        default_value_t = move_picker::DEFAULT_DEFT_WINDOW as f64 / equity::SCALE as f64,
        help = "how many points of equity below the best a candidate may be"
    )]
    window: f64,
    #[arg(long, default_value_t = 5, help = "how many candidates a move at most")]
    candidates: usize,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Position {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(help = "the board, as a fen")]
    board: String,
    #[arg(help = "the rack of the player to move, such as AEINRST")]
    rack: Option<String>,
    #[arg(long, default_value_t = 10, help = "how many moves to list")]
    moves: usize,
    #[arg(
        long,
        value_name = "FILE",
        help = "write the board's dynamic leaves, from the tiles not on it, to FILE as a klv2 (needs a --full table)"
    )]
    dynamic: Option<String>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
}

#[derive(clap::Args)]
struct SimChunkCheck {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    klv: String,
    #[arg(default_value_t = 128)]
    iters: u64,
    #[arg(default_value_t = 1)]
    seed: u64,
    #[arg(default_value_t = 8)]
    trials: u32,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct SimRecall {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    klv: String,
    #[arg(long, default_value_t = 100, help = "how many positions to decide")]
    positions: u64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS, help = "the decision's iterations")]
    iters: u64,
    #[arg(long, default_value_t = move_picker::SIMMER_FIELD.max_gen, help = "the decision's tile plays")]
    field: usize,
    #[arg(long, default_value_t = 10 * move_picker::DEFAULT_NUM_SIM_ITERS, help = "the reference's iterations")]
    reference_iters: u64,
    #[arg(long, default_value_t = 4 * move_picker::SIMMER_FIELD.max_gen, help = "the reference's tile plays")]
    reference_field: usize,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
}

#[derive(clap::Args)]
struct SimMutateCheck {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    klv: String,
    #[arg(default_value_t = 96)]
    iters: u64,
    #[arg(default_value_t = 1)]
    seed: u64,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct SimFieldCheck {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    klv: String,
    #[arg(default_value_t = 1)]
    seed: u64,
    #[arg(default_value_t = 12)]
    turns: u32,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
}

#[derive(clap::Args)]
struct Winpct {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    leave: String,
    #[arg(help = "the raw sparse csv to write (- for stdout)")]
    out: String,
    #[arg(default_value_t = 1_000_000)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct WinpctEval {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves both players use (- for none)")]
    leave: String,
    #[arg(help = "the win% table to score")]
    table: String,
    #[arg(default_value_t = 1_000_000)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted; use a held-out seed")]
    seed: Option<u64>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct InOut {
    input: String,
    output: String,
}

#[derive(clap::Args)]
struct CompareCombine {
    #[arg(help = "compare reports, one after another (- for stdin)")]
    input: String,
}

#[derive(clap::Args)]
struct SummaryInOut {
    input: String,
    output: String,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Generate {
    summary: String,
    leaves: String,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Playability {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(default_value = "-", help = "the leaves (- for none)")]
    leave: String,
    #[arg(default_value_t = 1_000_000)]
    games: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(long, help = "generate with the lean arm")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Study {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(help = "the leaves (- for none)")]
    leave: String,
    #[arg(help = "a playability file with its losses, of a run of its own seed")]
    playability: String,
    #[arg(help = "the lists' sizes in words, comma-separated")]
    sizes: String,
    #[arg(default_value_t = 1_000)]
    pairs: u64,
    #[arg(help = "prints the one it picks if omitted")]
    seed: Option<u64>,
    #[arg(long, help = "print no progress")]
    quiet: bool,
}

#[derive(clap::Subcommand)]
enum Task {
    #[command(about = "autoplay games, logging to a pair of csv")]
    Autoplay(SelfPlay),
    #[command(about = "autoplay and also save the summary")]
    AutoplaySummarize(SelfPlay),
    #[command(about = "autoplay through bag exhaustion and save only the summary")]
    AutoplaySummarizeOnly(SelfPlay),
    #[command(about = "GillesB board sampling, summarized as autoplay-summarize does")]
    Gilles(Gilles),
    #[command(about = "census leave generation")]
    Census(Census),
    #[command(about = "play game pairs between two seats, each with its own leaves and picker")]
    Compare(Compare),
    #[command(
        about = "write every full rack's leaves and subracks' order from these leaves, which compare and harvest-boards read with --racks"
    )]
    Racks(Racks),
    #[command(about = "combine compare reports by summing their games")]
    CompareCombine(CompareCombine),
    #[command(about = "check that a resumed decision matches the same decision run in one call")]
    SimStudyCheck(SimStudyCheck),
    #[command(about = "play games and write their boards as fen, one per line")]
    HarvestBoards(HarvestBoards),
    #[command(
        about = "census one board given as fen: the best equity each listed rack could get on it; no sampling, no coverage, no mover's rack"
    )]
    CensusBoard(CensusBoard),
    #[command(
        about = "the racks the player who made one move could have held, each weighed by its chance to be dealt and by the equity the move gives up for it"
    )]
    Infer(Infer),
    #[command(
        about = "play games and find the fuzz of infer under which the movers' true racks were likeliest"
    )]
    InferFit(InferFit),
    #[command(
        about = "what the pool reweight does to one rack on one board: the static and dynamic value of every kept subrack"
    )]
    Dynaleaves(Dynaleaves),
    #[command(
        about = "shape of the boards in a fen file: tiles, words, mean word length, perimeter per tile, radius of gyration, holes"
    )]
    BoardStats(BoardStats),
    #[command(
        about = "how open each board in a fen file is: what a rack dealt from its unseen pool makes on it at best, exactly, beside what the board shows at a glance, and how well each glance predicts it"
    )]
    Openness(Openness),
    #[command(
        about = "play hasty games and weigh, at every move, the candidates near its best by how open each leaves the board for the opponent, exactly, and how well each glance at the board orders them"
    )]
    OpennessMoves(OpennessMoves),
    #[command(
        about = "play hasty games, play each of deft's moves out by hasty at every turn with tiles in the bag, and fit the positional term's values to how each did against its equity"
    )]
    PositionalFit {
        #[arg(help = "the word graph (- for stdin)")]
        kwg: String,
        #[arg(help = "the leaves both players use (- for none)")]
        klv: String,
        #[arg(help = "the values file to write")]
        out: String,
        #[arg(help = "games a seed")]
        games: u64,
        #[arg(help = "the first seed; prints the one it picks if omitted")]
        seed: Option<u64>,
        #[arg(
            long,
            help = "the seeds, the first and those after it, each also fitted alone for the weights' errors"
        )]
        seeds: std::num::NonZeroU64,
        #[arg(long, help = "print no progress")]
        quiet: bool,
    },
    #[command(
        about = "one board given as fen: the board, the tiles not on it, its words and its shape; with a rack, the rack's moves and dynamic leaves"
    )]
    Position(Position),
    #[command(
        about = "check that cutting one decision into randomly sized chunks of resume calls gives the same leaderboard as running it in one call"
    )]
    SimChunkCheck(SimChunkCheck),
    #[command(
        about = "on the positions of hasty games, sim each with a bigger field and budget as the reference: how often its best was not among the decision's candidates, and how often it was but lost, with the reference best's static rank"
    )]
    SimRecall(SimRecall),
    #[command(
        about = "check that a candidate retired by hand or by the pruner keeps its statistics through a readmit"
    )]
    SimMutateCheck(SimMutateCheck),
    #[command(
        about = "check that the simmer's field still holds a move that places no tiles once the board has filled and static equity has buried the exchanges"
    )]
    SimFieldCheck(SimFieldCheck),
    #[command(about = "record an empirical win% table from Hasty self-play")]
    Winpct(Winpct),
    #[command(about = "score a win% table and the simmer's sigmoid by Brier (lower is better)")]
    WinpctEval(WinpctEval),
    #[command(about = "combine winpct raw tables by summing their histograms")]
    WinpctCombine(InOut),
    #[command(about = "summarize a log")]
    Summarize(SummaryInOut),
    #[command(about = "combine summaries into one and recompute totals")]
    Resummarize(SummaryInOut),
    #[command(about = "resummarize, sorted by length first")]
    ResummarizePlayability(SummaryInOut),
    #[command(about = "resummarize, sorted by playability first")]
    ResummarizePlayabilityAll(SummaryInOut),
    #[command(about = "generate leaves up to rack_size - 1")]
    Generate(Generate),
    #[command(about = "generate leaves up to rack_size")]
    GenerateFull(Generate),
    #[command(about = "autoplay and record prorated found best words and their losses")]
    Playability(Playability),
    #[command(about = "play bots knowing a study list, by count or by loss, against the lexicon")]
    Study(Study),
}

impl Task {
    // the tasks that play two seats against each other
    #[inline]
    fn needs_two_players(&self) -> bool {
        matches!(
            self,
            Task::Compare(_) | Task::Winpct(_) | Task::WinpctEval(_)
        )
    }
}

// leave = listing extrapolated accumulated values empirically
#[derive(clap::Parser)]
#[command(
    about = "leave = listing extrapolated accumulated values empirically",
    version = wolges::VERSION,
    after_help = "input/output files can be \"-\" (not advisable for binary files).
for autoplay only the kwg can come from \"-\".
when low disk space, note that in bash:
  leave autoplay ... 1000
  leave summarize log1 summary1.csv
  leave autoplay ... 1000
  leave summarize log2 summary2.csv
  leave resummarize <( cat summary1.csv summary2.csv ) summary.csv
  leave generate summary.csv leaves.csv
    is the same as
  leave autoplay ... 1000
  leave summarize log1 summary1.csv
  leave autoplay ... 1000
  leave summarize log2 summary2.csv
  leave generate <( cat summary1.csv summary2.csv ) leaves.csv
    which is the same as
  leave autoplay ... 1000
  leave autoplay ... 1000
  leave summarize <( cat log1 log2 ) summary.csv
  leave generate summary.csv leaves.csv
    but it becomes possible to remove log1 to free up disk space for log2.
    using resummarize also allows removing summary1.csv earlier."
)]
struct Cli {
    #[command(flatten)]
    digest: run_line::DigestArgs,
    #[arg(long, help = "the word graph is a kbwg")]
    kbwg: bool,
    #[arg(long, help = "worker threads [default: every core]")]
    threads: Option<std::num::NonZeroUsize>,
    #[command(subcommand)]
    task: Task,
    #[command(flatten)]
    game: game_args::GameArgs,
}

#[inline]
fn run(
    task: Task,
    game_config: game_config::GameConfig,
    threads: usize,
    kbwg: bool,
) -> error::Returns<()> {
    match task {
        Task::Autoplay(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                a.racks0.as_deref().or(a.racks.as_deref()),
                a.racks1.as_deref().or(a.racks.as_deref()),
            )?;
            generate_autoplay_logs::<true, false, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::AutoplaySummarize(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                a.racks0.as_deref().or(a.racks.as_deref()),
                a.racks1.as_deref().or(a.racks.as_deref()),
            )?;
            generate_autoplay_logs::<true, true, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::AutoplaySummarizeOnly(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                a.racks0.as_deref().or(a.racks.as_deref()),
                a.racks1.as_deref().or(a.racks.as_deref()),
            )?;
            generate_autoplay_logs::<false, true, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::Gilles(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                a.racks0.as_deref().or(a.racks.as_deref()),
                a.racks1.as_deref().or(a.racks.as_deref()),
            )?;
            generate_gilles_summary(
                game_config,
                kwg,
                klv0,
                klv1,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                },
                a.min_samples,
                a.resume,
            )
        }
        Task::Census(a) => {
            let board_counts = parse_board_counts(&a.boards)?;
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair(&game_config, &a.leave0, &a.leave1)?;
            generate_census_leaves(
                game_config,
                kwg,
                klv0,
                klv1,
                CensusParams {
                    board_counts,
                    seed: a.seed,
                    threads,
                    resume: a.resume,
                    min_boards: a.min_boards,
                    keep_state: a.keep_state,
                    continue_state: a.continue_state,
                    full: a.full,
                    completion_weights: a.completion_weights,
                    per_board_centering: a.per_board_centering,
                    quiet: a.quiet,
                },
            )
        }
        Task::Compare(a) => {
            // a deft seat's window, in points to milli-points: 1 point unless
            // given, and given for no seat that is never deft
            let window = |w: Option<f64>, deft: bool| -> error::Returns<i32> {
                if w.is_some() && !deft {
                    wolges::return_error!(
                        "--p0-window and --p1-window are for a seat that is deft at some point"
                            .to_string()
                    );
                }
                match w {
                    None => Ok(move_picker::DEFAULT_DEFT_WINDOW),
                    Some(w) if w.is_finite() && w >= 0.0 => {
                        checked_rounded_millipoints(w * f64::from(equity::SCALE))
                    }
                    Some(_) => wolges::return_error!(
                        "a deft seat's window is points, 0 or more".to_string()
                    ),
                }
            };
            let p0_window = window(
                a.p0_window,
                ever_deft(a.p0_picker.clone(), a.p0_endgame.clone()),
            )?;
            let p1_window = window(
                a.p1_window,
                ever_deft(a.p1_picker.clone(), a.p1_endgame.clone()),
            )?;
            let positional = |path: Option<String>| -> error::Returns<_> {
                match path {
                    None => Ok(None),
                    Some(path) => {
                        let text = String::from_utf8(read_input(&path)?)?;
                        let term = move_picker::PositionalTerm::parse(&text)?;
                        Ok(Some((path, term)))
                    }
                }
            };
            let positional = [positional(a.p0_positional)?, positional(a.p1_positional)?];
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.klv0,
                &a.klv1,
                a.racks0.as_deref().or(a.racks.as_deref()),
                a.racks1.as_deref().or(a.racks.as_deref()),
            )?;
            let preempty = [
                (a.p0_preempty, a.p0_preempty_final),
                (a.p1_preempty, a.p1_preempty_final),
            ]
            .map(|(enabled, final_pick)| {
                if final_pick {
                    move_picker::PreemptyMode::WithSimmerRoot
                } else if enabled {
                    move_picker::PreemptyMode::Static
                } else {
                    move_picker::PreemptyMode::Off
                }
            });
            #[cfg(target_family = "wasm")]
            if preempty
                .iter()
                .any(|mode| !matches!(mode, move_picker::PreemptyMode::Off))
            {
                wolges::return_error!("the pre-empty pick requires a native build".to_string());
            }
            let hasty_only = hasty_throughout(a.p0_picker.clone(), a.p0_endgame.clone())
                && hasty_throughout(a.p1_picker.clone(), a.p1_endgame.clone())
                && positional.iter().all(Option::is_none)
                && preempty
                    .iter()
                    .all(|mode| matches!(mode, move_picker::PreemptyMode::Off));
            let turn_times = [
                (a.p0_picker.clone(), a.p0_time_ms),
                (a.p1_picker.clone(), a.p1_time_ms),
            ]
            .map(|(picker, time)| -> error::Returns<_> {
                if time.is_some()
                    && !matches!(picker, SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot)
                {
                    wolges::return_error!(
                        "a decision time budget requires a simmer picker".to_string()
                    );
                }
                Ok(time.map(|ms| std::time::Duration::from_millis(ms.get())))
            });
            let [p0_time, p1_time] = turn_times;
            for (picker, by_bag) in [
                (a.p0_picker.clone(), a.p0_fuzz_by_bag),
                (a.p1_picker.clone(), a.p1_fuzz_by_bag),
            ] {
                if by_bag && !matches!(picker, SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot) {
                    wolges::return_error!("fuzz by bag requires a simmer picker".to_string());
                }
            }
            for (picker, pool) in [
                (a.p0_picker.clone(), a.p0_rollout_pool),
                (a.p1_picker.clone(), a.p1_rollout_pool),
            ] {
                if pool && !matches!(picker, SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot) {
                    wolges::return_error!("a rollout pool requires a simmer picker".to_string());
                }
            }
            let params = CompareParams {
                num_game_pairs: a.pairs,
                seed: a.seed,
                threads,
                sim_threads: a.sim_threads.get(),
                p0_picker: a.p0_picker,
                p1_picker: a.p1_picker,
                p0_win_pct: a.p0_win_pct,
                p1_win_pct: a.p1_win_pct,
                p0_plies: a.p0_plies.into(),
                p1_plies: a.p1_plies.into(),
                p0_iters: a.p0_iters,
                p1_iters: a.p1_iters,
                turn_times: [p0_time?, p1_time?],
                fuzz_by_bag: [a.p0_fuzz_by_bag, a.p1_fuzz_by_bag],
                rollout_pool: [a.p0_rollout_pool, a.p1_rollout_pool],
                preempty,
                p0_window,
                p1_window,
                p0_endgame: a.p0_endgame,
                p1_endgame: a.p1_endgame,
                positional,
                quiet: a.quiet,
            };
            match (a.lean, hasty_only) {
                (false, false) => {
                    compare_seats::<_, _, false, false>(game_config, kwg, klv0, klv1, params)
                }
                (false, true) => {
                    compare_seats::<_, _, false, true>(game_config, kwg, klv0, klv1, params)
                }
                (true, false) => {
                    compare_seats::<_, _, true, false>(game_config, kwg, klv0, klv1, params)
                }
                (true, true) => {
                    compare_seats::<_, _, true, true>(game_config, kwg, klv0, klv1, params)
                }
            }
        }
        Task::Racks(a) => {
            game_config.supports(game_config::Op::Tables)?;
            let klv = read_klv(&game_config, &a.klv)?;
            let table = racks::RackTable::build(&klv, &game_config, threads)?;
            let mut out = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
            table.write(&mut out)?;
            out.flush()?;
            Ok(())
        }
        Task::SimStudyCheck(a) => {
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.klv)?);
            let kwg = std::sync::Arc::new(read_kwg(&game_config, &a.kwg, kbwg)?);
            let vocab = &wolges::movegen::Vocab::new(
                &game_config,
                &kwg,
                if a.lean {
                    wolges::movegen::Tables::RackLengths
                } else {
                    wolges::movegen::Tables::Anagrams
                },
            )?;
            let game_config = std::sync::Arc::new(game_config);
            let (iters, seed) = (a.iters, a.seed);
            let mut rng = GameRng::seed_from_u64(seed);
            let mut game_state = game_state::GameState::new(&game_config);
            game_state.reset_and_draw_tiles(&game_config, &mut rng);
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    vocab,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 100,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })?;
            let mut driver = move_picker::Simmer::<_, _, false>::new(
                &game_config,
                vocab,
                &klv,
                move_picker::SimmerParams {
                    num_sim_iters: iters,
                    num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                    sim_threads: 1,
                    win_pct_table: None,
                    quiet: a.quiet,
                    memory: None,
                },
            )?;
            driver.reseed(seed);
            driver.begin_decision(&move_generator, &game_state, iters, &[])?;
            let one_shot = driver.leader_summary();
            driver.reseed(seed);
            let half = iters / 2;
            driver.begin_decision(&move_generator, &game_state, half, &[])?;
            driver.resume(&move_generator, iters - half)?;
            let split = driver.leader_summary();
            writeln!(
                std::io::stdout(),
                "one_shot leader play_index={} mean={} count={}",
                one_shot.0,
                one_shot.1,
                one_shot.2,
            )?;
            writeln!(
                std::io::stdout(),
                "split    leader play_index={} mean={} count={}",
                split.0,
                split.1,
                split.2,
            )?;
            if one_shot == split {
                writeln!(std::io::stdout(), "SIM_RESUME_OK")?;
                Ok(())
            } else {
                wolges::return_error!(
                    "resume mismatch: split decision differs from one-shot".to_string()
                )
            }
        }
        Task::HarvestBoards(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv_with_racks(&game_config, &a.leave, a.racks.as_deref())?;
            harvest_boards(
                game_config,
                kwg,
                klv,
                &a.out,
                HarvestParams {
                    num_games: a.games,
                    seed: a.seed,
                    stride: a.stride,
                    lean: a.lean,
                    digest: a.digest,
                    quiet: a.quiet,
                },
            )
        }
        Task::CensusBoard(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            census_one_board(game_config, kwg, klv, &a.board, &a.racks)
        }
        Task::Infer(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            infer_one_move(game_config, kwg, klv, &a, threads)
        }
        Task::InferFit(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            infer_fit(
                game_config,
                kwg,
                klv,
                InferFitParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    num_sim_iters: a.iters,
                    mover: a.mover,
                    lean: a.lean,
                    quiet: a.quiet,
                },
            )
        }
        Task::Dynaleaves(a) => {
            let klv = read_klv(&game_config, &a.klv)?;
            inspect_dynamic_leaves(game_config, klv, &a.rack, &a.board, threads)
        }
        Task::BoardStats(a) => board_stats(game_config, &mut make_reader(&a.boards)?, a.quiet),
        Task::Openness(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            board_openness(game_config, kwg, klv, &a.boards, threads, a.quiet)
        }
        Task::OpennessMoves(a) => {
            if a.window.is_nan() || a.window < 0.0 || a.candidates < 1 {
                wolges::return_error!(
                    "the window is a number of points not below 0, and candidates 1 or more"
                        .to_string()
                );
            }
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            openness_moves(
                game_config,
                kwg,
                klv,
                OpennessMovesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    window: checked_rounded_millipoints(a.window * f64::from(equity::SCALE))?,
                    num_candidates: a.candidates,
                    quiet: a.quiet,
                },
            )
        }
        Task::PositionalFit {
            kwg: kwg_path,
            klv: klv_path,
            out,
            games,
            seed,
            seeds,
            quiet,
        } => {
            let kwg = read_kwg(&game_config, &kwg_path, kbwg)?;
            let klv = read_klv(&game_config, &klv_path)?;
            positional_fit(
                game_config,
                kwg,
                klv,
                PositionalFitParams {
                    out,
                    num_games: games,
                    seed,
                    num_seeds: seeds.get(),
                    threads,
                    quiet,
                },
            )
        }
        Task::Position(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.klv)?;
            inspect_position(
                game_config,
                kwg,
                klv,
                PositionParams {
                    fen: &a.board,
                    rack: a.rack.as_deref(),
                    num_moves: a.moves,
                    dynamic_out: a.dynamic.as_deref(),
                    threads,
                    lean: a.lean,
                },
            )
        }
        Task::SimChunkCheck(a) => {
            let klv = read_klv(&game_config, &a.klv)?;
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            sim_chunk_check(game_config, kwg, klv, &a)
        }
        Task::SimRecall(a) => {
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.klv)?);
            let kwg = std::sync::Arc::new(read_kwg(&game_config, &a.kwg, kbwg)?);
            let game_config = std::sync::Arc::new(game_config);

            let tally = sim_recall(&game_config, &kwg, &klv, &a, threads)?;
            print_sim_recall(&tally, &a)
        }
        Task::SimMutateCheck(a) => {
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.klv)?);
            let kwg = std::sync::Arc::new(read_kwg(&game_config, &a.kwg, kbwg)?);
            let vocab = &wolges::movegen::Vocab::new(
                &game_config,
                &kwg,
                if a.lean {
                    wolges::movegen::Tables::RackLengths
                } else {
                    wolges::movegen::Tables::Anagrams
                },
            )?;
            let game_config = std::sync::Arc::new(game_config);

            let (iters, seed) = (a.iters, a.seed);
            let mut rng = GameRng::seed_from_u64(seed);
            let mut game_state = game_state::GameState::new(&game_config);
            game_state.reset_and_draw_tiles(&game_config, &mut rng);
            let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
            move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    vocab,
                    &klv,
                ),
                rack: &game_state.current_player().rack,
                max_gen: 100,
                num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })?;
            let mut driver = move_picker::Simmer::<_, _, false>::new(
                &game_config,
                vocab,
                &klv,
                move_picker::SimmerParams {
                    num_sim_iters: iters,
                    num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                    sim_threads: 1,
                    win_pct_table: None,
                    quiet: a.quiet,
                    memory: None,
                },
            )?;
            driver.reseed(seed);
            let opening = (iters / 4).max(1);
            driver.begin_decision(&move_generator, &game_state, opening, &[])?;
            {
                let by_hand = driver
                    .active_stream_ids()
                    .next()
                    .ok_or("no active candidates to retire")?;
                let at_retire = driver.stream_count(by_hand).unwrap();
                let retired_by_hand = driver.retire_stream(by_hand);
                let now_retired = driver.retired_stream_ids().any(|id| id == by_hand);
                let still_active = driver.active_stream_ids().any(|id| id == by_hand);
                let kept = driver.stream_count(by_hand).unwrap();
                writeln!(
                    std::io::stdout(),
                    "retire stream {by_hand}: count {at_retire} -> {kept}, retired={now_retired} active={still_active}",
                )?;
                if !retired_by_hand || !now_retired || still_active || kept != at_retire {
                    wolges::return_error!(
                        "hand retire did not move the candidate intact".to_string()
                    );
                }
                if !driver.readmit_with_history(by_hand)
                    || driver.stream_count(by_hand).unwrap() != at_retire
                {
                    wolges::return_error!(
                        "readmit after a hand retire lost the statistics".to_string()
                    );
                }
            }
            driver.resume(&move_generator, iters.saturating_sub(opening))?;
            let pruned_id = driver.retired_stream_ids().next();
            match pruned_id {
                None => wolges::return_error!(
                    "no candidates were pruned; raise the iteration budget".to_string()
                ),
                Some(id) => {
                    let before = driver.stream_count(id).unwrap();
                    let readmitted = driver.readmit_with_history(id);
                    driver.resume(&move_generator, iters)?;
                    let after = driver.stream_count(id).unwrap();
                    writeln!(
                        std::io::stdout(),
                        "readmit stream {id}: count before={before} after={after}"
                    )?;
                    if readmitted && after >= before {
                        writeln!(std::io::stdout(), "SIM_MUTATE_OK")?;
                        Ok(())
                    } else {
                        wolges::return_error!("readmit dropped history: count reset".to_string())
                    }
                }
            }
        }
        Task::SimFieldCheck(a) => {
            let klv = read_klv(&game_config, &a.klv)?;
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            sim_field_check(game_config, kwg, klv, a.seed, a.turns, a.lean)
        }
        Task::Winpct(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.leave)?);
            generate_winpct_table(
                game_config,
                kwg,
                klv,
                &a.out,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                },
            )
        }
        Task::WinpctEval(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.leave)?);
            let table = win_pct::WinPctTable::from_csv(make_reader(&a.table)?)?;
            generate_winpct_eval(
                game_config,
                kwg,
                klv,
                table,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                },
            )
        }
        Task::WinpctCombine(a) => {
            let acc = win_pct::WinPctAccumulator::from_csv(make_reader(&a.input)?)?;
            acc.to_csv(make_writer(&a.output)?)
        }
        Task::CompareCombine(a) => {
            let totals = CompareTotals::read(std::io::BufReader::new(make_reader(&a.input)?))?;
            totals.print()?;
            Ok(())
        }
        Task::Summarize(a) => generate_summary(
            game_config,
            make_reader(&a.input)?,
            csv::Writer::from_writer(make_writer(&a.output)?),
            a.quiet,
        ),
        Task::Resummarize(a) => resummarize_summaries::<'a', _, _>(
            game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&a.input)?),
            csv::Writer::from_writer(make_writer(&a.output)?),
            a.quiet,
        ),
        Task::ResummarizePlayability(a) => resummarize_summaries::<'p', _, _>(
            game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&a.input)?),
            csv::Writer::from_writer(make_writer(&a.output)?),
            a.quiet,
        ),
        Task::ResummarizePlayabilityAll(a) => resummarize_summaries::<'P', _, _>(
            game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&a.input)?),
            csv::Writer::from_writer(make_writer(&a.output)?),
            a.quiet,
        ),
        Task::Generate(a) => generate_leaves::<_, _, false>(
            game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&a.summary)?),
            csv::Writer::from_writer(make_writer(&a.leaves)?),
            a.quiet,
        ),
        Task::GenerateFull(a) => generate_leaves::<_, _, true>(
            game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(&a.summary)?),
            csv::Writer::from_writer(make_writer(&a.leaves)?),
            a.quiet,
        ),
        Task::Study(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.leave)?;
            let sizes = a
                .sizes
                .split(',')
                .map(|size| size.parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            study_lists(
                game_config,
                kwg,
                klv,
                StudyParams {
                    playability: &a.playability,
                    sizes: &sizes,
                    num_pairs: a.pairs,
                    seed: a.seed,
                    threads,
                    quiet: a.quiet,
                },
            )
        }
        Task::Playability(a) => {
            let kwg = read_kwg(&game_config, &a.kwg, kbwg)?;
            let klv = read_klv(&game_config, &a.leave)?;
            discover_playability(
                game_config,
                kwg,
                klv,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: a.lean,
                    quiet: a.quiet,
                },
            )
        }
    }
}

fn write_run_line(args: &[std::ffi::OsString]) -> error::Returns<()> {
    writeln!(boxed_stdout_or_stderr(), "{}", run_line(args))?;
    Ok(())
}

fn main() -> error::Returns<()> {
    let args = std::env::args_os().collect::<Vec<_>>();
    let cli: Cli = clap::Parser::parse_from(&args);
    cli.digest.apply();
    let t0 = std::time::Instant::now();
    let game_config = cli.game.make_game_config()?;
    if cli.task.needs_two_players() && game_config.num_players() != 2 {
        wolges::return_error!("this task needs exactly 2 players".to_string());
    }
    let threads = cli
        .threads
        .map_or_else(wolges::parallelism::available, std::num::NonZeroUsize::get);
    let ran = run(cli.task, game_config, threads, cli.kbwg);
    write_run_line(&args)?;
    ran?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

struct SelfPlayParams {
    num_games: u64,
    min_samples: u64,
    seed: Option<u64>,
    resume: Option<String>,
    threads: usize,
    lean: bool,
    quiet: bool,
    games_log: bool,
}

struct GamesParams {
    num_games: u64,
    seed: Option<u64>,
    threads: usize,
    lean: bool,
    quiet: bool,
}

#[inline]
fn generate_autoplay_logs<
    const WRITE_LOGS: bool,
    const SUMMARIZE: bool,
    N: kwg::Node + Sync + Send,
    L: kwg::Node + Sync + Send,
>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv0: std::sync::Arc<klv::Klv<L>>,
    arc_klv1: std::sync::Arc<klv::Klv<L>>,
    SelfPlayParams {
        num_games,
        min_samples: min_samples_per_rack,
        seed,
        resume,
        threads,
        lean,
        quiet,
        games_log,
    }: SelfPlayParams,
) -> error::Returns<()> {
    if !SUMMARIZE && min_samples_per_rack != 0 {
        return Err("min_samples_per_rack requires summarize".into());
    }
    if !SUMMARIZE && resume.is_some() {
        return Err("resume requires summarize".into());
    }

    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let player_aliases = std::sync::Arc::new(
        (1..=game_config.num_players())
            .map(|x| format!("p{x}"))
            .collect::<Box<[String]>>(),
    );
    let seed = seed_or_random(seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let num_threads = threads;

    let num_processed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    let run_identifier = std::sync::Arc::new(format!("log-{}", run_stamp()));
    writeln!(boxed_stdout_or_stderr(), "logging to {run_identifier}")?;
    let mut csv_log = if WRITE_LOGS {
        Some(csv::Writer::from_path(claim_output_path(&run_identifier)?)?)
    } else {
        None
    };
    if let Some(ref mut c) = csv_log {
        c.serialize((
            "playerID",
            "gameID",
            "turn",
            "rack",
            "play",
            "score",
            "totalscore",
            "tilesplayed",
            "leave",
            "equity",
            "tilesremaining",
            "oppscore",
        ))?;
    }
    let csv_log_writer = if let Some(c) = csv_log {
        Some(c.into_inner()?)
    } else {
        None
    };
    let csv_game_writer = if games_log {
        let mut csv_game =
            csv::Writer::from_path(claim_output_path(&format!("games-{run_identifier}"))?)?;
        csv_game.serialize((
            "gameID",
            player_aliases
                .iter()
                .map(|x| format!("{x}_score"))
                .collect::<Box<[String]>>(),
            player_aliases
                .iter()
                .map(|x| format!("{x}_bingos"))
                .collect::<Box<[String]>>(),
            player_aliases
                .iter()
                .map(|x| format!("{x}_turns"))
                .collect::<Box<[String]>>(),
            "first",
        ))?;
        Some(csv_game.into_inner()?)
    } else {
        None
    };
    let completed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let logged_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_moves = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut full_rack_map = fash::MyHashMap::<bites::Bites, RackSum>::default();
    // a resumed run starts from the summary's samples: the forcing below then
    // counts them, and the summary it writes holds them with the new ones
    if let Some(path) = &resume {
        let (records, racks) = read_summary_into(
            &game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(path)?),
            &mut full_rack_map,
        )?;
        writeln!(
            boxed_stdout_or_stderr(),
            "resuming from {path}: {records} records, {racks} racks"
        )?;
    }

    // 0 = threads are collaboratively accumulating first num_games games.
    // 1 = one thread is determining which racks are undersampled after the
    //     first num_games games.
    // 2 = threads are playing more games to accumulate at least
    //     min_samples_per_rack samples per rack.
    // u64 is overkill. noted. so be it.
    let undersampling_remediation_state = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    // number of threads that have submitted their samples.
    let undersampling_remediation_submission =
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    // unique and in any order.
    let undersampled_racks = Vec::<bites::Bites>::new();
    // countdown that may reset itself. needs to be signed.
    let undersampling_remediation_countdown =
        std::sync::Arc::new(std::sync::atomic::AtomicI64::new(0));
    // generation id.
    let undersampling_remediation_generation_id =
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let undersampling_comment = String::new();

    let t0 = std::time::Instant::now();
    let tick_periods = move_picker::Periods(0);
    struct MutexedStuffs {
        csv_game_writer: Option<std::fs::File>,
        csv_log_writer: Option<std::fs::File>,
        full_rack_map: fash::MyHashMap<bites::Bites, RackSum>,
        undersampled_racks: Vec<bites::Bites>,
        undersampled_generation: u64,
        undersampling_comment: String,
        tick_periods: move_picker::Periods,
    }
    let mutexed_stuffs = std::sync::Arc::new(std::sync::Mutex::new(MutexedStuffs {
        csv_game_writer,
        csv_log_writer,
        full_rack_map,
        undersampled_racks,
        undersampled_generation: u64::MAX,
        undersampling_comment,
        tick_periods,
    }));
    let batch_size = 100;

    let vocab = movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;
    // a thread that fails sets this, so the others stop rather than wait on it
    let failed = std::sync::atomic::AtomicBool::new(false);

    std::thread::scope(|s| -> error::Returns<()> {
        let mut threads = vec![];

        for _ in 0..num_threads {
            let vocab = &vocab;
            let game_config = std::sync::Arc::clone(&game_config);
            let arc_klv0 = std::sync::Arc::clone(&arc_klv0);
            let arc_klv1 = std::sync::Arc::clone(&arc_klv1);
            let player_aliases = std::sync::Arc::clone(&player_aliases);
            let num_processed_games = std::sync::Arc::clone(&num_processed_games);
            let run_identifier = std::sync::Arc::clone(&run_identifier);
            let completed_games = std::sync::Arc::clone(&completed_games);
            let logged_games = std::sync::Arc::clone(&logged_games);
            let completed_moves = std::sync::Arc::clone(&completed_moves);
            let undersampling_remediation_state =
                std::sync::Arc::clone(&undersampling_remediation_state);
            let undersampling_remediation_submission =
                std::sync::Arc::clone(&undersampling_remediation_submission);
            let undersampling_remediation_countdown =
                std::sync::Arc::clone(&undersampling_remediation_countdown);
            let undersampling_remediation_generation_id =
                std::sync::Arc::clone(&undersampling_remediation_generation_id);
            let mutexed_stuffs = std::sync::Arc::clone(&mutexed_stuffs);
            let failed = &failed;
            threads.push(s.spawn(move || -> error::Returns<()> {
                let graphs = vocab;
                let fail = |e: error::BoxAnyError| {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    e
                };
                let mut game_id = String::with_capacity(8);
                let mut move_generator = BulkGenerator::new(&game_config, lean);
                let mut game_state = game_state::GameState::new(&game_config);
                let mut cur_rack_as_vec = if SUMMARIZE {
                    Vec::with_capacity(game_config.rack_size() as usize)
                } else {
                    Vec::new()
                };
                let mut cur_rack_ser = String::new();
                let mut aft_rack = Vec::with_capacity(game_config.rack_size() as usize);
                let mut aft_rack_ser = String::new();
                let mut play_fmt = String::new();
                let mut equity_fmt = String::new();
                let mut final_scores = vec![0; game_config.num_players() as usize];

                let mut final_scores_pts = vec![0; game_config.num_players() as usize];
                let mut num_bingos = vec![0; game_config.num_players() as usize];
                let mut num_turns = vec![0; game_config.num_players() as usize];
                let mut num_moves;
                let mut num_batched_games_here = 0;
                let mut batched_csv_log = csv::Writer::from_writer(Vec::new());
                let mut batched_csv_game = csv::Writer::from_writer(Vec::new());
                let mut thread_full_rack_map = fash::MyHashMap::<bites::Bites, RackSum>::default();

                let mut exchange_buffer = if SUMMARIZE && min_samples_per_rack != 0 {
                    Vec::with_capacity(game_config.rack_size() as usize)
                } else {
                    Vec::new()
                };
                let mut alphabet_freqs = if SUMMARIZE && min_samples_per_rack != 0 {
                    (0..game_config.alphabet().len())
                        .map(|tile| game_config.alphabet().freq(tile))
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };

                let mut sample_rack_buf = if SUMMARIZE && min_samples_per_rack != 0 {
                    Vec::with_capacity(game_config.rack_size() as usize)
                } else {
                    Vec::new()
                };
                let mut undersampled_thread_racks = Vec::<bites::Bites>::new();

                let mut full_rack_tally = if SUMMARIZE && min_samples_per_rack != 0 {
                    vec![0u8; game_config.alphabet().len() as usize]
                } else {
                    Vec::new()
                };
                let mut undersampling_remediation_thread_generation_id = 0;
                let mut undersampling_remediation_thread_begun = false;
                loop {
                    if failed.load(std::sync::atomic::Ordering::Relaxed) {
                        return Ok(());
                    }
                    let mut num_prior_games =
                        num_processed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let mut rng = GameRng::from_stream(seed, num_prior_games);
                    if num_prior_games >= num_games {
                        if !undersampling_remediation_thread_begun {

                            {
                                let mut mutex_guard = mutexed_stuffs.lock().unwrap();
                                merge_rack_map(
                                    &mut mutex_guard.full_rack_map,
                                    &mut thread_full_rack_map,
                                );
                            }
                            undersampling_remediation_submission
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                            while undersampling_remediation_submission
                                .load(std::sync::atomic::Ordering::Relaxed)
                                != num_threads as u64
                                && !failed.load(std::sync::atomic::Ordering::Relaxed)
                            {}
                            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                                return Ok(());
                            }
                            match undersampling_remediation_state.compare_exchange(
                                0,
                                1,
                                std::sync::atomic::Ordering::Relaxed,
                                std::sync::atomic::Ordering::Relaxed,
                            ) {
                                Ok(_) => {

                                    {
                                        let mut mutex_guard = mutexed_stuffs.lock().unwrap();

                                        std::mem::swap(
                                            &mut thread_full_rack_map,
                                            &mut mutex_guard.full_rack_map,
                                        );
                                        let deficit = recompute_undersampled_racks(
                                            &thread_full_rack_map,
                                            &mut mutex_guard.undersampled_racks,
                                            RecomputeScratch {
                                                full_rack_tally: &mut full_rack_tally,
                                                alphabet_freqs: &mut alphabet_freqs,
                                                exchange_buffer: &mut exchange_buffer,
                                            },
                                            game_config.rack_size(),
                                            min_samples_per_rack,
                                        );
                                        std::mem::swap(
                                            &mut thread_full_rack_map,
                                            &mut mutex_guard.full_rack_map,
                                        );
                                        let deficit = i64::try_from(deficit.map_err(&fail)?).map_err(|e| fail(e.into()))?;
                                        mutex_guard.undersampled_generation = 0;
                                        mutex_guard.undersampling_comment.clear();
                                        if deficit != 0 {
                                            let num_undersampled =
                                                mutex_guard.undersampled_racks.len();
                                            write!(
                                                mutex_guard.undersampling_comment,
                                                " (need to force {num_undersampled} targets over {deficit} moves)"
                                            )
                                            .unwrap();
                                        }
                                        undersampling_remediation_countdown.store(
                                            deficit,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    undersampling_remediation_state
                                        .compare_exchange(
                                            1,
                                            2,
                                            std::sync::atomic::Ordering::Relaxed,
                                            std::sync::atomic::Ordering::Relaxed,
                                        )
                                        .unwrap();
                                }
                                Err(_) => {

                                    while undersampling_remediation_state
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                        <= 1
                                        && !failed.load(std::sync::atomic::Ordering::Relaxed)
                                    {}
                                    if failed.load(std::sync::atomic::Ordering::Relaxed) {
                                        return Ok(());
                                    }
                                }
                            }
                            undersampling_remediation_thread_begun = true;
                        }
                        if undersampled_thread_racks.is_empty() {
                            let mut mutex_guard = mutexed_stuffs.lock().unwrap();

                            merge_rack_map(
                                &mut mutex_guard.full_rack_map,
                                &mut thread_full_rack_map,
                            );

                            let current_generation = undersampling_remediation_generation_id
                                .load(std::sync::atomic::Ordering::Relaxed);
                            if mutex_guard.undersampled_generation != current_generation {
                                std::mem::swap(
                                    &mut thread_full_rack_map,
                                    &mut mutex_guard.full_rack_map,
                                );
                                let deficit = recompute_undersampled_racks(
                                    &thread_full_rack_map,
                                    &mut mutex_guard.undersampled_racks,
                                    RecomputeScratch {
                                        full_rack_tally: &mut full_rack_tally,
                                        alphabet_freqs: &mut alphabet_freqs,
                                        exchange_buffer: &mut exchange_buffer,
                                    },
                                    game_config.rack_size(),
                                    min_samples_per_rack,
                                );
                                std::mem::swap(
                                    &mut thread_full_rack_map,
                                    &mut mutex_guard.full_rack_map,
                                );
                                let deficit = i64::try_from(deficit.map_err(&fail)?).map_err(|e| fail(e.into()))?;
                                mutex_guard.undersampled_generation = current_generation;
                                mutex_guard.undersampling_comment.clear();
                                if deficit != 0 {
                                    let num_undersampled = mutex_guard.undersampled_racks.len();
                                    write!(
                                        mutex_guard.undersampling_comment,
                                        " (need to force {num_undersampled} targets over {deficit} moves)"
                                    )
                                    .unwrap();
                                }
                                undersampling_remediation_countdown.store(
                                    deficit,
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            }
                            undersampled_thread_racks.clone_from(&mutex_guard.undersampled_racks);

                            if undersampled_thread_racks.is_empty() {

                                num_processed_games
                                    .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }


                            let ideal_number_of_undersampled_thread_racks = (num_threads * 32)
                                / undersampled_thread_racks.len()
                                * undersampled_thread_racks.len();


                            while undersampled_thread_racks.len()
                                < ideal_number_of_undersampled_thread_racks
                            {
                                undersampled_thread_racks.extend_from_within(
                                    ..undersampled_thread_racks.len().min(
                                        ideal_number_of_undersampled_thread_racks
                                            - undersampled_thread_racks.len(),
                                    ),
                                );
                            }
                        }
                    }

                    num_moves = 0;
                    num_bingos.iter_mut().for_each(|m| *m = 0);
                    num_turns.iter_mut().for_each(|m| *m = 0);
                    game_id.clear();

                    for _ in 0..4 {
                        game_id.push(*BASE62.choose(&mut rng).unwrap() as char);
                    }

                    num_prior_games = num_prior_games.wrapping_add(1);
                    game_id.push(BASE62[(num_prior_games / (62 * 62 * 62) % 62) as usize] as char);
                    game_id.push(BASE62[(num_prior_games / (62 * 62) % 62) as usize] as char);
                    game_id.push(BASE62[(num_prior_games / 62 % 62) as usize] as char);
                    game_id.push(BASE62[(num_prior_games % 62) as usize] as char);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    let ended = loop {
                        let old_bag_len = game_state.bag.len();
                        if !WRITE_LOGS && old_bag_len == 0 {
                            break false;
                        }
                        num_moves += 1;

                        game_state.players[game_state.turn as usize]
                            .rack
                            .sort_unstable();
                        let cur_rack = &game_state.current_player().rack;

                        if SUMMARIZE && old_bag_len > 0 {
                            cur_rack_as_vec.clone_from(cur_rack);
                        }

                        let board_snapshot = &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, if game_state.turn == 0 {
                                &arc_klv0
                            } else {
                                &arc_klv1
                            });

                        if SUMMARIZE && old_bag_len > 0 && !undersampled_thread_racks.is_empty() {
                            let chosen_undersampled_thread_rack_index =
                                rng.random_range(0..undersampled_thread_racks.len());

                            sample_rack_buf.clear();
                            sample_rack_buf.extend_from_slice(
                                &undersampled_thread_racks[chosen_undersampled_thread_rack_index],
                            );

                            move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                                board_snapshot,
                                rack: &sample_rack_buf,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;
                            let play = &move_generator.plays()[0];

                            pool_one(
                                &mut thread_full_rack_map,
                                &sample_rack_buf[..],
                                i64::from(play.equity.raw()),
                            );
                            undersampled_thread_racks
                                .swap_remove(chosen_undersampled_thread_rack_index);
                            if undersampling_remediation_countdown
                                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed)
                                <= 0
                            {

                                undersampling_remediation_countdown
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                                undersampling_remediation_generation_id
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }

                            let current_undersampling_remediation_generation_id =
                                undersampling_remediation_generation_id
                                    .load(std::sync::atomic::Ordering::Relaxed);
                            if undersampling_remediation_thread_generation_id
                                != current_undersampling_remediation_generation_id
                            {
                                undersampling_remediation_thread_generation_id =
                                    current_undersampling_remediation_generation_id;

                                undersampled_thread_racks.clear();
                            }
                        }

                        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                            board_snapshot,
                            rack: cur_rack,
                            max_gen: 1,
                            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                            pass_policy: movegen::PassPolicy::OnlyWhenForced,
                            dynamic_leaves: None,
                        })?;

                        let plays = move_generator.plays();
                        let play = &plays[0];
                        if WRITE_LOGS {
                            cur_rack_ser.clear();
                            for &tile in cur_rack.iter() {
                                cur_rack_ser
                                    .push_str(game_config.alphabet().of_rack(tile).unwrap());
                            }

                            aft_rack.clone_from(cur_rack);
                            match &play.play {
                                movegen::Play::Exchange { tiles } => {
                                    game_state::use_tiles(&mut aft_rack, tiles.iter().copied())
                                        .unwrap();
                                }
                                movegen::Play::Place { word, .. } => {
                                    game_state::use_tiles(
                                        &mut aft_rack,
                                        word.iter().filter_map(|&tile| {
                                            if tile != 0 {
                                                Some(tile & !((tile as i8) >> 7) as u8)
                                            } else {
                                                None
                                            }
                                        }),
                                    )
                                    .unwrap();
                                }
                            }
                            aft_rack.sort_unstable();
                            aft_rack_ser.clear();
                            for &tile in aft_rack.iter() {
                                aft_rack_ser
                                    .push_str(game_config.alphabet().of_rack(tile).unwrap());
                            }

                            play_fmt.clear();
                            match &play.play {
                                movegen::Play::Exchange { tiles } => {
                                    if tiles.is_empty() {
                                        play_fmt.push_str("(Pass)");
                                    } else {
                                        let alphabet = game_config.alphabet();
                                        play_fmt.push_str("(exch ");
                                        for &tile in tiles.iter() {
                                            play_fmt.push_str(alphabet.of_rack(tile).unwrap());
                                        }
                                        play_fmt.push(')');
                                    }
                                }
                                movegen::Play::Place {
                                    down,
                                    lane,
                                    idx,
                                    word,
                                    ..
                                } => {
                                    let alphabet = game_config.alphabet();
                                    if *down {
                                        write!(play_fmt, "{}{} ", display::column(*lane).map_err(fail)?, idx + 1)
                                            .unwrap();
                                    } else {
                                        write!(play_fmt, "{}{} ", lane + 1, display::column(*idx).map_err(fail)?)
                                            .unwrap();
                                    }
                                    for &tile in word.iter() {
                                        if tile == 0 {
                                            play_fmt.push('.');
                                        } else {
                                            play_fmt.push_str(alphabet.of_board(tile).unwrap());
                                        }
                                    }
                                }
                            }
                        }

                        let play_score = match &play.play {
                            movegen::Play::Exchange { .. } => 0,
                            movegen::Play::Place { score, .. } => score.raw(),
                        };

                        let tiles_played = match &play.play {
                            movegen::Play::Exchange { tiles } => tiles.len(),
                            movegen::Play::Place { word, .. } => {
                                word.iter().filter(|&&tile| tile != 0).count()
                            }
                        };

                        match &play.play {
                            movegen::Play::Exchange { .. } => {}
                            movegen::Play::Place { .. } => {
                                if tiles_played >= game_config.rack_size() as usize {
                                    num_bingos[game_state.turn as usize] += 1;
                                }
                            }
                        };

                        game_state
                            .play(&game_config, &mut rng, &play.play)
                            .map_err(fail)?;

                        let old_turn = game_state.turn;
                        num_turns[old_turn as usize] += 1;
                        game_state.next_turn().map_err(fail)?;
                        let new_turn = game_state.turn;
                        game_state.turn = old_turn;

                        if SUMMARIZE && old_bag_len > 0 {

                            pool_one(
                                &mut thread_full_rack_map,
                                &cur_rack_as_vec[..],
                                i64::from(play.equity.raw()),
                            );
                        }

                        let ended = !matches!(
                            game_state
                                .check_game_ended(&game_config, &mut final_scores)
                                .map_err(fail)?,
                            game_state::CheckGameEnded::NotEnded
                        );
                        if WRITE_LOGS {
                            equity_fmt.clear();
                            write!(equity_fmt, "{}", play.equity).unwrap();

                            let (player_score, next_score) = if ended {
                                (final_scores[old_turn as usize], final_scores[new_turn as usize])
                            } else {
                                (
                                    game_state.players[old_turn as usize].score.raw(),
                                    game_state.players[new_turn as usize].score.raw(),
                                )
                            };
                            batched_csv_log
                                .serialize((
                                    &player_aliases[old_turn as usize],
                                    &game_id,
                                    num_moves,
                                    &cur_rack_ser,
                                    &play_fmt,
                                    equity::Equity::new(play_score).descaled().raw(),
                                    equity::Equity::new(player_score).descaled().raw(),
                                    tiles_played,
                                    &aft_rack_ser,
                                    &equity_fmt,
                                    old_bag_len,
                                    equity::Equity::new(next_score).descaled().raw(),
                                ))
                                .unwrap();
                        }
                        completed_moves.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ended {
                            break true;
                        }
                        game_state.turn = new_turn;
                    };

                    if !WRITE_LOGS && !ended {
                        for (score, player) in final_scores.iter_mut().zip(&game_state.players) {
                            *score = player.score.raw();
                        }
                    }
                    completed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if games_log {
                        for (pts, &mp) in final_scores_pts.iter_mut().zip(final_scores.iter()) {
                            *pts = equity::Equity::new(mp).descaled().raw();
                        }
                        batched_csv_game
                            .serialize((
                                &game_id,
                                &final_scores_pts,
                                &num_bingos,
                                &num_turns,
                                &player_aliases[0],
                            ))
                            .unwrap();
                    }
                    num_batched_games_here += 1;
                    if num_batched_games_here >= batch_size {
                        let logged_games = logged_games.fetch_add(
                            num_batched_games_here,
                            std::sync::atomic::Ordering::Relaxed,
                        ) + num_batched_games_here;
                        num_batched_games_here = 0;
                        let mut batched_csv_log_buf = batched_csv_log.into_inner().unwrap();
                        let mut batched_csv_game_buf = batched_csv_game.into_inner().unwrap();
                        let elapsed_time_secs = t0.elapsed().as_secs();
                        {
                            let mut mutex_guard = mutexed_stuffs.lock().unwrap();
                            if WRITE_LOGS
                                && let Some(c) = &mut mutex_guard.csv_log_writer
                            {
                                c.write_all(&batched_csv_log_buf)
                                    .map_err(|e| fail(e.into()))?;
                            }
                            if let Some(c) = &mut mutex_guard.csv_game_writer {
                                c.write_all(&batched_csv_game_buf)
                                    .map_err(|e| fail(e.into()))?;
                            }
                            if !quiet && mutex_guard.tick_periods.update(elapsed_time_secs) {
                                let completed_moves =
                                    completed_moves.load(std::sync::atomic::Ordering::Relaxed);
                                write!(boxed_stdout_or_stderr(),
                                    "After {elapsed_time_secs} seconds, have logged {logged_games} games ({completed_moves} moves)").ok();
                                if !mutex_guard.undersampling_comment.is_empty() {
                                    write!(boxed_stdout_or_stderr(), "{}", mutex_guard.undersampling_comment).ok();
                                    let num_todo = undersampling_remediation_countdown
                                        .load(std::sync::atomic::Ordering::Relaxed);
                                    if num_todo > 0 {
                                        write!(boxed_stdout_or_stderr(), " (to do: {num_todo})").ok();
                                    }
                                }
                                writeln!(boxed_stdout_or_stderr(), " into {run_identifier}").ok();
                            }
                        }
                        batched_csv_log_buf.clear();
                        batched_csv_log = csv::Writer::from_writer(batched_csv_log_buf);
                        batched_csv_game_buf.clear();
                        batched_csv_game = csv::Writer::from_writer(batched_csv_game_buf);
                    }
                }

                let batched_csv_log_buf = batched_csv_log.into_inner().unwrap();
                let batched_csv_game_buf = batched_csv_game.into_inner().unwrap();
                let mut mutex_guard = mutexed_stuffs.lock().unwrap();
                if WRITE_LOGS && let Some(c) = &mut mutex_guard.csv_log_writer {
                    c.write_all(&batched_csv_log_buf)
                        .map_err(|e| fail(e.into()))?;
                }
                if let Some(c) = &mut mutex_guard.csv_game_writer {
                    c.write_all(&batched_csv_game_buf)
                        .map_err(|e| fail(e.into()))?;
                }

                if SUMMARIZE {
                    merge_rack_map(&mut mutex_guard.full_rack_map, &mut thread_full_rack_map);
                }
                Ok(())
            }));
        }

        for thread in threads {
            match thread.join() {
                Ok(done) => done?,
                Err(e) => {
                    writeln!(boxed_stdout_or_stderr(), "{e:?}").ok();
                }
            }
        }
        Ok(())
    })?;

    if SUMMARIZE {
        let mutex_guard = mutexed_stuffs.lock().unwrap();
        let full_rack_map = &mutex_guard.full_rack_map;

        let mut total_millipoints = 0i64;
        let mut row_count = 0;
        for x in full_rack_map.values() {
            total_millipoints += x.millipoints;
            row_count += x.count;
        }

        writeln!(
            boxed_stdout_or_stderr(),
            "{} records, {} unique racks",
            row_count,
            full_rack_map.len()
        )?;

        let mut kv = full_rack_map.iter().collect::<Vec<_>>();
        kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(b.0)));

        let mut csv_out =
            csv::Writer::from_path(claim_output_path(&format!("summary-{run_identifier}"))?)?;
        let mut cur_rack_ser = String::new();
        csv_out.serialize(("", summary_points(total_millipoints), row_count))?;
        for (k, fv) in kv.iter() {
            cur_rack_ser.clear();
            for &tile in k.iter() {
                cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
            }
            csv_out.serialize((&cur_rack_ser, summary_points(fv.millipoints), fv.count))?;
        }
    }

    writeln!(
        boxed_stdout_or_stderr(),
        "After {} seconds, have logged {} games ({} moves) into {}",
        t0.elapsed().as_secs(),
        completed_games.load(std::sync::atomic::Ordering::Relaxed),
        completed_moves.load(std::sync::atomic::Ordering::Relaxed),
        run_identifier
    )?;

    Ok(())
}

#[inline]
fn parse_board_counts(spec: &str) -> error::Returns<Vec<u64>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err("census board-count spec has an empty element".into());
        }
        if let Some((k, n)) = part.split_once('x') {
            let k: u64 = k.trim().parse()?;
            let n: u64 = n.trim().parse()?;
            for _ in 0..k {
                out.push(n);
            }
        } else {
            out.push(part.parse()?);
        }
    }
    if out.is_empty() {
        return Err("census board-count spec is empty".into());
    }
    Ok(out)
}

#[inline]
fn generate_gilles_summary<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv0: std::sync::Arc<klv::Klv<L>>,
    arc_klv1: std::sync::Arc<klv::Klv<L>>,
    GamesParams {
        num_games,
        seed,
        threads,
        lean,
        quiet,
    }: GamesParams,
    min_samples: u64,
    resume: Option<String>,
) -> error::Returns<()> {
    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let num_threads = threads;

    let run_identifier = format!("gilles-summary-{}", run_stamp());

    // a resumed run starts from the summary's samples, which --min-samples
    // counts and the summary it writes holds with the new ones
    let mut full_rack_map = fash::MyHashMap::<bites::Bites, RackSum>::default();
    if let Some(path) = &resume {
        let (records, racks) = read_summary_into(
            &game_config,
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(make_reader(path)?),
            &mut full_rack_map,
        )?;
        writeln!(
            boxed_stdout_or_stderr(),
            "resuming from {path}: {records} records, {racks} racks"
        )?;
    }

    let rack_size = game_config.rack_size();
    let num_tiles: u32 = {
        let alphabet = game_config.alphabet();
        (0..alphabet.len())
            .map(|t| u32::from(alphabet.freq(t)))
            .sum()
    };

    let pool_min = (num_tiles / 4) as usize;
    let pool_max = (num_tiles as usize).saturating_sub(pool_min);
    let group_size = (2 * rack_size as usize).saturating_sub(1);
    let num_draws = 10;
    let turn_stride = 3u32;

    writeln!(
        boxed_stdout_or_stderr(),
        "gilles: rack_size={rack_size} num_tiles={num_tiles} snapshot_pool={pool_min}..={pool_max} group_size={group_size} draws={num_draws} stride={turn_stride}"
    )?;

    let num_processed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_samples = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    let mutexed = std::sync::Arc::new(std::sync::Mutex::new(GillesMutexed { full_rack_map }));
    let mutexed_tick = std::sync::Arc::new(std::sync::Mutex::new(move_picker::Periods(0)));
    let t0 = std::time::Instant::now();

    let vocab = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;

    // --min-samples: after the games, rounds of further games, each snapshot of
    // which values the next of the racks still short (at most once each),
    // passing over them as often as their mean shortfall, until none is short.
    // A snapshot takes as many as a group makes racks at most (group_size choose
    // rack_size), so a forced snapshot costs no more than a sampled one.
    let group_racks = (1..=u64::from(rack_size)).fold(1u64, |ways, i| {
        ways * (group_size as u64 - u64::from(rack_size) + i) / i
    });
    let mut forced = Vec::<bites::Bites>::new();
    let mut forced_len = 0u64;
    let forced_next = std::sync::atomic::AtomicU64::new(0);
    let mut alphabet_freqs = {
        let alphabet = game_config.alphabet();
        (0..alphabet.len())
            .map(|t| alphabet.freq(t))
            .collect::<Vec<u8>>()
    };
    let mut full_rack_tally = vec![0u8; alphabet_freqs.len()];
    let mut forced_exchange_buffer = Vec::with_capacity(rack_size as usize);
    for round in 0u64.. {
        let forcing = round > 0;
        let forced_racks = &forced;
        let forced_cursor = &forced_next;
        std::thread::scope(|s| -> error::Returns<()> {
            let mut threads = vec![];
            for _ in 0..num_threads {
                let game_config = std::sync::Arc::clone(&game_config);
                let arc_klv0 = std::sync::Arc::clone(&arc_klv0);
                let arc_klv1 = std::sync::Arc::clone(&arc_klv1);
                let num_processed_games = std::sync::Arc::clone(&num_processed_games);
                let completed_games = std::sync::Arc::clone(&completed_games);
                let completed_samples = std::sync::Arc::clone(&completed_samples);
                let mutexed = std::sync::Arc::clone(&mutexed);
                let mutexed_tick = std::sync::Arc::clone(&mutexed_tick);
                let run_identifier = run_identifier.clone();
                threads.push(s.spawn(move || -> error::Returns<()> {
                    let graphs = vocab;
                    let mut move_generator = BulkGenerator::new(&game_config, lean);
                    let mut game_state = game_state::GameState::new(&game_config);
                    let alphabet = game_config.alphabet();
                    let num_letters = alphabet.len() as usize;
                    let base_freqs = (0..alphabet.len())
                        .map(|t| alphabet.freq(t))
                        .collect::<Vec<u8>>();

                    let mut cand_tally = vec![0u8; num_letters];
                    let mut best_group_tally = vec![0u8; num_letters];
                    let mut rack_tally = vec![0u8; num_letters];
                    let mut unseen_pool = Vec::<u8>::new();
                    let mut exchange_buffer = Vec::with_capacity(rack_size as usize);
                    let mut thread_map = fash::MyHashMap::<bites::Bites, RackSum>::default();
                    let mut final_scores = vec![0; game_config.num_players() as usize];

                    let ln_fact = {
                        let mut v = vec![0.0f64; num_tiles as usize + 1];
                        for i in 2..v.len() {
                            v[i] = v[i - 1] + (i as f64).ln();
                        }
                        v
                    };
                    let ln_choose = |n: usize, k: usize| -> f64 {
                        if k > n {
                            f64::NEG_INFINITY
                        } else {
                            ln_fact[n] - ln_fact[k] - ln_fact[n - k]
                        }
                    };

                    loop {
                        if forcing
                            && forced_cursor.load(std::sync::atomic::Ordering::Relaxed)
                                >= forced_len
                        {
                            break;
                        }
                        let num_prior_games =
                            num_processed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if !forcing && num_prior_games >= num_games {
                            num_processed_games.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }

                        let mut rng = GameRng::from_stream(seed, num_prior_games);
                        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);

                        let mut turn_idx = 0u32;
                        let mut base_turn: Option<u32> = None;
                        while !game_state.bag.is_empty() {
                            let board_tiles_count =
                                game_state.board_tiles.iter().filter(|&&t| t != 0).count();

                            let pool_count = (num_tiles as usize).saturating_sub(board_tiles_count);
                            if pool_count < pool_min {
                                // the unseen pool cannot grow as tiles are placed
                                break;
                            }

                            let at_snapshot = pool_count <= pool_max
                                && board_tiles_count > 0
                                && (turn_idx - *base_turn.get_or_insert(turn_idx))
                                    .is_multiple_of(turn_stride);
                            if at_snapshot && forcing {
                                // a block of the racks still short, consecutive
                                // and so each at most once on this board
                                let board_snapshot = movegen::BoardSnapshot::new(
                                    &game_state.board_tiles,
                                    &game_config,
                                    graphs,
                                    if game_state.turn == 0 {
                                        &arc_klv0
                                    } else {
                                        &arc_klv1
                                    },
                                );
                                let block = (forced_racks.len() as u64).min(group_racks);
                                let start = forced_cursor
                                    .fetch_add(block, std::sync::atomic::Ordering::Relaxed);
                                for i in start..(start + block).min(forced_len) {
                                    let rack =
                                        &forced_racks[(i % forced_racks.len() as u64) as usize];
                                    move_generator.gen_moves_unfiltered(
                                        &movegen::GenMovesParams {
                                            board_snapshot: &board_snapshot,
                                            rack,
                                            max_gen: 1,
                                            num_exchanges_by_this_player: 0,
                                            pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                            dynamic_leaves: None,
                                        },
                                    )?;
                                    let millipoints =
                                        i64::from(move_generator.plays()[0].equity.raw());
                                    pool_one(&mut thread_map, rack, millipoints);
                                    completed_samples
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            } else if at_snapshot {
                                let group_src: &[u8] = &base_freqs;
                                let num_unseen =
                                    group_src.iter().map(|&c| c as usize).sum::<usize>();
                                if num_unseen >= group_size {
                                    unseen_pool.clear();
                                    for (tile, &c) in group_src.iter().enumerate() {
                                        for _ in 0..c {
                                            unseen_pool.push(tile as u8);
                                        }
                                    }

                                    let mut best_lnp = f64::INFINITY;
                                    for _ in 0..num_draws {
                                        for i in 0..group_size {
                                            let j = rng.random_range(i..unseen_pool.len());
                                            unseen_pool.swap(i, j);
                                        }
                                        cand_tally.iter_mut().for_each(|m| *m = 0);
                                        for &t in &unseen_pool[..group_size] {
                                            cand_tally[t as usize] += 1;
                                        }
                                        let mut lnp = 0.0f64;
                                        for (tile, &k) in cand_tally.iter().enumerate() {
                                            if k > 0 {
                                                lnp +=
                                                    ln_choose(group_src[tile] as usize, k as usize);
                                            }
                                        }
                                        if lnp < best_lnp {
                                            best_lnp = lnp;
                                            best_group_tally.clone_from(&cand_tally);
                                        }
                                    }

                                    let board_snapshot = movegen::BoardSnapshot::new(
                                        &game_state.board_tiles,
                                        &game_config,
                                        graphs,
                                        if game_state.turn == 0 {
                                            &arc_klv0
                                        } else {
                                            &arc_klv1
                                        },
                                    );
                                    rack_tally.clone_from(&best_group_tally);
                                    let move_generator = &mut move_generator;
                                    let thread_map = &mut thread_map;
                                    let completed_samples = &completed_samples;
                                    let mut failure = None;
                                    generate_exchanges(&mut ExchangeEnv {
                                        found_exchange_move: |rack_bytes: &[u8]| {
                                            if failure.is_some() {
                                                return;
                                            }
                                            if let Err(e) = move_generator.gen_moves_unfiltered(
                                                &movegen::GenMovesParams {
                                                    board_snapshot: &board_snapshot,
                                                    rack: rack_bytes,
                                                    max_gen: 1,
                                                    num_exchanges_by_this_player: 0,
                                                    pass_policy:
                                                        movegen::PassPolicy::OnlyWhenForced,
                                                    dynamic_leaves: None,
                                                },
                                            ) {
                                                failure = Some(e);
                                                return;
                                            }
                                            let millipoints =
                                                i64::from(move_generator.plays()[0].equity.raw());
                                            pool_one(thread_map, rack_bytes, millipoints);
                                            completed_samples
                                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        },
                                        rack_tally: &mut rack_tally,
                                        min_len: rack_size,
                                        max_len: rack_size,
                                        exchange_buffer: &mut exchange_buffer,
                                    });
                                    if let Some(e) = failure {
                                        return Err(e);
                                    }
                                }
                            }

                            let board_snapshot = movegen::BoardSnapshot::new(
                                &game_state.board_tiles,
                                &game_config,
                                graphs,
                                if game_state.turn == 0 {
                                    &arc_klv0
                                } else {
                                    &arc_klv1
                                },
                            );
                            move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                                board_snapshot: &board_snapshot,
                                rack: &game_state.current_player().rack,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;

                            let play = &move_generator.plays()[0];
                            game_state.play(&game_config, &mut rng, &play.play)?;
                            let game_ended =
                                game_state.check_game_ended(&game_config, &mut final_scores)?;
                            game_state.next_turn()?;
                            turn_idx += 1;
                            if !matches!(game_ended, game_state::CheckGameEnded::NotEnded) {
                                break;
                            }
                        }
                        completed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                        let elapsed = t0.elapsed().as_secs();
                        let mut tick = mutexed_tick.lock().unwrap();
                        if !quiet && tick.update(elapsed) {
                            writeln!(
                            boxed_stdout_or_stderr(),
                            "After {elapsed} seconds, {} games, {} samples into {run_identifier}",
                            completed_games.load(std::sync::atomic::Ordering::Relaxed),
                            completed_samples.load(std::sync::atomic::Ordering::Relaxed),
                        )
                        .ok();
                        }
                    }

                    let mut g = mutexed.lock().unwrap();
                    merge_rack_map(&mut g.full_rack_map, &mut thread_map);
                    Ok(())
                }));
            }
            for thread in threads {
                match thread.join() {
                    Ok(done) => done?,
                    Err(e) => {
                        writeln!(boxed_stdout_or_stderr(), "{e:?}").ok();
                    }
                }
            }
            Ok(())
        })?;
        if min_samples == 0 {
            break;
        }
        let deficit = recompute_undersampled_racks(
            &mutexed.lock().unwrap().full_rack_map,
            &mut forced,
            RecomputeScratch {
                full_rack_tally: &mut full_rack_tally,
                alphabet_freqs: &mut alphabet_freqs,
                exchange_buffer: &mut forced_exchange_buffer,
            },
            rack_size,
            min_samples,
        )?;
        if forced.is_empty() {
            writeln!(
                boxed_stdout_or_stderr(),
                "gilles: every full rack has {min_samples} {} or more after {round} forcing {}",
                plural(min_samples, "sample", "samples"),
                plural(round, "round", "rounds")
            )?;
            break;
        }
        let passes = deficit.div_ceil(forced.len() as u64);
        forced_len = forced.len() as u64 * passes;
        forced_next.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut rng = GameRng::seed_from_u64(census_mix64(seed.wrapping_add(round)));
        for i in (1..forced.len()).rev() {
            forced.swap(i, rng.random_range(0..=i));
        }
        writeln!(
            boxed_stdout_or_stderr(),
            "gilles: forcing round {}: {} {} short of {min_samples} {} by {deficit} in all, {passes} {} over them",
            round + 1,
            forced.len(),
            plural(forced.len() as u64, "rack", "racks"),
            plural(min_samples, "sample", "samples"),
            plural(passes, "pass", "passes")
        )?;
    }

    let g = mutexed.lock().unwrap();
    let map = &g.full_rack_map;
    let mut total_millipoints = 0i64;
    let mut row_count = 0u64;
    for v in map.values() {
        total_millipoints += v.millipoints;
        row_count += v.count;
    }
    writeln!(
        boxed_stdout_or_stderr(),
        "{} records, {} unique racks",
        row_count,
        map.len()
    )?;
    let mut kv = map.iter().collect::<Vec<_>>();
    kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(b.0)));
    let mut csv_out = csv::Writer::from_path(claim_output_path(&run_identifier)?)?;
    let mut cur_rack_ser = String::new();
    csv_out.serialize(("", summary_points(total_millipoints), row_count))?;
    for (k, fv) in kv.iter() {
        cur_rack_ser.clear();
        for &tile in k.iter() {
            cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
        }
        csv_out.serialize((&cur_rack_ser, summary_points(fv.millipoints), fv.count))?;
    }
    writeln!(
        boxed_stdout_or_stderr(),
        "After {} seconds, {} games, {} samples into {run_identifier}",
        t0.elapsed().as_secs(),
        completed_games.load(std::sync::atomic::Ordering::Relaxed),
        completed_samples.load(std::sync::atomic::Ordering::Relaxed),
    )?;

    Ok(())
}

// handles the equivalent of '?', A-Z
#[inline(always)]
fn parse_rack(
    alphabet_reader: &alphabet::AlphabetReader,
    s: &str,
    v: &mut Vec<u8>,
) -> error::Returns<()> {
    alphabet_reader.set_word(s, v)
}

struct Cumulate {
    equity: f64,
    count: u64,
}

// a rack's samples in a summary: the sum of their equities, each the move
// generator's whole millipoints, so that sums add exactly however a run, its
// resumes, and resummarize split them; and their count
struct RackSum {
    millipoints: i64,
    count: u64,
}

#[inline(always)]
fn checked_rounded_millipoints(value: f64) -> error::Returns<i32> {
    let value = value.round();
    if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value) {
        Ok(value as i32)
    } else {
        Err(format!("{value} millipoints does not fit in i32").into())
    }
}

// a summary's sum, which it writes in points, back in millipoints
#[inline]
fn summary_millipoints(field: &str) -> error::Returns<i64> {
    let value = (f64::from_str(field)? * f64::from(equity::SCALE)).round();
    let least = i64::MIN as f64;
    if (least..-least).contains(&value) {
        Ok(value as i64)
    } else {
        Err(format!("{field:?} does not fit in i64 millipoints").into())
    }
}

// millipoints in points, as a summary writes a sum
#[inline]
fn summary_points(millipoints: i64) -> f64 {
    millipoints as f64 / f64::from(equity::SCALE)
}

#[inline]
fn pool_one(map: &mut fash::MyHashMap<bites::Bites, RackSum>, key: &[u8], millipoints: i64) {
    map.entry(key.into())
        .and_modify(|v| {
            v.millipoints += millipoints;
            v.count += 1;
        })
        .or_insert_with(|| RackSum {
            millipoints,
            count: 1,
        });
}

struct GillesMutexed {
    full_rack_map: fash::MyHashMap<bites::Bites, RackSum>,
}

#[inline]
fn merge_rack_map(
    dst: &mut fash::MyHashMap<bites::Bites, RackSum>,
    src: &mut fash::MyHashMap<bites::Bites, RackSum>,
) {
    for (k, v) in src.drain() {
        if v.count > 0 {
            dst.entry(k)
                .and_modify(|e| {
                    e.millipoints += v.millipoints;
                    e.count += v.count;
                })
                .or_insert(v);
        }
    }
}

// a summary's samples added to a run's full-rack map: each rack's equity sum
// and count, its tiles in the order a run keeps them, its totals line (the
// empty rack) skipped; a rack that is not full is refused, since forcing counts
// full racks only. Returns the samples and the racks read.
#[inline]
fn read_summary_into<Readable: std::io::Read>(
    game_config: &game_config::GameConfig,
    mut csv_in: csv::Reader<Readable>,
    full_rack_map: &mut fash::MyHashMap<bites::Bites, RackSum>,
) -> error::Returns<(u64, usize)> {
    let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
    let rack_size = game_config.rack_size() as usize;
    let mut rack_bytes = Vec::new();
    let mut records = 0u64;
    let mut racks = 0usize;
    // each line read into the one record
    let mut record = csv::StringRecord::new();
    while csv_in.read_record(&mut record)? {
        if record.len() < 3 {
            return Err("a summary line has fewer than 3 fields".into());
        }
        parse_rack(&rack_reader, &record[0], &mut rack_bytes)?;
        if rack_bytes.is_empty() {
            continue;
        }
        if rack_bytes.len() != rack_size {
            return Err(format!(
                "the summary's {} is not a rack of {rack_size} tiles",
                &record[0]
            )
            .into());
        }
        rack_bytes.sort_unstable();
        let thing = RackSum {
            millipoints: summary_millipoints(&record[1])?,
            count: u64::from_str(&record[2])?,
        };
        records += thing.count;
        racks += 1;
        full_rack_map
            .entry(rack_bytes[..].into())
            .and_modify(|e| {
                e.millipoints += thing.millipoints;
                e.count += thing.count;
            })
            .or_insert(thing);
    }
    Ok((records, racks))
}

struct RecomputeScratch<'a> {
    full_rack_tally: &'a mut [u8],
    alphabet_freqs: &'a mut [u8],
    exchange_buffer: &'a mut Vec<u8>,
}

#[inline]
fn recompute_undersampled_racks(
    full_rack_map: &fash::MyHashMap<bites::Bites, RackSum>,
    undersampled: &mut Vec<bites::Bites>,
    scratch: RecomputeScratch<'_>,
    rack_size: u8,
    min_samples: u64,
) -> error::Returns<u64> {
    let RecomputeScratch {
        full_rack_tally,
        alphabet_freqs,
        exchange_buffer,
    } = scratch;

    undersampled.clear();
    if min_samples == 0 {
        return Ok(0);
    }
    full_rack_tally.copy_from_slice(alphabet_freqs);
    let frozen_freq: &[u8] = full_rack_tally;
    let mut remaining = Some(0u64);
    generate_exchanges(&mut ExchangeEnv {
        found_exchange_move: |rack_bytes: &[u8]| {
            let mut i = 0;
            while i < rack_bytes.len() {
                let t = rack_bytes[i] as usize;
                let mut run = 1u8;
                while i + (run as usize) < rack_bytes.len()
                    && rack_bytes[i + (run as usize)] as usize == t
                {
                    run += 1;
                }
                if run > frozen_freq[t] {
                    return;
                }
                i += run as usize;
            }
            let count = full_rack_map.get(rack_bytes).map_or(0, |c| c.count);
            if count < min_samples {
                undersampled.push(rack_bytes.into());
                remaining = remaining.and_then(|n| n.checked_add(min_samples - count));
            }
        },
        rack_tally: alphabet_freqs,
        min_len: rack_size,
        max_len: rack_size,
        exchange_buffer,
    });
    remaining.ok_or_else(|| "sample deficit does not fit in u64".into())
}

#[inline]
fn generate_summary<Readable: std::io::Read, W: std::io::Write>(
    game_config: game_config::GameConfig,
    f: Readable,
    mut csv_out: csv::Writer<W>,
    quiet: bool,
) -> error::Returns<()> {
    let mut stdout_or_stderr = boxed_stdout_or_stderr();
    let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
    let mut csv_reader = csv::ReaderBuilder::new().has_headers(false).from_reader(f);
    let mut rack_bytes = Vec::new();
    let mut full_rack_map = fash::MyHashMap::<bites::Bites, RackSum>::default();
    // playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore
    // 0       ,1     ,2   ,3   ,4   ,5    ,6         ,7          ,8    ,9     ,10            ,11
    let t0 = std::time::Instant::now();
    let mut tick_periods = move_picker::Periods(0);
    let mut row_count = 0u64;
    // each line read into the one record
    let mut record = csv::StringRecord::new();
    for record_num in 0usize.. {
        if !csv_reader.read_record(&mut record)? {
            break;
        }
        let record = &record;
        if let Err(e) = (|| -> error::Returns<()> {
            if record.len() < 11 {
                return Err("a log line has fewer than 11 fields".into());
            }
            if i16::from_str(&record[10])? > 0 {
                let millipoints = summary_millipoints(&record[9])?;
                //let score = i16::from_str(&record[5])? as i64;
                parse_rack(&rack_reader, &record[3], &mut rack_bytes)?;
                rack_bytes.sort_unstable();
                row_count += 1;
                pool_one(&mut full_rack_map, &rack_bytes[..], millipoints);
                let elapsed_time_secs = t0.elapsed().as_secs();
                if !quiet && tick_periods.update(elapsed_time_secs) {
                    writeln!(
                        stdout_or_stderr,
                        "After {elapsed_time_secs} seconds, have read {row_count} rows"
                    )?;
                }
            }
            Ok(())
        })() {
            writeln!(
                stdout_or_stderr,
                "parsing {}: {:?}: {:?}",
                record_num + 1,
                record,
                e
            )?;
        }
    }
    drop(csv_reader);
    let total_millipoints = full_rack_map.values().map(|x| x.millipoints).sum::<i64>();
    writeln!(
        stdout_or_stderr,
        "{} records, {} unique racks",
        row_count,
        full_rack_map.len()
    )?;

    let mut kv = full_rack_map.into_iter().collect::<Vec<_>>();
    kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

    let mut cur_rack_ser = String::new();
    csv_out.serialize(("", summary_points(total_millipoints), row_count))?;
    for (k, fv) in kv.iter() {
        cur_rack_ser.clear();
        for &tile in k.iter() {
            cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
        }
        csv_out.serialize((&cur_rack_ser, summary_points(fv.millipoints), fv.count))?;
    }

    Ok(())
}

struct ExchangeEnv<'a, FoundExchangeMove: FnMut(&[u8])> {
    found_exchange_move: FoundExchangeMove,
    rack_tally: &'a mut [u8],
    min_len: u8,
    max_len: u8,
    exchange_buffer: &'a mut Vec<u8>,
}

#[inline(always)]
fn generate_exchanges<FoundExchangeMove: FnMut(&[u8])>(
    env: &mut ExchangeEnv<'_, FoundExchangeMove>,
) {
    fn generate_exchanges_inner<FoundExchangeMove: FnMut(&[u8])>(
        env: &mut ExchangeEnv<'_, FoundExchangeMove>,
        idx: u8,
    ) {
        if env.exchange_buffer.len() >= env.min_len as usize {
            (env.found_exchange_move)(env.exchange_buffer);
        }
        if env.exchange_buffer.len() < env.max_len as usize {
            for i in idx as usize..env.rack_tally.len() {
                if env.rack_tally[i] > 0 {
                    env.rack_tally[i] -= 1;
                    env.exchange_buffer.push(i as u8);
                    generate_exchanges_inner(env, i as u8);
                    env.exchange_buffer.pop();
                    env.rack_tally[i] += 1;
                }
            }
        }
    }

    env.exchange_buffer.clear();
    generate_exchanges_inner(env, 0);
}

// generates neighbors of same length, same number of blanks,
// and max of one insertion and one deletion.
fn generate_neighbors<FoundNeighbor: FnMut(&[u8])>(
    freqs: &[u8],
    idx: u8,
    insed: bool,
    deled: bool,
    v: &mut Vec<u8>,
    found_neighbor: &mut FoundNeighbor,
) {
    if idx as usize >= freqs.len() {
        if insed == deled {
            found_neighbor(v);
        }
    } else {
        let ol = v.len();
        let freq = freqs[idx as usize];
        if freq > 0 {
            for _ in 1..freq {
                v.push(idx);
            }
            if idx != 0 && !deled {
                generate_neighbors(freqs, idx + 1, insed, true, v, found_neighbor);
            }
            v.push(idx);
        }
        generate_neighbors(freqs, idx + 1, insed, deled, v, found_neighbor);
        if idx != 0 && !insed {
            v.push(idx);
            generate_neighbors(freqs, idx + 1, true, deled, v, found_neighbor);
        }
        v.truncate(ol);
    }
}

#[inline]
fn resummarize_summaries<const SORT_MODE: char, Readable: std::io::Read, W: std::io::Write>(
    game_config: game_config::GameConfig,
    mut csv_in: csv::Reader<Readable>,
    mut csv_out: csv::Writer<W>,
    quiet: bool,
) -> error::Returns<()> {
    let mut stdout_or_stderr = boxed_stdout_or_stderr();
    let mut rack_bytes = Vec::new();
    let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
    let mut full_rack_map = fash::MyHashMap::<bites::Bites, Cumulate>::default();
    // a playability file's losses, if its lines carry them (all lines alike):
    // each word's own loss and move loss, summed, and each rack's, counted once
    // for each file it appears in (every word of the rack there shows it), each
    // file starting at its totals line; in millipoints, except move losses, in
    // points
    let playability = SORT_MODE != 'a';
    let mut fields = None;
    // a rack summary's sums (the rack mode), exactly
    let mut rack_sums = fash::MyHashMap::<bites::Bites, RackSum>::default();
    let mut word_loss = fash::MyHashMap::<bites::Bites, i64>::default();
    let mut rack_loss = fash::MyHashMap::<bites::Bites, i64>::default();
    let mut move_loss = fash::MyHashMap::<bites::Bites, f64>::default();
    let mut racks_in_file = fash::MyHashSet::<bites::Bites>::default();
    let mut key = Vec::new();
    let millipoints = summary_millipoints;
    let t0 = std::time::Instant::now();
    let mut tick_periods = move_picker::Periods(0);
    // each line read into the one record, counted from 1
    let mut record = csv::StringRecord::new();
    for rows_read in 1u64.. {
        let read = csv_in.read_record(&mut record);
        if matches!(read, Ok(false)) {
            break;
        }
        let elapsed_time_secs = t0.elapsed().as_secs();
        if !quiet && tick_periods.update(elapsed_time_secs) {
            writeln!(
                stdout_or_stderr,
                "After {elapsed_time_secs} seconds, have read {rows_read} rows"
            )?;
        }
        read?;
        if record.len() < 3 {
            return Err("a summary line has fewer than 3 fields".into());
        }
        let width = *fields.get_or_insert(record.len());
        if playability && (record.len() != width || ![3, 6].contains(&width)) {
            return Err(format!(
                "a playability line has {} fields, the first {width}: 3, or 6 with its losses",
                record.len()
            )
            .into());
        }
        parse_rack(&rack_reader, &record[0], &mut rack_bytes)?;
        let count = u64::from_str(&record[2])?;
        if playability {
            let thing = Cumulate {
                equity: f64::from_str(&record[1])?,
                count,
            };
            full_rack_map
                .entry(rack_bytes[..].into())
                .and_modify(|e| {
                    e.equity += thing.equity;
                    e.count += thing.count;
                })
                .or_insert(thing);
        } else {
            let thing = RackSum {
                millipoints: summary_millipoints(&record[1])?,
                count,
            };
            rack_sums
                .entry(rack_bytes[..].into())
                .and_modify(|e| {
                    e.millipoints += thing.millipoints;
                    e.count += thing.count;
                })
                .or_insert(thing);
        }
        if playability && width == 6 {
            if rack_bytes.is_empty() {
                racks_in_file.clear();
            } else {
                *word_loss.entry(rack_bytes[..].into()).or_default() += millipoints(&record[3])?;
                *move_loss.entry(rack_bytes[..].into()).or_default() += f64::from_str(&record[5])?;
                key.clear();
                key.extend_from_slice(&rack_bytes);
                key.sort_unstable();
                if racks_in_file.insert(key[..].into()) {
                    *rack_loss.entry(key[..].into()).or_default() += millipoints(&record[4])?;
                }
            }
        }
    }
    drop(csv_in);
    let losses = playability && fields == Some(6);
    let points = |millipoints: i64| millipoints as f64 / f64::from(equity::SCALE);

    full_rack_map.remove([][..].into());
    rack_sums.remove([][..].into());

    if !playability {
        let mut total_millipoints = 0i64;
        let mut row_count = 0;
        for x in rack_sums.values() {
            total_millipoints += x.millipoints;
            row_count += x.count;
        }
        writeln!(
            stdout_or_stderr,
            "{} records, {} unique racks",
            row_count,
            rack_sums.len()
        )?;
        let mut kv = rack_sums.into_iter().collect::<Vec<_>>();
        kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
        let mut cur_rack_ser = String::new();
        csv_out.serialize(("", summary_points(total_millipoints), row_count))?;
        for (k, fv) in kv.iter() {
            cur_rack_ser.clear();
            for &tile in k.iter() {
                cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
            }
            csv_out.serialize((&cur_rack_ser, summary_points(fv.millipoints), fv.count))?;
        }
        return Ok(());
    }

    let mut total_equity = 0.0;
    let mut row_count = 0;
    for x in full_rack_map.values() {
        total_equity += x.equity;
        row_count += x.count;
    }

    writeln!(
        stdout_or_stderr,
        "{} records, {} unique racks",
        row_count,
        full_rack_map.len()
    )?;

    let mut kv = full_rack_map.into_iter().collect::<Vec<_>>();
    match SORT_MODE {
        'a' => kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0))),
        'p' => kv.sort_unstable_by(|a, b| {
            a.0.len().cmp(&b.0.len()).then_with(|| {
                b.1.equity
                    .total_cmp(&a.1.equity)
                    .then_with(|| a.0.cmp(&b.0))
            })
        }),
        'P' => kv.sort_unstable_by(|a, b| {
            b.1.equity
                .total_cmp(&a.1.equity)
                .then_with(|| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)))
        }),
        _ => unimplemented!(),
    }

    let mut cur_rack_ser = String::new();
    if losses {
        csv_out.serialize((
            "",
            total_equity,
            row_count,
            points(word_loss.values().sum()),
            points(rack_loss.values().sum()),
            move_loss.values().sum::<f64>(),
        ))?;
    } else {
        csv_out.serialize(("", total_equity, row_count))?;
    }
    for (k, fv) in kv.iter() {
        cur_rack_ser.clear();
        for &tile in k.iter() {
            cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
        }
        if losses {
            key.clear();
            key.extend_from_slice(k);
            key.sort_unstable();
            csv_out.serialize((
                &cur_rack_ser,
                fv.equity,
                fv.count,
                points(word_loss.get(k).copied().unwrap_or(0)),
                points(rack_loss.get(&key[..]).copied().unwrap_or(0)),
                move_loss.get(k).copied().unwrap_or(0.0),
            ))?;
        } else {
            csv_out.serialize((&cur_rack_ser, fv.equity, fv.count))?;
        }
    }

    Ok(())
}

// https://doi.org/10.1145/2714064.2660195
// https://prng.di.unimi.it/splitmix64.c
#[inline]
const fn census_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn endgame_leave_value(game_config: &game_config::GameConfig, tally: &[u8]) -> i32 {
    let alphabet = game_config.alphabet();
    let held: i32 = tally
        .iter()
        .enumerate()
        .map(|(t, &n)| i32::from(n) * i32::from(alphabet.score(t as u8)))
        .sum();
    -equity::ENDGAME_PENALTY_BASE - 2 * held * equity::SCALE
}

#[inline]
fn play_out_bonus(game_config: &game_config::GameConfig, unseen_tally: &[u8], rack: &[u8]) -> i32 {
    let alphabet = game_config.alphabet();
    let mut left: i32 = unseen_tally
        .iter()
        .enumerate()
        .map(|(t, &n)| i32::from(n) * i32::from(alphabet.score(t as u8)))
        .sum();
    for &t in rack {
        left -= i32::from(alphabet.score(t));
    }
    2 * left * equity::SCALE
}

type SheetCacheSlot = std::sync::Mutex<Option<(Vec<i32>, Vec<u8>)>>;

#[inline]
fn census_sheet_reuse_plan(board_counts: &[u64]) -> error::Returns<(Vec<usize>, usize)> {
    let gens = board_counts.len();
    let mut live_after = vec![0usize; gens];
    let (mut later_max, mut cache_len) = (0, 0);
    for (g, &count) in board_counts.iter().enumerate().rev() {
        let count = usize::try_from(count)?;
        live_after[g] = later_max;
        cache_len = cache_len.max(count.min(later_max));
        later_max = later_max.max(count);
    }
    Ok((live_after, cache_len))
}

#[inline]
fn census_klv2_bytes(
    lat: &census::MultisetLattice,
    value_mp: &dyn Fn(usize) -> f64,
    baseline_mp: f64,
    is_valued: &dyn Fn(usize) -> bool,
    full: bool,
) -> error::Returns<(Vec<u8>, usize)> {
    let rack_size = lat.rack_size();

    let max_keep = if full {
        rack_size
    } else {
        rack_size.saturating_sub(1)
    };
    // each valued multiset of 1 to max_keep tiles, as its tiles in order, the
    // words already sorted: a word, then the words adding a tile no lower than
    // its last, a tile at a time (the empty one is the baseline, a full rack
    // kept only when full)
    struct Walk<'a> {
        lat: &'a census::MultisetLattice,
        value_mp: &'a dyn Fn(usize) -> f64,
        baseline_mp: f64,
        is_valued: &'a dyn Fn(usize) -> bool,
        max_keep: usize,
        tally: Vec<u8>,
        word: Vec<u8>,
        words: Vec<bites::Bites>,
        values: Vec<f32>,
    }
    impl Walk<'_> {
        fn from(&mut self, low: usize) -> error::Returns<()> {
            for t in low..self.tally.len() {
                self.tally[t] += 1;
                self.word.push(t as u8);
                let idx = self.lat.rank(&self.tally)? as usize;
                if (self.is_valued)(idx) {
                    let pts = ((self.value_mp)(idx) - self.baseline_mp) / f64::from(equity::SCALE);
                    self.words.push(self.word[..].into());
                    if !pts.is_finite() || pts.abs() > f64::from(f32::MAX) {
                        return Err(format!("leave at {idx} does not fit in f32").into());
                    }
                    self.values.push(pts as f32);
                }
                if self.word.len() < self.max_keep {
                    self.from(t)?;
                }
                self.word.pop();
                self.tally[t] -= 1;
            }
            Ok(())
        }
    }
    let mut walk = Walk {
        lat,
        value_mp,
        baseline_mp,
        is_valued,
        max_keep,
        tally: vec![0u8; lat.num_letters()],
        word: Vec::with_capacity(max_keep),
        words: Vec::new(),
        values: Vec::new(),
    };
    if max_keep > 0 {
        walk.from(0)?;
    }
    let leaves_kwg = build::build(
        build::BuildContent::DawgOnly,
        build::BuildLayout::Wolges,
        build::BuildOrder::Sorted,
        &walk.words,
    )?;
    let leave_values = walk.values;
    let mut bin = vec![0u8; 2 * 4 + leaves_kwg.len() + leave_values.len() * 4];
    let mut w = 0;
    bin[w..w + 4].copy_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
    w += 4;
    bin[w..w + leaves_kwg.len()].copy_from_slice(&leaves_kwg);
    w += leaves_kwg.len();
    bin[w..w + 4].copy_from_slice(&u32::try_from(leave_values.len())?.to_le_bytes());
    w += 4;
    for v in &leave_values[..] {
        bin[w..w + 4].copy_from_slice(&v.to_le_bytes());
        w += 4;
    }
    assert_eq!(w, bin.len());
    Ok((bin, leave_values.len()))
}

struct CensusParams {
    board_counts: Vec<u64>,
    seed: Option<u64>,
    threads: usize,
    resume: Option<String>,
    min_boards: u64,
    keep_state: bool,
    continue_state: Option<String>,
    full: bool,
    completion_weights: bool,
    per_board_centering: bool,
    quiet: bool,
}

// where a census stands after its generations, as --keep-state writes it and
// --continue reads it, every number low byte first: the number of letters and
// the rack size, a byte each; the tiles' counts, a byte a letter; the seed and
// the generations run, u64s; then runs of one value a multiset, in the
// lattice's order: i32s (the leaves a next generation values its boards with,
// in thousandths of a point), f64s (each leave before its rounding to them,
// which the census writes), and bytes (1 if a generation valued it, else 0).
// The runs fill the rest, so their size gives the number of multisets, which
// must be the lattice's.
struct CensusState {
    num_letters: usize,
    rack_size: usize,
    freqs: Vec<u8>,
    seed: u64,
    gens: u64,
    leave: Vec<i32>,
    exact: Vec<f64>,
    ever: Vec<bool>,
}

#[inline]
fn census_state_bytes(st: &CensusState) -> Vec<u8> {
    let n = st.leave.len();
    let mut bin = Vec::with_capacity(2 + st.freqs.len() + 8 + 8 + n * 13);
    bin.extend([st.num_letters as u8, st.rack_size as u8]);
    bin.extend_from_slice(&st.freqs);
    bin.extend_from_slice(&st.seed.to_le_bytes());
    bin.extend_from_slice(&st.gens.to_le_bytes());
    for v in &st.leave {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    for v in &st.exact {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    bin.extend(st.ever.iter().map(|&v| u8::from(v)));
    bin
}

#[inline]
fn census_state_from_bytes(bytes: &[u8], what: &str) -> error::Returns<CensusState> {
    fn take<'a>(
        bytes: &'a [u8],
        at: &mut usize,
        len: usize,
        what: &str,
    ) -> error::Returns<&'a [u8]> {
        let s = at
            .checked_add(len)
            .and_then(|end| bytes.get(*at..end))
            .ok_or_else(|| format!("{what} ends early: not a whole census state"))?;
        *at += len;
        Ok(s)
    }
    fn word(bytes: &[u8], at: &mut usize, what: &str) -> error::Returns<u64> {
        Ok(u64::from_le_bytes(take(bytes, at, 8, what)?.try_into()?))
    }
    let mut at = 0;
    let num_letters = take(bytes, &mut at, 1, what)?[0] as usize;
    let rack_size = take(bytes, &mut at, 1, what)?[0] as usize;
    let freqs = take(bytes, &mut at, num_letters, what)?.to_vec();
    let seed = word(bytes, &mut at, what)?;
    let gens = word(bytes, &mut at, what)?;
    // the bytes each multiset takes across the runs
    let per = 4 + 8 + 1;
    let rest = bytes.len() - at;
    if !rest.is_multiple_of(per) {
        return Err(format!("{what} is not a whole census state").into());
    }
    let n = rest / per;
    let leave = take(bytes, &mut at, n * 4, what)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let exact = take(bytes, &mut at, n * 8, what)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let ever = take(bytes, &mut at, n, what)?
        .iter()
        .map(|&v| v != 0)
        .collect();
    Ok(CensusState {
        num_letters,
        rack_size,
        freqs,
        seed,
        gens,
        leave,
        exact,
        ever,
    })
}

// a generation snapshot's means before their rounding to whole millipoints,
// written beside it: one f64 a leave, low byte first, for the leaves the
// snapshot holds (each multiset of 1 to rack_size tiles a generation up to it
// valued) in the lattice's order. --resume reads them back, so that a leave no
// later generation values is written as one unbroken run writes it.
#[inline]
fn census_means_path(snapshot: &str) -> String {
    format!(
        "{}.means",
        snapshot.strip_suffix(".klv2").unwrap_or(snapshot)
    )
}

#[inline]
fn census_means_bytes(lat: &census::MultisetLattice, ever: &[bool], exact: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for idx in (lat.size_start(1)..lat.len()).filter(|&idx| ever[idx]) {
        bytes.extend_from_slice(&exact[idx].to_le_bytes());
    }
    bytes
}

// the means census_means_bytes wrote, read into exact at the leaves ever marks
#[inline]
fn census_means_from_bytes(
    lat: &census::MultisetLattice,
    ever: &[bool],
    bytes: &[u8],
    exact: &mut [f64],
    what: &str,
) -> error::Returns<()> {
    let held = (lat.size_start(1)..lat.len()).filter(|&idx| ever[idx]);
    let num_held = held.clone().count();
    if bytes.len() != num_held * 8 {
        return Err(format!(
            "{what} holds {} bytes, not 8 for each of the snapshot's {num_held} leaves",
            bytes.len()
        )
        .into());
    }
    for (idx, value) in held.zip(bytes.as_chunks::<8>().0) {
        exact[idx] = f64::from_le_bytes(*value);
    }
    Ok(())
}

// a board's means added into the census's sums and counts, each less the
// board's own fresh-rack mean (the empty leave's) when centering: how many
// multisets it values for the first time
#[inline]
fn sum_census_board(
    means: &[i32],
    empty_rank: usize,
    per_board_centering: bool,
    sums: &mut [i64],
    counts: &mut [u64],
) -> u64 {
    let empty = means[empty_rank];
    let baseline = if per_board_centering && empty != census::UNPLAYABLE.raw() {
        i64::from(empty)
    } else {
        0
    };
    let mut newly_valued = 0;
    for ((sum, count), &mean) in sums.iter_mut().zip(counts).zip(means) {
        if mean != census::UNPLAYABLE.raw() {
            newly_valued += u64::from(*count == 0);
            *sum += i64::from(mean) - baseline;
            *count += 1;
        }
    }
    newly_valued
}

// the fewest boards that any full rack the tiles can deal is valued on
#[inline]
fn least_full_rack_boards(
    lat: &census::MultisetLattice,
    cnt: &[u64],
    freqs: &[u8],
) -> error::Returns<u64> {
    let mut tally = vec![0u8; lat.num_letters()];
    let mut least = None::<u64>;
    for (idx, &c) in cnt.iter().enumerate().skip(lat.full_rack_start()) {
        lat.unrank_into(idx, &mut tally)?;
        if tally.iter().zip(freqs).all(|(&have, &freq)| have <= freq) {
            least = Some(least.map_or(c, |l| l.min(c)));
        }
    }
    Ok(least.unwrap_or(0))
}

// how many boards the last generation adds when its least-covered full rack has
// `least` of the `min_boards` it wants after `boards`: as many as that rack's
// rate says it needs and at least one a thread, but never more than have been
// run, since a rate read off a rack seen on few boards (or none) is rough, and
// the next round reads it again off twice the boards
#[inline]
fn census_more_boards(boards: u64, least: u64, min_boards: u64, threads: u64) -> u64 {
    if least >= min_boards {
        return 0;
    }
    let want =
        (u128::from(boards) * u128::from(min_boards - least)).div_ceil(u128::from(least.max(1)));
    (want.min(u128::from(boards)) as u64).max(threads)
}

// the multisets of up to a rack the tiles can make at all, each letter at most
// its freq: by size, the coefficients of a product of one polynomial a letter
#[inline]
fn census_possible_multisets(freqs: &[u8], rack_size: usize) -> usize {
    let mut ways = vec![0usize; rack_size + 1];
    ways[0] = 1;
    for &freq in freqs {
        for size in (1..=rack_size).rev() {
            for k in 1..=(freq as usize).min(size) {
                ways[size] += ways[size - k];
            }
        }
    }
    ways.iter().sum()
}

// the order the threads take the boards from `from` up to `to` in, the emptiest
// first: a board's tiles down rise with its number modulo the window's width
// (span), and a board with fewer leaves a bigger pool, which costs more, so the
// threads end together. starts[r] counts the boards taken before those of
// remainder r
struct BoardOrder {
    from: u64,
    span: u64,
    starts: Vec<u64>,
}

impl BoardOrder {
    fn new(from: u64, to: u64, span: u64) -> Self {
        let mut starts = Vec::with_capacity(span as usize + 1);
        let mut taken = 0;
        for r in 0..span {
            starts.push(taken);
            let first = from + (r + span - from % span) % span;
            if first < to {
                taken += (to - 1 - first) / span + 1;
            }
        }
        starts.push(taken);
        Self { from, span, starts }
    }

    // the board taken k-th
    fn board(&self, k: u64) -> u64 {
        let r = self.starts.partition_point(|&s| s <= k) as u64 - 1;
        let first = self.from + (r + self.span - self.from % self.span) % self.span;
        first + (k - self.starts[r as usize]) * self.span
    }
}

#[inline]
fn resume_snapshot_leaves<L: kwg::Node>(
    lat: &census::MultisetLattice,
    bytes: &[u8],
    resume_klv: &klv::Klv<L>,
    rack_size: usize,
    tally_buf: &mut [u8],
    (leave_cur, ever): (&mut [i32], &mut [bool]),
) -> error::Returns<()> {
    for (leave, _) in klv::read_leaves_alloc::<L>(bytes)? {
        if leave.len() > rack_size {
            continue;
        }
        tally_buf.fill(0);
        for &tile in leave.iter() {
            tally_buf[tile as usize] += 1;
        }
        let idx = lat.rank(tally_buf)? as usize;
        leave_cur[idx] = resume_klv.leave_value_from_tally(tally_buf).raw();
        ever[idx] = true;
    }
    Ok(())
}

#[inline]
fn generate_census_leaves<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv0: std::sync::Arc<klv::Klv<L>>,
    arc_klv1: std::sync::Arc<klv::Klv<L>>,
    CensusParams {
        board_counts,
        seed,
        threads,
        resume,
        min_boards,
        keep_state,
        continue_state,
        full,
        completion_weights,
        per_board_centering,
        quiet,
    }: CensusParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let t0 = std::time::Instant::now();
    let alphabet = game_config.alphabet();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let num_tiles: usize = (0..alphabet.len()).map(|t| alphabet.freq(t) as usize).sum();
    let racks_tiles = game_config.num_players() as usize * rack_size;

    let pool_max = num_tiles.saturating_sub(racks_tiles);
    let pool_min = racks_tiles + 1;
    let low_tiles = num_tiles.saturating_sub(pool_max);
    let high_tiles = num_tiles.saturating_sub(pool_min);
    // the boards' targets repeat with this period (target, below)
    let board_span = if high_tiles <= low_tiles {
        1
    } else {
        (high_tiles - low_tiles + 1) as u64
    };

    // --continue: the generations given, after those of the census that wrote
    // the state, as if they had ended that census's own spec: its seed, its
    // leaves, and which of them its generations valued
    let continued = match &continue_state {
        Some(path) => {
            if path.ends_with(".part") {
                wolges::return_error!(format!("{path} is a part file, not a census state"))
            }
            let st = census_state_from_bytes(&read_input(path)?, path)?;
            writeln!(
                boxed_stdout_or_stderr(),
                "census: continuing {path}: {} {} done, {} more, seed {}",
                st.gens,
                plural(st.gens, "generation", "generations"),
                board_counts.len(),
                continued_seed(seed, st.seed)
            )?;
            Some(st)
        }
        None => None,
    };
    // the generations a continued census has done stand first in its spec, with
    // no boards, so that the next one is numbered as the one it follows
    let resumed_gens = usize::try_from(continued.as_ref().map_or(0, |st| st.gens))?;
    let (board_counts, seed) = match &continued {
        Some(st) => {
            let mut counts = Vec::new();
            counts.try_reserve_exact(
                resumed_gens
                    .checked_add(board_counts.len())
                    .ok_or("too many census generations")?,
            )?;
            counts.resize(resumed_gens, 0);
            counts.extend(board_counts);
            (counts, Some(continued_seed(seed, st.seed)))
        }
        None => (board_counts, seed),
    };

    let gens = board_counts.len();

    let max_boards = board_counts.iter().copied().max().unwrap_or(1).max(1);
    let multigen = gens > 1;

    let sheet_reuse = multigen;

    let (live_after, sheet_cache_len) = census_sheet_reuse_plan(&board_counts)?;

    let sheet_cache_len = if sheet_reuse { sheet_cache_len } else { 0 };

    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let empty_rank = lat.rank(&vec![0u8; num_letters])? as usize;
    writeln!(
        boxed_stdout_or_stderr(),
        "census: lattice {} leaves (letters {num_letters}, rack_size {rack_size}), \
         window [{low_tiles},{high_tiles}] of {num_tiles} tiles",
        lat.len(),
    )?;

    let add_table = {
        let t = std::time::Instant::now();
        let at = census::AddTable::new_with_threads(&lat, threads).with_letter_passes(threads);
        writeln!(
            boxed_stdout_or_stderr(),
            "census: add-table {} rows x {num_letters} letters built in {:?}",
            lat.full_rack_start(),
            t.elapsed(),
        )?;
        at
    };

    // from a pool of this many unseen tiles, the superset-sum pass (one sweep
    // of the lattice a letter, whatever the pool) apportions faster than
    // pushing each drawable rack into its subracks, which costs more the more
    // racks the pool can deal. Both give the same values; the crossover was
    // timed on the english tiles.
    let zeta_pool_min = 36;

    // up to this many multisets, filling every rack's best from the words each
    // spells beats searching each rack's splits. The cutoff sits between the
    // lattices of the 27 to 29 letter alphabets, where it was timed faster, and
    // the 33 letter ones, where it was slower. Both give the same values.
    let scatter = lat.len() <= 12_000_000;

    let base_freqs: Vec<u8> = (0..alphabet.len()).map(|t| alphabet.freq(t)).collect();

    let seed = seed_or_random(seed)?;

    // each multiset's leave from klv0, from one walk of its leaves
    let mut leave_cur = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave_cur, &arc_klv0);
    let mut tally_buf = vec![0u8; num_letters];

    let (start_gen, census_run_epoch, resumed) = if let Some(path) = resume {
        let Some((rid, num)) = census_snapshot_name(&path) else {
            wolges::return_error!(format!(
                "--resume wants a census-gen-<stamp>-<generation>.klv2 snapshot, got {path}"
            ))
        };
        // a snapshot is a klv2 file, its leaves' graph a kwg's
        let mut bytes = read_input(&path)?;
        klv::repack_in_place::<kwg::Node22, L>(&mut bytes)?;
        let resume_klv = klv::Klv::<L>::from_bytes_alloc(&bytes)?;
        game_config.check_klv(&resume_klv)?;
        // the snapshot holds every leave its generation or an earlier one
        // valued: those take its values and count as valued, and every other
        // multiset keeps leave0's value, all as in one unbroken run
        let mut ever = lat.dense(false)?;
        resume_snapshot_leaves(
            &lat,
            &bytes,
            &resume_klv,
            rack_size,
            &mut tally_buf,
            (&mut leave_cur, &mut ever),
        )?;
        let mut exact = leave_cur.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let means = census_means_path(&path);
        match read_input(&means) {
            Ok(bytes) => census_means_from_bytes(&lat, &ever, &bytes, &mut exact, &means)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => writeln!(
                boxed_stdout_or_stderr(),
                "census: no {means}: a leave no later generation values is written in the snapshot's whole millipoints"
            )?,
            Err(e) => return Err(e.into()),
        }
        writeln!(
            boxed_stdout_or_stderr(),
            "census: resuming from {path} (gen {num} done) -> starting gen {}",
            num + 1
        )?;
        (num, rid, Some((ever, exact)))
    } else if let Some(st) = continued {
        // a continued census values its boards with the stored leaves, on the
        // same lattice and tiles, and writes the stored means where none of its
        // own generations values a multiset
        if st.num_letters != num_letters || st.rack_size != rack_size || st.freqs != base_freqs {
            return Err("the census state is of other tiles or another rack size".into());
        }
        if st.leave.len() != lat.len() {
            return Err(format!(
                "the census state holds {} multisets, not the lattice's {}",
                st.leave.len(),
                lat.len()
            )
            .into());
        }
        leave_cur.copy_from_slice(&st.leave);
        (resumed_gens, run_stamp(), Some((st.ever, st.exact)))
    } else {
        (0, run_stamp(), None)
    };
    let (resumed_ever, resumed_exact) = resumed.unzip();
    let apportion = if completion_weights {
        writeln!(
            boxed_stdout_or_stderr(),
            "census: weighting draws after setting aside each leave",
        )?;
        census::apportion_fused_completions::<i64>
    } else {
        census::apportion_fused::<i64>
    };
    let apportion_wide = if completion_weights {
        census::apportion_fused_completions::<i128>
    } else {
        census::apportion_fused::<i128>
    };
    if per_board_centering {
        writeln!(
            boxed_stdout_or_stderr(),
            "census: centering leaves on each board"
        )?;
    }

    if start_gen >= gens {
        writeln!(
            boxed_stdout_or_stderr(),
            "census: {start_gen} of {gens} {} done, none left to run",
            plural(gens as u64, "generation", "generations"),
        )?;
        return Ok(());
    }

    // the leaves as the means found them, before the rounding to whole
    // millipoints the next generation plays with: what the census writes
    let leave_exact = std::sync::Mutex::new(
        resumed_exact.unwrap_or_else(|| leave_cur.iter().map(|&v| f64::from(v)).collect()),
    );
    // each multiset's best leave among its subsets, where every board that
    // scatters starts: the same for a generation's boards, so worked out once a
    // generation
    let leave_max_lock = std::sync::RwLock::new(if scatter {
        let mut leave_max = lat.dense(0i32)?;
        census::subset_max_transform(&lat, &add_table, &leave_cur, &mut leave_max);
        leave_max
    } else {
        Vec::new()
    });
    let leave_lock = std::sync::RwLock::new(leave_cur);

    let num_threads = threads.max(1).min(usize::try_from(max_boards)?);

    let lat_len = lat.len();

    let globally_possible_count = census_possible_multisets(&base_freqs, rack_size);
    let next_board = std::sync::atomic::AtomicU64::new(0);
    // --min-boards: the last generation's board count, which its top-up raises,
    // and whether the threads go on sampling
    let last_boards = std::sync::atomic::AtomicU64::new(board_counts[gens - 1]);
    let more_boards = std::sync::atomic::AtomicBool::new(false);

    // each multiset's sum of its boards' means, whole millipoints each, and its
    // count, for the generation running; the boards it has done, and how many
    // multisets it has valued; and whether any generation valued each
    let shared = std::sync::Mutex::new((
        vec![0i64; lat_len],
        vec![0u64; lat_len],
        0u64,
        0u64,
        if multigen {
            resumed_ever.unwrap_or_else(|| vec![false; lat_len])
        } else {
            Vec::new()
        },
    ));

    let barrier = std::sync::Barrier::new(num_threads);
    // a thread that fails sets this; every thread then stops at the next
    // barrier instead of leaving the others waiting there
    let failed = std::sync::atomic::AtomicBool::new(false);

    let sheet_cache: Vec<SheetCacheSlot> = (0..sheet_cache_len)
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    writeln!(
        boxed_stdout_or_stderr(),
        "census: {num_threads} threads over {board_counts:?} boards/gen"
    )?;

    let graphs = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    std::thread::scope(|s| -> error::Returns<()> {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(s.spawn(|| -> error::Returns<()> {
                let mut error = None;

                let mut game_state = game_state::GameState::new(&game_config);
                let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
                // the games that reach each board play only their top plays
                let mut game_generator = BulkGenerator::new(&game_config, false);
                let mut sheet = vec![census::UNPLAYABLE.raw(); lat_len];

                let mut blank_deltas = Vec::<(u8, i32)>::new();

                let lo = lat.full_rack_start();
                let mut num_board = vec![0i64; lo];
                let mut den_board = vec![0u64; lo];
                let mut ways_board = vec![0u64; lat_len - lo];
                // a board's sums when i64 cannot hold them, made the first
                // time a board's do not fit
                let mut wide_board = Vec::<i128>::new();

                let mut maxsheet = vec![0i32; lat_len];

                let mut unseen_tally = vec![0u8; num_letters];
                let mut movegen_rack = Vec::<u8>::new();
                let mut final_scores = vec![0; game_config.num_players() as usize];


                let mut value_board = |move_generator: &mut movegen::KurniaMoveGenerator,
                                       game_state: &game_state::GameState,
                                       leave: &[i32],
                                       leave_max: &[i32],
                                       null_leave: bool,
                                       log_first: bool,
                                       cache_slot: Option<&SheetCacheSlot>,
                                       reuse: bool,
                                       cur_boards: u64| -> error::Returns<()> {

                    if reuse {
                        let g = cache_slot.unwrap().lock().unwrap();
                        let (cs, cu) = g.as_ref().expect("sheet-reuse: gen 0 must cache");
                        sheet.copy_from_slice(cs);
                        unseen_tally.copy_from_slice(cu);
                    } else {

                    unseen_tally.clone_from_slice(&base_freqs);
                    for &t in game_state.board_tiles.iter() {
                        if t != 0 {
                            let base = t & !((t as i8) >> 7) as u8;
                            unseen_tally[base as usize] =
                                unseen_tally[base as usize].saturating_sub(1);
                        }
                    }


                    sheet.iter_mut().for_each(|v| *v = 0);

                    let num_blanks_eff = (unseen_tally[0] as usize).min(rack_size);
                    let ts = std::time::Instant::now();

                    let n_cand = build_sheet_spell_once(
                        move_generator,
                        &game_state.board_tiles,
                        SpellTables {
                            game_config: &game_config,
                            graphs,
                            klv: &arc_klv0,
                            lat: &lat,
                        },
                        SpellPool {
                            unseen_tally: &unseen_tally,
                            num_blanks_eff,
                            rack_size,
                            phase: BoardPhase::Midgame,
                        },
                        &mut movegen_rack,
                        &mut blank_deltas,
                        &mut sheet,
                    )?;
                    if log_first {
                        writeln!(boxed_stdout_or_stderr(),
                            "  step1 sheet: {} tiles in pool -> {} candidate plays (unstored) in {:?}",
                            movegen_rack.len(),
                            n_cand,
                            ts.elapsed(),).ok();
                    }

                    if let Some(slot) = cache_slot {
                        *slot.lock().unwrap() = Some((sheet.clone(), unseen_tally.clone()));
                    }
                    }


                    let ts = std::time::Instant::now();
                    num_board.fill(0);
                    den_board.fill(0);
                    ways_board.fill(0);

                    let pool: usize = unseen_tally.iter().map(|&c| c as usize).sum();
                    let board = census::ApportionBoard {
                        sheet: &sheet,
                        leave,
                        leave_max,
                        unseen: &unseen_tally,
                    };
                    let mode = || census::ApportionMode {
                        zeta: pool >= zeta_pool_min,
                        null_leave,
                        scatter,
                    };
                    let narrow = apportion(
                        &lat,
                        &add_table,
                        &board,
                        census::ApportionOut {
                            num: &mut num_board,
                            den: &mut den_board,
                            ways: &mut ways_board,
                        },
                        &mut maxsheet,
                        mode(),
                    )?;
                    if !narrow {
                        wide_board.resize(lo, 0);
                        wide_board.fill(0);
                        assert!(apportion_wide(
                            &lat,
                            &add_table,
                            &board,
                            census::ApportionOut {
                                num: &mut wide_board,
                                den: &mut den_board,
                                ways: &mut ways_board,
                            },
                            &mut maxsheet,
                            mode(),
                        )?);
                    }
                    // each multiset's mean on this board, in the buffer
                    let contrib = &mut maxsheet;
                    let (below, full) = contrib.split_at_mut(lo);
                    for (idx, slot) in below.iter_mut().enumerate() {
                        let den = den_board[idx];
                        *slot = if den == 0 {
                            census::UNPLAYABLE.raw()
                        } else if narrow {
                            census::ApportionSum::mean(num_board[idx], den)?
                        } else {
                            census::ApportionSum::mean(wide_board[idx], den)?
                        };
                    }
                    for (slot, &ways) in full.iter_mut().zip(&ways_board) {
                        if ways == 0 {
                            *slot = census::UNPLAYABLE.raw();
                        }
                    }
                    if log_first {
                        writeln!(boxed_stdout_or_stderr(),
                            "  step3 full-rack: {:?}",
                            ts.elapsed(),).ok();
                    }


                    let mut g = shared.lock().unwrap();
                    let (sum, cnt, completed, valued, _ever) = &mut *g;
                    *valued += sum_census_board(
                        contrib,
                        empty_rank,
                        per_board_centering,
                        sum,
                        cnt,
                    );
                    *completed += 1;
                    if !quiet {
                        writeln!(boxed_stdout_or_stderr(),
                            "census: board {}/{} done ({}s), {} of {} leaves valued so far",
                            *completed,
                            cur_boards,
                            t0.elapsed().as_secs(),
                            *valued,
                            globally_possible_count,).ok();
                    }
                    Ok(())
                };


                let mut gen_idx = start_gen;

                let mut num_boards = board_counts[gen_idx];
                // where the boards being taken start: a generation's first, or
                // the first a top-up adds
                let mut batch_from = 0u64;

                let mut prior_max_boards = 0u64;
                loop {

                    {
                        let leave = leave_lock.read().unwrap();
                        let leave_max = leave_max_lock.read().unwrap();

                        let null_leave = leave.iter().all(|&x| x == 0);
                        let order = BoardOrder::new(batch_from, num_boards, board_span);
                        'boards: loop {
                            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                                break;
                            }
                            let i = next_board.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= num_boards {
                                break;
                            }
                            let b = order.board(i - batch_from);
                    let mut rng = GameRng::seed_from_u64(census_mix64(
                        seed.wrapping_add(census_mix64(b)),
                    ));

                    let reuse_board = sheet_reuse
                        && b < prior_max_boards
                        && b < board_counts[gen_idx];
                    if !reuse_board {

                    let target = if high_tiles <= low_tiles {
                        low_tiles
                    } else {

                        low_tiles + ((b % board_span) as usize)
                    };

                    let mut tries = 0u64;
                    let t_slot = std::time::Instant::now();
                    let mut ticked = 0u64;
                    loop {
                        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                        let mut got = false;
                        loop {
                            let fill =
                                game_state.board_tiles.iter().filter(|&&t| t != 0).count();
                            if fill >= target {

                                got = fill <= high_tiles;
                                break;
                            }
                            game_state.players[game_state.turn as usize]
                                .rack
                                .sort_unstable();
                            let board_snapshot = &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, if game_state.turn == 0 {
                                    &arc_klv0
                                } else {
                                    &arc_klv1
                                });
                            game_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                                board_snapshot,
                                rack: &game_state.current_player().rack,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;
                            let ended = match game_state
                                .play(&game_config, &mut rng, &game_generator.plays()[0].play)
                                .and_then(|()| {
                                    game_state.check_game_ended(&game_config, &mut final_scores)
                                }) {
                                Ok(ended) => ended,
                                Err(e) => {
                                    error = Some(e);
                                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break 'boards;
                                }
                            };
                            if let Err(e) = game_state.next_turn() {
                                error = Some(e);
                                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                break 'boards;
                            }
                            if !matches!(ended, game_state::CheckGameEnded::NotEnded) {
                                break;
                            }
                        }
                        if got {
                            break;
                        }
                        tries += 1;
                        let secs = t_slot.elapsed().as_secs();
                        if !quiet && secs > ticked {
                            ticked = secs;
                            writeln!(boxed_stdout_or_stderr(),
                                "census: board slot {b} after {secs}s, {tries} games, none stopped in window [{low_tiles},{high_tiles}]").ok();
                        }
                    }
                    }
                    if let Err(e) = value_board(
                        &mut move_generator,
                        &game_state,
                        &leave,
                        &leave_max,
                        null_leave,
                        !quiet && b == 0,

                        if sheet_reuse && (reuse_board || b < live_after[gen_idx] as u64) {
                            match usize::try_from(b) {
                                Ok(index) => Some(&sheet_cache[index]),
                                Err(e) => {
                                    error = Some(e.into());
                                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break 'boards;
                                }
                            }
                        } else {
                            None
                        },
                        reuse_board,
                        num_boards,
                    ) {
                        error = Some(e);
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        break 'boards;
                    }
                    }
                    }

                    if min_boards > 0 && gen_idx + 1 == gens {
                        if barrier.wait().is_leader()
                            && !failed.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            let top_up = (|| -> error::Returns<()> {
                            let g = shared.lock().unwrap();
                            let least = least_full_rack_boards(&lat, &g.1, &base_freqs)?;
                            let boards = last_boards.load(std::sync::atomic::Ordering::Relaxed);
                            let more =
                                census_more_boards(boards, least, min_boards, num_threads as u64);
                            let said = if more > 0 {
                                format!(
                                    "census: the least-covered full rack is valued on {least} of {min_boards} {} after {boards}: {more} {} more",
                                    plural(min_boards, "board", "boards"),
                                    plural(more, "board", "boards"),
                                )
                            } else {
                                format!(
                                    "census: every full rack the tiles can deal is valued on {min_boards} {} or more ({least} the fewest) after {boards}",
                                    plural(min_boards, "board", "boards"),
                                )
                            };
                            writeln!(boxed_stdout_or_stderr(), "{said}").ok();
                            last_boards.store(boards + more, std::sync::atomic::Ordering::Relaxed);
                            more_boards.store(more > 0, std::sync::atomic::Ordering::Relaxed);
                            // each thread's last take went past the boards done,
                            // so the boards added start where those end
                            next_board.store(boards, std::sync::atomic::Ordering::Relaxed);
                            Ok(())
                            })();
                            if let Err(e) = top_up {
                                error = Some(e);
                                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        barrier.wait();
                        if more_boards.load(std::sync::atomic::Ordering::Relaxed)
                            && !failed.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            batch_from = num_boards;
                            num_boards = last_boards.load(std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                    }

                    if multigen {
                        let mut leads = false;
                        if barrier.wait().is_leader()
                            && !failed.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            leads = true;

                            {
                                let mut g = shared.lock().unwrap();
                                let (sum, cnt, completed, valued, ever) = &mut *g;
                                let mut lv = leave_lock.write().unwrap();
                                let base = if cnt[empty_rank] > 0 {
                                    sum[empty_rank] as f64 / cnt[empty_rank] as f64
                                } else {
                                    0.0
                                };
                                let mut exact = leave_exact.lock().unwrap();
                                for idx in 0..lat_len {
                                    if cnt[idx] > 0 {
                                        ever[idx] = true;
                                        exact[idx] = sum[idx] as f64 / cnt[idx] as f64 - base;
                                        match checked_rounded_millipoints(exact[idx]) {
                                            Ok(value) => lv[idx] = value,
                                            Err(e) => {
                                                error = Some(e);
                                                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                                leads = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if leads && scatter && gen_idx + 1 < gens {
                                    census::subset_max_transform(
                                        &lat,
                                        &add_table,
                                        &lv,
                                        &mut leave_max_lock.write().unwrap(),
                                    );
                                }
                                if leads && !quiet {
                                    writeln!(boxed_stdout_or_stderr(),
                                        "census: gen {}/{} done ({}s), {} of {} leaves valued",
                                        gen_idx + 1,
                                        gens,
                                        t0.elapsed().as_secs(),
                                        *valued,
                                        lat_len,).ok();
                                }
                                if leads && gen_idx + 1 < gens {

                                    for idx in 0..lat_len {
                                        sum[idx] = 0;
                                        cnt[idx] = 0;
                                    }
                                    *completed = 0;
                                    *valued = 0;
                                    next_board
                                        .store(0, std::sync::atomic::Ordering::Relaxed);
                                }
                            }

                            for slot in sheet_cache.iter().skip(live_after[gen_idx]) {
                                *slot.lock().unwrap() = None;
                            }
                        }
                        barrier.wait();
                        // the leader writes the snapshot of the leaves it set once
                        // the others are on to the next generation: nothing it reads
                        // changes before that one ends, which waits for the leader
                        if leads {
                            let ever = shared.lock().unwrap().4.clone();
                            let lv = leave_lock.read().unwrap();
                            let desired =
                                format!("census-gen-{census_run_epoch}-{:02}.klv2", gen_idx + 1);
                            let p = match census_klv2_bytes(
                                &lat,
                                &|i| f64::from(lv[i]),
                                0.0,
                                &|i| ever[i],
                                true, // resume snapshots stay full
                            )
                            .and_then(|(bin, nk)| Ok((write_whole_claimed(&desired, &bin)?, nk)))
                            {
                                Ok((p, nk)) => { writeln!(boxed_stdout_or_stderr(),
 "census: persisted gen {} -> {p} ({nk} leaves)",
                                    gen_idx + 1).ok(); p },
                                Err(e) => { writeln!(boxed_stdout_or_stderr(),
 "census: gen {} klv2 persist failed: {e}",
                                    gen_idx + 1).ok(); desired },
                            };
                            let q = census_means_path(&p);
                            let bytes =
                                census_means_bytes(&lat, &ever, &leave_exact.lock().unwrap());
                            match write_whole(&q, &bytes) {
                                Ok(q) => { writeln!(boxed_stdout_or_stderr(),
 "census: persisted gen {} means -> {q}",
                                    gen_idx + 1).ok(); },
                                Err(e) => { writeln!(boxed_stdout_or_stderr(),
 "census: gen {} means persist failed: {e}",
                                    gen_idx + 1).ok(); },
                            }
                        }

                        if gen_idx + 1 < gens && !failed.load(std::sync::atomic::Ordering::Relaxed) {

                            prior_max_boards = prior_max_boards.max(num_boards);
                            gen_idx += 1;
                            num_boards = board_counts[gen_idx];
                            batch_from = 0;
                            continue;
                        }
                    }
                    break;
                }
                match error {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    })?;

    let (accum_sum, accum_cnt, _, _, ever) = shared.into_inner().unwrap();
    let leave_final = leave_lock.into_inner().unwrap();
    let leave_exact = leave_exact.into_inner().unwrap();

    let value_mp = |idx: usize| -> f64 {
        if multigen {
            leave_exact[idx]
        } else if accum_cnt[idx] > 0 {
            accum_sum[idx] as f64 / accum_cnt[idx] as f64
        } else {
            0.0
        }
    };
    let baseline = value_mp(empty_rank);
    let out_name = claim_output_path(&format!("census-leaves-{census_run_epoch}.csv"))?;

    let max_keep = if full {
        rack_size
    } else {
        rack_size.saturating_sub(1)
    };
    // each row's size, its leave (from one place to another in leaves_text),
    // and its value
    let mut rows: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut leaves_text = String::new();
    // the sizes kept: not the empty one (the baseline), nor a full rack unless
    // full
    for idx in lat.size_start(1)..lat.size_start(max_keep + 1) {
        let valued = if multigen {
            ever[idx]
        } else {
            accum_cnt[idx] > 0
        };
        if !valued {
            continue;
        }
        lat.unrank_into(idx, &mut tally_buf)?;
        let size: usize = tally_buf.iter().map(|&c| c as usize).sum();
        let centered_points = (value_mp(idx) - baseline) / f64::from(equity::SCALE);
        let start = leaves_text.len();
        for (t, &c) in tally_buf.iter().enumerate() {
            for _ in 0..c {
                leaves_text.push_str(alphabet.of_rack(t as u8).unwrap());
            }
        }
        rows.push((size, start, leaves_text.len(), centered_points));
    }
    let leave = |&(_, start, end, _): &(usize, usize, usize, f64)| &leaves_text[start..end];
    rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| leave(a).cmp(leave(b))));
    let mut csv_out = csv::Writer::from_path(&out_name)?;
    let mut value_text = String::new();
    for row in &rows {
        klv::value_text_into(row.3, &mut value_text);
        csv_out.serialize((leave(row), &value_text))?;
    }
    csv_out.flush()?;
    writeln!(
        boxed_stdout_or_stderr(),
        "census: wrote {} leaves to {} in {}s (baseline {:.3} pts)",
        rows.len(),
        out_name,
        t0.elapsed().as_secs(),
        baseline / f64::from(equity::SCALE),
    )?;

    let is_valued = |idx: usize| {
        if multigen {
            ever[idx]
        } else {
            accum_cnt[idx] > 0
        }
    };
    let (klv_bin, n_klv) = census_klv2_bytes(&lat, &value_mp, baseline, &is_valued, full)?;
    let klv_name =
        write_whole_claimed(&format!("census-leaves-{census_run_epoch}.klv2"), &klv_bin)?;
    writeln!(
        boxed_stdout_or_stderr(),
        "census: wrote klv2 to {klv_name} ({n_klv} leaves)"
    )?;

    let summary_name = claim_output_path(&format!("census-summary-{census_run_epoch}.csv"))?;
    let mut summary_out = std::io::BufWriter::new(std::fs::File::create(&summary_name)?);
    let full_racks = lat.full_rack_start()..lat.len();
    let mut total_points = 0f64;
    let mut total_count = 0u64;
    for idx in full_racks.clone() {
        if accum_cnt[idx] > 0 {
            total_points += accum_sum[idx] as f64 / f64::from(equity::SCALE);
            total_count += accum_cnt[idx];
        }
    }
    let mut totals = csv::Writer::from_writer(Vec::new());
    totals.serialize(("", total_points, total_count))?;
    summary_out.write_all(&totals.into_inner().map_err(|e| e.into_error())?)?;
    let share = full_racks.len().div_ceil(threads.max(1));
    let (accum_sum, accum_cnt, lat) = (&accum_sum, &accum_cnt, &lat);
    let shares = std::thread::scope(|s| {
        let handles = full_racks
            .step_by(share)
            .map(|from| {
                s.spawn(move || -> error::Returns<(Vec<u8>, usize)> {
                    let mut out = csv::Writer::from_writer(Vec::new());
                    let mut tally = vec![0u8; num_letters];
                    let mut rack = String::new();
                    let mut racks = 0usize;
                    for idx in from..(from + share).min(lat.len()) {
                        if accum_cnt[idx] == 0 {
                            continue;
                        }
                        lat.unrank_into(idx, &mut tally)?;
                        rack.clear();
                        for (t, &c) in tally.iter().enumerate() {
                            for _ in 0..c {
                                rack.push_str(alphabet.of_rack(t as u8).unwrap());
                            }
                        }
                        out.serialize((
                            &rack,
                            accum_sum[idx] as f64 / f64::from(equity::SCALE),
                            accum_cnt[idx],
                        ))?;
                        racks += 1;
                    }
                    Ok((out.into_inner().map_err(|e| e.into_error())?, racks))
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<error::Returns<Vec<_>>>()
    })?;
    let mut num_racks = 0usize;
    for (bytes, racks) in shares {
        summary_out.write_all(&bytes)?;
        num_racks += racks;
    }
    summary_out.flush()?;
    writeln!(
        boxed_stdout_or_stderr(),
        "census: wrote the last generation's summary to {summary_name} ({num_racks} full racks)"
    )?;

    if keep_state {
        // what a next generation starts from: after generations, the leaves,
        // means, and valued multisets the last left; after one alone, which
        // leaves its input's as they were, those its means make, as a
        // generation's end makes them
        let (leave, exact, ever) = if multigen {
            (leave_final, leave_exact, ever)
        } else {
            let base = if accum_cnt[empty_rank] > 0 {
                accum_sum[empty_rank] as f64 / accum_cnt[empty_rank] as f64
            } else {
                0.0
            };
            let mut leave = leave_final;
            let mut exact = leave_exact;
            for idx in 0..lat_len {
                if accum_cnt[idx] > 0 {
                    exact[idx] = accum_sum[idx] as f64 / accum_cnt[idx] as f64 - base;
                    leave[idx] = checked_rounded_millipoints(exact[idx])?;
                }
            }
            (leave, exact, accum_cnt.iter().map(|&c| c > 0).collect())
        };
        let state_name = write_whole_claimed(
            &format!("census-state-{census_run_epoch}.bin"),
            &census_state_bytes(&CensusState {
                num_letters,
                rack_size,
                freqs: base_freqs,
                seed,
                gens: gens as u64,
                leave,
                exact,
                ever,
            }),
        )?;
        writeln!(
            boxed_stdout_or_stderr(),
            "census: wrote its state after {gens} {} to {state_name}",
            plural(gens as u64, "generation", "generations")
        )?;
    }
    Ok(())
}

#[inline]
fn decompose_contribution(fv: &Cumulate, w: u64) -> (f64, u64) {
    if fv.count == 0 {
        return (0.0, 0);
    }
    (fv.equity / fv.count as f64 * w as f64, w)
}

#[inline]
fn generate_leaves<Readable: std::io::Read, W: std::io::Write, const IS_FULL_RACK: bool>(
    game_config: game_config::GameConfig,
    mut csv_in: csv::Reader<Readable>,
    mut csv_out: csv::Writer<W>,
    quiet: bool,
) -> error::Returns<()> {
    let mut stdout_or_stderr = boxed_stdout_or_stderr();

    let mut rack_tally = vec![0u8; game_config.alphabet().len() as usize];
    let mut exchange_buffer = Vec::with_capacity(game_config.rack_size() as usize);
    let mut rack_bytes = Vec::new();
    let rack_reader = alphabet::AlphabetReader::new_for_racks(game_config.alphabet());
    let mut full_rack_map = fash::MyHashMap::<bites::Bites, Cumulate>::default();
    let t0 = std::time::Instant::now();
    let mut tick_periods = move_picker::Periods(0);
    // each line read into the one record, counted from 1
    let mut record = csv::StringRecord::new();
    for rows_read in 1u64.. {
        let read = csv_in.read_record(&mut record);
        if matches!(read, Ok(false)) {
            break;
        }
        let elapsed_time_secs = t0.elapsed().as_secs();
        if !quiet && tick_periods.update(elapsed_time_secs) {
            writeln!(
                stdout_or_stderr,
                "After {elapsed_time_secs} seconds, have read {rows_read} rows"
            )?;
        }
        read?;
        if record.len() < 3 {
            return Err("a summary line has fewer than 3 fields".into());
        }
        parse_rack(&rack_reader, &record[0], &mut rack_bytes)?;
        let thing = Cumulate {
            equity: f64::from_str(&record[1])?,
            count: u64::from_str(&record[2])?,
        };
        full_rack_map
            .entry(rack_bytes[..].into())
            .and_modify(|e| {
                e.equity += thing.equity;
                e.count += thing.count;
            })
            .or_insert(thing);
    }
    drop(csv_in);
    // ("", total_equity, row_count) must exist.
    full_rack_map
        .remove([][..].into())
        .ok_or("input file does not include totals line")?;

    let leave_size = game_config.rack_size() - 1 + u8::from(IS_FULL_RACK);

    // subrack_map[subrack] = sum(full_rack_map[subrack + completion]).
    let mut subrack_map = fash::MyHashMap::<bites::Bites, Cumulate>::default();

    let mut subrack_support = fash::MyHashMap::<bites::Bites, u64>::default();
    {
        let word_prob = prob::WordProbability::new(game_config.alphabet());
        let mut full_rack_tally = vec![0u8; rack_tally.len()];
        let mut subrack_tally = vec![0u8; rack_tally.len()];
        for (idx, (k, fv)) in full_rack_map.iter().enumerate() {
            rack_tally.iter_mut().for_each(|m| *m = 0);
            k.iter().for_each(|&tile| rack_tally[tile as usize] += 1);
            full_rack_tally.clone_from(&rack_tally);
            generate_exchanges(&mut ExchangeEnv {
                found_exchange_move: |subrack_bytes: &[u8]| {
                    subrack_tally.iter_mut().for_each(|m| *m = 0);
                    subrack_bytes
                        .iter()
                        .for_each(|&tile| subrack_tally[tile as usize] += 1);
                    let w = word_prob.completion_draw_ways(
                        &full_rack_tally,
                        &subrack_tally,
                        word_prob.bag(),
                    );
                    let (add_equity, add_count) = decompose_contribution(fv, w);
                    subrack_map
                        .entry(subrack_bytes.into())
                        .and_modify(|v| {
                            v.equity += add_equity;
                            v.count += add_count;
                        })
                        .or_insert_with(|| Cumulate {
                            equity: add_equity,
                            count: add_count,
                        });

                    *subrack_support.entry(subrack_bytes.into()).or_insert(0u64) += fv.count;
                },
                rack_tally: &mut rack_tally,
                min_len: 0,
                max_len: leave_size,
                exchange_buffer: &mut exchange_buffer,
            });
            let elapsed_time_secs = t0.elapsed().as_secs();
            if !quiet && tick_periods.update(elapsed_time_secs) {
                writeln!(
                    stdout_or_stderr,
                    "After {} seconds, have processed {} racks into {} unique subracks",
                    elapsed_time_secs,
                    idx + 1,
                    subrack_map.len(),
                )?;
            }
        }
    }
    writeln!(stdout_or_stderr, "{} unique subracks", subrack_map.len())?;
    // take out subrack_map[""] now before it gets smoothed.
    let Cumulate {
        equity: total_equity,
        count: row_count,
    } = subrack_map
        .remove([][..].into())
        .ok_or("empty-rack entry should not be missing")?;
    if row_count == 0 {
        return Err("no rack was sampled".into());
    }

    let smooth_min = 50;
    let mut ev_map = fash::MyHashMap::<bites::Bites, _>::default();
    let mut alphabet_freqs = (0..game_config.alphabet().len())
        .map(|tile| game_config.alphabet().freq(tile))
        .collect::<Box<_>>();
    let mut neighbor_buffer = Vec::with_capacity(game_config.rack_size() as usize);
    let mut num_smoothed = 0u64;
    let mut written = Ok(());
    generate_exchanges(&mut ExchangeEnv {
        found_exchange_move: |rack_bytes: &[u8]| {
            let mut new_v = if let Some(v) = subrack_map.get(rack_bytes) {
                if subrack_support.get(rack_bytes).copied().unwrap_or(0) >= smooth_min {
                    v.equity / v.count as f64
                } else {
                    // perform smoothing if there are too few samples.
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            if new_v.is_nan() {
                rack_tally.iter_mut().for_each(|m| *m = 0);
                rack_bytes
                    .iter()
                    .for_each(|&tile| rack_tally[tile as usize] += 1);
                let mut equity = 0.0f64;
                let mut count = 0u64;
                // combine distinct neighbors with the few samples of self.
                generate_neighbors(
                    &rack_tally,
                    0,
                    false,
                    false,
                    &mut neighbor_buffer,
                    &mut |neighbor_bytes: &[u8]| {
                        if let Some(v) = subrack_map.get(neighbor_bytes) {
                            equity += v.equity;
                            count += v.count;
                        }
                    },
                );
                if count > 0 {
                    new_v = equity / count as f64;
                    num_smoothed += 1;
                }
            }
            ev_map.insert(rack_bytes.into(), new_v);
            let elapsed_time_secs = t0.elapsed().as_secs();
            if !quiet && tick_periods.update(elapsed_time_secs) && written.is_ok() {
                written = writeln!(
                    stdout_or_stderr,
                    "After {} seconds, have processed {} subracks and smoothed {}",
                    elapsed_time_secs,
                    ev_map.len(),
                    num_smoothed,
                );
            }
        },
        rack_tally: &mut alphabet_freqs,
        min_len: 1,
        max_len: leave_size,
        exchange_buffer: &mut exchange_buffer,
    });
    written?;
    drop(neighbor_buffer);
    writeln!(
        stdout_or_stderr,
        "After {} seconds, have processed {} subracks and smoothed {} ({:.1}% below support floor {})",
        t0.elapsed().as_secs(),
        ev_map.len(),
        num_smoothed,
        if ev_map.is_empty() {
            0.0
        } else {
            100.0 * num_smoothed as f64 / ev_map.len() as f64
        },
        smooth_min,
    )?;
    {
        // make expected values relative to value of empty rack.
        // however, that is before smoothing.
        // no after-smoothing value, because of chicken-and-egg issue.
        // therefore value of empty rack might not be zero after all.
        let mean_equity = total_equity / row_count as f64;
        for v in ev_map.values_mut() {
            *v -= mean_equity;
        }
    }
    let mut num_filled_in = 0u64;

    let mut subrack_bytes = Vec::with_capacity(leave_size as usize);
    for len_to_complete in 2..=leave_size {
        let mut written = Ok(());
        let len_minus_one = len_to_complete as usize - 1;
        // ensure every subrack of each length has samples.
        // if not, fill it in based on subracks one tile fewer.
        generate_exchanges(&mut ExchangeEnv {
            found_exchange_move: |rack_bytes: &[u8]| {
                if ev_map.get(rack_bytes).unwrap_or(&f64::NAN).is_nan() {
                    let mut vn = 0.0f64;
                    let mut vd = 0i64;
                    let mut process_subrack = |v: f64| {
                        if !v.is_nan() {
                            vn += v;
                            vd += 1;
                        }
                    };
                    // process each subrack one tile fewer.
                    // on duplicate tiles, count it that many times.
                    subrack_bytes.clear();
                    subrack_bytes.extend_from_slice(rack_bytes);
                    let mut v = *ev_map
                        .get(&subrack_bytes[..len_minus_one])
                        .unwrap_or(&f64::NAN);
                    process_subrack(v);
                    for which_tile in (0..len_minus_one).rev() {
                        let c1 = subrack_bytes[which_tile];
                        let c2 = subrack_bytes[len_minus_one];
                        if c1 != c2 {
                            subrack_bytes[which_tile] = c2;
                            subrack_bytes[len_minus_one] = c1;
                            v = *ev_map
                                .get(&subrack_bytes[..len_minus_one])
                                .unwrap_or(&f64::NAN);
                        }
                        process_subrack(v);
                    }
                    if vd > 0 {
                        // just use straight average.
                        ev_map.insert(rack_bytes.into(), vn / vd as f64);
                        num_filled_in += 1;
                    } else if written.is_ok() {
                        written = writeln!(
                            stdout_or_stderr,
                            "not enough samples to derive {rack_bytes:?}"
                        );
                    }
                }
                let elapsed_time_secs = t0.elapsed().as_secs();
                if !quiet && tick_periods.update(elapsed_time_secs) && written.is_ok() {
                    written = writeln!(
                        stdout_or_stderr,
                        "After {elapsed_time_secs} seconds, filling in the {len_to_complete}-tile subracks (up to {leave_size}), have filled in {num_filled_in}",
                    );
                }
            },
            rack_tally: &mut alphabet_freqs,
            min_len: len_to_complete,
            max_len: len_to_complete,
            exchange_buffer: &mut exchange_buffer,
        });
        written?;
    }
    writeln!(
        stdout_or_stderr,
        "After {} seconds, have processed {} subracks, smoothed {}, filled in {}",
        t0.elapsed().as_secs(),
        ev_map.len(),
        num_smoothed,
        num_filled_in,
    )?;

    let mut kv = ev_map.into_iter().collect::<Vec<_>>();
    kv.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

    let mut cur_rack_ser = String::new();
    let mut value_text = String::new();
    for (k, v) in kv.iter() {
        cur_rack_ser.clear();
        for &tile in k.iter() {
            cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
        }
        klv::value_text_into(*v, &mut value_text);
        csv_out.serialize((&cur_rack_ser, &value_text))?;
        /*
        if let Some(orig_v) = subrack_map.get(k) {
            csv_out.serialize((&cur_rack_ser, v, orig_v.equity, orig_v.count))?;
        } else {
            csv_out.serialize((&cur_rack_ser, v, f64::NAN, 0))?;
        };
        */
    }

    Ok(())
}

// a word or a rack whose loss a turn measures: a word (by_rack false; its
// tiles) or a rack (by_rack true; its key, its tiles sorted), with the best
// equity shown so far of a play that forms none of its words
struct Target {
    by_rack: bool,
    tiles: bites::Bites,
    best: equity::Equity,
}

// what not knowing a word costs over a run, from each turn's top plays (those
// tied at the top equity): for each word one of them formed, the top equity
// minus the best equity of a play that does not form it (no loss when a tied
// top play does not form it), and the same for each rack (every word of the
// same tiles), in millipoints; and for each of the k tied top plays, the same
// over every word of every rack it forms, a k-th of it going to each word it
// forms, in points. The top, its tied top plays, and the word and rack bests
// come from the game's own move generation, whose equity predicate tracks them
// as each play is shown; a move's best comes from a generation that places only
// plays forming none of its racks' words.
struct Losses {
    jumbled: bool,
    seeker: movegen::KurniaMoveGenerator,
    checker: move_filter::LimitedVocabChecker,
    targets: Vec<Target>,
    next: Vec<Target>,
    formed: Vec<bites::Bites>,
    keys: Vec<bites::Bites>,
    sorted: Vec<u8>,
    word_loss: fash::MyHashMap<bites::Bites, i64>,
    rack_loss: fash::MyHashMap<bites::Bites, i64>,
    top: equity::Equity,
    tied: Vec<Vec<bites::Bites>>,  // the words each tied top play formed
    racks: Vec<Vec<bites::Bites>>, // the racks of each tied top play
    tied_keys: Vec<Vec<bites::Bites>>, // the sorted tiles of the words each tied top play formed
    tied_best: Vec<Option<equity::Equity>>, // best forming none, if exact
    solved: Vec<(usize, equity::Equity)>, // by racks avoided: first tied top play
    move_loss: fash::MyHashMap<bites::Bites, f64>,
    spare: Vec<Vec<bites::Bites>>, // lists emptied, their memory kept
}

// a copy of a list, in the memory of a spare one if any
#[inline(always)]
fn spare_copy(spare: &mut Vec<Vec<bites::Bites>>, list: &[bites::Bites]) -> Vec<bites::Bites> {
    let mut copy = spare.pop().unwrap_or_default();
    copy.clear();
    copy.extend_from_slice(list);
    copy
}

impl Losses {
    fn new(game_config: &game_config::GameConfig) -> Self {
        Self {
            jumbled: match game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
            },
            seeker: movegen::KurniaMoveGenerator::new(game_config),
            checker: move_filter::LimitedVocabChecker::new(),
            targets: Vec::new(),
            next: Vec::new(),
            formed: Vec::new(),
            keys: Vec::new(),
            sorted: Vec::new(),
            word_loss: Default::default(),
            rack_loss: Default::default(),
            top: equity::Equity::NEG_INFINITY,
            tied: Vec::new(),
            racks: Vec::new(),
            tied_keys: Vec::new(),
            tied_best: Vec::new(),
            solved: Vec::new(),
            move_loss: Default::default(),
            spare: Vec::new(),
        }
    }

    // a turn's move losses, by its k tied top plays: unless another tied top
    // play forms no word of any of its racks, a play's loss is the top equity
    // minus the best equity of a play forming no word of any of them, and a
    // k-th of it goes to each word it forms. Tied top plays with the same racks
    // share one move generation.
    fn add_moves<N: kwg::Node, L: kwg::Node>(
        &mut self,
        params: &movegen::GenMovesParams<'_, N, L>,
    ) -> error::Returns<()> {
        let Self {
            seeker,
            checker,
            sorted,
            racks,
            solved,
            move_loss,
            top,
            tied: formed,
            tied_best,
            spare,
            ..
        } = self;
        let top = *top;
        spare.append(racks);
        for words in formed.iter() {
            let mut keys = spare.pop().unwrap_or_default();
            keys.clear();
            keys.extend(words.iter().map(|word| {
                sorted.clear();
                sorted.extend_from_slice(word);
                sorted.sort_unstable();
                bites::Bites::from(&sorted[..])
            }));
            keys.sort_unstable();
            keys.dedup();
            racks.push(keys);
        }
        solved.clear();
        for (at, ((words, keys), known)) in
            (formed.iter().zip(racks.iter()).zip(tied_best.iter())).enumerate()
        {
            if words.is_empty() {
                continue;
            }
            let avoided = racks
                .iter()
                .any(|other| !other.iter().any(|key| keys.contains(key)));
            let lost = if avoided {
                0
            } else if let Some(best) = known.filter(|best| best.is_finite()) {
                i64::from(top.raw()) - i64::from(best.raw())
            } else {
                let best = match solved.iter().find(|&&(other, _)| racks[other] == *keys) {
                    Some(&(_, best)) => best,
                    None => {
                        let mut shuns = |word: &[u8]| {
                            sorted.clear();
                            sorted.extend_from_slice(word);
                            sorted.sort_unstable();
                            keys.iter().any(|key| key[..] == sorted[..])
                        };
                        seeker.gen_moves_filtered(
                            params,
                            movegen::PlacePredicate::Dyn(
                                &mut |down: bool,
                                      lane: i8,
                                      idx: i8,
                                      word: &[u8],
                                      _score: equity::Equity| {
                                    checker.words_placed_are_ok(
                                        params.board_snapshot,
                                        down,
                                        lane,
                                        idx,
                                        word,
                                        |word: &[u8]| !shuns(word),
                                    )
                                },
                            ),
                            klv::AdjustLeave::Identity,
                            movegen::EquityPredicate::AcceptAll,
                        )?;
                        let best = seeker.plays[0].equity;
                        solved.push((at, best));
                        best
                    }
                };
                i64::from(top.raw()) - i64::from(best.raw())
            };
            let credit = lost as f64 / f64::from(equity::SCALE) / formed.len() as f64;
            for word in words {
                *move_loss.entry(word.clone()).or_default() += credit;
            }
        }
        Ok(())
    }

    // run a turn's move generation, its params keeping one play, returning the
    // play the game makes, the first shown at the top. The predicate sees each
    // play in turn and tracks the top equity, the tied top plays, and the
    // targets (their words and racks), each with its best avoiding equity: a
    // play above the top makes its own words and racks the targets (an existing
    // target keeps its best; a new one starts at the old top); a play at the
    // top adds its own, and raises each target it does not form to the top; a
    // play below raises each target it does not form to its equity. The pass,
    // shown only when nothing was kept, raises only targets nothing else
    // avoids. Only plays at or below the floor, the lowest best, are kept, so
    // the cutoff drops only plays that could raise no best.
    fn play_turn<N: kwg::Node, L: kwg::Node>(
        &mut self,
        params: &movegen::GenMovesParams<'_, N, L>,
    ) -> error::Returns<movegen::Play> {
        let Self {
            jumbled,
            seeker,
            checker,
            targets,
            next,
            formed,
            keys,
            sorted,
            word_loss,
            rack_loss,
            top,
            tied,
            tied_keys,
            tied_best,
            spare,
            ..
        } = self;
        let jumbled = *jumbled;
        targets.clear();
        spare.append(tied);
        spare.append(tied_keys);
        tied_best.clear();
        *top = equity::Equity::NEG_INFINITY;
        let mut floor = *top;
        let mut first = None;
        let mut shown = |equity: equity::Equity, play: &movegen::Play| {
            if equity < *top && equity <= floor {
                return true;
            }
            // the play's words, each once (under jumbled rules, as sorted
            // tiles), and their racks
            formed.clear();
            keys.clear();
            let pass = match play {
                movegen::Play::Exchange { tiles } => tiles.is_empty(),
                movegen::Play::Place {
                    down,
                    lane,
                    idx,
                    word,
                    ..
                } => {
                    checker.words_placed_are_ok(
                        params.board_snapshot,
                        *down,
                        *lane,
                        *idx,
                        word,
                        |w: &[u8]| {
                            sorted.clear();
                            sorted.extend_from_slice(w);
                            sorted.sort_unstable();
                            let key = bites::Bites::from(&sorted[..]);
                            let w = if jumbled { key.clone() } else { w.into() };
                            if !formed.contains(&w) {
                                formed.push(w);
                            }
                            if !keys.contains(&key) {
                                keys.push(key);
                            }
                            true
                        },
                    );
                    false
                }
            };
            let forms = |target: &Target| {
                if target.by_rack {
                    keys.contains(&target.tiles)
                } else {
                    formed.contains(&target.tiles)
                }
            };
            let avoids = |other: &[bites::Bites]| !other.iter().any(|key| keys.contains(key));
            if pass && top.is_finite() {
                for target in targets.iter_mut() {
                    if !target.best.is_finite() {
                        target.best = equity;
                    }
                }
                for best in tied_best.iter_mut().flatten() {
                    if !best.is_finite() {
                        *best = equity;
                    }
                }
            } else {
                match equity.cmp(top) {
                    std::cmp::Ordering::Greater => {
                        next.clear();
                        for (by_rack, list) in [(false, &*formed), (true, &*keys)] {
                            for w in list {
                                let best = targets
                                    .iter()
                                    .find(|target| target.by_rack == by_rack && target.tiles == *w)
                                    .map_or(*top, |target| target.best);
                                next.push(Target {
                                    by_rack,
                                    tiles: w.clone(),
                                    best,
                                });
                            }
                        }
                        std::mem::swap(targets, next);
                        // exact when a play at the old top forms none of its
                        // racks (or nothing came before)
                        let best = (tied_keys.is_empty()
                            || tied_keys.iter().any(|other| avoids(other)))
                        .then_some(*top);
                        *top = equity;
                        first = Some(play.clone());
                        spare.append(tied);
                        tied.push(spare_copy(spare, formed));
                        spare.append(tied_keys);
                        tied_keys.push(spare_copy(spare, keys));
                        tied_best.clear();
                        tied_best.push(best);
                    }
                    std::cmp::Ordering::Equal => {
                        for (other, best) in tied_keys.iter().zip(tied_best.iter_mut()) {
                            if let Some(best) = best
                                && other.iter().all(|key| !keys.contains(key))
                            {
                                *best = *top;
                            }
                        }
                        let best = tied_keys
                            .iter()
                            .any(|other| other.iter().all(|key| !keys.contains(key)))
                            .then_some(*top);
                        tied.push(spare_copy(spare, formed));
                        tied_keys.push(spare_copy(spare, keys));
                        tied_best.push(best);
                        for target in targets.iter_mut() {
                            if !forms(target) {
                                target.best = *top;
                            }
                        }
                        for (by_rack, list) in [(false, &*formed), (true, &*keys)] {
                            for w in list {
                                if !targets
                                    .iter()
                                    .any(|target| target.by_rack == by_rack && target.tiles == *w)
                                {
                                    targets.push(Target {
                                        by_rack,
                                        tiles: w.clone(),
                                        best: *top,
                                    });
                                }
                            }
                        }
                    }
                    std::cmp::Ordering::Less => {
                        for target in targets.iter_mut() {
                            if !forms(target) {
                                target.best = target.best.max(equity);
                            }
                        }
                        for (other, best) in tied_keys.iter().zip(tied_best.iter_mut()) {
                            if let Some(best) = best
                                && other.iter().all(|key| !keys.contains(key))
                            {
                                *best = (*best).max(equity);
                            }
                        }
                    }
                }
            }
            floor = targets
                .iter()
                .map(|target| target.best)
                .chain(tied_best.iter().flatten().copied())
                .min()
                .unwrap_or(*top);
            equity <= floor
        };
        seeker.gen_moves_filtered(
            params,
            movegen::PlacePredicate::AcceptAll,
            klv::AdjustLeave::Identity,
            movegen::EquityPredicate::Dyn(&mut shown),
        )?;
        for target in targets.iter() {
            let lost = i64::from(top.raw()) - i64::from(target.best.raw());
            let losses = if target.by_rack {
                &mut *rack_loss
            } else {
                &mut *word_loss
            };
            *losses.entry(target.tiles.clone()).or_default() += lost;
        }
        // something is always shown: a play, an exchange, or the pass
        Ok(first.ok_or("a turn's call showed its predicate no play")?)
    }
}

// a line of a word file: the word, its count, and its losses (its own, its
// rack's, and its moves')
struct Studied {
    word: bites::Bites,
    count: u64,
    loss: f64,
    rack_loss: f64,
    move_loss: f64,
}

// what study_lists takes beyond the game: the word file, the lists' sizes, the
// number of pairs per list and size, the seed, the threads, and whether it is
// quiet
struct StudyParams<'a> {
    playability: &'a str,
    sizes: &'a [usize],
    num_pairs: u64,
    seed: Option<u64>,
    threads: usize,
    quiet: bool,
}

// find every word of the lexicon that uses all of a rack's tiles, given its key
// (its tiles sorted); tally must be all zeros on entry (a tile's count at its
// index), and is left so
fn rack_words<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    key: &[u8],
    tally: &mut [u8],
    found: &mut Vec<bites::Bites>,
) {
    for &tile in key {
        tally[tile as usize] += 1;
    }
    found.clear();
    let root = kwg.0[0].arc_index();
    words_of_rack(kwg, root, tally, key.len(), &mut Vec::new(), found);
    for &tile in key {
        tally[tile as usize] -= 1;
    }
}

// find the words that use all the tiles a tally holds: from p, a run of the
// dawg's arcs, with left tiles still to place and the word so far
fn words_of_rack<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    mut p: i32,
    tally: &mut [u8],
    left: usize,
    word: &mut Vec<u8>,
    found: &mut Vec<bites::Bites>,
) {
    if p <= 0 {
        return;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            word.push(tile as u8);
            if left == 1 {
                if node.accepts() {
                    found.push(word[..].into());
                }
            } else {
                words_of_rack(kwg, node.arc_index(), tally, left - 1, word, found);
            }
            word.pop();
            tally[tile] += 1;
        }
        if node.is_end() {
            return;
        }
        p += 1;
    }
}

#[inline]
fn study_rack_words<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    rules: &game_config::GameRules,
    key: &[u8],
    (tally, spelled): (&mut [u8], &mut Vec<u8>),
    found: &mut Vec<bites::Bites>,
) {
    match rules {
        game_config::GameRules::Classic => rack_words(kwg, key, tally, found),
        game_config::GameRules::Woadwage => {
            found.clear();
            for &tile in key {
                tally[tile as usize] += 1;
            }
            spelled.clear();
            let root = kwg.0[0].arc_index();
            joined_words_of_rack(kwg, (root, true), tally, key.len(), spelled, found);
            for &tile in key {
                tally[tile as usize] -= 1;
            }
            found.sort_unstable();
            found.dedup();
        }
        game_config::GameRules::Jumbled => {
            found.clear();
            spelled.clear();
            spelled.extend_from_slice(key);
            if lexicon_holds(kwg, false, spelled) {
                found.push(key.into());
            }
        }
        game_config::GameRules::JumbledWoadwage => {
            found.clear();
            for &tile in key {
                tally[tile as usize] += 1;
            }
            spelled.clear();
            spelled.extend_from_slice(key);
            let held = lexicon_holds(kwg, false, spelled)
                || splits_in_two(kwg, kwg.0[0].arc_index(), tally, key.len(), spelled);
            for &tile in key {
                tally[tile as usize] -= 1;
            }
            if held {
                found.push(key.into());
            }
        }
    }
}

fn joined_words_of_rack<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    (mut p, first): (i32, bool),
    tally: &mut [u8],
    left: usize,
    word: &mut Vec<u8>,
    found: &mut Vec<bites::Bites>,
) {
    if p <= 0 {
        return;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            word.push(tile as u8);
            if left == 1 {
                if node.accepts() {
                    found.push(word[..].into());
                }
            } else {
                joined_words_of_rack(kwg, (node.arc_index(), first), tally, left - 1, word, found);
                if first && node.accepts() {
                    let root = kwg.0[0].arc_index();
                    joined_words_of_rack(kwg, (root, false), tally, left - 1, word, found);
                }
            }
            word.pop();
            tally[tile] += 1;
        }
        if node.is_end() {
            return;
        }
        p += 1;
    }
}

fn splits_in_two<N: kwg::Node>(
    kwg: &kwg::Kwg<N>,
    mut p: i32,
    tally: &mut [u8],
    left: usize,
    rest: &mut Vec<u8>,
) -> bool {
    if p <= 0 || left < 2 {
        return false;
    }
    loop {
        let node = kwg.0[(p).cast_unsigned() as usize];
        let tile = node.tile() as usize;
        if tally.get(tile).is_some_and(|&n| n > 0) {
            tally[tile] -= 1;
            let found = node.accepts() && {
                rest.clear();
                for (t, &n) in tally.iter().enumerate() {
                    rest.extend(std::iter::repeat_n(t as u8, n as usize));
                }
                lexicon_holds(kwg, false, rest)
            } || splits_in_two(kwg, node.arc_index(), tally, left - 1, rest);
            tally[tile] += 1;
            if found {
                return true;
            }
        }
        if node.is_end() {
            return false;
        }
        p += 1;
    }
}

// make four study lists from a playability run's word file, ranked by count, by
// word loss, by rack loss, and by move loss (highest first, ties by the word):
// the rack list adds racks, each with every word of its tiles in the lexicon,
// until it holds a size's words, and the three word lists take that many words.
// A list's bot plays the best equity among the plays whose words it all knows
// (exchanges, and the pass when nothing else is legal, as they come) against
// the bot of the whole lexicon, both keeping one play, for a number of
// seat-swapped pairs per list and size, each pair dealt the same for every
// list, from a seed other than the list run's. Prints each list's words, games,
// and wins, a tie counting half.
fn study_lists<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    params: StudyParams<'_>,
) -> error::Returns<()> {
    let (rows, t0, num_tasks) = study_results(game_config, kwg, klv, params)?;
    let run_identifier = run_stamp();
    let mut csv_out =
        csv::Writer::from_path(claim_output_path(&format!("study-{run_identifier}"))?)?;
    for &(size, name, words, halves, games) in &rows {
        let wins = halves as f64 / 2.0;
        writeln!(
            boxed_stdout_or_stderr(),
            "size {size}: {name}: {words} words, {wins} of {games} games, {:.2}%",
            100.0 * wins / games.max(1) as f64
        )?;
        csv_out.serialize((size, name, words, games, wins))?;
    }
    writeln!(
        boxed_stdout_or_stderr(),
        "After {} seconds, played {} pairs for study-{run_identifier}",
        t0.elapsed().as_secs(),
        num_tasks
    )?;
    Ok(())
}

type StudyRows = Vec<(usize, &'static str, usize, u64, u64)>;

fn study_results<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    StudyParams {
        playability,
        sizes,
        num_pairs,
        seed,
        threads,
        quiet,
    }: StudyParams<'_>,
) -> error::Returns<(StudyRows, std::time::Instant, u64)> {
    let rules = game_config.game_rules().clone();
    let jumbled = match rules {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
    };
    let seed = seed_or_random(seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let alphabet = game_config.alphabet();
    let reader = alphabet::AlphabetReader::new_for_words(alphabet);
    // the word file's words, each with its count and its losses
    let mut words = Vec::<Studied>::new();
    let mut word = Vec::new();
    let mut csv_in = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(make_reader(playability)?);
    // each line read into the one record
    let mut record = csv::StringRecord::new();
    while csv_in.read_record(&mut record)? {
        if record.len() != 6 {
            return Err("a playability line with its losses has 6 fields".into());
        }
        if record[0].is_empty() {
            continue;
        }
        reader.set_word(&record[0], &mut word)?;
        words.push(Studied {
            word: word[..].into(),
            count: u64::from_str(&record[2])?,
            loss: f64::from_str(&record[3])?,
            rack_loss: f64::from_str(&record[4])?,
            move_loss: f64::from_str(&record[5])?,
        });
    }
    let by = |column: fn(&Studied) -> f64| {
        let mut order = words.iter().collect::<Vec<_>>();
        order.sort_unstable_by(|a, b| {
            column(b)
                .total_cmp(&column(a))
                .then_with(|| a.word.cmp(&b.word))
        });
        order
            .into_iter()
            .map(|w| w.word.clone())
            .collect::<Vec<_>>()
    };
    let by_count = by(|w| w.count as f64);
    let by_loss = by(|w| w.loss);
    let by_move = by(|w| w.move_loss);
    // the racks by rack loss, each once
    let mut racks = Vec::<(bites::Bites, f64)>::new();
    let mut seen = fash::MyHashSet::<bites::Bites>::default();
    let mut key = Vec::new();
    for studied in &words {
        key.clear();
        key.extend_from_slice(&studied.word);
        key.sort_unstable();
        if seen.insert(key[..].into()) {
            racks.push((key[..].into(), studied.rack_loss));
        }
    }
    racks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut lists = Vec::<(usize, &'static str, fash::MyHashSet<bites::Bites>)>::new();
    let mut tally = vec![0u8; alphabet.len() as usize];
    let mut spelled = Vec::new();
    for &size in sizes {
        let mut known = fash::MyHashSet::<bites::Bites>::default();
        let mut found = Vec::new();
        for (key, _) in &racks {
            if known.len() >= size {
                break;
            }
            study_rack_words(&kwg, &rules, key, (&mut tally, &mut spelled), &mut found);
            known.extend(found.drain(..));
        }
        let held = known.len();
        lists.push((size, "rack loss", known));
        for (name, order) in [
            ("count", &by_count),
            ("word loss", &by_loss),
            ("move loss", &by_move),
        ] {
            lists.push((size, name, order.iter().take(held).cloned().collect()));
        }
    }

    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let klv = std::sync::Arc::new(klv);
    let vocab =
        &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)?;
    let num_tasks = lists.len() as u64 * num_pairs;
    let claimed = std::sync::atomic::AtomicU64::new(0);
    let finished = std::sync::atomic::AtomicU64::new(0);
    let reported_secs = std::sync::atomic::AtomicU64::new(0);
    let t0 = std::time::Instant::now();
    // by list: its half wins (a win counts two, a tie one) and its games
    let results = std::thread::scope(|s| -> error::Returns<Vec<(u64, u64)>> {
        let mut handles = Vec::new();
        for _ in 0..threads {
            let (game_config, klv, lists) = (&game_config, &klv, &lists);
            let (claimed, finished, reported_secs) = (&claimed, &finished, &reported_secs);
            handles.push(s.spawn(move || -> error::Returns<Vec<(u64, u64)>> {
                    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                    // the side that knows every word plays only its top plays
                    let mut top_generator = BulkGenerator::new(game_config, false);
                    let mut checker = move_filter::LimitedVocabChecker::new();
                    let mut sorted = Vec::new();
                    let mut game_state = game_state::GameState::new(game_config);
                    let mut saved = game_state.clone();
                    let mut final_scores = vec![0i32; game_config.num_players() as usize];
                    let mut results = vec![(0u64, 0u64); lists.len()];
                    let graphs = vocab;
                    loop {
                        let task = claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if task >= num_tasks {
                            break;
                        }
                        let (list, pair) = ((task / num_pairs) as usize, task % num_pairs);
                        let known = &lists[list].2;
                        let mut rng = GameRng::from_stream(seed, pair);
                        game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
                        saved.clone_from(&game_state);
                        let saved_rng = rng.copy_state();
                        for swapped in [false, true] {
                            if swapped {
                                game_state.clone_from(&saved);
                                rng = saved_rng.copy_state();
                            }
                            loop {
                                let board_snapshot = &movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                                let params = movegen::GenMovesParams {
                                    board_snapshot,
                                    rack: &game_state.current_player().rack,
                                    max_gen: 1,
                                    num_exchanges_by_this_player: game_state
                                        .current_player()
                                        .num_exchanges,
                                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                    dynamic_leaves: None,
                                };
                                let plays = if (game_state.turn == 0) != swapped {
                                    move_generator.gen_moves_filtered(
                                    &params,
                                    movegen::PlacePredicate::Dyn(
                                        &mut |down: bool, lane: i8, idx: i8, word: &[u8], _: equity::Equity| {
                                            checker.words_placed_are_ok(
                                                board_snapshot,
                                                down,
                                                lane,
                                                idx,
                                                word,
                                                |word: &[u8]| {
                                                    if jumbled {
                                                        sorted.clear();
                                                        sorted.extend_from_slice(word);
                                                        sorted.sort_unstable();
                                                        known.contains(&sorted[..])
                                                    } else {
                                                        known.contains(word)
                                                    }
                                                },
                                            )
                                        },
                                    ),
                                    klv::AdjustLeave::Identity,
                                    movegen::EquityPredicate::AcceptAll,
                                )?;
                                    &move_generator.plays[..]
                                } else {
                                    top_generator.gen_moves_unfiltered(&params)?;
                                    top_generator.plays()
                                };
                                game_state.play(
                                    game_config,
                                    &mut rng,
                                    &plays[0].play,
                                )?;
                                match game_state.check_game_ended(game_config, &mut final_scores)? {
                                    game_state::CheckGameEnded::PlayedOut
                                    | game_state::CheckGameEnded::ZeroScores => break,
                                    game_state::CheckGameEnded::NotEnded => {}
                                }
                                game_state.next_turn()?;
                            }
                            let (theirs, whole) = if swapped {
                                (final_scores[1], final_scores[0])
                            } else {
                                (final_scores[0], final_scores[1])
                            };
                            results[list].0 += match theirs.cmp(&whole) {
                                std::cmp::Ordering::Greater => 2,
                                std::cmp::Ordering::Equal => 1,
                                std::cmp::Ordering::Less => 0,
                            };
                            results[list].1 += 1;
                        }
                        let done = finished.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        let secs = t0.elapsed().as_secs();
                        let prev =
                            reported_secs.fetch_max(secs, std::sync::atomic::Ordering::Relaxed);
                        if !quiet && secs > prev {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs}s: {done} of {num_tasks} pairs"
                            )
                            .ok();
                        }
                    }
                    Ok(results)
                }));
        }
        let mut all = vec![(0u64, 0u64); lists.len()];
        for handle in handles {
            let results = handle.join().map_err(|_| "a study thread panicked")??;
            for (all, part) in all.iter_mut().zip(results) {
                all.0 += part.0;
                all.1 += part.1;
            }
        }
        Ok(all)
    })?;

    let rows = lists
        .iter()
        .zip(results)
        .map(|((size, name, known), (halves, games))| (*size, *name, known.len(), halves, games))
        .collect();
    Ok((rows, t0, num_tasks))
}

#[inline]
fn discover_playability<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    GamesParams {
        num_games,
        seed,
        threads,
        lean,
        quiet,
    }: GamesParams,
) -> error::Returns<()> {
    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let klv = std::sync::Arc::new(klv);
    let seed = seed_or_random(seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let num_threads = threads;
    let num_processed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    let run_identifier = std::sync::Arc::new(run_stamp());
    writeln!(
        boxed_stdout_or_stderr(),
        "run identifier is {run_identifier}"
    )?;
    let completed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let logged_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_moves = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let full_word_map = fash::MyHashMap::<bites::Bites, Cumulate>::default();
    let t0 = std::time::Instant::now();
    let tick_periods = move_picker::Periods(0);
    struct MutexedStuffs {
        full_word_map: fash::MyHashMap<bites::Bites, Cumulate>,
        tick_periods: move_picker::Periods,
        word_loss: fash::MyHashMap<bites::Bites, i64>,
        rack_loss: fash::MyHashMap<bites::Bites, i64>,
        move_loss: fash::MyHashMap<bites::Bites, f64>,
    }
    let mutexed_stuffs = std::sync::Arc::new(std::sync::Mutex::new(MutexedStuffs {
        full_word_map,
        tick_periods,
        word_loss: Default::default(),
        rack_loss: Default::default(),
        move_loss: Default::default(),
    }));
    let batch_size = num_threads as u64;

    let vocab = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;

    std::thread::scope(|s| -> error::Returns<()> {
        let mut threads = vec![];

        for _thread_id in 0..num_threads {
            let game_config = std::sync::Arc::clone(&game_config);
            let klv = std::sync::Arc::clone(&klv);
            let num_processed_games = std::sync::Arc::clone(&num_processed_games);
            let run_identifier = std::sync::Arc::clone(&run_identifier);
            let completed_games = std::sync::Arc::clone(&completed_games);
            let logged_games = std::sync::Arc::clone(&logged_games);
            let completed_moves = std::sync::Arc::clone(&completed_moves);
            let mutexed_stuffs = std::sync::Arc::clone(&mutexed_stuffs);
            threads.push(s.spawn(move || -> error::Returns<()> {
                let graphs = vocab;
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0; game_config.num_players() as usize];
                let mut num_batched_games_here = 0;
                let mut thread_full_word_map = fash::MyHashMap::<bites::Bites, Cumulate>::default();
                let mut vec_played = Vec::<(bites::Bites, usize)>::new();
                let mut losses = Losses::new(&game_config);
                loop {
                    let num_prior_games =
                        num_processed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if num_prior_games >= num_games {
                        num_processed_games.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, num_prior_games);

                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    loop {
                        game_state.players[game_state.turn as usize]
                            .rack
                            .sort_unstable();
                        let cur_rack = &game_state.current_player().rack;

                        let old_bag_len = game_state.bag.len();

                        let board_snapshot = &movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, &klv);

                        let moves_made_before_ending: u64 = if old_bag_len > 0 {
                            let params = movegen::GenMovesParams {
                                board_snapshot,
                                rack: cur_rack,
                                max_gen: 1, // plays that tie the top still reach the predicate
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            };
                            let play = losses.play_turn(&params)?;

                            // each word a tied top play formed, with the play
                            // (playing the same word as main+hook or hook+hook
                            // counts once)
                            vec_played.clear();
                            for (at, words) in losses.tied.iter().enumerate() {
                                vec_played.extend(words.iter().map(|word| (word.clone(), at)));
                            }
                            vec_played.sort_unstable();

                            let multiplier = (losses.tied.len() as f64).recip();
                            for same_words in vec_played.chunk_by(|a, b| a.0 == b.0) {
                                let occurrence = same_words.len() as f64 * multiplier;

                                thread_full_word_map
                                    .entry(same_words[0].0[..].into())
                                    .and_modify(|e| {
                                        e.equity += occurrence;
                                        e.count += 1;
                                    })
                                    .or_insert(Cumulate {
                                        equity: occurrence,
                                        count: 1,
                                    });
                            }

                            // the move losses, by the words each tied top play
                            // formed
                            losses.add_moves(&params)?;

                            game_state.play(&game_config, &mut rng, &play)?;

                            match game_state.check_game_ended(&game_config, &mut final_scores)? {
                                game_state::CheckGameEnded::PlayedOut
                                | game_state::CheckGameEnded::ZeroScores => 1,
                                game_state::CheckGameEnded::NotEnded => !0,
                            }
                        } else {

                            0
                        };

                        if moves_made_before_ending != !0 {
                            let completed_moves = completed_moves.fetch_add(
                                moves_made_before_ending,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            completed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            num_batched_games_here += 1;
                            if num_batched_games_here >= batch_size {

                                let logged_games = logged_games.fetch_add(
                                    num_batched_games_here,
                                    std::sync::atomic::Ordering::Relaxed,
                                ) + num_batched_games_here;
                                num_batched_games_here = 0;
                                let elapsed_time_secs = t0.elapsed().as_secs();
                                let tick_changed = {
                                    let mut mutex_guard = mutexed_stuffs.lock().unwrap();
                                    mutex_guard.tick_periods.update(elapsed_time_secs)
                                };
                                if !quiet && tick_changed {
                                    writeln!(boxed_stdout_or_stderr(),
                                        "After {elapsed_time_secs} seconds, have played {logged_games} games ({completed_moves} moves) for {run_identifier}").ok();
                                }
                            }
                            break;
                        }

                        completed_moves.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        game_state.next_turn()?;
                    }
                }

                let mut mutex_guard = mutexed_stuffs.lock().unwrap();

                for (k, thread_v) in thread_full_word_map.into_iter() {
                    if thread_v.count > 0 {
                        mutex_guard
                            .full_word_map
                            .entry(k)
                            .and_modify(|v| {
                                v.equity += thread_v.equity;
                                v.count += thread_v.count;
                            })
                            .or_insert(thread_v);
                    }
                }
                for (k, lost) in losses.word_loss {
                    *mutex_guard.word_loss.entry(k).or_default() += lost;
                }
                for (k, lost) in losses.rack_loss {
                    *mutex_guard.rack_loss.entry(k).or_default() += lost;
                }
                for (k, lost) in losses.move_loss {
                    *mutex_guard.move_loss.entry(k).or_default() += lost;
                }
                Ok(())
            }));
        }

        for thread in threads {
            match thread.join() {
                Ok(done) => done?,
                Err(e) => {
                    writeln!(boxed_stdout_or_stderr(), "{e:?}").ok();
                }
            }
        }
        Ok(())
    })?;

    {
        let mutex_guard = mutexed_stuffs.lock().unwrap();
        let full_word_map = &mutex_guard.full_word_map;

        let mut total_equity = 0.0;
        let mut row_count = 0;
        for x in full_word_map.values() {
            total_equity += x.equity;
            row_count += x.count;
        }

        writeln!(
            boxed_stdout_or_stderr(),
            "{} records, {} unique words",
            row_count,
            full_word_map.len()
        )?;

        let mut kv = full_word_map.iter().collect::<Vec<_>>();
        kv.sort_unstable_by(|a, b| {
            a.0.len()
                .cmp(&b.0.len())
                .then_with(|| b.1.equity.total_cmp(&a.1.equity).then_with(|| a.0.cmp(b.0)))
        });

        // then each word's losses in points: its own, its rack's (the same for
        // every word of a rack, the totals line counting each rack once), and
        // its moves'
        let points = |millipoints: i64| millipoints as f64 / f64::from(equity::SCALE);
        let word_loss =
            |k: &bites::Bites| points(mutex_guard.word_loss.get(k).copied().unwrap_or(0));
        let mut key = Vec::new();
        let mut rack_loss = |k: &bites::Bites| {
            key.clear();
            key.extend_from_slice(k);
            key.sort_unstable();
            points(mutex_guard.rack_loss.get(&key[..]).copied().unwrap_or(0))
        };

        let mut csv_out =
            csv::Writer::from_path(claim_output_path(&format!("playability-{run_identifier}"))?)?;
        let mut cur_word_ser = String::new();
        csv_out.serialize((
            "",
            total_equity,
            row_count,
            points(mutex_guard.word_loss.values().sum()),
            points(mutex_guard.rack_loss.values().sum()),
            mutex_guard.move_loss.values().sum::<f64>(),
        ))?;
        for (k, fv) in kv.iter() {
            cur_word_ser.clear();
            for &tile in k.iter() {
                // using of_board because blanks should not be possible.
                cur_word_ser.push_str(game_config.alphabet().of_board(tile).unwrap());
            }
            csv_out.serialize((
                &cur_word_ser,
                fv.equity,
                fv.count,
                word_loss(k),
                rack_loss(k),
                mutex_guard.move_loss.get(*k).copied().unwrap_or(0.0),
            ))?;
        }
    }

    writeln!(
        boxed_stdout_or_stderr(),
        "After {} seconds, have played {} games ({} moves) for {}",
        t0.elapsed().as_secs(),
        completed_games.load(std::sync::atomic::Ordering::Relaxed),
        completed_moves.load(std::sync::atomic::Ordering::Relaxed),
        run_identifier
    )?;

    Ok(())
}

#[inline]
fn plural<'a>(n: u64, singular: &'a str, plural: &'a str) -> &'a str {
    if n == 1 { singular } else { plural }
}

struct GameStats {
    p0_wins: u64,
    p0_losses: u64,
    p0_draws: u64,
    p0_score: stats::Stats,
    p1_score: stats::Stats,
    turns: stats::Stats,
    played_out: u64,
    zero_scores: u64,
}

impl GameStats {
    fn new() -> Self {
        Self {
            p0_wins: 0,
            p0_losses: 0,
            p0_draws: 0,
            p0_score: stats::Stats::new(),
            p1_score: stats::Stats::new(),
            turns: stats::Stats::new(),
            played_out: 0,
            zero_scores: 0,
        }
    }

    #[inline]
    fn add_game(
        &mut self,
        p0_final: i32,
        p1_final: i32,
        turns: u32,
        end_reason: game_state::CheckGameEnded,
    ) {
        self.p0_score
            .update(f64::from(equity::Equity::new(p0_final).descaled().raw()));
        self.p1_score
            .update(f64::from(equity::Equity::new(p1_final).descaled().raw()));
        self.turns.update(f64::from(turns));
        match end_reason {
            game_state::CheckGameEnded::PlayedOut => self.played_out += 1,
            game_state::CheckGameEnded::ZeroScores => self.zero_scores += 1,
            game_state::CheckGameEnded::NotEnded => {}
        }
        match p0_final.cmp(&p1_final) {
            std::cmp::Ordering::Greater => self.p0_wins += 1,
            std::cmp::Ordering::Less => self.p0_losses += 1,
            std::cmp::Ordering::Equal => self.p0_draws += 1,
        }
    }

    #[inline]
    fn merge(&mut self, other: &GameStats) {
        self.p0_wins += other.p0_wins;
        self.p0_losses += other.p0_losses;
        self.p0_draws += other.p0_draws;
        self.p0_score.update_bulk(&other.p0_score);
        self.p1_score.update_bulk(&other.p1_score);
        self.turns.update_bulk(&other.turns);
        self.played_out += other.played_out;
        self.zero_scores += other.zero_scores;
    }

    #[inline(always)]
    fn total_games(&self) -> u64 {
        self.p0_wins + self.p0_losses + self.p0_draws
    }

    #[inline]
    fn print(&self, label: &str) -> std::io::Result<()> {
        let total = self.total_games();
        if total == 0 {
            return Ok(());
        }
        let p0_total = self.p0_wins as f64 + self.p0_draws as f64 / 2.0;
        let p1_total = total as f64 - p0_total;
        writeln!(std::io::stdout(), "{label}")?;
        writeln!(
            std::io::stdout(),
            "  turns per game: {:.2} (sd={:.2})",
            self.turns.mean(),
            self.turns.standard_deviation(),
        )?;
        writeln!(
            std::io::stdout(),
            "  played out: {} ({:.2}%)  zero scores: {} ({:.2}%)",
            self.played_out,
            self.played_out as f64 / total as f64 * 100.0,
            self.zero_scores,
            self.zero_scores as f64 / total as f64 * 100.0,
        )?;
        writeln!(
            std::io::stdout(),
            "  p0 (klv0): {:.1} ({:.2}%)  p1 (klv1): {:.1} ({:.2}%)",
            p0_total,
            p0_total / total as f64 * 100.0,
            p1_total,
            p1_total / total as f64 * 100.0,
        )?;
        writeln!(
            std::io::stdout(),
            "  wins: {} ({:.2}%)  losses: {} ({:.2}%)  draws: {} ({:.2}%)",
            self.p0_wins,
            self.p0_wins as f64 / total as f64 * 100.0,
            self.p0_losses,
            self.p0_losses as f64 / total as f64 * 100.0,
            self.p0_draws,
            self.p0_draws as f64 / total as f64 * 100.0,
        )?;
        writeln!(
            std::io::stdout(),
            "  score: p0={:.2} (sd={:.2})  p1={:.2} (sd={:.2})",
            self.p0_score.mean(),
            self.p0_score.standard_deviation(),
            self.p1_score.mean(),
            self.p1_score.standard_deviation(),
        )?;
        print_compare_lead(p0_total, p1_total, total)
    }

    #[inline]
    fn print_porcelain(&self) -> std::io::Result<()> {
        print_compare_porcelain(
            self.p0_wins,
            self.p0_losses,
            self.p0_draws,
            self.p0_score.mean(),
            self.p1_score.mean(),
        )
    }
}

// which seat leads, and the confidence that it does
#[inline]
fn print_compare_lead(p0_total: f64, p1_total: f64, total: u64) -> std::io::Result<()> {
    let corrected_pct = (p0_total.max(p1_total) - 0.5) / total as f64;
    if corrected_pct > 0.5 {
        let z = (corrected_pct - 0.5) * 2.0 * (total as f64).sqrt();
        let confidence = stats::NormalDistribution::cumulative_normal_density(z) * 100.0;
        let leading = if p0_total > p1_total {
            "p0 (klv0)"
        } else {
            "p1 (klv1)"
        };
        writeln!(
            std::io::stdout(),
            "  {leading} leads, confidence: {confidence:.2}%"
        )?;
    } else {
        writeln!(std::io::stdout(), "  no significant difference")?;
    }
    Ok(())
}

// compare's machine-readable block, a name and its value a line, which
// compare-combine reads back
#[inline]
fn print_compare_porcelain(
    p0_wins: u64,
    p0_losses: u64,
    p0_draws: u64,
    p0_score: f64,
    p1_score: f64,
) -> std::io::Result<()> {
    let total = p0_wins + p0_losses + p0_draws;
    if total == 0 {
        return Ok(());
    }
    let p0_total = p0_wins as f64 + p0_draws as f64 / 2.0;
    let p1_total = total as f64 - p0_total;
    let corrected_pct = (p0_total.max(p1_total) - 0.5) / total as f64;
    let confidence = if corrected_pct > 0.5 {
        let z = (corrected_pct - 0.5) * 2.0 * (total as f64).sqrt();
        stats::NormalDistribution::cumulative_normal_density(z) * 100.0
    } else {
        0.0
    };
    writeln!(
        std::io::stdout(),
        "WCMP_P0_PCT {:.4}",
        p0_total / total as f64 * 100.0
    )?;
    writeln!(
        std::io::stdout(),
        "WCMP_P1_PCT {:.4}",
        p1_total / total as f64 * 100.0
    )?;
    writeln!(
        std::io::stdout(),
        "WCMP_P0_WINS_PCT {:.4}",
        p0_wins as f64 / total as f64 * 100.0
    )?;
    writeln!(
        std::io::stdout(),
        "WCMP_DRAWS_PCT {:.4}",
        p0_draws as f64 / total as f64 * 100.0
    )?;
    writeln!(std::io::stdout(), "WCMP_CONF_PCT {confidence:.4}")?;
    writeln!(
        std::io::stdout(),
        "WCMP_LEADER {}",
        if p0_total >= p1_total { 0 } else { 1 }
    )?;
    writeln!(std::io::stdout(), "WCMP_GAMES {total}")?;
    writeln!(std::io::stdout(), "WCMP_PAIRS {}", total / 2)?;
    writeln!(std::io::stdout(), "WCMP_P0_WINS {p0_wins}")?;
    writeln!(std::io::stdout(), "WCMP_P0_LOSSES {p0_losses}")?;
    writeln!(std::io::stdout(), "WCMP_P0_DRAWS {p0_draws}")?;
    writeln!(std::io::stdout(), "WCMP_P0_SCORE {p0_score:.6}")?;
    writeln!(std::io::stdout(), "WCMP_P1_SCORE {p1_score:.6}")?;
    Ok(())
}

// one block of a compare report, as its lines are read
struct CompareBlock {
    games: Option<u64>,
    p0_wins: Option<u64>,
    p0_losses: Option<u64>,
    p0_draws: Option<u64>,
    p0_score: Option<f64>,
    p1_score: Option<f64>,
}

// compare reports' games added up from their machine-readable blocks, so that
// runs of one comparison on several seeds read as one run
struct CompareTotals {
    reports: u64,
    p0_wins: u64,
    p0_losses: u64,
    p0_draws: u64,
    p0_score_sum: f64,
    p1_score_sum: f64,
}

impl CompareTotals {
    // every block in the reader: each starts at its WCMP_P0_PCT line, and
    // anything that is not a block's line is passed over
    #[inline]
    fn read(reader: impl std::io::BufRead) -> error::Returns<Self> {
        let mut totals = Self {
            reports: 0,
            p0_wins: 0,
            p0_losses: 0,
            p0_draws: 0,
            p0_score_sum: 0.0,
            p1_score_sum: 0.0,
        };
        let mut block: Option<CompareBlock> = None;
        for line in reader.lines() {
            let line = line?;
            let Some((name, value)) = line.trim_end().split_once(' ') else {
                continue;
            };
            if name == "WCMP_P0_PCT" {
                if let Some(b) = block.take() {
                    totals.add(b)?;
                }
                block = Some(CompareBlock {
                    games: None,
                    p0_wins: None,
                    p0_losses: None,
                    p0_draws: None,
                    p0_score: None,
                    p1_score: None,
                });
                continue;
            }
            let Some(b) = block.as_mut() else {
                continue;
            };
            match name {
                "WCMP_GAMES" => b.games = Some(value.parse()?),
                "WCMP_P0_WINS" => b.p0_wins = Some(value.parse()?),
                "WCMP_P0_LOSSES" => b.p0_losses = Some(value.parse()?),
                "WCMP_P0_DRAWS" => b.p0_draws = Some(value.parse()?),
                "WCMP_P0_SCORE" => b.p0_score = Some(value.parse()?),
                "WCMP_P1_SCORE" => b.p1_score = Some(value.parse()?),
                _ => {}
            }
        }
        if let Some(b) = block.take() {
            totals.add(b)?;
        }
        if totals.reports == 0 {
            wolges::return_error!("no compare report's block (WCMP_P0_PCT) found".to_string());
        }
        Ok(totals)
    }

    #[inline]
    fn add(&mut self, b: CompareBlock) -> error::Returns<()> {
        let report = self.reports + 1;
        let (
            Some(games),
            Some(p0_wins),
            Some(p0_losses),
            Some(p0_draws),
            Some(p0_score),
            Some(p1_score),
        ) = (
            b.games,
            b.p0_wins,
            b.p0_losses,
            b.p0_draws,
            b.p0_score,
            b.p1_score,
        )
        else {
            wolges::return_error!(format!(
                "report {report} has no wins, losses, draws, and scores in its block: compare it again with this leave"
            ));
        };
        if p0_wins + p0_losses + p0_draws != games {
            wolges::return_error!(format!(
                "report {report} counts {p0_wins} wins, {p0_losses} losses, and {p0_draws} draws, not its {games} games"
            ));
        }
        self.reports = report;
        self.p0_wins += p0_wins;
        self.p0_losses += p0_losses;
        self.p0_draws += p0_draws;
        self.p0_score_sum += p0_score * games as f64;
        self.p1_score_sum += p1_score * games as f64;
        Ok(())
    }

    #[inline]
    fn print(&self) -> std::io::Result<()> {
        let total = self.p0_wins + self.p0_losses + self.p0_draws;
        let p0_total = self.p0_wins as f64 + self.p0_draws as f64 / 2.0;
        let p1_total = total as f64 - p0_total;
        let p0_score = self.p0_score_sum / total as f64;
        let p1_score = self.p1_score_sum / total as f64;
        writeln!(
            std::io::stdout(),
            "{} games ({} pairs) in {} {}:",
            total,
            total / 2,
            self.reports,
            plural(self.reports, "report", "reports")
        )?;
        writeln!(
            std::io::stdout(),
            "  p0 (klv0): {:.1} ({:.2}%)  p1 (klv1): {:.1} ({:.2}%)",
            p0_total,
            p0_total / total as f64 * 100.0,
            p1_total,
            p1_total / total as f64 * 100.0,
        )?;
        writeln!(
            std::io::stdout(),
            "  wins: {} ({:.2}%)  losses: {} ({:.2}%)  draws: {} ({:.2}%)",
            self.p0_wins,
            self.p0_wins as f64 / total as f64 * 100.0,
            self.p0_losses,
            self.p0_losses as f64 / total as f64 * 100.0,
            self.p0_draws,
            self.p0_draws as f64 / total as f64 * 100.0,
        )?;
        writeln!(
            std::io::stdout(),
            "  score: p0={p0_score:.2}  p1={p1_score:.2}"
        )?;
        print_compare_lead(p0_total, p1_total, total)?;
        print_compare_porcelain(
            self.p0_wins,
            self.p0_losses,
            self.p0_draws,
            p0_score,
            p1_score,
        )
    }
}

struct GamePairStats {
    all: GameStats,
    divergent: GameStats,
    timed: [(u64, u64); 2], // each seat's Simmer::timed_decisions
}

impl GamePairStats {
    fn new() -> Self {
        Self {
            all: GameStats::new(),
            divergent: GameStats::new(),
            timed: [(0, 0); 2],
        }
    }

    fn add_game(
        &mut self,
        p0_final: i32,
        p1_final: i32,
        turns: u32,
        end_reason: game_state::CheckGameEnded,
        divergent: bool,
    ) {
        self.all
            .add_game(p0_final, p1_final, turns, end_reason.clone());
        if divergent {
            self.divergent
                .add_game(p0_final, p1_final, turns, end_reason);
        }
    }

    fn merge(&mut self, other: &GamePairStats) {
        self.all.merge(&other.all);
        self.divergent.merge(&other.divergent);
        for (mine, theirs) in self.timed.iter_mut().zip(other.timed) {
            mine.0 += theirs.0;
            mine.1 += theirs.1;
        }
    }

    fn print(&self) -> std::io::Result<()> {
        let all_total = self.all.total_games();
        let all_pairs = all_total / 2;
        self.all.print(&format!(
            "{all_total} {} ({all_pairs} {}):",
            plural(all_total, "game", "games"),
            plural(all_pairs, "pair", "pairs"),
        ))?;
        let div_total = self.divergent.total_games();
        if div_total > 0 && div_total < all_total {
            let div_pairs = div_total / 2;
            self.divergent.print(&format!(
                "\n{div_total} divergent {} ({div_pairs} {} = {:.2}%):",
                plural(div_total, "game", "games"),
                plural(div_pairs, "pair", "pairs"),
                div_pairs as f64 / all_pairs as f64 * 100.0,
            ))?;
        }

        self.all.print_porcelain()
    }
}

struct WinpctTables<'a, N: kwg::Node, L: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    vocab: &'a wolges::movegen::Vocab<'a, N>,
    arc_klv: &'a klv::Klv<L>,
}

#[inline]
fn winpct_play_game<N: kwg::Node, L: kwg::Node>(
    tables: WinpctTables<'_, N, L>,
    move_generator: &mut BulkGenerator,
    game_state: &mut game_state::GameState,
    rng: &mut GameRng,
    snapshots: &mut Vec<(usize, usize, usize, usize, i32)>,
    final_scores: &mut [i32],
) -> error::Returns<()> {
    let WinpctTables {
        game_config,
        vocab,
        arc_klv,
    } = tables;
    snapshots.clear();
    let graphs = vocab;
    loop {
        let mover = game_state.turn as usize;
        let other = 1 - mover;
        let lead = game_state.players[mover].score.descaled().raw()
            - game_state.players[other].score.descaled().raw();
        snapshots.push((
            game_state.bag.len(),
            game_state.players[mover].rack.len(),
            game_state.players[other].rack.len(),
            mover,
            lead,
        ));
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, arc_klv);
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &board_snapshot,
            rack: &game_state.current_player().rack,
            max_gen: 1,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let play = &move_generator.plays()[0].play;
        game_state.play(game_config, rng, play)?;
        match game_state.check_game_ended(game_config, final_scores)? {
            game_state::CheckGameEnded::NotEnded => {}
            _ => break,
        }
        game_state.next_turn()?;
    }
    Ok(())
}

#[inline]
fn generate_winpct_table<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv: std::sync::Arc<klv::Klv<L>>,
    out_path: &str,
    GamesParams {
        num_games,
        seed,
        threads,
        lean,
        quiet,
    }: GamesParams,
) -> error::Returns<()> {
    let t0 = std::time::Instant::now();
    let game_config = std::sync::Arc::new(game_config);
    let seed = seed_or_random(seed)?;
    let num_threads = threads.max(1).min(usize::try_from(num_games.max(1))?);
    use_writer(out_path);
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct: seed {seed}, {num_games} games, {num_threads} threads"
    )?;
    let kwg = std::sync::Arc::new(kwg);
    let next_game = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let shared = std::sync::Mutex::new(win_pct::WinPctAccumulator::new());

    let vocab = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;

    std::thread::scope(|s| -> error::Returns<()> {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(s.spawn(|| -> error::Returns<()> {
                let mut move_generator = BulkGenerator::new(&game_config, lean);
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut acc = win_pct::WinPctAccumulator::new();

                let mut snapshots = Vec::<(usize, usize, usize, usize, i32)>::new();
                loop {
                    let g = next_game.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if g >= num_games {
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, g);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    winpct_play_game(
                        WinpctTables {
                            game_config: &game_config,
                            vocab,
                            arc_klv: &arc_klv,
                        },
                        &mut move_generator,
                        &mut game_state,
                        &mut rng,
                        &mut snapshots,
                        &mut final_scores,
                    )?;

                    for &(bag, my, opp, mover, lead) in &snapshots {
                        let mover_final = equity::Equity::new(final_scores[mover]).descaled().raw()
                            - equity::Equity::new(final_scores[1 - mover])
                                .descaled()
                                .raw();
                        acc.record(bag, my, opp, lead, mover_final)?;
                    }
                    let done =
                        finished_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let secs = t0.elapsed().as_secs();
                    if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "After {secs} seconds, have played {done} of {num_games} games"
                        )
                        .ok();
                    }
                }
                shared.lock().unwrap().merge(&acc)?;
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    })?;

    let acc = shared.into_inner().unwrap();

    let mut out = std::io::BufWriter::new(make_writer(out_path)?);
    acc.to_csv(&mut out)?;
    out.flush()?;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct: {num_games} games in {}s",
        t0.elapsed().as_secs()
    )?;
    Ok(())
}

#[derive(Clone, Default)]
struct WinpctBand {
    n: u64,
    missing: u64,
    brier_table: f64,
    brier_sigmoid: f64,
    predicted: f64,
    observed: f64,
}

impl WinpctBand {
    #[inline]
    fn add(&mut self, other: &WinpctBand) {
        self.n += other.n;
        self.missing += other.missing;
        self.brier_table += other.brier_table;
        self.brier_sigmoid += other.brier_sigmoid;
        self.predicted += other.predicted;
        self.observed += other.observed;
    }
}

#[inline]
fn generate_winpct_eval<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv: std::sync::Arc<klv::Klv<L>>,
    table: win_pct::WinPctTable,
    GamesParams {
        num_games,
        seed,
        threads,
        lean,
        quiet,
    }: GamesParams,
) -> error::Returns<()> {
    let t0 = std::time::Instant::now();
    let game_config = std::sync::Arc::new(game_config);
    let table = std::sync::Arc::new(table);
    let seed = seed_or_random(seed)?;
    let num_threads = threads.max(1).min(usize::try_from(num_games.max(1))?);
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: seed {seed}, {num_games} games, {num_threads} threads"
    )?;
    let kwg = std::sync::Arc::new(kwg);
    let next_game = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);

    let band_width = game_config.rack_size().max(1) as usize;
    let num_bands = game_config.alphabet().num_tiles() as usize / band_width + 1;
    let shared = std::sync::Mutex::new(vec![WinpctBand::default(); num_bands]);

    let vocab = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;

    std::thread::scope(|s| -> error::Returns<()> {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            handles.push(s.spawn(|| -> error::Returns<()> {
                let mut move_generator = BulkGenerator::new(&game_config, lean);
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut snapshots = Vec::<(usize, usize, usize, usize, i32)>::new();
                let mut bands = vec![WinpctBand::default(); num_bands];
                loop {
                    let g = next_game.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if g >= num_games {
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, g);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    winpct_play_game(
                        WinpctTables {
                            game_config: &game_config,
                            vocab,
                            arc_klv: &arc_klv,
                        },
                        &mut move_generator,
                        &mut game_state,
                        &mut rng,
                        &mut snapshots,
                        &mut final_scores,
                    )?;
                    for &(bag, my, opp, mover, lead) in &snapshots {
                        let mover_final = equity::Equity::new(final_scores[mover]).descaled().raw()
                            - equity::Equity::new(final_scores[1 - mover])
                                .descaled()
                                .raw();
                        let result = match mover_final.signum() {
                            1 => 1.0f64,
                            -1 => 0.0,
                            _ => 0.5,
                        };
                        let sig = wolges::simmer::win_prob_unfinished(
                            lead.saturating_mul(equity::SCALE),
                            bag + my + opp,
                        );
                        let band = &mut bands[(bag / band_width).min(num_bands - 1)];
                        let tab = match table.get_opt(lead, bag, my, opp)? {
                            Some(tab) => f64::from(tab),
                            None => {
                                band.missing += 1;
                                sig
                            }
                        };
                        band.n += 1;
                        band.brier_table += (tab - result) * (tab - result);
                        band.brier_sigmoid += (sig - result) * (sig - result);
                        band.predicted += tab;
                        band.observed += result;
                    }
                    let done =
                        finished_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let secs = t0.elapsed().as_secs();
                    if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "After {secs} seconds, have played {done} of {num_games} games"
                        )
                        .ok();
                    }
                }
                let mut acc = shared.lock().unwrap();
                for (total, band) in acc.iter_mut().zip(&bands) {
                    total.add(band);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    })?;

    let bands = shared.into_inner().unwrap();
    let mut all = WinpctBand::default();
    for band in &bands {
        all.add(band);
    }
    let d = all.n.max(1) as f64;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: {} samples, brier table={:.5} sigmoid={:.5} (lower better)",
        all.n,
        all.brier_table / d,
        all.brier_sigmoid / d
    )?;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: {} samples had no table row and were scored by the sigmoid",
        all.missing
    )?;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: bag\tsamples\tmissing\tbrier table\tbrier sigmoid\tpredicted\tobserved"
    )?;
    for (i, band) in bands.iter().enumerate().filter(|(_, band)| band.n > 0) {
        let d = band.n as f64;
        writeln!(
            boxed_stdout_or_stderr(),
            "winpct-eval: {}-{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}",
            i * band_width,
            (i + 1) * band_width - 1,
            band.n,
            band.missing,
            band.brier_table / d,
            band.brier_sigmoid / d,
            band.predicted / d,
            band.observed / d
        )?;
    }
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: {num_games} games in {}s",
        t0.elapsed().as_secs()
    )?;
    Ok(())
}

#[derive(Clone, clap::ValueEnum)]
enum SeatPicker {
    Hasty,
    Dynamic,
    Simmer,
    SimmerDynamicRoot, // a simmer whose field is ranked by dynamic leaves
    Deft,
}

// how a seat picks its moves once the bag is empty, when not as its own picker
#[derive(Clone, clap::ValueEnum)]
enum EndPicker {
    Hasty,
    Deft,
}

// the picker a seat hands over to once the bag is empty, deft within window
#[inline]
fn end_picker<'a, N: kwg::Node, L: kwg::Node>(
    endgame: EndPicker,
    window: i32,
) -> move_picker::MovePicker<'a, N, L> {
    match endgame {
        EndPicker::Hasty => move_picker::MovePicker::Hasty,
        EndPicker::Deft => move_picker::MovePicker::Deft(move_picker::Deft::new(window, None)),
    }
}

// the picker a seat moves with: the one it hands over to, once the bag is empty
// and it has one, else its own
#[inline(always)]
fn seat_driver<'d, 'a, N: kwg::Node, L: kwg::Node>(
    own: &'d mut move_picker::MovePicker<'a, N, L>,
    end: &'d mut Option<move_picker::MovePicker<'a, N, L>>,
    bag_empty: bool,
) -> &'d mut move_picker::MovePicker<'a, N, L> {
    match end {
        Some(end) if bag_empty => end,
        _ => own,
    }
}

// whether a seat is deft at some point, and so takes a window
#[inline(always)]
fn ever_deft(picker: SeatPicker, endgame: Option<EndPicker>) -> bool {
    matches!(picker, SeatPicker::Deft) || matches!(endgame, Some(EndPicker::Deft))
}

// whether a seat is hasty throughout
#[inline(always)]
fn hasty_throughout(picker: SeatPicker, endgame: Option<EndPicker>) -> bool {
    matches!(picker, SeatPicker::Hasty) && matches!(endgame, None | Some(EndPicker::Hasty))
}

#[inline]
fn picker_name(picker: SeatPicker) -> &'static str {
    match picker {
        SeatPicker::Hasty => "hasty",
        SeatPicker::Dynamic => "dynamic",
        SeatPicker::Simmer => "simmer",
        SeatPicker::SimmerDynamicRoot => "simmer-dynamic-root",
        SeatPicker::Deft => "deft",
    }
}

const SIM_FIELD_PROBE_RACKS: &[&str] = &["ADEINRT", "AEGIOTU", "CDIOUVW", "AAIIOUU"];

#[inline]
fn sim_field_check<N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    seed: u64,
    turns: u32,
    lean: bool,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let graphs = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;
    let alphabet = game_config.alphabet();
    let rack_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let mut rng = GameRng::seed_from_u64(seed);
    let mut game_state = game_state::GameState::new(&game_config);
    game_state.reset_and_draw_tiles(&game_config, &mut rng);
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
    let mut scratch = Vec::new();
    let play_one_greedy_turn = |game_state: &mut game_state::GameState,
                                rng: &mut GameRng,
                                move_generator: &mut movegen::KurniaMoveGenerator|
     -> error::Returns<bool> {
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::new(
                &game_state.board_tiles,
                &game_config,
                graphs,
                &klv,
            ),
            rack: &game_state.current_player().rack,
            max_gen: 1,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let play = move_generator.plays[0].play.clone();
        game_state.play(&game_config, rng, &play)?;
        let mut final_scores = vec![0i32; game_config.num_players() as usize];
        match game_state.check_game_ended(&game_config, &mut final_scores)? {
            game_state::CheckGameEnded::NotEnded => {
                game_state.next_turn()?;
                Ok(true)
            }
            _ => Ok(false),
        }
    };
    for _ in 0..turns {
        if !play_one_greedy_turn(&mut game_state, &mut rng, &mut move_generator)? {
            return Err("the game ended before the board filled; lower the turn count".into());
        }
    }

    let mut failures = 0usize;
    let mut probe = |game_state: &game_state::GameState,
                     move_generator: &mut movegen::KurniaMoveGenerator,
                     scratch: &mut Vec<movegen::ValuedMove>,
                     label: &str|
     -> error::Returns<usize> {
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, &klv);
        let rack = &game_state.current_player().rack;
        let num_exchanges = game_state.current_player().num_exchanges;
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &board_snapshot,
            rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        let rank = move_generator
            .plays
            .iter()
            .position(|valued_move| matches!(valued_move.play, movegen::Play::Exchange { .. }));
        let num_moves = move_generator.plays.len();
        move_picker::gen_simmer_candidates(
            &mut filtered_movegen,
            move_generator,
            &board_snapshot,
            rack,
            num_exchanges,
            move_picker::FieldShape {
                max_gen: move_picker::SIMMER_FIELD.max_gen,
                nonplacing_quota: 0,
            },
            scratch,
        )?;
        let without = count_nonplacing_plays(&move_generator.plays);
        move_picker::gen_simmer_candidates(
            &mut filtered_movegen,
            move_generator,
            &board_snapshot,
            rack,
            num_exchanges,
            move_picker::SIMMER_FIELD,
            scratch,
        )?;
        let with = count_nonplacing_plays(&move_generator.plays);
        writeln!(
            std::io::stdout(),
            "{label}: {}; field of {} holds {without} without the quota, {with} with it",
            match rank {
                Some(rank) => format!(
                    "best places-nothing move ranks {} of {num_moves} by static equity",
                    rank + 1
                ),
                None => "only tile plays are generated".to_string(),
            },
            move_picker::SIMMER_FIELD.max_gen,
        )?;
        Ok(with)
    };

    for rack_str in SIM_FIELD_PROBE_RACKS {
        let mut rack = Vec::new();
        rack_reader.set_word(rack_str, &mut rack)?;
        game_state.players[game_state.turn as usize].rack = rack;
        let with = probe(
            &game_state,
            &mut move_generator,
            &mut scratch,
            &format!("rack {rack_str}"),
        )?;
        if with == 0 {
            writeln!(
                boxed_stdout_or_stderr(),
                "FAIL: rack {rack_str} field holds no move that places nothing"
            )?;
            failures += 1;
        }
    }

    let exchange_tile_limit = game_config.exchange_tile_limit();
    let mut extra_turns = 0u32;
    while move_generator.num_tiles_in_bag() >= i32::from(exchange_tile_limit) {
        if !play_one_greedy_turn(&mut game_state, &mut rng, &mut move_generator)? {
            return Err("the game ended before the bag ran down".into());
        }
        extra_turns += 1;
    }
    writeln!(
        std::io::stdout(),
        "after {} more turns the bag holds {}, under the {exchange_tile_limit} an exchange needs",
        extra_turns,
        move_generator.num_tiles_in_bag(),
    )?;
    let with = probe(
        &game_state,
        &mut move_generator,
        &mut scratch,
        "bag too short to exchange",
    )?;
    if with == 0 {
        writeln!(
            boxed_stdout_or_stderr(),
            "FAIL: field holds no pass once exchanging is illegal"
        )?;
        failures += 1;
    }

    if failures == 0 {
        writeln!(std::io::stdout(), "SIM_FIELD_OK")?;
        Ok(())
    } else {
        wolges::return_error!(format!("{failures} field checks failed"))
    }
}

#[inline]
fn count_nonplacing_plays(plays: &[movegen::ValuedMove]) -> usize {
    plays
        .iter()
        .filter(|valued_move| matches!(valued_move.play, movegen::Play::Exchange { .. }))
        .count()
}

#[inline]
fn sim_chunk_check<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    &SimChunkCheck {
        kwg: _,
        klv: _,
        iters,
        seed,
        trials,
        lean,
        quiet,
    }: &SimChunkCheck,
) -> error::Returns<()> {
    if iters < 2 {
        return Err("sim-chunk-check needs at least two iterations".into());
    }
    let (game_config, kwg, klv) = (
        std::sync::Arc::new(game_config),
        std::sync::Arc::new(kwg),
        std::sync::Arc::new(klv),
    );
    let vocab = &if lean {
        wolges::movegen::Vocab::bare(&kwg)
    } else {
        wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?
    };
    let mut rng = GameRng::seed_from_u64(seed);
    let mut game_state = game_state::GameState::new(&game_config);
    game_state.reset_and_draw_tiles(&game_config, &mut rng);
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot: &movegen::BoardSnapshot::new(
            &game_state.board_tiles,
            &game_config,
            vocab,
            &klv,
        ),
        rack: &game_state.current_player().rack,
        max_gen: 100,
        num_exchanges_by_this_player: game_state.current_player().num_exchanges,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves: None,
    })?;
    let mut driver = move_picker::Simmer::<_, _, true>::new(
        &game_config,
        vocab,
        &klv,
        move_picker::SimmerParams {
            num_sim_iters: iters,
            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
            sim_threads: 1,
            win_pct_table: None,
            quiet,
            memory: None,
        },
    )?;
    driver.reseed(seed);
    driver.begin_decision(&move_generator, &game_state, iters, &[])?;
    let whole = driver.leaderboard(usize::MAX);
    writeln!(
        std::io::stdout(),
        "one call of {iters}: {} candidates",
        whole.len()
    )?;

    let mut mismatches = 0u32;
    for trial in 0..trials {
        let mut chunks = Vec::new();
        let mut left = iters;
        while left > 0 {
            let take = rng.random_range(1..=left);
            chunks.push(take);
            left -= take;
        }
        driver.reseed(seed);
        driver.begin_decision(&move_generator, &game_state, chunks[0], &[])?;
        for &chunk in &chunks[1..] {
            driver.resume(&move_generator, chunk)?;
        }
        let split = driver.leaderboard(usize::MAX);
        if split == whole {
            writeln!(
                std::io::stdout(),
                "trial {trial}: {} chunks {chunks:?} match",
                chunks.len()
            )?;
        } else {
            mismatches += 1;
            writeln!(
                boxed_stdout_or_stderr(),
                "FAIL trial {trial}: {} chunks {chunks:?} disagree with the one-call run",
                chunks.len(),
            )?;
            for (i, (a, b)) in whole.iter().zip(split.iter()).enumerate() {
                if a != b {
                    writeln!(
                        boxed_stdout_or_stderr(),
                        "  row {i}: one call {a:?} vs chunked {b:?}"
                    )?;
                }
            }
        }
    }
    if mismatches == 0 {
        writeln!(std::io::stdout(), "SIM_CHUNK_OK")?;
        Ok(())
    } else {
        wolges::return_error!(format!("{mismatches} of {trials} chunkings disagreed"))
    }
}

#[derive(Debug, PartialEq)]
struct RecallOne {
    static_rank: Option<usize>,
    in_field: bool,
    chosen: bool,
}

// a sim's decision of the position on a field of this many tile plays, by a
// driver kept for the run, reseeded
struct RecallBudget {
    field: usize,
    iters: u64,
}

#[inline]
fn sim_decide<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    game_state: &game_state::GameState,
    move_generator: &mut movegen::KurniaMoveGenerator,
    driver: &mut move_picker::Simmer<'_, N, L, false>,
    scratch: &mut Vec<movegen::ValuedMove>,
    RecallBudget { field, iters }: RecallBudget,
    seed: u64,
) -> error::Returns<movegen::Play> {
    move_picker::gen_simmer_candidates(
        &mut move_filter::GenMoves::Unfiltered,
        move_generator,
        board_snapshot,
        &game_state.current_player().rack,
        game_state.current_player().num_exchanges,
        move_picker::FieldShape {
            max_gen: field,
            nonplacing_quota: move_picker::SIMMER_FIELD.nonplacing_quota,
        },
        scratch,
    )?;
    driver.reseed(seed);
    driver.begin_decision(move_generator, game_state, iters, &[])?;
    Ok(move_generator.plays[driver.best_so_far()].play.clone())
}

#[inline]
fn sim_recall<N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
    game_config: &std::sync::Arc<game_config::GameConfig>,
    kwg: &std::sync::Arc<kwg::Kwg<N>>,
    klv: &std::sync::Arc<klv::Klv<L>>,
    a: &SimRecall,
    sim_threads: usize,
) -> error::Returns<Vec<RecallOne>> {
    let vocab = &wolges::movegen::Vocab::new(
        game_config,
        kwg,
        if a.lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;
    let mut rng = GameRng::seed_from_u64(a.seed);
    let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
    let mut game_state = game_state::GameState::new(game_config);
    game_state.reset_and_draw_tiles(game_config, &mut rng);
    let mut tally = Vec::new();
    let mut final_scores = vec![0i32; game_config.num_players() as usize];
    // the reference's driver and the decision's, made once, and their scratch
    let driver = |iters| {
        move_picker::Simmer::<_, _, false>::new(
            game_config,
            vocab,
            klv,
            move_picker::SimmerParams {
                num_sim_iters: iters,
                num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                sim_threads,
                win_pct_table: None,
                quiet: true,
                memory: None,
            },
        )
    };
    let mut reference_driver = driver(a.reference_iters)?;
    let mut chosen_driver = driver(a.iters)?;
    let mut scratch = Vec::new();
    let mut ranked = Vec::new(); // each position's plays, best first
    let graphs = vocab;
    while (tally.len() as u64) < a.positions {
        let board_snapshot =
            movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &board_snapshot,
            rack: &game_state.current_player().rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        ranked.clear();
        ranked.extend((move_generator.plays.iter()).map(|valued_move| valued_move.play.clone()));
        let static_best = ranked[0].clone();
        if game_state.bag.len() >= game_config.rack_size() as usize {
            let reference = sim_decide(
                &board_snapshot,
                &game_state,
                &mut move_generator,
                &mut reference_driver,
                &mut scratch,
                RecallBudget {
                    field: a.reference_field,
                    iters: a.reference_iters,
                },
                rng.next_u64(),
            )?;
            let chosen = sim_decide(
                &board_snapshot,
                &game_state,
                &mut move_generator,
                &mut chosen_driver,
                &mut scratch,
                RecallBudget {
                    field: a.field,
                    iters: a.iters,
                },
                rng.next_u64(),
            )?;
            tally.push(RecallOne {
                static_rank: ranked.iter().position(|play| *play == reference),
                in_field: (move_generator.plays.iter())
                    .any(|valued_move| valued_move.play == reference),
                chosen: chosen == reference,
            });
        }
        game_state.play(game_config, &mut rng, &static_best)?;
        match game_state.check_game_ended(game_config, &mut final_scores)? {
            game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
            _ => game_state.reset_and_draw_tiles(game_config, &mut rng),
        }
    }
    Ok(tally)
}

#[inline]
fn wilson_interval(k: usize, n: usize) -> (f64, f64) {
    const Z: f64 = 1.96;
    let (k, n) = (k as f64, n as f64);
    let p = k / n;
    let center = (p + Z * Z / (2.0 * n)) / (1.0 + Z * Z / n);
    let half = Z * (p * (1.0 - p) / n + Z * Z / (4.0 * n * n)).sqrt() / (1.0 + Z * Z / n);
    ((center - half).max(0.0), (center + half).min(1.0))
}

#[inline]
fn print_sim_recall(tally: &[RecallOne], a: &SimRecall) -> error::Returns<()> {
    let n = tally.len();
    let mut out = std::io::stdout();
    let line = |out: &mut std::io::Stdout, what: &str, k: usize| -> std::io::Result<()> {
        let (lo, hi) = wilson_interval(k, n);
        writeln!(
            out,
            "{what}: {k} of {n} ({:.2}%, 95% {:.2}%..{:.2}%)",
            100.0 * k as f64 / n as f64,
            100.0 * lo,
            100.0 * hi
        )
    };
    writeln!(
        out,
        "decision: {} tile plays, {} iterations; reference: {} tile plays, {} iterations",
        a.field, a.iters, a.reference_field, a.reference_iters
    )?;
    line(
        &mut out,
        "reference best not among the decision's candidates",
        tally.iter().filter(|one| !one.in_field).count(),
    )?;
    line(
        &mut out,
        "reference best among them but not chosen",
        tally
            .iter()
            .filter(|one| one.in_field && !one.chosen)
            .count(),
    )?;
    line(
        &mut out,
        "reference best chosen",
        tally.iter().filter(|one| one.chosen).count(),
    )?;
    let mut ranks = tally
        .iter()
        .map(|one| one.static_rank.map_or(usize::MAX, |rank| rank + 1))
        .collect::<Vec<_>>();
    ranks.sort_unstable();
    let mut top = 1;
    while top < a.reference_field {
        line(
            &mut out,
            &format!("reference best within the static top {top}"),
            ranks.partition_point(|&rank| rank <= top),
        )?;
        top *= 2;
    }
    writeln!(
        out,
        "worst static rank of a reference best: {}",
        match ranks.last() {
            Some(&usize::MAX) => "unranked (a pass)".to_string(),
            Some(rank) => rank.to_string(),
            None => "-".to_string(),
        }
    )?;
    Ok(())
}

#[inline]
fn census_one_board<N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    board_fen: &str,
    rack_strs: &[String],
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let graphs = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let board_tiles = fen_parser.parse(board_fen)?.to_vec();
    let tiles_on_board = board_tiles.iter().filter(|&&t| t != 0).count();
    let phase = BoardPhase::of_board(&board_tiles, &game_config);
    let unseen_tally = game_config.tiles_off_board(&board_tiles)?;
    let unseen: usize = unseen_tally.iter().map(|&c| c as usize).sum();
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let can_exchange =
        bag_size(&board_tiles, &game_config) >= i64::from(game_config.exchange_tile_limit());
    let sheet_floor = if can_exchange { 0 } else { i32::MIN / 4 };
    let mut sheet = lat.dense(sheet_floor)?;
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    let mut movegen_rack = Vec::new();
    let mut blank_deltas = Vec::new();
    let num_blanks_eff = (unseen_tally[0] as usize).min(rack_size);
    let t0 = std::time::Instant::now();
    let num_candidates = build_sheet_spell_once(
        &mut move_generator,
        &board_tiles,
        SpellTables {
            game_config: &game_config,
            graphs,
            klv: &klv,
            lat: &lat,
        },
        SpellPool {
            unseen_tally: &unseen_tally,
            num_blanks_eff,
            rack_size,
            phase: phase.clone(),
        },
        &mut movegen_rack,
        &mut blank_deltas,
        &mut sheet,
    )?;
    let sheet_elapsed = t0.elapsed();
    if !can_exchange {
        let empty = vec![0u8; num_letters];
        let idx = lat.rank(&empty)?;
        if idx != !0 {
            sheet[idx as usize] = 0;
        }
    }
    let mut leave = lat.dense(0i32)?;
    match phase {
        BoardPhase::Opening | BoardPhase::Midgame => {
            census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
        }
        BoardPhase::Endgame => {
            census::fill_lattice_leaves(&lat, &mut leave, |tally| {
                endgame_leave_value(&game_config, tally)
            });
        }
    }
    writeln!(
        std::io::stdout(),
        "{tiles_on_board} tiles on the board, {unseen} unseen, {num_candidates} candidate plays \
         in {sheet_elapsed:?}",
    )?;
    writeln!(
        std::io::stdout(),
        "  valued as {} ({})",
        phase.name(),
        match phase {
            BoardPhase::Opening =>
                "a vowel on a danger star costs the opening penalty; leaves from the table",
            BoardPhase::Midgame => "score plus the leave table",
            BoardPhase::Endgame =>
                "no leave table: going out is worth twice what the opponent holds",
        },
    )?;
    let rack_reader = alphabet::AlphabetReader::new_for_racks(alphabet);
    let mut rack = Vec::new();
    let mut tally = vec![0u8; num_letters];
    // each rack's buffers, kept from the first: the pool it is taken from, its
    // split, and its move as shown
    let mut pool = Vec::with_capacity(num_letters);
    let mut played = vec![0u8; num_letters];
    let mut kept = vec![0u8; num_letters];
    let mut shown = String::new();
    // the empty rack, the first of the racks of no tiles
    let empty_leave = leave[lat.size_start(0)];
    for rack_str in rack_strs {
        rack_reader.set_word(rack_str, &mut rack)?;
        pool.clone_from(&unseen_tally);
        game_config
            .take_rack(&mut pool, &rack)
            .map_err(|e| format!("{rack_str}: {e}"))?;
        tally.iter_mut().for_each(|c| *c = 0);
        for &t in &rack {
            tally[t as usize] += 1;
        }
        played.iter_mut().for_each(|c| *c = 0);
        kept.copy_from_slice(&tally);
        let mut best = i32::MIN;
        let empty_keep = match phase {
            BoardPhase::Endgame => play_out_bonus(&game_config, &unseen_tally, &rack),
            BoardPhase::Opening | BoardPhase::Midgame => empty_leave,
        };
        best_split(
            &RackSplit {
                lat: &lat,
                sheet: &sheet,
                leave: &leave,
                empty_keep,
                rack: &rack,
            },
            0,
            &mut played,
            &mut kept,
            &mut best,
        )?;
        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::new(&board_tiles, &game_config, graphs, &klv),
            rack: &rack,
            max_gen: 1,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        shown.clear();
        let movegen_best = match move_generator.plays.first() {
            None => {
                shown.push_str("nothing");
                f64::NAN
            }
            Some(m) => {
                match &m.play {
                    movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                        shown.push_str("pass");
                    }
                    movegen::Play::Exchange { tiles } => {
                        shown.push_str("exch ");
                        for &tile in tiles.iter() {
                            shown.push_str(alphabet.of_rack(tile).unwrap());
                        }
                    }
                    movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word,
                        ..
                    } => {
                        if *down {
                            write!(shown, "{}{} ", display::column(*lane)?, idx + 1).unwrap();
                        } else {
                            write!(shown, "{}{} ", lane + 1, display::column(*idx)?).unwrap();
                        }
                        for &tile in word.iter() {
                            if tile == 0 {
                                shown.push('.');
                            } else {
                                shown.push_str(alphabet.of_board(tile).unwrap());
                            }
                        }
                    }
                }
                m.equity.as_f64()
            }
        };
        let movegen_play = &shown;
        let drawable = rack
            .iter()
            .all(|&t| tally[t as usize] <= unseen_tally[t as usize]);
        let sheet_best = equity::Equity::new(best).as_f64();
        writeln!(
            std::io::stdout(),
            "  {rack_str:<10} best equity {sheet_best:>8.3}  (the move generator says \
             {movegen_best:>8.3} for {movegen_play}{}){}",
            if (sheet_best - movegen_best).abs() < 0.0005 {
                ", agreed"
            } else {
                ", disagreed"
            },
            if drawable {
                ""
            } else {
                "   (not drawable from this board's unseen pool)"
            },
        )?;
    }
    Ok(())
}

struct RackSplit<'a> {
    lat: &'a census::MultisetLattice,
    sheet: &'a [i32],
    leave: &'a [i32],
    empty_keep: i32,
    rack: &'a [u8],
}

fn best_split(
    split: &RackSplit<'_>,
    at: usize,
    played: &mut [u8],
    kept: &mut [u8],
    best: &mut i32,
) -> error::Returns<()> {
    if at == split.rack.len() {
        let played_idx = split.lat.rank(played)?;
        let kept_idx = split.lat.rank(kept)?;
        if played_idx != !0 && kept_idx != !0 {
            let keep_value = if kept.iter().all(|&n| n == 0) {
                split.empty_keep
            } else {
                split.leave[kept_idx as usize]
            };
            let value = split.sheet[played_idx as usize] + keep_value;
            if value > *best {
                *best = value;
            }
        }
        return Ok(());
    }
    let tile = split.rack[at] as usize;
    best_split(split, at + 1, played, kept, best)?;
    kept[tile] -= 1;
    played[tile] += 1;
    let result = best_split(split, at + 1, played, kept, best);
    played[tile] -= 1;
    kept[tile] += 1;
    result
}

// a move written as "8H QI" (across from row 8, column H), "H8 Q.I" (down),
// "exch 3", or "pass"; in the word, . (or the letter already there) for a tile
// on the board, lowercase for a blank
#[inline]
fn parse_infer_play<N: kwg::Node, L: kwg::Node>(
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    s: &str,
) -> error::Returns<movegen::Play> {
    let game_config = board_snapshot.game_config;
    let board_tiles = board_snapshot.board_tiles;
    let mut tokens = s.split_whitespace();
    let first = tokens.next().ok_or("the move is empty")?;
    let second = tokens.next();
    if tokens.next().is_some() {
        wolges::return_error!(format!("{s:?}: a move is two words at most"));
    }
    match (first, second) {
        ("pass", None) => Ok(movegen::Play::Exchange {
            tiles: [][..].into(),
        }),
        ("exch", Some(n)) => {
            let n = usize::from_str(n).map_err(|e| format!("{s:?}: {e}"))?;
            if !(1..=game_config.rack_size() as usize).contains(&n) {
                wolges::return_error!(format!("{s:?}: cannot exchange {n} tiles"));
            }
            Ok(movegen::Play::Exchange {
                tiles: vec![0u8; n][..].into(),
            })
        }
        (coord, Some(word_str)) => {
            let dim = game_config.board_layout().dim();
            let b = coord.as_bytes();
            let digits = b.iter().take_while(|c| c.is_ascii_digit()).count();
            let (down, row_str, col_str) = if digits > 0 {
                (false, &coord[..digits], &coord[digits..])
            } else {
                let letters = b.iter().take_while(|c| c.is_ascii_alphabetic()).count();
                (true, &coord[letters..], &coord[..letters])
            };
            // digits only: from_str would take a sign
            let row = (!row_str.is_empty() && row_str.bytes().all(|c| c.is_ascii_digit()))
                .then(|| i8::from_str(row_str).ok())
                .flatten()
                .filter(|r| (1..=dim.rows).contains(r))
                .map(|r| r - 1)
                .ok_or_else(|| format!("{coord:?} is not a square"))?;
            let col = display::str_to_column_usize_ignore_case(col_str.as_bytes())
                .and_then(|c| i8::try_from(c).ok())
                .filter(|c| (0..dim.cols).contains(c))
                .ok_or_else(|| format!("{coord:?} is not a square"))?;
            let (lane, idx) = if down { (col, row) } else { (row, col) };
            let reader = alphabet::AlphabetReader::new_for_plays(game_config.alphabet());
            let wb = word_str.as_bytes();
            let lane_len = (if down { dim.rows } else { dim.cols }) as isize;
            let mut word = Vec::new();
            let mut ix = 0;
            while ix < wb.len() {
                let at = idx as isize + word.len() as isize;
                if at >= lane_len {
                    wolges::return_error!(format!("{s:?} runs off the board"));
                }
                let (r, c) = if down {
                    (at as i8, lane)
                } else {
                    (lane, at as i8)
                };
                let on_board = board_tiles[dim.at_row_col(r, c)?];
                if wb[ix] == b'.' {
                    if on_board == 0 {
                        wolges::return_error!(format!(
                            "{s:?}: no tile under its . at {}",
                            word.len() + 1
                        ));
                    }
                    word.push(0);
                    ix += 1;
                    continue;
                }
                let (tile, end) = reader
                    .next_tile(wb, ix)
                    .ok_or_else(|| format!("{s:?}: no tile at {ix}"))?;
                if on_board == 0 {
                    word.push(tile);
                } else if on_board == tile {
                    word.push(0);
                } else {
                    wolges::return_error!(format!(
                        "{s:?} crosses another tile at {}",
                        word.len() + 1
                    ));
                }
                ix = end;
            }
            if word.iter().all(|&t| t == 0) {
                wolges::return_error!(format!("{s:?} places no tile"));
            }
            // the word as written must be the whole word: one tile alone is its
            // word only the other way, and a tile just before or after it would
            // be part of it, so either would score the move wrong
            if word.len() < 2 {
                wolges::return_error!(format!(
                    "{s:?}: write a one-tile move along the word it makes"
                ));
            }
            let square = |at: isize| -> error::Returns<u8> {
                let at = i8::try_from(at)?;
                let index = if down {
                    dim.at_row_col(at, lane)?
                } else {
                    dim.at_row_col(lane, at)?
                };
                Ok(board_tiles[index])
            };
            let before = idx as isize - 1;
            let after = idx as isize + word.len() as isize;
            if (before >= 0 && square(before)? != 0) || (after < lane_len && square(after)? != 0) {
                wolges::return_error!(format!("{s:?} leaves out a tile its word runs into"));
            }
            let mut play = movegen::Play::Place {
                down,
                lane,
                idx,
                word: word[..].into(),
                score: equity::Equity::new(0),
            };
            let scored = play_scorer::PlayScorer::new().compute_score(board_snapshot, &play);
            if let movegen::Play::Place { score, .. } = &mut play {
                *score = equity::Equity::new(scored);
            }
            Ok(play)
        }
        _ => wolges::return_error!(format!(
            "{s:?} is not a move: a coordinate and a word, exch <n>, or pass"
        )),
    }
}

// what one move says of the rack that made it: every rack the pool could have
// dealt the mover, weighed by its chance to be dealt and by how far the move
// falls short of the rack's best (exp(-gap / fuzz)), on this many threads
#[inline]
fn infer_one_move<N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    params: &Infer,
    threads: usize,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let board_tiles = fen_parser.parse(&params.board)?.to_vec();
    let mut pool = game_config.tiles_off_board(&board_tiles)?;
    let bag = if let Some(rack_str) = &params.rack {
        let mut rack = Vec::new();
        alphabet::AlphabetReader::new_for_racks(alphabet).set_word(rack_str, &mut rack)?;
        game_config
            .take_rack(&mut pool, &rack)
            .map_err(|e| format!("{rack_str}: {e}"))?;
        pool.iter().map(|&c| i64::from(c)).sum::<i64>() - rack_size as i64
    } else {
        bag_size(&board_tiles, &game_config)
    };
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    if bag <= 0 {
        wolges::return_error!(if params.rack.is_some() {
            "the bag is empty: the watcher knows the mover's rack, the pool itself".to_string()
        } else {
            "the bag is empty: the watcher's --rack decides the mover's".to_string()
        });
    }
    let fuzz = equity_fuzz(params.fuzz)?;
    let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, &game_config, vocab, &klv);
    let play = parse_infer_play(&board_snapshot, &params.play)?;
    let mut placed = vec![0u8; num_letters];
    let (exchanged, move_value) = move_tiles_and_value(&board_snapshot, &play, &mut placed)?;
    let num_placed: usize = placed.iter().map(|&c| c as usize).sum();
    if num_placed > rack_size {
        wolges::return_error!(format!(
            "{:?} places {num_placed} tiles, more than a rack holds",
            params.play
        ));
    }
    if placed.iter().zip(&pool).any(|(&p, &u)| p > u) {
        wolges::return_error!(format!(
            "{:?} places tiles the pool does not hold",
            params.play
        ));
    }
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let ln_binom = LnBinom::new(pool_size);
    let can_exchange = bag >= i64::from(game_config.exchange_tile_limit());
    if exchanged.is_some() && !can_exchange {
        wolges::return_error!(format!("{bag} in the bag is too few to exchange"));
    }
    let mut sheet = Vec::new();
    let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
    let (mut movegen_rack, mut blank_deltas) = (Vec::new(), Vec::new());
    let t0 = std::time::Instant::now();
    infer_sheet_for(
        &mut move_generator,
        &board_tiles,
        SpellTables {
            game_config: &game_config,
            graphs: vocab,
            klv: &klv,
            lat: &lat,
        },
        &pool,
        can_exchange,
        (&mut movegen_rack, &mut blank_deltas),
        &mut sheet,
    )?;
    let sheet_elapsed = t0.elapsed();
    let tiles = match exchanged {
        Some(n) => MoveTiles::Exchanged(n),
        None => MoveTiles::Placed(&placed),
    };
    let is = InferSheet {
        lat: &lat,
        sheet: &sheet,
        leave: &leave,
        ln_binom: &ln_binom,
    };
    let mut racks = Vec::new();
    weigh_racks(
        &is,
        &pool,
        tiles,
        move_value,
        threads,
        &mut WeighScratch::new(),
        &mut |rank, ln_prior, gap, _| racks.push((rank, ln_prior, gap)),
    );
    if racks.is_empty() {
        wolges::return_error!("no rack the pool can deal makes this move".to_string());
    }
    let mut weighed = weigh_by_fuzz(&racks, fuzz);
    let num_short = racks.iter().filter(|&&(_, _, gap)| gap < 0).count();
    let mut z = 0.0f64;
    let mut z_prior = 0.0f64;
    for &(w, prior, ..) in &weighed {
        z += w;
        z_prior += prior;
    }
    weighed.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
    let effective = z * z / weighed.iter().map(|&(w, ..)| w * w).sum::<f64>();
    writeln!(
        std::io::stdout(),
        "{} tiles on the board, {pool_size} unseen by the watcher, {bag} in the bag; the sheet took {sheet_elapsed:?}",
        board_tiles.iter().filter(|&&t| t != 0).count(),
    )?;
    let shown_move = match &play {
        movegen::Play::Exchange { tiles } if tiles.is_empty() => "pass".to_string(),
        movegen::Play::Exchange { tiles } => format!("exch {}", tiles.len()),
        movegen::Play::Place { .. } => format!(
            "{}, value {:.3}",
            play.fmt(&board_snapshot)?,
            equity::Equity::new(move_value).as_f64()
        ),
    };
    writeln!(
        std::io::stdout(),
        "{shown_move}: {} racks could have made it, {effective:.1} of them in effect at fuzz {}",
        racks.len(),
        params.fuzz,
    )?;
    if num_short > 0 {
        writeln!(
            std::io::stdout(),
            "  {num_short} racks have a best below the move itself: the sheet misses something"
        )?;
    }
    let mut tally = vec![0u8; num_letters];
    let mut expect = vec![0.0f64; num_letters];
    let mut expect_prior = vec![0.0f64; num_letters];
    for &(w, prior, rank, _) in &weighed {
        lat.unrank_into(rank as usize, &mut tally)?;
        for (((e, e_prior), &r), &p) in expect
            .iter_mut()
            .zip(expect_prior.iter_mut())
            .zip(&tally)
            .zip(&placed)
        {
            let k = f64::from(r - p);
            *e += w / z * k;
            *e_prior += prior / z_prior * k;
        }
    }
    writeln!(
        std::io::stdout(),
        "  {:<10} {:>8} {:>8} {:>9}",
        if exchanged.is_some() { "rack" } else { "kept" },
        "chance",
        "dealt",
        "gap",
    )?;
    for &(w, prior, rank, gap) in weighed.iter().take(params.racks) {
        lat.unrank_into(rank as usize, &mut tally)?;
        let mut shown = String::new();
        for (t, (&r, &p)) in tally.iter().zip(&placed).enumerate() {
            for _ in p..r {
                shown.push_str(alphabet.of_rack(t as u8).unwrap());
            }
        }
        if shown.is_empty() {
            shown.push('-');
        }
        writeln!(
            std::io::stdout(),
            "  {shown:<10} {:>7.3}% {:>7.3}% {:>9.3}",
            100.0 * w / z,
            100.0 * prior / z_prior,
            equity::Equity::new(gap).as_f64(),
        )?;
    }
    writeln!(
        std::io::stdout(),
        "  each letter the mover {}: expected count, then as the pool alone deals",
        if exchanged.is_some() { "held" } else { "kept" },
    )?;
    let mut line = String::new();
    for (t, ((&u, e), e_prior)) in pool.iter().zip(&expect).zip(&expect_prior).enumerate() {
        if u > 0 {
            write!(
                line,
                " {}={e:.2}/{e_prior:.2}",
                alphabet.of_rack(t as u8).unwrap(),
            )?;
        }
    }
    writeln!(std::io::stdout(), " {line}")?;
    Ok(())
}

// one move the fit saw (game and turn): the racks the pool could have dealt the
// mover, summed by the equity each gives up (gap ascending, each with its
// racks' chance to be dealt; where they begin and end in the buckets' one
// list), and the true rack's chance and gap
struct FitMove {
    at: (u64, u32),
    buckets: (usize, usize),
    true_prior: f64,
    true_gap: i32,
    num_short: usize,
    kind: MoveKind,
}

// the moves a fit saw, and the one list of their buckets
type FitMoves = (Vec<FitMove>, Vec<(i32, f64)>);

#[derive(PartialEq)]
enum MoveKind {
    Placed,
    Exchanged,
    Passed,
}

// the log of the chance that each true rack made its move, summed over the
// moves: exp(-gap / fuzz) times the chance to be dealt, over the same for every
// rack the pool could have dealt. At fuzz 0 it is minus infinity once a true
// rack gave up more than the smallest gap.
#[inline]
fn fit_log_likelihood(moves: &[FitMove], buckets: &[(i32, f64)], fuzz: f64) -> f64 {
    let fuzz = fuzz * f64::from(equity::SCALE);
    moves
        .iter()
        .map(|m| {
            let buckets = &buckets[m.buckets.0..m.buckets.1];
            let g0 = buckets[0].0.max(0);
            let z: f64 = buckets
                .iter()
                .map(|&(g, s)| s * fuzz_ln_weight(g, g0, fuzz).exp())
                .sum();
            m.true_prior.ln() + fuzz_ln_weight(m.true_gap, g0, fuzz) - z.ln()
        })
        .sum()
}

struct InferFitParams {
    num_games: u64,
    seed: Option<u64>,
    threads: usize,
    num_sim_iters: u64,
    mover: SeatPicker,
    lean: bool,
    quiet: bool,
}

// play games, the mover against a hasty watcher, and at every move the mover
// makes that leaves tiles in the bag after its own draw (the moves an inference
// serves: one that draws the bag empty leaves the mover every unseen tile,
// whatever they kept) weigh every rack the watcher cannot rule out, as infer
// does; then the fuzz under which the true racks were likeliest
#[inline]
fn infer_fit<N: kwg::Node + Sync + Send + 'static, L: kwg::Node + Sync + Send + 'static>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    InferFitParams {
        num_games,
        seed,
        threads,
        num_sim_iters,
        mover,
        lean,
        quiet,
    }: InferFitParams,
) -> error::Returns<()> {
    let seed = seed_or_random(seed)?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let ln_binom = LnBinom::new(game_config.alphabet().num_tiles() as usize);
    let (game_config, kwg, klv) = (
        std::sync::Arc::new(game_config),
        std::sync::Arc::new(kwg),
        std::sync::Arc::new(klv),
    );
    let vocab = &if lean {
        wolges::movegen::Vocab::bare(&kwg)
    } else {
        wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?
    };

    let dyn_ctx = if matches!(mover, SeatPicker::Dynamic | SeatPicker::SimmerDynamicRoot) {
        Some((
            census::AddTable::new_with_threads(&lat, threads),
            full_rack_values(&lat, &klv)?,
        ))
    } else {
        None
    };
    let dyn_ref = dyn_ctx.as_ref().map(|(add, full_v)| klv::DynamicLeavesRef {
        lat: &lat,
        add,
        full_v,
        min_keep: 0,
        take_kept: false,
    });
    writeln!(
        std::io::stdout(),
        "infer-fit: the mover {}{}, the watcher hasty; {num_games} games{}",
        picker_name(mover.clone()),
        if matches!(mover, SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot) {
            format!(" ({num_sim_iters} rollouts a move)")
        } else {
            String::new()
        },
        if lean { " on the lean arm" } else { "" },
    )?;
    let t0 = std::time::Instant::now();
    let claimed_games = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    let (mut moves, buckets) = std::thread::scope(|s| -> error::Returns<FitMoves> {
        let mut thread_handles = Vec::new();
        for _ in 0..threads {
            let game_config = &game_config;
            let klv = &klv;
            let claimed_games = &claimed_games;
            let (finished_games, tick, weighed) = (&finished_games, &tick, &weighed);
            let is = InferSheet {
                lat: &lat,
                sheet: &[],
                leave: &leave,
                ln_binom: &ln_binom,
            };
            let dyn_ref = dyn_ref.clone();
            let mover = mover.clone();
            thread_handles.push(s.spawn(move || -> error::Returns<FitMoves> {
                let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                // the watcher's and the hasty mover's moves, only their top
                // plays
                let mut top_generator = BulkGenerator::new(game_config, lean);
                let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
                let mut driver = seat_picker(
                    mover,
                    game_config,
                    vocab,
                    klv,
                    SeatParams {
                        dynamic_leaves: dyn_ref,
                        turn_time: None,
                        simmer_params: move_picker::SimmerParams {
                            num_sim_iters,
                            num_sim_plies: move_picker::DEFAULT_NUM_SIM_PLIES,
                            sim_threads: 1,
                            win_pct_table: None,
                            quiet: true,
                            memory: None,
                        },
                        deft_window: move_picker::DEFAULT_DEFT_WINDOW,
                        positional: None,
                    },
                );
                let mut game_state = game_state::GameState::new(game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut sheet = Vec::new();
                let (mut movegen_rack, mut blank_deltas) = (Vec::new(), Vec::new());
                let mut placed = vec![0u8; num_letters];
                let mut true_tally = vec![0u8; num_letters];
                let mut racks = Vec::new();
                let mut out = Vec::new();
                let mut buckets: Vec<(i32, f64)> = Vec::new();
                let mut weigh = WeighScratch::new();
                let mut pool = Vec::new();
                let mut play = None::<movegen::Play>;
                let graphs = vocab;
                loop {
                    let game_idx = claimed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if game_idx >= num_games {
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    let mut num_turns = 0u32;
                    loop {
                        let is_mover = game_state.turn == 0;
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        let plays = if !is_mover || matches!(driver, move_picker::MovePicker::Hasty) {
                            let gen_params = movegen::GenMovesParams {
                                board_snapshot: &board_snapshot,
                                rack: &game_state.current_player().rack,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            };
                            top_generator.gen_moves_unfiltered(&gen_params)?;
                            top_generator.plays()
                        } else {
                            if let move_picker::MovePicker::Simmer(simmer_driver) = &mut driver {
                                // https://doi.org/10.1145/2714064.2660195
                                // https://prng.di.unimi.it/splitmix64.c
                                simmer_driver.reseed(census_mix64(seed.wrapping_add(
                                    census_mix64(
                                        game_idx
                                            .wrapping_mul(0x9e3779b97f4a7c15)
                                            .wrapping_add(u64::from(num_turns)),
                                    ),
                                )));
                            }
                            driver.pick_a_move(
                                &mut filtered_movegen,
                                &mut move_generator,
                                &board_snapshot,
                                &game_state,
                                &game_state.current_player().rack,
                            )?;
                            &move_generator.plays
                        };
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(&plays[0].play);
                                &*play
                            }
                            None => &*play.insert(plays[0].play.clone()),
                        };
                        // the moves an inference serves: tiles are left in the
                        // bag after the move's own draw (an exchange leaves the
                        // bag as it was)
                        let num_placed = match play {
                            movegen::Play::Place { word, .. } => {
                                word.iter().filter(|&&tile| tile != 0).count()
                            }
                            movegen::Play::Exchange { .. } => 0,
                        };
                        if is_mover && num_placed < game_state.bag.len() {
                            // what the watcher cannot see: the bag and the mover's rack
                            game_config.tiles_off_board_into(&game_state.board_tiles, &mut pool)?;
                            game_config.take_rack(&mut pool, &game_state.players[1].rack)?;
                            let (exchanged, move_value) =
                                move_tiles_and_value(&board_snapshot, play, &mut placed)?;
                            let can_exchange = game_state.bag.len()
                                >= game_config.exchange_tile_limit() as usize;
                            infer_sheet_for(
                                &mut move_generator,
                                &game_state.board_tiles,
                                SpellTables {
                                    game_config,
                                    graphs,
                                    klv,
                                    lat: is.lat,
                                },
                                &pool,
                                can_exchange,
                                (&mut movegen_rack, &mut blank_deltas),
                                &mut sheet,
                            )?;
                            true_tally.iter_mut().for_each(|c| *c = 0);
                            for &t in game_state.current_player().rack.iter() {
                                true_tally[t as usize] += 1;
                            }
                            let true_rank = is.lat.rank(&true_tally)?;
                            let kind = match exchanged {
                                Some(_) => MoveKind::Exchanged,
                                None if placed.iter().all(|&c| c == 0) => MoveKind::Passed,
                                None => MoveKind::Placed,
                            };
                            let mut seen = None;
                            let mut num_short = 0usize;
                            racks.clear();
                            weigh_racks(
                                &InferSheet {
                                    lat: is.lat,
                                    sheet: &sheet,
                                    leave: is.leave,
                                    ln_binom: is.ln_binom,
                                },
                                &pool,
                                match exchanged {
                                    Some(n) => MoveTiles::Exchanged(n),
                                    None => MoveTiles::Placed(&placed),
                                },
                                move_value,
                                1,
                                &mut weigh,
                                &mut |rank, ln_prior, gap, _| {
                                    let prior = ln_prior.exp();
                                    if rank == true_rank {
                                        seen = Some((prior, gap));
                                    }
                                    num_short += usize::from(gap < 0);
                                    racks.push((gap, prior));
                                },
                            );
                            let (true_prior, true_gap) = seen.ok_or_else(|| {
                                format!(
                                    "game {game_idx} turn {num_turns}: the mover's own rack is not among the racks that make its move"
                                )
                            })?;
                            racks.sort_unstable_by_key(|&(gap, _)| gap);
                            let start = buckets.len();
                            for &(gap, prior) in &racks {
                                match buckets[start..].last_mut() {
                                    Some(last) if last.0 == gap => last.1 += prior,
                                    _ => buckets.push((gap, prior)),
                                }
                            }
                            out.push(FitMove {
                                at: (game_idx, num_turns),
                                buckets: (start, buckets.len()),
                                true_prior,
                                true_gap,
                                num_short,
                                kind,
                            });
                            weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        game_state.play(game_config, &mut rng, play)?;
                        num_turns += 1;
                        let secs = t0.elapsed().as_secs();
                        if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} seconds, have played {} of {num_games} games, weighed {} moves",
                                finished_games.load(std::sync::atomic::Ordering::Relaxed),
                                weighed.load(std::sync::atomic::Ordering::Relaxed),
                            )
                            .ok();
                        }
                        match game_state.check_game_ended(game_config, &mut final_scores)? {
                            game_state::CheckGameEnded::PlayedOut
                            | game_state::CheckGameEnded::ZeroScores => break,
                            game_state::CheckGameEnded::NotEnded => {}
                        }
                        game_state.next_turn()?;
                    }
                    finished_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok((out, buckets))
            }));
        }
        let mut moves = Vec::new();
        let mut all_buckets = Vec::new();
        for handle in thread_handles {
            let (theirs, buckets) = handle.join().map_err(|_| "a fit thread panicked")??;
            let base = all_buckets.len();
            moves.extend(theirs.into_iter().map(|m| FitMove {
                buckets: (base + m.buckets.0, base + m.buckets.1),
                ..m
            }));
            all_buckets.extend(buckets);
        }
        Ok((moves, all_buckets))
    })?;
    // in game and turn order, whichever thread played them, so the sums are the
    // same at any thread count
    moves.sort_unstable_by_key(|m| m.at);
    let n = moves.len();
    if n == 0 {
        wolges::return_error!("no move leaving tiles in the bag: play more games".to_string());
    }
    let count_of = |kind: MoveKind| moves.iter().filter(|m| m.kind == kind).count();
    writeln!(
        std::io::stdout(),
        "{n} moves leaving tiles in the bag ({} placing, {} exchanges, {} passes) in {:?}",
        count_of(MoveKind::Placed),
        count_of(MoveKind::Exchanged),
        count_of(MoveKind::Passed),
        t0.elapsed(),
    )?;
    let zero = moves.iter().filter(|m| m.true_gap <= 0).count();
    let mut gaps: Vec<i32> = moves.iter().map(|m| m.true_gap.max(0)).collect();
    gaps.sort_unstable();
    let points = |g: i32| equity::Equity::new(g).as_f64();
    writeln!(
        std::io::stdout(),
        "  the true rack gave up nothing in {zero} ({:.2}%); its gap: mean {:.3}, median {:.3}, 90th percentile {:.3}, largest {:.3}",
        100.0 * zero as f64 / n as f64,
        gaps.iter().map(|&g| points(g)).sum::<f64>() / n as f64,
        points(gaps[n.div_ceil(2) - 1]),
        points(gaps[(n * 9).div_ceil(10) - 1]),
        points(gaps[n - 1]),
    )?;
    let num_short: usize = moves.iter().map(|m| m.num_short).sum();
    let short_moves = moves.iter().filter(|m| m.num_short > 0).count();
    writeln!(
        std::io::stdout(),
        "  racks whose best is below the move itself: {num_short} in {short_moves} moves"
    )?;
    let prior_only: f64 = moves
        .iter()
        .map(|m| {
            let buckets = &buckets[m.buckets.0..m.buckets.1];
            (m.true_prior / buckets.iter().map(|&(_, s)| s).sum::<f64>()).ln()
        })
        .sum();
    // fuzz is in points; the likelihood is read on a grid of 0.01 to 1000, then
    // narrowed by golden sections around the grid's best
    let grid: Vec<f64> = (0..=250)
        .map(|i| 10f64.powf(-2.0 + f64::from(i) / 50.0))
        .collect();
    let lls: Vec<f64> = grid
        .iter()
        .map(|&fuzz| fit_log_likelihood(&moves, &buckets, fuzz))
        .collect();
    let best_i = (1..grid.len()).fold(0, |best, i| if lls[i] > lls[best] { i } else { best });
    let (mut lo, mut hi) = (
        grid[best_i.saturating_sub(1)].ln(),
        grid[(best_i + 1).min(grid.len() - 1)].ln(),
    );
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let a = hi - golden * (hi - lo);
        let b = lo + golden * (hi - lo);
        if fit_log_likelihood(&moves, &buckets, a.exp())
            < fit_log_likelihood(&moves, &buckets, b.exp())
        {
            lo = a;
        } else {
            hi = b;
        }
    }
    let fuzz = ((lo + hi) / 2.0).exp();
    let ll = fit_log_likelihood(&moves, &buckets, fuzz);
    // the likelihood's curvature in ln fuzz at its top gives one standard
    // error; at the grid's edge there is no top to read it from
    let h = 0.01f64;
    let curvature = (fit_log_likelihood(&moves, &buckets, fuzz * h.exp()) - 2.0 * ll
        + fit_log_likelihood(&moves, &buckets, fuzz / h.exp()))
        / (h * h);
    let within = if curvature < 0.0 {
        let se = (-1.0 / curvature).sqrt();
        format!(
            " ({:.3} to {:.3} within one standard error)",
            fuzz / se.exp(),
            fuzz * se.exp()
        )
    } else {
        String::new()
    };
    writeln!(
        std::io::stdout(),
        "fuzz {fuzz:.3} points is the likeliest{within}: {:.4} nats a move, against {:.4} for the pool alone; the move tells {:.3} bits of the rack",
        ll / n as f64,
        prior_only / n as f64,
        (ll - prior_only) / n as f64 / std::f64::consts::LN_2,
    )?;
    if best_i == 0 || best_i == grid.len() - 1 {
        writeln!(
            std::io::stdout(),
            "  at the grid's edge: the likeliest fuzz may lie beyond {:.2} points",
            grid[best_i]
        )?;
    }
    writeln!(std::io::stdout(), "        fuzz nats a move")?;
    for (fuzz, ll) in grid.iter().zip(&lls).step_by(25) {
        writeln!(std::io::stdout(), "  {fuzz:>10.3} {:.4}", ll / n as f64)?;
    }
    Ok(())
}

// one board's exact openness, over every full rack its unseen pool can deal,
// each by its chance to be dealt: the best score it can make, the best equity,
// and the chance it holds a play of all its tiles
#[derive(Clone)]
struct BoardOpenness {
    pool: u32,
    best_score: f64,
    best_equity: f64,
    bingo: f64,
}

// the buffers exact_openness works in, kept from board to board: the census
// sheet's own (the movegen rack, the blank deltas, the sheet), and the walk's
// tiles left from each letter on and its tally
#[derive(Default)]
struct OpennessScratch {
    movegen_rack: Vec<u8>,
    blank_deltas: Vec<(u8, i32)>,
    sheet: Vec<i32>,
    cap: Vec<usize>,
    cur: Vec<u8>,
}

// the board's exact openness for a rack dealt from pool (more tiles than a
// rack), leaves being (the leave table, all zeros), worked in scratch
#[inline]
fn exact_openness<N: kwg::Node, L: kwg::Node>(
    move_generator: &mut movegen::KurniaMoveGenerator,
    board_tiles: &[u8],
    tables: SpellTables<'_, N, L>,
    leaves: (&[i32], &[i32]),
    pool: &[u8],
    ln_binom: &LnBinom,
    scratch: &mut OpennessScratch,
) -> error::Returns<BoardOpenness> {
    let game_config = tables.game_config;
    let lat = tables.lat;
    let num_letters = lat.num_letters();
    let rack_size = lat.rack_size();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let can_exchange =
        bag_size(board_tiles, game_config) >= i64::from(game_config.exchange_tile_limit());
    let OpennessScratch {
        movegen_rack,
        blank_deltas,
        sheet,
        cap,
        cur,
    } = scratch;
    infer_sheet_for(
        move_generator,
        board_tiles,
        tables,
        pool,
        can_exchange,
        (movegen_rack, blank_deltas),
        sheet,
    )?;
    // a play of every tile is a full rack's own entry, above the sheet's floor
    // only if some word takes them all
    let floor = if can_exchange { 0 } else { i32::MIN / 4 };
    let ln_deals = ln_binom.ln_binom(pool_size, rack_size);
    cap.clear();
    cap.resize(num_letters + 1, 0);
    for t in (0..num_letters).rev() {
        cap[t] = cap[t + 1] + pool[t] as usize;
    }
    cur.clear();
    cur.resize(num_letters, 0);
    let mut openness = BoardOpenness {
        pool: pool_size as u32,
        best_score: 0.0,
        best_equity: 0.0,
        bingo: 0.0,
    };
    let mut visit = |rack: &[u8]| -> error::Returns<()> {
        let chance = (rack
            .iter()
            .zip(pool)
            .map(|(&r, &u)| ln_binom.ln_binom(u as usize, r as usize))
            .sum::<f64>()
            - ln_deals)
            .exp();
        let rank = lat.rank(rack)? as usize;
        // with no play and no exchange a rack must pass: it scores nothing and
        // keeps every tile (the sheet has no entry for playing nothing)
        let or_pass = |best: i32, pass: i32| if best < i32::MIN / 8 { pass } else { best };
        openness.best_score += chance
            * f64::from(or_pass(
                census::best_equity_of(lat, sheet, leaves.1, rack).raw(),
                0,
            ));
        openness.best_equity += chance
            * f64::from(or_pass(
                census::best_equity_of(lat, sheet, leaves.0, rack).raw(),
                leaves.0[rank],
            ));
        openness.bingo += chance * f64::from(u8::from(sheet[rank] > floor));
        Ok(())
    };
    let mut found = Ok(());
    each_tally_of_size(pool, cap, 0, rack_size, cur, &mut |rack| {
        if found.is_ok() {
            found = visit(rack);
        }
    });
    found?;
    Ok(openness)
}

// a board file's lines that hold a board: a line ends at "\n", "\r\n", or a
// lone "\r", and an empty one holds none
#[inline]
fn board_lines(text: &str) -> impl Iterator<Item = &str> {
    text::lines(text).filter(|line| !line.is_empty())
}

#[inline]
fn board_openness<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    boards_path: &str,
    threads: usize,
    quiet: bool,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, game_config.board_layout());
    // the boards one after another, each this many squares
    let dim = game_config.board_layout().dim();
    let area = dim.rows as usize * dim.cols as usize;
    let mut all_boards = Vec::new();
    for line in board_lines(&std::fs::read_to_string(boards_path)?) {
        all_boards.extend_from_slice(fen_parser.parse(line)?);
    }
    let num_boards = all_boards.len() / area;
    let boards = &all_boards;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let no_leave = lat.dense(0i32)?;
    let ln_binom = LnBinom::new(alphabet.num_tiles() as usize);
    let t0 = std::time::Instant::now();
    let claimed = std::sync::atomic::AtomicUsize::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let mut found =
        std::thread::scope(|s| -> error::Returns<Vec<(usize, BoardOpenness, Glance)>> {
            let mut thread_handles = Vec::new();
            for _ in 0..threads {
                let (game_config, klv) = (&game_config, &klv);
                let (lat, leave, no_leave, ln_binom, claimed) =
                    (&lat, &leave, &no_leave, &ln_binom, &claimed);
                let tick = &tick;
                thread_handles.push(s.spawn(
                    move || -> error::Returns<Vec<(usize, BoardOpenness, Glance)>> {
                        let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                        let mut scratch = OpennessScratch::default();
                        let mut pool = Vec::new();
                        let mut out = Vec::new();
                        let graphs = vocab;
                        loop {
                            let i = claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= num_boards {
                                break;
                            }
                            let secs = t0.elapsed().as_secs();
                            if !quiet
                                && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs
                            {
                                writeln!(
                                    boxed_stdout_or_stderr(),
                                    "After {secs} seconds, have begun {i} of {num_boards} boards",
                                )
                                .ok();
                            }
                            let board_tiles = &boards[i * area..(i + 1) * area];
                            game_config.tiles_off_board_into(board_tiles, &mut pool)?;
                            if pool.iter().map(|&c| c as usize).sum::<usize>() <= rack_size {
                                continue;
                            }
                            let openness = exact_openness(
                                &mut move_generator,
                                board_tiles,
                                SpellTables {
                                    game_config,
                                    graphs,
                                    klv,
                                    lat,
                                },
                                (leave, no_leave),
                                &pool,
                                ln_binom,
                                &mut scratch,
                            )?;
                            out.push((i, openness, glance_at(game_config, board_tiles)));
                        }
                        Ok(out)
                    },
                ));
            }
            let mut found = Vec::new();
            for handle in thread_handles {
                found.extend(handle.join().map_err(|_| "an openness thread panicked")??);
            }
            Ok(found)
        })?;
    found.sort_unstable_by_key(|&(i, ..)| i);
    let n = found.len();
    if n == 0 {
        wolges::return_error!("no board with more unseen tiles than a rack".to_string());
    }
    let points = f64::from(equity::SCALE);
    writeln!(
        std::io::stdout(),
        "{n} boards of {num_boards} read in {:?}; per board: line, unseen, best score, best equity, bingo%, anchors, premium anchors, word-premium anchors, bingo lanes, stretches, bingo stretches, word-premium stretches",
        t0.elapsed(),
    )?;
    for &(i, ref o, ref g) in &found {
        writeln!(
            std::io::stdout(),
            "{}\t{}\t{:.3}\t{:.3}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            i + 1,
            o.pool,
            o.best_score / points,
            o.best_equity / points,
            100.0 * o.bingo,
            g.anchors,
            g.premium_anchors,
            g.word_premium_anchors,
            g.bingo_lanes,
            g.stretches,
            g.bingo_stretches,
            g.word_premium_stretches,
        )?;
    }
    // each count's correlation with each exact label, over the boards
    let pearson = |xs: &[f64], ys: &[f64]| {
        let nf = xs.len() as f64;
        let (mx, my) = (xs.iter().sum::<f64>() / nf, ys.iter().sum::<f64>() / nf);
        let sxy: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
        let syy: f64 = ys.iter().map(|y| (y - my) * (y - my)).sum();
        sxy / (sxx * syy).sqrt()
    };
    let labels: [(&str, Vec<f64>); 3] = [
        (
            "best score",
            found.iter().map(|(_, o, _)| o.best_score).collect(),
        ),
        (
            "best equity",
            found.iter().map(|(_, o, _)| o.best_equity).collect(),
        ),
        ("bingo", found.iter().map(|(_, o, _)| o.bingo).collect()),
    ];
    let counts: [(&str, Vec<f64>); 8] = [
        (
            "unseen",
            found.iter().map(|(_, o, _)| f64::from(o.pool)).collect(),
        ),
        (
            "anchors",
            found.iter().map(|(_, _, g)| f64::from(g.anchors)).collect(),
        ),
        (
            "premium anchors",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.premium_anchors))
                .collect(),
        ),
        (
            "word-premium anchors",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.word_premium_anchors))
                .collect(),
        ),
        (
            "bingo lanes",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.bingo_lanes))
                .collect(),
        ),
        (
            "stretches",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.stretches))
                .collect(),
        ),
        (
            "bingo stretches",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.bingo_stretches))
                .collect(),
        ),
        (
            "word-premium stretches",
            found
                .iter()
                .map(|(_, _, g)| f64::from(g.word_premium_stretches))
                .collect(),
        ),
    ];
    writeln!(
        std::io::stdout(),
        "correlation      {:>11} {:>11} {:>11}",
        labels[0].0,
        labels[1].0,
        labels[2].0,
    )?;
    for (name, xs) in &counts {
        writeln!(
            std::io::stdout(),
            "{name:<22} {:>+.3}      {:>+.3}      {:>+.3}",
            pearson(xs, &labels[0].1),
            pearson(xs, &labels[1].1),
            pearson(xs, &labels[2].1),
        )?;
    }
    Ok(())
}

// the index of the item f makes least, the first of equals
#[inline]
fn least_of<T>(items: &[T], mut f: impl FnMut(&T) -> f64) -> usize {
    let mut least = (0, f64::INFINITY);
    for (i, item) in items.iter().enumerate() {
        let key = f(item);
        if key < least.1 {
            least = (i, key);
        }
    }
    least.0
}

struct OpennessMovesParams {
    num_games: u64,
    seed: Option<u64>,
    threads: usize,
    window: i32,
    num_candidates: usize,
    quiet: bool,
}

// hasty plays both seats; at every move with tiles in the bag, its candidates
// within window of the best (at most num_candidates of them), each with the
// exact openness of the board it leaves for the opponent -- the pool the
// opponent draws from being the tiles off that board less the mover's leave --
// and the glance counts of that board. Then, over the positions, how far the
// candidates' openness spreads, what the least open one costs and saves, and
// how often each count, and the equity, order the candidates as the openness
// does.
#[inline]
fn openness_moves<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    OpennessMovesParams {
        num_games,
        seed,
        threads,
        window,
        num_candidates,
        quiet,
    }: OpennessMovesParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::None)?;
    let seed = seed_or_random(seed)?;
    writeln!(std::io::stdout(), "seed: {seed}")?;
    let num_letters = game_config.alphabet().len() as usize;
    let rack_size = game_config.rack_size() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let no_leave = lat.dense(0i32)?;
    let ln_binom = LnBinom::new(game_config.alphabet().num_tiles() as usize);
    let t0 = std::time::Instant::now();
    let claimed_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    type Candidate = (i32, BoardOpenness, Glance);
    // a position: its game and turn, and where its candidates start and end in
    // the candidates' one list
    type Position = ((u64, u32), usize, usize);
    let (mut positions, all_cands) = std::thread::scope(
        |s| -> error::Returns<(Vec<Position>, Vec<Candidate>)> {
            let mut thread_handles = Vec::new();
            for _ in 0..threads {
                let (game_config, klv, claimed_games) = (&game_config, &klv, &claimed_games);
                let (lat, leave, no_leave, ln_binom) = (&lat, &leave, &no_leave, &ln_binom);
                let (tick, weighed) = (&tick, &weighed);
                thread_handles.push(s.spawn(move || -> error::Returns<(Vec<Position>, Vec<Candidate>)> {
                let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
                let mut sheet_generator = movegen::KurniaMoveGenerator::new(game_config);
                let mut scratch = OpennessScratch::default();
                let mut game_state = game_state::GameState::new(game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut after = Vec::new();
                let mut pool = Vec::new();
                let mut play = None::<movegen::Play>;
                let mut out = Vec::new();
                let mut cands = Vec::new();
                let graphs = vocab;
                loop {
                    let game_idx = claimed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if game_idx >= num_games {
                        break;
                    }
                    let mut rng = GameRng::from_stream(seed, game_idx);
                    game_state.reset_and_draw_tiles(game_config, &mut rng);
                    let mut num_turns = 0u32;
                    loop {
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
                            board_snapshot: &board_snapshot,
                            rack: &game_state.current_player().rack,
                            max_gen: num_candidates,
                            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                            pass_policy: movegen::PassPolicy::OnlyWhenForced,
                            dynamic_leaves: None,
                        })?;
                        let best = move_generator.plays[0].equity.raw();
                        let within = move_generator
                            .plays
                            .iter()
                            .take_while(|m| best - m.equity.raw() <= window)
                            .count();
                        // the opponent's rack was dealt from the tiles the mover
                        // cannot see, whichever move the mover makes: one pool
                        game_config.tiles_off_board_into(&game_state.board_tiles, &mut pool)?;
                        game_config.take_rack(&mut pool, &game_state.current_player().rack)?;
                        if !game_state.bag.is_empty()
                            && within >= 2
                            && pool.iter().map(|&c| c as usize).sum::<usize>() > rack_size
                        {
                            let start = cands.len();
                            for m in &move_generator.plays[..within] {
                                board_after(
                                    game_config,
                                    &game_state.board_tiles,
                                    &m.play,
                                    &mut after,
                                );
                                let openness = exact_openness(
                                    &mut sheet_generator,
                                    &after,
                                    SpellTables {
                                        game_config,
                                        graphs,
                                        klv,
                                        lat,
                                    },
                                    (leave, no_leave),
                                    &pool,
                                    ln_binom,
                                    &mut scratch,
                                )?;
                                cands.push((
                                    m.equity.raw(),
                                    openness,
                                    glance_at(game_config, &after),
                                ));
                            }
                            if cands.len() - start >= 2 {
                                out.push(((game_idx, num_turns), start, cands.len()));
                                weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                cands.truncate(start);
                            }
                        }
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(&move_generator.plays[0].play);
                                play
                            }
                            None => play.insert(move_generator.plays[0].play.clone()),
                        };
                        game_state.play(game_config, &mut rng, play)?;
                        num_turns += 1;
                        let secs = t0.elapsed().as_secs();
                        if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs} seconds, have begun {} of {num_games} games, weighed {} positions",
                                claimed_games.load(std::sync::atomic::Ordering::Relaxed).min(num_games),
                                weighed.load(std::sync::atomic::Ordering::Relaxed),
                            )
                            .ok();
                        }
                        match game_state.check_game_ended(game_config, &mut final_scores)? {
                            game_state::CheckGameEnded::PlayedOut
                            | game_state::CheckGameEnded::ZeroScores => break,
                            game_state::CheckGameEnded::NotEnded => {}
                        }
                        game_state.next_turn()?;
                    }
                }
                Ok((out, cands))
            }));
            }
            let mut positions = Vec::new();
            let mut all_cands = Vec::new();
            for handle in thread_handles {
                let (theirs, cands) =
                    handle.join().map_err(|_| "an openness thread panicked")??;
                let base = all_cands.len();
                positions.extend(
                    (theirs.into_iter()).map(|(at, start, end)| (at, base + start, base + end)),
                );
                all_cands.extend(cands);
            }
            Ok((positions, all_cands))
        },
    )?;
    // in game and turn order, whichever thread played them
    positions.sort_unstable_by_key(|&(at, ..)| at);
    let n = positions.len();
    if n == 0 {
        writeln!(
            std::io::stdout(),
            "0 positions with 2 to {num_candidates} candidates within {} points of the best, in {:?}",
            f64::from(window) / f64::from(equity::SCALE),
            t0.elapsed(),
        )?;
        return Ok(());
    }
    let points = f64::from(equity::SCALE);
    let num_cands: usize = positions.iter().map(|&(_, start, end)| end - start).sum();
    writeln!(
        std::io::stdout(),
        "{n} positions with 2 to {num_candidates} candidates within {} points of the best ({:.2} a position), in {:?}",
        f64::from(window) / points,
        num_cands as f64 / n as f64,
        t0.elapsed(),
    )?;
    // what the candidates leave the opponent: its spread, and the least open
    // candidate's saving against the best's, and the equity it costs, each
    // position's labels in one kept list
    let mut labels = Vec::new();
    for (name, label) in [
        (
            "best score",
            (|o: &BoardOpenness| o.best_score / f64::from(equity::SCALE))
                as fn(&BoardOpenness) -> f64,
        ),
        ("best equity", |o: &BoardOpenness| {
            o.best_equity / f64::from(equity::SCALE)
        }),
        ("bingo%", |o: &BoardOpenness| 100.0 * o.bingo),
    ] {
        let (mut spread, mut saved, mut cost) = (0.0, 0.0, 0.0);
        for &(_, start, end) in &positions {
            let cands = &all_cands[start..end];
            labels.clear();
            labels.extend(cands.iter().map(|(_, o, _)| label(o)));
            let lo = labels.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = labels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let least = least_of(&labels, |&x| x);
            spread += hi - lo;
            saved += labels[0] - labels[least];
            cost += f64::from(cands[0].0 - cands[least].0) / points;
        }
        writeln!(
            std::io::stdout(),
            "  the opponent's {name}: spread {:.3} a position; the least open candidate leaves {:.3} less than the best by equity, for {:.3} points of equity",
            spread / n as f64,
            saved / n as f64,
            cost / n as f64,
        )?;
    }
    // over every pair of candidates in a position, how often a count orders
    // them as the opponent's best score does (Kendall's rank correlation over
    // the pairs they tell apart), and how often its least is the least open
    // candidate
    type Count = fn(&Candidate) -> f64;
    let counts: [(&str, Count); 8] = [
        ("equity", |c| f64::from(c.0)),
        ("anchors", |c| f64::from(c.2.anchors)),
        ("premium anchors", |c| f64::from(c.2.premium_anchors)),
        ("word-premium anchors", |c| {
            f64::from(c.2.word_premium_anchors)
        }),
        ("bingo lanes", |c| f64::from(c.2.bingo_lanes)),
        ("stretches", |c| f64::from(c.2.stretches)),
        ("bingo stretches", |c| f64::from(c.2.bingo_stretches)),
        ("word-premium stretches", |c| {
            f64::from(c.2.word_premium_stretches)
        }),
    ];
    writeln!(
        std::io::stdout(),
        "  against the opponent's best score  kendall   picks the least open"
    )?;
    for (name, count) in counts {
        let (mut agree, mut disagree, mut picks) = (0u64, 0u64, 0u64);
        for &(_, start, end) in &positions {
            let cands = &all_cands[start..end];
            for a in 0..cands.len() {
                for b in a + 1..cands.len() {
                    let dx = count(&cands[a]) - count(&cands[b]);
                    let dy = cands[a].1.best_score - cands[b].1.best_score;
                    if dx * dy > 0.0 {
                        agree += 1;
                    } else if dx * dy < 0.0 {
                        disagree += 1;
                    }
                }
            }
            picks += u64::from(least_of(cands, count) == least_of(cands, |c| c.1.best_score));
        }
        writeln!(
            std::io::stdout(),
            "  {name:<34} {:>+.3}    {:>6.2}%",
            (agree as f64 - disagree as f64) / (agree + disagree).max(1) as f64,
            100.0 * picks as f64 / n as f64,
        )?;
    }
    Ok(())
}

#[inline]
fn every_count_divides(field: usize) -> i64 {
    (1..=field as i64).fold(1, |multiple, k| {
        let (mut a, mut b) = (multiple, k);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        multiple / a * k
    })
}

struct WithinSums {
    xx: Vec<i128>,
    xy: Vec<i128>,
    yy: i128,
    rows: u64,
    positions: u64,
}

struct WithinScratch {
    column_sums: Vec<i64>,
    nonzero: Vec<(usize, i128)>,
}

impl WithinSums {
    fn new(columns: usize) -> Self {
        Self {
            xx: vec![0; columns * columns],
            xy: vec![0; columns],
            yy: 0,
            rows: 0,
            positions: 0,
        }
    }

    fn add(&mut self, other: &Self) {
        for (sum, part) in self.xx.iter_mut().zip(&other.xx) {
            *sum += part;
        }
        for (sum, part) in self.xy.iter_mut().zip(&other.xy) {
            *sum += part;
        }
        self.yy += other.yy;
        self.rows += other.rows;
        self.positions += other.positions;
    }

    #[inline]
    fn add_position(&mut self, xs: &[i64], ys: &[i64], scale: i64, scratch: &mut WithinScratch) {
        let n = self.xy.len();
        let k = ys.len();
        debug_assert!(k > 0 && xs.len() == k * n && scale % k as i64 == 0);
        let (scale, per) = (scale as i128, (scale / k as i64) as i128);
        let WithinScratch {
            column_sums,
            nonzero,
        } = scratch;
        column_sums.clear();
        column_sums.resize(n, 0);
        for row in xs.chunks_exact(n) {
            for (sum, &x) in column_sums.iter_mut().zip(row) {
                *sum += x;
            }
        }
        let y_sum = ys.iter().sum::<i64>() as i128;
        for (row, &y) in xs.chunks_exact(n).zip(ys) {
            nonzero.clear();
            nonzero.extend((row.iter().zip(column_sums.iter()).enumerate()).filter_map(
                |(j, (&x, &sum))| {
                    let d = scale * x as i128 - per * sum as i128;
                    (d != 0).then_some((j, d))
                },
            ));
            let dy = scale * y as i128 - per * y_sum;
            for (at, &(a, da)) in nonzero.iter().enumerate() {
                self.xy[a] += da * dy;
                for &(b, db) in &nonzero[at..] {
                    self.xx[a * n + b] += da * db;
                }
            }
            self.yy += dy * dy;
        }
        self.rows += k as u64;
        self.positions += 1;
    }
}

struct WithinFit {
    weights: Vec<f64>,
    varies: Vec<bool>,
    errors: Vec<f64>,
    shares: Vec<f64>,
}

#[inline]
fn fit_within(sums: &WithinSums, scale: i64) -> error::Returns<WithinFit> {
    let n = sums.xy.len();
    let square = scale as f64 * scale as f64;
    let varies = (0..n).map(|j| sums.xx[j * n + j] != 0).collect::<Vec<_>>();
    let on = (0..n).filter(|&j| varies[j]).collect::<Vec<_>>();
    let m = on.len();
    let table = |a: usize, b: usize| sums.xx[a.min(b) * n + a.max(b)] as f64 / square;
    // the Cholesky factor of the table of the columns that vary, row by row
    let mut lower = vec![0.0f64; m * m];
    let mut shares = vec![0.0f64; n];
    for j in 0..m {
        let own = table(on[j], on[j]);
        let rest = own - (0..j).map(|k| lower[j * m + k].powi(2)).sum::<f64>();
        if rest <= 0.0 {
            wolges::return_error!(format!(
                "positional-fit: column {} is a sum of the columns before it",
                on[j]
            ));
        }
        shares[on[j]] = rest / own;
        lower[j * m + j] = rest.sqrt();
        for i in j + 1..m {
            let dot = (0..j)
                .map(|k| lower[i * m + k] * lower[j * m + k])
                .sum::<f64>();
            lower[i * m + j] = (table(on[i], on[j]) - dot) / lower[j * m + j];
        }
    }
    let xy = on
        .iter()
        .map(|&j| sums.xy[j] as f64 / square)
        .collect::<Vec<_>>();
    let mut solved = vec![0.0f64; m];
    for i in 0..m {
        let dot = (0..i).map(|k| lower[i * m + k] * solved[k]).sum::<f64>();
        solved[i] = (xy[i] - dot) / lower[i * m + i];
    }
    for i in (0..m).rev() {
        let dot = (i + 1..m)
            .map(|k| lower[k * m + i] * solved[k])
            .sum::<f64>();
        solved[i] = (solved[i] - dot) / lower[i * m + i];
    }
    let left = sums.yy as f64 / square - solved.iter().zip(&xy).map(|(w, v)| w * v).sum::<f64>();
    let variance = left / (sums.rows as f64 - sums.positions as f64 - m as f64);
    let mut weights = vec![0.0f64; n];
    let mut errors = vec![f64::NAN; n];
    let mut column = vec![0.0f64; m];
    for j in 0..m {
        weights[on[j]] = solved[j];
        // the inverse's diagonal: the squared length of the inverse factor's
        // column j
        column.iter_mut().for_each(|v| *v = 0.0);
        for i in j..m {
            let dot = (j..i).map(|k| lower[i * m + k] * column[k]).sum::<f64>();
            column[i] = ((i == j) as u8 as f64 - dot) / lower[i * m + i];
        }
        errors[on[j]] = (variance * column.iter().map(|v| v * v).sum::<f64>()).sqrt();
    }
    Ok(WithinFit {
        weights,
        varies,
        errors,
        shares,
    })
}

#[inline]
fn play_out_hasty<N: kwg::Node, L: kwg::Node>(
    generator: &mut CompareMoveGenerator<false>,
    (game_config, graphs, klv): PositionalTables<'_, N, L>,
    state: &mut game_state::GameState,
    rng: &mut GameRng,
    first: &movegen::Play,
    final_scores: &mut [i32],
) -> error::Returns<()> {
    state.play(game_config, rng, first)?;
    while matches!(
        state.check_game_ended(game_config, final_scores)?,
        game_state::CheckGameEnded::NotEnded
    ) {
        state.next_turn()?;
        let board_snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, game_config, graphs, klv);
        let play = generator.best(&compare_hasty_params(
            &board_snapshot,
            state.current_player(),
        ))?;
        state.play(game_config, rng, play)?;
    }
    Ok(())
}

struct PositionalColumns {
    kinds: Vec<(i8, i8)>, // the layout's premium kinds, the most first
    rack_size: usize,
}

impl PositionalColumns {
    #[inline(always)]
    fn premium(&self) -> usize {
        self.kinds.len() * self.rack_size
    }

    #[inline(always)]
    fn count(&self) -> usize {
        self.premium() + 3 * self.rack_size + 1
    }

    #[inline(always)]
    fn of(&self, (word, letter, reach): (i8, i8, u8)) -> Option<usize> {
        (self.kinds.iter().position(|&kind| kind == (word, letter)))
            .map(|k| k * self.rack_size + reach as usize - 1)
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.premium()
    }

    #[inline(always)]
    fn exchange(&self) -> usize {
        self.premium() + 1
    }

    #[inline(always)]
    fn tiles(&self, placed: usize) -> usize {
        self.premium() + placed
    }

    #[inline(always)]
    fn bag(&self, after: i64) -> usize {
        (self.premium() as i64 + 2 * self.rack_size as i64 + after) as usize
    }

    fn name(&self, j: usize) -> String {
        let (premium, rack_size) = (self.premium(), self.rack_size);
        if j < premium {
            let (word, letter) = self.kinds[j / rack_size];
            format!("premium {word} {letter} at reach {}", j % rack_size + 1)
        } else if j == self.lanes() {
            "bingo lanes".to_string()
        } else if j == self.exchange() {
            "an exchange or a pass".to_string()
        } else if j <= premium + rack_size {
            format!("{} tiles placed", j - premium)
        } else {
            let after = j as i64 - premium as i64 - 2 * rack_size as i64;
            format!("{after} in the bag after")
        }
    }
}

struct PositionalWork {
    hasty: CompareMoveGenerator<false>,
    copy: game_state::GameState,
    final_scores: Vec<i32>,
    after: Vec<u8>,
    reach: Vec<u8>,
    before: Vec<i64>,
    xs: Vec<i64>,
    ys: Vec<i64>,
}

type PositionalTables<'a, N, L> = (
    &'a game_config::GameConfig,
    &'a wolges::movegen::Vocab<'a, N>,
    &'a klv::Klv<L>,
);

#[inline]
fn positional_rows<N: kwg::Node, L: kwg::Node>(
    columns: &PositionalColumns,
    tables: PositionalTables<'_, N, L>,
    (state, rng): (&game_state::GameState, &GameRng),
    plays: &[movegen::ValuedMove],
    work: &mut PositionalWork,
) -> error::Returns<()> {
    let game_config = tables.0;
    let n = columns.count();
    let (bag, mover) = (state.bag.len() as i64, state.turn as usize);
    let PositionalWork {
        hasty,
        copy,
        final_scores,
        after,
        reach,
        before,
        xs,
        ys,
    } = work;
    reach_into(game_config, &state.board_tiles, reach);
    before.clear();
    before.resize(columns.premium(), 0);
    for key in premium_reaches(game_config, reach) {
        if let Some(c) = columns.of(key) {
            before[c] += 1;
        }
    }
    let lanes_before = glance_at(game_config, &state.board_tiles).bingo_lanes as i64;
    let spread_before = game_state::lead_over_best_opponent(
        mover,
        (state.players.iter()).map(|player| i64::from(player.score.raw())),
    );
    xs.clear();
    xs.resize(plays.len() * n, 0);
    ys.clear();
    for (m, row) in plays.iter().zip(xs.chunks_exact_mut(n)) {
        board_after(game_config, &state.board_tiles, &m.play, after);
        reach_into(game_config, after, reach);
        for key in premium_reaches(game_config, reach) {
            if let Some(c) = columns.of(key) {
                row[c] += 1;
            }
        }
        for (x, count) in row.iter_mut().zip(before.iter()) {
            *x -= count;
        }
        row[columns.lanes()] = glance_at(game_config, after).bingo_lanes as i64 - lanes_before;
        let placed = match &m.play {
            movegen::Play::Exchange { .. } => {
                row[columns.exchange()] = 1;
                0
            }
            movegen::Play::Place { word, .. } => word.iter().filter(|&&tile| tile != 0).count(),
        };
        if placed >= 2 {
            row[columns.tiles(placed)] = 1;
        }
        let bag_after = bag - placed as i64;
        if bag_after <= columns.rack_size as i64 {
            row[columns.bag(bag_after)] = 1;
        }
        copy.clone_from(state);
        let mut copy_rng = rng.copy_state();
        play_out_hasty(hasty, tables, copy, &mut copy_rng, &m.play, final_scores)?;
        let spread =
            game_state::lead_over_best_opponent(mover, final_scores.iter().map(|&s| i64::from(s)));
        ys.push(spread - spread_before - m.equity.raw() as i64);
    }
    Ok(())
}

struct PositionalFitParams {
    out: String,
    num_games: u64,
    seed: Option<u64>,
    num_seeds: u64,
    threads: usize,
    quiet: bool,
}

#[inline]
fn positional_fit<N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    PositionalFitParams {
        out,
        num_games,
        seed,
        num_seeds,
        threads,
        quiet,
    }: PositionalFitParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed)?;
    use_writer(&out);
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let rack_size = game_config.rack_size() as usize;
    let mut kinds = (game_config.board_layout().premiums().iter())
        .map(|premium| (premium.word_multiplier, premium.tile_multiplier))
        .filter(|&kind| kind != (1, 1) && kind != (0, 0))
        .collect::<Vec<_>>();
    kinds.sort_unstable_by(|a, b| b.cmp(a));
    kinds.dedup();
    let columns = PositionalColumns { kinds, rack_size };
    let most_in_bag = (game_config.alphabet().num_tiles() as usize)
        .saturating_sub(game_config.num_players() as usize * rack_size);
    let num_bands = most_in_bag.div_ceil(rack_size).max(1);
    let scale = every_count_divides(move_picker::DEFT_FIELD);
    let vocab =
        &wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)?;
    let t0 = std::time::Instant::now();
    let total_games = num_seeds * num_games;
    let claimed = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let weighed = std::sync::atomic::AtomicU64::new(0);
    let parts = num_seeds as usize * num_bands;
    let sums = std::thread::scope(|s| -> error::Returns<Vec<WithinSums>> {
        let mut thread_handles = Vec::new();
        for _ in 0..threads {
            let tables = (&game_config, vocab, &klv);
            let (claimed, tick, weighed, columns) = (&claimed, &tick, &weighed, &columns);
            thread_handles.push(s.spawn(move || -> error::Returns<Vec<WithinSums>> {
                let (game_config, _, klv) = tables;
                let mut candidates = movegen::KurniaMoveGenerator::new(game_config);
                let mut game_state = game_state::GameState::new(game_config);
                let mut work = PositionalWork {
                    hasty: CompareMoveGenerator::<false>::new(game_config),
                    copy: game_state.clone(),
                    final_scores: vec![0; game_config.num_players() as usize],
                    after: Vec::new(),
                    reach: Vec::new(),
                    before: Vec::new(),
                    xs: Vec::new(),
                    ys: Vec::new(),
                };
                let mut within = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
                let mut play = None::<movegen::Play>;
                let mut sums = (0..parts).map(|_| WithinSums::new(columns.count())).collect::<Vec<_>>();
                let graphs = vocab;
                loop {
                    let job = claimed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if job >= total_games {
                        break;
                    }
                    let (seed_at, game) = (job / num_games, job % num_games);
                    let mut rng = GameRng::from_stream(seed.wrapping_add(seed_at), game);
                    game_state.reset_and_draw_tiles_double_ended(game_config, &mut rng);
                    loop {
                        let bag = game_state.bag.len();
                        let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, game_config, graphs, klv);
                        let player = game_state.current_player();
                        if bag > 0 {
                            candidates.gen_moves_unfiltered(&movegen::GenMovesParams {
                                board_snapshot: &board_snapshot,
                                rack: &player.rack,
                                max_gen: move_picker::DEFT_FIELD,
                                num_exchanges_by_this_player: player.num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;
                            if candidates.plays.len() >= 2 {
                                let at = (&game_state, &rng);
                                positional_rows(columns, tables, at, &candidates.plays, &mut work)?;
                                let band = ((bag - 1) / rack_size).min(num_bands - 1);
                                sums[seed_at as usize * num_bands + band].add_position(
                                    &work.xs,
                                    &work.ys,
                                    scale,
                                    &mut within,
                                );
                                weighed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        let params = compare_hasty_params(&board_snapshot, player);
                        let best = work.hasty.best(&params)?;
                        let play = match &mut play {
                            Some(play) => {
                                play.clone_from(best);
                                play
                            }
                            None => play.insert(best.clone()),
                        };
                        game_state.play(game_config, &mut rng, play)?;
                        match game_state.check_game_ended(game_config, &mut work.final_scores)? {
                            game_state::CheckGameEnded::PlayedOut
                            | game_state::CheckGameEnded::ZeroScores => break,
                            game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
                        }
                    }
                    let secs = t0.elapsed().as_secs();
                    if !quiet && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs
                    {
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "After {secs} seconds, have begun {} of {total_games} games, weighed {} positions",
                            claimed.load(std::sync::atomic::Ordering::Relaxed).min(total_games),
                            weighed.load(std::sync::atomic::Ordering::Relaxed),
                        )
                        .ok();
                    }
                }
                Ok(sums)
            }));
        }
        let mut merged = (0..parts)
            .map(|_| WithinSums::new(columns.count()))
            .collect::<Vec<_>>();
        for handle in thread_handles {
            let theirs = handle
                .join()
                .map_err(|_| "a positional-fit thread panicked")??;
            for (sum, part) in merged.iter_mut().zip(&theirs) {
                sum.add(part);
            }
        }
        Ok(merged)
    })?;
    let n = columns.count();
    let mut by_seed = (0..num_seeds as usize)
        .map(|_| WithinSums::new(n))
        .collect::<Vec<_>>();
    let mut by_band = (0..num_bands)
        .map(|_| WithinSums::new(n))
        .collect::<Vec<_>>();
    let mut pooled = WithinSums::new(n);
    for (i, part) in sums.iter().enumerate() {
        by_seed[i / num_bands].add(part);
        by_band[i % num_bands].add(part);
        pooled.add(part);
    }
    let fit = fit_within(&pooled, scale)?;
    let seed_fits = (by_seed.iter())
        .filter_map(|part| fit_within(part, scale).ok())
        .collect::<Vec<_>>();
    let points = equity::SCALE as f64;
    writeln!(
        boxed_stdout_or_stderr(),
        "{num_games} games on each of {num_seeds} seeds from {seed}: {} positions, {} moves, in {:?}",
        pooled.positions,
        pooled.rows,
        t0.elapsed(),
    )?;
    writeln!(
        boxed_stdout_or_stderr(),
        "each column's weight in points, its error by the spread of the seeds' own fits and by least squares, and the share of its variation the columns before it leave"
    )?;
    for j in 0..n {
        let theirs = (seed_fits.iter())
            .filter(|seed_fit| seed_fit.varies[j])
            .map(|seed_fit| seed_fit.weights[j])
            .collect::<Vec<_>>();
        let spread = if theirs.len() >= 2 {
            let count = theirs.len() as f64;
            let mean = theirs.iter().sum::<f64>() / count;
            let variance = theirs.iter().map(|w| (w - mean).powi(2)).sum::<f64>() / (count - 1.0);
            (variance / count).sqrt()
        } else {
            f64::NAN
        };
        writeln!(
            boxed_stdout_or_stderr(),
            "  {:<28} {:>+10.3} {:>9.3} {:>9.3} {:>7.4}{}",
            columns.name(j),
            fit.weights[j] / points,
            spread / points,
            fit.errors[j] / points,
            fit.shares[j],
            if theirs.len() as u64 == num_seeds {
                String::new()
            } else {
                format!(" ({} of the seeds' fits vary it)", theirs.len())
            },
        )?;
    }
    for (band, part) in by_band.iter().enumerate() {
        if part.positions == 0 {
            continue;
        }
        let (lo, hi) = (band * rack_size + 1, (band + 1) * rack_size);
        match fit_within(part, scale) {
            Err(e) => writeln!(
                boxed_stdout_or_stderr(),
                "with {lo} to {hi} in the bag before the move: {} positions, no fit: {e}",
                part.positions,
            )?,
            Ok(band_fit) => {
                writeln!(
                    boxed_stdout_or_stderr(),
                    "with {lo} to {hi} in the bag before the move: {} positions; the premium weights in points by reach, 1 to {rack_size}",
                    part.positions,
                )?;
                for (k, &(word, letter)) in columns.kinds.iter().enumerate() {
                    let mut line = format!("  {word} {letter}");
                    for weight in &band_fit.weights[k * rack_size..(k + 1) * rack_size] {
                        write!(line, " {:+.3}", weight / points).ok();
                    }
                    writeln!(boxed_stdout_or_stderr(), "{line}")?;
                }
            }
        }
    }
    let mut text = String::new();
    writeln!(text, "# word multiplier, letter multiplier, reach, points").ok();
    for (k, &(word, letter)) in columns.kinds.iter().enumerate() {
        for (r, weight) in fit.weights[k * rack_size..(k + 1) * rack_size]
            .iter()
            .enumerate()
        {
            let millipoints = weight.round() as i64;
            writeln!(
                text,
                "{word} {letter} {} {:.3}",
                r + 1,
                millipoints as f64 / points
            )
            .ok();
        }
    }
    let path = write_whole(&out, text.as_bytes())?;
    writeln!(boxed_stdout_or_stderr(), "wrote {path}")?;
    Ok(())
}

#[inline]
fn full_rack_values<L: kwg::Node>(
    lat: &census::MultisetLattice,
    klv: &klv::Klv<L>,
) -> error::Returns<Vec<i32>> {
    let mut full_v = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(lat, &mut full_v, klv);
    Ok(full_v)
}

#[inline]
fn inspect_dynamic_leaves<L: kwg::Node>(
    game_config: game_config::GameConfig,
    klv: klv::Klv<L>,
    rack_str: &str,
    board_fen: &str,
    threads: usize,
) -> error::Returns<()> {
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut rack = Vec::new();
    alphabet::AlphabetReader::new_for_racks(alphabet).set_word(rack_str, &mut rack)?;
    rack.sort_unstable();
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let mut pool = game_config.tiles_off_board(fen_parser.parse(board_fen)?)?;
    game_config.take_rack(&mut pool, &rack)?;
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let (lat, add, full_v) = lattice_leaves(&klv, num_letters, rack_size, threads)?;
    writeln!(
        std::io::stdout(),
        "rack {rack_str}, {pool_size} tiles unseen"
    )?;
    print_rack_keeps(alphabet, &klv, &lat, &add, &full_v, &pool, &rack)?;
    Ok(())
}

// the lattice of every multiset up to a full rack, and each one's value in the
// leaves; the leaves must be a --full table, which values full racks too.
#[inline]
fn lattice_leaves<L: kwg::Node>(
    klv: &klv::Klv<L>,
    num_letters: usize,
    rack_size: usize,
    threads: usize,
) -> error::Returns<(census::MultisetLattice, census::AddTable, Vec<i32>)> {
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let full_v = full_rack_values(&lat, klv)?;
    let add = census::AddTable::new_with_threads(&lat, threads);
    Ok((lat, add, full_v))
}

// every subrack of the rack: its value in the leaves, and its value once the
// tiles still to draw come from the pool.
#[inline]
fn print_rack_keeps<L: kwg::Node>(
    alphabet: &alphabet::Alphabet,
    klv: &klv::Klv<L>,
    lat: &census::MultisetLattice,
    add: &census::AddTable,
    full_v: &[i32],
    pool: &[u8],
    rack: &[u8],
) -> error::Returns<()> {
    let num_letters = alphabet.len() as usize;
    let rack_size = lat.rack_size();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    writeln!(
        boxed_stdout_or_stderr(),
        "  keep                 static    dynamic     delta"
    )?;
    let mut distinct: Vec<(u8, u8)> = Vec::new();
    for &tile in rack {
        match distinct.last_mut() {
            Some((t, count)) if *t == tile => *count += 1,
            _ => distinct.push((tile, 1)),
        }
    }
    let mut kept_tally = vec![0u8; num_letters];
    let mut rows: Vec<(usize, String, i32, i32)> = Vec::new();
    let mut counts = vec![0u8; distinct.len()];
    loop {
        let mut kept = String::new();
        let mut size = 0usize;
        kept_tally.iter_mut().for_each(|c| *c = 0);
        for (&(tile, _), &count) in distinct.iter().zip(counts.iter()) {
            kept_tally[tile as usize] = count;
            size += count as usize;
            for _ in 0..count {
                kept.push_str(alphabet.of_rack(tile).unwrap());
            }
        }
        let s_ridx = lat.rank(&kept_tally)?;
        if s_ridx != !0 {
            let static_value = klv.leave_value_from_tally(&kept_tally).raw();
            let draw = (rack_size - size).min(pool_size);
            let dynamic =
                census::dynamic_leave_value(lat, add, full_v, pool, s_ridx as usize, draw).raw();
            rows.push((size, kept, static_value, dynamic));
        }
        let mut i = 0;
        while i < counts.len() {
            if counts[i] < distinct[i].1 {
                counts[i] += 1;
                break;
            }
            counts[i] = 0;
            i += 1;
        }
        if i == counts.len() {
            break;
        }
    }
    rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, kept, static_value, dynamic) in rows {
        let scale = f64::from(equity::SCALE);
        if dynamic == census::UNPLAYABLE.raw() {
            writeln!(
                boxed_stdout_or_stderr(),
                "  {kept:<16} {:>10.3}  undrawable",
                f64::from(static_value) / scale,
            )?;
        } else {
            writeln!(
                boxed_stdout_or_stderr(),
                "  {kept:<16} {:>10.3} {:>10.3} {:>9.3}",
                f64::from(static_value) / scale,
                f64::from(dynamic) / scale,
                f64::from(dynamic - static_value) / scale,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn rollout_pool_klv<L: kwg::Node>(
    lat: &census::MultisetLattice,
    add: &census::AddTable,
    full_v: &[i32],
    klv: &klv::Klv<L>,
    pool: &[u8],
) -> error::Returns<klv::Klv<L>> {
    let value = dynamic_leaves_of_pool(lat, add, full_v, pool)?;
    let baseline = value[0];
    Ok(klv.revalued(lat.num_letters(), |tally, leave| {
        let Ok(ridx) = lat.rank(tally) else {
            return leave;
        };
        match value.get(ridx as usize) {
            Some(&v) if ridx != !0 && v.is_finite() && baseline.is_finite() => {
                (v - baseline).round() as i32
            }
            _ => leave,
        }
    }))
}

// each multiset's value once the tiles still to draw come from the pool less
// itself, one draw at a time from the full racks down; NaN where the pool
// cannot hold it.
#[inline]
fn dynamic_leaves_of_pool(
    lat: &census::MultisetLattice,
    add: &census::AddTable,
    full_v: &[i32],
    pool: &[u8],
) -> error::Returns<Vec<f64>> {
    let n = lat.num_letters();
    let full_start = lat.full_rack_start();
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let mut value = lat.dense(f64::NAN)?;
    let mut tally = vec![0u8; n];
    for idx in (0..lat.len()).rev() {
        lat.unrank_into(idx, &mut tally)?;
        if tally.iter().zip(pool).any(|(&s, &p)| s > p) {
            continue;
        }
        let size: usize = tally.iter().map(|&c| c as usize).sum();
        let left = pool_size - size;
        if idx >= full_start || left == 0 {
            value[idx] = f64::from(full_v[idx]);
            continue;
        }
        let mut sum = 0.0;
        for t in 0..n {
            let r = pool[t] - tally[t];
            if r != 0 {
                sum += f64::from(r) * value[add.add(idx, t)];
            }
        }
        value[idx] = sum / left as f64;
    }
    Ok(value)
}

// whether the lexicon holds the word; a jumbled lexicon holds alphagrams.
#[inline]
fn lexicon_holds<N: kwg::Node>(kwg: &kwg::Kwg<N>, jumbled: bool, word: &mut [u8]) -> bool {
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

#[inline]
fn print_moves<N: kwg::Node, L: kwg::Node>(
    move_generator: &mut movegen::KurniaMoveGenerator,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    rack: &[u8],
    num_moves: usize,
    dynamic_leaves: Option<klv::DynamicLeavesRef<'_>>,
) -> error::Returns<()> {
    move_generator.gen_moves_unfiltered(&movegen::GenMovesParams {
        board_snapshot,
        rack,
        max_gen: num_moves,
        num_exchanges_by_this_player: 0,
        pass_policy: movegen::PassPolicy::OnlyWhenForced,
        dynamic_leaves,
    })?;
    for play in &move_generator.plays {
        writeln!(
            boxed_stdout_or_stderr(),
            "  {:>9.3}  {}",
            f64::from(play.equity.raw()) / f64::from(equity::SCALE),
            play.play.fmt(board_snapshot)?,
        )?;
    }
    Ok(())
}

struct PositionParams<'a> {
    fen: &'a str,
    rack: Option<&'a str>,
    num_moves: usize,
    dynamic_out: Option<&'a str>,
    threads: usize,
    lean: bool,
}

#[inline]
fn inspect_position<N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    PositionParams {
        fen,
        rack,
        num_moves,
        dynamic_out,
        threads,
        lean,
    }: PositionParams<'_>,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    if let Some(path) = dynamic_out {
        use_writer(path);
    }
    let vocab = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let dim = board_layout.dim();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let board_tiles = fen_parser.parse(fen)?.to_vec();
    display::write_board(
        &mut boxed_stdout_or_stderr(),
        alphabet,
        board_layout,
        &board_tiles,
    )?;

    let off_board = game_config.tiles_off_board(&board_tiles)?;
    let mut unseen = off_board.clone();
    let mut rack_tiles = Vec::new();
    if let Some(rack) = rack {
        alphabet::AlphabetReader::new_for_racks(alphabet).set_word(rack, &mut rack_tiles)?;
        rack_tiles.sort_unstable();
        game_config.take_rack(&mut unseen, &rack_tiles)?;
    }
    let unseen_size: usize = unseen.iter().map(|&c| c as usize).sum();
    if rack.is_some() {
        writeln!(
            boxed_stdout_or_stderr(),
            "unseen: {unseen_size} tiles, the bag and the other racks"
        )?;
    } else {
        writeln!(
            boxed_stdout_or_stderr(),
            "not on the board: {unseen_size} tiles, the bag and every rack"
        )?;
    }
    let (mut vowels, mut consonants) = (0usize, 0usize);
    let mut cells = Vec::with_capacity(num_letters);
    for (tile, &count) in (0u8..).zip(unseen.iter()) {
        if tile != 0 {
            if alphabet.is_vowel(tile) {
                vowels += count as usize;
            } else {
                consonants += count as usize;
            }
        }
        cells.push(format!(
            "{:>2} {:>2}/{:<2}",
            alphabet.of_rack(tile).unwrap(),
            count,
            alphabet.freq(tile)
        ));
    }
    for line in cells.chunks(8) {
        writeln!(boxed_stdout_or_stderr(), "  {}", line.join("  ").trim_end())?;
    }
    writeln!(
        boxed_stdout_or_stderr(),
        "  vowels {vowels}, consonants {consonants}, blanks {}",
        unseen[0]
    )?;
    if rack.is_some() {
        let others = (game_config.num_players() as usize).saturating_sub(1) * rack_size;
        if unseen_size > others {
            writeln!(
                boxed_stdout_or_stderr(),
                "  in the bag: {}",
                unseen_size - others
            )?;
        } else if game_config.num_players() == 2 {
            let mut other = Vec::new();
            for (tile, &count) in (0u8..).zip(unseen.iter()) {
                other.extend(std::iter::repeat_n(tile, count as usize));
            }
            writeln!(
                boxed_stdout_or_stderr(),
                "  the bag is empty: the other rack is {}",
                alphabet.fmt_rack(&other)
            )?;
        } else {
            writeln!(boxed_stdout_or_stderr(), "  the bag is empty")?;
        }
    }

    let jumbled = match game_config.game_rules() {
        game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
        game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
    };
    let mut num_words = 0usize;
    let mut not_words = Vec::<String>::new();
    let mut word = Vec::new();
    for down in [false, true] {
        for lane in 0..if down { dim.cols } else { dim.rows } {
            let strider = dim.lane(down, lane);
            let mut i = 0;
            while i < strider.len() {
                let start = i;
                while i < strider.len() && board_tiles[strider.at(i)?] != 0 {
                    i += 1;
                }
                if i - start >= 2 {
                    num_words += 1;
                    word.clear();
                    for j in start..i {
                        word.push(board_tiles[strider.at(j)?] & 0x7f);
                    }
                    if !lexicon_holds(&kwg, jumbled, &mut word) {
                        let mut label = String::new();
                        for j in start..i {
                            label.push_str(alphabet.of_board(board_tiles[strider.at(j)?]).unwrap());
                        }
                        not_words.push(label);
                    }
                }
                i += 1;
            }
        }
    }
    if not_words.is_empty() {
        writeln!(
            boxed_stdout_or_stderr(),
            "words: {num_words}, every one in the lexicon"
        )?;
    } else {
        writeln!(
            boxed_stdout_or_stderr(),
            "words: {num_words}, {} not in the lexicon: {}",
            not_words.len(),
            not_words.join(" ")
        )?;
    }
    let shape = board_shape(board_layout, &board_tiles);
    writeln!(
        boxed_stdout_or_stderr(),
        "shape: {} tiles, mean word length {:.3}, perimeter per tile {:.3}, radius of gyration {:.3}, {} holes",
        shape.area,
        if shape.num_words > 0 {
            shape.total_word_length as f64 / shape.num_words as f64
        } else {
            0.0
        },
        if shape.area > 0 {
            shape.perimeter as f64 / shape.area as f64
        } else {
            0.0
        },
        shape.radius_of_gyration,
        shape.holes,
    )?;

    let lattice = if rack.is_some() || dynamic_out.is_some() {
        match lattice_leaves(&klv, num_letters, rack_size, threads) {
            Ok(lattice) => Some(lattice),
            Err(e) if dynamic_out.is_none() => {
                writeln!(boxed_stdout_or_stderr(), "no dynamic leaves: {e}")?;
                None
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    if let Some(rack) = rack {
        let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, &game_config, vocab, &klv);
        let mut move_generator = movegen::KurniaMoveGenerator::new(&game_config);
        writeln!(
            boxed_stdout_or_stderr(),
            "rack {rack}: the best {num_moves} moves by the leaves"
        )?;
        print_moves(
            &mut move_generator,
            &board_snapshot,
            &rack_tiles,
            num_moves,
            None,
        )?;
        if let Some((lat, add, full_v)) = &lattice {
            writeln!(
                boxed_stdout_or_stderr(),
                "rack {rack}: the best {num_moves} moves by dynamic leaves"
            )?;
            print_moves(
                &mut move_generator,
                &board_snapshot,
                &rack_tiles,
                num_moves,
                Some(klv::DynamicLeavesRef {
                    lat,
                    add,
                    full_v,
                    min_keep: 0,
                    take_kept: false,
                }),
            )?;
            writeln!(
                boxed_stdout_or_stderr(),
                "rack {rack}: every subrack kept, {unseen_size} tiles unseen"
            )?;
            print_rack_keeps(alphabet, &klv, lat, add, full_v, &unseen, &rack_tiles)?;
        }
    }
    if let (Some(path), Some((lat, add, full_v))) = (dynamic_out, &lattice) {
        let value = dynamic_leaves_of_pool(lat, add, full_v, &off_board)?;
        let baseline = value[0];
        if baseline.is_nan() {
            return Err("the tiles not on the board cannot fill a rack".into());
        }
        let (bin, written) = census_klv2_bytes(
            lat,
            &|idx| value[idx],
            baseline,
            &|idx| !value[idx].is_nan(),
            false,
        )?;
        let path = write_whole(path, &bin)?;
        writeln!(
            boxed_stdout_or_stderr(),
            "dynamic leaves: wrote {written} to {path}, keeping nothing worth {:.3}",
            baseline / f64::from(equity::SCALE)
        )?;
    }
    Ok(())
}

struct HarvestParams {
    num_games: u64,
    seed: u64,
    stride: u32,
    lean: bool,
    digest: bool,
    quiet: bool,
}

// FNV-1a 64, its offset basis and prime the published ones:
// https://datatracker.ietf.org/doc/html/draft-eastlake-fnv
// http://www.isthe.com/chongo/tech/comp/fnv/
const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ b as u64).wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

#[inline]
fn harvest_boards<N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    out_path: &str,
    params: HarvestParams,
) -> error::Returns<()> {
    if params.lean {
        harvest_boards_impl::<N, L, true>(game_config, kwg, klv, out_path, params)
    } else {
        harvest_boards_impl::<N, L, false>(game_config, kwg, klv, out_path, params)
    }
}

#[inline]
fn harvest_boards_impl<N: kwg::Node, L: kwg::Node, const LEAN: bool>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    out_path: &str,
    HarvestParams {
        num_games,
        seed,
        stride,
        digest,
        quiet,
        ..
    }: HarvestParams,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let graphs = &wolges::movegen::Vocab::new(
        &game_config,
        &kwg,
        if LEAN {
            wolges::movegen::Tables::RackLengths
        } else {
            wolges::movegen::Tables::Anagrams
        },
    )?;
    let t0 = std::time::Instant::now();
    let mut ticked = 0u64;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let mut generator = CompareMoveGenerator::<LEAN>::new(&game_config);
    let mut game_state = game_state::GameState::new(&game_config);
    let mut final_scores = vec![0i32; game_config.num_players() as usize];
    let mut out = std::io::BufWriter::new(make_writer(out_path)?);
    let mut line = Vec::new();
    let mut hash = FNV1A64_OFFSET;
    let mut boards = 0u64;
    let mut game_plies = Vec::new();
    let mut total_plies = 0u64;
    let mut fen = |out: &mut std::io::BufWriter<_>, board_tiles: &[u8]| -> error::Returns<()> {
        if digest {
            line.clear();
            writeln!(
                line,
                "{}",
                display::BoardFenner::new(alphabet, board_layout, board_tiles),
            )?;
            hash = fnv1a64(hash, &line);
            boards += 1;
        } else {
            writeln!(
                out,
                "{}",
                display::BoardFenner::new(alphabet, board_layout, board_tiles),
            )?;
        }
        Ok(())
    };
    for game in 0..num_games {
        let mut rng = GameRng::seed_from_u64(census_mix64(seed.wrapping_add(census_mix64(game))));
        game_state.reset_and_draw_tiles(&game_config, &mut rng);
        let mut ply = 0u32;
        loop {
            let board_snapshot =
                movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, &klv);
            let play = generator.best(&compare_hasty_params(
                &board_snapshot,
                game_state.current_player(),
            ))?;
            game_state.play(&game_config, &mut rng, play)?;
            ply += 1;
            if stride > 0 && ply.is_multiple_of(stride) {
                fen(&mut out, &game_state.board_tiles)?;
            }
            match game_state.check_game_ended(&game_config, &mut final_scores)? {
                game_state::CheckGameEnded::NotEnded => game_state.next_turn()?,
                _ => break,
            }
        }
        fen(&mut out, &game_state.board_tiles)?;
        total_plies += ply as u64;
        if digest {
            game_plies.push(ply);
        }
        let secs = t0.elapsed().as_secs();
        if !quiet && secs > ticked {
            ticked = secs;
            writeln!(
                boxed_stdout_or_stderr(),
                "After {secs} seconds, have played {} of {num_games} games",
                game + 1
            )?;
        }
    }
    if digest {
        write!(
            out,
            "digest boards {boards} games {} plies {} fnv1a64 {hash:016x} game-plies",
            game_plies.len(),
            game_plies.iter().map(|&p| p as u64).sum::<u64>(),
        )?;
        for p in &game_plies {
            write!(out, " {p}")?;
        }
        writeln!(out)?;
    }
    let secs = t0.elapsed().as_secs_f64();
    writeln!(
        boxed_stdout_or_stderr(),
        "rate games {num_games} turns {total_plies} seconds {secs:.6} games/s {:.3} turns/s {:.3}",
        num_games as f64 / secs,
        total_plies as f64 / secs,
    )?;
    Ok(())
}

struct BoardShape {
    area: usize,
    num_words: usize,
    total_word_length: usize,
    perimeter: usize,
    radius_of_gyration: f64,
    holes: usize,
}

#[inline]
fn board_shape(board_layout: &board_layout::BoardLayout, board_tiles: &[u8]) -> BoardShape {
    let dim = board_layout.dim();
    let rows = dim.rows as isize;
    let cols = dim.cols as isize;
    let at = |r: isize, c: isize| -> u8 {
        if r < 0 || c < 0 || r >= rows || c >= cols {
            0
        } else {
            board_tiles[(r * cols + c) as usize]
        }
    };
    let filled = |r: isize, c: isize| -> bool { at(r, c) != 0 };
    let filled_or_off =
        |r: isize, c: isize| -> bool { r < 0 || c < 0 || r >= rows || c >= cols || filled(r, c) };
    let mut area = 0usize;
    let mut perimeter = 0usize;
    let mut holes = 0usize;
    let mut sum_r = 0f64;
    let mut sum_c = 0f64;
    for r in 0..rows {
        for c in 0..cols {
            if filled(r, c) {
                area += 1;
                sum_r += r as f64;
                sum_c += c as f64;
                for (dr, dc) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    perimeter += usize::from(!filled(r + dr, c + dc));
                }
            } else {
                holes += usize::from(
                    [(-1, 0), (1, 0), (0, -1), (0, 1)]
                        .iter()
                        .all(|&(dr, dc)| filled_or_off(r + dr, c + dc)),
                );
            }
        }
    }
    let mut num_words = 0usize;
    let mut total_word_length = 0usize;
    for down in [false, true] {
        let (outer, inner) = if down { (cols, rows) } else { (rows, cols) };
        for a in 0..outer {
            let mut run = 0usize;
            for b in 0..=inner {
                let occupied = b < inner && if down { filled(b, a) } else { filled(a, b) };
                if occupied {
                    run += 1;
                } else {
                    if run >= 2 {
                        num_words += 1;
                        total_word_length += run;
                    }
                    run = 0;
                }
            }
        }
    }
    let radius_of_gyration = if area == 0 {
        0.0
    } else {
        let mean_r = sum_r / area as f64;
        let mean_c = sum_c / area as f64;
        let mut sum_sq = 0f64;
        for r in 0..rows {
            for c in 0..cols {
                if filled(r, c) {
                    let dr = r as f64 - mean_r;
                    let dc = c as f64 - mean_c;
                    sum_sq += dr * dr + dc * dc;
                }
            }
        }
        (sum_sq / area as f64).sqrt()
    };
    BoardShape {
        area,
        num_words,
        total_word_length,
        perimeter,
        radius_of_gyration,
        holes,
    }
}

#[inline]
fn board_stats(
    game_config: game_config::GameConfig,
    reader: &mut Box<dyn std::io::Read>,
    quiet: bool,
) -> error::Returns<()> {
    let t0 = std::time::Instant::now();
    let mut ticked = 0u64;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let mut boards = 0u64;
    let mut area = stats::Stats::new();
    let mut words = stats::Stats::new();
    let mut word_length = stats::Stats::new();
    let mut perimeter_per_area = stats::Stats::new();
    let mut radius = stats::Stats::new();
    let mut holes = stats::Stats::new();
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    let num_boards = board_lines(&text).count();
    for line in board_lines(&text) {
        let shape = board_shape(board_layout, fen_parser.parse(line)?);
        boards += 1;
        let secs = t0.elapsed().as_secs();
        if !quiet && secs > ticked {
            ticked = secs;
            writeln!(
                boxed_stdout_or_stderr(),
                "After {secs} seconds, have measured {boards} of {num_boards} boards"
            )?;
        }
        area.update(shape.area as f64);
        words.update(shape.num_words as f64);
        if shape.num_words > 0 {
            word_length.update(shape.total_word_length as f64 / shape.num_words as f64);
        }
        if shape.area > 0 {
            perimeter_per_area.update(shape.perimeter as f64 / shape.area as f64);
        }
        radius.update(shape.radius_of_gyration);
        holes.update(shape.holes as f64);
    }
    if boards == 0 {
        return Err("no boards to measure".into());
    }
    writeln!(std::io::stdout(), "boards: {boards}")?;
    for (label, stat) in [
        ("tiles on board", &area),
        ("words", &words),
        ("mean word length", &word_length),
        ("perimeter per tile", &perimeter_per_area),
        ("radius of gyration", &radius),
        ("holes", &holes),
    ] {
        writeln!(
            std::io::stdout(),
            "  {label}: {:.3} (sd={:.3})",
            stat.mean(),
            stat.standard_deviation(),
        )?;
    }
    Ok(())
}

struct CompareParams {
    num_game_pairs: u64,
    seed: Option<u64>,
    threads: usize,
    sim_threads: usize,
    p0_picker: SeatPicker,
    p1_picker: SeatPicker,
    p0_win_pct: Option<String>,
    p1_win_pct: Option<String>,
    p0_plies: usize,
    p1_plies: usize,
    p0_iters: u64,
    p1_iters: u64,
    turn_times: [Option<std::time::Duration>; 2],
    fuzz_by_bag: [bool; 2], // each seat's simmer infers with infer::fitted_fuzz
    rollout_pool: [bool; 2], // each seat's simmer values its rollouts' leaves from its decision's pool
    preempty: [move_picker::PreemptyMode; 2], // by compare seat
    p0_window: i32,
    p1_window: i32,
    p0_endgame: Option<EndPicker>,
    p1_endgame: Option<EndPicker>,
    positional: [Option<(String, move_picker::PositionalTerm)>; 2], // each seat's, with its file
    quiet: bool,
}

struct SeatParams<'a> {
    dynamic_leaves: Option<klv::DynamicLeavesRef<'a>>,
    simmer_params: move_picker::SimmerParams<'a>,
    turn_time: Option<std::time::Duration>,
    deft_window: i32,
    positional: Option<move_picker::PositionalTerm>,
}

#[inline]
fn seat_picker<'a, N: kwg::Node + Send + Sync + 'static, L: kwg::Node + Send + Sync + 'static>(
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
struct BulkGenerator {
    lean: bool,
    general: movegen::KurniaMoveGenerator,
    inline_15: Option<movegen::InlineGenerator<225>>,
    inline_21: Option<movegen::InlineGenerator<441>>,
}

impl BulkGenerator {
    fn new(game_config: &game_config::GameConfig, lean: bool) -> Self {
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
    fn gen_moves_unfiltered<N: kwg::Node, L: kwg::Node>(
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
    fn plays(&self) -> &[movegen::ValuedMove] {
        match (self.lean, &self.inline_15, &self.inline_21) {
            (false, Some(g), _) => &g.plays,
            (false, None, Some(g)) => &g.plays,
            _ => &self.general.plays,
        }
    }
}

struct CompareMoveGenerator<const LEAN: bool> {
    general: movegen::KurniaMoveGenerator,
    inline_15: Option<movegen::InlineGenerator<225>>,
    inline_21: Option<movegen::InlineGenerator<441>>,
}

impl<const LEAN: bool> CompareMoveGenerator<LEAN> {
    fn new(game_config: &game_config::GameConfig) -> Self {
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
    fn best<N: kwg::Node, L: kwg::Node>(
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
    fn best_for_two<N: kwg::Node, L: kwg::Node>(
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

type CompareResult = (i32, i32, u32, game_state::CheckGameEnded);

struct HastyCompare<'a, N: kwg::Node, L: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    vocab: &'a movegen::Vocab<'a, N>,
    leaves: klv::LeavePair<'a, L>,
    same_leaves: bool,
}

impl<N: kwg::Node, L: kwg::Node> HastyCompare<'_, N, L> {
    #[inline(always)]
    fn board<'a>(
        &'a self,
        state: &'a game_state::GameState,
        seat: usize,
    ) -> movegen::BoardSnapshot<'a, N, L> {
        movegen::BoardSnapshot::new(
            &state.board_tiles,
            self.game_config,
            self.vocab,
            self.leaves.table(seat),
        )
    }

    #[inline]
    fn step(
        &self,
        state: &mut game_state::GameState,
        rng: &mut GameRng,
        play: &movegen::Play,
        turns: &mut u32,
        swapped: usize,
    ) -> error::Returns<Option<CompareResult>> {
        state.play(self.game_config, rng, play)?;
        *turns += 1;
        let mut scores = [0; 2];
        let end = state.check_game_ended(self.game_config, &mut scores)?;
        if matches!(end, game_state::CheckGameEnded::NotEnded) {
            state.next_turn()?;
            Ok(None)
        } else {
            Ok(Some((scores[swapped], scores[1 - swapped], *turns, end)))
        }
    }

    fn tail<const LEAN: bool>(
        &self,
        generator: &mut CompareMoveGenerator<LEAN>,
        state: &mut game_state::GameState,
        rng: &mut GameRng,
        first: &movegen::Play,
        mut turns: u32,
        swapped: usize,
    ) -> error::Returns<CompareResult> {
        if let Some(result) = self.step(state, rng, first, &mut turns, swapped)? {
            return Ok(result);
        }
        loop {
            let board = self.board(state, state.turn as usize ^ swapped);
            let params = compare_hasty_params(&board, state.current_player());
            let play = generator.best(&params)?;
            if let Some(result) = self.step(state, rng, play, &mut turns, swapped)? {
                return Ok(result);
            }
        }
    }

    fn pair<const LEAN: bool>(
        &self,
        generator: &mut CompareMoveGenerator<LEAN>,
        state: &mut game_state::GameState,
        mirrored: &mut game_state::GameState,
        rng: &mut GameRng,
        paired: &mut movegen::PairedHasty,
    ) -> error::Returns<([CompareResult; 2], bool)> {
        let mut turns = 0;
        loop {
            let seat = state.turn as usize;
            let board = self.board(state, seat);
            let params = compare_hasty_params(&board, state.current_player());
            // while both seats pick the same play, the board, racks, and RNG
            // stay in step. The leave tables also agree once the bag empties.
            let result = if self.same_leaves || state.bag.is_empty() {
                let play = generator.best(&params)?;
                self.step(state, rng, play, &mut turns, 0)?
            } else {
                let [first, second] =
                    generator.best_for_two(&params, self.leaves.clone().ordered(seat), paired)?;
                if first != second {
                    mirrored.clone_from(state);
                    let mut mirrored_rng = rng.copy_state();
                    let result = self.tail(generator, state, rng, &first, turns, 0)?;
                    let other =
                        self.tail(generator, mirrored, &mut mirrored_rng, &second, turns, 1)?;
                    return Ok(([result, other], true));
                }
                self.step(state, rng, &first, &mut turns, 0)?
            };
            if let Some((first, second, turns, end)) = result {
                return Ok((
                    [
                        (first, second, turns, end.clone()),
                        (second, first, turns, end),
                    ],
                    false,
                ));
            }
        }
    }
}

#[inline(always)]
fn compare_hasty_params<'a, N: kwg::Node, L: kwg::Node>(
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

#[inline]
fn compare_seats<
    N: kwg::Node + Sync + Send + 'static,
    L: kwg::Node + Sync + Send + 'static,
    const LEAN: bool,
    const HASTY_ONLY: bool,
>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    arc_klv0: std::sync::Arc<klv::Klv<L>>,
    arc_klv1: std::sync::Arc<klv::Klv<L>>,
    CompareParams {
        num_game_pairs,
        seed,
        threads,
        sim_threads,
        p0_picker,
        p1_picker,
        p0_win_pct,
        p1_win_pct,
        p0_plies,
        p1_plies,
        p0_iters,
        p1_iters,
        turn_times,
        fuzz_by_bag,
        rollout_pool,
        preempty,
        p0_window,
        p1_window,
        p0_endgame,
        p1_endgame,
        positional,
        quiet,
    }: CompareParams,
) -> error::Returns<()> {
    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed)?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let num_threads = threads;
    let claimed_pairs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let finished_pairs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let reported_secs = std::sync::atomic::AtomicU64::new(0);
    let t0 = std::time::Instant::now();

    let winpct_p0 = match &p0_win_pct {
        Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
            make_reader(path)?,
        )?)),
        None => None,
    };
    let winpct_p1 = match &p1_win_pct {
        Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
            make_reader(path)?,
        )?)),
        None => None,
    };
    let winpct_p0 = winpct_p0.as_ref();
    let winpct_p1 = winpct_p1.as_ref();
    let dyn_ctx: Option<(census::MultisetLattice, census::AddTable, [Vec<i32>; 2])> =
        if [p0_picker.clone(), p1_picker.clone()]
            .iter()
            .any(|picker| matches!(picker, SeatPicker::Dynamic | SeatPicker::SimmerDynamicRoot))
            || rollout_pool.contains(&true)
        {
            let num_letters = game_config.alphabet().len() as usize;
            let rack_size = game_config.rack_size() as usize;
            census::check_letters(num_letters)?;
            let lat = census::MultisetLattice::new(num_letters, rack_size)?;
            let full_v_of = |picker: SeatPicker, pool: bool, klv: &klv::Klv<L>| match picker {
                SeatPicker::Dynamic | SeatPicker::SimmerDynamicRoot => full_rack_values(&lat, klv),
                SeatPicker::Simmer if pool => full_rack_values(&lat, klv),
                SeatPicker::Hasty | SeatPicker::Simmer | SeatPicker::Deft => Ok(Vec::new()),
            };
            let full_v = [
                full_v_of(p0_picker.clone(), rollout_pool[0], &arc_klv0)?,
                full_v_of(p1_picker.clone(), rollout_pool[1], &arc_klv1)?,
            ];
            let add = census::AddTable::new_with_threads(&lat, num_threads);
            Some((lat, add, full_v))
        } else {
            None
        };
    let dyn_ctx_ref = dyn_ctx.as_ref();
    let dyn_refs = dyn_ctx_ref.map(|(lat, add, full_v)| {
        [0, 1].map(|seat| klv::DynamicLeavesRef {
            lat,
            add,
            full_v: full_v[seat].as_slice(),
            min_keep: 0,
            take_kept: false,
        })
    });
    let seat_line = |picker: SeatPicker,
                     plies: usize,
                     iters: u64,
                     win_pct: Option<&str>,
                     window: i32,
                     endgame: Option<EndPicker>,
                     positional: Option<&str>| {
        let line = match picker {
            SeatPicker::Simmer | SeatPicker::SimmerDynamicRoot => format!(
                "{} ({iters} rollouts a move, {plies} plies each, win%={})",
                picker_name(picker),
                win_pct.unwrap_or("sigmoid"),
            ),
            SeatPicker::Deft => format!(
                "{} (of its moves within {} of its best equity, the one leaving the fewest bingo lanes; with the bag empty, the first that goes out and wins, else out in two; with two to a rack's worth in the bag, one leaving exactly one there)",
                picker_name(picker),
                equity::Equity::new(window),
            ),
            SeatPicker::Hasty | SeatPicker::Dynamic => picker_name(picker).to_string(),
        };
        let line = match positional {
            Some(path) => {
                format!("{line}; each move's equity with the positional term of {path} added")
            }
            None => line,
        };
        match endgame {
            None => line,
            Some(EndPicker::Hasty) => format!("{line}; once the bag is empty, hasty"),
            Some(EndPicker::Deft) => format!(
                "{line}; once the bag is empty, deft within {}",
                equity::Equity::new(window),
            ),
        }
    };
    writeln!(
        boxed_stdout_or_stderr(),
        "compare: {}p0 {}; p1 {}",
        if LEAN { "the lean arm; " } else { "" },
        seat_line(
            p0_picker.clone(),
            p0_plies,
            p0_iters,
            p0_win_pct.as_deref(),
            p0_window,
            p0_endgame.clone(),
            positional[0].as_ref().map(|(path, _)| path.as_str()),
        ),
        seat_line(
            p1_picker.clone(),
            p1_plies,
            p1_iters,
            p1_win_pct.as_deref(),
            p1_window,
            p1_endgame.clone(),
            positional[1].as_ref().map(|(path, _)| path.as_str()),
        ),
    )?;

    for (seat, _) in preempty
        .iter()
        .enumerate()
        .filter(|(_, mode)| !matches!(mode, move_picker::PreemptyMode::Off))
    {
        writeln!(
            boxed_stdout_or_stderr(),
            "compare: p{seat} values each move that empties the bag over every draw",
        )?;
    }

    for (seat, time) in turn_times.into_iter().enumerate() {
        if let Some(time) = time {
            writeln!(
                boxed_stdout_or_stderr(),
                "compare: p{seat} simmer decision budget {} ms",
                time.as_millis(),
            )?;
        }
    }

    let vocab = movegen::Vocab::new(
        &game_config,
        &kwg,
        if LEAN {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;
    let hasty = HASTY_ONLY.then(|| {
        let leaves = klv::LeavePair::new([&arc_klv0, &arc_klv1]);
        HastyCompare {
            game_config: &game_config,
            vocab: &vocab,
            leaves: leaves.clone(),
            same_leaves: leaves.same_values(),
        }
    });
    std::thread::scope(|s| -> error::Returns<()> {
        let mut thread_handles = Vec::new();
        for _ in 0..num_threads {
            let game_config = std::sync::Arc::clone(&game_config);
            let arc_klv0 = std::sync::Arc::clone(&arc_klv0);
            let arc_klv1 = std::sync::Arc::clone(&arc_klv1);
            let vocab = &vocab;
            let claimed_pairs = std::sync::Arc::clone(&claimed_pairs);
            let finished_pairs = std::sync::Arc::clone(&finished_pairs);
            let reported_secs = &reported_secs;
            let hasty = hasty.as_ref();
            let positional = &positional;
            #[cfg(not(target_family = "wasm"))]
            let preempty = &preempty;
            let dyn_refs = dyn_refs.clone();
            let (p0_picker, p1_picker) = (p0_picker.clone(), p1_picker.clone());
            let (p0_endgame, p1_endgame) = (p0_endgame.clone(), p1_endgame.clone());
            thread_handles.push(s.spawn(move || -> error::Returns<GamePairStats> {
                let mut generator = CompareMoveGenerator::<LEAN>::new(&game_config);
                let mut paired = movegen::PairedHasty::default();
                let mut filtered_movegen = move_filter::GenMoves::Unfiltered;
                let mut driver_p0 = seat_picker(
                    p0_picker,
                    &game_config,
                    vocab,
                    &arc_klv0,
                    SeatParams {
                        dynamic_leaves: dyn_refs.as_ref().map(|refs| refs[0].clone()),
                        turn_time: turn_times[0],
                        simmer_params: move_picker::SimmerParams {
                            num_sim_iters: p0_iters,
                            num_sim_plies: p0_plies,
                            sim_threads,
                            win_pct_table: winpct_p0,
                            quiet: true,
                            memory: None,
                        },
                        deft_window: p0_window,
                        positional: positional[0].as_ref().map(|(_, term)| term.copied()),
                    },
                );
                let mut driver_p1 = seat_picker(
                    p1_picker,
                    &game_config,
                    vocab,
                    &arc_klv1,
                    SeatParams {
                        dynamic_leaves: dyn_refs.as_ref().map(|refs| refs[1].clone()),
                        turn_time: turn_times[1],
                        simmer_params: move_picker::SimmerParams {
                            num_sim_iters: p1_iters,
                            num_sim_plies: p1_plies,
                            sim_threads,
                            win_pct_table: winpct_p1,
                            quiet: true,
                            memory: None,
                        },
                        deft_window: p1_window,
                        positional: positional[1].as_ref().map(|(_, term)| term.copied()),
                    },
                );
                let mut end_p0 = p0_endgame.map(|endgame| end_picker(endgame, p0_window));
                let mut end_p1 = p1_endgame.map(|endgame| end_picker(endgame, p1_window));
                let mut game_state = game_state::GameState::new(&game_config);
                let mut saved_game_state = game_state.clone();
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut stats = GamePairStats::new();
                let mut first_game_moves: Vec<movegen::Play> = Vec::new();
                // the board before the last move, for a sim to infer from
                // (hasty seats alone read neither it nor the move)
                let mut last_board = vec![0u8; game_state.board_tiles.len()];
                let mut last_bag = 0usize;
                let start_bag = (game_config.alphabet().num_tiles() as usize).saturating_sub(
                    game_config.num_players() as usize * game_config.rack_size() as usize,
                );
                // each seat's inference of its opponent, carried to its next,
                // and the tiles it has put back since, with the next carry's
                // buffer: emptied at the start of each game
                let mut carried = vec![Carried::default(); game_config.num_players() as usize];
                let mut put_back = vec![Vec::new(); game_config.num_players() as usize];
                let mut next_carried = Carried::default();

                let graphs = vocab;
                loop {
                    let pair_idx = claimed_pairs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if pair_idx >= num_game_pairs {
                        break;
                    }

                    let mut rng = GameRng::from_stream(seed, pair_idx);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    let (pair_results, pair_diverged) = if let Some(hasty) = hasty {
                        hasty.pair(
                            &mut generator,
                            &mut game_state,
                            &mut saved_game_state,
                            &mut rng,
                            &mut paired,
                        )?
                    } else {
                        saved_game_state.clone_from(&game_state);
                        let saved_rng = rng.copy_state();

                        let mut pair_diverged = false;
                        let mut pair_results =
                            [const { (0i32, 0i32, 0u32, game_state::CheckGameEnded::NotEnded) }; 2];

                        for game_in_pair in 0..2u8 {
                            if game_in_pair > 0 {
                                game_state.clone_from(&saved_game_state);
                                rng = saved_rng.copy_state();
                            }
                            let seat_swapped = game_in_pair != 0;
                            let mut num_turns = 0u32;
                            let mut last_play: Option<movegen::Play> = None;
                            carried.iter_mut().for_each(Carried::clear);
                            put_back.iter_mut().for_each(Vec::clear);
                            if !seat_swapped {
                                first_game_moves.clear();
                            }

                            let end_reason = loop {
                                let is_p0_seat = (game_state.turn == 0) != seat_swapped;
                                let board_snapshot = movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, if is_p0_seat { &arc_klv0 } else { &arc_klv1 });
                                let bag_empty = game_state.bag.is_empty();
                                let driver = if is_p0_seat {
                                    seat_driver(&mut driver_p0, &mut end_p0, bag_empty)
                                } else {
                                    seat_driver(&mut driver_p1, &mut end_p1, bag_empty)
                                };

                                if let move_picker::MovePicker::Simmer(simmer_driver) = &mut *driver
                                {
                                    // https://doi.org/10.1145/2714064.2660195
                                    // https://prng.di.unimi.it/splitmix64.c
                                    simmer_driver.reseed(census_mix64(
                                        seed.wrapping_add(census_mix64(
                                            pair_idx
                                                .wrapping_mul(0x9e3779b97f4a7c15)
                                                .wrapping_add(
                                                    u64::from(game_in_pair).wrapping_shl(40),
                                                )
                                                .wrapping_add(u64::from(num_turns)),
                                        )),
                                    ));
                                    if fuzz_by_bag[!is_p0_seat as usize] {
                                        simmer_driver.set_infer_fuzz(wolges::infer::fitted_fuzz(
                                            last_bag,
                                            start_bag,
                                            matches!(&last_play, Some(movegen::Play::Exchange { tiles }) if !tiles.is_empty()),
                                        ));
                                    }
                                    let klv_seat = !is_p0_seat as usize;
                                    if rollout_pool[klv_seat]
                                        && let Some((lat, add, full_v)) = dyn_ctx_ref
                                    {
                                        let mut pool =
                                            game_config.tiles_off_board(&game_state.board_tiles)?;
                                        game_config.take_rack(
                                            &mut pool,
                                            &game_state.current_player().rack,
                                        )?;
                                        let klv = if is_p0_seat { &arc_klv0 } else { &arc_klv1 };
                                        simmer_driver.set_rollout_klv(std::sync::Arc::new(
                                            rollout_pool_klv(
                                                lat,
                                                add,
                                                &full_v[klv_seat],
                                                klv,
                                                &pool,
                                            )?,
                                        ));
                                    }
                                }
                                let seat = game_state.turn as usize;
                                #[cfg(not(target_family = "wasm"))]
                                let mode = &preempty[!is_p0_seat as usize];
                                #[cfg(not(target_family = "wasm"))]
                                let preempty_turn = !matches!(mode, move_picker::PreemptyMode::Off)
                                    && wolges::preempty::applies(
                                        &game_config,
                                        game_state.bag.len(),
                                    );
                                #[cfg(target_family = "wasm")]
                                let preempty_turn = false;
                                let play = if matches!(driver, move_picker::MovePicker::Hasty)
                                    && !preempty_turn
                                {
                                    let params = compare_hasty_params(
                                        &board_snapshot,
                                        game_state.current_player(),
                                    );
                                    generator.best(&params)?
                                } else {
                                    let last =
                                        last_play.as_ref().map(|play| move_picker::LastMove {
                                            board_before: &last_board,
                                            play,
                                            held: Held::Kept(&carried[seat], &put_back[seat]),
                                        });
                                    #[cfg(not(target_family = "wasm"))]
                                    driver.pick_a_move_after_with_preempty(
                                        &mut filtered_movegen,
                                        &mut generator.general,
                                        &board_snapshot,
                                        &game_state,
                                        &game_state.current_player().rack,
                                        (last, &mut next_carried, mode),
                                    )?;
                                    #[cfg(target_family = "wasm")]
                                    driver.pick_a_move_after(
                                        &mut filtered_movegen,
                                        &mut generator.general,
                                        &board_snapshot,
                                        &game_state,
                                        &game_state.current_player().rack,
                                        (last, &mut next_carried),
                                    )?;
                                    std::mem::swap(&mut carried[seat], &mut next_carried);
                                    &generator.general.plays[0].play
                                };
                                put_back[seat].clear();
                                if let movegen::Play::Exchange { tiles } = play {
                                    put_back[seat].extend_from_slice(tiles);
                                }
                                last_board.copy_from_slice(&game_state.board_tiles);
                                last_bag = game_state.bag.len();
                                last_play = Some(play.clone());
                                if seat_swapped {
                                    if !pair_diverged
                                        && (num_turns as usize >= first_game_moves.len()
                                            || first_game_moves[num_turns as usize] != *play)
                                    {
                                        pair_diverged = true;
                                    }
                                } else {
                                    first_game_moves.push(play.clone());
                                }
                                game_state.play(&game_config, &mut rng, play)?;
                                num_turns += 1;
                                let end =
                                    game_state.check_game_ended(&game_config, &mut final_scores)?;
                                match end {
                                    game_state::CheckGameEnded::PlayedOut
                                    | game_state::CheckGameEnded::ZeroScores => break end,
                                    game_state::CheckGameEnded::NotEnded => {}
                                }
                                game_state.next_turn()?;
                            };

                            let (p0_score, p1_score) = if seat_swapped {
                                (final_scores[1], final_scores[0])
                            } else {
                                (final_scores[0], final_scores[1])
                            };
                            pair_results[game_in_pair as usize] =
                                (p0_score, p1_score, num_turns, end_reason);
                        }
                        if !pair_diverged && pair_results[0].2 != pair_results[1].2 {
                            pair_diverged = true;
                        }
                        (pair_results, pair_diverged)
                    };
                    for &(p0_score, p1_score, num_turns, ref end_reason) in &pair_results {
                        stats.add_game(p0_score, p1_score, num_turns, end_reason.clone(), pair_diverged);
                    }

                    if !quiet {
                        finished_pairs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let secs = t0.elapsed().as_secs();
                        let prev =
                            reported_secs.fetch_max(secs, std::sync::atomic::Ordering::Relaxed);
                        if secs > prev {
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs}s: {} pairs",
                                finished_pairs.load(std::sync::atomic::Ordering::Relaxed),
                            )
                            .ok();
                        }
                    }
                }

                for (timed, driver) in stats.timed.iter_mut().zip([&driver_p0, &driver_p1]) {
                    if let move_picker::MovePicker::Simmer(simmer) = driver {
                        *timed = simmer.timed_decisions();
                    }
                }
                Ok(stats)
            }));
        }

        let mut combined = GamePairStats::new();
        for handle in thread_handles {
            combined.merge(&handle.join().unwrap()?);
        }

        writeln!(std::io::stdout())?;
        for (seat, &(timed, without_rollouts)) in combined.timed.iter().enumerate() {
            if timed > 0 {
                writeln!(
                    std::io::stdout(),
                    "p{seat}'s simmer played its best root move with no rollout on {without_rollouts} of its {timed} timed decisions"
                )?;
            }
        }
        combined.print()?;

        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHEET_PLANS: &[(&[u64], &[usize], usize)] = &[
        (&[400, 100, 300], &[300, 300, 0], 300),
        (&[400, 300, 100], &[300, 100, 0], 300),
        (&[256, 256, 256, 256], &[256, 256, 256, 0], 256),
        (&[256, 512, 1024], &[1024, 1024, 0], 512),
        (&[256, 256, 256, 2048], &[2048, 2048, 2048, 0], 256),
        (&[200, 1000, 400, 300], &[1000, 400, 300, 0], 400),
        (&[200, 1000, 400, 700, 350], &[1000, 700, 700, 350, 0], 700),
        (&[256], &[0], 0),
    ];

    #[test]
    #[inline]
    fn census_sheet_reuse_plan_looks_past_the_next_generation() {
        for &(counts, want_live, want_len) in SHEET_PLANS {
            let (live_after, cache_len) = census_sheet_reuse_plan(counts).unwrap();
            assert_eq!(live_after, want_live, "live_after for {counts:?}");
            assert_eq!(cache_len, want_len, "cache_len for {counts:?}");
        }
    }

    #[test]
    #[inline]
    fn compare_reports_combine_by_their_blocks() {
        let two = "\
4000 games (2000 pairs):
  wins: 1993 (49.83%)  losses: 1988 (49.70%)  draws: 19 (0.47%)
WCMP_P0_PCT 50.0625
WCMP_GAMES 4000
WCMP_PAIRS 2000
WCMP_P0_WINS 1993
WCMP_P0_LOSSES 1988
WCMP_P0_DRAWS 19
WCMP_P0_SCORE 461.557750
WCMP_P1_SCORE 460.890250
20 games (10 pairs):
WCMP_P0_PCT 47.5000
WCMP_P0_WINS_PCT 45.0000
WCMP_GAMES 20
WCMP_P0_WINS 9
WCMP_P0_LOSSES 10
WCMP_P0_DRAWS 1
WCMP_P0_SCORE 400.000000
WCMP_P1_SCORE 402.000000
";
        let totals = CompareTotals::read(two.as_bytes()).unwrap();
        assert_eq!(
            (
                totals.reports,
                totals.p0_wins,
                totals.p0_losses,
                totals.p0_draws
            ),
            (2, 2002, 1998, 20)
        );
        assert!((totals.p0_score_sum - (461.55775 * 4000.0 + 400.0 * 20.0)).abs() < 1e-6);
        assert!((totals.p1_score_sum - (460.89025 * 4000.0 + 402.0 * 20.0)).abs() < 1e-6);
        // a block from before the counts were written, one whose counts are not
        // its games, and no block at all are each refused
        assert!(CompareTotals::read("WCMP_P0_PCT 50.0000\nWCMP_GAMES 2\n".as_bytes()).is_err());
        assert!(
            CompareTotals::read(
                "WCMP_P0_PCT 50.0000\nWCMP_GAMES 4\nWCMP_P0_WINS 1\nWCMP_P0_LOSSES 1\nWCMP_P0_DRAWS 1\nWCMP_P0_SCORE 1\nWCMP_P1_SCORE 1\n"
                    .as_bytes()
            )
            .is_err()
        );
        assert!(CompareTotals::read("no block here\n".as_bytes()).is_err());
    }

    #[test]
    #[inline]
    fn census_sheet_reuse_plan_never_reads_an_uncached_slot() {
        for &(counts, _, want_len) in SHEET_PLANS {
            let (live_after, cache_len) = census_sheet_reuse_plan(counts).unwrap();
            let mut cached = fash::MyHashSet::<usize>::default();
            let mut prior_max = 0usize;
            let mut high_water = 0usize;
            for (g, &n) in counts.iter().enumerate() {
                for b in 0..n as usize {
                    if b < prior_max {
                        assert!(
                            cached.contains(&b),
                            "{counts:?} gen {g} reuses slot {b} but it was never cached"
                        );
                    } else if b < live_after[g] {
                        cached.insert(b);
                        high_water = high_water.max(b + 1);
                    }
                }
                cached.retain(|&b| b < live_after[g]);
                prior_max = prior_max.max(n as usize);
            }
            assert!(
                high_water <= cache_len,
                "{counts:?} cached slot {high_water} past cache_len {cache_len}"
            );

            assert_eq!(high_water, want_len, "cache_len not tight for {counts:?}");
            assert!(
                cached.is_empty(),
                "{counts:?} kept sheets after the last gen"
            );
        }
    }

    #[test]
    #[inline]
    fn census_counts_only_the_full_racks_the_tiles_can_deal() {
        // three letters, racks of two; the tiles hold one of the first, two of
        // the second, and none of the third, so only {0,1} and {1,1} are dealt
        let lat = census::MultisetLattice::new(3, 2).unwrap();
        let mut cnt = vec![0u64; lat.len()];
        cnt[lat.rank(&[1, 1, 0]).unwrap() as usize] = 5;
        cnt[lat.rank(&[0, 2, 0]).unwrap() as usize] = 7;
        // a rack the tiles cannot deal, and a shorter one, are left out
        cnt[lat.rank(&[2, 0, 0]).unwrap() as usize] = 1;
        cnt[lat.rank(&[0, 1, 0]).unwrap() as usize] = 2;
        assert_eq!(least_full_rack_boards(&lat, &cnt, &[1, 2, 0]).unwrap(), 5);
        cnt[lat.rank(&[0, 2, 0]).unwrap() as usize] = 3;
        assert_eq!(least_full_rack_boards(&lat, &cnt, &[1, 2, 0]).unwrap(), 3);
    }

    #[test]
    #[inline]
    fn census_adds_boards_by_the_least_covered_racks_rate() {
        // covered: nothing to add
        assert_eq!(census_more_boards(2048, 500, 500, 16), 0);
        assert_eq!(census_more_boards(2048, 600, 500, 16), 0);
        // a quarter short: a quarter more
        assert_eq!(census_more_boards(2048, 400, 500, 16), 512);
        // far short, or never valued: at most as many again
        assert_eq!(census_more_boards(2048, 58, 500, 16), 2048);
        assert_eq!(census_more_boards(2048, 0, 500, 16), 2048);
        // at least one board a thread
        assert_eq!(census_more_boards(100, 499, 500, 16), 16);
    }

    #[test]
    #[inline]
    fn census_counts_the_multisets_the_tiles_can_make() {
        for (freqs, rack_size) in [
            (vec![2u8, 0, 3, 7], 5),
            (vec![1, 1, 1], 7),
            (vec![9, 2, 2, 4, 12], 7),
            (vec![0], 3),
        ] {
            let lat = census::MultisetLattice::new(freqs.len(), rack_size).unwrap();
            let mut tally = vec![0u8; freqs.len()];
            let held = (0..lat.len())
                .filter(|&idx| {
                    lat.unrank_into(idx, &mut tally).unwrap();
                    tally.iter().zip(&freqs).all(|(&c, &f)| c <= f)
                })
                .count();
            assert_eq!(
                census_possible_multisets(&freqs, rack_size),
                held,
                "{freqs:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn board_order_takes_every_board_once_the_emptiest_first() {
        for (from, to, span) in [
            (0, 0, 1),
            (0, 10, 1),
            (0, 256, 72),
            (8, 16, 5),
            (16, 32, 7),
            (3, 4, 9),
            (100, 300, 72),
        ] {
            let order = BoardOrder::new(from, to, span);
            let got = (0..to - from).map(|k| order.board(k)).collect::<Vec<_>>();
            let mut want = (from..to).collect::<Vec<_>>();
            want.sort_by_key(|&b| (b % span, b));
            assert_eq!(got, want, "{from}..{to} span {span}");
        }
    }

    #[test]
    #[inline]
    fn census_state_reads_back_as_written() {
        let st = CensusState {
            num_letters: 3,
            rack_size: 2,
            freqs: vec![1, 2, 0],
            seed: u64::MAX,
            gens: 4,
            leave: vec![0, -1500, 2500, i32::MIN, i32::MAX],
            exact: vec![0.0, -1500.25, 2500.0, f64::MIN_POSITIVE, 1e15],
            ever: vec![false, true, true, false, true],
        };
        let bytes = census_state_bytes(&st);
        // the letters, the rack size, three tiles' counts, the seed, the
        // generations, then five multisets
        assert_eq!(bytes.len(), 1 + 1 + 3 + 8 + 8 + 5 * (4 + 8 + 1));
        let back = census_state_from_bytes(&bytes, "state").unwrap();
        assert_eq!(
            (back.num_letters, back.rack_size, &back.freqs[..]),
            (3, 2, &[1, 2, 0][..])
        );
        assert_eq!((back.seed, back.gens), (st.seed, 4));
        assert_eq!(back.leave, st.leave);
        assert_eq!(
            back.exact.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            st.exact.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(back.ever, st.ever);
        // cut short, run on, or not a state at all: refused
        assert!(census_state_from_bytes(&bytes[..bytes.len() - 1], "state").is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(census_state_from_bytes(&longer, "state").is_err());
        let mut other = bytes.clone();
        other[0] ^= 1;
        assert!(census_state_from_bytes(&other, "state").is_err());
    }

    #[test]
    #[inline]
    fn census_centers_a_leave_on_the_boards_that_value_it() {
        let mut sums = [0, 0];
        let mut counts = [0, 0];
        assert_eq!(
            sum_census_board(&[30_000, 33_000], 0, true, &mut sums, &mut counts),
            2,
        );
        assert_eq!(
            sum_census_board(
                &[40_000, census::UNPLAYABLE.raw()],
                0,
                true,
                &mut sums,
                &mut counts
            ),
            0,
        );
        assert_eq!(sums, [0, 3_000]);
        assert_eq!(counts, [2, 1]);
    }

    #[test]
    #[inline]
    fn census_means_read_back_at_the_leaves_written() {
        // 3 letters, racks of 2: the empty multiset, 3 of 1 tile, and 6 of 2
        let lat = census::MultisetLattice::new(3, 2).unwrap();
        assert_eq!(
            (lat.size_start(1), lat.size_start(2), lat.len()),
            (1, 4, 10)
        );
        let mut ever = vec![false; lat.len()];
        for idx in [0, 1, 4, 9] {
            ever[idx] = true;
        }
        let exact = (0..lat.len())
            .map(|idx| idx as f64 * -1.25 + 0.1)
            .collect::<Vec<_>>();
        let bytes = census_means_bytes(&lat, &ever, &exact);
        // the empty multiset is no leave of a snapshot's
        assert_eq!(bytes.len(), 3 * 8);
        let mut back = vec![7.5; lat.len()];
        census_means_from_bytes(&lat, &ever, &bytes, &mut back, "means").unwrap();
        for idx in 0..lat.len() {
            let want = if idx != 0 && ever[idx] {
                exact[idx]
            } else {
                7.5
            };
            assert_eq!(back[idx].to_bits(), want.to_bits());
        }
        // cut short or run on: refused
        let short = &bytes[..bytes.len() - 1];
        assert!(census_means_from_bytes(&lat, &ever, short, &mut back, "means").is_err());
        let mut longer = bytes.clone();
        longer.extend_from_slice(&[0; 8]);
        assert!(census_means_from_bytes(&lat, &ever, &longer, &mut back, "means").is_err());
        assert_eq!(
            census_means_path("census-gen-6ae6-04.klv2"),
            "census-gen-6ae6-04.means"
        );
        assert_eq!(
            census_means_path("dir/census-gen-6ae6-04_1.klv2"),
            "dir/census-gen-6ae6-04_1.means"
        );
    }

    #[test]
    #[inline]
    fn pooling_keeps_value_and_count_together() {
        let mut m = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut m, &b"\x01"[..], 3000);
        pool_one(&mut m, &b"\x01"[..], 4000);
        let a = m.get(&b"\x01"[..]).unwrap();
        assert_eq!(a.count, 2);
        assert_eq!(a.millipoints, 7000);
    }

    #[test]
    #[inline]
    fn merging_thread_maps_keeps_every_sample() {
        let mut dst = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut dst, &b"\x01"[..], 3000);
        let mut src = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut src, &b"\x01"[..], 4000);
        pool_one(&mut src, &b"\x02"[..], 5000);
        merge_rack_map(&mut dst, &mut src);
        let a = dst.get(&b"\x01"[..]).unwrap();
        assert_eq!(a.count, 2);
        assert_eq!(a.millipoints, 7000);

        let b = dst.get(&b"\x02"[..]).unwrap();
        assert_eq!(b.count, 1);
        assert!(src.is_empty(), "merge_rack_map must drain the source");
    }

    #[test]
    #[inline]
    fn resuming_adds_a_summarys_samples_to_the_rack_map() {
        let game_config = game_config::make_english_game_config();
        let read = |input: &str, m: &mut fash::MyHashMap<bites::Bites, RackSum>| {
            read_summary_into(
                &game_config,
                csv::ReaderBuilder::new()
                    .has_headers(false)
                    .from_reader(input.as_bytes()),
                m,
            )
        };
        // the totals line is skipped; a rack in any order is the run's sorted
        // one, and its samples add to what the map holds
        let mut m = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut m, &[1, 5, 9, 14, 18, 19, 20][..], 2000);
        let summary = ",10.5,4\nAEINRST,6.5,2\nTSRNIEA,1.0,1\n?AEINST,3,1\n";
        assert_eq!(read(summary, &mut m).unwrap(), (4, 3));
        let a = m.get(&[1u8, 5, 9, 14, 18, 19, 20][..]).unwrap();
        assert_eq!(a.count, 4);
        assert_eq!(a.millipoints, 9500);
        let b = m.get(&[0u8, 1, 5, 9, 14, 19, 20][..]).unwrap();
        assert_eq!(b.count, 1);
        assert_eq!(b.millipoints, 3000);
        assert_eq!(m.len(), 2);
        // a rack that is not full, and a line short of its count, are refused
        assert!(read("AT,1,1\n", &mut m).is_err());
        assert!(read("AEINRST,1\n", &mut m).is_err());
    }

    #[test]
    #[inline]
    fn resummarizing_playability_keeps_each_words_losses_and_each_racks_once_a_run() {
        let resummarize = |input: &str| {
            let mut out = Vec::new();
            resummarize_summaries::<'p', _, _>(
                game_config::make_english_game_config(),
                csv::ReaderBuilder::new()
                    .has_headers(false)
                    .from_reader(input.as_bytes()),
                csv::Writer::from_writer(&mut out),
                true,
            )
            .map(|()| String::from_utf8(out).unwrap())
        };
        // two runs in which AT and TA share one rack: its loss is counted once
        // a run, and shown on both words
        let runs = ",3,4,6,7,8\nAT,2,3,4,7,5.5\nTA,1,1,2,7,2.5\n,1,1,1,2,1\nAT,1,1,1,2,1\n";
        assert_eq!(
            resummarize(runs).unwrap(),
            ",4.0,5,7.0,9.0,9.0\nAT,3.0,4,5.0,9.0,6.5\nTA,1.0,1,2.0,9.0,2.5\n"
        );
        // without losses, as before; a run with them and one without are
        // refused together
        assert_eq!(resummarize(",2,3\nAT,2,3\n").unwrap(), ",2.0,3\nAT,2.0,3\n");
        assert!(resummarize(",2,3\nAT,2,3\n,1,1,1,2,1\nAT,1,1,1,2,1\n").is_err());
        assert!(resummarize(",1,1,1,1\nAT,1,1,1,1\n").is_err());
    }

    #[test]
    #[inline]
    fn resummarizing_racks_adds_their_sums_exactly() {
        let mut out = Vec::new();
        resummarize_summaries::<'a', _, _>(
            game_config::make_english_game_config(),
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(&b",0.1,1\nAT,0.1,1\n,0.2,2\nAT,0.1,1\nAE,0.1,1\n"[..]),
            csv::Writer::from_writer(&mut out),
            true,
        )
        .unwrap();
        // in f64, 0.1 and 0.1 and 0.1 come to 0.30000000000000004
        assert_eq!(
            String::from_utf8(out).unwrap(),
            ",0.3,3\nAE,0.1,1\nAT,0.2,2\n"
        );
    }

    #[test]
    fn study_plays_its_games_under_every_rules() {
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
        let gaddawg = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let alphagrams = build::make_alphagrams(&words).unwrap();
        let alphadawg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &alphagrams,
        )
        .unwrap();
        let dir = format!(
            "{}/target/study_variants-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/playability");
        let classic = game_config::make_english_game_config();
        let spelled = |list: &[bites::Bites]| {
            list.iter()
                .enumerate()
                .map(|(i, word)| {
                    let word = word
                        .iter()
                        .map(|&t| (b'A' + t - 1) as char)
                        .collect::<String>();
                    format!("{word},0,{},{}.5,{}.25,{}.75\n", i + 1, i % 7, i % 5, i % 3)
                })
                .collect::<String>()
        };
        let joined = [&[1u8, 20, 1, 20][..], &[20, 15, 1, 20]]
            .iter()
            .map(|&word| word.into())
            .collect::<Vec<bites::Bites>>();
        let jumbled_joined = build::make_alphagrams(&joined).unwrap();
        for (rules, game_config, kwg_bytes, file, joins) in [
            ("classic", classic.clone(), &gaddawg, spelled(&words), None),
            (
                "jumbled",
                classic.jumbled(),
                &alphadawg,
                spelled(&alphagrams),
                None,
            ),
            (
                "woadwage",
                classic.woadwage(),
                &gaddawg,
                spelled(&[&words[..], &joined[..]].concat()),
                Some(&joined[0]),
            ),
            (
                "jumbled woadwage",
                classic.jumbled_woadwage(),
                &alphadawg,
                spelled(&[&alphagrams[..], &jumbled_joined[..]].concat()),
                Some(&jumbled_joined[0]),
            ),
        ] {
            std::fs::write(&path, file).unwrap();
            let kwg = kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap();
            let mut tally = vec![0u8; game_config.alphabet().len() as usize];
            let (mut found, mut spelled) = (Vec::new(), Vec::new());
            let mut key = vec![1u8, 5, 20];
            study_rack_words(
                &kwg,
                game_config.game_rules(),
                &key,
                (&mut tally, &mut spelled),
                &mut found,
            );
            found.sort_unstable();
            let want: Vec<bites::Bites> = match game_config.game_rules() {
                game_config::GameRules::Classic | game_config::GameRules::Woadwage => {
                    vec![
                        [1u8, 20, 5][..].into(),
                        [5, 1, 20][..].into(),
                        [5, 20, 1][..].into(),
                        [20, 5, 1][..].into(),
                    ]
                }
                game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => {
                    vec![key[..].into()]
                }
            };
            assert_eq!(found, want, "{rules}");
            if let Some(joined) = joins {
                key.clear();
                key.extend_from_slice(joined);
                key.sort_unstable();
                study_rack_words(
                    &kwg,
                    game_config.game_rules(),
                    &key,
                    (&mut tally, &mut spelled),
                    &mut found,
                );
                assert!(found.contains(joined), "{rules}");
                study_rack_words(
                    &kwg,
                    classic.game_rules(),
                    &key,
                    (&mut tally, &mut spelled),
                    &mut found,
                );
                assert!(!found.contains(joined), "{rules}");
            }
            assert!(tally.iter().all(|&n| n == 0), "{rules}");
            let study = |game_config: game_config::GameConfig| {
                study_results(
                    game_config,
                    kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                    read_klv(&classic, "-").unwrap(),
                    StudyParams {
                        playability: &path,
                        sizes: &[4],
                        num_pairs: 1,
                        seed: Some(1),
                        threads: 2,
                        quiet: true,
                    },
                )
                .unwrap()
            };
            let (rows, _, num_tasks) = study(game_config);
            assert_eq!(num_tasks, 4, "{rules}");
            assert_eq!(rows.len(), 4, "{rules}");
            for &(size, name, held, halves, games) in &rows {
                assert_eq!(games, 2, "{rules} {size} {name}");
                assert!(halves <= 2 * games, "{rules} {size} {name}");
                assert!(held > 0, "{rules} {size} {name}");
            }
            if rules != "classic" {
                let (classic_rows, _, _) = study(classic.clone());
                let halves = |rows: &StudyRows| rows.iter().map(|row| row.3).collect::<Vec<_>>();
                assert_ne!(halves(&rows), halves(&classic_rows), "{rules}");
            }
        }
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    #[inline]
    fn rack_words_finds_every_word_of_its_tiles() {
        // A, E, and T are 1, 5, and 20
        let mut words = [
            &[1u8, 20][..],
            &[20, 1],
            &[1, 20, 5],
            &[5, 1, 20],
            &[20, 5, 1],
        ]
        .iter()
        .map(|&word| word.into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap();
        let mut tally = [0u8; 27];
        let mut found = |key: &[u8]| {
            let mut found = Vec::new();
            rack_words(&kwg, key, &mut tally, &mut found);
            assert!(tally.iter().all(|&n| n == 0));
            found.iter().map(|word| word.to_vec()).collect::<Vec<_>>()
        };
        assert_eq!(found(&[1, 20]), [vec![1, 20], vec![20, 1]]);
        assert_eq!(
            found(&[1, 5, 20]),
            [vec![1, 20, 5], vec![5, 1, 20], vec![20, 5, 1]]
        );
        assert!(found(&[5, 5]).is_empty());
    }

    #[test]
    #[inline]
    fn parse_board_counts_expands_repeats() {
        assert_eq!(parse_board_counts("256").unwrap(), vec![256]);
        assert_eq!(
            parse_board_counts("100,200,200,300,500,500,500").unwrap(),
            vec![100, 200, 200, 300, 500, 500, 500]
        );

        assert_eq!(
            parse_board_counts("100,2x200,300,3x500").unwrap(),
            vec![100, 200, 200, 300, 500, 500, 500]
        );
        assert_eq!(
            parse_board_counts("4x256").unwrap(),
            vec![256, 256, 256, 256]
        );

        assert_eq!(
            parse_board_counts("100, 2x200").unwrap(),
            vec![100, 200, 200]
        );
        assert!(parse_board_counts("").is_err());
        assert!(parse_board_counts("abc").is_err());
        assert!(parse_board_counts("1,,2").is_err());
    }

    #[test]
    #[inline]
    fn per_rack_decompose_weights_by_mean_not_count() {
        let fv = Cumulate {
            equity: 10.0,
            count: 2,
        };

        let (eq, cnt) = decompose_contribution(&fv, 3);
        assert!((eq - 15.0).abs() < 1e-9); // (10/2) * 3
        assert_eq!(cnt, 3); // w only
    }

    #[test]
    #[inline]
    fn a_rack_never_sampled_adds_nothing_to_its_subracks() {
        let fv = Cumulate {
            equity: 0.0,
            count: 0,
        };
        assert_eq!(decompose_contribution(&fv, 3), (0.0, 0));
    }

    #[test]
    #[inline]
    fn leaves_from_no_sampled_rack_are_refused() {
        let summary = ",0,0\nAEINRST,0,0\n";
        let generated = generate_leaves::<_, _, false>(
            game_config::make_english_game_config(),
            csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(summary.as_bytes()),
            csv::Writer::from_writer(Vec::new()),
            true,
        );
        assert_eq!(
            generated.err().map(|e| e.to_string()).as_deref(),
            Some("no rack was sampled")
        );
    }

    #[test]
    #[inline]
    fn dynamic_leaves_of_a_pool_match_each_leave_drawn_alone() {
        let lat = census::MultisetLattice::new(4, 3).unwrap();
        let add = census::AddTable::new_with_threads(&lat, 1);
        let full_v = (0..lat.len() as i32)
            .map(|i| i * 7919 % 1000 - 500)
            .collect::<Vec<_>>();
        let pool = [1u8, 2, 0, 3];
        let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
        let value = dynamic_leaves_of_pool(&lat, &add, &full_v, &pool).unwrap();
        let mut tally = vec![0u8; lat.num_letters()];
        let mut checked = 0;
        for (idx, &got) in value.iter().enumerate() {
            lat.unrank_into(idx, &mut tally).unwrap();
            if tally.iter().zip(&pool).any(|(&s, &p)| s > p) {
                assert!(got.is_nan(), "{tally:?} does not fit the pool");
                continue;
            }
            let size: usize = tally.iter().map(|&c| c as usize).sum();
            let rest = pool
                .iter()
                .zip(&tally)
                .map(|(&p, &s)| p - s)
                .collect::<Vec<_>>();
            let draw = (lat.rack_size() - size).min(pool_size - size);
            let want = census::dynamic_leave_value(&lat, &add, &full_v, &rest, idx, draw).raw();
            assert!(
                (got - f64::from(want)).abs() <= 1.0,
                "{tally:?}: {got} against {want}"
            );
            checked += 1;
        }
        assert!(checked > 10, "only {checked} leaves fit the pool");
    }

    #[test]
    #[inline]
    fn each_tally_of_size_deals_every_multiset_once() {
        let avail = [2u8, 1, 1];
        let cap = [4usize, 2, 1, 0];
        let mut cur = [0u8; 3];
        let mut seen = Vec::new();
        each_tally_of_size(&avail, &cap, 0, 2, &mut cur, &mut |tally| {
            seen.push(tally.to_vec())
        });
        seen.sort_unstable();
        assert_eq!(
            seen,
            vec![vec![0, 1, 1], vec![1, 0, 1], vec![1, 1, 0], vec![2, 0, 0]]
        );
        assert_eq!(cur, [0, 0, 0]);
    }

    // a pool of AABC dealing racks of 2. Playing B scores 10 points, AB 12, AC
    // 7, and nothing else plays (scoring 0 when it can be exchanged instead);
    // keeping A is worth 1 point, C 3
    #[inline]
    fn weigh_racks_of_aabc(
        can_exchange: bool,
        tiles: MoveTiles<'_>,
        move_value: i32,
    ) -> Vec<(Vec<u8>, f64, i32)> {
        let lat = census::MultisetLattice::new(3, 2).unwrap();
        let ln_binom = LnBinom::new(4);
        // as infer_sheet_for leaves it: playing nothing is no entry
        let mut sheet = vec![if can_exchange { 0 } else { i32::MIN / 4 }; lat.len()];
        let mut leave = vec![0i32; lat.len()];
        sheet[lat.rank(&[0, 0, 0]).unwrap() as usize] = i32::MIN / 4;
        sheet[lat.rank(&[0, 1, 0]).unwrap() as usize] = 10_000;
        sheet[lat.rank(&[1, 1, 0]).unwrap() as usize] = 12_000;
        sheet[lat.rank(&[1, 0, 1]).unwrap() as usize] = 7_000;
        leave[lat.rank(&[1, 0, 0]).unwrap() as usize] = 1_000;
        leave[lat.rank(&[0, 0, 1]).unwrap() as usize] = 3_000;
        let is = InferSheet {
            lat: &lat,
            sheet: &sheet,
            leave: &leave,
            ln_binom: &ln_binom,
        };
        let mut got = Vec::new();
        weigh_racks(
            &is,
            &[2, 1, 1],
            tiles,
            move_value,
            1,
            &mut WeighScratch::new(),
            &mut |rank, ln_prior, gap, _| {
                got.push((lat.tally(rank as usize).unwrap(), ln_prior.exp(), gap))
            },
        );
        got.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        got
    }

    #[test]
    #[inline]
    fn a_reference_from_the_decisions_own_field_is_always_among_its_candidates() {
        let game_config = game_config::make_english_game_config();
        let mut words = [
            "AA", "AE", "AT", "TA", "EA", "ET", "TE", "IN", "NI", "IT", "TI", "ON", "NO", "TO",
            "OR", "RE", "ER", "ES", "SO", "OS", "AS", "IS", "SI", "AN", "NA", "EN", "NE", "ERA",
            "ATE", "EAT", "TEA", "TAN", "ANT", "NET", "TEN", "RAN", "ART", "RAT", "TAR", "SAT",
            "SET", "SIT", "TIN", "NIT", "ION", "TON", "NOT", "ORE", "ROE", "RES", "SEA", "TOE",
        ]
        .iter()
        .map(|word| word.bytes().map(|b| b - b'A' + 1).collect::<Vec<u8>>()[..].into())
        .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg = kwg::Kwg::<kwg::Node24>::from_bytes_alloc(
            &build::build_for_game(&game_config, &words).unwrap(),
        )
        .unwrap();
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let field = 3;
        let a = SimRecall {
            kwg: String::new(),
            klv: String::new(),
            positions: 6,
            seed: 1,
            iters: 32,
            field,
            reference_iters: 64,
            reference_field: field,
            lean: false,
        };
        let (game_config, kwg, klv) = (
            std::sync::Arc::new(game_config),
            std::sync::Arc::new(kwg),
            std::sync::Arc::new(klv),
        );
        let tally = sim_recall(&game_config, &kwg, &klv, &a, 1).unwrap();

        assert_eq!(tally.len(), 6);
        assert!(tally.iter().all(|one| one.in_field));
        assert_eq!(tally, sim_recall(&game_config, &kwg, &klv, &a, 1).unwrap());
    }

    #[test]
    #[inline]
    fn weigh_racks_finds_the_racks_a_placed_move_could_come_from() {
        // B played for 10: from BC (best: B, keeping C, 13) it gives up nothing;
        // from AB (best: AB, 12; the move keeps A, 11) it gives up 1. Of the 6
        // ways to deal 2 of AABC, 1 is BC and 2 are AB. Exchanging or not
        // changes nothing here.
        let got = weigh_racks_of_aabc(true, MoveTiles::Placed(&[0, 1, 0]), 10_000);
        assert_eq!(got.len(), 2);
        assert_eq!((&got[0].0[..], got[0].2), (&[0u8, 1, 1][..], 0));
        assert_eq!((&got[1].0[..], got[1].2), (&[1u8, 1, 0][..], 1_000));
        assert!((got[0].1 - 1.0 / 6.0).abs() < 1e-12);
        assert!((got[1].1 - 2.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            got,
            weigh_racks_of_aabc(false, MoveTiles::Placed(&[0, 1, 0]), 10_000)
        );
    }

    #[test]
    #[inline]
    fn weigh_racks_weighs_a_pass_against_each_racks_best_move() {
        // no exchanges: AA has no move, so its pass gives up nothing; AB gives
        // up AB (12), AC gives up AC (7), BC gives up B keeping C (13)
        let got = weigh_racks_of_aabc(false, MoveTiles::Placed(&[0, 0, 0]), 0);
        let racks: Vec<(&[u8], i32)> = got.iter().map(|g| (&g.0[..], g.2)).collect();
        assert_eq!(
            racks,
            vec![
                (&[0u8, 1, 1][..], 13_000),
                (&[1u8, 0, 1][..], 7_000),
                (&[1u8, 1, 0][..], 12_000),
                (&[2u8, 0, 0][..], 0),
            ]
        );
        // with exchanges, AA's best is exchanging one A to keep the other (1)
        let got = weigh_racks_of_aabc(true, MoveTiles::Placed(&[0, 0, 0]), 0);
        assert_eq!((&got[3].0[..], got[3].2), (&[2u8, 0, 0][..], 1_000));
    }

    #[test]
    #[inline]
    fn weigh_racks_weighs_every_rack_behind_an_exchange() {
        // one tile exchanged, the rest kept: AA keeps A (1, its best: gap 0);
        // AB keeps A (1) for 12; AC keeps C (3) for 7; BC keeps C (3) for 13
        let got = weigh_racks_of_aabc(true, MoveTiles::Exchanged(1), 0);
        let racks: Vec<(&[u8], i32)> = got.iter().map(|g| (&g.0[..], g.2)).collect();
        assert_eq!(
            racks,
            vec![
                (&[0u8, 1, 1][..], 10_000),
                (&[1u8, 0, 1][..], 4_000),
                (&[1u8, 1, 0][..], 11_000),
                (&[2u8, 0, 0][..], 0),
            ]
        );
        assert!((got.iter().map(|g| g.1).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn parse_infer_play_reads_a_move_whole_or_refuses_it() {
        let game_config = game_config::make_english_game_config();
        let kwg = std::sync::Arc::new(
            kwg::kbwg_from_bytes_alloc(kwg::EMPTY_KWG_BYTES.to_vec(), false).unwrap(),
        );
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let dim = game_config.board_layout().dim();
        let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        // QI across row 8 from column H
        board_tiles[dim.at_row_col(7, 7).unwrap()] = 17;
        board_tiles[dim.at_row_col(7, 8).unwrap()] = 9;
        let vocab_view = wolges::movegen::Vocab::bare(&kwg);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let read = |s: &str| parse_infer_play(&board_snapshot, s);
        let refused = |s: &str| read(s).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(matches!(
            read("8H QIS"),
            Ok(movegen::Play::Place { down: false, lane: 7, idx: 7, ref word, .. })
                if word[..] == [0, 0, 19]
        ));
        assert!(read("8H ..S").is_ok());
        assert!(read("8H QIX").is_ok());
        assert!(refused("8I IS").contains("leaves out a tile"));
        assert!(refused("8J S").contains("one-tile move"));
        assert!(refused("H8 Q.").contains("no tile under"));
        assert!(refused("H-128 QI").contains("is not a square"));
        assert!(refused("8+H QI").contains("is not a square"));
        assert!(refused("16A QI").contains("is not a square"));
        assert!(refused("8H QAS").contains("crosses another tile"));
        assert!(
            matches!(read("exch 3"), Ok(movegen::Play::Exchange { tiles }) if tiles.len() == 3)
        );
        assert!(refused("exch 8").contains("cannot exchange"));
    }

    #[test]
    #[inline]
    fn fit_log_likelihood_reads_the_true_rack_against_the_rest() {
        let buckets = [(0, 0.5), (1_000, 0.5)];
        let moves = [FitMove {
            at: (0, 0),
            buckets: (0, 2),
            true_prior: 0.5,
            true_gap: 0,
            num_short: 0,
            kind: MoveKind::Placed,
        }];
        let want = -(1.0 + (-1.0f64).exp()).ln();
        assert!((fit_log_likelihood(&moves, &buckets, 1.0) - want).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn equity_fuzz_refuses_nan_and_below_0_and_nothing_else() {
        for fuzz in [f64::NAN, f64::NEG_INFINITY, -1.0, -f64::MIN_POSITIVE] {
            assert!(equity_fuzz(fuzz).is_err(), "{fuzz} is taken");
        }
        for fuzz in [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            0.5,
            2.5,
            f64::MAX,
            f64::INFINITY,
        ] {
            assert!(equity_fuzz(fuzz).is_ok(), "{fuzz} is refused");
        }
    }

    #[test]
    #[inline]
    fn weigh_by_fuzz_at_0_keeps_the_racks_at_the_smallest_gap_alone() {
        // two racks tie at the smallest gap, half a point; one gives up a
        // thousandth of a point more
        let racks = [
            (0, 0.1f64.ln(), 500),
            (1, 0.2f64.ln(), 501),
            (2, 0.3f64.ln(), 500),
            (3, 0.4f64.ln(), 9_000),
        ];
        let weighed = weigh_by_fuzz(&racks, 0.0);
        let z: f64 = weighed.iter().map(|&(w, ..)| w).sum();
        for (&(w, prior, rank, gap), &(r, ln_prior, g)) in weighed.iter().zip(&racks) {
            assert_eq!((prior, rank, gap), (ln_prior.exp(), r, g));
            assert_eq!(w, if g == 500 { prior } else { 0.0 });
        }
        assert!((weighed[0].0 / z - 0.25).abs() < 1e-12);
        assert!((weighed[2].0 / z - 0.75).abs() < 1e-12);
        // a gap below 0 counts as 0, so it ties with 0
        let weighed = weigh_by_fuzz(
            &[
                (0, 0.1f64.ln(), -300),
                (1, 0.2f64.ln(), 1),
                (2, 0.3f64.ln(), 0),
            ],
            0.0,
        );
        let kept: Vec<f64> = weighed.iter().map(|&(w, ..)| w).collect();
        assert_eq!(kept, vec![weighed[0].1, 0.0, weighed[2].1]);
    }

    #[test]
    #[inline]
    fn weigh_by_fuzz_above_0_takes_exp_of_the_gap_over_fuzz() {
        let racks = [
            (0, 0.1f64.ln(), -300),
            (1, 0.2f64.ln(), 500),
            (2, 0.3f64.ln(), 2_345),
            (3, 0.4f64.ln(), 9_000),
        ];
        for points in [0.001, 0.5, 2.5, 1e6] {
            let weighed = weigh_by_fuzz(&racks, equity_fuzz(points).unwrap());
            for (&(w, prior, rank, gap), &(r, ln_prior, g)) in weighed.iter().zip(&racks) {
                assert_eq!((prior, rank, gap), (ln_prior.exp(), r, g));
                let fuzz = points * f64::from(equity::SCALE);
                assert_eq!(w, prior * (-f64::from(g.max(0)) / fuzz).exp());
            }
        }
    }

    #[test]
    #[inline]
    fn fit_log_likelihood_at_0_is_minus_infinity_past_the_smallest_gap() {
        let buckets = [(-300, 0.25), (0, 0.25), (1_000, 0.5)];
        let fit_move = |true_gap| FitMove {
            at: (0, 0),
            buckets: (0, 3),
            true_prior: 0.25,
            true_gap,
            num_short: 1,
            kind: MoveKind::Placed,
        };
        assert_eq!(
            fit_log_likelihood(&[fit_move(1_000)], &buckets, 0.0),
            f64::NEG_INFINITY
        );
        assert_eq!(
            fit_log_likelihood(&[fit_move(0), fit_move(1_000)], &buckets, 0.0),
            f64::NEG_INFINITY
        );
        // at the smallest gap, the true rack's share of the racks there
        assert!((fit_log_likelihood(&[fit_move(0)], &buckets, 0.0) - 0.5f64.ln()).abs() < 1e-12);
    }

    #[test]
    #[inline]
    fn an_empty_board_shows_its_star_and_the_stretches_through_it() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        let g = glance_at(&game_config, &board_tiles);
        // the star alone, a double word; its row and its column each hold the
        // stretches of 2 to 7 squares through it: 2 + 3 + ... + 7 = 27, of
        // which 7 have seven squares
        assert_eq!(
            (g.anchors, g.premium_anchors, g.word_premium_anchors),
            (1, 1, 1)
        );
        assert_eq!(
            (
                g.bingo_lanes,
                g.stretches,
                g.bingo_stretches,
                g.word_premium_stretches
            ),
            (2, 54, 14, 54)
        );
    }

    #[test]
    #[inline]
    fn board_after_puts_down_what_a_move_places_and_least_of_keeps_the_first() {
        let game_config = game_config::make_english_game_config();
        let dim = game_config.board_layout().dim();
        let mut board_tiles = vec![0u8; dim.rows as usize * dim.cols as usize];
        board_tiles[dim.at_row_col(7, 8).unwrap()] = 9;
        let mut after = Vec::new();
        board_after(
            &game_config,
            &board_tiles,
            &movegen::Play::Place {
                down: false,
                lane: 7,
                idx: 7,
                word: [17u8, 0, 19][..].into(),
                score: equity::Equity::new(0),
            },
            &mut after,
        );
        assert_eq!(
            (
                after[dim.at_row_col(7, 7).unwrap()],
                after[dim.at_row_col(7, 8).unwrap()],
                after[dim.at_row_col(7, 9).unwrap()]
            ),
            (17, 9, 19)
        );
        assert_eq!(after.iter().filter(|&&t| t != 0).count(), 3);
        assert_eq!(least_of(&[3.0, 1.0, 1.0, 2.0], |&x| x), 1);
        assert_eq!(least_of(&[] as &[f64], |&x| x), 0);
    }

    #[test]
    #[inline]
    fn a_seat_hands_over_to_its_end_picker_once_the_bag_is_empty() {
        type Picker<'a> = move_picker::MovePicker<'a, kwg::Node24, kwg::Node24>;
        let mut own: Picker = move_picker::MovePicker::Hasty;
        let mut end = Some(end_picker(EndPicker::Deft, 7));
        assert!(matches!(
            seat_driver(&mut own, &mut end, false),
            move_picker::MovePicker::Hasty
        ));
        assert!(matches!(
            seat_driver(&mut own, &mut end, true),
            move_picker::MovePicker::Deft(deft) if deft.window() == 7
        ));
        let mut end = Some(end_picker(EndPicker::Hasty, 7));
        let mut own: Picker = move_picker::MovePicker::Deft(move_picker::Deft::new(3, None));
        assert!(matches!(
            seat_driver(&mut own, &mut end, true),
            move_picker::MovePicker::Hasty
        ));
        let mut none: Option<Picker> = None;
        assert!(matches!(
            seat_driver(&mut own, &mut none, true),
            move_picker::MovePicker::Deft(deft) if deft.window() == 3
        ));
    }

    #[test]
    #[inline]
    fn a_seat_takes_a_window_when_ever_deft_and_is_hasty_only_when_never_otherwise() {
        let (hasty, deft) = (Some(EndPicker::Hasty), Some(EndPicker::Deft));
        for (picker, endgame, ever, throughout) in [
            (SeatPicker::Hasty, None, false, true),
            (SeatPicker::Hasty, hasty.clone(), false, true),
            (SeatPicker::Hasty, deft.clone(), true, false),
            (SeatPicker::Deft, None, true, false),
            (SeatPicker::Deft, hasty.clone(), true, false),
            (SeatPicker::Simmer, None, false, false),
            (SeatPicker::Simmer, deft, true, false),
            (SeatPicker::Dynamic, hasty, false, false),
        ] {
            let name = picker_name(picker.clone());
            assert_eq!(ever_deft(picker.clone(), endgame.clone()), ever, "{name}");
            assert_eq!(hasty_throughout(picker, endgame), throughout, "{name}");
        }
    }

    #[test]
    #[inline]
    fn a_board_file_holds_a_board_a_line_whatever_its_line_endings() {
        for text in ["A\nB\nC\n", "A\r\nB\r\nC\r\n", "A\rB\rC\r", "\nA\n\r\nB\rC"] {
            assert_eq!(
                board_lines(text).collect::<Vec<_>>(),
                ["A", "B", "C"],
                "{text:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn a_turns_tracked_move_best_matches_a_generation_shunning_its_racks() {
        // a made-up lexicon dense enough to give tied tops and shared racks
        let mut lex_rng = GameRng::from_stream(2, 0);
        let mut next = || lex_rng.next_u64();
        let mut words = Vec::<bites::Bites>::new();
        for len in 2..=5u32 {
            let keep = [0, 0, 400, 40, 4, 1][len as usize];
            for code in 0..26u64.pow(len) {
                if next() % 1000 < keep {
                    let mut w = Vec::new();
                    let mut c = code;
                    for _ in 0..len {
                        w.push((c % 26) as u8 + 1);
                        c /= 26;
                    }
                    words.push(w[..].into());
                }
            }
        }
        words.sort_unstable();
        words.dedup();
        let bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(bytes.to_vec(), false).unwrap());
        let klv = klv::Klv::<kwg::Node24>::empty().unwrap();
        let game_config = game_config::make_english_game_config();
        let vocab =
            wolges::movegen::Vocab::new(&game_config, &kwg, wolges::movegen::Tables::Anagrams)
                .unwrap();
        let mut losses = Losses::new(&game_config);
        let mut checker = move_filter::LimitedVocabChecker::new();
        let mut seeker = movegen::KurniaMoveGenerator::new(&game_config);
        let mut sorted = Vec::new();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut final_scores = vec![0; game_config.num_players() as usize];
        let (mut known, mut unknown) = (0, 0);
        for game in 0..20 {
            let mut rng = GameRng::from_stream(1, game);
            game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
            while !game_state.bag.is_empty() {
                game_state.players[game_state.turn as usize]
                    .rack
                    .sort_unstable();
                let board_snapshot = &movegen::BoardSnapshot::new(
                    &game_state.board_tiles,
                    &game_config,
                    &vocab,
                    &klv,
                );
                let params = movegen::GenMovesParams {
                    board_snapshot,
                    rack: &game_state.current_player().rack,
                    max_gen: 1,
                    num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::OnlyWhenForced,
                    dynamic_leaves: None,
                };
                let play = losses.play_turn(&params).unwrap();
                for (keys, best) in losses.tied_keys.iter().zip(losses.tied_best.iter()) {
                    let Some(best) = best.filter(|best| best.is_finite()) else {
                        unknown += 1;
                        continue;
                    };
                    if keys.is_empty() {
                        continue;
                    }
                    known += 1;
                    let mut shuns = |word: &[u8]| {
                        sorted.clear();
                        sorted.extend_from_slice(word);
                        sorted.sort_unstable();
                        keys.iter().any(|key| key[..] == sorted[..])
                    };
                    seeker
                        .gen_moves_filtered(
                            &params,
                            movegen::PlacePredicate::Dyn(
                                &mut |down: bool,
                                      lane: i8,
                                      idx: i8,
                                      word: &[u8],
                                      _score: equity::Equity| {
                                    checker.words_placed_are_ok(
                                        board_snapshot,
                                        down,
                                        lane,
                                        idx,
                                        word,
                                        |word: &[u8]| !shuns(word),
                                    )
                                },
                            ),
                            klv::AdjustLeave::Identity,
                            movegen::EquityPredicate::AcceptAll,
                        )
                        .unwrap();
                    assert_eq!(seeker.plays[0].equity, best, "game {game}");
                }
                game_state.play(&game_config, &mut rng, &play).unwrap();
                if !matches!(
                    game_state
                        .check_game_ended(&game_config, &mut final_scores)
                        .unwrap(),
                    game_state::CheckGameEnded::NotEnded
                ) {
                    break;
                }
                game_state.next_turn().unwrap();
            }
        }
        // both ways were taken
        assert!(
            known > 100 && unknown > 0,
            "{known} known, {unknown} unknown"
        );
    }

    #[test]
    fn a_resumed_census_passes_over_a_leave_longer_than_the_rack() {
        let leaves: [bites::Bites; 3] = [[1][..].into(), [1, 2][..].into(), [1, 2, 2][..].into()];
        let leaves_kwg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &leaves,
        )
        .unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&leaves_kwg);
        bytes.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
        for v in [1.0f32, 2.0, 3.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let resume_klv = klv::Klv::<kwg::Node22>::from_bytes_alloc(&bytes).unwrap();
        let lat = census::MultisetLattice::new(3, 2).unwrap();
        let mut leave_cur = lat.dense(0i32).unwrap();
        let mut ever = lat.dense(false).unwrap();
        resume_snapshot_leaves(
            &lat,
            &bytes,
            &resume_klv,
            2,
            &mut [0u8; 3],
            (&mut leave_cur, &mut ever),
        )
        .unwrap();
        assert_eq!(ever.iter().filter(|&&e| e).count(), 2);
        let at = |tally: &[u8]| leave_cur[lat.rank(tally).unwrap() as usize];
        assert_eq!(at(&[0, 1, 0]), equity::Points::new(1).scaled().raw());
        assert_eq!(at(&[0, 1, 1]), equity::Points::new(2).scaled().raw());
    }

    #[test]
    fn a_census_resumed_at_its_last_generation_runs_none() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 2,
            ..english
        });
        let leaves: [bites::Bites; 1] = [[1][..].into()];
        let leaves_kwg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &leaves,
        )
        .unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&leaves_kwg);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        let dir = format!(
            "{}/target/census_resume-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let snapshot = format!("{dir}/census-gen-6ae6-01.klv2");
        std::fs::write(&snapshot, &bytes).unwrap();
        let mut words = ["AE", "AT", "TA"]
            .iter()
            .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let klv = std::sync::Arc::new(klv::Klv::<kwg::Node24>::empty().unwrap());
        generate_census_leaves(
            game_config,
            kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
            klv.clone(),
            klv,
            CensusParams {
                board_counts: vec![1],
                seed: Some(1),
                threads: 1,
                resume: Some(snapshot.clone()),
                min_boards: 0,
                keep_state: false,
                continue_state: None,
                full: false,
                completion_weights: false,
                per_board_centering: false,
                quiet: true,
            },
        )
        .unwrap();
        std::fs::remove_file(&snapshot).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn a_continued_census_takes_another_seed() {
        assert_eq!(continued_seed(None, 5), 5);
        assert_eq!(continued_seed(Some(6), 5), 6);
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 2,
            ..english
        });
        let alphabet = game_config.alphabet();
        let lat = census::MultisetLattice::new(alphabet.len() as usize, 2).unwrap();
        let state = CensusState {
            num_letters: alphabet.len() as usize,
            rack_size: 2,
            freqs: (0..alphabet.len()).map(|t| alphabet.freq(t)).collect(),
            seed: 5,
            gens: 1,
            leave: vec![0; lat.len()],
            exact: vec![0.0; lat.len()],
            ever: vec![false; lat.len()],
        };
        let dir = format!(
            "{}/target/census_continue-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/census-state.bin");
        std::fs::write(&path, census_state_bytes(&state)).unwrap();
        let mut words: Vec<wolges::bites::Bites> = vec![[1u8, 20][..].into(), [20u8, 1][..].into()];
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let klv = std::sync::Arc::new(klv::Klv::<kwg::Node24>::empty().unwrap());
        let continued = generate_census_leaves(
            game_config,
            kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
            klv.clone(),
            klv,
            CensusParams {
                board_counts: Vec::new(),
                seed: Some(6),
                threads: 1,
                resume: None,
                min_boards: 0,
                keep_state: false,
                continue_state: Some(path.clone()),
                full: false,
                completion_weights: false,
                per_board_centering: false,
                quiet: true,
            },
        );
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        continued.unwrap();
    }

    #[test]
    fn openness_moves_takes_one_candidate() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 5,
            ..english
        });
        let mut words = ["AE", "AT", "EAT", "TEA", "ATE", "TA", "TE"]
            .iter()
            .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let dir = format!(
            "{}/target/openness_moves-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let kwg_path = format!("{dir}/words.kwg");
        std::fs::write(&kwg_path, &kwg_bytes).unwrap();
        // openness_moves itself, not run: run reaches every command, and its
        // codegen is the whole binary's
        let kwg = read_kwg(&game_config, &kwg_path, false).unwrap();
        let klv = read_klv(&game_config, "-").unwrap();
        openness_moves(
            game_config,
            kwg,
            klv,
            OpennessMovesParams {
                num_games: 1,
                seed: Some(1),
                threads: 1,
                window: 0,
                num_candidates: 1,
                quiet: true,
            },
        )
        .unwrap();
        std::fs::remove_file(&kwg_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn positional_fit_runs_on_a_board_with_no_premium_square() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            board_layout: board_layout::BoardLayout::new_static_from_text(
                "|     |\n|     |\n|     |\n|     |\n|     |\nstar 2 2\n",
            )
            .unwrap(),
            rack_size: 5,
            ..english
        });
        let mut words = ["AE", "AT", "EAT", "TEA", "ATE", "TA", "TE"]
            .iter()
            .map(|word| word.bytes().map(|c| c - b'A' + 1).collect::<Vec<u8>>()[..].into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let dir = format!(
            "{}/target/positional_fit-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let out = format!("{dir}/fit");
        positional_fit(
            game_config,
            kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
            klv::Klv::<kwg::Node24>::empty().unwrap(),
            PositionalFitParams {
                out: out.clone(),
                num_games: 1,
                seed: Some(1),
                num_seeds: 1,
                threads: 1,
                quiet: true,
            },
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            "# word multiplier, letter multiplier, reach, points\n"
        );
        std::fs::remove_file(&out).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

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

    #[test]
    fn harvest_boards_writes_the_same_boards_with_a_rack_table() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let game_config = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 5,
            ..english
        });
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
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let tiles = game_config.alphabet().len();
        let mut leaves = Vec::<bites::Bites>::new();
        for a in 0..tiles {
            leaves.push([a][..].into());
            for b in a..tiles {
                leaves.push([a, b][..].into());
            }
        }
        let leaves_kwg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &leaves,
        )
        .unwrap();
        let mut klv_bytes = Vec::new();
        klv_bytes.extend_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
        klv_bytes.extend_from_slice(&leaves_kwg);
        klv_bytes.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
        for v in 0..leaves.len() {
            klv_bytes.extend_from_slice(&((v % 9) as f32 - 4.0).to_le_bytes());
        }
        let dir = format!(
            "{}/target/harvest_boards-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let leaves_path = format!("{dir}/leaves.klv2");
        std::fs::write(&leaves_path, &klv_bytes).unwrap();
        let mut table = Vec::new();
        racks::RackTable::build(
            &read_klv(&game_config, &leaves_path).unwrap(),
            &game_config,
            1,
        )
        .unwrap()
        .write(&mut table)
        .unwrap();
        let racks_path = format!("{dir}/leaves.racks");
        std::fs::write(&racks_path, table).unwrap();
        let boards_path = format!("{dir}/boards");
        for lean in [false, true] {
            let boards = |racks: Option<&str>| {
                harvest_boards(
                    game_config.clone(),
                    kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                    read_klv_with_racks(&game_config, &leaves_path, racks).unwrap(),
                    &boards_path,
                    HarvestParams {
                        num_games: 4,
                        seed: 1,
                        stride: 1,
                        lean,
                        digest: false,
                        quiet: true,
                    },
                )
                .unwrap();
                std::fs::read_to_string(&boards_path).unwrap()
            };
            let walked = boards(None);
            assert!(walked.contains(char::is_alphabetic), "lean {lean}");
            assert_eq!(boards(Some(racks_path.as_str())), walked, "lean {lean}");
            harvest_boards(
                game_config.clone(),
                kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                read_klv_with_racks(&game_config, &leaves_path, None).unwrap(),
                &boards_path,
                HarvestParams {
                    num_games: 4,
                    seed: 1,
                    stride: 1,
                    lean,
                    digest: true,
                    quiet: true,
                },
            )
            .unwrap();
            let digest = std::fs::read_to_string(&boards_path).unwrap();
            let lines = walked.lines().count();
            assert_eq!(
                digest.split(" game-plies").next().unwrap(),
                format!(
                    "digest boards {lines} games 4 plies {} fnv1a64 {:016x}",
                    lines - 4,
                    fnv1a64(FNV1A64_OFFSET, walked.as_bytes()),
                ),
                "lean {lean}"
            );
            let game_plies = digest
                .trim_end()
                .split(" game-plies ")
                .nth(1)
                .unwrap()
                .split(' ')
                .map(|p| p.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(game_plies.len(), 4, "lean {lean}");
            assert_eq!(game_plies.iter().sum::<usize>(), lines - 4, "lean {lean}");
        }
        for path in [&boards_path, &racks_path, &leaves_path] {
            std::fs::remove_file(path).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn harvest_boards_plays_under_woadwage_rules() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let classic = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 5,
            ..english
        });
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
        let longest = words.iter().map(|w| w.len()).max().unwrap();
        let gaddawg = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let alphadawg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &build::make_alphagrams(&words).unwrap(),
        )
        .unwrap();
        let dir = format!(
            "{}/target/harvest_boards_woadwage-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let boards_path = format!("{dir}/boards");
        let boards = |game_config: &game_config::GameConfig, kwg_bytes: &[u8], lean, digest| {
            harvest_boards(
                game_config.clone(),
                kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                read_klv(game_config, "-").unwrap(),
                &boards_path,
                HarvestParams {
                    num_games: 4,
                    seed: 1,
                    stride: 1,
                    lean,
                    digest,
                    quiet: true,
                },
            )
            .unwrap();
            std::fs::read_to_string(&boards_path).unwrap()
        };
        let longest_run = |fen: &str| {
            let rows = fen
                .split('/')
                .map(|row| {
                    let mut cells = Vec::new();
                    let mut skip = 0usize;
                    for c in row.chars() {
                        if let Some(d) = c.to_digit(10) {
                            skip = skip * 10 + d as usize;
                        } else {
                            cells.resize(cells.len() + skip, false);
                            skip = 0;
                            cells.push(true);
                        }
                    }
                    cells.resize(cells.len() + skip, false);
                    cells
                })
                .collect::<Vec<_>>();
            let mut most = 0;
            for down in [false, true] {
                for a in 0..rows.len() {
                    let mut run = 0;
                    for b in 0..rows.len() {
                        if if down { rows[b][a] } else { rows[a][b] } {
                            run += 1;
                            most = most.max(run);
                        } else {
                            run = 0;
                        }
                    }
                }
            }
            most
        };
        let classic_digest = boards(&classic, &gaddawg, true, true);
        for (rules, game_config, kwg_bytes) in [
            ("woadwage", classic.woadwage(), &gaddawg),
            ("jumbled woadwage", classic.jumbled_woadwage(), &alphadawg),
        ] {
            let walked = boards(&game_config, kwg_bytes, true, false);
            assert!(
                walked.lines().map(longest_run).max().unwrap() > longest,
                "{rules}"
            );
            let digest = boards(&game_config, kwg_bytes, true, true);
            assert_ne!(digest, classic_digest, "{rules}");
            assert_eq!(
                boards(&game_config, kwg_bytes, false, false),
                walked,
                "{rules}"
            );
            assert_eq!(
                boards(&game_config, kwg_bytes, false, true),
                digest,
                "{rules}"
            );
        }
        std::fs::remove_file(&boards_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    fn each_mangling(
        seed: &[u8],
        rng: &mut rand_xoshiro::Xoshiro256PlusPlus,
        f: &mut impl FnMut(&[u8]),
    ) {
        for len in 0..=seed.len() {
            f(&seed[..len]);
        }
        let mut buf = seed.to_vec();
        for at in 0..buf.len() {
            for b in [0u8, 1, 0x7f, 0x80, 0xff, buf[at] ^ 1] {
                let was = buf[at];
                buf[at] = b;
                f(&buf);
                buf[at] = was;
            }
        }
        for _ in 0..seed.len() {
            let mut buf = seed[..rng.random_range(0..=seed.len())].to_vec();
            for _ in 0..rng.random_range(1..=buf.len().max(1)) {
                if let Some(at) = (!buf.is_empty()).then(|| rng.random_range(0..buf.len())) {
                    buf[at] = rng.random();
                }
            }
            f(&buf);
            let noise = (0..rng.random_range(0..=seed.len()))
                .map(|_| rng.random())
                .collect::<Vec<u8>>();
            f(&noise);
        }
    }

    #[test]
    fn readers_refuse_mangled_bytes_without_a_panic() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0);
        let mut words = [&[1u8, 20][..], &[5, 1, 20], &[20, 5, 1], &[1], &[3, 1, 20]]
            .iter()
            .map(|&word| word.into())
            .collect::<Vec<bites::Bites>>();
        words.sort_unstable();
        let kwg_bytes = build::build(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        assert!(kwg::Kwg::<kwg::Node22>::from_bytes_alloc(&kwg_bytes).is_ok());
        each_mangling(&kwg_bytes, &mut rng, &mut |b| {
            let _ = kwg::Kwg::<kwg::Node24>::from_bytes_alloc(b);
            let _ = kwg::Kwg::<kwg::Node22>::from_bytes_alloc(b);
        });

        let leaves_kwg = build::build(
            build::BuildContent::DawgOnly,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        let mut klv_bytes = Vec::new();
        klv_bytes.extend_from_slice(&((leaves_kwg.len() / 4) as u32).to_le_bytes());
        klv_bytes.extend_from_slice(&leaves_kwg);
        klv_bytes.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for v in 0..words.len() {
            klv_bytes.extend_from_slice(&(v as f32 - 2.5).to_le_bytes());
        }
        assert!(klv::Klv::<kwg::Node22>::from_bytes_alloc(&klv_bytes).is_ok());
        each_mangling(&klv_bytes, &mut rng, &mut |b| {
            let _ = klv::Klv::<kwg::Node24>::from_bytes_alloc(b);
            let _ = klv::Klv::<kwg::Node22>::from_bytes_alloc(b);
        });

        let mut acc = win_pct::WinPctAccumulator::new();
        for &v in &[-120, -40, -5, 0, 5, 40, 120] {
            acc.record(50, 7, 7, 0, v).unwrap();
            acc.record(80, 7, 6, 3, v / 2 + 3).unwrap();
        }
        let mut csv = Vec::new();
        acc.to_csv(&mut csv).unwrap();
        assert!(win_pct::WinPctTable::from_csv(&csv[..]).is_ok());
        each_mangling(&csv, &mut rng, &mut |b| {
            let _ = win_pct::WinPctTable::from_csv(b);
        });

        let lat = census::MultisetLattice::new(3, 2).unwrap();
        let st = CensusState {
            num_letters: 3,
            rack_size: 2,
            freqs: vec![2, 3, 4],
            seed: 7,
            gens: 2,
            leave: (0..lat.len() as i32).collect(),
            exact: (0..lat.len()).map(|i| i as f64 * 0.5).collect(),
            ever: (0..lat.len()).map(|i| i % 2 == 0).collect(),
        };
        let state_bytes = census_state_bytes(&st);
        assert!(census_state_from_bytes(&state_bytes, "state").is_ok());
        each_mangling(&state_bytes, &mut rng, &mut |b| {
            let _ = census_state_from_bytes(b, "state");
        });

        let mut tiles = String::from("?\t?\t2\t0\t0\t0\t0\n");
        for i in 1..5 {
            tiles.push_str(&format!("T{i}\tt{i}\t1\t{i}\t0\t0\t0\n"));
        }
        assert!(alphabet::Alphabet::new_static_from_text(&tiles).is_ok());
        each_mangling(tiles.as_bytes(), &mut rng, &mut |b| {
            let _ = alphabet::Alphabet::new_static_from_text(&String::from_utf8_lossy(b));
        });
    }

    #[test]
    fn a_resume_takes_no_part_file() {
        assert_eq!(
            census_snapshot_name("dir/census-gen-6ae6-04.klv2"),
            Some(("6ae6".to_owned(), 4))
        );
        let part = part_path("dir/census-gen-6ae6-04.klv2");
        assert_eq!(part, "dir/census-gen-6ae6-04.klv2.part");
        assert_eq!(census_snapshot_name(&part), None);
        assert_eq!(
            census_means_path("dir/census-gen-6ae6-04.klv2"),
            "dir/census-gen-6ae6-04.means"
        );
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
        assert!(!std::path::Path::new(&part_path(&path)).exists());
        assert!(!std::path::Path::new(&part_path(&got)).exists());
        std::fs::remove_file(&got).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn write_whole_steps_past_a_stale_part() {
        let dir = write_whole_dir("stale");
        let path = format!("{dir}/out");
        let part = part_path(&path);
        std::fs::write(&part, b"old").unwrap();
        let got = write_whole(&path, b"abc").unwrap();
        assert_eq!(got, format!("{dir}/out_1"));
        assert_eq!(std::fs::read(&got).unwrap(), b"abc");
        assert_eq!(std::fs::read(&part).unwrap(), b"old");
        assert!(!std::path::Path::new(&path).exists());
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
        assert!(!std::path::Path::new(&part_path(&path)).exists());
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn write_whole_claimed_steps_past_a_target_and_a_part() {
        let dir = write_whole_dir("claimed");
        let path = format!("{dir}/out.bin");
        let taken = format!("{dir}/out_1.bin");
        std::fs::write(&path, b"").unwrap();
        std::fs::write(part_path(&taken), b"old").unwrap();
        let got = write_whole_claimed(&path, b"abc").unwrap();
        assert_eq!(got, format!("{dir}/out_2.bin"));
        assert_eq!(std::fs::read(&got).unwrap(), b"abc");
        assert_eq!(std::fs::read(&path).unwrap(), b"");
        assert!(!std::path::Path::new(&part_path(&got)).exists());
        std::fs::remove_file(&got).unwrap();
        std::fs::remove_file(part_path(&taken)).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn every_count_of_a_field_divides_its_scale() {
        assert_eq!(every_count_divides(1), 1);
        assert_eq!(every_count_divides(4), 12);
        let scale = every_count_divides(move_picker::DEFT_FIELD);
        assert!((1..=move_picker::DEFT_FIELD as i64).all(|k| scale % k == 0));
    }

    #[test]
    fn a_fit_within_positions_finds_the_weights_its_rows_were_made_with() {
        let scale = every_count_divides(move_picker::DEFT_FIELD);
        let mut sums = WithinSums::new(3);
        let mut scratch = WithinScratch {
            column_sums: Vec::new(),
            nonzero: Vec::new(),
        };
        for position in 0..60i64 {
            let moves = 2 + position as usize % (move_picker::DEFT_FIELD - 1);
            let (mut xs, mut ys) = (Vec::new(), Vec::new());
            for i in 0..moves as i64 {
                let (a, b) = ((i * 7 + position) % 5, (i * i + 2 * position) % 4);
                xs.extend([a, b, position]);
                ys.push(1000 * position + 2 * a - 3 * b);
            }
            sums.add_position(&xs, &ys, scale, &mut scratch);
        }
        let fit = fit_within(&sums, scale).unwrap();
        assert!((fit.weights[0] - 2.0).abs() < 1e-9, "{}", fit.weights[0]);
        assert!((fit.weights[1] + 3.0).abs() < 1e-9, "{}", fit.weights[1]);
        assert_eq!((fit.weights[2], fit.varies[2]), (0.0, false));
        let mut orders = (WithinSums::new(3), WithinSums::new(3));
        orders
            .0
            .add_position(&[1, 0, 0, 0, 1, 0], &[5, 7], scale, &mut scratch);
        orders
            .1
            .add_position(&[0, 1, 0, 1, 0, 0], &[7, 5], scale, &mut scratch);
        assert!(orders.0.xx == orders.1.xx && orders.0.xy == orders.1.xy);
    }

    #[test]
    #[inline]
    fn rollout_pool_leaves_are_the_pools_dynamic_leaves() {
        let lat = census::MultisetLattice::new(4, 3).unwrap();
        let add = census::AddTable::new_with_threads(&lat, 1);
        let made = |idx: usize| (idx as i64 * 7919 % 1000 - 500) as f64 * 10.0;
        let (bin, _) = census_klv2_bytes(&lat, &made, 0.0, &|_| true, true).unwrap();
        let klv = klv::kbwg_from_bytes_alloc(bin).unwrap();
        let full_v = full_rack_values(&lat, &klv).unwrap();
        let pool = [1u8, 2, 0, 3];
        let value = dynamic_leaves_of_pool(&lat, &add, &full_v, &pool).unwrap();
        let baseline = value[0];
        assert!(baseline.is_finite());
        let pooled = rollout_pool_klv(&lat, &add, &full_v, &klv, &pool).unwrap();
        let (mut drawn, mut own) = (0, 0);
        klv.for_each_tally_leave(4, |tally, leave| {
            let ridx = lat.rank(tally).unwrap() as usize;
            let got = pooled.leave_value_from_tally(tally).raw();
            if value[ridx].is_finite() {
                assert_eq!(got, (value[ridx] - baseline).round() as i32, "{tally:?}");
                drawn += 1;
            } else {
                assert_eq!(got, leave, "{tally:?} does not fit the pool");
                own += 1;
            }
        });
        assert!(drawn > 10 && own > 0, "{drawn} drawn, {own} own");
    }
}
