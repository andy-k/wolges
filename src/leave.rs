// Copyright (C) 2020-2026 Andy Kurnia.

use super::glance::{BoardOpenness, Glance, OpennessScratch, exact_openness, glance_at};
use super::infer::{
    BoardPhase, Carried, Held, InferLeaves, InferSheet, LnBinom, MoveTiles, SpellPool, SpellTables,
    WeighScratch, bag_size, equity_fuzz, infer_sheet_for, move_tiles_and_value, weigh_by_fuzz,
    weigh_racks,
};
use super::simmer::{self, CopyState};
use super::{
    alphabet, bites, board_layout, build, census, display, endgame, equity, error, fash,
    game_config, game_state, klv, kwg, move_filter, move_picker, movegen, parallelism, prob, racks,
    stats, text, win_pct,
};
use rand::prelude::*;
use std::fmt::Write;
use std::io::Write as _;
use std::str::FromStr;

use super::game_args;
use super::game_kind::{Arms, GameKind, ScorerOf, Words};
use super::leave_shared::{
    GameRng, RunSeed, boxed_stdout_or_stderr, claim_output_path, compare_hasty_params,
    lexicon_holds, make_reader, make_writer, read_klv, read_kwg, run_stamp, seed_or_random,
    use_writer, write_whole, write_whole_by,
};
use super::move_picker::{BotArgs, BotChallenge, BotTables, EndPicker, PlayerPicker, picker_name};
use super::movegen::{BestMove, Moves};
use super::play_scorer::Scores;
use super::streams::{Streams, census_mix64};

static BASE62: &[u8; 62] = b"\
0123456789\
ABCDEFGHIJKLMNOPQRSTUVWXYZ\
abcdefghijklmnopqrstuvwxyz\
";

// a game's walk for one best move
type BestOf<K> = <<K as GameKind>::Moves as movegen::Moves>::Best;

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

// where a player's rack table comes from: a .krt the racks command wrote, or
// the player's leaves
#[derive(PartialEq)]
enum RackSource<'a> {
    File(&'a str),
    Build,
}

// a player's own file, else its own build, else the file both players' take,
// else the build both take
#[inline]
fn rack_source<'a>(
    own_file: Option<&'a str>,
    own_build: bool,
    file: Option<&'a str>,
    build: bool,
) -> Option<RackSource<'a>> {
    own_file
        .map(RackSource::File)
        .or(own_build.then_some(RackSource::Build))
        .or(file.map(RackSource::File))
        .or(build.then_some(RackSource::Build))
}

// as read_klv_pair, and with a rack table for each player that has a source,
// racks0 player 0's and racks1 player 1's. Players that read the same leaves
// with the same table (or none) share them, as read_klv_pair shares leaves
#[inline]
fn read_klv_pair_with_racks(
    game_config: &game_config::GameConfig,
    path0: &str,
    path1: &str,
    racks0: Option<RackSource>,
    racks1: Option<RackSource>,
    threads: usize,
) -> error::Returns<KlvPair> {
    if racks0.is_none() && racks1.is_none() {
        return read_klv_pair(game_config, path0, path1);
    }
    let same = path1 == path0 && racks1 == racks0;
    let klv0 = std::sync::Arc::new(read_klv_with_racks(game_config, path0, racks0, threads)?);
    let klv1 = if same {
        std::sync::Arc::clone(&klv0)
    } else {
        std::sync::Arc::new(read_klv_with_racks(game_config, path1, racks1, threads)?)
    };
    Ok((klv0, klv1))
}

#[inline]
fn read_klv_with_racks(
    game_config: &game_config::GameConfig,
    path: &str,
    racks: Option<RackSource>,
    threads: usize,
) -> error::Returns<klv::Klv<kwg::Node24>> {
    let klv = read_klv(game_config, path)?;
    Ok(match racks {
        None => klv,
        Some(RackSource::File(racks)) => {
            let krt = super::whole_file::read_whole(racks)?;
            racks::RackTable::check_krt(&krt, game_config.alphabet().len())
                .map_err(|e| format!("{}: {e}", error::ShellWord(racks)))?;
            let table = racks::RackTable::from_krt(&klv, &krt);
            klv.with_racks(table)
        }
        Some(RackSource::Build) => {
            let table = racks::RackTable::from_klv(&klv, game_config, threads)?;
            klv.with_racks(table)
        }
    })
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(arg(crate::twin!(no_games_log, "logs")))]
#[command(arg(crate::twin!(racks_build, "no-krt-build")))]
#[command(arg(crate::twin!(racks0_build, "no-p1-krt-build")))]
#[command(arg(crate::twin!(racks1_build, "no-p2-krt-build")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct SelfPlay<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV1", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(value_name = "KLV2", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(
        long,
        value_name = "N",
        help = "number the first game N, so that runs splitting one run's games play the same games [default: 0]"
    )]
    first_game: Option<u64>,
    #[arg(
        long,
        default_value_t = 0,
        help = "keep playing until every rack has this many samples (summarizing commands only); to reproduce such a run, use the same --threads"
    )]
    min_samples: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        value_name = "SUMMARY",
        help = "start from this summary's samples, which count toward min_samples and are written out with the new ones; give the run a seed of its own (summarizing commands only)"
    )]
    resume: Option<String>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: both players', each but where --p1-krt or --p2-krt names its own"
    )]
    racks: Option<String>,
    #[arg(
        long = "p1-krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: player 1's"
    )]
    racks0: Option<String>,
    #[arg(
        long = "p2-krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: player 2's"
    )]
    racks1: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: both players', each but where --p1-krt-build or --p2-krt-build gives its own"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long = "p1-krt-build",
        conflicts_with = "racks0",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: player 1's"
    )]
    #[arg(overrides_with = "racks0_build_twin")]
    racks0_build: bool,
    #[arg(
        long = "p2-krt-build",
        conflicts_with = "racks1",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: player 2's"
    )]
    #[arg(overrides_with = "racks1_build_twin")]
    racks1_build: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
    #[arg(
        long = "no-logs",
        help = "write no games-log-... file, a line a game; the progress lines still count the games"
    )]
    #[arg(overrides_with = "no_games_log_twin")]
    no_games_log: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(arg(crate::twin!(racks_build, "no-krt-build")))]
#[command(arg(crate::twin!(racks0_build, "no-p1-krt-build")))]
#[command(arg(crate::twin!(racks1_build, "no-p2-krt-build")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Gilles<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV1", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(value_name = "KLV2", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(
        long,
        value_name = "N",
        help = "at each snapshot, draw this many groups and keep the least likely"
    )]
    draws: std::num::NonZeroU32,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "after the games, value the racks still short of this many samples on further games' snapshots until none is; to reproduce such a run, use the same --threads"
    )]
    min_samples: u64,
    #[arg(
        long,
        value_name = "SUMMARY",
        help = "start from this summary's samples, which count toward --min-samples and are written out with the new ones; give the run a seed of its own"
    )]
    resume: Option<String>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: both players', each but where --p1-krt or --p2-krt names its own"
    )]
    racks: Option<String>,
    #[arg(
        long = "p1-krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: player 1's"
    )]
    racks0: Option<String>,
    #[arg(
        long = "p2-krt",
        value_name = "FILE",
        help = "the rack table the players' leaves make (leave racks), read for each full rack in place of walking the leaves: player 2's"
    )]
    racks1: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: both players', each but where --p1-krt-build or --p2-krt-build gives its own"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long = "p1-krt-build",
        conflicts_with = "racks0",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: player 1's"
    )]
    #[arg(overrides_with = "racks0_build_twin")]
    racks0_build: bool,
    #[arg(
        long = "p2-krt-build",
        conflicts_with = "racks1",
        help = "make the rack table the players' leaves make (leave racks) from them at the start in place of reading one: player 2's"
    )]
    #[arg(overrides_with = "racks1_build_twin")]
    racks1_build: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(full, "no-full")))]
#[command(arg(crate::twin!(completion_weights, "no-completion-weights")))]
#[command(arg(crate::twin!(per_board_centering, "no-per-board-centering")))]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Census<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV1", help = "player 1's leaves (- for none)")]
    leave0: String,
    #[arg(value_name = "KLV2", help = "player 2's leaves (- for none)")]
    leave1: String,
    #[arg(
        value_name = "RECIPE",
        help = "boards per generation, for example 3x256,2048"
    )]
    boards: String,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help = "keep the last generation sampling boards until every full rack drawable from the tiles is valued on N boards; to reproduce such a run, use the same --threads"
    )]
    min_boards: u64,
    #[arg(
        long,
        help = "also write the full-length leaves (what dynamic leaves read)"
    )]
    #[arg(overrides_with = "full_twin")]
    full: bool,
    #[arg(
        long,
        help = "weight racks by draws from each board's unseen tiles after setting aside the kept leave"
    )]
    #[arg(overrides_with = "completion_weights_twin")]
    completion_weights: bool,
    #[arg(
        long,
        help = "subtract each board's fresh-rack mean before averaging leaves"
    )]
    #[arg(overrides_with = "per_board_centering_twin")]
    per_board_centering: bool,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
struct Racks {
    #[arg(help = "the leaves")]
    klv: String,
    #[arg(
        help = "the .krt to write (- for stdout), about 313 MB for an English bag of 100 and racks of 7"
    )]
    out: String,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(p0_rollout_pool, "no-p1-rollout-pool")))]
#[command(arg(crate::twin!(p1_rollout_pool, "no-p2-rollout-pool")))]
#[command(arg(crate::twin!(p0_preempty, "no-p1-preempty")))]
#[command(arg(crate::twin!(p1_preempty, "no-p2-preempty")))]
#[command(arg(crate::twin!(p0_preempty_final, "no-p1-preempty-final")))]
#[command(arg(crate::twin!(p1_preempty_final, "no-p2-preempty-final")))]
#[command(arg(crate::twin!(p0_to_win, "no-p1-to-win")))]
#[command(arg(crate::twin!(p1_to_win, "no-p2-to-win")))]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(arg(crate::twin!(racks_build, "no-krt-build")))]
#[command(arg(crate::twin!(racks0_build, "no-p1-krt-build")))]
#[command(arg(crate::twin!(racks1_build, "no-p2-krt-build")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Compare<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV1", help = "player 1's leaves (- for none)")]
    klv0: String,
    #[arg(value_name = "KLV2", help = "player 2's leaves (- for none)")]
    klv1: String,
    #[arg(help = "the game pairs to play")]
    pairs: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "read a full rack's subracks' order from this .krt the racks command wrote from the players' leaves: both players'"
    )]
    racks: Option<String>,
    #[arg(
        long = "p1-krt",
        value_name = "FILE",
        help = "read a full rack's subracks' order from this .krt the racks command wrote from the players' leaves: player 1's"
    )]
    racks0: Option<String>,
    #[arg(
        long = "p2-krt",
        value_name = "FILE",
        help = "read a full rack's subracks' order from this .krt the racks command wrote from the players' leaves: player 2's"
    )]
    racks1: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make a full rack's subracks' order from the players' leaves at the start in place of reading it from a file: both players'"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long = "p1-krt-build",
        conflicts_with = "racks0",
        help = "make a full rack's subracks' order from the players' leaves at the start in place of reading it from a file: player 1's"
    )]
    #[arg(overrides_with = "racks0_build_twin")]
    racks0_build: bool,
    #[arg(
        long = "p2-krt-build",
        conflicts_with = "racks1",
        help = "make a full rack's subracks' order from the players' leaves at the start in place of reading it from a file: player 2's"
    )]
    #[arg(overrides_with = "racks1_build_twin")]
    racks1_build: bool,
    #[arg(
        long = "p1-picker",
        value_name = "PICKER",
        value_enum,
        default_value_t = PlayerPicker::Hasty,
        help = "how player 1 picks its moves"
    )]
    p0_picker: PlayerPicker,
    #[arg(
        long = "p2-picker",
        value_name = "PICKER",
        value_enum,
        default_value_t = PlayerPicker::Hasty,
        help = "how player 2 picks its moves"
    )]
    p1_picker: PlayerPicker,
    #[arg(
        long = "p1-winpct",
        value_name = "TABLE",
        help = "player 1 reads unfinished games' win chances from this win% table"
    )]
    p0_win_pct: Option<String>,
    #[arg(
        long = "p2-winpct",
        value_name = "TABLE",
        help = "player 2 reads unfinished games' win chances from this win% table"
    )]
    p1_win_pct: Option<String>,
    #[arg(
        long = "p1-plies",
        value_name = "PLIES",
        default_value_t = move_picker::DEFAULT_NUM_SIM_PLIES as u8,
        help = "the moves player 1's simmer plays out after each candidate"
    )]
    p0_plies: u8,
    #[arg(
        long = "p2-plies",
        value_name = "PLIES",
        default_value_t = move_picker::DEFAULT_NUM_SIM_PLIES as u8,
        help = "the moves player 2's simmer plays out after each candidate"
    )]
    p1_plies: u8,
    #[arg(
        long = "p1-iters",
        value_name = "ITERS",
        default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS,
        help = "the rollouts player 1's simmer makes for each move it picks"
    )]
    p0_iters: u64,
    #[arg(
        long = "p2-iters",
        value_name = "ITERS",
        default_value_t = move_picker::DEFAULT_NUM_SIM_ITERS,
        help = "the rollouts player 2's simmer makes for each move it picks"
    )]
    p1_iters: u64,
    #[arg(
        long = "p1-time-ms",
        value_name = "MS",
        help = "the time player 1's simmer may take for each move it picks, and its solve once the bag is empty, in ms"
    )]
    p0_time_ms: Option<std::num::NonZeroU64>,
    #[arg(
        long = "p2-time-ms",
        value_name = "MS",
        help = "the time player 2's simmer may take for each move it picks, and its solve once the bag is empty, in ms"
    )]
    p1_time_ms: Option<std::num::NonZeroU64>,
    #[arg(
        long = "p1-rollout-pool",
        help = "player 1's simmer values its rollouts' leaves by drawing from the tiles unseen at its decision (needs a --full table)"
    )]
    #[arg(overrides_with = "p0_rollout_pool_twin")]
    p0_rollout_pool: bool,
    #[arg(
        long = "p2-rollout-pool",
        help = "player 2's simmer values its rollouts' leaves by drawing from the tiles unseen at its decision (needs a --full table)"
    )]
    #[arg(overrides_with = "p1_rollout_pool_twin")]
    p1_rollout_pool: bool,
    #[arg(
        long = "p1-preempty",
        help = "player 1 values each move that empties the bag over every draw, less the opponent's best out play then"
    )]
    #[arg(overrides_with = "p0_preempty_twin")]
    p0_preempty: bool,
    #[arg(
        long = "p2-preempty",
        help = "player 2 values each move that empties the bag over every draw, less the opponent's best out play then"
    )]
    #[arg(overrides_with = "p1_preempty_twin")]
    p1_preempty: bool,
    #[arg(
        long = "p1-preempty-final",
        help = "use the pre-empty pick for player 1's final simmer pick too"
    )]
    #[arg(overrides_with = "p0_preempty_final_twin")]
    p0_preempty_final: bool,
    #[arg(
        long = "p2-preempty-final",
        help = "use the pre-empty pick for player 2's final simmer pick too"
    )]
    #[arg(overrides_with = "p1_preempty_final_twin")]
    p1_preempty_final: bool,
    #[arg(
        long = "p1-to-win",
        help = "player 1's simmer plays for the most wins, then the best mean spread"
    )]
    #[arg(overrides_with = "p0_to_win_twin")]
    p0_to_win: bool,
    #[arg(
        long = "p2-to-win",
        help = "player 2's simmer plays for the most wins, then the best mean spread"
    )]
    #[arg(overrides_with = "p1_to_win_twin")]
    p1_to_win: bool,
    #[arg(
        long = "p1-window",
        value_name = "POINTS",
        help = "player 1, when deft, takes among its moves within POINTS of its best the one leaving the fewest bingo lanes [default: 1]"
    )]
    p0_window: Option<f64>,
    #[arg(
        long = "p2-window",
        value_name = "POINTS",
        help = "player 2, when deft, takes among its moves within POINTS of its best the one leaving the fewest bingo lanes [default: 1]"
    )]
    p1_window: Option<f64>,
    #[arg(
        long = "p1-positional",
        value_name = "FILE",
        help = "player 1 adds to each of its moves' equity the positional term of this values file"
    )]
    p0_positional: Option<String>,
    #[arg(
        long = "p2-positional",
        value_name = "FILE",
        help = "player 2 adds to each of its moves' equity the positional term of this values file"
    )]
    p1_positional: Option<String>,
    #[arg(
        long = "p1-endgame",
        value_enum,
        value_name = "PICKER",
        help = "player 1 picks its moves as this picker would once the bag is empty (solve: the solved position's move, within --p1-time-ms if given; stopped, the best move it found, else its own picker's) [default: as its own]"
    )]
    p0_endgame: Option<EndPicker>,
    #[arg(
        long = "p2-endgame",
        value_enum,
        value_name = "PICKER",
        help = "player 2 picks its moves as this picker would once the bag is empty (solve: the solved position's move, within --p2-time-ms if given; stopped, the best move it found, else its own picker's) [default: as its own]"
    )]
    p1_endgame: Option<EndPicker>,
    #[command(flatten)]
    tilts: K::Tilts,
    #[arg(
        long = "p1-fresh",
        value_name = "N",
        help = "player 1's simmer, after its rollouts, runs the candidates left N more rollouts and picks by those alone"
    )]
    p0_fresh: Option<u64>,
    #[arg(
        long = "p2-fresh",
        value_name = "N",
        help = "player 2's simmer, after its rollouts, runs the candidates left N more rollouts and picks by those alone"
    )]
    p1_fresh: Option<u64>,
    #[arg(long, default_value = "1", help = "rollout threads a player")]
    sim_threads: std::num::NonZeroUsize,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

impl<K: LeaveKind> Compare<K> {
    // each player's bot, made of its p1- or p2- settings: the one place they
    // are taken
    fn bots(&self) -> [BotArgs; 2] {
        let [p0_tilt, p1_tilt] = K::tilts(&self.tilts);
        [
            BotArgs {
                picker: self.p0_picker.clone(),
                win_pct: self.p0_win_pct.clone().map(Into::into),
                plies: self.p0_plies,
                iters: self.p0_iters,
                time_ms: self.p0_time_ms,
                rollout_pool: self.p0_rollout_pool,
                preempty: self.p0_preempty,
                preempty_final: self.p0_preempty_final,
                to_win: self.p0_to_win,
                window: self.p0_window,
                positional: self.p0_positional.clone().map(Into::into),
                endgame: self.p0_endgame.clone(),
                tilt: p0_tilt,
                fresh: self.p0_fresh,
                challenge: BotChallenge::Never,
            },
            BotArgs {
                picker: self.p1_picker.clone(),
                win_pct: self.p1_win_pct.clone().map(Into::into),
                plies: self.p1_plies,
                iters: self.p1_iters,
                time_ms: self.p1_time_ms,
                rollout_pool: self.p1_rollout_pool,
                preempty: self.p1_preempty,
                preempty_final: self.p1_preempty_final,
                to_win: self.p1_to_win,
                window: self.p1_window,
                positional: self.p1_positional.clone().map(Into::into),
                endgame: self.p1_endgame.clone(),
                tilt: p1_tilt,
                fresh: self.p1_fresh,
                challenge: BotChallenge::Never,
            },
        ]
    }
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(digest, "no-digest")))]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(arg(crate::twin!(racks_build, "no-krt-build")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct HarvestBoards<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV", help = "the leaves (- for none)")]
    leave: String,
    #[arg(help = "the fen file to write")]
    out: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(
        long,
        value_name = "K",
        help = "also write every kth ply's board (each finished board only if omitted)"
    )]
    stride: Option<std::num::NonZeroU32>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(
        long = "krt",
        value_name = "FILE",
        help = "read a full rack's subracks' order from this .krt the racks command wrote from the leaves"
    )]
    racks: Option<String>,
    #[arg(
        long = "krt-build",
        conflicts_with = "racks",
        help = "make a full rack's subracks' order from the leaves at the start in place of reading it from a file"
    )]
    #[arg(overrides_with = "racks_build_twin")]
    racks_build: bool,
    #[arg(
        long,
        help = "write no fens, only one line: the boards, games, plies (all, then game by game), and the FNV-1a 64 of the fens"
    )]
    #[arg(overrides_with = "digest_twin")]
    digest: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
struct CensusBoard<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(value_name = "FEN", help = "the board, as a fen")]
    board: String,
    #[arg(required = true, help = "the racks, for example AEINRST")]
    racks: Vec<String>,
}

#[derive(clap::Args)]
struct Infer<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(value_name = "FEN", help = "the board before the move, as a fen")]
    board: String,
    #[arg(
        help = "the move: \"8H QI\" (across from row 8, column H) or \"H8 Q.I\" (down), with . for a tile already on the board and lowercase for a blank; \"exch 3\"; or \"pass\""
    )]
    play: String,
    #[arg(
        long,
        help = "the rack of the player who watched the move, for example AEINRST: none of its tiles is the mover's"
    )]
    rack: Option<String>,
    #[arg(
        long,
        help = "how many points of equity below its best play make a rack e (2.718) times less likely to have made the move; 0 keeps only the racks closest to their best"
    )]
    fuzz: f64,
    #[arg(long, help = "how many racks to list (every one if omitted)")]
    racks: Option<usize>,
}

#[derive(clap::Args)]
struct Dynaleaves {
    #[arg(help = "a --full klv")]
    klv: String,
    #[arg(help = "the rack, for example AEINRST")]
    rack: String,
    #[arg(value_name = "FEN", help = "the board, as a fen")]
    board: String,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct BoardStats {
    #[arg(help = "the fen file (- for stdin)")]
    boards: String,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Openness<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(help = "the fen file, one board a line (- for stdin)")]
    boards: String,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(after_help = super::flags::TWINS_HELP)]
struct Position<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(help = "the leaves (- for none)")]
    klv: String,
    #[arg(value_name = "FEN", help = "the board, as a fen")]
    board: String,
    #[arg(long, help = "the rack of the player to move, for example AEINRST")]
    rack: Option<String>,
    #[arg(long, help = "how many moves to list (every one if omitted)")]
    moves: Option<usize>,
    #[arg(
        long,
        value_name = "FILE",
        help = "write the board's dynamic leaves, from the tiles not on it, to FILE as a klv2 (needs a --full table)"
    )]
    dynamic: Option<String>,
    #[command(flatten)]
    arm: K::Arm,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Winpct<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV", help = "the leaves both players use (- for none)")]
    leave: String,
    #[arg(help = "the raw sparse csv to write (- for stdout)")]
    out: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
struct WinpctQuery {
    #[arg(allow_negative_numbers = true)]
    #[arg(help = "the side to move's score less the other's, in points")]
    spread: i32,
    #[arg(help = "the tiles in the bag")]
    bag: usize,
    #[arg(help = "the tiles on the side to move's rack")]
    my: usize,
    #[arg(help = "the tiles on the other side's rack")]
    opp: usize,
    #[arg(long, allow_negative_numbers = true)]
    #[arg(help = "also the win% at this spread, in points")]
    changed: Option<i32>,
    #[arg(long, help = "the win% table to read (the sigmoid if omitted)")]
    table: Option<String>,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct WinpctEval<K: LeaveKind> {
    #[command(flatten)]
    graph: K::Graph,
    #[arg(value_name = "KLV", help = "the leaves both players use (- for none)")]
    leave: String,
    #[arg(help = "the win% table to score")]
    table: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted; use a held-out seed"))]
    seed: Option<RunSeed>,
    #[command(flatten)]
    arm: K::Arm,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
struct InOut {
    #[arg(value_name = "IN")]
    input: String,
    #[arg(value_name = "OUT")]
    output: String,
}

#[derive(clap::Args)]
struct CompareCombine {
    #[arg(
        value_name = "IN",
        help = "compare reports, one after another (- for stdin)"
    )]
    input: String,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
pub struct SummaryInOut {
    #[arg(value_name = "IN")]
    input: String,
    #[arg(value_name = "OUT")]
    output: String,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(leave_rows, "no-leave-rows")))]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
struct Generate {
    summary: String,
    leaves: String,
    #[arg(
        long,
        help = "read each row as a leave already valued, as census --completion-weights writes them, not as a full rack to split"
    )]
    #[arg(overrides_with = "leave_rows_twin")]
    leave_rows: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(lean, "no-lean")))]
#[command(arg(crate::twin!(quiet, "no-quiet")))]
#[command(after_help = super::flags::TWINS_HELP)]
pub struct Playability {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
    #[arg(value_name = "KLV", help = "the leaves (- for none)")]
    leave: String,
    #[arg(help = "the games to play")]
    games: u64,
    #[arg(long, help = RunSeed::help("prints the one it picks if omitted"))]
    seed: Option<RunSeed>,
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
    #[arg(long, help = "print no progress")]
    #[arg(overrides_with = "quiet_twin")]
    quiet: bool,
}

#[derive(clap::Subcommand)]
enum Task<K: LeaveKind> {
    #[command(about = "autoplay games, logging to a pair of csv")]
    Autoplay(SelfPlay<K>),
    #[command(about = "autoplay and also save the summary")]
    AutoplaySummarize(SelfPlay<K>),
    #[command(about = "autoplay through bag exhaustion and save only the summary")]
    AutoplaySummarizeOnly(SelfPlay<K>),
    #[command(about = "GillesB board sampling, summarized as autoplay-summarize does")]
    Gilles(Gilles<K>),
    #[command(about = "census leave generation")]
    Census(Census<K>),
    #[command(about = "play game pairs between two players, each with its own leaves and picker")]
    Compare(Compare<K>),
    #[command(
        about = "write every full rack's subracks' order from these leaves as a .krt, which compare and harvest-boards read with --krt and these leaves"
    )]
    Racks(Racks),
    #[command(about = "combine compare reports by summing their games")]
    CompareCombine(CompareCombine),
    #[command(about = "play games and write their boards as fen, one per line")]
    HarvestBoards(HarvestBoards<K>),
    #[command(
        about = "census one board given as fen: the best equity each listed rack could get on it; no sampling, no coverage, no mover's rack"
    )]
    CensusBoard(CensusBoard<K>),
    #[command(
        about = "the racks the player who made one move could have held, each weighed by its chance to be dealt and by the equity the move gives up for it"
    )]
    Infer(Infer<K>),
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
    Openness(Openness<K>),
    #[command(
        about = "one board given as fen: the board, the tiles not on it, its words and its shape; with a rack, the rack's moves and dynamic leaves"
    )]
    Position(Position<K>),
    #[command(about = "record an empirical win% table from hasty self-play")]
    Winpct(Winpct<K>),
    #[command(about = "say the win% at a spread from a win% table, or from the sigmoid")]
    WinpctQuery(WinpctQuery),
    #[command(about = "score a win% table and the simmer's sigmoid by Brier (lower is better)")]
    WinpctEval(WinpctEval<K>),
    #[command(about = "combine winpct raw tables by summing their histograms")]
    WinpctCombine(InOut),
    #[command(about = "summarize a log")]
    Summarize(SummaryInOut),
    #[command(about = "combine summaries into one and recompute totals")]
    Resummarize(SummaryInOut),
    #[command(flatten)]
    Resort(K::Resort),
    #[command(about = "generate leaves up to rack_size - 1")]
    Generate(Generate),
    #[command(about = "generate leaves up to rack_size")]
    GenerateFull(Generate),
    #[command(flatten)]
    Own(K::Own),
}

impl<K: LeaveKind> Task<K> {
    // the tasks that play two players against each other
    #[inline]
    fn needs_two_players(&self) -> bool {
        matches!(
            self,
            Task::Compare(_) | Task::Winpct(_) | Task::WinpctEval(_)
        )
    }
}

// what leave takes on one game's command line and not on another's
pub trait LeaveKind: GameKind {
    type Graph: clap::Args; // the word graph
    type Format: clap::Args; // what kind of graph it is
    type Arm: clap::Args;
    type Tilts: clap::Args; // compare's players'
    type Resort: clap::Subcommand; // its commands after resummarize
    type Own: clap::Subcommand; // and after the rest

    // the help, with what it words otherwise
    fn leave_commands(commands: clap::Command) -> clap::Command {
        commands
    }

    fn game_config(options: &game_args::GameArgs) -> error::Returns<game_config::GameConfig>;

    fn read_graph(
        game_config: &game_config::GameConfig,
        graph: &Self::Graph,
        format: &Self::Format,
    ) -> error::Returns<kwg::Kwg<kwg::Node24>>;

    fn lean(arm: &Self::Arm) -> bool;

    fn tilts(tilts: &Self::Tilts) -> [Option<i8>; 2];

    fn resort(command: Self::Resort, game_config: game_config::GameConfig) -> error::Returns<()>;

    fn run_own(
        command: Self::Own,
        game_config: game_config::GameConfig,
        format: &Self::Format,
        threads: usize,
    ) -> error::Returns<()>;
}

#[derive(clap::Args)]
pub struct WordGraph {
    #[arg(help = "the word graph (- for stdin)")]
    kwg: String,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(kbwg, "no-kbwg")))]
pub struct WordGraphFormat {
    #[arg(long, help = "the word graph is a kbwg")]
    #[arg(overrides_with = "kbwg_twin")]
    kbwg: bool,
}

#[derive(clap::Args)]
#[command(arg(crate::twin!(lean, "no-lean")))]
pub struct EitherArm {
    #[arg(long, help = "generate with the lean arm")]
    #[arg(overrides_with = "lean_twin")]
    lean: bool,
}

#[derive(clap::Args)]
pub struct WordTilts {
    #[arg(
        long = "p1-tilt",
        value_name = "LEVEL",
        allow_negative_numbers = true,
        value_parser = clap::value_parser!(i8).range(-5..),
        help = "player 1's own move generation finds only the words a tilt at this level lets it (move_filter::Tilt), drawn again each turn"
    )]
    p0_tilt: Option<i8>,
    #[arg(
        long = "p2-tilt",
        value_name = "LEVEL",
        allow_negative_numbers = true,
        value_parser = clap::value_parser!(i8).range(-5..),
        help = "player 2's own move generation finds only the words a tilt at this level lets it (move_filter::Tilt), drawn again each turn"
    )]
    p1_tilt: Option<i8>,
}

#[derive(clap::Subcommand)]
pub enum ResortWords {
    #[command(about = "resummarize, sorted by length first")]
    ResummarizePlayability(SummaryInOut),
    #[command(about = "resummarize, sorted by playability first")]
    ResummarizePlayabilityAll(SummaryInOut),
}

#[derive(clap::Subcommand)]
pub enum WordCommand {
    #[command(about = "autoplay and record prorated found best words and their losses")]
    Playability(Playability),
}

impl LeaveKind for Words {
    type Graph = WordGraph;
    type Format = WordGraphFormat;
    type Arm = EitherArm;
    type Tilts = WordTilts;
    type Resort = ResortWords;
    type Own = WordCommand;

    fn game_config(options: &game_args::GameArgs) -> error::Returns<game_config::GameConfig> {
        options.make_game_config()
    }

    fn read_graph(
        game_config: &game_config::GameConfig,
        graph: &WordGraph,
        format: &WordGraphFormat,
    ) -> error::Returns<kwg::Kwg<kwg::Node24>> {
        read_kwg(game_config, &graph.kwg, format.kbwg)
    }

    fn lean(arm: &EitherArm) -> bool {
        arm.lean
    }

    fn tilts(tilts: &WordTilts) -> [Option<i8>; 2] {
        [tilts.p0_tilt, tilts.p1_tilt]
    }

    fn resort(command: ResortWords, game_config: game_config::GameConfig) -> error::Returns<()> {
        match command {
            ResortWords::ResummarizePlayability(a) => {
                let mut out = make_writer(&a.output)?;
                resummarize_summaries::<'p', _, _>(
                    game_config,
                    csv::ReaderBuilder::new()
                        .has_headers(false)
                        .from_reader(make_reader(&a.input)?),
                    csv::Writer::from_writer(&mut out),
                    a.quiet,
                )?;
                Ok(out.done()?)
            }
            ResortWords::ResummarizePlayabilityAll(a) => {
                let mut out = make_writer(&a.output)?;
                resummarize_summaries::<'P', _, _>(
                    game_config,
                    csv::ReaderBuilder::new()
                        .has_headers(false)
                        .from_reader(make_reader(&a.input)?),
                    csv::Writer::from_writer(&mut out),
                    a.quiet,
                )?;
                Ok(out.done()?)
            }
        }
    }

    fn run_own(
        command: WordCommand,
        game_config: game_config::GameConfig,
        format: &WordGraphFormat,
        threads: usize,
    ) -> error::Returns<()> {
        let WordCommand::Playability(a) = command;

        let kwg = read_kwg(&game_config, &a.kwg, format.kbwg)?;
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

// leave = listing extrapolated accumulated values empirically
#[derive(clap::Parser)]
#[command(
    about = "leave = listing extrapolated accumulated values empirically",
    version = super::VERSION,
    after_help = concat!(
        "input/output files can be \"-\" (not advisable for binary files).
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
    using resummarize also allows removing summary1.csv earlier.",
        "\n\n",
        crate::twins_help!()
    )
)]
struct Cli<K: LeaveKind> {
    #[command(flatten)]
    format: K::Format,
    #[arg(long, allow_negative_numbers = true, help = parallelism::THREADS_HELP)]
    threads: Option<i64>,
    #[command(subcommand)]
    task: Task<K>,
    #[command(flatten)]
    game: game_args::GameArgs,
}

#[inline]
fn run<K: LeaveKind, const LEAN_ONLY: bool>(
    task: Task<K>,
    game_config: game_config::GameConfig,
    threads: usize,
    format: &K::Format,
) -> error::Returns<()>
where
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    match task {
        Task::Autoplay(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                rack_source(
                    a.racks0.as_deref(),
                    a.racks0_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                rack_source(
                    a.racks1.as_deref(),
                    a.racks1_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                threads,
            )?;
            generate_autoplay_logs::<K, true, false, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    first_game: a.first_game.unwrap_or(0),
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::AutoplaySummarize(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                rack_source(
                    a.racks0.as_deref(),
                    a.racks0_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                rack_source(
                    a.racks1.as_deref(),
                    a.racks1_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                threads,
            )?;
            generate_autoplay_logs::<K, true, true, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    first_game: a.first_game.unwrap_or(0),
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::AutoplaySummarizeOnly(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                rack_source(
                    a.racks0.as_deref(),
                    a.racks0_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                rack_source(
                    a.racks1.as_deref(),
                    a.racks1_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                threads,
            )?;
            generate_autoplay_logs::<K, false, true, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                SelfPlayParams {
                    num_games: a.games,
                    first_game: a.first_game.unwrap_or(0),
                    min_samples: a.min_samples,
                    seed: a.seed,
                    resume: a.resume,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                    games_log: !a.no_games_log,
                },
            )
        }
        Task::Gilles(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.leave0,
                &a.leave1,
                rack_source(
                    a.racks0.as_deref(),
                    a.racks0_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                rack_source(
                    a.racks1.as_deref(),
                    a.racks1_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                threads,
            )?;
            generate_gilles_summary::<K, _, _>(
                game_config,
                kwg,
                klv0,
                klv1,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                },
                GillesParams {
                    num_draws: a.draws,
                    min_samples: a.min_samples,
                    resume: a.resume,
                },
            )
        }
        Task::Census(a) => {
            let board_counts = parse_board_counts(&a.boards)?;
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klvs = read_klv_pair(&game_config, &a.leave0, &a.leave1)?;
            generate_census_leaves::<K, _>(
                game_config,
                kwg,
                klvs,
                CensusParams {
                    board_counts,
                    seed: a.seed,
                    threads,
                    min_boards: a.min_boards,
                    full: a.full,
                    completion_weights: a.completion_weights,
                    per_board_centering: a.per_board_centering,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                },
            )
        }
        Task::Compare(a) => {
            let bots = a.bots();
            for bot in &bots {
                if bot.solves() {
                    game_config.supports(game_config::Op::Endgame)?;
                }
                bot.deft_window()?;
                bot.preempty_mode()?;
                bot.turn_time()?;
                bot.check_simmer_settings()?;
            }
            let positional = |path: Option<std::path::PathBuf>| -> error::Returns<_> {
                match path {
                    None => Ok(None),
                    Some(path) => {
                        // its name as the leave program's flags give it, text
                        let path = path.to_string_lossy().into_owned();
                        let text = String::from_utf8(super::whole_file::read_whole(&path)?)?;
                        let term = move_picker::PositionalTerm::parse(&text)?;
                        Ok(Some((path, term)))
                    }
                }
            };
            let positional = [
                positional(bots[0].positional.clone())?,
                positional(bots[1].positional.clone())?,
            ];
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let (klv0, klv1) = read_klv_pair_with_racks(
                &game_config,
                &a.klv0,
                &a.klv1,
                rack_source(
                    a.racks0.as_deref(),
                    a.racks0_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                rack_source(
                    a.racks1.as_deref(),
                    a.racks1_build,
                    a.racks.as_deref(),
                    a.racks_build,
                ),
                threads,
            )?;
            let hasty_only = bots.iter().all(|bot| {
                bot.hasty_throughout()
                    && bot.tilt.is_none()
                    && bot.positional.is_none()
                    && !bot.preempty
                    && !bot.preempty_final
            });
            let params = CompareParams {
                num_game_pairs: a.pairs,
                seed: a.seed,
                threads,
                sim_threads: a.sim_threads.get(),
                bots,
                positional,
                quiet: a.quiet,
            };
            match (K::lean(&a.arm), hasty_only) {
                (false, false) => compare_players::<K, _, _, false, false, LEAN_ONLY>(
                    game_config,
                    kwg,
                    klv0,
                    klv1,
                    params,
                ),
                (false, true) => compare_players::<K, _, _, false, true, LEAN_ONLY>(
                    game_config,
                    kwg,
                    klv0,
                    klv1,
                    params,
                ),
                (true, false) => compare_players::<K, _, _, true, false, LEAN_ONLY>(
                    game_config,
                    kwg,
                    klv0,
                    klv1,
                    params,
                ),
                (true, true) => compare_players::<K, _, _, true, true, LEAN_ONLY>(
                    game_config,
                    kwg,
                    klv0,
                    klv1,
                    params,
                ),
            }
        }
        Task::Racks(a) => {
            game_config.supports(game_config::Op::Tables)?;
            let klv = read_klv(&game_config, &a.klv)?;
            write_whole_by(&a.out, |out| {
                let mut out = std::io::BufWriter::new(out);
                racks::RackTable::write_krt(&klv, &game_config, &mut out)?;
                out.flush()?;
                Ok(())
            })?;
            Ok(())
        }
        Task::HarvestBoards(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = read_klv_with_racks(
                &game_config,
                &a.leave,
                rack_source(None, false, a.racks.as_deref(), a.racks_build),
                threads,
            )?;
            harvest_boards::<K, _, _>(
                game_config,
                kwg,
                klv,
                &a.out,
                HarvestParams {
                    num_games: a.games,
                    seed: a.seed,
                    stride: a.stride,
                    lean: K::lean(&a.arm),
                    digest: a.digest,
                    quiet: a.quiet,
                },
            )
        }
        Task::CensusBoard(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = read_klv(&game_config, &a.klv)?;
            census_one_board::<K, _, _>(game_config, kwg, klv, &a.board, &a.racks)
        }
        Task::Infer(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = read_klv(&game_config, &a.klv)?;
            infer_one_move::<K, _, _>(game_config, kwg, klv, &a, threads)
        }
        Task::Dynaleaves(a) => {
            let klv = read_klv(&game_config, &a.klv)?;
            inspect_dynamic_leaves::<K, _>(game_config, klv, &a.rack, &a.board, threads)
        }
        Task::BoardStats(a) => board_stats::<K>(game_config, &mut make_reader(&a.boards)?, a.quiet),
        Task::Openness(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = read_klv(&game_config, &a.klv)?;
            board_openness::<K, _, _>(game_config, kwg, klv, &a.boards, threads, a.quiet)
        }
        Task::Position(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = read_klv(&game_config, &a.klv)?;
            inspect_position::<K, _>(
                game_config,
                kwg,
                klv,
                PositionParams {
                    fen: &a.board,
                    rack: a.rack.as_deref(),
                    num_moves: a.moves,
                    dynamic_out: a.dynamic.as_deref(),
                    threads,
                    lean: K::lean(&a.arm),
                },
            )
        }
        Task::Winpct(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.leave)?);
            generate_winpct_table::<K, _, _>(
                game_config,
                kwg,
                klv,
                &a.out,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                },
            )
        }
        Task::WinpctEval(a) => {
            let kwg = K::read_graph(&game_config, &a.graph, format)?;
            let klv = std::sync::Arc::new(read_klv(&game_config, &a.leave)?);
            let table = win_pct::WinPctTable::from_csv(make_reader(&a.table)?)?;
            generate_winpct_eval::<K, _, _>(
                game_config,
                kwg,
                klv,
                table,
                GamesParams {
                    num_games: a.games,
                    seed: a.seed,
                    threads,
                    lean: K::lean(&a.arm),
                    quiet: a.quiet,
                },
            )
        }
        Task::WinpctQuery(a) => {
            let table = match &a.table {
                Some(path) => Some(win_pct::WinPctTable::from_csv(make_reader(path)?)?),
                None => None,
            };
            let mut out = std::io::stdout();
            win_pct::say(
                &mut out,
                table.as_ref(),
                (a.spread, a.changed),
                (a.bag, a.my, a.opp),
            )
        }
        Task::WinpctCombine(a) => {
            let acc = win_pct::WinPctAccumulator::from_csv(make_reader(&a.input)?)?;
            let mut out = make_writer(&a.output)?;
            acc.to_csv(&mut out)?;
            Ok(out.done()?)
        }
        Task::CompareCombine(a) => {
            let totals = CompareTotals::read(std::io::BufReader::new(make_reader(&a.input)?))?;
            totals.print()?;
            Ok(())
        }
        Task::Summarize(a) => {
            let mut out = make_writer(&a.output)?;
            generate_summary(
                game_config,
                make_reader(&a.input)?,
                csv::Writer::from_writer(&mut out),
                a.quiet,
            )?;
            Ok(out.done()?)
        }
        Task::Resummarize(a) => {
            let mut out = make_writer(&a.output)?;
            resummarize_summaries::<'a', _, _>(
                game_config,
                csv::ReaderBuilder::new()
                    .has_headers(false)
                    .from_reader(make_reader(&a.input)?),
                csv::Writer::from_writer(&mut out),
                a.quiet,
            )?;
            Ok(out.done()?)
        }
        Task::Generate(a) => {
            let mut out = make_writer(&a.leaves)?;
            generate_leaves::<_, _, false>(
                game_config,
                csv::ReaderBuilder::new()
                    .has_headers(false)
                    .from_reader(make_reader(&a.summary)?),
                csv::Writer::from_writer(&mut out),
                a.leave_rows,
                threads,
                a.quiet,
            )?;
            Ok(out.done()?)
        }
        Task::GenerateFull(a) => {
            let mut out = make_writer(&a.leaves)?;
            generate_leaves::<_, _, true>(
                game_config,
                csv::ReaderBuilder::new()
                    .has_headers(false)
                    .from_reader(make_reader(&a.summary)?),
                csv::Writer::from_writer(&mut out),
                a.leave_rows,
                threads,
                a.quiet,
            )?;
            Ok(out.done()?)
        }
        Task::Resort(a) => K::resort(a, game_config),
        Task::Own(a) => K::run_own(a, game_config, format, threads),
    }
}

// the leave program of a game; LEAN_ONLY: its sims and solves run on the lean
// arm alone
pub fn main<K: LeaveKind, const LEAN_ONLY: bool>() -> error::MainReturns
where
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    let commands = <Cli<K> as clap::CommandFactory>::command()
        .name(K::PROGRAM)
        .version(K::VERSION);
    let cli = <Cli<K> as clap::FromArgMatches>::from_arg_matches(
        &K::leave_commands(commands).get_matches(),
    )
    .unwrap_or_else(|e| e.exit());
    let t0 = std::time::Instant::now();
    let game_config = K::game_config(&cli.game)?;
    if cli.task.needs_two_players() && game_config.num_players() != 2 {
        crate::return_error!("this command needs exactly 2 players".to_string());
    }
    let threads = cli
        .threads
        .map_or_else(parallelism::available, parallelism::requested);
    run::<K, LEAN_ONLY>(cli.task, game_config, threads, &cli.format)?;
    writeln!(boxed_stdout_or_stderr(), "time taken: {:?}", t0.elapsed())?;
    Ok(())
}

struct SelfPlayParams {
    num_games: u64,
    first_game: u64,
    min_samples: u64,
    seed: Option<RunSeed>,
    resume: Option<String>,
    threads: usize,
    lean: bool,
    quiet: bool,
    games_log: bool,
}

struct GamesParams {
    num_games: u64,
    seed: Option<RunSeed>,
    threads: usize,
    lean: bool,
    quiet: bool,
}

// what a gilles summary samples: the groups it draws, the samples a rack needs
// before it is written, and the summary it goes on from
struct GillesParams {
    num_draws: std::num::NonZeroU32,
    min_samples: u64,
    resume: Option<String>,
}

#[inline]
fn lock_even_if_poisoned<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// each failure is written as its thread is joined
fn first_failure(
    threads: Vec<std::thread::ScopedJoinHandle<'_, error::Returns<()>>>,
) -> Option<error::BoxAnyError> {
    let mut failure = None;
    for thread in threads {
        let e = match thread.join() {
            Ok(Ok(())) => continue,
            Ok(Err(e)) => e,
            Err(_) => "a thread panicked".into(),
        };
        writeln!(boxed_stdout_or_stderr(), "{e}").ok();
        failure = failure.or(Some(e));
    }
    failure
}

#[inline]
fn generate_autoplay_logs<
    K: GameKind,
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
        first_game,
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
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    // the threads running: fewer than asked for if the system gives no more
    let num_threads = &std::sync::atomic::AtomicUsize::new(threads);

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
            "resuming from {}: {records} {}, {racks} {}",
            error::ShellWord(path),
            text::plural(&records, "record", "records"),
            text::plural(&racks, "rack", "racks")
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
    struct Worker<'a> {
        full_rack_map: fash::MyHashMap<bites::Bites, RackSum>,
        has_submitted: bool,
        is_elected: bool,
        mutexed_stuffs: &'a std::sync::Mutex<MutexedStuffs>,
        undersampling_remediation_state: &'a std::sync::atomic::AtomicU64,
        undersampling_remediation_submission: &'a std::sync::atomic::AtomicU64,
    }
    impl Drop for Worker<'_> {
        fn drop(&mut self) {
            merge_rack_map(
                &mut lock_even_if_poisoned(self.mutexed_stuffs).full_rack_map,
                &mut self.full_rack_map,
            )
            .ok(); // the failure that ended the worker is the one said
            if !self.has_submitted {
                self.undersampling_remediation_submission
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if self.is_elected {
                self.undersampling_remediation_state
                    .store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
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

    let failure = std::thread::scope(|s| {
        let threads = parallelism::start(threads, || {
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
            let seed = seed.clone();
            std::thread::Builder::new().spawn_scoped(s, move || -> error::Returns<()> {
                let graphs = vocab;
                let mut worker = Worker {
                    full_rack_map: fash::MyHashMap::default(),
                    has_submitted: false,
                    is_elected: false,
                    mutexed_stuffs: &mutexed_stuffs,
                    undersampling_remediation_state: &undersampling_remediation_state,
                    undersampling_remediation_submission: &undersampling_remediation_submission,
                };
                let mut game_id = String::with_capacity(8);
                let mut move_generator = BestOf::<K>::new(&game_config, lean);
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
                    let begun =
                        num_processed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let mut num_prior_games = first_game.wrapping_add(begun);
                    let mut rng = GameRng::from_stream(&seed, num_prior_games);
                    if begun >= num_games {
                        if !undersampling_remediation_thread_begun {

                            {
                                let mut mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
                                merge_rack_map(
                                    &mut mutex_guard.full_rack_map,
                                    &mut worker.full_rack_map,
                                )?;
                            }
                            undersampling_remediation_submission
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            worker.has_submitted = true;

                            while undersampling_remediation_submission
                                .load(std::sync::atomic::Ordering::Relaxed)
                                != num_threads.load(std::sync::atomic::Ordering::Relaxed)
                                    as u64
                            {}
                            while undersampling_remediation_state
                                .load(std::sync::atomic::Ordering::Relaxed)
                                <= 1
                            {
                                if undersampling_remediation_state
                                    .compare_exchange(
                                        0,
                                        1,
                                        std::sync::atomic::Ordering::Relaxed,
                                        std::sync::atomic::Ordering::Relaxed,
                                    )
                                    .is_err()
                                {
                                    continue;
                                }
                                worker.is_elected = true;
                                {
                                    let stuffs = &mut *lock_even_if_poisoned(&mutexed_stuffs);
                                    let deficit = i64::try_from(recompute_undersampled_racks(
                                        &stuffs.full_rack_map,
                                        &mut stuffs.undersampled_racks,
                                        RecomputeScratch {
                                            full_rack_tally: &mut full_rack_tally,
                                            alphabet_freqs: &mut alphabet_freqs,
                                            exchange_buffer: &mut exchange_buffer,
                                        },
                                        game_config.rack_size(),
                                        min_samples_per_rack,
                                    )?)?;
                                    stuffs.undersampled_generation = 0;
                                    stuffs.undersampling_comment.clear();
                                    if deficit != 0 {
                                        let num_undersampled = stuffs.undersampled_racks.len();
                                        write!(
                                            stuffs.undersampling_comment,
                                            " (need to force {num_undersampled} {} over {deficit} {})",
                                            text::plural(&num_undersampled, "target", "targets"),
                                            text::plural(&deficit, "move", "moves")
                                        )
                                        .unwrap();
                                    }
                                    undersampling_remediation_countdown
                                        .store(deficit, std::sync::atomic::Ordering::Relaxed);
                                }
                                undersampling_remediation_state
                                    .store(2, std::sync::atomic::Ordering::Relaxed);
                                worker.is_elected = false;
                            }
                            undersampling_remediation_thread_begun = true;
                        }
                        if undersampled_thread_racks.is_empty() {
                            let stuffs = &mut *lock_even_if_poisoned(&mutexed_stuffs);

                            merge_rack_map(
                                &mut stuffs.full_rack_map,
                                &mut worker.full_rack_map,
                            )?;

                            let current_generation = undersampling_remediation_generation_id
                                .load(std::sync::atomic::Ordering::Relaxed);
                            if stuffs.undersampled_generation != current_generation {
                                let deficit = i64::try_from(recompute_undersampled_racks(
                                    &stuffs.full_rack_map,
                                    &mut stuffs.undersampled_racks,
                                    RecomputeScratch {
                                        full_rack_tally: &mut full_rack_tally,
                                        alphabet_freqs: &mut alphabet_freqs,
                                        exchange_buffer: &mut exchange_buffer,
                                    },
                                    game_config.rack_size(),
                                    min_samples_per_rack,
                                )?)?;
                                stuffs.undersampled_generation = current_generation;
                                stuffs.undersampling_comment.clear();
                                if deficit != 0 {
                                    let num_undersampled = stuffs.undersampled_racks.len();
                                    write!(
                                        stuffs.undersampling_comment,
                                        " (need to force {num_undersampled} {} over {deficit} {})",
                                        text::plural(&num_undersampled, "target", "targets"),
                                        text::plural(&deficit, "move", "moves")
                                    )
                                    .unwrap();
                                }
                                undersampling_remediation_countdown.store(
                                    deficit,
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            }
                            undersampled_thread_racks.clone_from(&stuffs.undersampled_racks);

                            if undersampled_thread_racks.is_empty() {

                                num_processed_games
                                    .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }


                            let num_threads =
                                num_threads.load(std::sync::atomic::Ordering::Relaxed);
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
                    // who goes first is drawn, as the tiles are
                    let went_first = rng.random_range(0..game_config.num_players());
                    game_state.turn = went_first;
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

                            let play = move_generator.best(&movegen::GenMovesParams {
                                board_snapshot,
                                rack: &sample_rack_buf,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;

                            pool_one(
                                &mut worker.full_rack_map,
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

                        let play = move_generator.best(&movegen::GenMovesParams {
                            board_snapshot,
                            rack: cur_rack,
                            max_gen: 1,
                            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
                            pass_policy: movegen::PassPolicy::OnlyWhenForced,
                            dynamic_leaves: None,
                        })?;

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
                                                Some(ScorerOf::<K>::held_tile(tile))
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
                                        write!(play_fmt, "{}{} ", display::column(*lane)?, idx + 1)
                                            .unwrap();
                                    } else {
                                        write!(play_fmt, "{}{} ", lane + 1, display::column(*idx)?)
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
                            .play_of::<ScorerOf<K>, _>(&game_config, &mut rng, &play.play)?;

                        let old_turn = game_state.turn;
                        num_turns[old_turn as usize] += 1;
                        game_state.next_turn()?;
                        let new_turn = game_state.turn;
                        game_state.turn = old_turn;

                        if SUMMARIZE && old_bag_len > 0 {

                            pool_one(
                                &mut worker.full_rack_map,
                                &cur_rack_as_vec[..],
                                i64::from(play.equity.raw()),
                            );
                        }

                        let ended = !matches!(
                            game_state
                                .check_game_ended(&game_config, &mut final_scores)?,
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
                                &player_aliases[went_first as usize],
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
                            let mut mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
                            if WRITE_LOGS
                                && let Some(c) = &mut mutex_guard.csv_log_writer
                            {
                                c.write_all(&batched_csv_log_buf)?;
                            }
                            if let Some(c) = &mut mutex_guard.csv_game_writer {
                                c.write_all(&batched_csv_game_buf)?;
                            }
                            if !quiet && mutex_guard.tick_periods.update(elapsed_time_secs) {
                                let completed_moves =
                                    completed_moves.load(std::sync::atomic::Ordering::Relaxed);
                                write!(boxed_stdout_or_stderr(),
                                    "After {elapsed_time_secs} {}, have logged {logged_games} {} ({completed_moves} {})",
                                    text::plural(&elapsed_time_secs, "second", "seconds"),
                                    text::plural(&logged_games, "game", "games"),
                                    text::plural(&completed_moves, "move", "moves")).ok();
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
                let mut mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
                if WRITE_LOGS && let Some(c) = &mut mutex_guard.csv_log_writer {
                    c.write_all(&batched_csv_log_buf)?;
                }
                if let Some(c) = &mut mutex_guard.csv_game_writer {
                    c.write_all(&batched_csv_game_buf)?;
                }
                Ok(())
            })
        });
        match threads {
            Ok(threads) => {
                num_threads.store(threads.len(), std::sync::atomic::Ordering::Relaxed);
                first_failure(threads)
            }
            Err(e) => Some(e.into()),
        }
    });

    if SUMMARIZE {
        let mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
        let full_rack_map = &mutex_guard.full_rack_map;

        let RackSum {
            millipoints: total_millipoints,
            count: row_count,
        } = RackSum::total_of(full_rack_map.values())?;

        writeln!(
            boxed_stdout_or_stderr(),
            "{row_count} {}, {} unique {}",
            text::plural(&row_count, "record", "records"),
            full_rack_map.len(),
            text::plural(&full_rack_map.len(), "rack", "racks")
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
        csv_out.flush()?;
    }

    let secs = t0.elapsed().as_secs();
    let games = completed_games.load(std::sync::atomic::Ordering::Relaxed);
    let moves = completed_moves.load(std::sync::atomic::Ordering::Relaxed);
    writeln!(
        boxed_stdout_or_stderr(),
        "After {secs} {}, have logged {games} {} ({moves} {}) into {run_identifier}",
        text::plural(&secs, "second", "seconds"),
        text::plural(&games, "game", "games"),
        text::plural(&moves, "move", "moves")
    )?;

    failure.map_or(Ok(()), Err)
}

#[inline]
fn generate_gilles_summary<K: GameKind, N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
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
    GillesParams {
        num_draws,
        min_samples,
        resume,
    }: GillesParams,
) -> error::Returns<()> {
    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;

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
            "resuming from {}: {records} {}, {racks} {}",
            error::ShellWord(path),
            text::plural(&records, "record", "records"),
            text::plural(&racks, "rack", "racks")
        )?;
    }

    let rack_size = game_config.rack_size();
    let num_tiles: u32 = {
        let alphabet = game_config.alphabet();
        (0..alphabet.len())
            .map(|t| u32::from(alphabet.freq(t)))
            .sum()
    };

    let group_size = (2 * rack_size as usize).saturating_sub(1);
    let turn_stride = 3u32;

    writeln!(
        boxed_stdout_or_stderr(),
        "gilles: rack_size={rack_size} num_tiles={num_tiles} group_size={group_size} draws={num_draws} stride={turn_stride}"
    )?;

    let num_processed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_games = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let completed_samples = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    let mutexed = std::sync::Arc::new(std::sync::Mutex::new(GillesMutexed { full_rack_map }));
    let mutexed_tick = std::sync::Arc::new(std::sync::Mutex::new(move_picker::Periods(0)));
    let t0 = std::time::Instant::now();

    let vocab = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    // --min-samples: after the games, rounds of further games, each snapshot
    // of which values the next of the racks still short (at most once each),
    // passing over them as often as their mean shortfall, until none is short.
    // A snapshot takes as many as a group makes racks at most (group_size
    // choose rack_size), so a forced snapshot costs no more than a sampled
    // one.
    let group_racks = (1..=u64::from(rack_size)).fold(1u64, |ways, i| {
        ways.saturating_mul(group_size as u64 - u64::from(rack_size) + i) / i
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
    let mut failure = None;
    for round in 0u64.. {
        let forcing = round > 0;
        let forced_racks = &forced;
        let forced_cursor = &forced_next;
        let seed = seed.clone();
        failure = std::thread::scope(|s| {
            let threads = parallelism::start(threads, || {
                let game_config = std::sync::Arc::clone(&game_config);
                let arc_klv0 = std::sync::Arc::clone(&arc_klv0);
                let arc_klv1 = std::sync::Arc::clone(&arc_klv1);
                let num_processed_games = std::sync::Arc::clone(&num_processed_games);
                let completed_games = std::sync::Arc::clone(&completed_games);
                let completed_samples = std::sync::Arc::clone(&completed_samples);
                let mutexed = std::sync::Arc::clone(&mutexed);
                let mutexed_tick = std::sync::Arc::clone(&mutexed_tick);
                let run_identifier = run_identifier.clone();
                let seed = seed.clone();
                std::thread::Builder::new().spawn_scoped(s, move || -> error::Returns<()> {
                    let graphs = vocab;
                    let mut move_generator = BestOf::<K>::new(&game_config, lean);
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
                    let mut worker = GillesWorker {
                        full_rack_map: fash::MyHashMap::default(),
                        mutexed: &mutexed,
                    };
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

                        let mut rng = GameRng::from_stream(&seed, num_prior_games);
                        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                        // who goes first, drawn from the game's own stream, as
                        // autoplay draws it
                        game_state.turn = rng.random_range(0..game_config.num_players());

                        let mut turn_idx = 0u32;
                        let mut base_turn: Option<u32> = None;
                        while !game_state.bag.is_empty() {
                            let board_tiles_count =
                                game_state.board_tiles.iter().filter(|&&t| t != 0).count();

                            let at_snapshot = board_tiles_count > 0
                                && (turn_idx - *base_turn.get_or_insert(turn_idx))
                                    .is_multiple_of(turn_stride);
                            if at_snapshot && forcing {
                                // a block of the racks still short,
                                // consecutive and so each at most once on this
                                // board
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
                                    let best = move_generator.best(&movegen::GenMovesParams {
                                        board_snapshot: &board_snapshot,
                                        rack,
                                        max_gen: 1,
                                        num_exchanges_by_this_player: 0,
                                        pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                        dynamic_leaves: None,
                                    })?;
                                    let millipoints = i64::from(best.equity.raw());
                                    pool_one(&mut worker.full_rack_map, rack, millipoints);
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
                                    for _ in 0..num_draws.get() {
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
                                    let thread_map = &mut worker.full_rack_map;
                                    let completed_samples = &completed_samples;
                                    let mut failure = None;
                                    generate_exchanges(&mut ExchangeEnv {
                                        found_exchange_move: |rack_bytes: &[u8]| {
                                            if failure.is_some() {
                                                return;
                                            }
                                            let best = match move_generator.best(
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
                                                Ok(best) => best,
                                                Err(e) => {
                                                    failure = Some(e);
                                                    return;
                                                }
                                            };
                                            let millipoints = i64::from(best.equity.raw());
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
                            let play = move_generator.best(&movegen::GenMovesParams {
                                board_snapshot: &board_snapshot,
                                rack: &game_state.current_player().rack,
                                max_gen: 1,
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            })?;

                            game_state.play_of::<ScorerOf<K>, _>(
                                &game_config,
                                &mut rng,
                                &play.play,
                            )?;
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
                        let mut tick = lock_even_if_poisoned(&mutexed_tick);
                        if !quiet && tick.update(elapsed) {
                            let games = completed_games.load(std::sync::atomic::Ordering::Relaxed);
                            let samples =
                                completed_samples.load(std::sync::atomic::Ordering::Relaxed);
                            writeln!(
                            boxed_stdout_or_stderr(),
                            "After {elapsed} {}, {games} {}, {samples} {} into {run_identifier}",
                            text::plural(&elapsed, "second", "seconds"),
                            text::plural(&games, "game", "games"),
                            text::plural(&samples, "sample", "samples"),
                        )
                        .ok();
                        }
                    }
                    merge_rack_map(
                        &mut lock_even_if_poisoned(&mutexed).full_rack_map,
                        &mut worker.full_rack_map,
                    )
                })
            });
            match threads {
                Ok(threads) => first_failure(threads),
                Err(e) => Some(e.into()),
            }
        });
        if min_samples == 0 || failure.is_some() {
            break;
        }
        let deficit = recompute_undersampled_racks(
            &lock_even_if_poisoned(&mutexed).full_rack_map,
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
                text::plural(&min_samples, "sample", "samples"),
                text::plural(&round, "round", "rounds")
            )?;
            break;
        }
        let passes = deficit.div_ceil(forced.len() as u64);
        forced_len = (forced.len() as u64).saturating_mul(passes);
        forced_next.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut rng = seed.wrapping_add(round).mixed().rng();
        for i in (1..forced.len()).rev() {
            forced.swap(i, rng.random_range(0..=i));
        }
        writeln!(
            boxed_stdout_or_stderr(),
            "gilles: forcing round {}: {} {} short of {min_samples} {} by {deficit} in all, {passes} {} over them",
            round + 1,
            forced.len(),
            text::plural(&(forced.len() as u64), "rack", "racks"),
            text::plural(&min_samples, "sample", "samples"),
            text::plural(&passes, "pass", "passes")
        )?;
    }

    let g = lock_even_if_poisoned(&mutexed);
    let map = &g.full_rack_map;
    let RackSum {
        millipoints: total_millipoints,
        count: row_count,
    } = RackSum::total_of(map.values())?;
    writeln!(
        boxed_stdout_or_stderr(),
        "{row_count} {}, {} unique {}",
        text::plural(&row_count, "record", "records"),
        map.len(),
        text::plural(&map.len(), "rack", "racks")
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
    csv_out.flush()?;
    let secs = t0.elapsed().as_secs();
    let games = completed_games.load(std::sync::atomic::Ordering::Relaxed);
    let samples = completed_samples.load(std::sync::atomic::Ordering::Relaxed);
    writeln!(
        boxed_stdout_or_stderr(),
        "After {secs} {}, {games} {}, {samples} {} into {run_identifier}",
        text::plural(&secs, "second", "seconds"),
        text::plural(&games, "game", "games"),
        text::plural(&samples, "sample", "samples"),
    )?;

    failure.map_or(Ok(()), Err)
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

// a summary's sum, which it writes in points, back in millipoints
#[inline]
fn summary_millipoints(field: &str) -> error::Returns<i64> {
    let value = (f64::from_str(field)? * f64::from(equity::SCALE)).round();
    let least = i64::MIN as f64;
    if (least..-least).contains(&value) {
        Ok(value as i64)
    } else {
        Err(format!(
            "{field} does not fit in i64 millipoints",
            field = error::Quoted(&field)
        )
        .into())
    }
}

// millipoints in points, as a summary writes a sum
#[inline]
fn summary_points(millipoints: i64) -> f64 {
    millipoints as f64 / f64::from(equity::SCALE)
}

impl RackSum {
    fn new() -> Self {
        Self {
            millipoints: 0,
            count: 0,
        }
    }

    #[inline(always)]
    fn add(&mut self, other: &Self) -> error::Returns<()> {
        self.millipoints = add_millipoints(self.millipoints, other.millipoints)?;
        self.count = add_counts(self.count, other.count)?;
        Ok(())
    }

    fn total_of<'a>(sums: impl Iterator<Item = &'a Self>) -> error::Returns<Self> {
        let (mut millipoints, mut count) = (0i128, 0u128);
        for sum in sums {
            millipoints += i128::from(sum.millipoints);
            count += u128::from(sum.count);
        }
        Ok(Self {
            millipoints: total_millipoints(millipoints)?,
            count: u64::try_from(count).map_err(|_| COUNT_TOO_BIG)?,
        })
    }
}

const SUM_TOO_BIG: &str = "a sum does not fit in i64 millipoints";
const COUNT_TOO_BIG: &str = "a count does not fit in u64";

#[inline(always)]
fn add_millipoints(a: i64, b: i64) -> error::Returns<i64> {
    Ok((a.checked_add(b)).ok_or(SUM_TOO_BIG)?)
}

#[inline(always)]
fn add_counts(a: u64, b: u64) -> error::Returns<u64> {
    Ok((a.checked_add(b)).ok_or(COUNT_TOO_BIG)?)
}

#[inline(always)]
fn total_millipoints(total: i128) -> error::Returns<i64> {
    Ok(i64::try_from(total).map_err(|_| SUM_TOO_BIG)?)
}

#[inline]
fn add_row(
    map: &mut fash::MyHashMap<bites::Bites, Cumulate>,
    key: &[u8],
    row: Cumulate,
) -> error::Returns<()> {
    match map.entry(key.into()) {
        std::collections::hash_map::Entry::Occupied(mut held) => {
            let held = held.get_mut();
            held.equity += row.equity;
            held.count = add_counts(held.count, row.count)?;
        }
        std::collections::hash_map::Entry::Vacant(free) => {
            free.insert(row);
        }
    }
    Ok(())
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

struct GillesWorker<'a> {
    full_rack_map: fash::MyHashMap<bites::Bites, RackSum>,
    mutexed: &'a std::sync::Mutex<GillesMutexed>,
}

impl Drop for GillesWorker<'_> {
    fn drop(&mut self) {
        merge_rack_map(
            &mut lock_even_if_poisoned(self.mutexed).full_rack_map,
            &mut self.full_rack_map,
        )
        .ok(); // the failure that ended the worker is the one said
    }
}

#[inline]
fn merge_rack_map(
    dst: &mut fash::MyHashMap<bites::Bites, RackSum>,
    src: &mut fash::MyHashMap<bites::Bites, RackSum>,
) -> error::Returns<()> {
    for (k, v) in src.drain() {
        if v.count > 0 {
            dst.entry(k).or_insert_with(RackSum::new).add(&v)?;
        }
    }
    Ok(())
}

// a summary's samples added to a run's full-rack map: each rack's equity sum
// and count, its tiles in the order a run keeps them, its totals line (the
// empty rack) skipped; a rack that is not full is refused, since forcing
// counts full racks only. Returns the samples and the racks read.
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
                "the summary's {} is not a rack of {rack_size} {}",
                &record[0],
                text::plural(&rack_size, "tile", "tiles")
            )
            .into());
        }
        rack_bytes.sort_unstable();
        let thing = RackSum {
            millipoints: summary_millipoints(&record[1])?,
            count: u64::from_str(&record[2])?,
        };
        records = add_counts(records, thing.count)?;
        racks += 1;
        full_rack_map
            .entry(rack_bytes[..].into())
            .or_insert_with(RackSum::new)
            .add(&thing)?;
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
        let read = (|| -> error::Returns<Option<RackSum>> {
            if record.len() < 11 {
                return Err("a log line has fewer than 11 fields".into());
            }
            if i16::from_str(&record[10])? > 0 {
                let millipoints = summary_millipoints(&record[9])?;
                //let score = i16::from_str(&record[5])? as i64;
                parse_rack(&rack_reader, &record[3], &mut rack_bytes)?;
                rack_bytes.sort_unstable();
                row_count += 1;
                let elapsed_time_secs = t0.elapsed().as_secs();
                if !quiet && tick_periods.update(elapsed_time_secs) {
                    writeln!(
                        stdout_or_stderr,
                        "After {elapsed_time_secs} {}, have read {row_count} {}",
                        text::plural(&elapsed_time_secs, "second", "seconds"),
                        text::plural(&row_count, "row", "rows")
                    )?;
                }
                return Ok(Some(RackSum {
                    millipoints,
                    count: 1,
                }));
            }
            Ok(None)
        })();
        match read {
            Ok(None) => {}
            Ok(Some(sample)) => full_rack_map
                .entry(rack_bytes[..].into())
                .or_insert_with(RackSum::new)
                .add(&sample)?,
            Err(e) => writeln!(
                stdout_or_stderr,
                "parsing {}: {}: {e}",
                record_num + 1,
                error::Joined(record.iter().map(error::Quoted), ","),
            )?,
        }
    }
    drop(csv_reader);
    let total_millipoints = RackSum::total_of(full_rack_map.values())?.millipoints;
    writeln!(
        stdout_or_stderr,
        "{row_count} {}, {} unique {}",
        text::plural(&row_count, "record", "records"),
        full_rack_map.len(),
        text::plural(&full_rack_map.len(), "rack", "racks")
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
    csv_out.flush()?;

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
    // a playability file's losses: each word's own loss and move loss, summed,
    // and each rack's, counted once for each file it appears in (every word of
    // the rack there shows it), each file starting at its totals line; in
    // millipoints, except move losses, in points
    let playability = SORT_MODE != 'a';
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
                "After {elapsed_time_secs} {}, have read {rows_read} {}",
                text::plural(&elapsed_time_secs, "second", "seconds"),
                text::plural(&rows_read, "row", "rows")
            )?;
        }
        read?;
        if record.len() < 3 {
            return Err("a summary line has fewer than 3 fields".into());
        }
        if playability && record.len() != 6 {
            return Err(format!(
                "a playability line has {} {}, not 6",
                record.len(),
                text::plural(&record.len(), "field", "fields")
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
            add_row(&mut full_rack_map, &rack_bytes, thing)?;
        } else {
            let thing = RackSum {
                millipoints: summary_millipoints(&record[1])?,
                count,
            };
            rack_sums
                .entry(rack_bytes[..].into())
                .or_insert_with(RackSum::new)
                .add(&thing)?;
        }
        if playability {
            if rack_bytes.is_empty() {
                racks_in_file.clear();
            } else {
                let lost = word_loss.entry(rack_bytes[..].into()).or_default();
                *lost = add_millipoints(*lost, millipoints(&record[3])?)?;
                *move_loss.entry(rack_bytes[..].into()).or_default() += f64::from_str(&record[5])?;
                key.clear();
                key.extend_from_slice(&rack_bytes);
                key.sort_unstable();
                if racks_in_file.insert(key[..].into()) {
                    let lost = rack_loss.entry(key[..].into()).or_default();
                    *lost = add_millipoints(*lost, millipoints(&record[4])?)?;
                }
            }
        }
    }
    drop(csv_in);
    let points = |millipoints: i64| millipoints as f64 / f64::from(equity::SCALE);

    full_rack_map.remove([][..].into());
    rack_sums.remove([][..].into());

    if !playability {
        let RackSum {
            millipoints: total_millipoints,
            count: row_count,
        } = RackSum::total_of(rack_sums.values())?;
        writeln!(
            stdout_or_stderr,
            "{row_count} {}, {} unique {}",
            text::plural(&row_count, "record", "records"),
            rack_sums.len(),
            text::plural(&rack_sums.len(), "rack", "racks")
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
        csv_out.flush()?;
        return Ok(());
    }

    let mut total_equity = 0.0;
    let mut row_count = 0;
    for x in full_rack_map.values() {
        total_equity += x.equity;
        row_count = add_counts(row_count, x.count)?;
    }
    let total_loss = |losses: &fash::MyHashMap<bites::Bites, i64>| {
        total_millipoints(losses.values().map(|&lost| i128::from(lost)).sum())
    };

    writeln!(
        stdout_or_stderr,
        "{row_count} {}, {} unique {}",
        text::plural(&row_count, "record", "records"),
        full_rack_map.len(),
        text::plural(&full_rack_map.len(), "rack", "racks")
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
    csv_out.serialize((
        "",
        total_equity,
        row_count,
        points(total_loss(&word_loss)?),
        points(total_loss(&rack_loss)?),
        move_loss.values().sum::<f64>(),
    ))?;
    for (k, fv) in kv.iter() {
        cur_rack_ser.clear();
        for &tile in k.iter() {
            cur_rack_ser.push_str(game_config.alphabet().of_rack(tile).unwrap());
        }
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
    }
    csv_out.flush()?;

    Ok(())
}

#[inline]
fn endgame_leave_value(game_config: &game_config::GameConfig, tally: &[u8]) -> i32 {
    let alphabet = game_config.alphabet();
    let held: i32 = tally
        .iter()
        .enumerate()
        .map(|(t, &n)| i32::from(n) * i32::from(alphabet.score(t as u8)))
        .sum();
    -10 * equity::SCALE - 2 * held * equity::SCALE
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

// a leave table's klv2 but its values: the graph of the leaves kept, each
// multiset of 1 to max_keep tiles is_kept says to keep, and each one's rank in
// the graph's order (its words sorted), the order its values follow
struct CensusKlvLayout {
    kwg: bites::Bites,
    order: Vec<u32>,
}

#[inline]
fn census_klv2_layout(
    lat: &census::MultisetLattice,
    is_kept: &dyn Fn(usize) -> bool,
    max_keep: usize,
) -> error::Returns<CensusKlvLayout> {
    // each kept multiset, as its tiles in order, the words already sorted: a
    // word, then the words adding a tile no lower than its last, a tile at a
    // time
    struct Walk<'a> {
        lat: &'a census::MultisetLattice,
        is_kept: &'a dyn Fn(usize) -> bool,
        max_keep: usize,
        tally: Vec<u8>,
        word: Vec<u8>,
        words: Vec<bites::Bites>,
        order: Vec<u32>,
    }
    impl Walk<'_> {
        fn from(&mut self, low: usize) -> error::Returns<()> {
            for t in low..self.tally.len() {
                self.tally[t] += 1;
                self.word.push(t as u8);
                let idx = self.lat.rank(&self.tally)?;
                if (self.is_kept)(idx as usize) {
                    self.words.push(self.word[..].into());
                    self.order.push(idx);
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
        is_kept,
        max_keep,
        tally: vec![0u8; lat.num_letters()],
        word: Vec::with_capacity(max_keep),
        words: Vec::new(),
        order: Vec::new(),
    };
    if max_keep > 0 {
        walk.from(0)?;
    }
    u32::try_from(walk.order.len())?;
    let kwg = build::build(
        build::BuildContent::DawgOnly,
        build::BuildLayout::Wolges,
        build::BuildOrder::Sorted,
        &walk.words,
    )?;
    Ok(CensusKlvLayout {
        kwg,
        order: walk.order,
    })
}

// the klv2 of a layout's leaves, values[i] points the worth of its i-th
#[inline]
fn census_klv2_of(layout: &CensusKlvLayout, values: &[f32]) -> Vec<u8> {
    let CensusKlvLayout { kwg, order } = layout;
    assert_eq!(values.len(), order.len());
    let mut bin = Vec::with_capacity(2 * 4 + kwg.len() + values.len() * 4);
    bin.extend_from_slice(&((kwg.len() / 4) as u32).to_le_bytes());
    bin.extend_from_slice(kwg);
    bin.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for v in values {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    bin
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
    // each valued multiset of 1 to max_keep tiles (the empty one is the
    // baseline, a full rack kept only when full)
    let layout = census_klv2_layout(lat, is_valued, max_keep)?;
    let mut values = Vec::with_capacity(layout.order.len());
    for &idx in &layout.order {
        let pts = (value_mp(idx as usize) - baseline_mp) / f64::from(equity::SCALE);
        if !pts.is_finite() || pts.abs() > f64::from(f32::MAX) {
            return Err(format!("leave at {idx} does not fit in f32").into());
        }
        values.push(pts as f32);
    }
    Ok((census_klv2_of(&layout, &values), values.len()))
}

// the full racks the tiles can make at all, each letter at most its freq: the
// coefficient of the rack size in a product of one polynomial a letter
#[inline]
fn census_possible_full_racks(freqs: &[u8], rack_size: usize) -> usize {
    let mut ways = vec![0usize; rack_size + 1];
    ways[0] = 1;
    for &freq in freqs {
        for size in (1..=rack_size).rev() {
            for k in 1..=(freq as usize).min(size) {
                ways[size] = ways[size].saturating_add(ways[size - k]);
            }
        }
    }
    ways[rack_size]
}

// the order the threads take the boards from `from` up to `to` in, the
// emptiest first: a board's tiles down rise with its number modulo the
// window's width (span), and a board with fewer leaves a bigger pool, which
// costs more, so the threads end together. starts[r] counts the boards taken
// before those of remainder r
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

// each run of generations of as many boards: how many, and the boards of each
#[inline]
fn parse_board_counts(spec: &str) -> error::Returns<Vec<(usize, u64)>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err("census board-count spec has an empty element".into());
        }
        if let Some((k, n)) = part.split_once('x') {
            let k: usize = k.trim().parse()?;
            let n: u64 = n.trim().parse()?;
            if k > 0 {
                out.push((k, n));
            }
        } else {
            out.push((1, part.parse()?));
        }
    }
    if out.is_empty() {
        return Err("census board-count spec is empty".into());
    }
    Ok(out)
}

// the census as given on the command line: a generation each count of boards,
// a board from each game; a generation's games and boards take the leaves the
// generation before it made (for the first, leave0's and leave1's), and its
// seed is one more than that one's
struct CensusParams {
    board_counts: Vec<(usize, u64)>, // parse_board_counts's
    seed: Option<RunSeed>,
    threads: usize,
    min_boards: u64,
    full: bool,
    completion_weights: bool,
    per_board_centering: bool,
    lean: bool,
    quiet: bool,
}

// a census thread's game and tables, kept from one generation to the next
struct CensusWorker<K: GameKind> {
    game_state: game_state::GameState,
    move_generator: K::Moves,
    game_generator: BestOf<K>, // the games' top plays
    sheet: Vec<i32>,
    blank_deltas: Vec<(u8, i32)>,
    num_board: Vec<i64>,
    den_board: Vec<u64>,
    ways_board: Vec<u64>,
    wide_board: Vec<i128>, // sums past i64, made when first needed
    maxsheet: Vec<i32>,
    unseen_tally: Vec<u8>,
    movegen_rack: Vec<u8>,
    final_scores: Vec<i32>,
}

// a generation's sums of its boards' values, whole millipoints each, and their
// counts: with completion_weights each multiset's mean on each board, else
// each full rack's best (from the first full rack); the boards done; and how
// many multisets (with completion_weights) or full racks have a value
struct CensusSums {
    sums: Vec<i64>,
    counts: Vec<u64>,
    completed: u64,
    valued: u64,
}

// what every board of a generation shares
struct CensusGen<'a, N: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    graphs: &'a movegen::Vocab<N>,
    lat: &'a census::MultisetLattice,
    add_table: &'a census::AddTable,
    klv0: &'a klv::Klv<kwg::Node24>,
    klv1: &'a klv::Klv<kwg::Node24>,
    leave: &'a [i32],     // each multiset's, player 1's
    leave_max: &'a [i32], // each one's best among its subsets
    null_leave: bool,
    scatter: bool,
    zeta_pool_min: usize,
    base_freqs: &'a [u8],
    seed: RunSeed,
    window: (usize, usize), // the tiles a board holds, fewest and most
    board_span: u64,        // boards before the targets repeat
    completion_weights: bool,
    per_board_centering: bool,
    empty_rank: usize,
    possible: usize, // what the progress counts against
    quiet: bool,
    t0: std::time::Instant,
}

// a board: a game played until the board holds its target of tiles (the
// window's tiles in turn by the board's number), then every full rack drawable
// from its unseen tiles valued at its best equity, into the generation's sums
#[inline]
fn census_board<K: GameKind, N: kwg::Node + Sync + Send>(
    cg: &CensusGen<'_, N>,
    w: &mut CensusWorker<K>,
    b: u64,
    boards: u64,
    shared: &std::sync::Mutex<CensusSums>,
) -> error::Returns<()> {
    let game_config = cg.game_config;
    let lat = cg.lat;
    let lo = lat.full_rack_start();
    let rack_size = lat.rack_size();
    let (low_tiles, high_tiles) = cg.window;
    let mut rng = GameRng::from_stream(&cg.seed, b);
    let log_first = !cg.quiet && b == 0;
    let target = if high_tiles <= low_tiles {
        low_tiles
    } else {
        low_tiles + ((b % cg.board_span) as usize)
    };
    let mut tries = 0u64;
    let t_slot = std::time::Instant::now();
    let mut ticked = 0u64;
    loop {
        w.game_state
            .reset_and_draw_tiles_double_ended(game_config, &mut rng);
        // who goes first, drawn from the game's own stream, as autoplay draws
        // it
        w.game_state.turn = rng.random_range(0..game_config.num_players());
        let mut got = false;
        loop {
            let fill = w.game_state.board_tiles.iter().filter(|&&t| t != 0).count();
            if fill >= target {
                got = fill <= high_tiles;
                break;
            }
            w.game_state.players[w.game_state.turn as usize]
                .rack
                .sort_unstable();
            let board_snapshot = &movegen::BoardSnapshot::new(
                &w.game_state.board_tiles,
                game_config,
                cg.graphs,
                if w.game_state.turn == 0 {
                    cg.klv0
                } else {
                    cg.klv1
                },
            );
            let play = w.game_generator.best(&movegen::GenMovesParams {
                board_snapshot,
                rack: &w.game_state.current_player().rack,
                max_gen: 1,
                num_exchanges_by_this_player: w.game_state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            })?;
            w.game_state
                .play_of::<ScorerOf<K>, _>(game_config, &mut rng, &play.play)?;
            let ended = w
                .game_state
                .check_game_ended(game_config, &mut w.final_scores)?;
            w.game_state.next_turn()?;
            if !matches!(ended, game_state::CheckGameEnded::NotEnded) {
                break;
            }
        }
        if got {
            break;
        }
        tries += 1;
        let secs = t_slot.elapsed().as_secs();
        if !cg.quiet && secs > ticked {
            ticked = secs;
            writeln!(
                boxed_stdout_or_stderr(),
                "census: board slot {b} after {secs}s, {tries} {}, none stopped in window [{low_tiles},{high_tiles}]",
                text::plural(&tries, "game", "games")
            )
            .ok();
        }
    }

    // the board's unseen tiles: every tile the board does not hold
    w.unseen_tally.clone_from_slice(cg.base_freqs);
    for &t in w.game_state.board_tiles.iter() {
        if t != 0 {
            let base = ScorerOf::<K>::held_tile(t);
            w.unseen_tally[base as usize] = w.unseen_tally[base as usize].saturating_sub(1);
        }
    }

    // the best score placing exactly each multiset, 0 where it can only be
    // exchanged
    w.sheet.iter_mut().for_each(|v| *v = 0);
    let num_blanks_eff = (w.unseen_tally[0] as usize).min(rack_size);
    let ts = std::time::Instant::now();
    let n_cand = w.move_generator.fill_sheet(
        &w.game_state.board_tiles,
        SpellTables {
            game_config,
            graphs: cg.graphs,
            klv: cg.klv0,
            lat,
        },
        SpellPool {
            unseen_tally: &w.unseen_tally,
            num_blanks_eff,
            rack_size,
            phase: BoardPhase::Midgame,
        },
        (&mut w.movegen_rack, &mut w.blank_deltas),
        &mut w.sheet,
    )?;
    if log_first {
        writeln!(
            boxed_stdout_or_stderr(),
            "  step1 sheet: {} {} in pool -> {n_cand} candidate {} (unstored) in {:?}",
            w.movegen_rack.len(),
            text::plural(&w.movegen_rack.len(), "tile", "tiles"),
            text::plural(&n_cand, "play", "plays"),
            ts.elapsed(),
        )
        .ok();
    }

    let ts = std::time::Instant::now();
    w.num_board.fill(0);
    w.den_board.fill(0);
    w.ways_board.fill(0);
    let pool: usize = w.unseen_tally.iter().map(|&c| c as usize).sum();
    let board = census::ApportionBoard {
        sheet: &w.sheet,
        leave: cg.leave,
        leave_max: cg.leave_max,
        unseen: &w.unseen_tally,
    };
    let mode = || census::ApportionMode {
        zeta: pool >= cg.zeta_pool_min,
        null_leave: cg.null_leave,
        scatter: cg.scatter,
    };
    if cg.completion_weights {
        let narrow = census::apportion_fused_completions::<i64>(
            lat,
            cg.add_table,
            &board,
            census::ApportionOut {
                num: &mut w.num_board,
                den: &mut w.den_board,
                ways: &mut w.ways_board,
            },
            &mut w.maxsheet,
            mode(),
        )?;
        if !narrow {
            w.wide_board.resize(lo, 0);
            w.wide_board.fill(0);
            assert!(census::apportion_fused_completions::<i128>(
                lat,
                cg.add_table,
                &board,
                census::ApportionOut {
                    num: &mut w.wide_board,
                    den: &mut w.den_board,
                    ways: &mut w.ways_board,
                },
                &mut w.maxsheet,
                mode(),
            )?);
        }
        // each multiset's mean on this board, in the buffer: below the full
        // racks, over the racks completing it; a full rack its best, where
        // drawable
        let (below, full) = w.maxsheet.split_at_mut(lo);
        for (idx, slot) in below.iter_mut().enumerate() {
            let den = w.den_board[idx];
            *slot = if den == 0 {
                census::UNPLAYABLE.raw()
            } else if narrow {
                census::ApportionSum::mean(w.num_board[idx], den)?
            } else {
                census::ApportionSum::mean(w.wide_board[idx], den)?
            };
        }
        for (slot, &ways) in full.iter_mut().zip(&w.ways_board) {
            if ways == 0 {
                *slot = census::UNPLAYABLE.raw();
            }
        }
        if log_first {
            writeln!(
                boxed_stdout_or_stderr(),
                "  step3 full-rack: {:?}",
                ts.elapsed()
            )
            .ok();
        }
        let mut g = lock_even_if_poisoned(shared);
        let CensusSums {
            sums,
            counts,
            completed,
            valued,
        } = &mut *g;
        *valued += sum_census_board(
            &w.maxsheet,
            cg.empty_rank,
            cg.per_board_centering,
            sums,
            counts,
        );
        *completed += 1;
        if !cg.quiet {
            writeln!(
                boxed_stdout_or_stderr(),
                "census: board {}/{} done ({}s), {} of {} {} valued so far",
                *completed,
                boards,
                cg.t0.elapsed().as_secs(),
                *valued,
                cg.possible,
                text::plural(&cg.possible, "leave", "leaves"),
            )
            .ok();
        }
    } else {
        // each full rack drawable from the unseen tiles (ways, its ways to be
        // drawn) and its best equity (maxsheet); the shorter multisets' sums
        // the walk also makes are not read
        census::apportion_fused::<i64>(
            lat,
            cg.add_table,
            &board,
            census::ApportionOut {
                num: &mut w.num_board,
                den: &mut w.den_board,
                ways: &mut w.ways_board,
            },
            &mut w.maxsheet,
            mode(),
        )?;
        if log_first {
            writeln!(
                boxed_stdout_or_stderr(),
                "  step3 full-rack: {:?}",
                ts.elapsed()
            )
            .ok();
        }
        let mut g = lock_even_if_poisoned(shared);
        let CensusSums {
            sums,
            counts,
            completed,
            valued,
        } = &mut *g;
        for (k, &ways) in w.ways_board.iter().enumerate() {
            if ways > 0 {
                *valued += u64::from(counts[k] == 0);
                sums[k] += i64::from(w.maxsheet[lo + k]);
                counts[k] += 1;
            }
        }
        *completed += 1;
        if !cg.quiet {
            writeln!(
                boxed_stdout_or_stderr(),
                "census: board {}/{} done ({}s), {} of {} full {} sampled so far",
                *completed,
                boards,
                cg.t0.elapsed().as_secs(),
                *valued,
                cg.possible,
                text::plural(&cg.possible, "rack", "racks"),
            )
            .ok();
        }
    }
    Ok(())
}

// a generation's boards from `from` up to `to`, on the workers' threads, each
// taking the next board until none is left or a thread fails, into its sums
#[inline]
fn census_boards<K: GameKind, N: kwg::Node + Sync + Send>(
    cg: &CensusGen<'_, N>,
    workers: &mut [CensusWorker<K>],
    from: u64,
    to: u64,
    shared: &std::sync::Mutex<CensusSums>,
) -> error::Returns<()> {
    let order = &BoardOrder::new(from, to, cg.board_span);
    let next_board = &std::sync::atomic::AtomicU64::new(0);
    parallelism::run_all(workers.iter_mut().map(|w| {
        move || -> error::Returns<()> {
            let claims = parallelism::Claims {
                next: next_board,
                end: to - from,
            };
            while let Some(i) = claims.next() {
                census_board::<K, _>(cg, w, order.board(i), to, shared)?;
            }
            Ok(())
        }
    }))?;
    Ok(())
}

// out, a share a thread: f(the index of a share's first, the share)
#[inline]
fn census_shares<T: Send>(
    out: &mut [T],
    threads: usize,
    f: impl Fn(usize, &mut [T]) -> error::Returns<()> + Sync,
) -> error::Returns<()> {
    let share = out.len().div_ceil(threads.max(1)).max(1);
    let f = &f;
    parallelism::run_all(
        (out.chunks_mut(share).enumerate()).map(|(c, chunk)| move || f(c * share, chunk)),
    )?;
    Ok(())
}

// whether the tiles hold each multiset of the lattice
#[inline]
fn census_held(
    lat: &census::MultisetLattice,
    freqs: &[u8],
    threads: usize,
) -> error::Returns<Vec<bool>> {
    let mut held = lat.dense(false)?;
    census_shares(&mut held, threads, |from, share| {
        let mut tally = vec![0u8; lat.num_letters()];
        for (j, slot) in share.iter_mut().enumerate() {
            lat.unrank_into(from + j, &mut tally)?;
            *slot = tally.iter().zip(freqs).all(|(&c, &f)| c <= f);
        }
        Ok(())
    })?;
    Ok(held)
}

// below a multiset's own samples, the least its racks' samples must number for
// its value to stand alone, else its neighbors' join them (generate)
const SMOOTH_MIN: u64 = 50;

// generate's leaves (generate_leaves, generate-full) from a census
// generation's full racks, on the lattice: each multiset the bag holds, from a
// tile to a full rack, the mean of its full racks sampled, each its own mean,
// weighted by the draws completing the multiset to it from the bag less the
// multiset; below SMOOTH_MIN samples among its racks, its neighbors' sums
// (generate_neighbors) join its own; then less the empty multiset's. In
// points, NaN where none; and how many it smooths
#[inline]
fn census_generate(
    lat: &census::MultisetLattice,
    add: &census::AddTable,
    bag: &[u8],
    held: &[bool],
    (sums, counts): (&[i64], &[u64]),
    threads: usize,
) -> error::Returns<(Vec<f64>, u64)> {
    let n = lat.num_letters();
    let lo = lat.full_rack_start();
    let rack_size = lat.rack_size();
    let bag_size: usize = bag.iter().map(|&c| c as usize).sum();
    // each multiset's sums over its full racks sampled, of their means and of
    // their weights: a full rack's its mean and 1; below, the average over the
    // bag's next tile (dynamic_leaves_of_pool), which keeps each ratio
    let mut sum = lat.dense([0f64; 2])?;
    for (k, (&s, &c)) in sums.iter().zip(counts).enumerate() {
        if c > 0 {
            sum[lo + k] = [s as f64 / f64::from(equity::SCALE) / c as f64, 1.0];
        }
    }
    for size in (0..rack_size).rev() {
        let (start, end) = (lat.size_start(size), lat.size_start(size + 1));
        let (head, up) = sum.split_at_mut(end);
        let up = &*up;
        let left = bag_size.saturating_sub(size).max(1) as f64;
        census_shares(&mut head[start..], threads, |from, share| {
            let mut tally = vec![0u8; n];
            for (j, slot) in share.iter_mut().enumerate() {
                let idx = start + from + j;
                if !held[idx] {
                    continue;
                }
                lat.unrank_into(idx, &mut tally)?;
                let mut acc = [0f64; 2];
                for t in 0..n {
                    let r = bag[t] - tally[t];
                    if r != 0 {
                        let [m, w] = up[add.add(idx, t) - end];
                        acc[0] += f64::from(r) * m;
                        acc[1] += f64::from(r) * w;
                    }
                }
                *slot = [acc[0] / left, acc[1] / left];
            }
            Ok(())
        })?;
    }
    // each multiset's samples among its full racks
    let mut support = lat.dense(0u64)?;
    support[lo..].copy_from_slice(counts);
    for t in 0..n {
        match add.letter(t) {
            Some(to) => {
                for (idx, &sp) in to.iter().enumerate().rev() {
                    support[idx] += support[sp as usize];
                }
            }
            None => {
                for idx in (0..lo).rev() {
                    support[idx] += support[add.add(idx, t)];
                }
            }
        }
    }
    let empty = lat.size_start(0);
    let [m0, w0] = sum[empty];
    if w0 == 0.0 {
        return Err("no rack was sampled".into());
    }
    let mean_equity = m0 / w0;
    let mut value = lat.dense(f64::NAN)?;
    let smoothed = std::sync::atomic::AtomicU64::new(0);
    let first = lat.size_start(1);
    census_shares(&mut value[first..], threads, |from, share| {
        let mut tally = vec![0u8; n];
        let mut own = 0u64;
        for (j, slot) in share.iter_mut().enumerate() {
            let idx = first + from + j;
            if !held[idx] {
                continue;
            }
            let [m, w] = sum[idx];
            let v = if w > 0.0 && support[idx] >= SMOOTH_MIN {
                m / w
            } else {
                // its own few samples and its neighbors': each multiset a tile
                // other than a blank short and another such tile more
                lat.unrank_into(idx, &mut tally)?;
                let (mut sm, mut sw) = (m, w);
                for a in 1..n {
                    if tally[a] == 0 {
                        continue;
                    }
                    tally[a] -= 1;
                    let short = lat.rank(&tally)? as usize;
                    tally[a] += 1;
                    for b in (1..n).filter(|&b| b != a) {
                        let [bm, bw] = sum[add.add(short, b)];
                        sm += bm;
                        sw += bw;
                    }
                }
                if sw > 0.0 {
                    own += 1;
                    sm / sw
                } else {
                    f64::NAN
                }
            };
            *slot = v - mean_equity;
        }
        smoothed.fetch_add(own, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    })?;
    Ok((value, smoothed.into_inner()))
}

// each multiset's mean over the boards that valued it, less the empty
// multiset's, in points, as generate --leave-rows reads them from the summary;
// NaN where no board valued it
#[inline]
fn census_board_means(
    lat: &census::MultisetLattice,
    sums: &[i64],
    counts: &[u64],
) -> error::Returns<Vec<f64>> {
    let empty = lat.size_start(0);
    if counts[empty] == 0 {
        return Err("no rack was sampled".into());
    }
    let mean = |idx: usize| sums[idx] as f64 / f64::from(equity::SCALE) / counts[idx] as f64;
    let mean_equity = mean(empty);
    let mut value = lat.dense(f64::NAN)?;
    for idx in lat.size_start(1)..lat.len() {
        if counts[idx] > 0 {
            value[idx] = mean(idx) - mean_equity;
        }
    }
    Ok(value)
}

// each multiset the bag holds still without a value, by size from one tile to
// max_keep, takes the mean over its tiles of the multiset without that tile,
// those with values, as generate fills them in, a tile alone taking the empty
// multiset's 0 (each value is taken less its mean); so every one has a value:
// how many it fills
#[inline]
fn census_fill_in(
    lat: &census::MultisetLattice,
    held: &[bool],
    value: &mut [f64],
    max_keep: usize,
) -> error::Returns<u64> {
    let n = lat.num_letters();
    let mut tally = vec![0u8; n];
    let mut filled = 0u64;
    for size in 1..=max_keep {
        for idx in lat.size_start(size)..lat.size_start(size + 1) {
            if !held[idx] || !value[idx].is_nan() {
                continue;
            }
            lat.unrank_into(idx, &mut tally)?;
            let (mut vn, mut vd) = (0.0f64, 0i64);
            // its last tile first, as generate takes them
            for t in (0..n).rev() {
                let c = tally[t];
                if c == 0 {
                    continue;
                }
                tally[t] -= 1;
                let v = if size == 1 {
                    0.0
                } else {
                    value[lat.rank(&tally)? as usize]
                };
                tally[t] += 1;
                if !v.is_nan() {
                    for _ in 0..c {
                        vn += v;
                        vd += 1;
                    }
                }
            }
            if vd > 0 {
                value[idx] = vn / vd as f64;
                filled += 1;
            }
        }
    }
    Ok(filled)
}

// each value as buildlex takes it from the text generate writes
// (klv::value_text_into, then f32::from_str); NaN where none
#[inline]
fn census_values_f32(value: &[f64], threads: usize) -> error::Returns<Vec<f32>> {
    let mut out = vec![f32::NAN; value.len()];
    census_shares(&mut out, threads, |from, share| {
        let mut text = String::new();
        for (j, slot) in share.iter_mut().enumerate() {
            let v = value[from + j];
            if v.is_finite() {
                klv::value_text_into(v, &mut text);
                *slot = f32::from_str(&text)?;
            }
        }
        Ok(())
    })?;
    Ok(out)
}

// a multiset's tiles, as a rack
#[inline]
fn census_rack_text(alphabet: &alphabet::Alphabet, tally: &[u8], out: &mut String) {
    out.clear();
    for (t, &c) in tally.iter().enumerate() {
        for _ in 0..c {
            out.push_str(alphabet.of_rack(t as u8).unwrap());
        }
    }
}

// a census generation's summary, as autoplay-summarize writes one: a totals
// row, then each multiset sampled, the sum of its values in points and their
// count. sums and counts start at the lattice's `from`: at the full racks, the
// totals row sums theirs; at the empty multiset (with completion_weights, each
// multiset's mean on each board), the totals row is its own. And how many rows
// follow the totals
#[inline]
fn census_summary_bytes(
    lat: &census::MultisetLattice,
    alphabet: &alphabet::Alphabet,
    (sums, counts, from): (&[i64], &[u64], usize),
    threads: usize,
) -> error::Returns<(Vec<u8>, usize)> {
    let mut totals = csv::Writer::from_writer(Vec::new());
    let rows_from = if from == 0 {
        totals.serialize(("", sums[0] as f64 / f64::from(equity::SCALE), counts[0]))?;
        1
    } else {
        let mut total_points = 0f64;
        let mut total_count = 0u64;
        for (&sum, &count) in sums.iter().zip(counts) {
            if count > 0 {
                total_points += sum as f64 / f64::from(equity::SCALE);
                total_count += count;
            }
        }
        totals.serialize(("", total_points, total_count))?;
        from
    };
    let mut bytes = totals.into_inner().map_err(|e| e.into_error())?;
    let rows = rows_from..lat.len();
    let share = rows.len().div_ceil(threads.max(1)).max(1);
    let shares = parallelism::run_all(rows.step_by(share).map(|first| {
        move || -> error::Returns<(Vec<u8>, usize)> {
            let mut out = csv::Writer::from_writer(Vec::new());
            let mut tally = vec![0u8; lat.num_letters()];
            let mut rack = String::new();
            let mut written = 0usize;
            for idx in first..(first + share).min(lat.len()) {
                let k = idx - from;
                if counts[k] == 0 {
                    continue;
                }
                lat.unrank_into(idx, &mut tally)?;
                census_rack_text(alphabet, &tally, &mut rack);
                out.serialize((&rack, sums[k] as f64 / f64::from(equity::SCALE), counts[k]))?;
                written += 1;
            }
            Ok((out.into_inner().map_err(|e| e.into_error())?, written))
        }
    }))?;
    let mut num_rows = 0usize;
    for (share_bytes, written) in shares {
        bytes.extend_from_slice(&share_bytes);
        num_rows += written;
    }
    Ok((bytes, num_rows))
}

// a table's leaves as generate writes them: each multiset the bag holds with a
// value, from a tile to max_keep, shorter first and each size by its tiles,
// and its value; and how many
#[inline]
fn census_leaves_csv(
    lat: &census::MultisetLattice,
    alphabet: &alphabet::Alphabet,
    value: &[f64],
    max_keep: usize,
    threads: usize,
) -> error::Returns<(Vec<u8>, usize)> {
    // within a size, the lattice ranks a multiset's tiles in falling order
    let order = (1..=max_keep)
        .flat_map(|size| (lat.size_start(size)..lat.size_start(size + 1)).rev())
        .filter(|&idx| !value[idx].is_nan())
        .collect::<Vec<_>>();
    let share = order.len().div_ceil(threads.max(1)).max(1);
    let shares = parallelism::run_all(order.chunks(share).map(|part| {
        move || -> error::Returns<Vec<u8>> {
            let mut out = csv::Writer::from_writer(Vec::new());
            let mut tally = vec![0u8; lat.num_letters()];
            let mut rack = String::new();
            let mut text = String::new();
            for &idx in part {
                lat.unrank_into(idx, &mut tally)?;
                census_rack_text(alphabet, &tally, &mut rack);
                klv::value_text_into(value[idx], &mut text);
                out.serialize((&rack, &text))?;
            }
            Ok(out.into_inner().map_err(|e| e.into_error())?)
        }
    }))?;
    Ok((shares.concat(), order.len()))
}

// a table's klv2, its leaves those of the layout (the bag's, up to its size),
// every one valued (census_fill_in)
#[inline]
fn census_table_klv2(layout: &CensusKlvLayout, values: &[f32]) -> error::Returns<(Vec<u8>, usize)> {
    let all = (layout.order.iter())
        .map(|&idx| values[idx as usize])
        .collect::<Vec<_>>();
    if all.iter().any(|v| v.is_nan()) {
        return Err("a leave of the table has no value".into());
    }
    Ok((census_klv2_of(layout, &all), all.len()))
}

// the fewest boards that any full rack the tiles can make is valued on, from
// each full rack's count, the lattice's first full rack first
#[inline]
fn least_full_rack_boards(
    lat: &census::MultisetLattice,
    full_counts: &[u64],
    freqs: &[u8],
) -> error::Returns<u64> {
    let lo = lat.full_rack_start();
    let mut tally = vec![0u8; lat.num_letters()];
    let mut least = None::<u64>;
    for (k, &c) in full_counts.iter().enumerate() {
        lat.unrank_into(lo + k, &mut tally)?;
        if tally.iter().zip(freqs).all(|(&have, &freq)| have <= freq) {
            least = Some(least.map_or(c, |l| l.min(c)));
        }
    }
    Ok(least.unwrap_or(0))
}

// how many boards the last generation adds when its least-covered full rack
// has `least` of the `min_boards` it wants after `boards`: as many as that
// rack's rate says it needs and at least one a thread, but never more than
// have been run, since a rate read off a rack seen on few boards (or none) is
// rough, and the next round reads it again off twice the boards
#[inline]
fn census_more_boards(boards: u64, least: u64, min_boards: u64, threads: u64) -> u64 {
    if least >= min_boards {
        return 0;
    }
    let want =
        (u128::from(boards) * u128::from(min_boards - least)).div_ceil(u128::from(least.max(1)));
    (want.min(u128::from(boards)) as u64).max(threads)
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

// the multisets of up to a rack the tiles can make at all, each letter at most
// its freq: by size, the coefficients of a product of one polynomial a letter
#[inline]
fn census_possible_multisets(freqs: &[u8], rack_size: usize) -> usize {
    let mut ways = vec![0usize; rack_size + 1];
    ways[0] = 1;
    for &freq in freqs {
        for size in (1..=rack_size).rev() {
            for k in 1..=(freq as usize).min(size) {
                ways[size] = ways[size].saturating_add(ways[size - k]);
            }
        }
    }
    (ways.iter()).fold(0, |sum: usize, &ways| sum.saturating_add(ways))
}

#[inline]
fn generate_census_leaves<K: GameKind, N: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    (arc_klv0, arc_klv1): KlvPair,
    CensusParams {
        board_counts,
        seed,
        threads,
        min_boards,
        full,
        completion_weights,
        per_board_centering,
        lean,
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
    // the boards' targets repeat with this period (census_board)
    let board_span = if high_tiles <= low_tiles {
        1
    } else {
        (high_tiles - low_tiles + 1) as u64
    };

    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    writeln!(
        boxed_stdout_or_stderr(),
        "census: lattice {} {} (letters {num_letters}, rack_size {rack_size}), \
         window [{low_tiles},{high_tiles}] of {num_tiles} {}",
        lat.len(),
        text::plural(&lat.len(), "leave", "leaves"),
        text::plural(&num_tiles, "tile", "tiles"),
    )?;

    let add_table = {
        let t = std::time::Instant::now();
        let at = census::AddTable::new_with_threads(&lat, threads, true);
        writeln!(
            boxed_stdout_or_stderr(),
            "census: add-table {} {} x {num_letters} {} built in {:?}",
            lat.full_rack_start(),
            text::plural(&lat.full_rack_start(), "row", "rows"),
            text::plural(&num_letters, "letter", "letters"),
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
    // lattices of the 27 to 29 letter alphabets, where it was timed faster,
    // and the 33 letter ones, where it was slower. Both give the same values.
    let scatter = lat.len() <= 12000000;

    let base_freqs: Vec<u8> = (0..alphabet.len()).map(|t| alphabet.freq(t)).collect();

    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    if completion_weights {
        writeln!(
            boxed_stdout_or_stderr(),
            "census: weighting draws after setting aside each leave",
        )?;
    }
    if per_board_centering {
        writeln!(
            boxed_stdout_or_stderr(),
            "census: centering leaves on each board"
        )?;
    }

    let gens = (board_counts.iter())
        .try_fold(0usize, |gens, &(runs, _)| gens.checked_add(runs))
        .ok_or("census has more generations than can be counted")?;
    let max_boards = (board_counts.iter().map(|&(_, n)| n).max())
        .unwrap_or(1)
        .max(1);
    let board_counts = (board_counts.iter()).flat_map(|&(runs, n)| std::iter::repeat_n(n, runs));
    let run_epoch = run_stamp();
    let lat_len = lat.len();
    let lo = lat.full_rack_start();
    let empty_rank = lat.rank(&vec![0u8; num_letters])? as usize;
    let possible = if completion_weights {
        census_possible_multisets(&base_freqs, rack_size)
    } else {
        census_possible_full_racks(&base_freqs, rack_size)
    };
    let num_threads = threads.max(1).min(usize::try_from(max_boards)?);
    writeln!(
        boxed_stdout_or_stderr(),
        "census: {num_threads} {} over [{}] boards/gen",
        text::plural(&num_threads, "thread", "threads"),
        error::Joined(board_counts.clone(), ", ")
    )?;

    // every multiset the tiles hold, and a generation's table's klv2 but its
    // values: each of them from a tile to a full rack
    let held = census_held(&lat, &base_freqs, threads)?;
    let full_layout = census_klv2_layout(&lat, &|idx| held[idx], rack_size)?;
    let max_keep = if full {
        rack_size
    } else {
        rack_size.saturating_sub(1)
    };

    let graphs = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;
    let mut workers = Vec::new();
    for _ in 0..num_threads {
        workers.push(CensusWorker::<K> {
            game_state: game_state::GameState::new(&game_config),
            move_generator: K::Moves::new_in(&game_config),
            game_generator: BestOf::<K>::new(&game_config, lean),
            sheet: lat.dense(census::UNPLAYABLE.raw())?,
            blank_deltas: Vec::new(),
            num_board: vec![0i64; lo],
            den_board: vec![0u64; lo],
            ways_board: vec![0u64; lat_len - lo],
            wide_board: Vec::new(),
            maxsheet: lat.dense(0i32)?,
            unseen_tally: vec![0u8; num_letters],
            movegen_rack: Vec::new(),
            final_scores: vec![0; game_config.num_players() as usize],
        });
    }
    // where a generation's sums start in the lattice
    let sums_from = if completion_weights { 0 } else { lo };

    let mut klvs = (arc_klv0, arc_klv1);
    for (g, gen_boards) in board_counts.enumerate() {
        let gen_seed = seed.wrapping_add(g as u64);
        // each multiset's leave from player 1's leaves, from one walk of them
        let mut leave = lat.dense(0i32)?;
        census::fill_lattice_klv_leaves(&lat, &mut leave, &klvs.0);
        let leave_max = if scatter {
            let mut leave_max = lat.dense(0i32)?;
            census::subset_max_transform(&lat, &add_table, &leave, &mut leave_max);
            leave_max
        } else {
            Vec::new()
        };
        let cg = CensusGen {
            game_config: &game_config,
            graphs,
            lat: &lat,
            add_table: &add_table,
            klv0: &klvs.0,
            klv1: &klvs.1,
            leave: &leave,
            leave_max: &leave_max,
            null_leave: leave.iter().all(|&x| x == 0),
            scatter,
            zeta_pool_min,
            base_freqs: &base_freqs,
            seed: gen_seed.clone(),
            window: (low_tiles, high_tiles),
            board_span,
            completion_weights,
            per_board_centering,
            empty_rank,
            possible,
            quiet,
            t0,
        };
        let shared = std::sync::Mutex::new(CensusSums {
            sums: vec![0i64; lat_len - sums_from],
            counts: vec![0u64; lat_len - sums_from],
            completed: 0,
            valued: 0,
        });
        let mut boards = gen_boards;
        census_boards::<K, _>(&cg, &mut workers, 0, boards, &shared)?;
        if g + 1 == gens && min_boards > 0 {
            loop {
                let more = {
                    let g = lock_even_if_poisoned(&shared);
                    let least =
                        least_full_rack_boards(&lat, &g.counts[lo - sums_from..], &base_freqs)?;
                    let more = census_more_boards(boards, least, min_boards, num_threads as u64);
                    if more > 0 {
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "census: the least-covered full rack is valued on {least} of {min_boards} {} after {boards}: {more} {} more",
                            text::plural(&min_boards, "board", "boards"),
                            text::plural(&more, "board", "boards"),
                        )?;
                    } else {
                        writeln!(
                            boxed_stdout_or_stderr(),
                            "census: every full rack drawable from the tiles is valued on {min_boards} {} or more ({least} the fewest) after {boards}",
                            text::plural(&min_boards, "board", "boards"),
                        )?;
                    }
                    more
                };
                if more == 0 {
                    break;
                }
                census_boards::<K, _>(&cg, &mut workers, boards, boards + more, &shared)?;
                boards += more;
            }
        }
        let CensusSums { sums, counts, .. } = shared
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // the generation's table, every leave the tiles hold up to a full rack
        let (mut value, smoothed) = if completion_weights {
            (census_board_means(&lat, &sums, &counts)?, 0)
        } else {
            census_generate(
                &lat,
                &add_table,
                &base_freqs,
                &held,
                (&sums, &counts),
                threads,
            )?
        };
        let filled = census_fill_in(&lat, &held, &mut value, rack_size)?;
        let values = census_values_f32(&value, threads)?;
        let (bin, num_leaves) = census_table_klv2(&full_layout, &values)?;
        let (summary, num_rows) =
            census_summary_bytes(&lat, alphabet, (&sums, &counts, sums_from), threads)?;
        let table_name = write_whole(&format!("census-gen-{run_epoch}-{:02}.klv2", g + 1), &bin)?;
        let summary_name = write_whole(
            &if g + 1 < gens {
                format!("census-gen-{run_epoch}-{:02}.csv", g + 1)
            } else {
                format!("census-summary-{run_epoch}.csv")
            },
            &summary,
        )?;
        writeln!(
            boxed_stdout_or_stderr(),
            "census: gen {}/{gens} done ({}s), seed {gen_seed}, {boards} {}: {num_leaves} {} to {} (smoothed {smoothed}, filled in {filled}), {num_rows} {} summarized to {}",
            g + 1,
            t0.elapsed().as_secs(),
            text::plural(&boards, "board", "boards"),
            text::plural(&num_leaves, "leave", "leaves"),
            error::ShellWord(&table_name),
            text::plural(&(num_rows as u64), "row", "rows"),
            error::ShellWord(&summary_name),
        )?;

        if g + 1 < gens {
            // the next generation plays with the table as a read of its file
            // takes it
            let next = klv::kbwg_from_bytes_alloc(bin)?;
            game_config.check_klv(&next)?;
            let next = std::sync::Arc::new(next);
            klvs = (std::sync::Arc::clone(&next), next);
            continue;
        }

        // the last generation's table again, up to max_keep tiles: as csv, and
        // as klv2
        let (leaves_csv, num_rows) = census_leaves_csv(&lat, alphabet, &value, max_keep, threads)?;
        let csv_name = write_whole(&format!("census-leaves-{run_epoch}.csv"), &leaves_csv)?;
        writeln!(
            boxed_stdout_or_stderr(),
            "census: wrote {num_rows} {} to {} in {}s",
            text::plural(&num_rows, "leave", "leaves"),
            error::ShellWord(&csv_name),
            t0.elapsed().as_secs(),
        )?;
        let (bin, num_leaves) = if max_keep == rack_size {
            (bin, num_leaves)
        } else {
            let layout = census_klv2_layout(&lat, &|idx| held[idx], max_keep)?;
            census_table_klv2(&layout, &values)?
        };
        let klv_name = write_whole(&format!("census-leaves-{run_epoch}.klv2"), &bin)?;
        writeln!(
            boxed_stdout_or_stderr(),
            "census: wrote klv2 to {} ({num_leaves} {})",
            error::ShellWord(&klv_name),
            text::plural(&num_leaves, "leave", "leaves")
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
    leave_rows: bool,
    threads: usize,
    quiet: bool,
) -> error::Returns<()> {
    let mut stdout_or_stderr = boxed_stdout_or_stderr();

    let num_letters = game_config.alphabet().len() as usize;
    let mut exchange_buffer = Vec::with_capacity(game_config.rack_size() as usize);
    let mut rack_bytes = Vec::new();
    let mut tally = vec![0u8; num_letters];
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
                "After {elapsed_time_secs} {}, have read {rows_read} {}",
                text::plural(&elapsed_time_secs, "second", "seconds"),
                text::plural(&rows_read, "row", "rows")
            )?;
        }
        read?;
        if record.len() < 3 {
            return Err("a summary line has fewer than 3 fields".into());
        }
        parse_rack(&rack_reader, &record[0], &mut rack_bytes)?;
        if !leave_rows {
            tally.fill(0);
            for &tile in &rack_bytes {
                let count = &mut tally[tile as usize];
                *count = (count.checked_add(1))
                    .ok_or("a summary's rack has more of a tile than any game")?;
            }
        }
        let thing = Cumulate {
            equity: f64::from_str(&record[1])?,
            count: u64::from_str(&record[2])?,
        };
        add_row(&mut full_rack_map, &rack_bytes, thing)?;
    }
    drop(csv_in);
    // ("", total_equity, row_count) must exist; of leave rows, it is the empty
    // leave's own, kept as such
    if !leave_rows {
        full_rack_map
            .remove([][..].into())
            .ok_or("input file does not include totals line")?;
    }

    let leave_size = game_config.rack_size() - 1 + u8::from(IS_FULL_RACK);

    // subrack_map[subrack] = sum(full_rack_map[subrack + completion]), beside
    // each subrack's support. The subracks are shared out among the threads by
    // their hash (shard_of), each thread walking every rack in the map's order
    // and summing only its own subracks, so that every sum adds up in the
    // order one thread alone would add it.
    let num_shards = if leave_rows {
        1
    } else {
        threads.max(1).min(census_possible_multisets(
            &(0..num_letters as u8)
                .map(|tile| game_config.alphabet().freq(tile))
                .collect::<Vec<_>>(),
            usize::from(leave_size),
        ))
    };
    let shard_of = |bytes: &[u8]| -> usize {
        if num_shards == 1 {
            return 0;
        }
        let folded = bytes.iter().fold(bytes.len() as u64, |h, &tile| {
            h.rotate_left(8) ^ u64::from(tile)
        });
        // spread by the 64-bit golden ratio, as in
        // https://prng.di.unimi.it/splitmix64.c
        let h = folded.wrapping_mul(0x9e3779b97f4a7c15);
        (((h >> 32) * num_shards as u64) >> 32) as usize
    };
    let mut subrack_maps = (0..num_shards)
        .map(|_| fash::MyHashMap::<bites::Bites, (Cumulate, u64)>::default())
        .collect::<Vec<_>>();
    if leave_rows {
        // each row a leave already valued, its own sum and count: nothing to
        // split, nor to smooth
        subrack_maps[0] = full_rack_map
            .into_iter()
            .map(|(k, v)| (k, (v, 0)))
            .collect();
    } else {
        let word_prob = prob::WordProbability::new(game_config.alphabet());
        let racks = full_rack_map.iter().collect::<Vec<_>>();
        let unique = std::sync::atomic::AtomicUsize::new(0);
        let (racks, unique, word_prob, shard_of) = (&racks, &unique, &word_prob, &shard_of);
        let jobs = (subrack_maps.iter_mut().enumerate()).map(|(shard, subrack_map)| {
            // the first thread says how far it has walked
            let mut tick_periods =
                (shard == 0 && !quiet).then_some(move_picker::Periods(tick_periods.0));
            move || -> error::Returns<u64> {
                let mut rack_tally = vec![0u8; num_letters];
                let mut full_rack_tally = vec![0u8; num_letters];
                let mut subrack_tally = vec![0u8; num_letters];
                let mut exchange_buffer = Vec::with_capacity(leave_size as usize);
                let mut fits = true;
                for (idx, &(k, fv)) in racks.iter().enumerate() {
                    rack_tally.iter_mut().for_each(|m| *m = 0);
                    k.iter().for_each(|&tile| rack_tally[tile as usize] += 1);
                    full_rack_tally.clone_from(&rack_tally);
                    generate_exchanges(&mut ExchangeEnv {
                        found_exchange_move: |subrack_bytes: &[u8]| {
                            if shard_of(subrack_bytes) != shard {
                                return;
                            }
                            subrack_tally.iter_mut().for_each(|m| *m = 0);
                            subrack_bytes
                                .iter()
                                .for_each(|&tile| subrack_tally[tile as usize] += 1);
                            let w = word_prob.completion_draw_ways(
                                &full_rack_tally,
                                &subrack_tally,
                                word_prob.bag(),
                            );
                            // ways past u64 are given as its most
                            fits &= w != u64::MAX;
                            let (add_equity, add_count) = decompose_contribution(fv, w);
                            match subrack_map.get_mut(subrack_bytes) {
                                Some((v, support)) => {
                                    v.equity += add_equity;
                                    let count = v.count.checked_add(add_count);
                                    fits &= count.is_some();
                                    v.count = count.unwrap_or(u64::MAX);
                                    *support = support.saturating_add(fv.count);
                                }
                                None => {
                                    subrack_map.insert(
                                        subrack_bytes.into(),
                                        (
                                            Cumulate {
                                                equity: add_equity,
                                                count: add_count,
                                            },
                                            fv.count,
                                        ),
                                    );
                                    unique.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        },
                        rack_tally: &mut rack_tally,
                        min_len: 0,
                        max_len: leave_size,
                        exchange_buffer: &mut exchange_buffer,
                    });
                    if !fits {
                        return Err("the ways to draw a rack do not fit in u64".into());
                    }
                    if let Some(tick_periods) = &mut tick_periods {
                        let elapsed_time_secs = t0.elapsed().as_secs();
                        if tick_periods.update(elapsed_time_secs) {
                            let unique =
                                unique.load(std::sync::atomic::Ordering::Relaxed);
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {elapsed_time_secs} {}, have processed {} {} into {unique} unique {}",
                                text::plural(&elapsed_time_secs, "second", "seconds"),
                                idx + 1,
                                text::plural(&(idx + 1), "rack", "racks"),
                                text::plural(&unique, "subrack", "subracks"),
                            )?;
                        }
                    }
                }
                Ok(tick_periods.map_or(0, |p| p.0))
            }
        });
        let periods = parallelism::run_all(jobs)?;
        tick_periods = move_picker::Periods(periods.into_iter().fold(tick_periods.0, u64::max));
    }
    let subracks = subrack_maps.iter().map(|m| m.len()).sum::<usize>();
    writeln!(
        stdout_or_stderr,
        "{subracks} unique {}",
        text::plural(&subracks, "subrack", "subracks")
    )?;
    // take out subrack_map[""] now before it gets smoothed.
    let (
        Cumulate {
            equity: total_equity,
            count: row_count,
        },
        _,
    ) = subrack_maps[shard_of(&[])]
        .remove(&[0u8; 0][..])
        .ok_or("empty-rack entry should not be missing")?;
    if row_count == 0 {
        return Err("no rack was sampled".into());
    }

    let smooth_min = SMOOTH_MIN;
    // each subrack's value, found by its shard's thread, every thread walking
    // every subrack in the same order
    let mut ev_maps = (0..num_shards)
        .map(|_| fash::MyHashMap::<bites::Bites, f64>::default())
        .collect::<Vec<_>>();
    let mut alphabet_freqs = (0..game_config.alphabet().len())
        .map(|tile| game_config.alphabet().freq(tile))
        .collect::<Box<_>>();
    let smoothed = std::sync::atomic::AtomicU64::new(0);
    let periods = {
        let (subrack_maps, smoothed, shard_of, alphabet_freqs) =
            (&subrack_maps, &smoothed, &shard_of, &alphabet_freqs);
        parallelism::run_all((ev_maps.iter_mut().enumerate()).map(|(shard, ev_map)| {
            // the first thread says how far it has walked
            let mut tick_periods =
                (shard == 0 && !quiet).then_some(move_picker::Periods(tick_periods.0));
            move || -> error::Returns<u64> {
                let subrack = |bytes: &[u8]| subrack_maps[shard_of(bytes)].get(bytes);
                let mut alphabet_freqs = alphabet_freqs.clone();
                let mut rack_tally = vec![0u8; num_letters];
                let mut exchange_buffer = Vec::with_capacity(leave_size as usize);
                let mut neighbor_buffer = Vec::with_capacity(leave_size as usize + 1);
                let mut walked = 0u64;
                let mut written = Ok(());
                generate_exchanges(&mut ExchangeEnv {
                    found_exchange_move: |rack_bytes: &[u8]| {
                        walked += 1;
                        if shard_of(rack_bytes) == shard {
                            let mut new_v = if let Some((v, support)) = subrack(rack_bytes) {
                                if leave_rows || *support >= smooth_min {
                                    v.equity / v.count as f64
                                } else {
                                    // perform smoothing if there are too few samples.
                                    f64::NAN
                                }
                            } else {
                                f64::NAN
                            };
                            if new_v.is_nan() && !leave_rows {
                                rack_tally.iter_mut().for_each(|m| *m = 0);
                                rack_bytes
                                    .iter()
                                    .for_each(|&tile| rack_tally[tile as usize] += 1);
                                let mut equity = 0.0f64;
                                let mut count = 0u128;
                                // combine distinct neighbors with the few samples of self.
                                generate_neighbors(
                                    &rack_tally,
                                    0,
                                    false,
                                    false,
                                    &mut neighbor_buffer,
                                    &mut |neighbor_bytes: &[u8]| {
                                        if let Some((v, _)) = subrack(neighbor_bytes) {
                                            equity += v.equity;
                                            count += u128::from(v.count);
                                        }
                                    },
                                );
                                if count > 0 {
                                    new_v = equity / count as f64;
                                    smoothed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            ev_map.insert(rack_bytes.into(), new_v);
                        }
                        if let Some(tick_periods) = &mut tick_periods {
                            let elapsed_time_secs = t0.elapsed().as_secs();
                            if tick_periods.update(elapsed_time_secs) && written.is_ok() {
                                written = writeln!(
                                    boxed_stdout_or_stderr(),
                                    "After {elapsed_time_secs} {}, have processed {walked} {} and smoothed {}",
                                    text::plural(&elapsed_time_secs, "second", "seconds"),
                                    text::plural(&walked, "subrack", "subracks"),
                                    smoothed.load(std::sync::atomic::Ordering::Relaxed),
                                );
                            }
                        }
                    },
                    rack_tally: &mut alphabet_freqs,
                    min_len: 1,
                    max_len: leave_size,
                    exchange_buffer: &mut exchange_buffer,
                });
                written?;
                Ok(tick_periods.map_or(0, |p| p.0))
            }
        }))?
    };
    tick_periods = move_picker::Periods(periods.into_iter().fold(tick_periods.0, u64::max));
    let num_smoothed = smoothed.into_inner();
    let num_values = ev_maps.iter().map(|m| m.len()).sum::<usize>();
    let secs = t0.elapsed().as_secs();
    writeln!(
        stdout_or_stderr,
        "After {secs} {}, have processed {num_values} {} and smoothed {num_smoothed} ({:.1}% below support floor {})",
        text::plural(&secs, "second", "seconds"),
        text::plural(&num_values, "subrack", "subracks"),
        if num_values == 0 {
            0.0
        } else {
            100.0 * num_smoothed as f64 / num_values as f64
        },
        smooth_min,
    )?;
    {
        // make expected values relative to value of empty rack.
        // however, that is before smoothing.
        // no after-smoothing value, because of chicken-and-egg issue.
        // therefore value of empty rack might not be zero after all.
        let mean_equity = total_equity / row_count as f64;
        for v in ev_maps.iter_mut().flat_map(|m| m.values_mut()) {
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
                if ev_maps[shard_of(rack_bytes)]
                    .get(rack_bytes)
                    .unwrap_or(&f64::NAN)
                    .is_nan()
                {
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
                    let mut v = *ev_maps[shard_of(&subrack_bytes[..len_minus_one])]
                        .get(&subrack_bytes[..len_minus_one])
                        .unwrap_or(&f64::NAN);
                    process_subrack(v);
                    for which_tile in (0..len_minus_one).rev() {
                        let c1 = subrack_bytes[which_tile];
                        let c2 = subrack_bytes[len_minus_one];
                        if c1 != c2 {
                            subrack_bytes[which_tile] = c2;
                            subrack_bytes[len_minus_one] = c1;
                            v = *ev_maps[shard_of(&subrack_bytes[..len_minus_one])]
                                .get(&subrack_bytes[..len_minus_one])
                                .unwrap_or(&f64::NAN);
                        }
                        process_subrack(v);
                    }
                    if vd > 0 {
                        // just use straight average.
                        ev_maps[shard_of(rack_bytes)].insert(rack_bytes.into(), vn / vd as f64);
                        num_filled_in += 1;
                    } else if written.is_ok() {
                        written = writeln!(
                            stdout_or_stderr,
                            "not enough samples to derive {}",
                            game_config.alphabet().fmt_rack(rack_bytes)
                        );
                    }
                }
                let elapsed_time_secs = t0.elapsed().as_secs();
                if !quiet && tick_periods.update(elapsed_time_secs) && written.is_ok() {
                    written = writeln!(
                        stdout_or_stderr,
                        "After {elapsed_time_secs} {}, filling in the {len_to_complete}-tile subracks (up to {leave_size}), have filled in {num_filled_in}",
                        text::plural(&elapsed_time_secs, "second", "seconds"),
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
    let secs = t0.elapsed().as_secs();
    writeln!(
        stdout_or_stderr,
        "After {secs} {}, have processed {num_values} {}, smoothed {num_smoothed}, filled in {num_filled_in}",
        text::plural(&secs, "second", "seconds"),
        text::plural(&num_values, "subrack", "subracks"),
    )?;

    let mut kv = ev_maps.into_iter().flatten().collect::<Vec<_>>();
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
    csv_out.flush()?;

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
// as each play is shown; a move's best comes from a generation that places
// only plays forming none of its racks' words.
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
    tied_keys: Vec<Vec<bites::Bites>>, // tied top plays' words as sorted tiles
    tied_best: Vec<Option<equity::Equity>>, // best forming none, if exact
    solved: Vec<(usize, equity::Equity)>, // best avoiding a tied play's racks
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
    // k-th of it goes to each word it forms. Tied top plays with the same
    // racks share one move generation.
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
    // play above the top makes its own words and racks the targets (an
    // existing target keeps its best; a new one starts at the old top); a play
    // at the top adds its own, and raises each target it does not form to the
    // top; a play below raises each target it does not form to its equity. The
    // pass, shown only when nothing was kept, raises only targets nothing else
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
    let seed = seed_or_random(seed.as_ref())?;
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
    struct Worker<'a> {
        full_word_map: fash::MyHashMap<bites::Bites, Cumulate>,
        losses: Losses,
        mutexed_stuffs: &'a std::sync::Mutex<MutexedStuffs>,
    }
    impl Drop for Worker<'_> {
        fn drop(&mut self) {
            let stuffs = &mut *lock_even_if_poisoned(self.mutexed_stuffs);
            for (k, thread_v) in self.full_word_map.drain() {
                if thread_v.count > 0 {
                    stuffs
                        .full_word_map
                        .entry(k)
                        .and_modify(|v| {
                            v.equity += thread_v.equity;
                            v.count += thread_v.count;
                        })
                        .or_insert(thread_v);
                }
            }
            for (k, lost) in self.losses.word_loss.drain() {
                *stuffs.word_loss.entry(k).or_default() += lost;
            }
            for (k, lost) in self.losses.rack_loss.drain() {
                *stuffs.rack_loss.entry(k).or_default() += lost;
            }
            for (k, lost) in self.losses.move_loss.drain() {
                *stuffs.move_loss.entry(k).or_default() += lost;
            }
        }
    }
    let batch_size = num_threads as u64;

    let vocab = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    let failure = std::thread::scope(|s| {
        let threads = parallelism::start(num_threads, || {
            let game_config = std::sync::Arc::clone(&game_config);
            let klv = std::sync::Arc::clone(&klv);
            let num_processed_games = std::sync::Arc::clone(&num_processed_games);
            let run_identifier = std::sync::Arc::clone(&run_identifier);
            let completed_games = std::sync::Arc::clone(&completed_games);
            let logged_games = std::sync::Arc::clone(&logged_games);
            let completed_moves = std::sync::Arc::clone(&completed_moves);
            let mutexed_stuffs = std::sync::Arc::clone(&mutexed_stuffs);
            let seed = seed.clone();
            std::thread::Builder::new().spawn_scoped(s, move || -> error::Returns<()> {
                let graphs = vocab;
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0; game_config.num_players() as usize];
                let mut num_batched_games_here = 0;
                let mut vec_played = Vec::<(bites::Bites, usize)>::new();
                let mut worker = Worker {
                    full_word_map: fash::MyHashMap::default(),
                    losses: Losses::new(&game_config),
                    mutexed_stuffs: &mutexed_stuffs,
                };
                loop {
                    let num_prior_games =
                        num_processed_games.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if num_prior_games >= num_games {
                        num_processed_games.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    let mut rng = GameRng::from_stream(&seed, num_prior_games);

                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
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
                                max_gen: 1, // ties still reach the predicate
                                num_exchanges_by_this_player: game_state
                                    .current_player()
                                    .num_exchanges,
                                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                                dynamic_leaves: None,
                            };
                            let play = worker.losses.play_turn(&params)?;

                            // each word a tied top play formed, with the play
                            // (playing the same word as main+hook or hook+hook
                            // counts once)
                            vec_played.clear();
                            for (at, words) in worker.losses.tied.iter().enumerate() {
                                vec_played.extend(words.iter().map(|word| (word.clone(), at)));
                            }
                            vec_played.sort_unstable();

                            let multiplier = (worker.losses.tied.len() as f64).recip();
                            for same_words in vec_played.chunk_by(|a, b| a.0 == b.0) {
                                let occurrence = same_words.len() as f64 * multiplier;

                                worker
                                    .full_word_map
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
                            worker.losses.add_moves(&params)?;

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
                                    let mut mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
                                    mutex_guard.tick_periods.update(elapsed_time_secs)
                                };
                                if !quiet && tick_changed {
                                    writeln!(boxed_stdout_or_stderr(),
                                        "After {elapsed_time_secs} {}, have played {logged_games} {} ({completed_moves} {}) for {run_identifier}",
                                        text::plural(&elapsed_time_secs, "second", "seconds"),
                                        text::plural(&logged_games, "game", "games"),
                                        text::plural(&completed_moves, "move", "moves")).ok();
                                }
                            }
                            break;
                        }

                        completed_moves.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        game_state.next_turn()?;
                    }
                }
                Ok(())
            })
        });
        match threads {
            Ok(threads) => first_failure(threads),
            Err(e) => Some(e.into()),
        }
    });

    {
        let mutex_guard = lock_even_if_poisoned(&mutexed_stuffs);
        let full_word_map = &mutex_guard.full_word_map;

        let mut total_equity = 0.0;
        let mut row_count = 0;
        for x in full_word_map.values() {
            total_equity += x.equity;
            row_count += x.count;
        }

        writeln!(
            boxed_stdout_or_stderr(),
            "{row_count} {}, {} unique {}",
            text::plural(&row_count, "record", "records"),
            full_word_map.len(),
            text::plural(&full_word_map.len(), "word", "words")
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
        csv_out.flush()?;
    }

    let secs = t0.elapsed().as_secs();
    let games = completed_games.load(std::sync::atomic::Ordering::Relaxed);
    let moves = completed_moves.load(std::sync::atomic::Ordering::Relaxed);
    writeln!(
        boxed_stdout_or_stderr(),
        "After {secs} {}, have played {games} {} ({moves} {}) for {run_identifier}",
        text::plural(&secs, "second", "seconds"),
        text::plural(&games, "game", "games"),
        text::plural(&moves, "move", "moves")
    )?;

    failure.map_or(Ok(()), Err)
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
            "  p1 (klv1): {:.1} ({:.2}%)  p2 (klv2): {:.1} ({:.2}%)",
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
            "  score: p1={:.2} (sd={:.2})  p2={:.2} (sd={:.2})",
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

// which player leads, and the confidence that it does
#[inline]
fn print_compare_lead(p0_total: f64, p1_total: f64, total: u64) -> std::io::Result<()> {
    let corrected_pct = (p0_total.max(p1_total) - 0.5) / total as f64;
    if corrected_pct > 0.5 {
        let z = (corrected_pct - 0.5) * 2.0 * (total as f64).sqrt();
        let confidence = stats::NormalDistribution::cumulative_normal_density(z) * 100.0;
        let leading = if p0_total > p1_total {
            "p1 (klv1)"
        } else {
            "p2 (klv2)"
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
        "WCMP_P1_PCT {:.4}",
        p0_total / total as f64 * 100.0
    )?;
    writeln!(
        std::io::stdout(),
        "WCMP_P2_PCT {:.4}",
        p1_total / total as f64 * 100.0
    )?;
    writeln!(
        std::io::stdout(),
        "WCMP_P1_WINS_PCT {:.4}",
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
        if p0_total >= p1_total { 1 } else { 2 }
    )?;
    writeln!(std::io::stdout(), "WCMP_GAMES {total}")?;
    writeln!(std::io::stdout(), "WCMP_PAIRS {}", total / 2)?;
    writeln!(std::io::stdout(), "WCMP_P1_WINS {p0_wins}")?;
    writeln!(std::io::stdout(), "WCMP_P1_LOSSES {p0_losses}")?;
    writeln!(std::io::stdout(), "WCMP_P1_DRAWS {p0_draws}")?;
    writeln!(std::io::stdout(), "WCMP_P1_SCORE {p0_score:.6}")?;
    writeln!(std::io::stdout(), "WCMP_P2_SCORE {p1_score:.6}")?;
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
    // every block in the reader: each starts at its WCMP_P1_PCT line, and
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
            if name == "WCMP_P1_PCT" {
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
                "WCMP_P1_WINS" => b.p0_wins = Some(value.parse()?),
                "WCMP_P1_LOSSES" => b.p0_losses = Some(value.parse()?),
                "WCMP_P1_DRAWS" => b.p0_draws = Some(value.parse()?),
                "WCMP_P1_SCORE" => b.p0_score = Some(value.parse()?),
                "WCMP_P2_SCORE" => b.p1_score = Some(value.parse()?),
                _ => {}
            }
        }
        if let Some(b) = block.take() {
            totals.add(b)?;
        }
        if totals.reports == 0 {
            crate::return_error!("no compare report's block (WCMP_P1_PCT) found".to_string());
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
            crate::return_error!(format!(
                "report {report} has no wins, losses, draws, and scores in its block: compare it again with this leave"
            ));
        };
        if u128::from(p0_wins) + u128::from(p0_losses) + u128::from(p0_draws) != u128::from(games) {
            crate::return_error!(format!(
                "report {report} counts {p0_wins} {}, {p0_losses} {}, and {p0_draws} {}, not its {games} {}",
                text::plural(&p0_wins, "win", "wins"),
                text::plural(&p0_losses, "loss", "losses"),
                text::plural(&p0_draws, "draw", "draws"),
                text::plural(&games, "game", "games")
            ));
        }
        self.reports = report;
        self.p0_wins = add_counts(self.p0_wins, p0_wins)?;
        self.p0_losses = add_counts(self.p0_losses, p0_losses)?;
        self.p0_draws = add_counts(self.p0_draws, p0_draws)?;
        // print adds the three up
        add_counts(add_counts(self.p0_wins, self.p0_losses)?, self.p0_draws)?;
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
            "{total} {} ({} {}) in {} {}:",
            text::plural(&total, "game", "games"),
            total / 2,
            text::plural(&(total / 2), "pair", "pairs"),
            self.reports,
            text::plural(&self.reports, "report", "reports")
        )?;
        writeln!(
            std::io::stdout(),
            "  p1 (klv1): {:.1} ({:.2}%)  p2 (klv2): {:.1} ({:.2}%)",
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
            "  score: p1={p0_score:.2}  p2={p1_score:.2}"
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
    timed: [(u64, u64); 2], // each player's Simmer::timed_decisions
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

    fn print(&self) -> std::io::Result<()> {
        let all_total = self.all.total_games();
        let all_pairs = all_total / 2;
        self.all.print(&format!(
            "{all_total} {} ({all_pairs} {}):",
            text::plural(&all_total, "game", "games"),
            text::plural(&all_pairs, "pair", "pairs"),
        ))?;
        let div_total = self.divergent.total_games();
        if div_total > 0 && div_total < all_total {
            let div_pairs = div_total / 2;
            self.divergent.print(&format!(
                "\n{div_total} divergent {} ({div_pairs} {} = {:.2}%):",
                text::plural(&div_total, "game", "games"),
                text::plural(&div_pairs, "pair", "pairs"),
                div_pairs as f64 / all_pairs as f64 * 100.0,
            ))?;
        }

        self.all.print_porcelain()
    }
}

struct WinpctTables<'a, N: kwg::Node, L: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    vocab: &'a movegen::Vocab<N>,
    arc_klv: &'a klv::Klv<L>,
}

#[inline]
fn winpct_play_game<K: GameKind, N: kwg::Node, L: kwg::Node>(
    tables: WinpctTables<'_, N, L>,
    move_generator: &mut BestOf<K>,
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
        let play = move_generator.best(&movegen::GenMovesParams {
            board_snapshot: &board_snapshot,
            rack: &game_state.current_player().rack,
            max_gen: 1,
            num_exchanges_by_this_player: game_state.current_player().num_exchanges,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves: None,
        })?;
        game_state.play_of::<ScorerOf<K>, _>(game_config, rng, &play.play)?;
        match game_state.check_game_ended(game_config, final_scores)? {
            game_state::CheckGameEnded::NotEnded => {}
            _ => break,
        }
        game_state.next_turn()?;
    }
    Ok(())
}

#[inline]
fn generate_winpct_table<K: GameKind, N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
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
    let seed = seed_or_random(seed.as_ref())?;
    let num_threads = threads.max(1).min(usize::try_from(num_games.max(1))?);
    use_writer(out_path);
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct: seed {seed}, {num_games} {}, {num_threads} {}",
        text::plural(&num_games, "game", "games"),
        text::plural(&num_threads, "thread", "threads")
    )?;
    let kwg = std::sync::Arc::new(kwg);
    let next_game = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let shared = std::sync::Mutex::new(win_pct::WinPctAccumulator::new());

    let vocab = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    std::thread::scope(|s| -> error::Returns<()> {
        let handles = parallelism::start(num_threads, || {
            std::thread::Builder::new().spawn_scoped(s, || -> error::Returns<()> {
                let claims = parallelism::Claims {
                    next: &next_game,
                    end: num_games,
                };
                let mut move_generator = BestOf::<K>::new(&game_config, lean);
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut acc = win_pct::WinPctAccumulator::new();

                let mut snapshots = Vec::<(usize, usize, usize, usize, i32)>::new();
                while let Some(g) = claims.next() {
                    let mut rng = GameRng::from_stream(&seed, g);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
                    winpct_play_game::<K, _, _>(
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
                            "After {secs} {}, have played {done} of {num_games} {}",
                            text::plural(&secs, "second", "seconds"),
                            text::plural(&num_games, "game", "games")
                        )
                        .ok();
                    }
                }
                lock_even_if_poisoned(&shared).merge(&acc)?;
                Ok(())
            })
        })?;
        parallelism::joined(handles)?;
        Ok(())
    })?;

    let acc = shared
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let mut out = std::io::BufWriter::new(make_writer(out_path)?);
    acc.to_csv(&mut out)?;
    out.into_inner().map_err(|e| e.into_error())?.done()?;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct: {num_games} {} in {}s",
        text::plural(&num_games, "game", "games"),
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
fn generate_winpct_eval<K: GameKind, N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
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
    let seed = seed_or_random(seed.as_ref())?;
    let num_threads = threads.max(1).min(usize::try_from(num_games.max(1))?);
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: seed {seed}, {num_games} {}, {num_threads} {}",
        text::plural(&num_games, "game", "games"),
        text::plural(&num_threads, "thread", "threads")
    )?;
    let kwg = std::sync::Arc::new(kwg);
    let next_game = std::sync::atomic::AtomicU64::new(0);
    let finished_games = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);

    let band_width = game_config.rack_size().max(1) as usize;
    let num_bands = game_config.alphabet().num_tiles() as usize / band_width + 1;
    let shared = std::sync::Mutex::new(vec![WinpctBand::default(); num_bands]);

    let vocab = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;

    std::thread::scope(|s| -> error::Returns<()> {
        let handles = parallelism::start(num_threads, || {
            std::thread::Builder::new().spawn_scoped(s, || -> error::Returns<()> {
                let claims = parallelism::Claims {
                    next: &next_game,
                    end: num_games,
                };
                let mut move_generator = BestOf::<K>::new(&game_config, lean);
                let mut game_state = game_state::GameState::new(&game_config);
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut snapshots = Vec::<(usize, usize, usize, usize, i32)>::new();
                let mut bands = vec![WinpctBand::default(); num_bands];
                while let Some(g) = claims.next() {
                    let mut rng = GameRng::from_stream(&seed, g);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    // who goes first, drawn from the game's own stream, as
                    // autoplay draws it
                    game_state.turn = rng.random_range(0..game_config.num_players());
                    winpct_play_game::<K, _, _>(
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
                        let sig = super::simmer::win_prob_unfinished(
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
                            "After {secs} {}, have played {done} of {num_games} {}",
                            text::plural(&secs, "second", "seconds"),
                            text::plural(&num_games, "game", "games")
                        )
                        .ok();
                    }
                }
                let mut acc = lock_even_if_poisoned(&shared);
                for (total, band) in acc.iter_mut().zip(&bands) {
                    total.add(band);
                }
                Ok(())
            })
        })?;
        parallelism::joined(handles)?;
        Ok(())
    })?;

    let bands = shared
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut all = WinpctBand::default();
    for band in &bands {
        all.add(band);
    }
    let d = all.n.max(1) as f64;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: {} {}, brier table={:.5} sigmoid={:.5} (lower better)",
        all.n,
        text::plural(&all.n, "sample", "samples"),
        all.brier_table / d,
        all.brier_sigmoid / d
    )?;
    writeln!(
        boxed_stdout_or_stderr(),
        "winpct-eval: {} {} no table row and {} scored by the sigmoid",
        all.missing,
        text::plural(&all.missing, "sample had", "samples had"),
        text::plural(&all.missing, "was", "were")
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
        "winpct-eval: {num_games} {} in {}s",
        text::plural(&num_games, "game", "games"),
        t0.elapsed().as_secs()
    )?;
    Ok(())
}

// the move a player that solves plays once the bag is empty: the solve's, as
// the shell's bot plays it, by the generic solver made at the player's first
// solve, its table renewed for each, within the player's time if it has one;
// none when the solve finds none (stopped before any)
#[inline]
fn solved_move<'a, N: kwg::Node, L: kwg::Node, M: movegen::Moves, const LEAN: bool>(
    solver: &mut Option<endgame::EndgameSolver<'a, N, L, LEAN, M>>,
    (game_config, vocab): (&'a game_config::GameConfig, &movegen::Vocab<N>),
    state: &game_state::GameState,
    time: Option<std::time::Duration>,
) -> error::Returns<Option<movegen::Play>>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    let solver = match solver {
        Some(solver) => {
            solver.renew_for_another_solve(None);
            solver
        }
        None => solver.insert(endgame::EndgameSolver::new_of(game_config, vocab)?),
    };
    solver.init_players_after_scoreless_turns(
        &state.board_tiles,
        state.players.iter().map(|player| &player.rack[..]),
        state.pass_turns,
        state.zero_turns,
    );
    let limits = endgame::Limits {
        time,
        states: None,
        memory: None,
        clock: None,
        stop: None,
    };
    solver.solved_move(state.turn, &limits, &mut None)
}

// the picker a player moves with: the one it hands over to, once the bag is
// empty and it has one, else its own
#[inline(always)]
fn player_driver<'d, 'a, N: kwg::Node, L: kwg::Node, M: movegen::Moves, const LEAN_ONLY: bool>(
    own: &'d mut move_picker::MovePicker<'a, N, L, M, LEAN_ONLY>,
    end: &'d mut Option<move_picker::MovePicker<'a, N, L, M, LEAN_ONLY>>,
    bag_empty: bool,
) -> &'d mut move_picker::MovePicker<'a, N, L, M, LEAN_ONLY>
where
    endgame::Arm<LEAN_ONLY>: simmer::DefaultSlot<M>,
{
    match end {
        Some(end) if bag_empty => end,
        _ => own,
    }
}

// the tiles not on a board, a count a tile
#[inline]
fn off_board<K: GameKind>(
    game_config: &game_config::GameConfig,
    board_tiles: &[u8],
) -> error::Returns<Vec<u8>> {
    let mut tiles = Vec::new();
    game_config.tiles_off_board_of::<ScorerOf<K>>(board_tiles, &mut tiles)?;
    Ok(tiles)
}

#[inline]
fn census_one_board<K: GameKind, N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    board_fen: &str,
    rack_strs: &[String],
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let graphs = &movegen::Vocab::new(&game_config, &kwg, movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let board_tiles = fen_parser.parse(board_fen)?.to_vec();
    let tiles_on_board = board_tiles.iter().filter(|&&t| t != 0).count();
    let phase = BoardPhase::of_board(&board_tiles, &game_config);
    let unseen_tally = off_board::<K>(&game_config, &board_tiles)?;
    let unseen: usize = unseen_tally.iter().map(|&c| c as usize).sum();
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let can_exchange = game_config.bag_allows_exchange(bag_size(&board_tiles, &game_config));
    let sheet_floor = if can_exchange { 0 } else { i32::MIN / 4 };
    let mut sheet = lat.dense(sheet_floor)?;
    let mut move_generator = K::Moves::new_in(&game_config);
    let mut movegen_rack = Vec::new();
    let mut blank_deltas = Vec::new();
    let num_blanks_eff = (unseen_tally[0] as usize).min(rack_size);
    let t0 = std::time::Instant::now();
    let num_candidates = move_generator.fill_sheet(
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
        (&mut movegen_rack, &mut blank_deltas),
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
        "{tiles_on_board} {} on the board, {unseen} unseen, {num_candidates} candidate {} \
         in {sheet_elapsed:?}",
        text::plural(&tiles_on_board, "tile", "tiles"),
        text::plural(&num_candidates, "play", "plays"),
    )?;
    writeln!(
        std::io::stdout(),
        "  valued as {} ({})",
        phase.name(),
        match phase {
            BoardPhase::Opening =>
                "a vowel on a danger star costs the opening penalty; leaves from the table",
            BoardPhase::Midgame => "score plus the leaves",
            BoardPhase::Endgame => "no leaves: going out is worth twice what the opponent holds",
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
        move_generator.gen_best::<false, _, _>(
            &movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &board_tiles,
                    &game_config,
                    graphs,
                    &klv,
                ),
                rack: &rack,
                max_gen: 1,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            },
            None,
        )?;
        shown.clear();
        let movegen_best = match move_generator.plays().first() {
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
            let value = split.sheet[played_idx as usize].saturating_add(keep_value);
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
fn parse_infer_play<S: Scores, N: kwg::Node, L: kwg::Node>(
    scorer: &mut S,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    s: &str,
) -> error::Returns<movegen::Play> {
    let game_config = board_snapshot.game_config;
    let board_tiles = board_snapshot.board_tiles;
    let mut tokens = s.split_whitespace();
    let first = tokens.next().ok_or("the move is empty")?;
    let second = tokens.next();
    if tokens.next().is_some() {
        crate::return_error!(format!(
            "{s}: a move is two words at most",
            s = error::Quoted(&s)
        ));
    }
    match (first, second) {
        ("pass", None) => Ok(movegen::Play::Exchange {
            tiles: [][..].into(),
        }),
        ("exch", Some(n)) => {
            let n = usize::from_str(n).map_err(|e| format!("{s}: {e}", s = error::Quoted(&s)))?;
            if !(1..=game_config.rack_size() as usize).contains(&n) {
                crate::return_error!(format!(
                    "{s}: cannot exchange {n} {}",
                    text::plural(&n, "tile", "tiles"),
                    s = error::Quoted(&s)
                ));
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
                .ok_or_else(|| format!("{coord} is not a square", coord = error::Quoted(&coord)))?;
            let col = display::str_to_column_usize_ignore_case(col_str.as_bytes())
                .and_then(|c| i8::try_from(c).ok())
                .filter(|c| (0..dim.cols).contains(c))
                .ok_or_else(|| format!("{coord} is not a square", coord = error::Quoted(&coord)))?;
            let (lane, idx) = if down { (col, row) } else { (row, col) };
            let reader = alphabet::AlphabetReader::new_for_plays(game_config.alphabet());
            let wb = word_str.as_bytes();
            let lane_len = (if down { dim.rows } else { dim.cols }) as isize;
            let mut word = Vec::new();
            let mut ix = 0;
            while ix < wb.len() {
                let at = idx as isize + word.len() as isize;
                if at >= lane_len {
                    crate::return_error!(format!("{s} runs off the board", s = error::Quoted(&s)));
                }
                let (r, c) = if down {
                    (at as i8, lane)
                } else {
                    (lane, at as i8)
                };
                let on_board = board_tiles[dim.at_row_col(r, c)?];
                if wb[ix] == b'.' {
                    if on_board == 0 {
                        crate::return_error!(format!(
                            "{s}: no tile under its . at {}",
                            word.len() + 1,
                            s = error::Quoted(&s)
                        ));
                    }
                    word.push(0);
                    ix += 1;
                    continue;
                }
                let (tile, end) = reader
                    .next_tile(wb, ix)
                    .ok_or_else(|| format!("{s}: no tile at {ix}", s = error::Quoted(&s)))?;
                if on_board == 0 {
                    word.push(tile);
                } else if on_board == tile {
                    word.push(0);
                } else {
                    crate::return_error!(format!(
                        "{s} crosses another tile at {}",
                        word.len() + 1,
                        s = error::Quoted(&s)
                    ));
                }
                ix = end;
            }
            if word.iter().all(|&t| t == 0) {
                crate::return_error!(format!("{s} places no tile", s = error::Quoted(&s)));
            }
            // the word as written must be the whole word: one tile alone is
            // its word only the other way, and a tile just before or after it
            // would be part of it, so either would score the move wrong
            if word.len() < 2 {
                crate::return_error!(format!(
                    "{s}: write a one-tile move along the word it makes",
                    s = error::Quoted(&s)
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
                crate::return_error!(format!(
                    "{s} leaves out a tile its word runs into",
                    s = error::Quoted(&s)
                ));
            }
            let mut play = movegen::Play::Place {
                down,
                lane,
                idx,
                word: word[..].into(),
                score: equity::Equity::new(0),
            };
            let scored = scorer.compute_score(board_snapshot, &play);
            if let movegen::Play::Place { score, .. } = &mut play {
                *score = equity::Equity::new(scored);
            }
            Ok(play)
        }
        _ => crate::return_error!(format!(
            "{s} is not a move: a coordinate and a word, exch <n>, or pass",
            s = error::Quoted(&s)
        )),
    }
}

// what one move says of the rack that made it: every rack the pool could have
// dealt the mover, weighed by its chance to be dealt and by how far the move
// falls short of the rack's best (exp(-gap / fuzz)), on this many threads
#[inline]
fn infer_one_move<K: LeaveKind, N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    params: &Infer<K>,
    threads: usize,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &movegen::Vocab::new(&game_config, &kwg, movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, board_layout);
    let board_tiles = fen_parser.parse(&params.board)?.to_vec();
    let mut pool = off_board::<K>(&game_config, &board_tiles)?;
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
        crate::return_error!(if params.rack.is_some() {
            "the bag is empty: the watcher knows the mover's rack, the pool itself".to_string()
        } else {
            "the bag is empty: the watcher's --rack decides the mover's".to_string()
        });
    }
    let fuzz = equity_fuzz(params.fuzz)?;
    let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, &game_config, vocab, &klv);
    let mut scorer = ScorerOf::<K>::new();
    let play = parse_infer_play(&mut scorer, &board_snapshot, &params.play)?;
    let mut placed = vec![0u8; num_letters];
    let (exchanged, move_value) =
        move_tiles_and_value(&mut scorer, &board_snapshot, &play, &mut placed)?;
    let num_placed: usize = placed.iter().map(|&c| c as usize).sum();
    if num_placed > rack_size {
        crate::return_error!(format!(
            "{} places {num_placed} {}, more than a rack holds",
            error::Quoted(&params.play),
            text::plural(&num_placed, "tile", "tiles")
        ));
    }
    if placed.iter().zip(&pool).any(|(&p, &u)| p > u) {
        crate::return_error!(format!(
            "{} places tiles the pool does not hold",
            error::Quoted(&params.play)
        ));
    }
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, rack_size)?;
    let mut leave = lat.dense(0i32)?;
    census::fill_lattice_klv_leaves(&lat, &mut leave, &klv);
    let ln_binom = LnBinom::new(pool_size);
    let can_exchange = game_config.bag_allows_exchange(bag);
    if exchanged.is_some() && !can_exchange {
        crate::return_error!(format!("{bag} in the bag is too few to exchange"));
    }
    let mut sheet = Vec::new();
    let mut move_generator = K::Moves::new_in(&game_config);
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
        crate::return_error!("no rack the pool can deal makes this move".to_string());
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
    let on_board = board_tiles.iter().filter(|&&t| t != 0).count();
    writeln!(
        std::io::stdout(),
        "{on_board} {} on the board, {pool_size} unseen by the watcher, {bag} in the bag; the sheet took {sheet_elapsed:?}",
        text::plural(&on_board, "tile", "tiles"),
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
        "{shown_move}: {} {} could have made it, {effective:.1} of them in effect at fuzz {}",
        racks.len(),
        text::plural(&racks.len(), "rack", "racks"),
        params.fuzz,
    )?;
    if num_short > 0 {
        writeln!(
            std::io::stdout(),
            "  {num_short} {} a best below the move itself: the sheet misses something",
            text::plural(&num_short, "rack has", "racks have")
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
    for &(w, prior, rank, gap) in weighed.iter().take(params.racks.unwrap_or(usize::MAX)) {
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

// a board file's lines that hold a board: a line ends at "\n", "\r\n", or a
// lone "\r", and an empty one holds none
#[inline]
fn board_lines(text: &str) -> impl Iterator<Item = &str> {
    text::lines(text).filter(|line| !line.is_empty())
}

#[inline]
fn board_openness<K: GameKind, N: kwg::Node + Sync + Send, L: kwg::Node + Sync + Send>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    boards_path: &str,
    threads: usize,
    quiet: bool,
) -> error::Returns<()> {
    let kwg = std::sync::Arc::new(kwg);
    let vocab = &movegen::Vocab::new(&game_config, &kwg, movegen::Tables::None)?;
    let alphabet = game_config.alphabet();
    let num_letters = alphabet.len() as usize;
    let rack_size = game_config.rack_size() as usize;
    let mut fen_parser = display::BoardFenParser::new(alphabet, game_config.board_layout());
    // the boards one after another, each this many squares
    let dim = game_config.board_layout().dim();
    let area = dim.rows as usize * dim.cols as usize;
    let mut all_boards = Vec::new();
    let mut text = String::new();
    make_reader(boards_path)?.read_to_string(&mut text)?;
    for line in board_lines(&text) {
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
    let claimed = std::sync::atomic::AtomicU64::new(0);
    let tick = std::sync::atomic::AtomicU64::new(0);
    let mut found =
        std::thread::scope(|s| -> error::Returns<Vec<(usize, BoardOpenness, Glance)>> {
            let handles = parallelism::start(threads, || {
                let (game_config, klv) = (&game_config, &klv);
                let (lat, leave, no_leave, ln_binom, claimed) =
                    (&lat, &leave, &no_leave, &ln_binom, &claimed);
                let tick = &tick;
                std::thread::Builder::new().spawn_scoped(
                    s,
                    move || -> error::Returns<Vec<(usize, BoardOpenness, Glance)>> {
                        let claims = parallelism::Claims {
                            next: claimed,
                            end: num_boards as u64,
                        };
                        let mut move_generator = K::Moves::new_in(game_config);
                        let mut scratch = OpennessScratch::default();
                        let mut pool = Vec::new();
                        let mut out = Vec::new();
                        let graphs = vocab;
                        while let Some(i) = claims.next() {
                            let i = i as usize;
                            let secs = t0.elapsed().as_secs();
                            if !quiet
                                && tick.fetch_max(secs, std::sync::atomic::Ordering::Relaxed) < secs
                            {
                                writeln!(
                                    boxed_stdout_or_stderr(),
                                    "After {secs} {}, have begun {i} of {num_boards} {}",
                                    text::plural(&secs, "second", "seconds"),
                                    text::plural(&num_boards, "board", "boards"),
                                )
                                .ok();
                            }
                            let board_tiles = &boards[i * area..(i + 1) * area];
                            game_config
                                .tiles_off_board_of::<ScorerOf<K>>(board_tiles, &mut pool)?;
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
                )
            })?;
            Ok(parallelism::joined(handles)?.concat())
        })?;
    found.sort_unstable_by_key(|&(i, ..)| i);
    let n = found.len();
    if n == 0 {
        crate::return_error!("no board with more unseen tiles than a rack".to_string());
    }
    let points = f64::from(equity::SCALE);
    writeln!(
        std::io::stdout(),
        "{n} {} of {num_boards} read in {:?}; per board: line, unseen, best score, best equity, bingo%, anchors, premium anchors, word-premium anchors, bingo lanes, stretches, bingo stretches, word-premium stretches",
        text::plural(&n, "board", "boards"),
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

#[inline]
fn inspect_dynamic_leaves<K: GameKind, L: kwg::Node>(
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
    let mut pool = off_board::<K>(&game_config, fen_parser.parse(board_fen)?)?;
    game_config.take_rack(&mut pool, &rack)?;
    let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
    let (lat, add, full_v) = lattice_leaves(&klv, num_letters, rack_size, threads)?;
    writeln!(
        std::io::stdout(),
        "rack {rack_str}, {pool_size} {} unseen",
        text::plural(&pool_size, "tile", "tiles")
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
    let full_v = census::full_rack_values(&lat, klv)?;
    let add = census::AddTable::new_with_threads(&lat, threads, false);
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
                (f64::from(dynamic) - f64::from(static_value)) / scale,
            )?;
        }
    }
    Ok(())
}

#[inline]
fn print_moves<K: GameKind, N: kwg::Node, L: kwg::Node>(
    move_generator: &mut K::Moves,
    board_snapshot: &movegen::BoardSnapshot<'_, N, L>,
    rack: &[u8],
    num_moves: Option<usize>,
    dynamic_leaves: Option<klv::DynamicLeavesRef<'_>>,
) -> error::Returns<()> {
    move_generator.gen_best::<false, _, _>(
        &movegen::GenMovesParams {
            board_snapshot,
            rack,
            max_gen: num_moves.unwrap_or(usize::MAX),
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::OnlyWhenForced,
            dynamic_leaves,
        },
        None,
    )?;
    for play in move_generator.plays() {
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
    num_moves: Option<usize>,
    dynamic_out: Option<&'a str>,
    threads: usize,
    lean: bool,
}

#[inline]
fn inspect_position<K: GameKind, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<kwg::Node24>,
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
    let vocab = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if lean {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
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

    let off_board = off_board::<K>(&game_config, &board_tiles)?;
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
            "unseen: {unseen_size} {}, the bag and the other racks",
            text::plural(&unseen_size, "tile", "tiles")
        )?;
    } else {
        writeln!(
            boxed_stdout_or_stderr(),
            "not on the board: {unseen_size} {}, the bag and every rack",
            text::plural(&unseen_size, "tile", "tiles")
        )?;
    }
    let mut unseen_tiles = Vec::with_capacity(unseen_size);
    let mut cells = Vec::with_capacity(num_letters);
    for (tile, &count) in (0u8..).zip(unseen.iter()) {
        unseen_tiles.extend(std::iter::repeat_n(tile, usize::from(count)));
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
    let mut kinds = String::new();
    K::write_kinds(&mut kinds, alphabet, &unseen_tiles)?;
    writeln!(boxed_stdout_or_stderr(), "  {kinds}")?;
    if rack.is_some() {
        let others = (game_config.num_players() as usize).saturating_sub(1) * rack_size;
        if unseen_size > others {
            writeln!(
                boxed_stdout_or_stderr(),
                "  in the bag: {}",
                unseen_size - others
            )?;
        } else if game_config.num_players() == 2 {
            writeln!(
                boxed_stdout_or_stderr(),
                "  the bag is empty: the other rack is {}",
                alphabet.fmt_rack(&unseen_tiles)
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
                        word.push(board_tiles[strider.at(j)?]);
                    }
                    let holds = if K::TAKES_GRAPH {
                        word.iter_mut().for_each(|tile| *tile &= 0x7f);
                        lexicon_holds(&kwg, jumbled, &mut word)
                    } else {
                        !K::readings(&kwg, &game_config, &word).is_empty()
                    };
                    if !holds {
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
            "{}s: {num_words}, every one {}",
            K::LINE,
            if K::TAKES_GRAPH {
                "in the lexicon"
            } else {
                "valid"
            }
        )?;
    } else {
        writeln!(
            boxed_stdout_or_stderr(),
            "{}s: {num_words}, {} {}: {}",
            K::LINE,
            not_words.len(),
            K::INVALID,
            not_words.join(" ")
        )?;
    }
    let shape = board_shape(board_layout, &board_tiles);
    writeln!(
        boxed_stdout_or_stderr(),
        "shape: {} {}, mean {} length {:.3}, perimeter per tile {:.3}, radius of gyration {:.3}, {} {}",
        shape.area,
        text::plural(&shape.area, "tile", "tiles"),
        K::LINE,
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
        text::plural(&shape.holes, "hole", "holes"),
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
        let shown = match num_moves {
            Some(n) => format!("the best {n} {}", text::plural(&n, "move", "moves")),
            None => "every move".to_string(),
        };
        let board_snapshot = movegen::BoardSnapshot::new(&board_tiles, &game_config, vocab, &klv);
        let mut move_generator = K::Moves::new_in(&game_config);
        writeln!(
            boxed_stdout_or_stderr(),
            "rack {rack}: {shown} by the leaves"
        )?;
        print_moves::<K, _, _>(
            &mut move_generator,
            &board_snapshot,
            &rack_tiles,
            num_moves,
            None,
        )?;
        if let Some((lat, add, full_v)) = &lattice {
            writeln!(
                boxed_stdout_or_stderr(),
                "rack {rack}: {shown} by dynamic leaves"
            )?;
            print_moves::<K, _, _>(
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
                "rack {rack}: every subrack kept, {unseen_size} {} unseen",
                text::plural(&unseen_size, "tile", "tiles")
            )?;
            print_rack_keeps(alphabet, &klv, lat, add, full_v, &unseen, &rack_tiles)?;
        }
    }
    if let (Some(path), Some((lat, add, full_v))) = (dynamic_out, &lattice) {
        let value = census::dynamic_leaves_of_pool(lat, add, full_v, &off_board)?;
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
            "dynamic leaves: wrote {written} to {}, keeping nothing worth {:.3}",
            error::ShellWord(&path),
            baseline / f64::from(equity::SCALE)
        )?;
    }
    Ok(())
}

struct HarvestParams {
    num_games: u64,
    seed: Option<RunSeed>,
    stride: Option<std::num::NonZeroU32>,
    lean: bool,
    digest: bool,
    quiet: bool,
}

// FNV-1a 64, its offset basis and prime the published ones:
// https://datatracker.ietf.org/doc/html/draft-eastlake-fnv
// http://www.isthe.com/chongo/tech/comp/fnv/
// https://en.wikipedia.org/wiki/Fowler-Noll-Vo_hash_function
const FNV1A64_OFFSET: u64 = 0xcbf29ce484222325;
const FNV1A64_PRIME: u64 = 0x00000100000001b3;

#[inline]
fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ b as u64).wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

#[inline]
fn harvest_boards<K: GameKind, N: kwg::Node, L: kwg::Node>(
    game_config: game_config::GameConfig,
    kwg: kwg::Kwg<N>,
    klv: klv::Klv<L>,
    out_path: &str,
    params: HarvestParams,
) -> error::Returns<()> {
    if params.lean {
        harvest_boards_impl::<K, N, L, true>(game_config, kwg, klv, out_path, params)
    } else {
        harvest_boards_impl::<K, N, L, false>(game_config, kwg, klv, out_path, params)
    }
}

#[inline]
fn harvest_boards_impl<K: GameKind, N: kwg::Node, L: kwg::Node, const LEAN: bool>(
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
    let graphs = &movegen::Vocab::new(
        &game_config,
        &kwg,
        if LEAN {
            movegen::Tables::RackLengths
        } else {
            movegen::Tables::Anagrams
        },
    )?;
    let t0 = std::time::Instant::now();
    let mut ticked = 0u64;
    let alphabet = game_config.alphabet();
    let board_layout = game_config.board_layout();
    let mut generator = BestOf::<K>::new(&game_config, LEAN);
    let mut game_state = game_state::GameState::new(&game_config);
    let mut final_scores = vec![0i32; game_config.num_players() as usize];
    let mut out = std::io::BufWriter::new(make_writer(out_path)?);
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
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
        let mut rng = GameRng::from_stream(&seed, game);
        game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
        // who goes first, drawn from the game's own stream, as autoplay draws
        // it
        game_state.turn = rng.random_range(0..game_config.num_players());
        let mut ply = 0u32;
        loop {
            let board_snapshot =
                movegen::BoardSnapshot::new(&game_state.board_tiles, &game_config, graphs, &klv);
            let play = generator.best(&compare_hasty_params(
                &board_snapshot,
                game_state.current_player(),
            ))?;
            game_state.play_of::<ScorerOf<K>, _>(&game_config, &mut rng, &play.play)?;
            ply += 1;
            if stride.is_some_and(|stride| ply.is_multiple_of(stride.get())) {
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
                "After {secs} {}, have played {} of {num_games} {}",
                text::plural(&secs, "second", "seconds"),
                game + 1,
                text::plural(&num_games, "game", "games")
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
    out.into_inner().map_err(|e| e.into_error())?.done()?;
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
fn board_stats<K: GameKind>(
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
                "After {secs} {}, have measured {boards} of {num_boards} {}",
                text::plural(&secs, "second", "seconds"),
                text::plural(&num_boards, "board", "boards")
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
        (&format!("{}s", K::LINE), &words),
        (&format!("mean {} length", K::LINE), &word_length),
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
    seed: Option<RunSeed>,
    threads: usize,
    sim_threads: usize,
    bots: [BotArgs; 2],                                             // p1, p2
    positional: [Option<(String, move_picker::PositionalTerm)>; 2], // p1, p2
    quiet: bool,
}

type CompareResult = (i32, i32, u32, game_state::CheckGameEnded);

// each pair's index, games, and divergence; each player's timed_decisions
type ThreadPairs = (Vec<(u64, [CompareResult; 2], bool)>, [(u64, u64); 2]);

struct HastyCompare<'a, N: kwg::Node, L: kwg::Node> {
    game_config: &'a game_config::GameConfig,
    vocab: &'a movegen::Vocab<N>,
    leaves: klv::LeavePair<'a, L>,
    same_leaves: bool,
}

impl<N: kwg::Node, L: kwg::Node> HastyCompare<'_, N, L> {
    #[inline(always)]
    fn board<'a>(
        &'a self,
        state: &'a game_state::GameState,
        player: usize,
    ) -> movegen::BoardSnapshot<'a, N, L> {
        movegen::BoardSnapshot::new(
            &state.board_tiles,
            self.game_config,
            self.vocab,
            self.leaves.table(player),
        )
    }

    #[inline]
    fn step<K: GameKind>(
        &self,
        state: &mut game_state::GameState,
        rng: &mut GameRng,
        play: &movegen::Play,
        turns: &mut u32,
        swapped: usize,
    ) -> error::Returns<Option<CompareResult>> {
        state.play_of::<ScorerOf<K>, _>(self.game_config, rng, play)?;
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

    fn tail<K: GameKind>(
        &self,
        generator: &mut BestOf<K>,
        state: &mut game_state::GameState,
        rng: &mut GameRng,
        first: &movegen::Play,
        mut turns: u32,
        swapped: usize,
    ) -> error::Returns<CompareResult> {
        if let Some(result) = self.step::<K>(state, rng, first, &mut turns, swapped)? {
            return Ok(result);
        }
        loop {
            let board = self.board(state, state.turn as usize ^ swapped);
            let params = compare_hasty_params(&board, state.current_player());
            let play = &generator.best(&params)?.play;
            if let Some(result) = self.step::<K>(state, rng, play, &mut turns, swapped)? {
                return Ok(result);
            }
        }
    }

    fn pair<K: GameKind>(
        &self,
        generator: &mut BestOf<K>,
        state: &mut game_state::GameState,
        mirrored: &mut game_state::GameState,
        rng: &mut GameRng,
        paired: &mut movegen::PairedHasty,
    ) -> error::Returns<([CompareResult; 2], bool)> {
        let mut turns = 0;
        loop {
            let player = state.turn as usize;
            let board = self.board(state, player);
            let params = compare_hasty_params(&board, state.current_player());
            // while both players pick the same play, the board, racks, and RNG
            // stay in step. The leave tables also agree once the bag empties.
            let result = if self.same_leaves || state.bag.is_empty() {
                let play = &generator.best(&params)?.play;
                self.step::<K>(state, rng, play, &mut turns, 0)?
            } else {
                let [first, second] =
                    generator.best_for_two(&params, self.leaves.clone().ordered(player), paired)?;
                if first != second {
                    mirrored.clone_from(state);
                    let mut mirrored_rng = rng.copy_state();
                    let result = self.tail::<K>(generator, state, rng, &first, turns, 0)?;
                    let other =
                        self.tail::<K>(generator, mirrored, &mut mirrored_rng, &second, turns, 1)?;
                    return Ok(([result, other], true));
                }
                self.step::<K>(state, rng, &first, &mut turns, 0)?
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

#[inline]
fn compare_players<
    K: GameKind,
    N: kwg::Node + Sync + Send + 'static,
    L: kwg::Node + Sync + Send + 'static,
    const LEAN: bool,
    const HASTY_ONLY: bool,
    const LEAN_ONLY: bool,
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
        bots,
        positional,
        quiet,
    }: CompareParams,
) -> error::Returns<()>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    let [p0, p1] = &bots;
    let turn_times = [p0.turn_time()?, p1.turn_time()?];
    // rollout leaves valued from the decision's pool
    let rollout_pool = [p0.rollout_pool, p1.rollout_pool];
    // one for each of compare's two players
    let preempty = [p0.preempty_mode()?, p1.preempty_mode()?];
    let (p0_window, p1_window) = (p0.deft_window()?, p1.deft_window()?);
    let (p0_picker, p1_picker) = (p0.picker.clone(), p1.picker.clone());
    // the players' win% tables by their names, which the leave program's flags
    // give as text
    let text = |path: &Option<std::path::PathBuf>| {
        (path.as_deref()).map(|path| path.to_string_lossy().into_owned())
    };
    let (p0_win_pct, p1_win_pct) = (&text(&p0.win_pct), &text(&p1.win_pct));
    let (p0_plies, p1_plies) = (usize::from(p0.plies), usize::from(p1.plies));
    let (p0_iters, p1_iters) = (p0.iters, p1.iters);
    let (p0_endgame, p1_endgame) = (p0.endgame.clone(), p1.endgame.clone());
    let game_config = std::sync::Arc::new(game_config);
    let kwg = std::sync::Arc::new(kwg);
    let seed = seed_or_random(seed.as_ref())?;
    writeln!(boxed_stdout_or_stderr(), "seed: {seed}")?;
    let num_threads = threads;
    let claimed_pairs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let finished_pairs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let reported_secs = std::sync::atomic::AtomicU64::new(0);
    let t0 = std::time::Instant::now();

    let winpct_p0 = match p0_win_pct {
        Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
            make_reader(path)?,
        )?)),
        None => None,
    };
    let winpct_p1 = match p1_win_pct {
        Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
            make_reader(path)?,
        )?)),
        None => None,
    };
    let winpct_p0 = winpct_p0.as_ref();
    let winpct_p1 = winpct_p1.as_ref();
    // what the simmer players' inferences read, made once for every thread,
    // one a leave table
    let inferring = game_config.supports(game_config::Op::Inference).is_ok();
    let same_klv = std::sync::Arc::ptr_eq(&arc_klv0, &arc_klv1);
    let leaves_of = |made: bool, klv: &klv::Klv<L>| {
        (made && inferring)
            .then(|| InferLeaves::new(&game_config, klv))
            .transpose()
    };
    let infer_leaves_p0 = leaves_of(p0.simmer() || (same_klv && p1.simmer()), &arc_klv0)?;
    let infer_leaves_p1 = leaves_of(p1.simmer() && !same_klv, &arc_klv1)?;
    let infer_leaves = [
        infer_leaves_p0.as_ref(),
        match same_klv {
            true => infer_leaves_p0.as_ref(),
            false => infer_leaves_p1.as_ref(),
        },
    ];
    let dyn_ctx: Option<(census::MultisetLattice, census::AddTable, [Vec<i32>; 2])> =
        if [p0_picker.clone(), p1_picker.clone()].iter().any(|picker| {
            matches!(
                picker,
                PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot
            )
        }) || rollout_pool.contains(&true)
        {
            let num_letters = game_config.alphabet().len() as usize;
            let rack_size = game_config.rack_size() as usize;
            census::check_letters(num_letters)?;
            let lat = census::MultisetLattice::new(num_letters, rack_size)?;
            let full_v_of = |picker: PlayerPicker, pool: bool, klv: &klv::Klv<L>| match picker {
                PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot => {
                    census::full_rack_values(&lat, klv)
                }
                PlayerPicker::Simmer if pool => census::full_rack_values(&lat, klv),
                PlayerPicker::Hasty | PlayerPicker::Simmer | PlayerPicker::Deft => Ok(Vec::new()),
            };
            let full_v = [
                full_v_of(p0_picker.clone(), rollout_pool[0], &arc_klv0)?,
                full_v_of(p1_picker.clone(), rollout_pool[1], &arc_klv1)?,
            ];
            let add = census::AddTable::new_with_threads(&lat, num_threads, false);
            Some((lat, add, full_v))
        } else {
            None
        };
    let dyn_ctx_ref = dyn_ctx.as_ref();
    let dyn_refs = dyn_ctx_ref.map(|(lat, add, full_v)| {
        [0, 1].map(|player| klv::DynamicLeavesRef {
            lat,
            add,
            full_v: full_v[player].as_slice(),
            min_keep: 0,
            take_kept: false,
        })
    });
    let player_line = |picker: PlayerPicker,
                       plies: usize,
                       iters: u64,
                       win_pct: Option<&str>,
                       window: i32,
                       endgame: Option<EndPicker>,
                       positional: Option<&str>| {
        let line = match picker {
            PlayerPicker::Simmer | PlayerPicker::SimmerDynamicRoot => format!(
                "{} ({iters} {} a move, {plies} {} each, win%={})",
                picker_name(picker),
                text::plural(&iters, "rollout", "rollouts"),
                text::plural(&plies, "ply", "plies"),
                win_pct.map_or_else(
                    || "sigmoid".to_string(),
                    |path| error::ShellWord(path).to_string()
                ),
            ),
            PlayerPicker::Deft => format!(
                "{} (of its moves within {} of its best equity, the one leaving the fewest bingo lanes; with the bag empty, the first that goes out and wins, else out in two; with two to a rack's worth in the bag, one leaving exactly one there)",
                picker_name(picker),
                equity::Equity::new(window),
            ),
            PlayerPicker::Hasty | PlayerPicker::Dynamic => picker_name(picker).to_string(),
        };
        let line = match positional {
            Some(path) => {
                let path = error::ShellWord(path);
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
            Some(EndPicker::Solve) => {
                format!("{line}; once the bag is empty, the solve's move")
            }
        }
    };
    writeln!(
        boxed_stdout_or_stderr(),
        "compare: {}p1 {}; p2 {}",
        if LEAN { "the lean arm; " } else { "" },
        player_line(
            p0_picker.clone(),
            p0_plies,
            p0_iters,
            p0_win_pct.as_deref(),
            p0_window,
            p0_endgame.clone(),
            positional[0].as_ref().map(|(path, _)| path.as_str()),
        ),
        player_line(
            p1_picker.clone(),
            p1_plies,
            p1_iters,
            p1_win_pct.as_deref(),
            p1_window,
            p1_endgame.clone(),
            positional[1].as_ref().map(|(path, _)| path.as_str()),
        ),
    )?;

    for (player, _) in preempty
        .iter()
        .enumerate()
        .filter(|(_, mode)| !matches!(mode, move_picker::PreemptyMode::Off))
    {
        writeln!(
            boxed_stdout_or_stderr(),
            "compare: p{} values each move that empties the bag over every draw",
            player + 1,
        )?;
    }

    for (player, time) in turn_times.into_iter().enumerate() {
        if let Some(time) = time {
            writeln!(
                boxed_stdout_or_stderr(),
                "compare: p{} {} decision budget {} ms",
                player + 1,
                if bots[player].simmer() {
                    "simmer"
                } else {
                    "solve"
                },
                time.as_millis(),
            )?;
        }
    }

    for (player, bot) in bots.iter().enumerate() {
        if let Some(level) = bot.tilt {
            writeln!(
                boxed_stdout_or_stderr(),
                "compare: p{} generates its moves through a tilt at level {level}",
                player + 1,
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
        let handles = parallelism::start(num_threads, || {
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
            let bots = &bots;
            let kwg = &kwg;
            let seed = seed.clone();
            std::thread::Builder::new().spawn_scoped(s, move || -> error::Returns<ThreadPairs> {
                let claims = parallelism::Claims {
                    next: &claimed_pairs,
                    end: num_game_pairs,
                };
                let mut generator = BestOf::<K>::new(&game_config, LEAN);
                let mut paired = movegen::PairedHasty::default();
                let mut filtered_movegen =
                    bots.each_ref().map(|bot| bot.gen_moves(&game_config, kwg));
                let mut driver_p0 = bots[0].move_picker::<_, _, K::Moves, LEAN_ONLY>(
                    &game_config,
                    vocab,
                    &arc_klv0,
                    BotTables {
                        dynamic_leaves: dyn_refs.as_ref().map(|refs| refs[0].clone()),
                        win_pct_table: winpct_p0,
                        positional: positional[0].as_ref().map(|(_, term)| term.copied()),
                        sim_threads,
                        quiet: true,
                        memory: None,
                        infer_leaves: infer_leaves[0],
                    },
                )?;
                let mut driver_p1 = bots[1].move_picker::<_, _, K::Moves, LEAN_ONLY>(
                    &game_config,
                    vocab,
                    &arc_klv1,
                    BotTables {
                        dynamic_leaves: dyn_refs.as_ref().map(|refs| refs[1].clone()),
                        win_pct_table: winpct_p1,
                        positional: positional[1].as_ref().map(|(_, term)| term.copied()),
                        sim_threads,
                        quiet: true,
                        memory: None,
                        infer_leaves: infer_leaves[1],
                    },
                )?;
                // each player's solver, made at its first solve
                let mut solvers: [Option<endgame::EndgameSolver<N, L, LEAN, K::Moves>>; 2] =
                    [None, None];
                let mut end_p0 = bots[0].end_picker::<_, _, K::Moves, LEAN_ONLY>()?;
                let mut end_p1 = bots[1].end_picker::<_, _, K::Moves, LEAN_ONLY>()?;
                let mut game_state = game_state::GameState::new(&game_config);
                let mut saved_game_state = game_state.clone();
                let mut final_scores = vec![0i32; game_config.num_players() as usize];
                let mut pairs = Vec::new();
                let mut first_game_moves: Vec<movegen::Play> = Vec::new();
                // the board before the last move, for a sim to infer from
                // (hasty players alone read neither it nor the move)
                let mut last_board = vec![0u8; game_state.board_tiles.len()];
                // each player's inference of its opponent, carried to its
                // next, and the tiles it has put back since, with the next
                // carry's buffer: emptied at the start of each game
                let mut carried = vec![Carried::default(); game_config.num_players() as usize];
                let mut put_back = vec![Vec::new(); game_config.num_players() as usize];
                let mut next_carried = Carried::default();

                let graphs = vocab;
                while let Some(pair_idx) = claims.next() {
                    let mut rng = GameRng::from_stream(&seed, pair_idx);
                    game_state.reset_and_draw_tiles_double_ended(&game_config, &mut rng);
                    let (pair_results, pair_diverged) = if let Some(hasty) = hasty {
                        hasty.pair::<K>(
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
                            let player_swapped = game_in_pair != 0;
                            let mut num_turns = 0u32;
                            let mut last_play: Option<movegen::Play> = None;
                            carried.iter_mut().for_each(Carried::clear);
                            put_back.iter_mut().for_each(Vec::clear);
                            if !player_swapped {
                                first_game_moves.clear();
                            }

                            let end_reason = loop {
                                let is_p0_player = (game_state.turn == 0) != player_swapped;
                                let board_snapshot = movegen::BoardSnapshot::new(
                                    &game_state.board_tiles,
                                    &game_config,
                                    graphs,
                                    if is_p0_player { &arc_klv0 } else { &arc_klv1 },
                                );
                                let bag_empty = game_state.bag.is_empty();
                                let driver = if is_p0_player {
                                    player_driver(&mut driver_p0, &mut end_p0, bag_empty)
                                } else {
                                    player_driver(&mut driver_p1, &mut end_p1, bag_empty)
                                };

                                if let move_picker::MovePicker::Simmer(simmer_driver) = &mut *driver
                                {
                                    // https://doi.org/10.1145/2714064.2660195
                                    // https://prng.di.unimi.it/splitmix64.c
                                    simmer_driver.reseed_by(
                                        &seed
                                            .wrapping_add(census_mix64(
                                                pair_idx
                                                    .wrapping_mul(0x9e3779b97f4a7c15)
                                                    .wrapping_add(
                                                        u64::from(game_in_pair).wrapping_shl(40),
                                                    )
                                                    .wrapping_add(u64::from(num_turns)),
                                            ))
                                            .mixed(),
                                    );
                                    let klv_player = !is_p0_player as usize;
                                    if rollout_pool[klv_player]
                                        && let Some((lat, add, full_v)) = dyn_ctx_ref
                                    {
                                        let mut pool =
                                            off_board::<K>(&game_config, &game_state.board_tiles)?;
                                        game_config.take_rack(
                                            &mut pool,
                                            &game_state.current_player().rack,
                                        )?;
                                        let klv = if is_p0_player { &arc_klv0 } else { &arc_klv1 };
                                        simmer_driver.set_rollout_klv(std::sync::Arc::new(
                                            census::rollout_pool_klv(
                                                lat,
                                                add,
                                                &full_v[klv_player],
                                                klv,
                                                &pool,
                                            )?,
                                        ));
                                    }
                                }
                                let player = game_state.turn as usize;
                                #[cfg(not(target_family = "wasm"))]
                                let mode = &preempty[!is_p0_player as usize];
                                #[cfg(not(target_family = "wasm"))]
                                let preempty_turn = !matches!(mode, move_picker::PreemptyMode::Off)
                                    && super::preempty::applies(&game_config, game_state.bag.len());
                                #[cfg(target_family = "wasm")]
                                let preempty_turn = false;
                                // a tilted player's tilt, drawn again each
                                // turn from the game's generator, as
                                // autoplay's is
                                let filtered_movegen =
                                    &mut filtered_movegen[!is_p0_player as usize];
                                filtered_movegen.tilt_by_rng(&mut rng);
                                // a player that solves, once the bag is empty,
                                // plays the solve's move; else, or when the
                                // solve finds none, its picker's
                                let solved = if bag_empty && bots[!is_p0_player as usize].solves() {
                                    solved_move(
                                        &mut solvers[!is_p0_player as usize],
                                        (&game_config, vocab),
                                        &game_state,
                                        turn_times[!is_p0_player as usize],
                                    )?
                                } else {
                                    None
                                };
                                let play = if let Some(play) = &solved {
                                    carried[player].clear();
                                    play
                                } else if matches!(driver, move_picker::MovePicker::Hasty)
                                    && matches!(filtered_movegen, move_filter::GenMoves::Unfiltered)
                                    && !preempty_turn
                                {
                                    let params = compare_hasty_params(
                                        &board_snapshot,
                                        game_state.current_player(),
                                    );
                                    &generator.best(&params)?.play
                                } else {
                                    let last =
                                        last_play.as_ref().map(|play| move_picker::LastMove {
                                            board_before: &last_board,
                                            play,
                                            held: Held::Kept(&carried[player], &put_back[player]),
                                        });
                                    #[cfg(not(target_family = "wasm"))]
                                    driver.pick_a_move_after_with_preempty(
                                        filtered_movegen,
                                        generator.moves(),
                                        &board_snapshot,
                                        &game_state,
                                        &game_state.current_player().rack,
                                        (last, &mut next_carried, mode),
                                    )?;
                                    #[cfg(target_family = "wasm")]
                                    driver.pick_a_move_after(
                                        filtered_movegen,
                                        generator.moves(),
                                        &board_snapshot,
                                        &game_state,
                                        &game_state.current_player().rack,
                                        (last, &mut next_carried),
                                    )?;
                                    std::mem::swap(&mut carried[player], &mut next_carried);
                                    &generator.moves().plays()[0].play
                                };
                                put_back[player].clear();
                                if let movegen::Play::Exchange { tiles } = play {
                                    put_back[player].extend_from_slice(tiles);
                                }
                                last_board.copy_from_slice(&game_state.board_tiles);
                                match &mut last_play {
                                    Some(last_play) => last_play.clone_from(play),
                                    None => last_play = Some(play.clone()),
                                }
                                if player_swapped {
                                    if !pair_diverged
                                        && (num_turns as usize >= first_game_moves.len()
                                            || first_game_moves[num_turns as usize] != *play)
                                    {
                                        pair_diverged = true;
                                    }
                                } else {
                                    first_game_moves.push(play.clone());
                                }
                                game_state.play_of::<ScorerOf<K>, _>(
                                    &game_config,
                                    &mut rng,
                                    play,
                                )?;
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

                            let (p0_score, p1_score) = if player_swapped {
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
                    pairs.push((pair_idx, pair_results, pair_diverged));

                    if !quiet {
                        finished_pairs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let secs = t0.elapsed().as_secs();
                        let prev =
                            reported_secs.fetch_max(secs, std::sync::atomic::Ordering::Relaxed);
                        if secs > prev {
                            let pairs = finished_pairs.load(std::sync::atomic::Ordering::Relaxed);
                            writeln!(
                                boxed_stdout_or_stderr(),
                                "After {secs}s: {pairs} {}",
                                text::plural(&pairs, "pair", "pairs"),
                            )
                            .ok();
                        }
                    }
                }

                let mut all_timed = [(0, 0); 2];
                for (timed, driver) in all_timed.iter_mut().zip([&driver_p0, &driver_p1]) {
                    if let move_picker::MovePicker::Simmer(simmer) = driver {
                        *timed = simmer.timed_decisions();
                    }
                }
                Ok((pairs, all_timed))
            })
        })?;

        let mut pairs = Vec::new();
        let mut combined = GamePairStats::new();
        for (mut thread_pairs, timed) in parallelism::joined(handles)? {
            pairs.append(&mut thread_pairs);
            for (mine, theirs) in combined.timed.iter_mut().zip(timed) {
                mine.0 += theirs.0;
                mine.1 += theirs.1;
            }
        }
        pairs.sort_unstable_by_key(|&(pair_idx, _, _)| pair_idx);
        for (_, pair_results, pair_diverged) in pairs {
            for (p0_score, p1_score, num_turns, end_reason) in pair_results {
                combined.add_game(p0_score, p1_score, num_turns, end_reason, pair_diverged);
            }
        }

        writeln!(std::io::stdout())?;
        for (player, &(timed, without_rollouts)) in combined.timed.iter().enumerate() {
            if timed > 0 {
                writeln!(
                    std::io::stdout(),
                    "p{}'s simmer played its best root move with no rollout on {without_rollouts} of its {timed} timed {}",
                    player + 1,
                    text::plural(&timed, "decision", "decisions"),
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

    #[test]
    #[inline]
    fn compare_reports_combine_by_their_blocks() {
        let two = "\
4000 games (2000 pairs):
  wins: 1993 (49.83%)  losses: 1988 (49.70%)  draws: 19 (0.47%)
WCMP_P1_PCT 50.0625
WCMP_GAMES 4000
WCMP_PAIRS 2000
WCMP_P1_WINS 1993
WCMP_P1_LOSSES 1988
WCMP_P1_DRAWS 19
WCMP_P1_SCORE 461.557750
WCMP_P2_SCORE 460.890250
20 games (10 pairs):
WCMP_P1_PCT 47.5000
WCMP_P1_WINS_PCT 45.0000
WCMP_GAMES 20
WCMP_P1_WINS 9
WCMP_P1_LOSSES 10
WCMP_P1_DRAWS 1
WCMP_P1_SCORE 400.000000
WCMP_P2_SCORE 402.000000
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
        // a block from before the counts were written, one whose counts are
        // not its games, and no block at all are each refused
        assert!(CompareTotals::read("WCMP_P1_PCT 50.0000\nWCMP_GAMES 2\n".as_bytes()).is_err());
        assert!(
            CompareTotals::read(
                "WCMP_P1_PCT 50.0000\nWCMP_GAMES 4\nWCMP_P1_WINS 1\nWCMP_P1_LOSSES 1\nWCMP_P1_DRAWS 1\nWCMP_P1_SCORE 1\nWCMP_P2_SCORE 1\n"
                    .as_bytes()
            )
            .is_err()
        );
        assert!(CompareTotals::read("no block here\n".as_bytes()).is_err());
    }

    #[test]
    #[inline]
    fn census_counts_the_full_racks_the_tiles_can_make() {
        for (freqs, rack_size) in [
            (vec![2u8, 0, 3, 7], 5),
            (vec![1, 1, 1], 7),
            (vec![9, 2, 2, 4, 12], 7),
            (vec![0], 3),
        ] {
            let lat = census::MultisetLattice::new(freqs.len(), rack_size).unwrap();
            let mut tally = vec![0u8; freqs.len()];
            let held = (lat.full_rack_start()..lat.len())
                .filter(|&idx| {
                    lat.unrank_into(idx, &mut tally).unwrap();
                    tally.iter().zip(&freqs).all(|(&c, &f)| c <= f)
                })
                .count();
            assert_eq!(
                census_possible_full_racks(&freqs, rack_size),
                held,
                "{freqs:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn parse_board_counts_expands_repeats() {
        let expanded = |spec| {
            (parse_board_counts(spec).unwrap().into_iter())
                .flat_map(|(runs, n)| std::iter::repeat_n(n, runs))
                .collect::<Vec<_>>()
        };
        assert_eq!(expanded("256"), vec![256]);
        assert_eq!(
            expanded("100,200,200,300,500,500,500"),
            vec![100, 200, 200, 300, 500, 500, 500]
        );

        assert_eq!(
            expanded("100,2x200,300,3x500"),
            vec![100, 200, 200, 300, 500, 500, 500]
        );
        assert_eq!(expanded("4x256"), vec![256, 256, 256, 256]);

        assert_eq!(expanded("100, 2x200"), vec![100, 200, 200]);
        assert!(parse_board_counts("").is_err());
        assert!(parse_board_counts("abc").is_err());
        assert!(parse_board_counts("1,,2").is_err());
    }

    #[test]
    #[inline]
    fn census_counts_only_the_full_racks_drawable_from_the_tiles() {
        // three letters, racks of two; the tiles hold one of the first, two of
        // the second, and none of the third, so only {0,1} and {1,1} are
        // drawable
        let lat = census::MultisetLattice::new(3, 2).unwrap();
        let lo = lat.full_rack_start();
        let at = |tally: &[u8]| lat.rank(tally).unwrap() as usize - lo;
        let mut cnt = vec![0u64; lat.len() - lo];
        cnt[at(&[1, 1, 0])] = 5;
        cnt[at(&[0, 2, 0])] = 7;
        // a rack the tiles cannot make is left out
        cnt[at(&[2, 0, 0])] = 1;
        assert_eq!(least_full_rack_boards(&lat, &cnt, &[1, 2, 0]).unwrap(), 5);
        cnt[at(&[0, 2, 0])] = 3;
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
            assert_eq!(
                census_held(&lat, &freqs, 3)
                    .unwrap()
                    .iter()
                    .filter(|&&h| h)
                    .count(),
                held,
                "{freqs:?}"
            );
        }
    }

    #[test]
    #[inline]
    fn census_centers_a_leave_on_the_boards_that_value_it() {
        let mut sums = [0, 0];
        let mut counts = [0, 0];
        assert_eq!(
            sum_census_board(&[30000, 33000], 0, true, &mut sums, &mut counts),
            2,
        );
        assert_eq!(
            sum_census_board(
                &[40000, census::UNPLAYABLE.raw()],
                0,
                true,
                &mut sums,
                &mut counts
            ),
            0,
        );
        assert_eq!(sums, [0, 3000]);
        assert_eq!(counts, [2, 1]);
    }

    // the english tiles with racks of four, a lattice small enough to test on
    #[inline]
    fn english_racks_of_four() -> game_config::GameConfig {
        game_config::Options {
            preset: game_config::Source::Name("english"),
            tiles: None,
            board: None,
            keys: &[("rack-size", "4"), ("played-bonus", "4:50")],
        }
        .make_game_config(&|path| Err(format!("no {} to read", error::ShellWord(path)).into()))
        .unwrap()
    }

    // what generate (generate-full when full) writes from a summary, on three
    // threads
    #[inline]
    fn generated(summary: &[u8], leave_rows: bool, full: bool) -> Vec<u8> {
        generated_on(summary, leave_rows, full, 3)
    }

    #[inline]
    fn generated_on(summary: &[u8], leave_rows: bool, full: bool, threads: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader(summary);
        let writer = csv::Writer::from_writer(&mut out);
        if full {
            generate_leaves::<_, _, true>(
                english_racks_of_four(),
                reader,
                writer,
                leave_rows,
                threads,
                true,
            )
        } else {
            generate_leaves::<_, _, false>(
                english_racks_of_four(),
                reader,
                writer,
                leave_rows,
                threads,
                true,
            )
        }
        .unwrap();
        out
    }

    #[test]
    #[inline]
    fn the_census_generates_the_leaves_generate_does() {
        let game_config = english_racks_of_four();
        let alphabet = game_config.alphabet();
        let rack_size = game_config.rack_size() as usize;
        let lat = census::MultisetLattice::new(alphabet.len() as usize, rack_size).unwrap();
        let add = census::AddTable::new_with_threads(&lat, 2, true);
        let bag = (0..alphabet.len())
            .map(|t| alphabet.freq(t))
            .collect::<Vec<_>>();
        let held = census_held(&lat, &bag, 2).unwrap();
        let lo = lat.full_rack_start();
        // one full rack in nine never sampled, nor any with both blanks, the
        // rest 1 to 96 times: some leaves smooth, and those of both blanks (a
        // blank has no neighbors) fill in
        let mut sums = vec![0i64; lat.len() - lo];
        let mut counts = vec![0u64; lat.len() - lo];
        let mut tally = vec![0u8; lat.num_letters()];
        for (k, (sum, count)) in sums.iter_mut().zip(&mut counts).enumerate() {
            lat.unrank_into(lo + k, &mut tally).unwrap();
            if held[lo + k] && k % 9 != 0 && tally[0] < 2 {
                *count = 1 + (k as u64 * 7919) % 96;
                *sum = ((k as i64 * 104729) % 60000 - 20000) * *count as i64;
            }
        }
        let (summary, _) = census_summary_bytes(&lat, alphabet, (&sums, &counts, lo), 2).unwrap();
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        let mut rack = Vec::new();
        let (mut smoothed_some, mut filled_some) = (false, false);
        for full in [false, true] {
            let max_keep = rack_size - usize::from(!full);
            let (mut value, smoothed) =
                census_generate(&lat, &add, &bag, &held, (&sums, &counts), 2).unwrap();
            let filled = census_fill_in(&lat, &held, &mut value, max_keep).unwrap();
            smoothed_some |= smoothed > 0;
            filled_some |= filled > 0;
            let text = String::from_utf8(generated(&summary, false, full)).unwrap();
            // the threads share the subracks out, the sums added as one adds
            // them
            for threads in [1, 2, 7] {
                assert_eq!(
                    generated_on(&summary, false, full, threads),
                    text.as_bytes(),
                    "{threads} threads"
                );
            }
            let mut rows = 0;
            let mut csv_reader = csv::ReaderBuilder::new()
                .has_headers(false)
                .from_reader(text.as_bytes());
            let mut record = csv::StringRecord::new();
            while csv_reader.read_record(&mut record).unwrap() {
                let (leave, v) = (&record[0], &record[1]);
                parse_rack(&reader, leave, &mut rack).unwrap();
                tally.fill(0);
                rack.iter().for_each(|&t| tally[t as usize] += 1);
                let want = f64::from_str(v).unwrap();
                let got = value[lat.rank(&tally).unwrap() as usize];
                assert!(
                    want.is_nan() && got.is_nan()
                        || (want - got).abs() <= 1e-9 * want.abs().max(1.0),
                    "{leave}: generate {want}, census {got}"
                );
                rows += 1;
            }
            let kept = (lat.size_start(1)..lat.size_start(max_keep + 1))
                .filter(|&idx| held[idx])
                .count();
            assert_eq!(rows, kept);
        }
        assert!(smoothed_some && filled_some);
    }

    #[test]
    #[inline]
    fn the_census_takes_its_leave_rows_as_generate_does() {
        let game_config = english_racks_of_four();
        let alphabet = game_config.alphabet();
        let rack_size = game_config.rack_size() as usize;
        let lat = census::MultisetLattice::new(alphabet.len() as usize, rack_size).unwrap();
        let bag = (0..alphabet.len())
            .map(|t| alphabet.freq(t))
            .collect::<Vec<_>>();
        let held = census_held(&lat, &bag, 2).unwrap();
        // every multiset the tiles hold valued on 1 to 40 boards, the empty
        // one on 64, but one in seven of two tiles or more, which fill in
        let mut sums = vec![0i64; lat.len()];
        let mut counts = vec![0u64; lat.len()];
        for (idx, (sum, count)) in sums.iter_mut().zip(&mut counts).enumerate() {
            if held[idx] && (idx < lat.size_start(2) || idx % 7 != 0) {
                *count = if idx == 0 { 64 } else { 1 + idx as u64 % 40 };
                *sum = ((idx as i64 * 7919) % 50000 - 25000) * *count as i64;
            }
        }
        let (summary, _) = census_summary_bytes(&lat, alphabet, (&sums, &counts, 0), 2).unwrap();
        for full in [false, true] {
            let max_keep = rack_size - usize::from(!full);
            let mut value = census_board_means(&lat, &sums, &counts).unwrap();
            assert!(census_fill_in(&lat, &held, &mut value, max_keep).unwrap() > 0);
            let (leaves, _) = census_leaves_csv(&lat, alphabet, &value, max_keep, 2).unwrap();
            assert_eq!(
                String::from_utf8(leaves).unwrap(),
                String::from_utf8(generated(&summary, true, full)).unwrap()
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
            want.sort_unstable_by_key(|&b| (b % span, b));
            assert_eq!(got, want, "{from}..{to} span {span}");
        }
    }

    #[test]
    #[inline]
    fn merging_thread_maps_keeps_every_sample() {
        let mut dst = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut dst, &b"\x01"[..], 3000);
        let mut src = fash::MyHashMap::<bites::Bites, RackSum>::default();
        pool_one(&mut src, &b"\x01"[..], 4000);
        pool_one(&mut src, &b"\x02"[..], 5000);
        merge_rack_map(&mut dst, &mut src).unwrap();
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
        // a line without its losses is refused, in a run alone or with others
        assert!(resummarize(",2,3\nAT,2,3\n").is_err());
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
            false,
            1,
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
        let add = census::AddTable::new_with_threads(&lat, 1, false);
        let full_v = (0..lat.len() as i32)
            .map(|i| i * 7919 % 1000 - 500)
            .collect::<Vec<_>>();
        let pool = [1u8, 2, 0, 3];
        let pool_size: usize = pool.iter().map(|&c| c as usize).sum();
        let value = census::dynamic_leaves_of_pool(&lat, &add, &full_v, &pool).unwrap();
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
        sheet[lat.rank(&[0, 1, 0]).unwrap() as usize] = 10000;
        sheet[lat.rank(&[1, 1, 0]).unwrap() as usize] = 12000;
        sheet[lat.rank(&[1, 0, 1]).unwrap() as usize] = 7000;
        leave[lat.rank(&[1, 0, 0]).unwrap() as usize] = 1000;
        leave[lat.rank(&[0, 0, 1]).unwrap() as usize] = 3000;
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
    fn weigh_racks_finds_the_racks_a_placed_move_could_come_from() {
        // B played for 10: from BC (best: B, keeping C, 13) it gives up
        // nothing; from AB (best: AB, 12; the move keeps A, 11) it gives up 1.
        // Of the 6 ways to deal 2 of AABC, 1 is BC and 2 are AB. Exchanging or
        // not changes nothing here.
        let got = weigh_racks_of_aabc(true, MoveTiles::Placed(&[0, 1, 0]), 10000);
        assert_eq!(got.len(), 2);
        assert_eq!((&got[0].0[..], got[0].2), (&[0u8, 1, 1][..], 0));
        assert_eq!((&got[1].0[..], got[1].2), (&[1u8, 1, 0][..], 1000));
        assert!((got[0].1 - 1.0 / 6.0).abs() < 1e-12);
        assert!((got[1].1 - 2.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            got,
            weigh_racks_of_aabc(false, MoveTiles::Placed(&[0, 1, 0]), 10000)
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
                (&[0u8, 1, 1][..], 13000),
                (&[1u8, 0, 1][..], 7000),
                (&[1u8, 1, 0][..], 12000),
                (&[2u8, 0, 0][..], 0),
            ]
        );
        // with exchanges, AA's best is exchanging one A to keep the other (1)
        let got = weigh_racks_of_aabc(true, MoveTiles::Placed(&[0, 0, 0]), 0);
        assert_eq!((&got[3].0[..], got[3].2), (&[2u8, 0, 0][..], 1000));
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
                (&[0u8, 1, 1][..], 10000),
                (&[1u8, 0, 1][..], 4000),
                (&[1u8, 1, 0][..], 11000),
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
        let vocab_view = crate::movegen::Vocab::bare(&kwg);
        let board_snapshot =
            movegen::BoardSnapshot::new(&board_tiles, &game_config, &vocab_view, &klv);
        let scorer = std::cell::RefCell::new(crate::play_scorer::PlayScorer::new());
        let read = |s: &str| parse_infer_play(&mut *scorer.borrow_mut(), &board_snapshot, s);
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
            (3, 0.4f64.ln(), 9000),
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
            (2, 0.3f64.ln(), 2345),
            (3, 0.4f64.ln(), 9000),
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
    fn a_player_hands_over_to_its_end_picker_once_the_bag_is_empty() {
        type Picker<'a> = move_picker::MovePicker<'a, kwg::Node24, kwg::Node24>;
        let mut own: Picker = move_picker::MovePicker::Hasty;
        let mut end = move_picker::end_picker(EndPicker::Deft, 7);
        assert!(matches!(
            player_driver(&mut own, &mut end, false),
            move_picker::MovePicker::Hasty
        ));
        assert!(matches!(
            player_driver(&mut own, &mut end, true),
            move_picker::MovePicker::Deft(deft) if deft.window() == 7
        ));
        let mut end = move_picker::end_picker(EndPicker::Hasty, 7);
        let mut own: Picker = move_picker::MovePicker::Deft(move_picker::Deft::new(3, None));
        assert!(matches!(
            player_driver(&mut own, &mut end, true),
            move_picker::MovePicker::Hasty
        ));
        let mut none: Option<Picker> = None;
        assert!(matches!(
            player_driver(&mut own, &mut none, true),
            move_picker::MovePicker::Deft(deft) if deft.window() == 3
        ));
    }

    #[test]
    #[inline]
    fn compare_makes_each_players_bot_of_its_own_settings() {
        use clap::Parser as _;
        let cli = Cli::<Words>::try_parse_from([
            "leave",
            "compare",
            "k",
            "-",
            "-",
            "1",
            "--p1-picker",
            "simmer",
            "--p1-iters",
            "7",
            "--p1-plies",
            "3",
            "--p1-time-ms",
            "9",
            "--p1-winpct",
            "w.csv",
            "--p1-rollout-pool",
            "--p1-preempty-final",
            "--p1-endgame",
            "deft",
            "--p1-window",
            "2",
            "--p2-picker",
            "deft",
            "--p2-positional",
            "v.txt",
            "--p2-preempty",
            "--p1-tilt",
            "3",
        ])
        .unwrap();
        let Task::Compare(a) = cli.task else {
            panic!("not compare")
        };
        let [p0, p1] = a.bots();
        assert_eq!(picker_name(p0.picker.clone()), "simmer");
        assert_eq!((p0.iters, p0.plies), (7, 3));
        assert_eq!(p0.time_ms.map(std::num::NonZeroU64::get), Some(9));
        assert_eq!(p0.win_pct.as_deref(), Some(std::path::Path::new("w.csv")));
        assert!(p0.rollout_pool && !p0.preempty && p0.preempty_final);
        assert!(matches!(p0.endgame, Some(EndPicker::Deft)));
        assert_eq!(p0.window, Some(2.0));
        assert_eq!(p0.tilt, Some(3));
        assert!(p1.tilt.is_none());
        assert!(p0.positional.is_none());
        assert_eq!(picker_name(p1.picker.clone()), "deft");
        assert_eq!(
            (p1.iters, p1.plies),
            (
                move_picker::DEFAULT_NUM_SIM_ITERS,
                move_picker::DEFAULT_NUM_SIM_PLIES as u8
            )
        );
        assert!(p1.time_ms.is_none() && p1.win_pct.is_none() && p1.window.is_none());
        assert!(!p1.rollout_pool && p1.preempty && !p1.preempty_final);
        assert!(p1.endgame.is_none());
        assert_eq!(
            p1.positional.as_deref(),
            Some(std::path::Path::new("v.txt"))
        );
    }

    #[test]
    #[inline]
    fn a_players_bot_solves_once_the_bag_is_empty_when_its_endgame_is_solve() {
        use clap::Parser as _;
        let cli = Cli::<Words>::try_parse_from([
            "leave",
            "compare",
            "k",
            "-",
            "-",
            "1",
            "--p2-picker",
            "deft",
            "--p2-endgame",
            "solve",
        ])
        .unwrap();
        let Task::Compare(a) = cli.task else {
            panic!("not compare")
        };
        let [p0, p1] = a.bots();
        assert!(!p0.solves() && p1.solves());
        // the deft player that solves hands over to no picker for it
        assert!(
            p1.end_picker::<kwg::Node24, kwg::Node24, movegen::KurniaMoveGenerator, false>()
                .unwrap()
                .is_none()
        );
    }

    #[test]
    #[inline]
    fn a_player_takes_a_window_when_ever_deft_and_is_hasty_only_when_never_otherwise() {
        let (hasty, deft) = (Some(EndPicker::Hasty), Some(EndPicker::Deft));
        for (picker, endgame, ever, throughout) in [
            (PlayerPicker::Hasty, None, false, true),
            (PlayerPicker::Hasty, hasty.clone(), false, true),
            (PlayerPicker::Hasty, deft.clone(), true, false),
            (PlayerPicker::Deft, None, true, false),
            (PlayerPicker::Deft, hasty.clone(), true, false),
            (PlayerPicker::Simmer, None, false, false),
            (PlayerPicker::Simmer, deft, true, false),
            (PlayerPicker::Dynamic, hasty, false, false),
        ] {
            let name = picker_name(picker.clone());
            let bot = BotArgs {
                picker,
                endgame,
                ..BotArgs::hasty()
            };
            assert_eq!(bot.ever_deft(), ever, "{name}");
            assert_eq!(bot.hasty_throughout(), throughout, "{name}");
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
        let mut lex_rng = GameRng::from_stream(&RunSeed::Short(2), 0);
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
            crate::movegen::Vocab::new(&game_config, &kwg, crate::movegen::Tables::Anagrams)
                .unwrap();
        let mut losses = Losses::new(&game_config);
        let mut checker = move_filter::LimitedVocabChecker::new();
        let mut seeker = movegen::KurniaMoveGenerator::new(&game_config);
        let mut sorted = Vec::new();
        let mut game_state = game_state::GameState::new(&game_config);
        let mut final_scores = vec![0; game_config.num_players() as usize];
        let (mut known, mut unknown) = (0, 0);
        for game in 0..20 {
            let mut rng = GameRng::from_stream(&RunSeed::Short(1), game);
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
        racks::RackTable::write_krt(
            &read_klv(&game_config, &leaves_path).unwrap(),
            &game_config,
            &mut table,
        )
        .unwrap();
        let racks_path = format!("{dir}/leaves.krt");
        std::fs::write(&racks_path, table).unwrap();
        let boards_path = format!("{dir}/boards");
        for lean in [false, true] {
            let boards = |racks: Option<RackSource>| {
                harvest_boards::<Words, _, _>(
                    game_config.clone(),
                    kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                    read_klv_with_racks(&game_config, &leaves_path, racks, 1).unwrap(),
                    &boards_path,
                    HarvestParams {
                        num_games: 4,
                        seed: Some(RunSeed::Short(1)),
                        stride: std::num::NonZeroU32::new(1),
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
            assert_eq!(
                boards(Some(RackSource::File(racks_path.as_str()))),
                walked,
                "lean {lean}"
            );
            harvest_boards::<Words, _, _>(
                game_config.clone(),
                kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                read_klv_with_racks(&game_config, &leaves_path, None, 1).unwrap(),
                &boards_path,
                HarvestParams {
                    num_games: 4,
                    seed: Some(RunSeed::Short(1)),
                    stride: std::num::NonZeroU32::new(1),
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

    // a run seeded with a long seed (0xHEX, two hex digits a byte of the
    // generator's seed) plays the same games on any number of threads
    #[test]
    fn a_long_seed_plays_the_same_games_on_any_number_of_threads() {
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
        let klv = klv::kbwg_from_bytes_alloc(klv::EMPTY_KLV_BYTES.to_vec()).unwrap();
        let klv = std::sync::Arc::new(klv);
        let dir = format!(
            "{}/target/long_seed_threads-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = <GameRng as rand::SeedableRng>::Seed::default();
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = i as u8;
        }
        let seed = RunSeed::Long(bytes);
        let table = |threads: usize| {
            let out = format!("{dir}/winpct-{threads}.csv");
            generate_winpct_table::<Words, _, _>(
                game_config.clone(),
                kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                std::sync::Arc::clone(&klv),
                &out,
                GamesParams {
                    num_games: 12,
                    seed: Some(seed.clone()),
                    threads,
                    lean: false,
                    quiet: true,
                },
            )
            .unwrap();
            let written = std::fs::read_to_string(&out).unwrap();
            std::fs::remove_file(&out).unwrap();
            written
        };
        let one = table(1);
        assert!(!one.is_empty());
        assert_eq!(table(3), one);
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn harvest_boards_plays_under_woadwage_rules() {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let classic = game_config::GameConfig::Static(game_config::StaticGameConfig {
            rack_size: 3,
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
            harvest_boards::<Words, _, _>(
                game_config.clone(),
                kwg::kbwg_from_bytes_alloc(kwg_bytes.to_vec(), false).unwrap(),
                read_klv(game_config, "-").unwrap(),
                &boards_path,
                HarvestParams {
                    num_games: 2,
                    seed: Some(RunSeed::Short(1)),
                    stride: std::num::NonZeroU32::new(1),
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
    #[inline]
    fn rollout_pool_leaves_are_the_pools_dynamic_leaves() {
        let lat = census::MultisetLattice::new(4, 3).unwrap();
        let add = census::AddTable::new_with_threads(&lat, 1, false);
        let made = |idx: usize| (idx as i64 * 7919 % 1000 - 500) as f64 * 10.0;
        let (bin, _) = census_klv2_bytes(&lat, &made, 0.0, &|_| true, true).unwrap();
        let klv = klv::kbwg_from_bytes_alloc(bin).unwrap();
        let full_v = census::full_rack_values(&lat, &klv).unwrap();
        let pool = [1u8, 2, 0, 3];
        let value = census::dynamic_leaves_of_pool(&lat, &add, &full_v, &pool).unwrap();
        let baseline = value[0];
        assert!(baseline.is_finite());
        let pooled = census::rollout_pool_klv(&lat, &add, &full_v, &klv, &pool).unwrap();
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
