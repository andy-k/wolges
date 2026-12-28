// Copyright (C) 2020-2027 Andy Kurnia.

// two players' bots, as leave compare and auto take them: their settings, what
// they read, and their moves

use super::game_kind::{Arms, GameKind, ScorerOf};
use super::infer::{Carried, Held, InferLeaves};
use super::leave_shared::{GameRng, RunSeed, compare_hasty_params, make_reader, read_klv};
use super::move_picker::{BotArgs, BotChallenge, BotTables, EndPicker, PlayerPicker, picker_name};
use super::movegen::{BestMove, Moves};
use super::streams::census_mix64;
use super::{
    census, endgame, equity, error, game_config, game_state, klv, kwg, move_filter, move_picker,
    movegen, racks, simmer, text, whole_file, win_pct,
};
use std::sync::Arc;

type BestOf<K> = <<K as GameKind>::Moves as movegen::Moves>::Best;

pub type KlvPair = (
    std::sync::Arc<klv::Klv<kwg::Node24>>,
    std::sync::Arc<klv::Klv<kwg::Node24>>,
);

#[inline]
pub fn read_klv_pair(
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
pub enum RackSource<'a> {
    File(&'a str),
    Build,
}

// a player's own file, else its own build, else the file both players' take,
// else the build both take
#[inline]
pub fn rack_source<'a>(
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
pub fn read_klv_pair_with_racks(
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
pub fn read_klv_with_racks(
    game_config: &game_config::GameConfig,
    path: &str,
    racks: Option<RackSource>,
    threads: usize,
) -> error::Returns<klv::Klv<kwg::Node24>> {
    let klv = read_klv(game_config, path)?;
    Ok(match racks {
        None => klv,
        Some(RackSource::File(racks)) => {
            let krt = whole_file::read_whole(racks)?;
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

// each player's settings; Tilts: what a game takes for its players' tilts
#[derive(clap::Args)]
#[command(arg(crate::twin!(p0_rollout_pool, "no-p1-rollout-pool")))]
#[command(arg(crate::twin!(p1_rollout_pool, "no-p2-rollout-pool")))]
#[command(arg(crate::twin!(p0_preempty, "no-p1-preempty")))]
#[command(arg(crate::twin!(p1_preempty, "no-p2-preempty")))]
#[command(arg(crate::twin!(p0_preempty_final, "no-p1-preempty-final")))]
#[command(arg(crate::twin!(p1_preempty_final, "no-p2-preempty-final")))]
#[command(arg(crate::twin!(p0_to_win, "no-p1-to-win")))]
#[command(arg(crate::twin!(p1_to_win, "no-p2-to-win")))]
#[command(arg(crate::twin!(racks_build, "no-krt-build")))]
#[command(arg(crate::twin!(racks0_build, "no-p1-krt-build")))]
#[command(arg(crate::twin!(racks1_build, "no-p2-krt-build")))]
pub struct PlayerArgs<Tilts: clap::Args> {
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
    pub tilts: Tilts,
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
    pub sim_threads: std::num::NonZeroUsize,
}

impl<Tilts: clap::Args> PlayerArgs<Tilts> {
    // each player's bot, made of its p1- or p2- settings: the one place they
    // are taken
    pub fn bots(&self, [p0_tilt, p1_tilt]: [Option<i8>; 2]) -> [BotArgs; 2] {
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

    // the players' leaves, each with its rack table
    pub fn read_leaves(
        &self,
        game_config: &game_config::GameConfig,
        [path0, path1]: [&str; 2],
        threads: usize,
    ) -> error::Returns<KlvPair> {
        read_klv_pair_with_racks(
            game_config,
            path0,
            path1,
            rack_source(
                self.racks0.as_deref(),
                self.racks0_build,
                self.racks.as_deref(),
                self.racks_build,
            ),
            rack_source(
                self.racks1.as_deref(),
                self.racks1_build,
                self.racks.as_deref(),
                self.racks_build,
            ),
            threads,
        )
    }
}

// a player's bot, its settings read
pub struct PlayerBot {
    pub args: BotArgs,
    pub turn_time: Option<std::time::Duration>,
    pub preempty: move_picker::PreemptyMode,
    window: i32,
    pub positional: Option<(String, move_picker::PositionalTerm)>, // its file
}

impl PlayerBot {
    fn new(game_config: &game_config::GameConfig, args: BotArgs) -> error::Returns<Self> {
        if args.solves() {
            game_config.supports(game_config::Op::Endgame)?;
        }
        let (window, preempty) = (args.deft_window()?, args.preempty_mode()?);
        let turn_time = args.turn_time()?;
        args.check_simmer_settings()?;
        let positional = match &args.positional {
            None => None,
            Some(path) => {
                // its name as the program's flags give it, text
                let path = path.to_string_lossy().into_owned();
                let text = String::from_utf8(whole_file::read_whole(&path)?)?;
                Some((path, move_picker::PositionalTerm::parse(&text)?))
            }
        };
        Ok(Self {
            args,
            turn_time,
            preempty,
            window,
            positional,
        })
    }

    // whether its picks or its rollouts read full racks' values
    fn reads_full_leaves(&self) -> bool {
        match self.args.picker {
            PlayerPicker::Dynamic | PlayerPicker::SimmerDynamicRoot => true,
            PlayerPicker::Simmer => self.args.rollout_pool,
            PlayerPicker::Hasty | PlayerPicker::Deft => false,
        }
    }
}

pub fn checked_bots(
    game_config: &game_config::GameConfig,
    [p0, p1]: [BotArgs; 2],
) -> error::Returns<[PlayerBot; 2]> {
    Ok([
        PlayerBot::new(game_config, p0)?,
        PlayerBot::new(game_config, p1)?,
    ])
}

// the bot, as compare names it
impl std::fmt::Display for PlayerBot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let args = &self.args;
        let iters = args.iters;
        let plies = usize::from(args.plies);
        let picker = args.picker.clone();
        let line = match picker {
            PlayerPicker::Simmer | PlayerPicker::SimmerDynamicRoot => format!(
                "{} ({iters} {} a move, {plies} {} each, win%={})",
                picker_name(picker),
                text::plural(&iters, "rollout", "rollouts"),
                text::plural(&plies, "ply", "plies"),
                (args.win_pct.as_ref()).map_or_else(
                    || "sigmoid".to_string(),
                    |path| error::ShellWord(path.to_string_lossy().as_ref()).to_string()
                ),
            ),
            PlayerPicker::Deft => format!(
                "{} (of its moves within {} of its best equity, the one leaving the fewest bingo lanes; with the bag empty, the first that goes out and wins, else out in two; with two to a rack's worth in the bag, one leaving exactly one there)",
                picker_name(picker),
                equity::Equity::new(self.window),
            ),
            PlayerPicker::Hasty | PlayerPicker::Dynamic => picker_name(picker).to_string(),
        };
        let line = match &self.positional {
            Some((path, _)) => {
                let path = error::ShellWord(path);
                format!("{line}; each move's equity with the positional term of {path} added")
            }
            None => line,
        };
        f.write_str(&match args.endgame.clone() {
            None => line,
            Some(EndPicker::Hasty) => format!("{line}; once the bag is empty, hasty"),
            Some(EndPicker::Deft) => format!(
                "{line}; once the bag is empty, deft within {}",
                equity::Equity::new(self.window),
            ),
            Some(EndPicker::Solve) => {
                format!("{line}; once the bag is empty, the solve's move")
            }
        })
    }
}

// what the players read, made once for every thread
pub struct PlayerTables {
    win_pct: [Option<Arc<win_pct::WinPctTable>>; 2],
    // what a simmer's inferences read, one a leave table
    infer_leaves: [Option<InferLeaves>; 2],
    same_leaves: bool,
    dynamic: Option<(census::MultisetLattice, census::AddTable, [Vec<i32>; 2])>,
}

impl PlayerTables {
    pub fn new<M: Moves>(
        game_config: &game_config::GameConfig,
        [klv0, klv1]: [&Arc<klv::Klv<kwg::Node24>>; 2],
        [p0, p1]: &[PlayerBot; 2],
        threads: usize,
    ) -> error::Returns<Self> {
        let win_pct = |bot: &PlayerBot| -> error::Returns<_> {
            Ok(match &bot.args.win_pct {
                Some(path) => Some(Arc::new(win_pct::WinPctTable::from_csv(make_reader(
                    &path.to_string_lossy(),
                )?)?)),
                None => None,
            })
        };
        let inferring =
            !M::infers_by_rack() && game_config.supports(game_config::Op::Inference).is_ok();
        let same_leaves = Arc::ptr_eq(klv0, klv1);
        let leaves_of = |made: bool, klv: &klv::Klv<kwg::Node24>| {
            (made && inferring)
                .then(|| InferLeaves::new(game_config, klv))
                .transpose()
        };
        let (sims0, sims1) = (p0.args.simmer(), p1.args.simmer());
        let dynamic = if p0.reads_full_leaves() || p1.reads_full_leaves() {
            let num_letters = game_config.alphabet().len() as usize;
            let rack_size = game_config.rack_size() as usize;
            census::check_letters(num_letters)?;
            let lat = census::MultisetLattice::new(num_letters, rack_size)?;
            let full_v_of = |bot: &PlayerBot, klv| match bot.reads_full_leaves() {
                true => census::full_rack_values(&lat, klv),
                false => Ok(Vec::new()),
            };
            let full_v = [full_v_of(p0, klv0)?, full_v_of(p1, klv1)?];
            let add = census::AddTable::new_with_threads(&lat, threads, false)?;
            Some((lat, add, full_v))
        } else {
            None
        };
        Ok(Self {
            win_pct: [win_pct(p0)?, win_pct(p1)?],
            infer_leaves: [
                leaves_of(sims0 || (same_leaves && sims1), klv0)?,
                leaves_of(sims1 && !same_leaves, klv1)?,
            ],
            same_leaves,
            dynamic,
        })
    }

    // a thread's players
    pub fn players<
        'a,
        K: GameKind,
        N: kwg::Node + Sync + Send + 'static,
        const LEAN: bool,
        const LEAN_ONLY: bool,
    >(
        &'a self,
        bots: &'a [PlayerBot; 2],
        (game_config, vocab, kwg): (
            &'a Arc<game_config::GameConfig>,
            &'a movegen::Vocab<N>,
            &kwg::Kwg<N>,
        ),
        klvs: [&'a Arc<klv::Klv<kwg::Node24>>; 2],
        limits: &PlayerLimits,
    ) -> error::Returns<[Player<'a, K, N, LEAN, LEAN_ONLY>; 2]>
    where
        endgame::Arm<LEAN>: endgame::ArmPool,
        endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
    {
        let player = |at: usize| -> error::Returns<Player<'a, K, N, LEAN, LEAN_ONLY>> {
            let bot = &bots[at];
            let dynamic = (self.dynamic.as_ref()).map(|(lat, add, full_v)| klv::DynamicLeavesRef {
                lat,
                add,
                full_v: &full_v[at],
                min_keep: 0,
                take_kept: false,
            });
            let own = bot.args.move_picker(
                game_config,
                vocab,
                klvs[at],
                BotTables {
                    dynamic_leaves: dynamic.clone(),
                    win_pct_table: self.win_pct[at].as_ref(),
                    positional: bot.positional.as_ref().map(|(_, term)| term.copied()),
                    sim_threads: limits.sim_threads,
                    quiet: limits.quiet,
                    memory: limits.memory.clone(),
                    infer_leaves: self.infer_leaves[if self.same_leaves { 0 } else { at }].as_ref(),
                },
            )?;
            Ok(Player {
                bot,
                game_config,
                vocab,
                klv: klvs[at],
                own,
                end: bot.args.end_picker()?,
                solver: None,
                solved: None,
                filter: bot.args.gen_moves(game_config, kwg),
                rollout_leaves: dynamic.filter(|_| bot.args.rollout_pool),
                memory: limits.memory.clone(),
            })
        };
        Ok([player(0)?, player(1)?])
    }
}

pub struct PlayerLimits {
    pub sim_threads: usize,
    pub quiet: bool,
    pub memory: Option<endgame::MemoryLimit>,
}

// a player on a thread
pub struct Player<'a, K: GameKind, N: kwg::Node, const LEAN: bool, const LEAN_ONLY: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    bot: &'a PlayerBot,
    game_config: &'a Arc<game_config::GameConfig>,
    vocab: &'a movegen::Vocab<N>,
    klv: &'a Arc<klv::Klv<kwg::Node24>>,
    own: move_picker::MovePicker<'a, N, kwg::Node24, K::Moves, LEAN_ONLY>,
    end: Option<move_picker::MovePicker<'a, N, kwg::Node24, K::Moves, LEAN_ONLY>>,
    // made at its first solve
    solver: Option<endgame::EndgameSolver<'a, N, kwg::Node24, LEAN, K::Moves>>,
    solved: Option<movegen::Play>, // the last solve's
    filter: move_filter::GenMoves<'static>,
    // where its rollouts' leaves are valued from the decision's pool
    rollout_leaves: Option<klv::DynamicLeavesRef<'a>>,
    memory: Option<endgame::MemoryLimit>,
}

impl<K: GameKind, N: kwg::Node + Sync + Send + 'static, const LEAN: bool, const LEAN_ONLY: bool>
    Player<'_, K, N, LEAN, LEAN_ONLY>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
    endgame::Arm<LEAN_ONLY>: Arms<K::Moves>,
{
    // a tilted player's tilt, drawn again each turn from the game's generator
    #[inline(always)]
    pub fn draw_tilt(&mut self, rng: &mut GameRng) -> Option<&move_filter::Tilt<'static>> {
        self.filter.tilt_by_rng(rng);
        match &self.filter {
            move_filter::GenMoves::Tilt { tilt, .. } => Some(tilt),
            _ => None,
        }
    }

    // a turn's move: the solve's once the bag is empty, for a player that
    // solves; else, or when the solve finds none, its picker's
    pub fn pick<'p>(
        &'p mut self,
        generator: &'p mut BestOf<K>,
        board_snapshot: &movegen::BoardSnapshot<'_, N, kwg::Node24>,
        game_state: &game_state::GameState,
        last: &mut LastMoves,
        turn_seed: &RunSeed,
    ) -> error::Returns<&'p movegen::Play> {
        let game_config = &**self.game_config;
        let bag_empty = game_state.bag.is_empty();
        let player = game_state.turn as usize;
        let rack = &game_state.current_player().rack;
        let picker = player_driver(&mut self.own, &mut self.end, bag_empty);
        if let move_picker::MovePicker::Simmer(simmer) = picker {
            simmer.reseed_by(turn_seed);
            if let Some(dynamic) = &self.rollout_leaves {
                let mut pool = Vec::new();
                game_config
                    .tiles_off_board_of::<ScorerOf<K>>(&game_state.board_tiles, &mut pool)?;
                game_config.take_rack(&mut pool, rack)?;
                simmer.set_rollout_klv(Arc::new(census::rollout_pool_klv(
                    dynamic.lat,
                    dynamic.add,
                    dynamic.full_v,
                    self.klv,
                    &pool,
                )?));
            }
        }
        if bag_empty && self.bot.args.solves() {
            self.solved = solved_move(
                &mut self.solver,
                (self.game_config, self.vocab),
                game_state,
                (self.bot.turn_time, self.memory.clone()),
            )?;
            if let Some(play) = &self.solved {
                last.carried[player].clear();
                return Ok(play);
            }
        }
        #[cfg(not(target_family = "wasm"))]
        let preempty_turn = !matches!(self.bot.preempty, move_picker::PreemptyMode::Off)
            && super::preempty::applies(game_config, game_state.bag.len());
        #[cfg(target_family = "wasm")]
        let preempty_turn = false;
        if matches!(picker, move_picker::MovePicker::Hasty)
            && matches!(self.filter, move_filter::GenMoves::Unfiltered)
            && !preempty_turn
        {
            let params = compare_hasty_params(board_snapshot, game_state.current_player());
            return Ok(&generator.best(&params)?.play);
        }
        let LastMoves {
            board,
            play,
            has_play,
            carried,
            put_back,
            next_carried,
        } = last;
        let seen = (play.as_ref().filter(|_| *has_play)).map(|play| move_picker::LastMove {
            board_before: board,
            play,
            held: Held::Kept(&carried[player], &put_back[player]),
        });
        #[cfg(not(target_family = "wasm"))]
        picker.pick_a_move_after_with_preempty(
            &mut self.filter,
            generator.moves(),
            board_snapshot,
            game_state,
            rack,
            (seen, next_carried, &self.bot.preempty),
        )?;
        #[cfg(target_family = "wasm")]
        picker.pick_a_move_after(
            &mut self.filter,
            generator.moves(),
            board_snapshot,
            game_state,
            rack,
            (seen, next_carried),
        )?;
        std::mem::swap(&mut carried[player], next_carried);
        let best = generator.moves().plays().first();
        Ok(&best.ok_or("the picker listed no move")?.play)
    }

    // move_picker::Simmer::timed_decisions of its own picker
    pub fn timed_decisions(&self) -> (u64, u64) {
        match &self.own {
            move_picker::MovePicker::Simmer(simmer) => simmer.timed_decisions(),
            _ => (0, 0),
        }
    }
}

// a turn's sim seed, of the run's, the game's number, and the turn's in it
// https://doi.org/10.1145/2714064.2660195
// https://prng.di.unimi.it/splitmix64.c
#[inline(always)]
pub fn turn_seed(seed: &RunSeed, game: u64, turn: u64) -> RunSeed {
    seed.wrapping_add(census_mix64(
        game.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(turn),
    ))
    .mixed()
}

// a game's last move and the board before it, for a sim to infer from; each
// player's inference of its opponent, carried to its next; and the tiles each
// has put back since. Cleared as a game starts
pub struct LastMoves {
    board: Vec<u8>,
    play: Option<movegen::Play>, // its memory kept from game to game
    has_play: bool,
    carried: Vec<Carried>,
    put_back: Vec<Vec<u8>>,
    next_carried: Carried,
}

impl LastMoves {
    pub fn new(game_state: &game_state::GameState) -> Self {
        let players = game_state.players.len();
        Self {
            board: vec![0; game_state.board_tiles.len()],
            play: None,
            has_play: false,
            carried: vec![Carried::default(); players],
            put_back: vec![Vec::new(); players],
            next_carried: Carried::default(),
        }
    }

    pub fn clear(&mut self) {
        self.has_play = false;
        self.carried.iter_mut().for_each(Carried::clear);
        self.put_back.iter_mut().for_each(Vec::clear);
    }

    // the move about to be played
    #[inline]
    pub fn set(&mut self, game_state: &game_state::GameState, play: &movegen::Play) {
        let put_back = &mut self.put_back[game_state.turn as usize];
        put_back.clear();
        if let movegen::Play::Exchange { tiles } = play {
            put_back.extend_from_slice(tiles);
        }
        self.board.copy_from_slice(&game_state.board_tiles);
        match &mut self.play {
            Some(last) => last.clone_from(play),
            None => self.play = Some(play.clone()),
        }
        self.has_play = true;
    }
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
    (time, memory): (Option<std::time::Duration>, Option<endgame::MemoryLimit>),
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
        memory,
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
