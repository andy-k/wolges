// Copyright (C) 2020-2026 Andy Kurnia.

// the shell's commands as clap reads them: each line's words (split as sh
// splits them, its short forms written out first) are one command's argv, read
// here once into the command and its values, which its handler takes as they
// are

use crate::game_kind::GameKind;
use clap::{CommandFactory as _, FromArgMatches as _};

// a line's command, its first word naming it
#[derive(clap::Parser)]
#[command(
    no_binary_name = true,
    disable_help_subcommand = true,
    disable_help_flag = true,
    color = clap::ColorChoice::Never
)]
struct Typed {
    #[command(subcommand)]
    command: Command,
}

// the programs' game options, as preset takes them, or the rules played by
// written as a preset file
#[derive(Clone, clap::Args)]
pub struct Preset {
    #[command(subcommand)]
    pub written: Option<PresetText>,
    #[command(flatten)]
    pub game: crate::game_args::GameArgs,
    #[arg(
        long,
        help = "how coordinates are shown and typed, instead of the preset's"
    )]
    pub coordinates: Option<Coordinates>,
}

// the rules played by as a preset file reads them: shown, or saved to a file
#[derive(Clone, clap::Subcommand)]
pub enum PresetText {
    Show,
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Save {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
    },
}

// a bot's picker and settings, as the leave program's compare task takes them
// for a player
#[derive(Clone, clap::Args)]
pub struct Bot {
    #[command(flatten)]
    pub args: crate::move_picker::BotArgs,
}

// the shell's commands, each a group's, the groups flattened so that each
// command is read at the top as before (each group's own parse a function of
// its own)
#[derive(Clone, clap::Subcommand)]
pub enum Command {
    #[command(flatten)]
    Setup(SetupCommand),
    #[command(flatten)]
    Move(MoveCommand),
    #[command(flatten)]
    View(ViewCommand),
    #[command(flatten)]
    Analysis(AnalysisCommand),
    #[command(flatten)]
    Job(JobCommand),
    #[command(flatten)]
    Shell(ShellCommand),
}

// the commands of the rules, the lexicon, the leaves, the game and its players
#[derive(Clone, clap::Subcommand)]
pub enum SetupCommand {
    Kwg {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
    },
    #[command(arg(crate::twin!(racks_build, "no-krt-build")))]
    #[command(after_help = crate::flags::TWINS_HELP)]
    Klv {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        racks: Option<std::path::PathBuf>,
        #[arg(
            long = "krt-build",
            conflicts_with = "racks",
            help = "make the rack table the leaves make (leave racks) from them in place of reading one"
        )]
        #[arg(overrides_with = "racks_build_twin")]
        racks_build: bool,
    },
    // preset takes the programs' game options, a bundled preset's name a word
    // of its own and --file for --preset-file, each file named from ~ or ~user
    // found in that home directory
    #[command(arg_required_else_help = true)]
    #[command(mut_arg("preset", |arg| {
        arg.long(None)
            .index(1)
            .help("a bundled preset, by its name")
    }))]
    #[command(mut_arg("preset_file", |arg| arg.long("file").value_parser(path())))]
    #[command(mut_arg("tiles_file", |arg| arg.value_parser(path())))]
    #[command(mut_arg("board_file", |arg| arg.value_parser(path())))]
    #[command(after_help = crate::flags::TWINS_HELP)]
    Preset(Preset),
    Position(Position),
    #[command(arg(crate::twin!(same, "no-same")))]
    New {
        #[arg(long)]
        #[arg(overrides_with = "same_twin")]
        same: bool,
        #[arg(long, value_name = "N", allow_negative_numbers = true)]
        #[arg(conflicts_with_all = ["swap", "random"])]
        rotate: Option<i64>,
        #[arg(long, conflicts_with = "random")]
        swap: bool,
        #[arg(long)]
        random: bool,
        seed: Option<super::GameSeed>,
    },
    Challenges {
        #[command(subcommand)]
        rule: ChallengeRule,
    },
    Nonstandard {
        #[arg(value_name = "on|off")]
        on: OnOff,
    },
    Player {
        n: usize,
        #[command(subcommand)]
        kind: PlayerKindArg,
    },
    #[command(arg(crate::twin!(default, "no-default")))]
    Nick {
        #[arg(long)]
        #[arg(overrides_with = "default_twin")]
        default: bool,
        n: usize,
        #[arg(required_unless_present = "nick")]
        name: Option<String>,
        #[arg(long, value_name = "NICK")]
        nick: Option<String>,
    },
}

// the commands of the moves of a game, and moving through them
#[derive(Clone, clap::Subcommand)]
pub enum MoveCommand {
    // the player's number, if given, comes before the tiles
    #[command(allow_missing_positional = true)]
    Rack {
        n: Option<usize>,
        tiles: String,
    },
    Play {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "MOVE")]
        play: Vec<String>,
    },
    // bot takes a bot's picker and settings, as player N bot does
    #[command(after_help = crate::flags::TWINS_HELP)]
    Bot(Bot),
    Challenge {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "WORD")]
        words: Vec<String>,
    },
    Withdraw,
    Lost {
        n: usize,
    },
    Bonus {
        #[arg(allow_negative_numbers = true)]
        points: i32,
    },
    Note {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        text: Vec<String>,
    },
    Adjust {
        #[arg(allow_negative_numbers = true)]
        points: i32,
    },
    Time {
        n: usize,
        #[arg(allow_negative_numbers = true)]
        points: i32,
    },
    Penalty {
        n: usize,
        #[arg(allow_negative_numbers = true)]
        points: i32,
    },
    End,
    Back {
        #[arg(default_value_t = 1)]
        n: usize,
    },
    Forward {
        #[arg(default_value_t = 1)]
        n: usize,
    },
    Goto {
        #[arg(value_parser = upto)]
        #[arg(value_name = "N|end")]
        n: Upto,
    },
    Undo,
    Lines,
    Line {
        k: usize,
    },
    #[command(after_help = crate::flags::TWINS_HELP)]
    #[command(arg(crate::twin!(loss_at_zero, "no-loss-at-zero")))]
    Clock {
        #[arg(value_name = "PLAYER|SECONDS")]
        value: Option<String>,
        #[arg(value_name = "SECONDS", value_parser = clock_millis)]
        seconds: Option<u64>,
        #[command(flatten)]
        flags: ClockFlags,
    },
    Cp,
    Cr,
    Took {
        #[arg(value_name = "PLAYER|TIME")]
        entry: String,
        #[arg(value_name = "TIME")]
        time: Option<String>,
    },
    Left {
        #[arg(value_name = "PLAYER|TIME", allow_hyphen_values = true)]
        entry: String,
        #[arg(value_name = "TIME", allow_hyphen_values = true)]
        time: Option<String>,
    },
}

// what the clock command sets besides the time
#[derive(Clone, Default, clap::Args)]
pub struct ClockFlags {
    #[arg(long, value_name = "SECONDS", value_parser = clock_millis)]
    pub increment: Option<u64>,
    #[arg(long, value_name = "SECONDS", value_parser = clock_millis)]
    pub turn: Option<u64>,
    #[arg(long, value_name = "SECONDS", value_parser = clock_millis)]
    pub bank: Option<u64>,
    #[arg(long, value_name = "POINTS")]
    pub penalty: Option<u32>,
    #[arg(long, value_name = "minute|second")]
    pub per: Option<ClockPer>,
    #[arg(long, value_name = "SECONDS", value_parser = clock_millis)]
    pub max_overtime: Option<u64>,
    #[arg(long)]
    #[arg(overrides_with = "loss_at_zero_twin")]
    pub loss_at_zero: bool,
}

// what a clock's penalty is counted by, each one or part of one past zero
#[derive(Clone, Copy, clap::ValueEnum)]
pub enum ClockPer {
    Minute,
    Second,
}

impl ClockFlags {
    // whether none was given
    pub fn is_empty(&self) -> bool {
        self.increment.is_none()
            && self.turn.is_none()
            && self.bank.is_none()
            && self.penalty.is_none()
            && self.per.is_none()
            && self.max_overtime.is_none()
            && !self.loss_at_zero
    }
}

// the commands of the position shown, and the moves of a rack
#[derive(Clone, clap::Subcommand)]
pub enum ViewCommand {
    Board,
    #[command(arg(crate::twin!(sheet, "no-sheet")))]
    List {
        #[arg(short = 's', long)]
        #[arg(overrides_with = "sheet_twin")]
        sheet: bool,
    },
    Show,
    Coordinates {
        #[arg(value_name = "standard|flipped")]
        which: Option<Coordinates>,
    },
    Gen {
        n: usize,
    },
    Kibitz {
        #[arg(value_parser = kibitz)]
        #[arg(value_name = "N|off")]
        n: Kibitz,
    },
    Reply {
        n: usize,
        #[command(flatten)]
        told: Told,
    },
    Score {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "MOVE")]
        moves: Vec<String>,
    },
    Check {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "WORD")]
        words: Vec<String>,
    },
    Value {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        tiles: Vec<String>,
    },
    #[command(name = "value-")]
    ValueSub {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "RACK")]
        racks: Vec<String>,
    },
    #[command(name = "value+")]
    ValueSuper {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "RACK")]
        racks: Vec<String>,
    },
    Anagram {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "RACK")]
        racks: Vec<String>,
    },
    #[command(name = "anagram-")]
    AnagramSub {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "RACK")]
        racks: Vec<String>,
    },
    #[command(name = "anagram+")]
    AnagramSuper {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "RACK")]
        racks: Vec<String>,
    },
    Winpct {
        #[arg(allow_negative_numbers = true)]
        spread: i32,
        bag: usize,
        my: usize,
        opp: usize,
        #[arg(long, value_name = "SPREAD", allow_negative_numbers = true)]
        changed: Option<i32>,
        #[arg(long, value_name = "TABLE", value_parser = path())]
        #[arg(value_hint = clap::ValueHint::FilePath)]
        table: Option<std::path::PathBuf>,
    },
    #[command(name = "winpct-here")]
    WinpctHere {
        #[arg(long, value_name = "SPREAD", allow_negative_numbers = true)]
        changed: Option<i32>,
        #[arg(long, value_name = "TABLE", value_parser = path())]
        #[arg(value_hint = clap::ValueHint::FilePath)]
        table: Option<std::path::PathBuf>,
    },
    #[command(arg(crate::twin!(grid, "no-grid")))]
    Hooks {
        #[arg(long)]
        #[arg(overrides_with = "grid_twin")]
        grid: bool,
    },
}

// the commands of the searches of a position
#[derive(Clone, clap::Subcommand)]
pub enum AnalysisCommand {
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Threats(Threats),
    Review {
        #[arg(long, value_name = "N")]
        sim: Option<u64>,
        #[arg(long, num_args = 0..=1, value_name = "SECONDS")]
        endgame: Option<Option<f64>>,
    },
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Prune {
        #[arg(
            required = true,
            value_parser = path(),
            value_hint = clap::ValueHint::FilePath
        )]
        file: Option<std::path::PathBuf>,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
        #[command(subcommand)]
        pays: Option<Pays>,
    },
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Sim {
        #[arg(required = true)]
        #[arg(value_name = "ITERS")]
        iterations: Option<u64>,
        #[command(subcommand)]
        what: Option<Sim>,
    },
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Infer {
        #[arg(required = true)]
        #[arg(value_name = "mover|public")]
        view: Option<View>,
        #[command(subcommand)]
        what: Option<Infer>,
    },
    #[command(args_conflicts_with_subcommands = true)]
    Endgame(Endgame),
    Draw {
        #[command(subcommand)]
        step: DrawStep,
    },
}

// the two steps of a draw's value: every draw prepared, then one asked of
#[derive(Clone, clap::Subcommand)]
pub enum DrawStep {
    Prepare {
        #[arg(long, value_name = "TILES")]
        kept: Option<String>,
        #[arg(long, value_name = "TILES")]
        unseen: Option<String>,
    },
    Of {
        tiles: Option<String>,
    },
}

// the commands of the jobs, and the memory they take
#[derive(Clone, clap::Subcommand)]
pub enum JobCommand {
    Pause {
        n: Option<usize>,
    },
    Progress {
        #[arg(value_name = "on|off")]
        on: OnOff,
    },
    Ps,
    Fg {
        n: usize,
    },
    Bg,
    Kill {
        #[arg(value_parser = killed)]
        #[arg(value_name = "N|done")]
        n: Killed,
    },
    Wait {
        n: Option<usize>,
    },
    Sleep {
        seconds: f64,
    },
    Timeout {
        seconds: f64,
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    Threads {
        #[arg(allow_negative_numbers = true)]
        #[arg(value_name = "N")]
        n: Option<i64>,
    },
    Memory {
        #[command(subcommand)]
        cap: Option<Memory>,
    },
    Evict {
        #[command(subcommand)]
        what: Evict,
    },
}

// the commands of the shell itself: its files, its help, its directory
#[derive(Clone, clap::Subcommand)]
pub enum ShellCommand {
    Log,
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Save {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: Option<std::path::PathBuf>,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
    },
    Source {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
    },
    Gcg {
        #[command(subcommand)]
        what: Gcg,
    },
    Cgp {
        #[command(subcommand)]
        what: Cgp,
    },
    Help {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        #[arg(value_name = "WORD")]
        words: Vec<String>,
    },
    Size,
    Quote {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        text: Vec<String>,
    },
    Pwd,
    Cd {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::DirPath)]
        dir: Option<std::path::PathBuf>,
    },
    Exit,
}

// what a command is told of the opponent's rack: the tiles known to be on it,
// the inference job whose inference they may hold by, and the leaves they may
// have kept, each with its weight
#[derive(Clone, PartialEq, clap::Args)]
pub struct Told {
    #[arg(long, value_name = "TILES")]
    pub known: Option<String>,
    #[arg(long, value_name = "N")]
    pub inferred: Option<usize>,
    #[arg(long, num_args = 2.., value_names = ["LEAVE", "WEIGHT"])]
    pub kept: Option<Vec<String>>,
}

impl Told {
    // the Told holding nothing
    pub fn empty() -> Self {
        Self {
            known: None,
            inferred: None,
            kept: None,
        }
    }
}

// a threats question: after the move given, if any, the plays to list, how
// they are shown, the tiles unseen if given, the seed of the racks drawn when
// a step's time runs out if given, and what is told of the opponent's rack; or
// threats show, the last question listed again
#[derive(Clone, PartialEq, clap::Args)]
pub struct Threats {
    #[arg(num_args = 0..=2, value_name = "MOVE")]
    pub play: Vec<String>,
    #[arg(long, value_name = "N", required = true)]
    pub count: Option<usize>,
    #[command(flatten)]
    pub shown: Shown,
    #[arg(long, value_name = "TILES")]
    pub unseen: Option<String>,
    #[arg(long, value_name = "S")]
    pub seed: Option<crate::streams::Seed<rand::rngs::ChaCha20Rng>>,
    #[command(flatten)]
    pub told: Told,
    #[command(subcommand)]
    pub show: Option<ThreatsShow>,
}

// how a threats answer is shown: only the plays placing a tile on a square,
// each square some play reaches, and the board with each empty square's chance
// of any play there
#[derive(Clone, PartialEq, clap::Args)]
#[command(arg(crate::twin!(squares, "no-squares")))]
#[command(arg(crate::twin!(grid, "no-grid")))]
pub struct Shown {
    #[arg(long, value_name = "SQUARE")]
    pub square: Option<String>,
    #[arg(long)]
    #[arg(overrides_with = "squares_twin")]
    pub squares: bool,
    #[arg(long)]
    #[arg(overrides_with = "grid_twin")]
    pub grid: bool,
}

#[derive(Clone, PartialEq, clap::Subcommand)]
pub enum ThreatsShow {
    Show {
        #[arg(long, value_name = "N")]
        count: Option<usize>,
        #[command(flatten)]
        shown: Shown,
    },
}

// a position typed in whole: its board's rows, each player's score, the player
// to move, the scoreless turns and the passes in a row, each player's
// exchanges, and the seed its bag is shuffled from
#[derive(Clone, clap::Args)]
pub struct Position {
    pub fen: String,
    #[arg(long, num_args = 1.., required = true, value_name = "POINTS")]
    #[arg(allow_negative_numbers = true)]
    pub scores: Vec<i32>,
    #[arg(long, value_name = "N")]
    pub turn: usize,
    #[arg(long, value_name = "ZEROS")]
    pub zeros: u16,
    #[arg(long, value_name = "PASSES")]
    pub passes: u16,
    #[arg(long, num_args = 1.., required = true, value_name = "EXCHANGES")]
    #[arg(allow_negative_numbers = true)]
    pub exchanges: Vec<i16>,
    #[arg(long, value_name = "SEED")]
    pub seed: Option<super::GameSeed>,
}

// a move as a sim takes it, with a bonus or taken back
#[derive(Clone, clap::Args)]
#[command(arg(crate::twin!(withdraw, "no-withdraw")))]
pub struct Held {
    #[arg(num_args = 1..=2, required = true, value_name = "MOVE")]
    pub play: Vec<String>,
    #[arg(long, value_name = "POINTS", conflicts_with = "withdraw")]
    pub bonus: Option<i32>,
    #[arg(long)]
    #[arg(overrides_with = "withdraw_twin")]
    pub withdraw: bool,
}

// how many plies a sim's rollouts play after a candidate, or to the game's end
#[derive(Clone)]
pub enum Plies {
    Plies(usize),
    End,
}

// --plies N, or end
fn plies(word: &str) -> Result<Plies, std::num::ParseIntError> {
    match word {
        "end" => Ok(Plies::End),
        n => n.parse().map(Plies::Plies),
    }
}

// how sim new starts a sim
#[derive(Clone, clap::Args)]
#[command(arg(crate::twin!(pass, "no-pass")))]
pub struct SimNew {
    #[arg(long, value_name = "N|end", value_parser = plies)]
    pub plies: Option<Plies>,
    #[arg(long, value_name = "SEED")]
    pub seed: Option<crate::streams::Seed<crate::simmer::DefaultRng>>,
    #[arg(long, num_args = 2, value_names = ["K", "N"])]
    pub part: Option<Vec<u64>>,
    #[arg(long)]
    #[arg(overrides_with = "pass_twin")]
    pub pass: bool,
    #[command(flatten)]
    pub told: Told,
}

#[derive(Clone, clap::Subcommand)]
pub enum Sim {
    New(SimNew),
    Add(Held),
    Pin(Held),
    Unpin(Held),
    Drop(Held),
    Remove(Held),
    Pause(Held),
    Resume(Held),
    Against(Held),
    Show {
        n: usize,
        #[arg(long, help = "each mean's standard error beside it")]
        errors: bool,
    },
    Fresh {
        iterations: u64,
    },
    // its values, or off for none
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Prune {
        #[arg(required = true)]
        every: Option<std::num::NonZeroU64>,
        #[arg(required = true)]
        z: Option<f64>,
        #[arg(required = true)]
        decided: Option<f64>,
        #[command(subcommand)]
        off: Option<Off>,
    },
    Z {
        alpha: f64,
    },
    Set {
        #[arg(
            long,
            value_name = "N|end",
            value_parser = plies,
            conflicts_with_all = ["known", "inferred", "kept"]
        )]
        plies: Option<Plies>,
        #[command(flatten)]
        told: Told,
    },
    Stop,
    // its values, or off for none
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Endgame {
        #[arg(required = true)]
        plies: Option<std::num::NonZeroU8>,
        bag: Option<usize>,
        #[command(subcommand)]
        off: Option<Off>,
    },
    // its values, or off for none
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Emptying {
        #[arg(required = true)]
        moves: Option<std::num::NonZeroUsize>,
        #[arg(required = true)]
        plies: Option<std::num::NonZeroU8>,
        #[command(subcommand)]
        off: Option<Off>,
    },
    Exact {
        #[arg(value_name = "on|off")]
        on: OnOff,
    },
    Split {
        #[arg(value_name = "N")]
        most: usize,
    },
    // a candidate's, or whether sims keep them
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Replies(Replies),
    // its count, or off for none
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    #[command(name = "cutbingo")]
    CutBingo {
        #[arg(required = true)]
        most: Option<std::num::NonZeroUsize>,
        #[arg(long, value_name = "MS")]
        ms: Option<f64>,
        #[command(subcommand)]
        off: Option<Off>,
    },
}

// the candidate whose replies are listed, how many of them (none: all), and
// whether only those of a whole rack; or whether sims keep them
#[derive(Clone, clap::Args)]
#[command(arg(crate::twin!(bingos, "no-bingos")))]
pub struct Replies {
    #[command(flatten)]
    pub held: Held,
    #[arg(long, value_name = "N")]
    pub count: Option<usize>,
    #[arg(long)]
    #[arg(overrides_with = "bingos_twin")]
    pub bingos: bool,
    #[command(subcommand)]
    pub keep: Option<KeepReplies>,
}

#[derive(Clone, PartialEq, clap::Subcommand)]
pub enum KeepReplies {
    On,
    Off,
}

// a setting's values taken away
#[derive(Clone, clap::Subcommand)]
pub enum Off {
    Off,
}

// an endgame command: a move to value too (with a bonus or withdrawn), the
// settings it changes for itself and the endgames after it, the first moves it
// steers, or one of its lists
#[derive(Clone, clap::Args)]
#[command(arg(crate::twin!(withdraw, "no-withdraw")))]
pub struct Endgame {
    #[arg(num_args = 0..=2, value_name = "MOVE")]
    pub play: Vec<String>,
    #[arg(
        long,
        value_name = "POINTS",
        conflicts_with = "withdraw",
        requires = "play"
    )]
    pub bonus: Option<i32>,
    #[arg(long, requires = "play")]
    #[arg(overrides_with = "withdraw_twin")]
    pub withdraw: bool,
    #[command(flatten)]
    pub settings: EndgameSettings,
    #[command(flatten)]
    pub steer: EndgameSteer,
    #[command(subcommand)]
    pub what: Option<EndgameList>,
}

impl Endgame {
    // whether the line only sets or steers, valuing nothing
    pub fn sets_only(&self) -> bool {
        self.play.is_empty() && (self.settings.given() || self.steer.given())
    }
}

// the settings of an endgame's search with tiles in the bag, each given kept
// for the endgames after it, the others as they were: a switch given, or its
// twin, is a setting given (on, or off), read from where clap says each came
// from
#[derive(Clone)]
pub struct EndgameSettings {
    pub model: Option<Model>,
    pub part: Option<Vec<usize>>,
    estimates: Option<bool>,
    cuts: Option<bool>,
}

// the settings' flags, as clap reads them
#[derive(clap::Args)]
#[command(arg(crate::twin!(estimates, "no-estimates")))]
#[command(arg(crate::twin!(cuts, "no-cuts")))]
struct EndgameFlags {
    #[arg(long, value_enum)]
    model: Option<Model>,
    #[arg(long, num_args = 2, value_names = ["K", "N"])]
    part: Option<Vec<usize>>,
    #[arg(long)]
    #[arg(overrides_with = "estimates_twin")]
    estimates: bool,
    #[arg(long)]
    #[arg(overrides_with = "cuts_twin")]
    cuts: bool,
}

impl clap::FromArgMatches for EndgameSettings {
    fn from_arg_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let flags = EndgameFlags::from_arg_matches(matches)?;
        Ok(Self {
            model: flags.model,
            part: flags.part,
            estimates: crate::flags::switch_given(matches, ("estimates", "estimates_twin")),
            cuts: crate::flags::switch_given(matches, ("cuts", "cuts_twin")),
        })
    }

    fn update_from_arg_matches(&mut self, matches: &clap::ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl clap::Args for EndgameSettings {
    fn augment_args(command: clap::Command) -> clap::Command {
        EndgameFlags::augment_args(command)
    }

    fn augment_args_for_update(command: clap::Command) -> clap::Command {
        EndgameFlags::augment_args_for_update(command)
    }
}

impl EndgameSettings {
    // whether any setting is given
    pub fn given(&self) -> bool {
        self.model.is_some()
            || self.part.is_some()
            || self.estimates().is_some()
            || self.cuts().is_some()
    }

    // whether the early passes estimate, if given
    pub fn estimates(&self) -> Option<bool> {
        self.estimates
    }

    // whether a move that cannot win as often as the best stops being valued,
    // if given
    pub fn cuts(&self) -> Option<bool> {
        self.cuts
    }
}

// how a search with tiles in the bag sees the tiles not on the board
#[derive(Clone, clap::ValueEnum)]
pub enum Model {
    InfoSets,
    Determinized,
    RandomDraws,
    Adversarial,
    Cooperative,
}

// the first moves an endgame command steers, for the solves of its position
#[derive(Clone, clap::Args)]
pub struct EndgameSteer {
    #[arg(long, num_args = 1.., value_name = "MOVE")]
    pub only: Option<Vec<String>>,
    #[arg(long, num_args = 0.., value_name = "MOVE")]
    pub first: Option<Vec<String>>,
    #[arg(long, num_args = 1..=2, value_name = "MOVE")]
    pub add: Option<Vec<String>>,
    #[arg(long, num_args = 1..=2, value_name = "MOVE")]
    pub remove: Option<Vec<String>>,
    #[arg(long, num_args = 1..=2, value_name = "MOVE")]
    pub pause: Option<Vec<String>>,
    #[arg(long, num_args = 1..=2, value_name = "MOVE")]
    pub resume: Option<Vec<String>>,
}

impl EndgameSteer {
    // whether any is given
    pub fn given(&self) -> bool {
        self.only.is_some()
            || self.first.is_some()
            || self.add.is_some()
            || self.remove.is_some()
            || self.pause.is_some()
            || self.resume.is_some()
    }
}

// the lists an endgame command shows
#[derive(Clone, clap::Subcommand)]
pub enum EndgameList {
    Moves {
        n: Option<usize>,
    },
    Draws {
        #[arg(num_args = 1..=2, required = true, value_name = "MOVE")]
        play: Vec<String>,
    },
    Orders {
        #[arg(num_args = 1..=2, required = true, value_name = "MOVE")]
        play: Vec<String>,
        #[arg(long, default_value_t = 0)]
        from: usize,
        #[arg(long)]
        count: Option<usize>,
    },
}

// a setting turned on or off
#[derive(Clone, PartialEq, clap::ValueEnum)]
pub enum OnOff {
    On,
    Off,
}

// how a player's moves are made
#[derive(Clone, clap::Subcommand)]
pub enum PlayerKindArg {
    Human,
    Given,
    // the bot's picker and settings, as bot takes them
    #[command(after_help = crate::flags::TWINS_HELP)]
    Bot(Bot),
}

// where goto goes: the end of a move, or the end of the game
#[derive(Clone)]
pub enum Upto {
    Move(usize),
    End,
}

// a clock's time in milliseconds: a whole number of seconds, or pieces of a
// number and a unit (d, h, m, s, or ms) written together and summed, as 1h30m;
// a seconds piece may have up to three decimals, as 1.5s
pub fn clock_millis(word: &str) -> Result<u64, String> {
    let too_many = || "too many seconds".to_string();
    if !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
        let seconds: u64 = word.parse().map_err(|_| too_many())?;
        return seconds.checked_mul(1000).ok_or_else(too_many);
    }
    if word.is_empty() {
        return Err("no time given".into());
    }
    let mut total = 0u64;
    let mut rest = word;
    while !rest.is_empty() {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let after = &rest[digits..];
        let places = match after.strip_prefix('.') {
            Some(fraction) => fraction.bytes().take_while(u8::is_ascii_digit).count(),
            None => 0,
        };
        let fraction = if places > 0 { &after[1..=places] } else { "" };
        let unit_at = digits + if places > 0 { 1 + places } else { 0 };
        let unit = &rest[unit_at..];
        if digits == 0 {
            return Err(format!("{unit} needs a number before it"));
        }
        let (each, len): (u64, usize) = match unit {
            u if u.starts_with("ms") => (1, 2),
            u if u.starts_with('d') => (86400000, 1),
            u if u.starts_with('h') => (3600000, 1),
            u if u.starts_with('m') => (60000, 1),
            u if u.starts_with('s') => (1000, 1),
            "" => return Err(format!("{rest} needs a unit: d, h, m, s, or ms")),
            _ => return Err(format!("unknown unit in {unit}: use d, h, m, s, or ms")),
        };
        if places > 0 && each != 1000 {
            return Err(format!("only seconds take decimals: {rest}"));
        }
        if places > 3 {
            return Err(format!("no finer than milliseconds: {rest}"));
        }
        let count: u64 = rest[..digits].parse().map_err(|_| too_many())?;
        let mut piece = count.checked_mul(each).ok_or_else(too_many)?;
        if places > 0 {
            let tenths: u64 = format!("{fraction:0<3}").parse().map_err(|_| too_many())?;
            piece = piece.checked_add(tenths).ok_or_else(too_many)?;
        }
        total = total.checked_add(piece).ok_or_else(too_many)?;
        rest = &rest[unit_at + len..];
    }
    Ok(total)
}

// a clock's time in milliseconds, a leading minus sign for a time past zero
pub fn clock_signed_millis(word: &str) -> Result<i64, String> {
    let (negative, word) = match word.strip_prefix('-') {
        Some(word) => (true, word),
        None => (false, word),
    };
    let ms = i64::try_from(clock_millis(word)?).map_err(|_| "too many seconds".to_string())?;
    Ok(if negative { -ms } else { ms })
}

// goto's N, or end
fn upto(word: &str) -> Result<Upto, std::num::ParseIntError> {
    match word {
        "end" => Ok(Upto::End),
        n => n.parse().map(Upto::Move),
    }
}

// how many moves kibitz lists, or off for none
#[derive(Clone)]
pub enum Kibitz {
    Moves(usize),
    Off,
}

// kibitz's N, or off
fn kibitz(word: &str) -> Result<Kibitz, std::num::ParseIntError> {
    match word {
        "off" => Ok(Kibitz::Off),
        n => n.parse().map(Kibitz::Moves),
    }
}

// the job kill stops, or done for every job that ended
#[derive(Clone)]
pub enum Killed {
    Job(usize),
    Done,
}

// kill's N, or done
fn killed(word: &str) -> Result<Killed, std::num::ParseIntError> {
    match word {
        "done" => Ok(Killed::Done),
        n => n.parse().map(Killed::Job),
    }
}

// how coordinates are shown and typed
#[derive(Clone, clap::ValueEnum)]
pub enum Coordinates {
    Standard,
    Flipped,
}

// whose view the inference takes: the side to move's, or an annotator's
#[derive(Clone, clap::ValueEnum)]
pub enum View {
    Mover,
    Public,
}

#[derive(Clone, clap::Subcommand)]
pub enum Gcg {
    #[command(arg(crate::twin!(shown, "no-shown")))]
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Save {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: Option<std::path::PathBuf>,
        #[arg(short = 's', long)]
        #[arg(overrides_with = "shown_twin")]
        shown: bool,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
    },
    Load(GcgLoad),
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Words {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        out: std::path::PathBuf,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
        #[arg(
            required = true,
            value_name = "PATH",
            value_parser = path(),
            value_hint = clap::ValueHint::FilePath
        )]
        paths: Vec<std::path::PathBuf>,
    },
}

// where gcg load reads a game from, one of them: a file (a bare word always
// naming one), a Woogles game by its id, a cross-tables annotated game by its
// number, or a link
#[derive(Clone, clap::Args)]
#[group(required = true, multiple = false)]
pub struct GcgLoad {
    #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
    pub file: Option<std::path::PathBuf>,
    #[arg(short = 'w', long, value_name = "ID")]
    pub woogles: Option<String>,
    #[arg(short = 'x', long, value_name = "N")]
    pub xt: Option<String>,
    #[arg(short = 'u', long, value_name = "URL")]
    pub url: Option<String>,
}

#[derive(Clone, clap::Subcommand)]
pub enum ChallengeRule {
    Double,
    Triple,
    Single,
    Bonus {
        #[arg(allow_negative_numbers = true)]
        points: i32,
        #[arg(value_name = "word|turn")]
        per: Option<Per>,
    },
    Minus {
        #[arg(allow_negative_numbers = true)]
        points: i32,
        #[arg(value_name = "word|turn")]
        per: Option<Per>,
    },
}

// what a challenge's points are counted by
#[derive(Clone, PartialEq, clap::ValueEnum)]
pub enum Per {
    Word,
    Turn,
}

#[derive(Clone, clap::Subcommand)]
pub enum Pays {
    Pays { uses: usize },
}

#[derive(Clone, clap::Subcommand)]
pub enum Infer {
    Show {
        n: usize,
    },
    #[command(arg(crate::twin!(replace, "no-replace")))]
    Export {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
        #[arg(long)]
        #[arg(overrides_with = "replace_twin")]
        replace: bool,
    },
    Import {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
    },
    Fuzz {
        fuzz: f64,
    },
    Passes {
        #[arg(value_name = "on|off")]
        on: OnOff,
    },
}

#[derive(Clone, clap::Subcommand)]
pub enum Memory {
    Endgame { gb: f64 },
    Reserve { mb: usize },
    Sim { gb: f64 },
}

#[derive(Clone, clap::Subcommand)]
pub enum Evict {
    Kwg {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
    },
    #[command(arg(crate::twin!(racks_build, "no-krt-build")))]
    #[command(after_help = crate::flags::TWINS_HELP)]
    Klv {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: std::path::PathBuf,
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        racks: Option<std::path::PathBuf>,
        #[arg(
            long = "krt-build",
            conflicts_with = "racks",
            help = "make the rack table the leaves make (leave racks) from them in place of reading one"
        )]
        #[arg(overrides_with = "racks_build_twin")]
        racks_build: bool,
    },
}

#[derive(Clone, clap::Subcommand)]
pub enum Cgp {
    Load {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        cgp: Vec<String>,
    },
    Save {
        #[arg(value_parser = path(), value_hint = clap::ValueHint::FilePath)]
        file: Option<std::path::PathBuf>,
    },
}

// why a line's words are no command: clap's own help asked for, to be shown as
// it is, or the error clap found, with the usage of the command as help lists
// it
pub enum Refused {
    Help(String),
    Error(String),
}

// the short commands, each with the words it is short for
pub const SHORT_FORMS: &[(&str, &[&str])] = &[
    ("r", &["rack"]),
    ("p", &["play"]),
    ("k", &["gen"]),
    ("b", &["board"]),
    ("l", &["list"]),
    ("z", &["pause"]),
    ("kz", &["kibitz"]),
    ("<", &["back"]),
    (">", &["forward"]),
    ("g", &["goto"]),
    ("adj", &["adjust"]),
    (".", &["source"]),
    ("gl", &["gcg", "load"]),
    ("glw", &["gcg", "load", "--woogles"]),
    ("glx", &["gcg", "load", "--xt"]),
    ("glu", &["gcg", "load", "--url"]),
    ("gs", &["gcg", "save"]),
];

// a short form's words written out in full into out: +N is bonus N, and each
// short command its long one; false, out untouched, for a command typed in
// full
pub fn long_form(words: &[String], out: &mut super::LineWords) -> bool {
    let Some(first) = words.first() else {
        return false;
    };
    out.clear();
    if let Some(points) = first.strip_prefix('+') {
        out.push("bonus");
        out.push(points);
    } else if let Some((_, longer)) = SHORT_FORMS.iter().find(|(short, _)| short == first) {
        for word in *longer {
            out.push(word);
        }
    } else {
        return false;
    }
    for word in &words[1..] {
        out.push(word);
    }
    true
}

// the commands, each one's usage the rows of help naming it, built once for
// every line read
pub fn shell_commands<K: GameKind>() -> clap::Command {
    let commands = K::commands(Typed::command().override_usage("help [WORD]"));
    let mut command = with_usages(commands, &super::help_rows::<K>(), &mut Vec::new());
    command.build();
    command
}

// the commands, shared by a shell's sessions and its line editor
pub type Shared = std::sync::Arc<std::sync::Mutex<clap::Command>>;

pub fn shared_commands<K: GameKind>() -> Shared {
    std::sync::Arc::new(std::sync::Mutex::new(shell_commands::<K>()))
}

// each subcommand of command (path its words), and theirs, given as usage the
// help rows whose words start with its path (but the short forms), a word of
// the form A|B naming A and B
fn with_usages(
    mut command: clap::Command,
    help: &[super::HelpSection],
    path: &mut Vec<String>,
) -> clap::Command {
    let names = (command.get_subcommands())
        .map(|sub| sub.get_name().to_string())
        .collect::<Vec<_>>();
    for name in names {
        path.push(name.clone());
        let rows = (help.iter())
            .filter(|(heading, _)| *heading != "Short forms")
            .flat_map(|(_, rows)| rows.iter())
            .filter(|(form, _)| {
                let mut words = form.split(' ');
                path.iter().all(|word| {
                    words.next().is_some_and(|typed| {
                        (typed.trim_end_matches(',').split('|')).any(|one| one == word)
                    })
                })
            })
            .collect::<Vec<_>>();
        let usage = (rows.iter().map(|(form, _)| *form))
            .collect::<Vec<_>>()
            .join("\n       ");
        // what its -h and --help say above the usage: its rows, as help WORD
        // lists them
        let about = (rows
            .iter()
            .map(|(form, what)| format!("{form}  {}", super::help_text(what))))
        .collect::<Vec<_>>()
        .join("\n\n");
        command = command.mut_subcommand(&name, |sub| {
            // a command of no flags takes words starting with - as they are
            // (but -h or --help, clap's help, as its first word); one with
            // flags, numbers below 0
            let flagged = (sub.get_arguments())
                .any(|arg| arg.get_long().is_some() || arg.get_short().is_some());
            let sub = with_usages(sub, help, path)
                .mut_args(|arg| match arg.is_positional() && !flagged {
                    true => arg.allow_hyphen_values(true),
                    false => arg,
                })
                .allow_negative_numbers(flagged);
            if usage.is_empty() {
                // a command this kind of game lacks is offered nowhere
                sub.hide(true)
            } else {
                sub.override_usage(usage).about(about)
            }
        });
        path.pop();
    }
    command
}

// the command words name, read as clap reads it (for the tests; a line run
// reads its runs too, parse_with_runs)
#[cfg(test)]
pub fn parse(commands: &mut clap::Command, words: &[String]) -> Result<Command, Refused> {
    parse_with_runs(commands, words, &mut Vec::new())
}

// the command words name, read as clap reads it, with the runs of its words
// that name moves put in runs (move_runs), from the one reading
pub fn parse_with_runs(
    commands: &mut clap::Command,
    words: &[String],
    runs: &mut Vec<MoveRun>,
) -> Result<Command, Refused> {
    // -h or --help right after a command's words is clap's help for it, even
    // where it takes words starting with - as they are
    let mut at = &mut *commands;
    let mut rest = words;
    while let Some((word, after)) = rest.split_first()
        && at.find_subcommand(word).is_some()
    {
        at = at.find_subcommand_mut(word).expect("found");
        rest = after;
    }
    if rest.len() < words.len() {
        match rest.first().map(String::as_str) {
            Some("-h") => return Err(Refused::Help(at.render_help().to_string())),
            Some("--help") => return Err(Refused::Help(at.render_long_help().to_string())),
            _ => {}
        }
    }
    // whether the command takes a bonus, read from its arguments: clap's
    // matches answer an argument it lacks as absent in a release build
    let takes = (at.get_arguments()).any(|arg| arg.get_id() == "bonus");
    let read = (commands.try_get_matches_from_mut(words)).and_then(|matches| {
        let typed = Typed::from_arg_matches(&matches)?;
        move_runs(words, &matches, takes, runs);
        Ok(typed.command)
    });
    match read {
        Ok(read) => Ok(read),
        Err(err) => {
            use clap::error::ErrorKind;
            let text = err.to_string();
            match err.kind() {
                ErrorKind::DisplayHelp
                | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
                | ErrorKind::DisplayVersion => Err(Refused::Help(text)),
                _ => {
                    let text = text.strip_prefix("error: ").unwrap_or(&text);
                    Err(Refused::Error(text.trim_end().to_string()))
                }
            }
        }
    }
}

// the arguments that take moves (the move of a sim's verb, of threats, and the
// one an endgame values, the moves of its draws and of its flags that steer)
const MOVES: &[&str] = &["play", "only", "first", "add", "remove", "pause", "resume"];

// a run of words that clap reads as moves: where it starts and ends in the
// words, and whether the list's bonus or withdraw goes with its move (where
// the command takes one and none was typed); a word in it may be a flag with
// its move joined by =, as --only=3
pub type MoveRun = (usize, usize, bool);

// each run of words that clap reads as moves in matches, read from words, put
// in runs: its words' positions in words (from where clap puts each value of
// the command words name, counted from 1 after its innermost subcommand's
// name), as where it starts and ends, and whether its move takes the list's
// bonus or withdraw (where takes says the command takes a bonus)
pub fn move_runs(
    words: &[String],
    matches: &clap::ArgMatches,
    takes: bool,
    runs: &mut Vec<MoveRun>,
) {
    runs.clear();
    // the innermost subcommand's matches, and where its name is in words
    let (mut inner, mut named) = (matches, None::<usize>);
    while let Some((name, sub)) = inner.subcommand() {
        let from = named.map_or(0, |at| at + 1);
        let Some(at) = (words[from..].iter()).position(|word| word == name) else {
            return;
        };
        (inner, named) = (sub, Some(from + at));
    }
    // play takes move N of the list itself (Session::play_listed), with its
    // bonus or withdraw as a line of its own after it
    let Some(named) = named.filter(|&at| words[at] != "play") else {
        return;
    };
    // clap counts its positions from 1 after the subcommand's name, a word
    // with a value joined by = counting twice (the flag, then its value, both
    // that word): the word a position is
    let word_at = |index: usize| {
        let mut position = 0;
        for (at, word) in words.iter().enumerate().skip(named + 1) {
            let counts = 1 + usize::from(word.starts_with("--") && word.contains('='));
            if index > position && index <= position + counts {
                return Some(at);
            }
            position += counts;
        }
        None
    };
    // the list's bonus or withdraw goes with a move where the command takes
    // one and the line gives neither
    let typed = |id: &str| {
        (inner.try_get_raw(id).is_ok())
            .then(|| inner.value_source(id))
            .flatten()
            .is_some_and(|source| source == clap::parser::ValueSource::CommandLine)
    };
    let held_ok = takes
        && !["bonus", "withdraw", "withdraw_twin"]
            .into_iter()
            .any(typed);
    for &id in MOVES {
        let held = id == "play" && held_ok;
        let Ok(Some(indices)) = inner.try_get_raw(id).map(|_| inner.indices_of(id)) else {
            continue;
        };
        for at in indices.filter_map(word_at) {
            match runs.last_mut() {
                Some((_, end, was)) if *end == at && *was == held => *end = at + 1,
                _ => runs.push((at, at + 1, held)),
            }
        }
    }
    runs.sort_unstable();
}

// a file or directory named, as clap reads it: one from ~ or ~user found in
// that home directory, its bytes kept as they are
fn path() -> impl clap::builder::TypedValueParser<Value = std::path::PathBuf> {
    let names = clap::builder::OsStringValueParser::new();
    clap::builder::TypedValueParser::map(names, |name| {
        super::home_path(&name).unwrap_or_else(|| name.into())
    })
}

#[cfg(test)]
mod tests {
    use super::{Refused, clock_millis, long_form, parse, parse_with_runs};

    // a clock's time is seconds, or summed pieces of a number and a unit
    #[test]
    fn a_clock_time_reads_seconds_and_units() {
        assert_eq!(clock_millis("90"), Ok(90000));
        assert_eq!(clock_millis("90s"), Ok(90000));
        assert_eq!(clock_millis("10m"), Ok(600000));
        assert_eq!(clock_millis("2h"), Ok(7200000));
        assert_eq!(clock_millis("5d"), Ok(432000000));
        assert_eq!(clock_millis("2d12h"), Ok(216000000));
        assert_eq!(clock_millis("1h30m5s"), Ok(5405000));
        assert_eq!(clock_millis("1500ms"), Ok(1500));
        assert_eq!(clock_millis("1s500ms"), Ok(1500));
        assert_eq!(clock_millis("2m30s250ms"), Ok(150250));
        assert_eq!(clock_millis("1.5s"), Ok(1500));
        assert_eq!(clock_millis("0.25s"), Ok(250));
        assert_eq!(clock_millis("1m0.001s"), Ok(60001));
        let (big_bare, big_days) = (format!("{}0", u64::MAX), format!("{}d", u64::MAX));
        for bad in [
            "", "5m3", "m", "5x", "1h 5", "-5", "1.5", "1.5m", "1.5ms", "0.0005s", "1.s", ".5s",
            &big_bare, &big_days,
        ] {
            assert!(clock_millis(bad).is_err(), "{bad}");
        }
    }

    // a line's words, its short form written out
    fn written(line: &str) -> Vec<String> {
        let words = line.split(' ').map(String::from).collect::<Vec<_>>();
        let mut long = crate::shell_session::LineWords::empty();
        match long_form(&words, &mut long) {
            true => long.words().to_vec(),
            false => words,
        }
    }

    // whether a line is read as a command, or the error or help clap gives
    pub fn read(commands: &mut clap::Command, line: &str) -> Result<(), String> {
        match parse(commands, &written(line)) {
            Ok(_) => Ok(()),
            Err(Refused::Help(text) | Refused::Error(text)) => Err(text),
        }
    }

    // a command is read into its values: its short form written out, and a
    // value its own parser reads, as end for goto or off for kibitz
    #[test]
    fn a_command_is_read_into_its_values() {
        let commands = &mut super::shell_commands::<crate::game_kind::Words>();
        assert_eq!(written("+5"), written("bonus 5"));
        assert_eq!(written("r 2 AB"), written("rack 2 AB"));
        assert_eq!(written("l"), written("list"));
        assert_eq!(written(". a.txt"), written("source a.txt"));
        assert_eq!(written("< 3"), written("back 3"));
        assert!(matches!(super::upto("end"), Ok(super::Upto::End)));
        assert_eq!(written("g 4"), written("goto 4"));
        assert!(matches!(super::upto("4"), Ok(super::Upto::Move(4))));
        assert!(matches!(super::kibitz("off"), Ok(super::Kibitz::Off)));
        assert!(matches!(super::killed("done"), Ok(super::Killed::Done)));
        assert!(matches!(super::killed("2"), Ok(super::Killed::Job(2))));
        assert!(read(commands, "player 1 bot simmer --plies 3").is_ok());
    }

    // a file or directory named from ~ is found in the home directory, as clap
    // reads it; another name is as typed
    #[test]
    fn a_path_from_home_is_found_there() {
        let commands = &mut super::shell_commands::<crate::game_kind::Words>();
        let home = std::env::home_dir().unwrap();
        let mut path = |line: &str| {
            let words = line.split(' ').map(String::from).collect::<Vec<_>>();
            match parse(commands, &words) {
                Ok(super::Command::Setup(super::SetupCommand::Kwg { file })) => file,
                _ => panic!("not kwg: {line}"),
            }
        };
        assert_eq!(path("kwg ~"), home);
        assert_eq!(path("kwg ~/a.kwg"), home.join("a.kwg"));
        assert_eq!(path("kwg a~"), std::path::Path::new("a~"));
    }

    // a line that is no command's form is refused with clap's error, the usage
    // the rows of help give the command
    #[test]
    fn a_line_of_no_form_is_refused_with_its_usage() {
        let commands = &mut super::shell_commands::<crate::game_kind::Words>();
        let refused = read(commands, "goto").unwrap_err();
        assert!(
            refused.ends_with("Usage: goto N\n       goto end"),
            "{refused}"
        );
        let refused = read(commands, "lsit").unwrap_err();
        assert!(
            refused.starts_with("unrecognized subcommand 'lsit'"),
            "{refused}"
        );
        for line in ["goto x", "kibitz on"] {
            assert!(read(commands, line).is_err(), "{line}");
        }
    }

    // gl, glw, glx, glu, and gs are gcg load and gcg save written short
    #[test]
    fn gcg_has_short_forms() {
        let commands = &mut super::shell_commands::<crate::game_kind::Words>();
        for (short, long) in [
            ("gl a.gcg", "gcg load a.gcg"),
            ("glw RSwBsyCj", "gcg load --woogles RSwBsyCj"),
            ("glx 19009", "gcg load --xt 19009"),
            ("glu http://a/b.gcg", "gcg load --url http://a/b.gcg"),
            ("gs", "gcg save"),
            ("gs a.gcg", "gcg save a.gcg"),
            ("gs a.gcg -s", "gcg save a.gcg -s"),
        ] {
            assert_eq!(written(short), written(long), "{short}");
            assert!(read(commands, short).is_ok(), "{short}");
        }
    }

    // the runs of words naming moves, read from the one parse the command is
    // run from: a move number spaced from its flag or joined to it by =, each
    // counted from the innermost subcommand's name (sim add's move the third
    // word); a bonus or withdraw goes with a sim's or an endgame's move, not
    // with a flag's that steers, nor where the line gives its own
    #[test]
    fn move_runs_find_moves_spaced_or_joined() {
        let commands = &mut super::shell_commands::<crate::game_kind::Words>();
        let mut runs = |line: &str| {
            let words = line.split(' ').map(String::from).collect::<Vec<_>>();
            let mut runs = Vec::new();
            parse_with_runs(commands, &words, &mut runs)
                .ok()
                .map(|_| runs)
        };
        assert_eq!(runs("endgame --only 3"), Some(vec![(2, 3, false)]));
        assert_eq!(runs("endgame --only=3"), Some(vec![(1, 2, false)]));
        assert_eq!(runs("endgame --only 3 4"), Some(vec![(2, 4, false)]));
        assert_eq!(runs("sim add 3"), Some(vec![(2, 3, true)]));
        assert_eq!(runs("sim add 3 --bonus 5"), Some(vec![(2, 3, false)]));
        assert_eq!(runs("sim add 3 --withdraw"), Some(vec![(2, 3, false)]));
        assert_eq!(runs("endgame 3"), Some(vec![(1, 2, true)]));
        assert_eq!(runs("threats 3 --count 1"), Some(vec![(1, 2, false)]));
        assert_eq!(runs("board"), Some(vec![]));
    }
}
