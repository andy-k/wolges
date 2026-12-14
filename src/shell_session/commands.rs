// Copyright (C) 2020-2026 Andy Kurnia.

// the shell's commands as clap reads them: each line's words (split as sh
// splits them, its short forms written out first) are one command's argv, read
// here once into the command and its values, which its handler takes as they
// are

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

// the words a command takes from where it starts to the end of its line, as
// typed, a word starting with - among them
#[derive(Clone, clap::Args)]
pub(crate) struct Rest {
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub(crate) words: Vec<String>,
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Command {
    Kwg {
        file: String,
    },
    Klv {
        file: String,
        racks: Option<String>,
    },
    // preset's words are read by its own flags, as the programs read them
    Preset(Rest),
    Position(Rest),
    New {
        #[arg(long)]
        same: bool,
        seed: Option<u64>,
    },
    Challenges {
        #[command(subcommand)]
        rule: ChallengeRule,
    },
    Nonstandard {
        on: OnOff,
    },
    Player {
        n: usize,
        #[command(subcommand)]
        kind: SeatKind,
    },
    Nick {
        #[arg(long)]
        default: bool,
        n: usize,
        #[arg(required_unless_present = "nick")]
        name: Option<String>,
        #[arg(long, value_name = "NICK")]
        nick: Option<String>,
    },
    Rotate,
    // the player's number, if given, comes before the tiles
    #[command(allow_missing_positional = true)]
    Rack {
        n: Option<usize>,
        tiles: String,
    },
    Play {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        play: Vec<String>,
    },
    // bot's words are read by its own flags, as player N bot reads them
    Bot(Rest),
    Challenge {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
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
        n: Upto,
    },
    Undo,
    Lines,
    Line {
        k: usize,
    },
    Board,
    List {
        #[arg(short = 's', long)]
        sheet: bool,
    },
    Show,
    Coordinates {
        which: Option<Coordinates>,
    },
    Gen {
        n: usize,
    },
    Kibitz {
        #[arg(value_parser = kibitz)]
        n: Kibitz,
    },
    Reply {
        n: usize,
        #[command(flatten)]
        told: Told,
    },
    Score {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        moves: Vec<String>,
    },
    Check {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        words: Vec<String>,
    },
    Value {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        tiles: Vec<String>,
    },
    Hooks {
        #[arg(long)]
        grid: bool,
    },
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Threats(Threats),
    Review {
        #[arg(long, value_name = "N")]
        sim: Option<u64>,
        #[arg(long, num_args = 0..=1, value_name = "SECONDS")]
        endgame: Option<Option<f64>>,
    },
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Prune {
        #[arg(required = true)]
        file: Option<String>,
        #[arg(long)]
        replace: bool,
        #[command(subcommand)]
        pays: Option<Pays>,
    },
    Sim(Rest),
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Infer {
        #[arg(required = true)]
        view: Option<View>,
        #[command(subcommand)]
        what: Option<Infer>,
    },
    Endgame(Rest),
    Pause,
    Progress {
        on: OnOff,
    },
    Ps,
    Fg {
        n: usize,
    },
    Bg,
    Kill {
        #[arg(value_parser = killed)]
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
    Memory {
        #[command(subcommand)]
        cap: Option<Memory>,
    },
    Evict {
        #[command(subcommand)]
        what: Evict,
    },
    Log,
    Save {
        file: Option<String>,
        #[arg(value_parser = ["replace"])]
        replace: Option<String>,
    },
    Source {
        file: String,
    },
    Gcg(Rest),
    Cgp {
        #[command(subcommand)]
        what: Cgp,
    },
    Help {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        words: Vec<String>,
    },
    Size,
    Pwd,
    Cd {
        dir: Option<String>,
    },
    Exit,
}

// what a command is told of the opponent's rack: the tiles known to be on it,
// the inference job whose inference they may hold by, and the leaves they may
// have kept, each with its weight
#[derive(Clone, PartialEq, clap::Args)]
pub(crate) struct Told {
    #[arg(long, value_name = "TILES")]
    pub(crate) known: Option<String>,
    #[arg(long, value_name = "N")]
    pub(crate) inferred: Option<usize>,
    #[arg(long, num_args = 2.., value_names = ["LEAVE", "WEIGHT"])]
    pub(crate) kept: Option<Vec<String>>,
}

impl Told {
    // the Told holding nothing
    pub(crate) fn empty() -> Self {
        Self {
            known: None,
            inferred: None,
            kept: None,
        }
    }
}

// a threats question: after the move given, if any, the plays to list, how
// they are shown, the tiles unseen if given, and what is told of the
// opponent's rack; or threats show, the last question listed again
#[derive(Clone, PartialEq, clap::Args)]
pub(crate) struct Threats {
    #[arg(num_args = 0..=2, value_name = "MOVE")]
    pub(crate) play: Vec<String>,
    #[arg(long, value_name = "N", required = true)]
    pub(crate) count: Option<usize>,
    #[command(flatten)]
    pub(crate) shown: Shown,
    #[arg(long, value_name = "TILES")]
    pub(crate) unseen: Option<String>,
    #[command(flatten)]
    pub(crate) told: Told,
    #[command(subcommand)]
    pub(crate) show: Option<ThreatsShow>,
}

// how a threats answer is shown: only the plays placing a tile on a square,
// each square some play reaches, and the board with each empty square's chance
// of any play there
#[derive(Clone, PartialEq, clap::Args)]
pub(crate) struct Shown {
    #[arg(long, value_name = "SQUARE")]
    pub(crate) square: Option<String>,
    #[arg(long)]
    pub(crate) squares: bool,
    #[arg(long)]
    pub(crate) grid: bool,
}

#[derive(Clone, PartialEq, clap::Subcommand)]
pub(crate) enum ThreatsShow {
    Show {
        #[arg(long, value_name = "N")]
        count: Option<usize>,
        #[command(flatten)]
        shown: Shown,
    },
}

// a setting turned on or off
#[derive(Clone, PartialEq, clap::ValueEnum)]
pub(crate) enum OnOff {
    On,
    Off,
}

// how a seat's moves are made
#[derive(Clone, clap::Subcommand)]
pub(crate) enum SeatKind {
    Human,
    Given,
    // the bot's words are read by its own flags, as bot reads them
    Bot(Rest),
}

// where goto goes: the end of a move, or the end of the game
#[derive(Clone)]
pub(crate) enum Upto {
    Move(usize),
    End,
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
pub(crate) enum Kibitz {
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
pub(crate) enum Killed {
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
pub(crate) enum Coordinates {
    Standard,
    Flipped,
}

// whose view the inference takes: the side to move's, or an annotator's
#[derive(Clone, clap::ValueEnum)]
pub(crate) enum View {
    Mover,
    Public,
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum ChallengeRule {
    Double,
    Triple,
    Single,
    Bonus {
        #[arg(allow_negative_numbers = true)]
        points: i32,
        per: Option<Per>,
    },
    Minus {
        #[arg(allow_negative_numbers = true)]
        points: i32,
        per: Option<Per>,
    },
}

// what a challenge's points are counted by
#[derive(Clone, PartialEq, clap::ValueEnum)]
pub(crate) enum Per {
    Word,
    Turn,
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Pays {
    Pays { uses: usize },
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Infer {
    Show {
        n: usize,
    },
    Export {
        file: String,
        #[arg(long)]
        replace: bool,
    },
    Import {
        file: String,
    },
    Fuzz {
        fuzz: f64,
    },
    Passes {
        on: OnOff,
    },
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Memory {
    Endgame { gb: f64 },
    Reserve { mb: usize },
    Sim { gb: f64 },
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Evict {
    Kwg { file: String },
    Klv { file: String, racks: Option<String> },
}

#[derive(Clone, clap::Subcommand)]
pub(crate) enum Cgp {
    Load {
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        cgp: Vec<String>,
    },
    Save {
        file: Option<String>,
    },
}

// why a line's words are no command: clap's own help asked for, to be shown as
// it is, or the error clap found, with the usage of the command as help lists
// it
pub(crate) enum Refused {
    Help(String),
    Error(String),
}

// a short form's words written out in full: +N is bonus N, and each short
// command its long one; none for a command typed in full
pub(crate) fn long_form(words: &[String]) -> Option<Vec<String>> {
    let first = words.first()?;
    if let Some(points) = first.strip_prefix('+') {
        let long = ["bonus", points].map(String::from).into_iter();
        return Some(long.chain(words[1..].iter().cloned()).collect());
    }
    let longer: &[&str] = match first.as_str() {
        "r" => &["rack"],
        "p" => &["play"],
        "k" => &["gen"],
        "b" => &["board"],
        "l" => &["list"],
        "z" => &["pause"],
        "kz" => &["kibitz"],
        "<" => &["back"],
        ">" => &["forward"],
        "g" => &["goto"],
        "adj" => &["adjust"],
        "." => &["source"],
        _ => return None,
    };
    let longer = longer.iter().map(|word| word.to_string());
    Some(longer.chain(words[1..].iter().cloned()).collect())
}

// the commands, each one's usage the rows of help naming it, built once for
// every line read
static COMMANDS: std::sync::LazyLock<std::sync::Mutex<clap::Command>> =
    std::sync::LazyLock::new(|| {
        let mut command = with_usages(
            Typed::command().override_usage("help [WORD]"),
            &mut Vec::new(),
        );
        command.build();
        std::sync::Mutex::new(command)
    });

// each subcommand of command (path its words), and theirs, given as usage the
// help rows whose words start with its path (but the short forms), a word of
// the form A|B naming A and B
fn with_usages(mut command: clap::Command, path: &mut Vec<String>) -> clap::Command {
    let names = (command.get_subcommands())
        .map(|sub| sub.get_name().to_string())
        .collect::<Vec<_>>();
    for name in names {
        path.push(name.clone());
        let rows = (super::COMMANDS.iter())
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
        let about = (rows.iter().map(|(form, what)| format!("{form}  {what}")))
            .collect::<Vec<_>>()
            .join("\n\n");
        command = command.mut_subcommand(&name, |sub| {
            // a command of no flags takes words starting with - as they are
            // (but -h or --help, clap's help, as its first word); one with
            // flags, numbers below 0
            let flagged = (sub.get_arguments())
                .any(|arg| arg.get_long().is_some() || arg.get_short().is_some());
            // preset and bot read their words with their own flags, --help
            // among them
            let own = OWN_FLAGS.contains(&path.join(" ").as_str());
            let sub = (with_usages(sub, path).disable_help_flag(own))
                .mut_args(|arg| match arg.is_positional() && !flagged {
                    true => arg.allow_hyphen_values(true),
                    false => arg,
                })
                .allow_negative_numbers(flagged);
            if usage.is_empty() {
                sub
            } else {
                sub.override_usage(usage).about(about)
            }
        });
        path.pop();
    }
    command
}

// the command words name, read as clap reads it
pub(crate) fn parse(words: &[String]) -> Result<Command, Refused> {
    let mut commands = COMMANDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    let own = (words.first()).is_some_and(|first| OWN_FLAGS.contains(&first.as_str()));
    if rest.len() < words.len() && !own {
        match rest.first().map(String::as_str) {
            Some("-h") => return Err(Refused::Help(at.render_help().to_string())),
            Some("--help") => return Err(Refused::Help(at.render_long_help().to_string())),
            _ => {}
        }
    }
    let read = (commands.try_get_matches_from_mut(words))
        .and_then(|matches| Typed::from_arg_matches(&matches));
    match read {
        Ok(typed) => Ok(typed.command),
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

// the commands whose words are read by their own flags
const OWN_FLAGS: &[&str] = &["preset", "bot", "player bot"];

#[cfg(test)]
mod tests {
    use super::{Refused, long_form, parse};

    // a line's words, its short form written out
    fn written(line: &str) -> Vec<String> {
        let words = line.split(' ').map(String::from).collect::<Vec<_>>();
        long_form(&words).unwrap_or(words)
    }

    // whether a line is read as a command, or the error or help clap gives
    pub(crate) fn read(line: &str) -> Result<(), String> {
        match parse(&written(line)) {
            Ok(_) => Ok(()),
            Err(Refused::Help(text) | Refused::Error(text)) => Err(text),
        }
    }

    // a command is read into its values, its short form written out
    #[test]
    fn a_command_is_read_into_its_values() {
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
    }

    // a line that is no command's form is refused with clap's error, the usage
    // the rows of help give the command
    #[test]
    fn a_line_of_no_form_is_refused_with_its_usage() {
        let refused = read("goto").unwrap_err();
        assert!(
            refused.ends_with("Usage: goto N\n       goto end"),
            "{refused}"
        );
        let refused = read("lsit").unwrap_err();
        assert!(
            refused.starts_with("unrecognized subcommand 'lsit'"),
            "{refused}"
        );
        for line in ["goto x", "kibitz on"] {
            assert!(read(line).is_err(), "{line}");
        }
    }

    // reply takes its options as flags, in any order
    #[test]
    fn threats_and_reply_take_flags() {
        let typed = "reply 3 --kept A -1 --inferred 2 --known E";
        assert!(read(typed).is_ok());
    }

    // l -s, list written short, takes its switch
    #[test]
    fn list_and_hooks_take_their_switches() {
        assert_eq!(written("l -s"), written("list -s"));
    }
}
