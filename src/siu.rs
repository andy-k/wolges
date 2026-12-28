// Copyright (C) 2020-2026 Andy Kurnia.

// an engine for a front end that speaks SIU: lines in, lines out

use super::{
    alphabet, cgp, display, endgame, equity, error, game_config, game_state, infer, inferred, klv,
    kwg, move_filter, move_picker, movegen, opponent, parallelism, play_scorer, sim, simmer, stats,
    streams, win_pct,
};
use super::{
    game_kind::{Arms, GameKind, ScorerOf, Words},
    movegen::Moves as _,
    play_scorer::Scores as _,
};
use rand::SeedableRng as _;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Duration;

type Sim<M, const LEAN: bool> = sim::Sim<'static, kwg::Node24, kwg::Node24, M, LEAN>;
type Solver<M, const LEAN: bool> =
    endgame::EndgameSolver<'static, kwg::Node24, kwg::Node24, LEAN, M>;
type Seed = streams::Seed<simmer::DefaultRng>;

// a file's bytes by its name, none where there is no such file
pub type Files<'f> = dyn FnMut(&str) -> error::Returns<Option<Vec<u8>>> + 'f;

// takes a line for the front end
pub type Say<'s> = dyn FnMut(&str) + 's;

// a protocol error: its code, then what went wrong
type Said<T> = Result<T, String>;

// what a caller does after a line
pub enum Next {
    Listen,
    Search, // step until the search is over
    Quit,
}

const REPORT_EVERY: Duration = Duration::from_secs(1);

const CHALLENGE_RULES: &[&str] = &["single", "double", "triple", "five_point", "ten_point"];

const RESULTS: &[&str] = &[
    "heatmap",
    "scores",
    "lanes",
    "followups",
    "tiles",
    "outcomes",
    "leave",
    "leaves",
    "leavetiles",
    "pegtiles",
];

fn said(code: &str) -> impl Fn(error::BoxAnyError) -> String + '_ {
    move |e| format!("{code} {e}")
}

fn is_raised(stop: &AtomicBool) -> bool {
    stop.load(SeqCst)
}

// a line heard while a search runs, on any thread
pub fn line_in_search(line: &str, stop: &AtomicBool, say: &mut Say<'_>) -> Next {
    match line.split_whitespace().next() {
        None => {}
        Some("stop") => stop.store(true, SeqCst),
        Some("isready") => say("readyok"),
        Some("quit") => {
            stop.store(true, SeqCst);
            return Next::Quit;
        }
        Some(_) => say("info string error busy"),
    }
    Next::Search
}

#[derive(Clone, PartialEq)]
enum Mode {
    Gen,
    Sim,
    Infer,
    Endgame,
    Peg,
    Auto,
}

impl Mode {
    const ALL: [Self; 6] = [
        Self::Gen,
        Self::Sim,
        Self::Infer,
        Self::Endgame,
        Self::Peg,
        Self::Auto,
    ];

    fn name(&self) -> &'static str {
        match self {
            Self::Gen => "gen",
            Self::Sim => "sim",
            Self::Infer => "infer",
            Self::Endgame => "endgame",
            Self::Peg => "peg",
            Self::Auto => "auto",
        }
    }
}

struct Go {
    mode: Mode,
    only: Vec<String>,
    also: Vec<String>,
    depth: Option<usize>,
    iterations: Option<u64>,
    candidates: Option<usize>,
    top: Option<usize>,
    movetime: Option<u64>,
    seed: Option<Seed>,
    threads: Option<usize>,
    stopcondition: Option<f64>,
    firstwin: bool,
    useinference: bool,
}

impl Go {
    fn read(words: &[&str]) -> Said<Self> {
        const PARAMETERS: &[&str] = &[
            "only",
            "also",
            "depth",
            "iterations",
            "candidates",
            "top",
            "movetime",
            "seed",
            "threads",
            "stopcondition",
            "firstwin",
            "useinference",
        ];
        let named = (words.first())
            .and_then(|word| Mode::ALL.into_iter().find(|mode| mode.name() == *word));
        let mut words = &words[usize::from(named.is_some())..];
        let mut go = Self {
            mode: named.unwrap_or(Mode::Auto),
            only: Vec::new(),
            also: Vec::new(),
            depth: None,
            iterations: None,
            candidates: None,
            top: None,
            movetime: None,
            seed: None,
            threads: None,
            stopcondition: None,
            firstwin: false,
            useinference: false,
        };
        while let Some((&word, rest)) = words.split_first() {
            words = rest;
            match word {
                "only" | "also" => {
                    let n = (words.iter())
                        .position(|word| PARAMETERS.contains(word))
                        .unwrap_or(words.len());
                    let moves = words[..n].iter().map(|word| word.to_string());
                    match word {
                        "only" => go.only.extend(moves),
                        _ => go.also.extend(moves),
                    }
                    words = &words[n..];
                    continue;
                }
                "firstwin" => {
                    go.firstwin = true;
                    continue;
                }
                "useinference" => {
                    go.useinference = true;
                    continue;
                }
                _ if !PARAMETERS.contains(&word) => return Err(format!("bad-go {word}")),
                _ => {}
            }
            let Some((value, rest)) = words.split_first() else {
                return Err(format!("bad-go {word}"));
            };
            words = rest;
            fn read<T: std::str::FromStr>(word: &str, value: &str) -> Said<Option<T>> {
                (value.parse().map(Some)).map_err(|_| format!("bad-go {word} {value}"))
            }
            match word {
                "depth" => go.depth = read(word, value)?,
                "iterations" => go.iterations = read(word, value)?,
                "candidates" => go.candidates = read(word, value)?,
                "top" => go.top = read(word, value)?,
                "movetime" => go.movetime = read(word, value)?,
                "seed" => go.seed = read(word, value)?,
                "threads" => go.threads = read(word, value)?,
                _ => {
                    let percent = read::<f64>(word, value)?;
                    if !percent.is_some_and(|percent| (0.0..=100.0).contains(&percent)) {
                        return Err(format!("bad-go {word} {value}"));
                    }
                    go.stopcondition = percent;
                }
            }
        }
        Ok(go)
    }

    // the parameters given that this mode does not honor
    fn ignored(&self, mode: &Mode) -> impl Iterator<Item = &'static str> {
        let is = |modes: &[Mode]| modes.contains(mode);
        let sim = is(&[Mode::Sim]);
        let infer = is(&[Mode::Infer]);
        [
            ("only", !self.only.is_empty() && infer),
            ("also", !self.also.is_empty() && infer),
            (
                "depth",
                self.depth.is_some() && is(&[Mode::Gen, Mode::Infer]),
            ),
            ("iterations", self.iterations.is_some() && !sim),
            ("candidates", self.candidates.is_some() && !sim),
            ("stopcondition", self.stopcondition.is_some() && !sim),
            ("firstwin", self.firstwin && !is(&[Mode::Endgame])),
            ("useinference", self.useinference && !sim),
            (
                "seed",
                self.seed.is_some() && !is(&[Mode::Sim, Mode::Infer]),
            ),
        ]
        .into_iter()
        .filter_map(|(name, ignored)| ignored.then_some(name))
    }
}

// the names of a word graph's files, and of leaves'
const WORDS: &[&str] = &["kwg", "kbwg"];
const LEAVES: &[&str] = &["klv2", "klv"];

// leaves, and the name they were asked by
type Leaves = (String, Arc<klv::Klv<kwg::Node24>>);

fn no_leaves() -> Said<Leaves> {
    let klv = klv::Klv::empty().map_err(said("data-not-found"))?;
    Ok(("none".to_string(), Arc::new(klv)))
}

// the lexica of a kind of game before any is read: one of no words, for one
// that takes none
fn no_graph<K: GameKind, const LEAN: bool>(
    game_config: &game_config::GameConfig,
) -> error::Returns<Vec<Lexicon<K::Moves, LEAN>>>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    if K::TAKES_GRAPH {
        return Ok(Vec::new());
    }
    let none = Arc::new(kwg::Kwg::from_bytes_alloc(kwg::EMPTY_KBWG_BYTES)?);
    Ok(vec![Lexicon::of(game_config, String::new(), &none)?])
}

fn stem(path: &str) -> Option<&str> {
    std::path::Path::new(path).file_stem()?.to_str()
}

// a word graph read, and what is made of it once
struct Lexicon<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    path: String,
    vocab: movegen::Vocab<kwg::Node24>,
    walk: movegen::Vocab<kwg::Node24>, // vocab without its tables
    run_letters: kwg::RunBits,
    solver: Option<Box<Solver<M, LEAN>>>,
}

impl<M: movegen::Moves, const LEAN: bool> Lexicon<M, LEAN>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    fn of(
        game_config: &game_config::GameConfig,
        path: String,
        kwg: &Arc<kwg::Kwg<kwg::Node24>>,
    ) -> error::Returns<Self> {
        let vocab = movegen::Vocab::new(game_config, kwg, movegen::Tables::Anagrams)?;
        Ok(Self {
            path,
            walk: vocab.without_tables(),
            vocab,
            run_letters: kwg.run_bits_if(|_| true),
            solver: None,
        })
    }

    fn name(&self) -> Said<&str> {
        stem(&self.path).ok_or_else(|| "data-not-found lexicon".to_string())
    }
}

// a move that led to the position
struct Made {
    player: usize,
    board: Vec<u8>,      // before it
    racks: Vec<Vec<u8>>, // what was known of each rack before it
    play: movegen::Play,
    hidden: bool, // an exchange of unknown tiles
    withdrawn: bool,
}

// the racks of state hold only the tiles known to be on them, its bag every
// other tile unseen
struct Position {
    state: game_state::GameState,
    whole: Vec<bool>, // whether a player's rack is known to hold no other tile
    made: Vec<Made>,
    over: bool,
    seed: Seed,
}

impl Position {
    fn mover(&self) -> usize {
        usize::from(self.state.turn)
    }

    // the tiles the players but this one lack of full racks
    fn others_lack(&self, player: usize, rack_size: usize) -> usize {
        (self.state.players.iter().enumerate())
            .filter(|&(other, _)| other != player)
            .map(|(_, other)| rack_size.saturating_sub(other.rack.len()))
            .sum()
    }

    // the known tiles of a rack set anew, from the tiles unseen
    fn set_rack(&mut self, player: usize, tiles: &[u8], rack_size: usize) -> error::Returns<()> {
        if tiles.len() > rack_size {
            return Err(format!("a rack holds at most {rack_size}").into());
        }
        let state = &mut self.state;
        let was = std::mem::take(&mut state.players[player].rack);
        state.bag.return_tiles(&was);
        for &tile in tiles {
            (state.bag.remove_tile(tile)).ok_or("those tiles are not all unseen")?;
            state.players[player].rack.push(tile);
        }
        Ok(())
    }

    // a rack told whole, as a front end tells one
    fn tell_rack(&mut self, player: usize, tiles: &[u8], rack_size: usize) -> error::Returns<()> {
        self.set_rack(player, tiles, rack_size)?;
        self.whole[player] =
            tiles.len() == rack_size || self.state.bag.len() <= self.others_lack(player, rack_size);
        Ok(())
    }

    // the state a play is checked on: its bag as many tiles as are in no rack
    fn checked_on(&self, rack_size: usize) -> game_state::GameState {
        let mut state = self.state.clone();
        for _ in 0..self.others_lack(self.mover(), rack_size) {
            state.bag.pop();
        }
        state
    }

    // the side to move's play made, checked already, and its points
    fn make<S: play_scorer::Scores>(
        &mut self,
        game_config: &game_config::GameConfig,
        (play, hidden, withdrawn): (movegen::Play, bool, bool),
        points: equity::Equity,
    ) -> error::Returns<()> {
        let mover = self.mover();
        let rack_size = usize::from(game_config.rack_size());
        let racks = self.state.players.iter().map(|player| player.rack.clone());
        self.made.push(Made {
            player: mover,
            board: self.state.board_tiles.to_vec(),
            racks: racks.collect(),
            play,
            hidden,
            withdrawn,
        });
        let play = &self.made[self.made.len() - 1].play;
        let state = &mut self.state;
        let mut placed = false;
        if withdrawn {
            state.challenged_off(game_config);
        } else {
            let used = match play {
                movegen::Play::Exchange { tiles } => tiles.len(),
                movegen::Play::Place { word, .. } => {
                    placed = true;
                    word.iter().filter(|&&tile| tile != 0).count()
                }
            };
            let left = state.players[mover].rack.len() - used;
            // only the order of the bag is drawn
            state.play_of::<S, _>(game_config, &mut simmer::DefaultRng::seed_from_u64(0), play)?;
            let drawn = state.players[mover].rack.split_off(left);
            state.bag.return_tiles(&drawn);
        }
        let score = &mut state.players[mover].score;
        *score = score.checked_add(points).ok_or("score overflow")?;
        if !withdrawn && !matches!(play, movegen::Play::Exchange { tiles } if tiles.is_empty()) {
            let none_drawn = self.state.bag.len() <= self.others_lack(mover, rack_size);
            self.whole[mover] &= placed && none_drawn;
        }
        let out = self.whole[mover] && placed && self.state.players[mover].rack.is_empty();
        self.over = out || self.state.scoreless_turns_ended(game_config);
        self.state.next_turn()
    }
}

// a candidate of a sim as it is said: each mean with its standard error, and
// each ply's mean score, its deviation, its share of whole racks, and rollouts
struct SimRow {
    joined: usize,
    objective: f64,
    play: movegen::Play,
    win: (f64, f64),
    equity: (f64, f64),
    iterations: f64,
    deals: Option<usize>, // every one there is, if valued over them all
    pruned: bool,
    pinned: bool,
    plies: Vec<(f64, f64, f64, f64)>, // those a rollout reached
}

struct SimSearch {
    iterations: u64,
    top: usize,
    only: Vec<movegen::Play>,
    doubt: Option<f64>, // the chance to stop at another than the best
    said_at: Duration,
}

struct EndgameSearch<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    solver: Box<Solver<M, LEAN>>,
    state: game_state::GameState,
    only: Option<endgame::RootMoves>,
    top: usize,
    also: Vec<(movegen::Play, Option<endgame::RootMoves>)>,
    also_at: usize,                      // the next of also to search
    left: Option<endgame::RootSteering>, // the moves not in lines
    depth: Option<usize>,
    win: Option<equity::Equity>, // the spread that wins, to stop at one
    nodes: u64,
    stage: Ranking,
    lines: Vec<Line>, // at the depth under way: the best ones, then also's
    last: Vec<Line>,  // at the depth before, all of them
}

// what is searched: every move to rank at the first depth, the best alone to
// its end, or the rest
#[derive(PartialEq)]
enum Ranking {
    First,
    Best,
    Rest,
}

// a move of an endgame valued, with the line it leads to
#[derive(Clone)]
struct Line {
    play: movegen::Play,
    depth: i8,
    value: Option<equity::Equity>,
    exact: bool,
    text: String, // all of its info line but its kind and rank
}

struct PegSearch<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    solver: Box<Solver<M, LEAN>>,
    progress: Box<endgame::PegBagProgress<LEAN>>,
    board: Vec<u8>,
    top: usize,
    also: Vec<movegen::Play>,
    depth: Option<usize>,
    deep: bool, // whether it is that deep
    only: Vec<movegen::Play>,
}

// an inference of the last mover's rack, a move of theirs at a time
struct Inferring {
    at: usize,
    partway: infer::Partway,
    leaves: infer::PackedLeaves,
    carried: infer::Carried,
    next: infer::Carried,
    put_back: Vec<u8>, // the tiles the other player exchanged since that move
    known: bool,       // whether those tiles are known
}

enum Search<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    Asked(Box<Go>),
    Infer(Box<(Go, Inferring)>), // go's mode infer or sim
    Sim(SimSearch),
    Endgame(Box<EndgameSearch<M, LEAN>>),
    Peg(Box<PegSearch<M, LEAN>>),
}

impl<M: movegen::Moves, const LEAN: bool> Search<M, LEAN>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    // how far a pre-endgame is
    fn place(&self) -> Option<(i8, usize)> {
        match self {
            Self::Peg(search) => Some(search.progress.place()),
            Self::Asked(_) | Self::Infer(_) | Self::Sim(_) | Self::Endgame(_) => None,
        }
    }
}

// what the last search left for result
enum Last<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    None,
    Infer,
    Sim,
    Peg(Box<PegSearch<M, LEAN>>),
}

// a search under way, since when on the clock, till when, and its threads
struct Running<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    search: Search<M, LEAN>,
    stuck: u32, // the steps in a row that got it no further
    t0: Duration,
    deadline: Option<Duration>,
    threads: usize,
}

enum Stepped<M: movegen::Moves, const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    Going(Search<M, LEAN>),
    Done(Option<String>), // the best move
}

pub struct Engine<K: GameKind = Words, const LEAN: bool = false>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    given: Arc<game_config::GameConfig>, // the program's, before any ld
    ld: Option<String>,                  // the tiles in use, if not given's
    game_config: Arc<game_config::GameConfig>,
    written: Arc<alphabet::Alphabet>, // its tiles, as a line has them
    memory: Option<endgame::MemoryLimit>,
    clock: endgame::Clock,
    stop: Arc<AtomicBool>,
    data_path: Vec<String>,
    lexica: Vec<Lexicon<K::Moves, LEAN>>,
    lexicon: Option<usize>, // the one in use
    asked_lexicon: Option<String>,
    asked_leaves: Option<String>,
    klv: Leaves,
    win_pct: Option<(String, Arc<win_pct::WinPctTable>)>,
    challenge_rule: &'static str,
    threads: usize,
    move_generator: K::Moves,
    play_scorer: ScorerOf<K>,
    infer_tables: Option<infer::InferTables>,
    sim: Option<Box<Sim<K::Moves, LEAN>>>,
    sim_of: Option<usize>, // the threads sim was made for, none if it is stale
    read: Option<(usize, inferred::Inferred)>, // the player inferred, and what
    last: Last<K::Moves, LEAN>,
    rows: Vec<SimRow>,
    position: Option<Position>,
    running: Option<Running<K::Moves, LEAN>>,
}

impl<K: GameKind, const LEAN: bool> Engine<K, LEAN>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    // the search under way ends soon after stop is raised
    pub fn new(
        game_config: Arc<game_config::GameConfig>,
        memory: Option<endgame::MemoryLimit>,
        clock: endgame::Clock,
        stop: Arc<AtomicBool>,
    ) -> error::Returns<Self> {
        Ok(Self {
            memory,
            clock,
            stop,
            data_path: Vec::new(),
            lexica: no_graph::<K, LEAN>(&game_config)?,
            lexicon: (!K::TAKES_GRAPH).then_some(0),
            asked_lexicon: None,
            asked_leaves: None,
            klv: ("none".to_string(), Arc::new(klv::Klv::empty()?)),
            win_pct: None,
            challenge_rule: "five_point",
            threads: parallelism::available(),
            move_generator: K::Moves::new_in(&game_config),
            play_scorer: ScorerOf::<K>::new(),
            infer_tables: None,
            sim: None,
            sim_of: None,
            read: None,
            last: Last::None,
            rows: Vec::new(),
            position: None,
            running: None,
            given: Arc::clone(&game_config),
            ld: None,
            written: Arc::new(game_config.alphabet().bracketed()),
            game_config,
        })
    }

    pub fn line(&mut self, line: &str, files: &mut Files<'_>, say: &mut Say<'_>) -> Next {
        if self.running.is_some() {
            return line_in_search(line, &self.stop, say);
        }
        let words = line.split_whitespace().collect::<Vec<_>>();
        let Some((&command, args)) = words.split_first() else {
            return Next::Listen;
        };
        let done = match command {
            "siu" => {
                self.handshake(say);
                Ok(())
            }
            "isready" => {
                say("readyok");
                Ok(())
            }
            "siunewgame" => {
                self.forget();
                Ok(())
            }
            "stop" => Ok(()),
            "quit" => return Next::Quit,
            "setoption" => self.set_option(args, files),
            "position" => self.set_position(args, files, say),
            "go" => match self.go(args) {
                Ok(()) => return Next::Search,
                Err(e) => Err(e),
            },
            "result" => {
                if let Err(e) = self.result(args, say) {
                    say(&error_line(&e));
                }
                say("resultok");
                Ok(())
            }
            command => Err(format!("unknown-command {command}")),
        };
        if let Err(e) = done {
            say(&error_line(&e));
        }
        Next::Listen
    }

    fn handshake(&self, say: &mut Say<'_>) {
        say(&format!(
            "id name {} {}",
            K::PROGRAM,
            K::VERSION.replace(' ', "-")
        ));
        say(concat!("id author ", env!("CARGO_PKG_AUTHORS")));
        say("id protocol siu 0.3");
        say("capability gen sim infer endgame peg auto stream stop seed top");
        say(&format!("results {}", RESULTS.join(" ")));
        say("option name DataPath type string");
        if K::TAKES_GRAPH {
            say("option name Lexicon type string");
        }
        say("option name Leaves type string");
        say(&format!(
            "option name WinPctTable type string default {}",
            K::PROGRAM
        ));
        let mut rules = format!(
            "option name ChallengeRule type combo default {}",
            self.challenge_rule
        );
        for rule in CHALLENGE_RULES {
            rules.push_str(" var ");
            rules.push_str(rule);
        }
        say(&rules);
        let threads = parallelism::available();
        say(&format!(
            "option name Threads type spin default {threads} min 1 max {threads}"
        ));
        say("siuok");
    }

    fn set_option(&mut self, args: &[&str], files: &mut Files<'_>) -> Said<()> {
        let at = (args.iter()).position(|word| word.eq_ignore_ascii_case("value"));
        let (name, value) = match at {
            Some(at) => (&args[..at], args[at + 1..].join(" ")),
            None => (args, String::new()),
        };
        let name = match name.split_first() {
            Some((word, name)) if word.eq_ignore_ascii_case("name") => {
                name.join(" ").to_ascii_lowercase()
            }
            _ => return Err("bad-option setoption name NAME [value VALUE]".to_string()),
        };
        match name.as_str() {
            "datapath" => {
                self.data_path = (value.split(';'))
                    .filter(|dir| !dir.is_empty())
                    .map(String::from)
                    .collect();
            }
            "lexicon" if K::TAKES_GRAPH && value.is_empty() => self.asked_lexicon = None,
            "lexicon" if K::TAKES_GRAPH => {
                let read = self.read_lexicon(&value, files);
                // it may be for tiles an ld has yet to name
                if read.is_ok() || self.read_file(&value, WORDS, files).is_ok() {
                    self.asked_lexicon = Some(value);
                }
                self.use_lexicon(read?);
            }
            "leaves" => {
                self.klv = match value.as_str() {
                    "" | "-" | "none" => {
                        self.asked_leaves = None;
                        no_leaves()?
                    }
                    _ => {
                        let read = self.read_leaves(&value, files);
                        if read.is_ok() || self.read_file(&value, LEAVES, files).is_ok() {
                            self.asked_leaves = Some(value);
                        }
                        read?
                    }
                };
                self.infer_tables = None;
                self.sim_of = None;
            }
            "winpcttable" => {
                self.win_pct = match value.as_str() {
                    name if name.is_empty() || name == K::PROGRAM => None,
                    _ => {
                        let (_, bytes) = self.read_file(&value, &["csv"], files)?;
                        let table = win_pct::WinPctTable::from_csv(&bytes[..])
                            .map_err(|e| format!("data-not-found {value} {e}"))?;
                        Some((value, Arc::new(table)))
                    }
                };
                self.sim_of = None;
            }
            "challengerule" => {
                self.challenge_rule = (CHALLENGE_RULES.iter())
                    .find(|rule| rule.eq_ignore_ascii_case(&value))
                    .ok_or_else(|| format!("bad-option ChallengeRule {value}"))?;
            }
            "threads" => {
                let threads = (value.parse::<usize>().ok())
                    .filter(|&threads| threads >= 1)
                    .ok_or_else(|| format!("bad-option Threads {value}"))?;
                self.threads = threads.min(parallelism::available());
            }
            _ => return Err(format!("bad-option {name}")),
        }
        Ok(())
    }

    // the names a data file may have, in the order they are tried
    fn paths<'a>(
        &'a self,
        name: &'a str,
        extensions: &'a [&'a str],
    ) -> impl Iterator<Item = String> + 'a {
        let below = self.data_path.iter().flat_map(move |dir| {
            (extensions.iter()).filter_map(move |extension| {
                (std::path::Path::new(dir).join(format!("{name}.{extension}")))
                    .into_os_string()
                    .into_string()
                    .ok()
            })
        });
        std::iter::once(name.to_string()).chain(below)
    }

    fn read_file(
        &self,
        name: &str,
        extensions: &[&str],
        files: &mut Files<'_>,
    ) -> Said<(String, Vec<u8>)> {
        for path in self.paths(name, extensions) {
            let read = files(&path).map_err(|e| format!("data-not-found {path} {e}"))?;
            if let Some(bytes) = read {
                return Ok((path, bytes));
            }
        }
        Err(format!("data-not-found {name}"))
    }

    fn held_lexicon(&self, name: &str) -> Option<usize> {
        (self.paths(name, WORDS))
            .find_map(|path| self.lexica.iter().position(|lexicon| lexicon.path == path))
    }

    // the place in lexica of the lexicon of this name, read unless it is held
    fn read_lexicon(&mut self, name: &str, files: &mut Files<'_>) -> Said<usize> {
        if let Some(at) = self.held_lexicon(name) {
            return Ok(at);
        }
        let (path, bytes) = self.read_file(name, WORDS, files)?;
        let made = (|| -> error::Returns<Lexicon<K::Moves, LEAN>> {
            let game_config = &self.game_config;
            let kwg = kwg::kbwg_from_bytes_alloc(bytes, path.ends_with(".kbwg"))?;
            let alphabet_len = game_config.alphabet().len();
            if !kwg.fits_alphabet(alphabet_len) {
                return Err(format!("tiles past these rules' {alphabet_len}").into());
            }
            let kwg = movegen::graph_for_rules(game_config, &Arc::new(kwg))?;
            Lexicon::of(game_config, path.clone(), &kwg)
        })();
        self.lexica
            .push(made.map_err(|e| format!("data-not-found {path} {e}"))?);
        Ok(self.lexica.len() - 1)
    }

    fn read_leaves(&self, name: &str, files: &mut Files<'_>) -> Said<Leaves> {
        let bad = |e| format!("data-not-found {name} {e}");
        let (_, bytes) = self.read_file(name, LEAVES, files)?;
        let klv = klv::kbwg_from_bytes_alloc(bytes).map_err(bad)?;
        self.game_config.check_klv(&klv).map_err(bad)?;
        Ok((name.to_string(), Arc::new(klv)))
    }

    // use the tiles ld names, or the program's own: an error if there are no
    // such tiles
    fn use_tiles(
        &mut self,
        ld: Option<&str>,
        files: &mut Files<'_>,
        say: &mut Say<'_>,
    ) -> Said<()> {
        let ld = ld.map(str::to_ascii_lowercase);
        let options = game_config::Options::<&str> {
            preset: game_config::Source::Name(""),
            tiles: ld.as_deref().map(game_config::Source::Name),
            board: None,
            keys: &[],
        };
        let given = &self.given;
        let made = match (&ld, K::TAKES_GRAPH) {
            (Some(ld), false) => Err(format!("{ld} is not these tiles").into()),
            _ => options.applied_to((**given).clone(), &|_| Err("no file".into())),
        };
        let (made, kept) = match made {
            Ok(made) if !made.alphabet().is_as(given.alphabet()) => ((ld, Arc::new(made)), Ok(())),
            Ok(_) => ((None, Arc::clone(given)), Ok(())),
            Err(e) => ((None, Arc::clone(given)), Err(e.to_string())),
        };
        let (ld, game_config) = made;
        if ld != self.ld {
            say(&match &ld {
                Some(ld) => format!(
                    "info string the tiles are now {ld}, as ld names them, the other rules as before"
                ),
                None => "info string the tiles are again the program's own".to_string(),
            });
            self.forget();
            self.move_generator = K::Moves::new_in(&game_config);
            self.play_scorer = ScorerOf::<K>::new();
            self.written = Arc::new(game_config.alphabet().bracketed());
            self.game_config = game_config;
            self.ld = ld;
            self.lexica = no_graph::<K, LEAN>(&self.game_config).map_err(said("bad-position"))?;
            self.lexicon = (!K::TAKES_GRAPH).then_some(0);
            self.infer_tables = None;
            (self.sim, self.sim_of) = (None, None);
            self.klv = no_leaves()?;
            if let Some(name) = self.asked_leaves.clone() {
                match self.read_leaves(&name, files) {
                    Ok(leaves) => self.klv = leaves,
                    Err(e) => say(&format!("info string no leaves: {e}")),
                }
            }
        }
        kept
    }

    fn use_lexicon(&mut self, at: usize) {
        if self.lexicon != Some(at) {
            self.lexicon = Some(at);
            self.move_generator.reset_for_another_kwg();
            self.sim_of = None;
        }
    }

    fn lexicon_name(&self) -> Said<&str> {
        match K::TAKES_GRAPH {
            true => self.lexicon()?.name(),
            false => Ok("none"),
        }
    }

    fn lexicon(&self) -> Said<&Lexicon<K::Moves, LEAN>> {
        (self.lexicon.map(|at| &self.lexica[at]))
            .ok_or_else(|| "data-not-found lexicon".to_string())
    }

    fn set_position(
        &mut self,
        args: &[&str],
        files: &mut Files<'_>,
        say: &mut Say<'_>,
    ) -> Said<()> {
        self.position = None;
        self.forget();
        let Some((&"cgp", rest)) = args.split_first() else {
            return Err("bad-position position cgp CGP [moves MOVE ...]".to_string());
        };
        let at = rest.iter().position(|word| *word == "moves");
        let (line, moves) = match at {
            Some(at) => (&rest[..at], &rest[at + 1..]),
            None => (rest, &[][..]),
        };
        let ops = line.get(4..).unwrap_or_default();
        let ops = cgp::read_ops(ops).map_err(said("bad-position"))?;
        let ld = (ops.iter()).find(|(name, _)| name == "ld");
        let ld = ld.and_then(|(_, named)| named.first());
        let tiles = self.use_tiles(ld.map(String::as_str), files, say);
        let not_ld = tiles.err().map(|e| format!("ld is not used: {e}"));
        if let Some(not_ld) = &not_ld {
            say(&format!("info string {not_ld}"));
        }
        let bad = |e| match &not_ld {
            Some(not_ld) => format!("bad-position {e} ({not_ld})"),
            None => format!("bad-position {e}"),
        };
        let game_config = &self.game_config.clone();
        let (alphabet, layout) = (game_config.alphabet(), game_config.board_layout());
        let read = cgp::Cgp::read(&line.join(" "), alphabet, layout).map_err(bad)?;
        let named = match read.op("lex") {
            Some([name, ..]) if K::TAKES_GRAPH => match self.read_lexicon(name, files) {
                Ok(at) => Some(at),
                Err(e) => {
                    say(&format!("info string {e}"));
                    None
                }
            },
            _ => None,
        };
        let asked = match self.asked_lexicon.clone() {
            Some(name) if named.is_some() => self.held_lexicon(&name),
            Some(name) => match self.read_lexicon(&name, files) {
                Ok(at) => Some(at),
                Err(e) => {
                    say(&format!("info string {e}"));
                    None
                }
            },
            None => None,
        };
        if let Some(at) = named.or(asked) {
            self.use_lexicon(at);
        }
        if named.is_some() && named != asked {
            let (words, leaves) = (self.lexicon()?.name()?, stem(&self.klv.0));
            if Some(words) != leaves {
                say(&format!(
                    "info string lex {words} changes the words alone, the leaves are {}",
                    self.klv.0
                ));
            }
        }
        let mut position = Self::read_position(game_config, &read).map_err(bad)?;
        self.say_differences(&read, say);
        match read.last_move(alphabet, layout.dim()) {
            None => {}
            Some(last) => {
                let made = last
                    .and_then(|(last, _)| self.last_made(&position, &last))
                    .map_err(|e| format!("info string the last move is left out: {e}"));
                match made {
                    Ok(made) => {
                        let state = &mut position.state;
                        match &made.play {
                            _ if made.withdrawn => {
                                state.pass_turns = u16::from(game_config.challenges_are_passes());
                            }
                            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                                state.pass_turns = 1;
                            }
                            movegen::Play::Exchange { .. } => {
                                state.players[made.player].num_exchanges = 1;
                            }
                            movegen::Play::Place { .. } => {}
                        }
                        position.made.push(made);
                    }
                    Err(e) => say(&e),
                }
            }
        }
        self.tell_racks(&mut position, &read).map_err(bad)?;
        position.over = position.state.scoreless_turns_ended(game_config);
        self.position = Some(position);
        for (at, &word) in moves.iter().enumerate() {
            let made = match word.strip_prefix("rack.") {
                Some(_) if at + 1 != moves.len() => Err("(a rack. comes last)".into()),
                Some(tiles) => self.move_rack(tiles),
                None => self.make_move(word),
            };
            if let Err(e) = made {
                self.position = None;
                return Err(format!("bad-move {word} {e}"));
            }
        }
        Ok(())
    }

    // the board, the scores, and the scoreless turns of a CGP line, the side
    // to move player 0, no rack told
    fn read_position(
        game_config: &game_config::GameConfig,
        read: &cgp::Cgp,
    ) -> error::Returns<Position> {
        let players = usize::from(game_config.num_players());
        if read.racks.len() != players {
            return Err(format!("the rules have {players} players").into());
        }
        let mut state = game_state::GameState::new(game_config);
        for (square, &tile) in state.board_tiles.iter_mut().zip(&read.board) {
            if tile != 0 {
                let off = ScorerOf::<K>::held_tile(tile);
                (state.bag.remove_tile(off))
                    .ok_or("the board holds more of a tile than the rules' set")?;
                *square = tile;
            }
        }
        for (player, &score) in state.players.iter_mut().zip(&read.scores) {
            player.score = (equity::Points::new(score).checked_scaled()).ok_or("score overflow")?;
        }
        state.zero_turns = read.zero_turns;
        Ok(Position {
            state,
            whole: vec![false; players],
            made: Vec::new(),
            over: false,
            seed: Seed::random()?,
        })
    }

    // what a CGP line says of the rules that is not these rules'
    fn say_differences(&self, read: &cgp::Cgp, say: &mut Say<'_>) {
        let rules = &self.game_config;
        for (name, what, ours) in [
            (
                "bb",
                "played bonus",
                i64::from(rules.num_played_bonus(rules.rack_size())),
            ),
            (
                "etl",
                "exchange tile limit",
                i64::from(rules.exchange_tile_limit()),
            ),
            ("mcnz", "zeros to end", i64::from(rules.num_zeros_to_end())),
        ] {
            if let Some([value, ..]) = read.op(name)
                && value.parse::<i64>().ok() != Some(ours)
            {
                say(&format!(
                    "info string the position's {what} is {value}, the rules' {ours}"
                ));
            }
        }
    }

    // a CGP line's last move, from the position after it
    fn last_made(&mut self, position: &Position, last: &cgp::Move) -> error::Returns<Made> {
        let game_config = &self.game_config.clone();
        let dim = game_config.board_layout().dim();
        let rack_size = usize::from(game_config.rack_size());
        let player = position.state.players.len() - 1;
        let mut before = Position {
            state: position.state.clone(),
            whole: position.whole.clone(),
            made: Vec::new(),
            over: false,
            seed: position.seed.clone(),
        };
        before.state.turn = u8::try_from(player)?;
        if let cgp::Move::Place(place) = last {
            place.take_off(dim, &mut before.state.board_tiles)?;
            for &(tile, _) in place.tiles.iter().filter(|(_, through)| !through) {
                let off = ScorerOf::<K>::held_tile(tile);
                before.state.bag.return_tile(off);
            }
        }
        let (play, hidden, withdrawn) = self.read_made(&mut before, last, rack_size)?;
        Ok(Made {
            player,
            board: before.state.board_tiles.to_vec(),
            racks: vec![Vec::new(); player + 1],
            play,
            hidden,
            withdrawn,
        })
    }

    fn tell_racks(&self, position: &mut Position, read: &cgp::Cgp) -> error::Returns<()> {
        let rack_size = usize::from(self.game_config.rack_size());
        for (player, rack) in read.racks.iter().enumerate().skip(1) {
            if read.op("oru").is_none() && !rack.is_empty() {
                position.set_rack(player, rack, rack_size)?;
            }
        }
        // the tiles of a play challenged off were seen
        if let Some(last) = position.made.last()
            && last.withdrawn
            && position.state.players[last.player].rack.is_empty()
        {
            let (player, mut tiles) = (last.player, Vec::new());
            inferred::placed_tiles_of::<ScorerOf<K>>(&last.play, &mut tiles);
            position.set_rack(player, &tiles, rack_size)?;
        }
        if !read.racks[0].is_empty() {
            position.tell_rack(0, &read.racks[0], rack_size)?;
        }
        Ok(())
    }

    fn rack_of(&self, tiles: &str) -> error::Returns<Vec<u8>> {
        let mut rack = Vec::new();
        let alphabet = self.game_config.alphabet();
        let reader = alphabet::AlphabetReader::new_for_racks(alphabet);
        match alphabet.reads_as_typed() {
            true => reader.set_word(tiles, &mut rack)?,
            false => reader.set_word(&tiles.to_uppercase(), &mut rack)?,
        }
        Ok(rack)
    }

    fn move_rack(&mut self, tiles: &str) -> error::Returns<()> {
        let rack = self.rack_of(tiles)?;
        let position = self.position.as_mut().ok_or("no-position")?;
        let mover = position.mover();
        position.tell_rack(mover, &rack, usize::from(self.game_config.rack_size()))
    }

    // a move of the side to move, whose rack is made to hold its tiles: the
    // play, scored, whether its tiles are unknown, and whether it was
    // challenged off
    fn read_made(
        &mut self,
        position: &mut Position,
        read: &cgp::Move,
        rack_size: usize,
    ) -> error::Returns<(movegen::Play, bool, bool)> {
        let mover = position.mover();
        let (play, hidden, withdrawn) = match read {
            cgp::Move::Hidden(n) => {
                position.set_rack(mover, &[], rack_size)?;
                let held = (position.state.bag.len())
                    .saturating_sub(position.others_lack(mover, rack_size));
                if !(1..=held.min(rack_size)).contains(n) {
                    return Err("an exchange of more tiles than could be".into());
                }
                let tiles = position.state.bag.as_slice()[..*n].to_vec();
                (
                    movegen::Play::Exchange {
                        tiles: tiles[..].into(),
                    },
                    true,
                    false,
                )
            }
            cgp::Move::Phony(_) => (self.play_of(position, read)?, false, true),
            _ => (self.play_of(position, read)?, false, false),
        };
        let mut rack = position.state.players[mover].rack.clone();
        let mut spare = rack.clone();
        let mut needed = Vec::new();
        match &play {
            movegen::Play::Exchange { tiles } => needed.extend_from_slice(tiles),
            movegen::Play::Place { .. } => {
                inferred::placed_tiles_of::<ScorerOf<K>>(&play, &mut needed)
            }
        }
        for tile in needed {
            match spare.iter().position(|&held| held == tile) {
                Some(at) => {
                    spare.swap_remove(at);
                }
                None => rack.push(tile),
            }
        }
        position.set_rack(mover, &rack, rack_size)?;
        Ok((self.checked(position, play)?, hidden, withdrawn))
    }

    // a move's play, unchecked
    fn play_of(&self, position: &Position, read: &cgp::Move) -> error::Returns<movegen::Play> {
        Ok(match read {
            cgp::Move::Place(place) | cgp::Move::Phony(place) => {
                let dim = self.game_config.board_layout().dim();
                if !place.fits(dim, &position.state.board_tiles) {
                    return Err(
                        "its tiles played through go in parentheses, the rest on empty squares"
                            .into(),
                    );
                }
                movegen::Play::Place {
                    down: place.down,
                    lane: place.lane,
                    idx: place.idx,
                    word: place.word()[..].into(),
                    score: equity::Equity::ZERO,
                }
            }
            cgp::Move::Exchange(tiles) => movegen::Play::Exchange {
                tiles: tiles[..].into(),
            },
            cgp::Move::Pass => movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            cgp::Move::Hidden(_) => return Err("not a move to analyze".into()),
        })
    }

    // a play checked against the board and the rack, whatever words it makes,
    // and scored
    fn checked(
        &mut self,
        position: &Position,
        play: movegen::Play,
    ) -> error::Returns<movegen::Play> {
        if position.over {
            return Err("the game is over".into());
        }
        let lexicon = &self.lexica[self.lexicon.ok_or("no lexicon")?];
        let snapshot = &movegen::BoardSnapshot::new(
            &position.state.board_tiles,
            &self.game_config,
            &lexicon.walk,
            &self.klv.1,
        );
        let state = position.checked_on(usize::from(self.game_config.rack_size()));
        let mut play = (self.play_scorer.validate_play(snapshot, &state, &play)?).unwrap_or(play);
        let made = self.play_scorer.compute_score(snapshot, &play);
        if let movegen::Play::Place { score, .. } = &mut play {
            *score = equity::Equity::new(made);
        }
        Ok(play)
    }

    // a move of the moves list: MOVE[.RACK[.POINTS[.TURN LOST]]]
    fn make_move(&mut self, word: &str) -> error::Returns<()> {
        let mut position = self.position.take().ok_or("no-position")?;
        let game_config = &self.game_config.clone();
        let rack_size = usize::from(game_config.rack_size());
        let dim = game_config.board_layout().dim();
        let (read, rest) = cgp::Move::read(word, game_config.alphabet(), dim)?;
        let mut fields = rest.unwrap_or_default().split('.');
        if let Some(rack) = fields.next().filter(|rack| !rack.is_empty()) {
            let rack = self.rack_of(rack)?;
            let mover = position.mover();
            position.tell_rack(mover, &rack, rack_size)?;
        }
        let points = match fields.next().filter(|points| !points.is_empty()) {
            Some(points) => points.parse::<i32>()?,
            None => 0,
        };
        // the next player challenged it wrongly and passes
        let lost = match fields.next() {
            None | Some("" | "0") => false,
            Some("1") if matches!(read, cgp::Move::Place(_)) => true,
            Some(lost) => return Err(format!("turn lost {lost}").into()),
        };
        let points = (equity::Points::new(points).checked_scaled()).ok_or("score overflow")?;
        let play = self.read_made(&mut position, &read, rack_size)?;
        position.make::<ScorerOf<K>>(game_config, play, points)?;
        if lost && !position.over {
            let pass = self.play_of(&position, &cgp::Move::Pass)?;
            position.make::<ScorerOf<K>>(
                game_config,
                (pass, false, false),
                equity::Equity::ZERO,
            )?;
        }
        self.position = Some(position);
        Ok(())
    }

    // a move to analyze, on the position
    fn read_play(&mut self, word: &str) -> Said<movegen::Play> {
        let position = self.position.take().ok_or("no-position")?;
        let game_config = &self.game_config.clone();
        let dim = game_config.board_layout().dim();
        let read = (|| match cgp::Move::read(word, game_config.alphabet(), dim)? {
            (cgp::Move::Phony(_), _) | (_, Some(_)) => Err("not a move to analyze".into()),
            (read, None) => {
                let play = self.play_of(&position, &read)?;
                self.checked(&position, play)
            }
        })();
        self.position = Some(position);
        read.map_err(|e| format!("bad-move {word} {e}"))
    }

    fn read_plays(&mut self, words: &[String]) -> Said<Vec<movegen::Play>> {
        words.iter().map(|word| self.read_play(word)).collect()
    }

    fn position(&self) -> Said<&Position> {
        self.position
            .as_ref()
            .ok_or_else(|| "no-position".to_string())
    }

    fn go(&mut self, args: &[&str]) -> Said<()> {
        self.position()?;
        let go = Go::read(args)?;
        self.lexicon()?;
        self.forget();
        let threads = go.threads.unwrap_or(self.threads);
        let t0 = (self.clock)();
        self.stop.store(false, SeqCst);
        self.running = Some(Running {
            t0,
            deadline: (go.movetime).and_then(|ms| t0.checked_add(Duration::from_millis(ms))),
            threads: threads.clamp(1, parallelism::available()),
            stuck: 0,
            search: Search::Asked(Box::new(go)),
        });
        Ok(())
    }

    fn forget(&mut self) {
        self.read = None;
        if let Last::Peg(peg) = std::mem::replace(&mut self.last, Last::None) {
            self.keep_solver(peg.solver);
        }
    }

    // no search runs: the one asked for is given up
    pub fn leave_off(&mut self) {
        self.running = None;
    }

    // the search goes on, for about this time if given, twice as long at each
    // step that gets it nowhere: once it is over, its last line, for the
    // caller to say when it can take the line after it
    pub fn step(&mut self, time: Option<Duration>, say: &mut Say<'_>) -> Option<String> {
        let running = self.running.take()?;
        let Running {
            search,
            stuck,
            t0,
            deadline,
            threads,
        } = running;
        let place = search.place();
        let until = time.and_then(|time| {
            let time = match stuck {
                0 => time,
                _ => (time.max(Duration::from_nanos(1))).saturating_mul(1 << stuck.min(31)),
            };
            (self.clock)().checked_add(time)
        });
        let times = &Times {
            clock: self.clock,
            t0,
            deadline,
            until,
        };
        let stepped = match search {
            Search::Asked(go) => self.begin(*go, times, say),
            Search::Infer(search) => self.step_infer(search, (times, threads), say),
            Search::Sim(sim) => self.step_sim(sim, (times, threads), say),
            Search::Endgame(solve) => self.step_endgame(solve, times, say),
            Search::Peg(peg) => self.step_peg(peg, (times, threads), say),
        };
        match stepped {
            Ok(Stepped::Going(search)) => {
                let is_stuck = place.is_some() && place == search.place();
                self.running = Some(Running {
                    search,
                    stuck: if is_stuck { stuck + 1 } else { 0 },
                    t0,
                    deadline,
                    threads,
                });
                None
            }
            Ok(Stepped::Done(best)) => {
                Some(format!("bestmove {}", best.as_deref().unwrap_or("none")))
            }
            Err(e) => Some(error_line(&e)),
        }
    }

    fn begin(
        &mut self,
        mut go: Go,
        times: &Times,
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let win_pct = (self.win_pct.as_ref()).map_or(K::PROGRAM, |(name, _)| name);
        say(&format!(
            "info string provenance engine={}/{} leaves={} winpct={win_pct} lexicon={}",
            K::PROGRAM,
            K::VERSION.replace(' ', "-"),
            self.klv.0,
            self.lexicon_name()?,
        ));
        let position = self.position()?;
        let ends = position.state.players.len() == 2 && self.opponent_bag_size(position)?.1 == 0;
        let mode = match (&go.mode, ends) {
            (Mode::Auto, true) | (Mode::Peg, true) => Mode::Endgame,
            (Mode::Auto, false) => Mode::Sim,
            (Mode::Endgame, false) => Mode::Peg,
            (mode, _) => mode.clone(),
        };
        if mode != go.mode {
            say(&format!("info string mode {}", mode.name()));
        }
        if position.over && mode != Mode::Infer {
            return Err("bad-position the game is over".to_string());
        }
        for ignored in go.ignored(&mode) {
            say(&format!("info string ignored {ignored}"));
        }
        match mode {
            Mode::Gen => self.gen_moves(&go, say).map(Stepped::Done),
            Mode::Endgame => self.begin_endgame(&go),
            Mode::Peg => self.begin_peg(&go, times, say),
            Mode::Infer | Mode::Sim | Mode::Auto => {
                // moves refused before the inference is made
                if mode == Mode::Sim {
                    self.read_plays(&go.only)?;
                    self.read_plays(&go.also)?;
                }
                go.mode = mode;
                Ok(Stepped::Going(Search::Infer(Box::new((
                    go,
                    Inferring {
                        at: 0,
                        partway: infer::Partway::begin(),
                        leaves: infer::PackedLeaves::new(),
                        carried: infer::Carried::default(),
                        next: infer::Carried::default(),
                        put_back: Vec::new(),
                        known: true,
                    },
                )))))
            }
        }
    }

    fn gen_moves(&mut self, go: &Go, say: &mut Say<'_>) -> Said<Option<String>> {
        let mut rows = Vec::<(movegen::Play, f64)>::new();
        if go.only.is_empty() {
            self.generate(go.top.unwrap_or(1), movegen::PassPolicy::AsACandidate)?;
            let plays = self.move_generator.plays().iter();
            rows.extend(plays.map(|valued| (valued.play.clone(), valued.equity.as_f64())));
        }
        for word in go.only.iter().chain(&go.also) {
            let play = self.read_play(word)?;
            if !rows.iter().any(|(had, _)| *had == play) {
                let equity = self.equity(&play)?;
                rows.push((play, equity));
            }
        }
        if !go.only.is_empty() {
            rows.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        }
        for (play, equity) in &rows {
            let (score, leave) = self.score_and_leave(play)?;
            say(&format!(
                "info gen move {} score {score} eq {equity:.3} leave {leave}",
                self.move_text(play)?
            ));
        }
        rows.first()
            .map(|(play, _)| self.move_text(play))
            .transpose()
    }

    fn generate(&mut self, max_gen: usize, pass_policy: movegen::PassPolicy) -> Said<()> {
        let lexicon = &self.lexica[self.lexicon.ok_or("data-not-found lexicon")?];
        let state = &self.position.as_ref().ok_or("no-position")?.state;
        let player = state.current_player();
        self.move_generator
            .gen_best_within::<LEAN, _, _>(
                &movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &state.board_tiles,
                        &self.game_config,
                        &lexicon.vocab,
                        &self.klv.1,
                    ),
                    rack: &player.rack,
                    max_gen,
                    num_exchanges_by_this_player: player.num_exchanges,
                    pass_policy,
                    dynamic_leaves: None,
                },
                &self.memory,
            )
            .map_err(said("bad-position"))
    }

    // the best move by static equity, of these if any are given; said why
    fn static_best(
        &mut self,
        only: &[movegen::Play],
        why: &str,
        say: &mut Say<'_>,
    ) -> Said<Option<String>> {
        let mut best = None::<(f64, movegen::Play)>;
        for play in only {
            let equity = self.equity(play)?;
            if best.as_ref().is_none_or(|(most, _)| equity > *most) {
                best = Some((equity, play.clone()));
            }
        }
        if only.is_empty() {
            self.generate(1, movegen::PassPolicy::OnlyWhenForced)?;
            let valued = self.move_generator.plays().first();
            best = valued.map(|valued| (0.0, valued.play.clone()));
        }
        let Some((_, play)) = best else {
            return Ok(None);
        };
        say(&format!("info string the move is by static equity: {why}"));
        self.move_text(&play).map(Some)
    }

    fn equity(&mut self, play: &movegen::Play) -> Said<f64> {
        let lexicon = &self.lexica[self.lexicon.ok_or("data-not-found lexicon")?];
        let state = &self.position.as_ref().ok_or("no-position")?.state;
        let score = match play {
            movegen::Play::Place { score, .. } => *score,
            movegen::Play::Exchange { .. } => equity::Equity::ZERO,
        };
        let snapshot = &movegen::BoardSnapshot::new(
            &state.board_tiles,
            &self.game_config,
            &lexicon.vocab,
            &self.klv.1,
        );
        let denom = move_filter::LEAVE_SCALE_DENOM;
        let equity = (self.play_scorer)
            .compute_equity(snapshot, state, play, denom, score.raw())
            .map_err(said("bad-move"))?;
        Ok(equity::Equity::new(equity).as_f64())
    }

    // a play's points and the tiles it keeps, - for none
    fn score_and_leave(&self, play: &movegen::Play) -> Said<(i32, String)> {
        let mut leave = self.position()?.state.current_player().rack.clone();
        let mut placed = Vec::new();
        let (score, taken) = match play {
            movegen::Play::Exchange { tiles } => (equity::Equity::ZERO, &tiles[..]),
            movegen::Play::Place { score, .. } => {
                inferred::placed_tiles_of::<ScorerOf<K>>(play, &mut placed);
                (*score, &placed[..])
            }
        };
        for tile in taken {
            if let Some(at) = leave.iter().position(|held| held == tile) {
                leave.remove(at);
            }
        }
        Ok((score.descaled().raw(), self.tiles_text(&leave)))
    }

    fn tiles_text(&self, tiles: &[u8]) -> String {
        match tiles {
            [] => "-".to_string(),
            tiles => self.written.fmt_rack(tiles).to_string(),
        }
    }

    // a play of the position as a move writes it
    fn move_text(&self, play: &movegen::Play) -> Said<String> {
        let mut text = String::new();
        let board = &self.position()?.state.board_tiles;
        write_move((&self.game_config, &self.written), board, play, &mut text)?;
        Ok(text)
    }

    // goes on with the inference, kept in read: whether it is over
    fn infer_more(
        &mut self,
        inferring: &mut Inferring,
        (times, threads): (&Times, usize),
    ) -> error::Returns<bool> {
        let position = self.position.as_ref().ok_or("no-position")?;
        let Some(last) = position.made.last() else {
            return Ok(true);
        };
        let walk = &self.lexica[self.lexicon.ok_or("no lexicon")?].walk;
        let pause =
            || is_raised(&self.stop) || times.is_past(times.deadline) || times.is_past(times.until);
        let tables = match &mut self.infer_tables {
            Some(tables) => tables,
            none => {
                (self.game_config).supports(game_config::Op::Inference)?;
                *none = Some(infer::InferTables::of::<K::Moves, _>(
                    &self.game_config,
                    &self.klv.1,
                    self.memory.clone(),
                )?);
                return Ok(false);
            }
        };
        let (mover, watcher) = (last.player, position.mover());
        while let Some(made) = position.made.get(inferring.at) {
            if made.player != mover {
                if let movegen::Play::Exchange { tiles } = &made.play {
                    inferring.known &= !made.hidden;
                    inferring.put_back.extend_from_slice(tiles);
                }
                inferring.at += 1;
                continue;
            }
            let is_last = inferring.at + 1 == position.made.len();
            // by rack, an inference reads nothing carried
            if K::Moves::infers_by_rack() && !is_last {
                inferring.put_back.clear();
                inferring.known = true;
                inferring.at += 1;
                continue;
            }
            let rack = match is_last {
                true => &position.state.players[watcher].rack,
                false => &made.racks[watcher],
            };
            let held = match inferring.known {
                true => infer::Held::Kept(&inferring.carried, &inferring.put_back),
                false => infer::Held::Any,
            };
            let options = infer::InferOptions {
                fuzz: infer::FUZZ,
                threads,
                weigh_passes: false,
            };
            if !infer::kept_leaves_carried_in_steps(
                tables,
                &mut self.move_generator,
                &movegen::BoardSnapshot::new(&made.board, &self.game_config, walk, &self.klv.1),
                rack,
                (&made.play, held),
                (options, &mut inferring.partway, &pause),
                (&mut inferring.leaves, Some(&mut inferring.next)),
            )? {
                return Ok(false);
            }
            if made.withdrawn {
                inferring.next.clear();
            }
            std::mem::swap(&mut inferring.carried, &mut inferring.next);
            inferring.partway = infer::Partway::begin();
            inferring.put_back.clear();
            inferring.known = true;
            inferring.at += 1;
        }
        let mut placed_back = Vec::new();
        if last.withdrawn {
            inferred::placed_tiles_of::<ScorerOf<K>>(&last.play, &mut placed_back);
        }
        let leaves = std::mem::replace(&mut inferring.leaves, infer::PackedLeaves::new());
        let made = inferred::Inferred::of(
            tables,
            leaves,
            &inferring.carried,
            &placed_back,
            &mut Vec::new(),
        )?;
        self.read = Some((mover, made));
        Ok(true)
    }

    fn step_infer(
        &mut self,
        mut search: Box<(Go, Inferring)>,
        (times, threads): (&Times, usize),
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let sim = search.0.mode == Mode::Sim;
        // a sim's inference may take half the time
        let deadline = (times.deadline).map(|end| match sim {
            true => times.t0 + end.saturating_sub(times.t0) / 2,
            false => end,
        });
        let its_times = &Times { deadline, ..*times };
        loop {
            let made = self.infer_more(&mut search.1, (its_times, threads));
            let code = if sim { "bad-position" } else { "cannot-infer" };
            if made.map_err(said(code))? {
                break;
            }
            let status = if is_raised(&self.stop) {
                "stopped"
            } else if its_times.is_past(deadline) {
                "movetime"
            } else if times.is_past(times.until) {
                return Ok(Stepped::Going(Search::Infer(search)));
            } else {
                continue;
            };
            if sim {
                say(&format!("info string no inference {status}"));
                break;
            }
            say(&format!("info infer status {status}"));
            return Ok(Stepped::Done(None));
        }
        if sim {
            return self.begin_sim(&search.0, times, threads);
        }
        let Some((_, made)) = &self.read else {
            return Err("cannot-infer no move yet to infer".to_string());
        };
        say(&format!("info infer leaves {}", made.leaves.len()));
        let mut at = Vec::new();
        made.likeliest(search.0.top.unwrap_or(usize::MAX), &mut at);
        for i in at {
            say(&self.leave_line(made, i as usize));
        }
        self.last = Last::Infer;
        Ok(Stepped::Done(None))
    }

    fn leave_line(&self, made: &inferred::Inferred, i: usize) -> String {
        format!(
            "info infer leave {} prob {:.6}",
            self.tiles_text(made.leaves.leave(i)),
            made.leaves.weight(i)
        )
    }

    fn begin_sim(
        &mut self,
        go: &Go,
        times: &Times,
        threads: usize,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let only = self.read_plays(&go.only)?;
        let also = self.read_plays(&go.also)?;
        let bad = said("bad-position");
        let position = self.position.as_ref().ok_or("no-position")?;
        let lexicon = &self.lexica[self.lexicon.ok_or("data-not-found lexicon")?];
        let (state, klv) = (&position.state, &self.klv.1);
        let next = (position.mover() + 1) % state.players.len();
        let scores = (state.players.iter())
            .map(|player| player.score)
            .collect::<Vec<_>>();
        let params = sim::SimParams {
            board_tiles: &state.board_tiles,
            rack: &state.current_player().rack,
            rack_whole: false,
            scores: &scores,
            turn: state.turn,
            zero_turns: state.zero_turns,
            pass_turns: state.pass_turns,
            opponent: opponent::OpponentRack {
                known: state.players[next].rack.clone(),
                kept: Vec::new(),
                inferred: (self.read.as_ref())
                    .filter(|(player, _)| *player == next)
                    .map(|(_, made)| (None, made)),
            },
            plies: Some(go.depth.unwrap_or(move_picker::DEFAULT_NUM_SIM_PLIES)),
            opponents_pass: false,
            seed: go.seed.as_ref().unwrap_or(&position.seed).clone(),
            part: 0,
            parts: std::num::NonZeroU64::MIN,
            stratified: true,
            theirs: None,
            pruned: false,
            random: false,
        };
        let game_config = &self.game_config;
        let kept = self.sim.take().filter(|_| self.sim_of == Some(threads));
        let mut sim = match kept {
            Some(mut sim) => sim.again(game_config, params).map(|()| sim),
            None => Sim::<K::Moves, LEAN>::new(
                sim::SimRun {
                    game_config,
                    vocab: &lexicon.vocab,
                    klv,
                    threads,
                    policy: simmer::RolloutPolicy {
                        positional: None,
                        endgame_search: None,
                        emptying_search: None,
                        exact_emptying: false,
                        exact_split: 1,
                    },
                    win_pct_table: self.win_pct.as_ref().map(|(_, table)| table),
                    keeps_moves: true,
                },
                params,
            )
            .map(Box::new),
        }
        .map_err(&bad)?;
        if only.is_empty() {
            move_picker::gen_simmer_candidates(
                &mut move_filter::GenMoves::Unfiltered,
                &mut self.move_generator,
                &movegen::BoardSnapshot::new(&state.board_tiles, game_config, &lexicon.vocab, klv),
                &state.current_player().rack,
                state.current_player().num_exchanges,
                go.candidates.unwrap_or(move_picker::SIMMER_FIELD),
            )
            .map_err(&bad)?;
            for valued in self.move_generator.plays() {
                sim.add(None, (&valued.play, false, valued.equity.as_f64()), false);
            }
        }
        for play in only.iter().chain(&also) {
            let held = sim
                .held(game_config, &lexicon.walk, klv, (play, 0, false))
                .map_err(said("bad-move"))?;
            sim.change(sim::SimChange::Pin, &held);
        }
        (self.sim, self.sim_of) = (Some(sim), Some(threads));
        Ok(Stepped::Going(Search::Sim(SimSearch {
            iterations: go.iterations.unwrap_or(u64::MAX),
            top: go.top.unwrap_or(usize::MAX),
            only,
            doubt: (go.stopcondition).map(|percent| 1.0 - percent / 100.0),
            said_at: times.t0,
        })))
    }

    fn step_sim(
        &mut self,
        mut search: SimSearch,
        (times, threads): (&Times, usize),
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let mut sim = self.sim.take().ok_or("no-position")?;
        let mut stepped = false;
        let reason = loop {
            let done = sim.iterations();
            let why = if is_raised(&self.stop) {
                Some("stop")
            } else if times.is_past(times.deadline) {
                Some("movetime")
            } else {
                None
            };
            let late = why.is_some() && search.iterations > 0;
            if let Some(why) = why
                && !(late && done == 0)
            {
                break why;
            }
            if let Some(doubt) = search.doubt
                && done > 0
                && done.is_multiple_of(move_picker::PRUNE_CADENCE)
                && sim.leader_is_certain(doubt)
            {
                break "threshold";
            }
            if done >= search.iterations {
                break "iterations";
            }
            if stepped && times.is_past(times.until) {
                self.sim = Some(sim);
                return Ok(Stepped::Going(Search::Sim(search)));
            }
            let report_at = search.said_at + REPORT_EVERY;
            let (mut cut, mut asked) = (false, false);
            let stop = || {
                cut = !late
                    && (is_raised(&self.stop)
                        || times.is_past(times.deadline)
                        || (std::mem::replace(&mut asked, true)
                            && (times.is_past(Some(report_at)) || times.is_past(times.until))));
                cut
            };
            let left = if late { 1 } else { search.iterations - done };
            let (asked_for, prune) = match search.doubt {
                Some(doubt) => (
                    left.min(sim.iters_to_next_look()),
                    move_picker::Prune::Certain(doubt),
                ),
                None if !search.only.is_empty() => (left, move_picker::Prune::Off),
                None => (left, move_picker::Prune::Budget),
            };
            let (made, why) = sim
                .step::<false>(
                    (asked_for, prune, self.memory.clone()),
                    ((!late).then_some(&self.stop), None),
                    stop,
                    &mut |_, _| Ok(Duration::ZERO),
                )
                .map_err(said("bad-position"))?;
            stepped = true;
            // late, one iteration is asked for whatever is raised: with none
            // made, the sim has nothing to run
            if made < asked_for && (late || !cut && !is_raised(&self.stop)) {
                break match why {
                    sim::SimStop::Memory => "memory",
                    _ => "budget",
                };
            }
            if times.is_past(Some(report_at)) {
                search.said_at = times.now();
                let plies = self.read_rows(&mut sim);
                self.say_progress(sim.iterations(), times, say)?;
                self.say_rows((search.top, plies), say)?;
            }
        };
        let plies = self.read_rows(&mut sim);
        let iterations = sim.iterations();
        self.sim = Some(sim);
        self.last = Last::Sim;
        say(&format!(
            "info sim status {reason} iters {iterations} rollouts {} time {} threads {threads}",
            self.rollouts(),
            times.ms(),
        ));
        self.say_rows((search.top, plies), say)?;
        let settled = iterations > 0 && self.rows.iter().all(|row| row.deals.is_some());
        if iterations <= 1 && reason != "iterations" && !settled {
            let best = self.static_best(&search.only, "the sim was cut short", say)?;
            return Ok(Stepped::Done(best));
        }
        let best = self.rows.first().map(|row| self.move_text(&row.play));
        Ok(Stepped::Done(best.transpose()?))
    }

    // the candidates, the leader first, and how many plies each lists
    fn read_rows(&mut self, sim: &mut Sim<K::Moves, LEAN>) -> usize {
        let mean_and_error = |stats: &stats::Stats| {
            let count = stats.count();
            let error = match count > 0.0 {
                true => stats.standard_deviation() / count.sqrt(),
                false => 0.0,
            };
            (stats.mean(), error)
        };
        self.rows.clear();
        self.rows
            .extend((0..).zip(sim.candidates()).map(|(joined, c)| {
                let ply = |ply: &sim::SimPly| {
                    let score = &ply.score;
                    let (mean, sd) = (score.mean(), score.standard_deviation());
                    (mean, sd, ply.bingo.mean(), score.count())
                };
                SimRow {
                    joined,
                    objective: c.objective.mean(),
                    play: c.play.clone(),
                    win: mean_and_error(c.win),
                    equity: mean_and_error(c.equity),
                    iterations: c.equity.count(),
                    deals: c.exact.map(|row| row.deals),
                    pruned: matches!(c.state, sim::SimState::Pruned),
                    pinned: c.pinned,
                    plies: c.plies.iter().map(ply).collect(),
                }
            }));
        (self.rows).sort_unstable_by(|a, b| {
            (b.iterations > 0.0)
                .cmp(&(a.iterations > 0.0))
                .then_with(|| b.objective.total_cmp(&a.objective))
                .then_with(|| a.joined.cmp(&b.joined))
        });
        sim.listed_plies()
    }

    fn rollouts(&self) -> f64 {
        (self.rows.iter())
            .map(|row| row.deals.map_or(row.iterations, |deals| deals as f64))
            .sum()
    }

    fn say_progress(&self, iterations: u64, times: &Times, say: &mut Say<'_>) -> Said<()> {
        let rollouts = self.rollouts();
        if let Some(best) = self.rows.first() {
            say(&format!(
                "info progress time {} nodes {rollouts} nps {:.0} iters {iterations} wp {:.3} eq {:.3} best {}",
                times.ms(),
                rollouts / (times.now() - times.t0).as_secs_f64(),
                best.win.0 * 100.0,
                best.equity.0,
                self.move_text(&best.play)?,
            ));
        }
        Ok(())
    }

    // the best top candidates, and any pinned, each with so many plies, one no
    // rollout has reached yet as sim::SimPly::unreached
    fn say_rows(&self, (top, plies): (usize, usize), say: &mut Say<'_>) -> Said<()> {
        let mut text = String::new();
        for (rank, row) in self.rows.iter().enumerate() {
            if rank >= top && !row.pinned {
                continue;
            }
            let (score, leave) = self.score_and_leave(&row.play)?;
            let mut line = format!(
                "info sim move {} score {score} leave {leave} wp {:.3} wpse {:.3} eq {:.3} eqse {:.3} iters {}",
                self.move_text(&row.play)?,
                row.win.0 * 100.0,
                row.win.1 * 100.0,
                row.equity.0,
                row.equity.1,
                row.iterations,
            );
            if row.pruned {
                line.push_str(" pruned 1");
            }
            let mut line = line.into_bytes();
            for k in 0..plies {
                let reached = row.plies.get(k);
                let &(mean, sd, bingo, count) = reached.unwrap_or(&(0.0, 0.0, 0.0, 0.0));
                let ply = k + 1;
                text.clear();
                write!(
                    text,
                    " ply{ply}score {mean:.3} ply{ply}sd {sd:.3} ply{ply}bingo {:.3} ply{ply}iters {count}",
                    bingo * 100.0
                )
                .ok();
                // no ply after one not reached has a shorter text
                let alike = if reached.is_some() { 1 } else { plies - k };
                let more = text.len().saturating_mul(alike);
                endgame::room_in(self.memory.as_ref(), &mut line, more)
                    .map_err(|e| said("bad-position")(e.into()))?;
                line.extend_from_slice(text.as_bytes());
            }
            say(&String::from_utf8_lossy(&line));
        }
        Ok(())
    }

    // with two players, the tiles the side to move cannot see (a count of
    // each), and how many of them are not on the other rack
    fn opponent_bag_size(&self, position: &Position) -> Said<(Vec<u8>, usize)> {
        let mut unseen = Vec::new();
        let state = &position.state;
        (self
            .game_config
            .tiles_off_board_of::<ScorerOf<K>>(&state.board_tiles, &mut unseen))
        .and_then(|()| (self.game_config).take_rack(&mut unseen, &state.current_player().rack))
        .map_err(said("bad-position"))?;
        let left = (unseen
            .iter()
            .map(|&count| usize::from(count))
            .sum::<usize>())
        .saturating_sub(usize::from(self.game_config.rack_size()));
        Ok((unseen, left))
    }

    fn root_moves(
        &mut self,
        words: &[String],
        state: &game_state::GameState,
    ) -> Said<Vec<(movegen::Play, endgame::RootMoves)>> {
        let plays = self.read_plays(words)?;
        (plays.into_iter())
            .map(|play| {
                let roots = self.roots_of(vec![play.clone()], state)?;
                Ok((play, roots))
            })
            .collect()
    }

    fn roots_of(
        &mut self,
        plays: Vec<movegen::Play>,
        state: &game_state::GameState,
    ) -> Said<endgame::RootMoves> {
        let lexicon = &self.lexica[self.lexicon.ok_or("data-not-found lexicon")?];
        let snapshot = movegen::BoardSnapshot::new(
            &state.board_tiles,
            &self.game_config,
            &lexicon.walk,
            &self.klv.1,
        );
        endgame::RootMoves::checked(&snapshot, state, plays, &mut self.play_scorer)
            .map_err(said("bad-move"))
    }

    fn take_solver(&mut self) -> error::Returns<Box<Solver<K::Moves, LEAN>>> {
        let lexicon = &mut self.lexica[self.lexicon.ok_or("no lexicon")?];
        if let Some(mut solver) = lexicon.solver.take() {
            solver.renew_for_another_solve(None);
            return Ok(solver);
        }
        self.game_config.supports(game_config::Op::Endgame)?;
        Ok(Box::new(Solver::<K::Moves, LEAN>::with_generator_shared(
            &self.game_config,
            &lexicon.vocab,
            lexicon.run_letters.of(lexicon.vocab.words())?,
            K::Moves::new_in(&self.game_config),
        )?))
    }

    fn keep_solver(&mut self, solver: Box<Solver<K::Moves, LEAN>>) {
        if let Some(at) = self.lexicon {
            self.lexica[at].solver = Some(solver);
        }
    }

    fn begin_endgame(&mut self, go: &Go) -> Said<Stepped<K::Moves, LEAN>> {
        let mut state = self.position()?.state.clone();
        if state.players.len() != 2 {
            return Err("unsupported-mode two players only".to_string());
        }
        let other = usize::from(1 - state.turn);
        let rest = state.bag.as_slice().to_vec();
        for tile in rest {
            state.bag.remove_tile(tile);
            state.players[other].rack.push(tile);
        }
        let mover = usize::from(state.turn);
        let win = match go.firstwin {
            true => {
                let least = (state.players[other].score.raw())
                    .checked_sub(state.players[mover].score.raw())
                    .and_then(|behind| behind.checked_add(1))
                    .ok_or("bad-position score overflow")?;
                Some(equity::Equity::new(least))
            }
            false => None,
        };
        let only = match self.read_plays(&go.only)? {
            plays if plays.is_empty() => None,
            plays => Some(self.roots_of(plays, &state)?),
        };
        let also = self.root_moves(&go.also, &state)?;
        let mut solver = self.take_solver().map_err(said("bad-position"))?;
        set_up(&mut solver, &state);
        Ok(Stepped::Going(Search::Endgame(Box::new(EndgameSearch {
            solver,
            state,
            only,
            top: go.top.unwrap_or(1),
            also: (also.into_iter())
                .map(|(play, roots)| (play, Some(roots)))
                .collect(),
            also_at: 0,
            left: None,
            depth: go.depth,
            win,
            nodes: 0,
            stage: Ranking::First,
            lines: Vec::new(),
            last: Vec::new(),
        }))))
    }

    fn step_endgame(
        &mut self,
        mut search: Box<EndgameSearch<K::Moves, LEAN>>,
        times: &Times,
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        loop {
            match self.solve_pass(&mut search, times, say) {
                Ok(false) if times.is_past(times.until) => {
                    return Ok(Stepped::Going(Search::Endgame(search)));
                }
                Ok(false) => {}
                Ok(true) => break,
                Err(e) => {
                    self.keep_solver(search.solver);
                    return Err(format!("bad-position {e}"));
                }
            }
        }
        self.keep_solver(search.solver);
        // a depth cut short gives its best line, the depth before it the rest
        let (ranked, whole) = (search.top > 1 || !search.also.is_empty(), search.last);
        let mut lines = search.lines;
        if !whole.is_empty() {
            lines.truncate(1);
        }
        for line in whole {
            if !lines.iter().any(|had| had.play == line.play) {
                lines.push(line);
            }
        }
        let Some(best) = lines.first() else {
            return Err("bad-position the solve found no move".to_string());
        };
        let best = self.move_text(&best.play)?;
        if ranked {
            let asked = |line: &Line| search.also.iter().any(|(play, _)| *play == line.play);
            let mut rank = 0;
            for (at, line) in lines.iter().enumerate() {
                if at < search.top || asked(line) {
                    rank += 1;
                    say(&format!("info endgame rank {rank} {}", line.text));
                }
            }
        }
        Ok(Stepped::Done(Some(best)))
    }

    // searches the next move to rank at this depth, as far as there is time:
    // whether the search is over
    fn solve_pass(
        &mut self,
        search: &mut EndgameSearch<K::Moves, LEAN>,
        times: &Times,
        say: &mut Say<'_>,
    ) -> error::Returns<bool> {
        let EndgameSearch {
            solver,
            state,
            only,
            top,
            also,
            also_at,
            left,
            depth,
            win,
            nodes,
            stage,
            lines,
            last,
        } = search;
        let turn = state.turn;
        let at = match stage {
            Ranking::Best => 0,
            Ranking::First | Ranking::Rest => lines.len(),
        };
        let ranked = at.min(*top);
        // the moves to search for it, none once every line is there
        let mut every = None;
        let roots = if at == 0 {
            Some(&mut *only)
        } else if ranked < *top
            && let Some(left) = left_of(solver, turn, only, (left, lines))?
        {
            left.roots(&mut every)
        } else {
            None
        };
        let is_also = roots.is_none();
        let roots = match roots {
            Some(roots) => Some(roots),
            None => {
                while (also.get(*also_at))
                    .is_some_and(|(play, _)| lines.iter().any(|line| line.play == *play))
                {
                    *also_at += 1;
                }
                also.get_mut(*also_at).map(|(_, roots)| roots)
            }
        };
        let Some(roots) = roots else {
            let is_deep = |line: &Line| depth.is_some_and(|depth| line.depth as usize >= depth);
            let over = lines.iter().all(|line| line.exact || is_deep(line));
            *last = std::mem::take(lines);
            (*left, *also_at) = (None, 0);
            if *stage == Ranking::First && !last[0].exact {
                *stage = Ranking::Best;
                solver.renew_for_another_solve(None);
                set_up(solver, state);
            } else {
                *stage = Ranking::Rest;
                lines.push(last[0].clone());
            }
            return Ok(over);
        };
        let below = match at {
            0 => win.unwrap_or(equity::Equity::INFINITY),
            _ => equity::Equity::INFINITY,
        };
        let finished = (last.get(at)).and_then(|line| Some((line.depth, line.value?)));
        let (ended, cut) = (Arc::new(AtomicBool::new(false)), Arc::default());
        let limits = endgame::Limits {
            time: times.left(),
            states: None,
            memory: self.memory.clone(),
            clock: Some(self.clock),
            stop: Some(Arc::clone(&cut)),
        };
        let watch = {
            let (ended, stop) = (Arc::clone(&ended), Arc::clone(&self.stop));
            move |progress: &endgame::Progress| {
                if progress.value.is_some() {
                    ended.store(true, SeqCst);
                    cut.store(true, SeqCst);
                } else if is_raised(&stop) {
                    cut.store(true, SeqCst);
                }
                Ok(())
            }
        };
        let solved = solver.listening(watch, |solver| {
            solver.solve_within_below(turn, &limits, finished, below, roots)
        })?;
        *nodes += solver.searched();
        let ended = is_raised(&ended);
        let over = solved.out_of_memory || is_raised(&self.stop) || times.is_past(times.deadline);
        if !ended && !solved.exact && !(over && at == 0) {
            return Ok(over);
        }
        let won = solved.exact && solved.value.is_some_and(|value| value >= below);
        let bound = match at == 0 && solved.exact && win.is_some() {
            true => " lowerbound 1",
            false => "",
        };
        let mut plays = Vec::new();
        solver.collect_pv(turn, &mut plays, roots)?;
        let mut text = format!("depth {} move ", solved.depth);
        let mut moves = String::new();
        let mut board = state.board_tiles.to_vec();
        for (_, play) in &plays {
            if !moves.is_empty() {
                moves.push(' ');
            }
            write_move((&self.game_config, &self.written), &board, play, &mut moves)?;
            place(&self.game_config, &mut board, play)?;
        }
        let Some((_, best)) = plays.into_iter().next() else {
            return Ok(true);
        };
        write_move(
            (&self.game_config, &self.written),
            &state.board_tiles,
            &best,
            &mut text,
        )?;
        let spread = (solved.value).map_or("-".to_string(), |value| value.to_string());
        write!(
            text,
            " spread {spread} exact {}{bound} nodes {nodes} time {} line {moves}",
            u8::from(solved.exact),
            times.ms(),
        )?;
        if at == 0 {
            say(&format!("info endgame {text}"));
        }
        *also_at += usize::from(is_also);
        let line = Line {
            play: best,
            depth: solved.depth,
            value: solved.value,
            exact: solved.exact,
            text,
        };
        if *stage == Ranking::Best {
            if solved.exact || depth.is_some_and(|depth| solved.depth as usize >= depth) {
                *stage = Ranking::Rest;
                lines.push(line.clone());
            }
            last.retain(|had| had.play != line.play);
            last.insert(0, line);
        } else {
            lines.push(line);
        }
        Ok(over || won)
    }

    fn begin_peg(
        &mut self,
        go: &Go,
        times: &Times,
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let position = self.position()?;
        let (state, bad) = (position.state.clone(), said("bad-position"));
        if state.players.len() != 2 {
            return Err("unsupported-mode two players only".to_string());
        }
        let (mover, other) = (usize::from(state.turn), usize::from(1 - state.turn));
        let (unseen_tally, bag_size) = self.opponent_bag_size(position)?;
        let checked_on = position.checked_on(usize::from(self.game_config.rack_size()));
        let also = (self.root_moves(&go.also, &checked_on)?.into_iter())
            .map(|(play, _)| play)
            .collect::<Vec<_>>();
        let only = self.read_plays(&go.only)?;
        let roots = match only.is_empty() {
            true => endgame::PegBagRoots::Every,
            false => {
                let plays = only.iter().chain(&also).cloned().collect();
                endgame::PegBagRoots::Only(self.roots_of(plays, &checked_on)?)
            }
        };
        let (mine, theirs) = (&state.players[mover], &state.players[other]);
        let score_diff =
            (mine.score.checked_sub(theirs.score)).ok_or("bad-position score overflow")?;
        let mover_unknown = usize::from(self.game_config.rack_size())
            .saturating_sub(mine.rack.len())
            .min(bag_size);
        let stop = || is_raised(&self.stop) || times.is_past(times.deadline);
        let progress = endgame::PegBagProgress::<LEAN>::new_until::<ScorerOf<K>>(
            &self.game_config,
            endgame::PegBagPosition {
                mover: state.turn,
                board: state.board_tiles.to_vec(),
                mover_rack: mine.rack.clone(),
                unseen_tally,
                bag_size,
                score_diff,
                scoreless: [state.pass_turns, state.zero_turns],
                exchanges: [
                    state.players[0].num_exchanges,
                    state.players[1].num_exchanges,
                ],
                model: endgame::PegModel::Adversarial,
                opponent_known: theirs.rack.clone(),
            },
            endgame::PegBagChoices {
                part: (0, 1),
                estimates: true,
                cuts: true,
                mover_unknown,
                roots,
            },
            true,
            (self.memory.as_ref(), Some(&stop)),
        )
        .map_err(bad)?;
        let Some(progress) = progress else {
            if !stop() {
                return Err("bad-position the memory limit is short of its draws".to_string());
            }
            say(&format!(
                "info peg status {} depth 0 endgames 0 time {} exact 0",
                if is_raised(&self.stop) {
                    "stopped"
                } else {
                    "movetime"
                },
                times.ms(),
            ));
            let best = self.static_best(&only, "no move valued yet", say)?;
            return Ok(Stepped::Done(best));
        };
        Ok(Stepped::Going(Search::Peg(Box::new(PegSearch {
            solver: self.take_solver().map_err(said("bad-position"))?,
            progress: Box::new(progress),
            board: state.board_tiles.to_vec(),
            top: go.top.unwrap_or(usize::MAX),
            also,
            depth: go.depth,
            deep: false,
            only,
        }))))
    }

    fn step_peg(
        &mut self,
        mut search: Box<PegSearch<K::Moves, LEAN>>,
        (times, threads): (&Times, usize),
        say: &mut Say<'_>,
    ) -> Said<Stepped<K::Moves, LEAN>> {
        let cut = Arc::new(AtomicBool::new(false));
        let limits = endgame::Limits {
            time: times.left(),
            states: None,
            memory: self.memory.clone(),
            clock: Some(self.clock),
            stop: Some(Arc::clone(&cut)),
        };
        let PegSearch {
            solver,
            progress,
            board,
            top,
            also,
            depth,
            deep,
            only,
        } = &mut *search;
        let (game_config, board) = (&self.game_config.clone(), &*board);
        let written = &Arc::clone(&self.written);
        let text = |play: &movegen::Play| -> Said<String> {
            let mut text = String::new();
            write_move((game_config, written), board, play, &mut text)?;
            Ok(text)
        };
        let orderings = progress.bag_orders();
        let before = progress.endgames();
        let watch = {
            let (cut, stop) = (Arc::clone(&cut), Arc::clone(&self.stop));
            move |_: &endgame::Progress| {
                if is_raised(&stop) {
                    cut.store(true, SeqCst);
                }
                Ok(())
            }
        };
        let solved = solver.listening(watch, |solver| {
            solver.resume_peg_reporting(progress, &limits, threads, &[], |pass| {
                say(&format!(
                    "info peg depth {} endgames {} time {} best {} points {}",
                    pass.depth,
                    before + pass.endgames,
                    times.ms(),
                    text(&pass.leader.play)?,
                    points_of(&pass.leader),
                ));
                if depth.is_some_and(|depth| pass.depth as usize >= depth) {
                    *deep = true;
                    cut.store(true, SeqCst);
                }
                Ok(())
            })
        });
        let solved =
            (solved.map_err(said("bad-position"))?).map_err(|e| format!("unsupported-mode {e}"))?;
        let status = if solved.exact || *deep {
            "done"
        } else if is_raised(&self.stop) {
            "stopped"
        } else if times.is_past(times.deadline) {
            "movetime"
        } else if times.is_past(times.until) && !solved.out_of_memory {
            return Ok(Stepped::Going(Search::Peg(search)));
        } else {
            "stopped"
        };
        say(&format!(
            "info peg status {status} depth {} endgames {} time {} orderings {orderings}{}",
            solved.depth,
            progress.endgames(),
            times.ms(),
            if solved.best_move.is_none() {
                " exact 0"
            } else {
                ""
            },
        ));
        for (rank, row) in progress.answer_moves(0..usize::MAX).iter().enumerate() {
            if rank >= *top && !also.contains(&row.play) {
                continue;
            }
            let mut line = format!(
                "info peg move {} points {}",
                text(&row.play)?,
                points_of(row)
            );
            let mut counts = no_orderings();
            if each_ordering(progress, &row.play, &mut |_, _, outcome, count| {
                counts[outcome].add_product(count.0, count.1);
            }) {
                let [won, tied, lost] = counts;
                write!(line, " win {won} draw {tied} loss {lost}").ok();
            }
            if let Some(margin) = row.expected_margin {
                write!(line, " spread {margin}").ok();
            }
            say(&line);
        }
        let best = match &solved.best_move {
            Some(play) => Some(text(play)?),
            None => {
                let only = std::mem::take(only);
                self.static_best(&only, "no move valued yet", say)?
            }
        };
        self.last = Last::Peg(search);
        Ok(Stepped::Done(best))
    }

    fn result(&mut self, args: &[&str], say: &mut Say<'_>) -> Said<()> {
        let (&kind, args) = args.split_first().unwrap_or((&"", &[]));
        let ply = |args: &[&str]| -> Said<usize> {
            (args.get(1).and_then(|ply| ply.parse::<usize>().ok()))
                .and_then(|ply| ply.checked_sub(1))
                .ok_or_else(|| "no-result".to_string())
        };
        let word = args.first().copied().unwrap_or_default();
        match kind {
            "heatmap" => self.say_heatmap(word, ply(args)?, say),
            "scores" => self.say_scores(word, ply(args)?, say),
            "lanes" => self.say_lanes(word, ply(args)?, say),
            "followups" => self.say_followups(word, ply(args)?, say),
            "tiles" => self.say_reply_tiles(say),
            "leave" => self.say_leave(args, say),
            "leaves" => self.say_leaves(args, say),
            "leavetiles" => self.say_leave_tiles(say),
            "outcomes" => self.say_outcomes(word, say),
            "pegtiles" => self.say_peg_tiles(word, say),
            kind => Err(format!("unsupported-result {kind}")),
        }
    }

    // gives f what the last sim's rollouts of this move did at a ply, from 0,
    // and the words that name both
    fn with_moves(
        &mut self,
        (word, ply): (&str, usize),
        f: impl FnOnce(&Self, &sim::PlyMoves, &str) -> Said<()>,
    ) -> Said<()> {
        if !matches!(self.last, Last::Sim) {
            return Err("no-result".to_string());
        }
        let play = self.read_play(word)?;
        let mut sim = self.sim.take().ok_or("no-result")?;
        let said = match sim.candidates().find(|c| *c.play == play) {
            None => Err(format!("bad-move {word}")),
            Some(c) => match c.moves.get(ply) {
                None => Err("no-result".to_string()),
                Some(moves) => (self.move_text(&play))
                    .and_then(|text| f(self, moves, &format!("move {text} ply {}", ply + 1))),
            },
        };
        self.sim = Some(sim);
        said
    }

    fn say_heatmap(&mut self, word: &str, ply: usize, say: &mut Say<'_>) -> Said<()> {
        self.with_moves((word, ply), |_, moves, of| {
            let mut line = format!("info heatmap {of} total {} counts", moves.total);
            for count in &moves.squares {
                write!(line, " {count}").ok();
            }
            say(&line);
            Ok(())
        })
    }

    fn say_scores(&mut self, word: &str, ply: usize, say: &mut Say<'_>) -> Said<()> {
        self.with_moves((word, ply), |_, moves, of| {
            let mut scores = (moves.scores.iter())
                .map(|(&score, &count)| (score, count))
                .collect::<Vec<_>>();
            scores.sort_unstable();
            let mut line = format!("info scores {of} total {} counts", moves.total);
            for (score, count) in scores {
                write!(line, " {}:{count}", in_points(score)).ok();
            }
            say(&line);
            Ok(())
        })
    }

    fn say_lanes(&mut self, word: &str, ply: usize, say: &mut Say<'_>) -> Said<()> {
        self.with_moves((word, ply), |engine, moves, of| {
            let rows = engine.game_config.board_layout().dim().rows as usize;
            for (at, lane) in moves.lanes.iter().enumerate() {
                let Some(best) = &lane.best else {
                    continue;
                };
                let name = match at.checked_sub(rows) {
                    None => (at + 1).to_string(),
                    Some(column) => display::column(column as i8)
                        .map_err(said("bad-move"))?
                        .to_string(),
                };
                let most = match &best.play {
                    movegen::Play::Place { score, .. } => score.raw(),
                    movegen::Play::Exchange { .. } => 0,
                };
                say(&format!(
                    "info lane {of} lane {name} count {} meanscore {:.3} maxscore {} bingos {} best {}",
                    lane.count,
                    lane.score as f64 / f64::from(equity::SCALE) / lane.count as f64,
                    in_points(most),
                    lane.bingos,
                    engine.kept_move_text(best)?,
                ));
            }
            let placements = moves.lanes.iter().map(|lane| lane.count).sum::<u64>();
            say(&format!(
                "info lanes {of} total {} placements {placements} single {} scoreless {}",
                moves.total, moves.single, moves.scoreless,
            ));
            Ok(())
        })
    }

    fn say_followups(&mut self, word: &str, ply: usize, say: &mut Say<'_>) -> Said<()> {
        self.with_moves((word, ply), |engine, moves, of| {
            if ply >= sim::PLIES_KEPT {
                return Err("no-result".to_string());
            }
            let rack_size = usize::from(engine.game_config.rack_size());
            for (play, seen, bingo) in moves.listed(rack_size) {
                say(&format!(
                    "info followup {of} reply {} count {} score {} bingo {}",
                    engine.kept_move_text(play)?,
                    seen.count,
                    in_points(seen.score),
                    u8::from(bingo),
                ));
            }
            say(&format!(
                "info followups {of} total {} other {}",
                moves.total, moves.other
            ));
            Ok(())
        })
    }

    // a move of simmer::Simmer::moves_played
    fn kept_move_text(&self, kept: &simmer::MovePlayed) -> Said<String> {
        let mut text = String::new();
        match &kept.play {
            play @ movegen::Play::Exchange { .. } => {
                write_move((&self.game_config, &self.written), &[], play, &mut text)?
            }
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            } => {
                let place = cgp::Place {
                    down: *down,
                    lane: *lane,
                    idx: *idx,
                    tiles: (word.iter().zip(kept.through.iter()))
                        .map(|(&placed, &through)| match placed {
                            0 => (through, true),
                            placed => (placed, false),
                        })
                        .collect(),
                };
                (place.write(&self.written, &mut text)).map_err(said("bad-move"))?;
            }
        }
        Ok(text)
    }

    fn say_reply_tiles(&mut self, say: &mut Say<'_>) -> Said<()> {
        let sim = match (&self.last, &self.sim) {
            (Last::Sim, Some(sim)) => sim,
            _ => return Err("no-result".to_string()),
        };
        let (tiles, racks) = sim.reply_racks();
        if racks == 0 {
            return Err("no-result".to_string());
        }
        for (tile, (present, count)) in (0u8..).zip(tiles) {
            say(&format!(
                "info tiles tile {} present {present} count {count}",
                self.tiles_text(&[tile])
            ));
        }
        say(&format!("info tiles racks {racks}"));
        Ok(())
    }

    fn inferred(&self) -> Said<&inferred::Inferred> {
        let read = match self.last {
            Last::Infer | Last::Sim => self.read.as_ref(),
            Last::None | Last::Peg(_) => None,
        };
        (read.map(|(_, made)| made)).ok_or_else(|| "no-result".to_string())
    }

    fn read_tiles(&self, word: &str) -> Said<Vec<u8>> {
        match word {
            "-" => Ok(Vec::new()),
            word => self.rack_of(word).map_err(|_| format!("bad-tiles {word}")),
        }
    }

    fn say_leave(&mut self, args: &[&str], say: &mut Say<'_>) -> Said<()> {
        let made = self.inferred()?;
        let mut unseen = Vec::new();
        let state = &self.position()?.state;
        (self
            .game_config
            .tiles_off_board_of::<ScorerOf<K>>(&state.board_tiles, &mut unseen))
        .and_then(|()| (self.game_config).take_rack(&mut unseen, &state.current_player().rack))
        .map_err(said("bad-position"))?;
        for word in args {
            let leave = self.read_tiles(word)?;
            let found = made.find_leave(&leave, &unseen, (&mut Vec::new(), &mut Vec::new()));
            let why = match found {
                inferred::LeaveFound::Weight(weight) => format!("prob {weight:.6}"),
                inferred::LeaveFound::CannotBeMade => "excluded impossible".to_string(),
                inferred::LeaveFound::WrongSize => "excluded wrong-size".to_string(),
                inferred::LeaveFound::ZeroWeight => "excluded ruled-out".to_string(),
            };
            say(&format!(
                "info infer leave {} {why}",
                self.tiles_text(&leave)
            ));
        }
        Ok(())
    }

    // leaves [contains TILES] [top N]
    fn say_leaves(&mut self, args: &[&str], say: &mut Say<'_>) -> Said<()> {
        let made = self.inferred()?;
        let (mut holding, mut top) = (Vec::new(), usize::MAX);
        for pair in args.chunks(2) {
            match pair {
                ["contains", tiles] => holding = self.read_tiles(tiles)?,
                ["top", n] => {
                    top = n
                        .parse()
                        .map_err(|_| format!("unsupported-result leaves top {n}"))?
                }
                _ => return Err(format!("unsupported-result leaves {}", pair.join(" "))),
            }
        }
        let (mut at, mut left) = (Vec::new(), Vec::new());
        made.likeliest(usize::MAX, &mut at);
        at.retain(|&i| opponent::holds_known(made.leaves.leave(i as usize), &holding, &mut left));
        for &i in at.iter().take(top) {
            say(&self.leave_line(made, i as usize));
        }
        let matched = (at.iter())
            .map(|&i| made.leaves.weight(i as usize))
            .sum::<f64>();
        say(&format!(
            "info infer matched {} prob {matched:.6}",
            at.len()
        ));
        Ok(())
    }

    fn say_leave_tiles(&mut self, say: &mut Say<'_>) -> Said<()> {
        let leaves = &self.inferred()?.leaves;
        let letters = usize::from(self.game_config.alphabet().len());
        let mut chances = vec![(0.0, 0.0); letters];
        let mut counts = vec![0u8; letters];
        for i in 0..leaves.len() {
            counts.fill(0);
            for &tile in leaves.leave(i) {
                counts[usize::from(tile)] += 1;
            }
            for ((held, expected), &count) in chances.iter_mut().zip(&counts) {
                *held += leaves.weight(i) * f64::from(u8::from(count > 0));
                *expected += leaves.weight(i) * f64::from(count);
            }
        }
        for (tile, (held, expected)) in (0u8..).zip(chances) {
            if held > 0.0 {
                say(&format!(
                    "info infer leavetile {} prob {held:.6} expected {expected:.6}",
                    self.tiles_text(&[tile])
                ));
            }
        }
        Ok(())
    }

    // gives f a move's orderings in the last pre-endgame, those alike at once:
    // the tiles the move draws, the tiles left, the place in OUTCOMES, and how
    // many, as two factors
    fn with_orderings(
        &mut self,
        word: &str,
        mut f: impl FnMut(&[u8], &[u8], usize, (&endgame::BigInt, i128)),
    ) -> Said<String> {
        if !matches!(self.last, Last::Peg(_)) {
            return Err("no-result".to_string());
        }
        let play = self.read_play(word)?;
        let text = self.move_text(&play)?;
        let Last::Peg(peg) = &mut self.last else {
            return Err("no-result".to_string());
        };
        match each_ordering(&mut peg.progress, &play, &mut f) {
            true => Ok(format!("move {text}")),
            false => Err(format!("bad-move {word}")),
        }
    }

    fn say_outcomes(&mut self, word: &str, say: &mut Say<'_>) -> Said<()> {
        let mut found = Vec::new();
        let of = self.with_orderings(word, |first, rest, outcome, count| {
            // first is drawn in any order
            let mut orders = Vec::new();
            each_order(&mut first.to_vec(), 0, &mut |first| {
                orders.push([first, rest].concat());
            });
            let each = count.1 / orders.len() as i128;
            let each = endgame::BigInt::product(count.0, each);
            found.push((orders, outcome, each));
        })?;
        for (orders, outcome, each) in found {
            for order in &orders {
                say(&format!(
                    "info outcome {of} bag {} outcome {} count {each}",
                    self.tiles_text(order),
                    OUTCOMES[outcome].1,
                ));
            }
        }
        Ok(())
    }

    fn say_peg_tiles(&mut self, word: &str, say: &mut Say<'_>) -> Said<()> {
        let letters = usize::from(self.game_config.alphabet().len());
        let mut by_tile = (0..letters).map(|_| no_orderings()).collect::<Vec<_>>();
        let of = self.with_orderings(word, |first, _, outcome, count| {
            for &tile in first {
                by_tile[usize::from(tile)][outcome].add_product(count.0, count.1);
            }
        })?;
        for (tile, counts) in (0u8..).zip(&by_tile) {
            if counts.iter().any(|count| count.as_f64() > 0.0) {
                let [won, tied, lost] = counts;
                say(&format!(
                    "info pegtile {of} tile {} win {won} draw {tied} loss {lost}",
                    self.tiles_text(&[tile])
                ));
            }
        }
        Ok(())
    }
}

const OUTCOMES: [(u8, &str); 3] = [(b'W', "win"), (b'T', "draw"), (b'L', "loss")];

fn no_orderings() -> [endgame::BigInt; 3] {
    std::array::from_fn(|_| endgame::BigInt::zero())
}

// as Engine::with_orderings; false if the search has not valued the play
fn each_ordering<const LEAN: bool>(
    progress: &mut endgame::PegBagProgress<LEAN>,
    play: &movegen::Play,
    f: &mut impl FnMut(&[u8], &[u8], usize, (&endgame::BigInt, i128)),
) -> bool
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    let Some(outcomes) = (progress.outcomes())
        .find(|(valued, _)| *valued == play)
        .map(|(_, outcomes)| outcomes.to_vec())
    else {
        return false;
    };
    let class = progress.draw_class(play);
    progress.class_orders(class, 0, |at, first, rest, told, deals| {
        let outcome = (OUTCOMES.iter()).position(|(outcome, _)| *outcome == outcomes[at]);
        f(first, rest, outcome.unwrap_or(0), (deals, i128::from(told)));
        true
    });
    true
}

// gives f each different order of tiles, sorted at first, that keeps those
// before at in place
fn each_order(tiles: &mut Vec<u8>, at: usize, f: &mut impl FnMut(&[u8])) {
    if at == tiles.len() {
        f(tiles);
        return;
    }
    for i in at..tiles.len() {
        if i > at && tiles[i] == tiles[i - 1] {
            continue;
        }
        tiles[at..=i].rotate_right(1);
        each_order(tiles, at + 1, f);
        tiles[at..=i].rotate_left(1);
    }
}

fn set_up<M: movegen::Moves, const LEAN: bool>(
    solver: &mut Solver<M, LEAN>,
    state: &game_state::GameState,
) where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    solver.init_players_after_scoreless_turns(
        &state.board_tiles,
        state.players.iter().map(|player| &player.rack[..]),
        state.pass_turns,
        state.zero_turns,
    );
}

// the moves of only (or all) that these lines do not have
fn left_of<'l, M: movegen::Moves, const LEAN: bool>(
    solver: &mut Solver<M, LEAN>,
    turn: u8,
    only: &mut Option<endgame::RootMoves>,
    (left, lines): (&'l mut Option<endgame::RootSteering>, &[Line]),
) -> error::Returns<Option<&'l mut endgame::RootSteering>>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    if left.is_none() {
        let Some(plays) = solver.root_plays(turn, only)? else {
            return Ok(None);
        };
        *left = Some(endgame::RootSteering::new(plays));
    }
    if let Some(left) = left {
        for line in lines {
            left.change(&line.play, endgame::PegBagChange::Remove)?;
        }
    }
    Ok(left.as_mut())
}

// a pre-endgame move's orderings won, a draw half
fn points_of(row: &endgame::PegBagMove) -> f64 {
    (row.adversarial_won_halves.as_ref()).map_or(0.0, |halves| halves.as_f64() / 2.0)
}

fn in_points(score: i32) -> i32 {
    equity::Equity::new(score).descaled().raw()
}

// a play's tiles put on the board it is of
fn place(
    game_config: &game_config::GameConfig,
    board: &mut [u8],
    play: &movegen::Play,
) -> error::Returns<()> {
    if let movegen::Play::Place {
        down,
        lane,
        idx,
        word,
        ..
    } = play
    {
        let strider = game_config.board_layout().dim().lane(*down, *lane);
        for (&tile, i) in word.iter().zip(*idx..) {
            if tile != 0 {
                board[strider.at(i)?] = tile;
            }
        }
    }
    Ok(())
}

struct Times {
    clock: endgame::Clock,
    t0: Duration,
    deadline: Option<Duration>, // the search's
    until: Option<Duration>,    // the step's
}

impl Times {
    fn now(&self) -> Duration {
        (self.clock)()
    }

    fn ms(&self) -> u128 {
        self.now().saturating_sub(self.t0).as_millis()
    }

    fn is_past(&self, time: Option<Duration>) -> bool {
        time.is_some_and(|time| self.now() >= time)
    }

    fn left(&self) -> Option<Duration> {
        let end = match (self.deadline, self.until) {
            (Some(deadline), Some(until)) => Some(deadline.min(until)),
            (deadline, until) => deadline.or(until),
        };
        end.map(|end| end.saturating_sub(self.now()))
    }
}

fn error_line(e: &str) -> String {
    format!("info string error {e}")
}

// a play on board, which is before it, as a move writes it
fn write_move(
    (game_config, written): (&game_config::GameConfig, &alphabet::Alphabet),
    board: &[u8],
    play: &movegen::Play,
    out: &mut String,
) -> Said<()> {
    let read = match play {
        movegen::Play::Exchange { tiles } if tiles.is_empty() => Ok(cgp::Move::Pass),
        movegen::Play::Exchange { tiles } => Ok(cgp::Move::Exchange(tiles.to_vec())),
        movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } => {
            let dim = game_config.board_layout().dim();
            cgp::Place::of_word(dim, board, (*down, *lane, *idx), word).map(cgp::Move::Place)
        }
    };
    read.and_then(|read| read.write(written, out))
        .map_err(said("bad-move"))
}
