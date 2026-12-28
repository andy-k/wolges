// Copyright (C) 2020-2026 Andy Kurnia.

// the shell's session: the state its commands built, and the commands
// themselves, which save writes out and source replays to build the same state
// again

use crate::endgame_watch;
use crate::streams::Streams as _;
use crate::{
    alphabet, census, display, endgame, equity, error, fash, game_config, game_state, infer,
    inferred, klv, kwg, move_filter, move_picker, movegen, notation, opponent, parallelism,
    play_scorer, racks, simmer, text, win_pct, word_anagrams,
};
use crate::{
    game_kind::{Arms, GameKind, ScorerOf, Words},
    movegen::Moves as _,
    play_scorer::Scores as _,
};
use rand::{RngExt, SeedableRng};
use std::io::Write;

mod cgp_line;
mod check;
// the commands as clap reads them
pub mod commands;
mod coordinates;
mod draw_value;
mod evict;
mod hooks;
mod inference;
mod memory;
mod opponent_rack;
mod position;
mod prune;
mod review;
mod rollouts;
mod score;
mod threats;

use commands::Command;

type GameRng = rand_xoshiro::Xoshiro256PlusPlus;
// a game's seed as typed, or drawn whole from the system
pub type GameSeed = crate::streams::Seed<GameRng>;

// what each of a game seed's streams (Streams) is for, apart from the seed's
// own generator, which deals: the positions' seeds, and new --random's
// rotation
enum Stream {
    Positions,
    Rotation,
}

// a whole seed drawn from stream n of seed
fn stream_seed(seed: &GameSeed, n: u64) -> GameSeed {
    let mut bytes = <GameRng as SeedableRng>::Seed::default();
    rand::Rng::fill_bytes(&mut GameRng::from_stream(seed, n), &mut bytes);
    GameSeed::Long(bytes)
}

// the leaves a sim deals the player after the mover: listed, and packed (with
// a given mover's own, sim_leaves)
type SimLeaves = (Vec<(Vec<u8>, f64)>, Vec<simmer::KeptLeaves>);

// how often a long job says how far it has got
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

// the end of a refusal that a nonstandard game would not make
const NONSTANDARD: &str = "(nonstandard on takes it)";

// a move of the game, with: the rack its mover was given before it, if any
// (for a player given, what it was known to hold plus what the move needed,
// exch N needing none);
// whether the mover was given, so that they drew nothing anyone saw; whether
// its exchange was of tiles no one saw (exch N); and what was done to it
// afterward, in order
#[derive(PartialEq)]
struct Turn {
    rack: Option<Vec<u8>>,
    given: bool,
    play: movegen::Play,
    hidden: bool,
    after: Vec<After>,
}

// copied field by field, a copy into a held value made in place
impl Clone for Turn {
    fn clone(&self) -> Self {
        Self {
            rack: self.rack.clone(),
            given: self.given,
            play: self.play.clone(),
            hidden: self.hidden,
            after: self.after.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.rack.clone_from(&source.rack);
        self.given = source.given;
        self.play.clone_from(&source.play);
        self.hidden = source.hidden;
        self.after.clone_from(&source.after);
    }
}

// what can be done to a move after it is played: taking it back as a phony
// (the turn then becomes a pass; the board and the rack are as before it; an
// end declared after it is undone with it, as are racks set); points to its
// player (a challenge's bonus); the game lost by a player on a challenge of
// it; the game declared over (end); a player's rack set (none for a player
// with no tiles); points a player lost for time, at any point of the game,
// counted only in its final scores (below 0 to give them back); points its
// player was given beyond the board's score, or short of it (a misscore); a
// note on it; and points a player lost as a penalty after it (below 0 for
// points given). A taking back leaves time and penalties as they are
#[derive(PartialEq)]
enum After {
    Withdraw,
    Bonus(i32),
    Lose(usize),
    End,
    Rack(usize, Vec<u8>),
    Time(usize, i32),
    Adjust(i32),
    Note(String),
    Penalty(usize, i32),
}

// copied whole, a copy into a held value of the same kind made in place
impl Clone for After {
    fn clone(&self) -> Self {
        match self {
            Self::Withdraw => Self::Withdraw,
            Self::Bonus(a0) => Self::Bonus(*a0),
            Self::Lose(a0) => Self::Lose(*a0),
            Self::End => Self::End,
            Self::Rack(a0, a1) => Self::Rack(*a0, a1.clone()),
            Self::Time(a0, a1) => Self::Time(*a0, *a1),
            Self::Adjust(a0) => Self::Adjust(*a0),
            Self::Note(a0) => Self::Note(a0.clone()),
            Self::Penalty(a0, a1) => Self::Penalty(*a0, *a1),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        match (self, source) {
            (Self::Rack(a0, a1), Self::Rack(b0, b1)) => {
                *a0 = *b0;
                a1.clone_from(b1);
            }
            (Self::Note(a0), Self::Note(b0)) => {
                a0.clone_from(b0);
            }
            (this, source) => *this = source.clone(),
        }
    }
}

// what a challenge of a move costs: under double, the challenger's turn if the
// move stands; under bonus, a number of points to its player if it stands, per
// word challenged or per challenge (single is a bonus of none, shown as +0);
// under minus, a number of points the challenger loses if it stands, as a
// penalty, per word challenged or per challenge; under triple, the game, which
// ends, lost by the challenger if the move stands and by its player (who takes
// it back) if it does not
#[derive(Clone, PartialEq)]
enum ChallengeRule {
    Double,
    Bonus { points: i32, per_word: bool },
    Minus { points: i32, per_word: bool },
    Triple,
}

// no words named: every word it made
struct ChallengeFacts {
    made: Vec<Vec<u8>>,
    invalid: Vec<Vec<u8>>,
    named: Vec<Vec<u8>>,
    exchange: bool,
    forbidden: bool,
    before: game_state::GameState,
}

// in points to the challenger
struct ChallengeSide {
    spread: f64,
    best: f64,
    reply: f64,
}

impl ChallengeSide {
    fn value(&self) -> f64 {
        self.spread + self.best - self.reply
    }
}

// withdrawn: the move's tiles are back on its rack, known
struct ChallengeValues {
    stand: ChallengeSide,
    withdrawn: ChallengeSide,
}

// a challenge naming no words is of every word it made
enum BotPick {
    Play(movegen::Play),
    Challenge(Vec<String>),
    Nothing,
}

impl ChallengeFacts {
    fn counted(&self) -> &[Vec<u8>] {
        if self.named.is_empty() {
            &self.made
        } else {
            &self.named
        }
    }

    fn stands(&self) -> bool {
        !self.forbidden
            && self
                .counted()
                .iter()
                .all(|word| !self.invalid.contains(word))
    }
}

impl Turn {
    // what the turn left on the board, as a play: a phony taken back left
    // nothing, like a pass
    fn played(&self) -> std::borrow::Cow<'_, movegen::Play> {
        if self.withdrawn() {
            std::borrow::Cow::Owned(movegen::Play::Exchange {
                tiles: [][..].into(),
            })
        } else {
            std::borrow::Cow::Borrowed(&self.play)
        }
    }

    fn withdrawn(&self) -> bool {
        self.after.contains(&After::Withdraw)
    }

    // the points its challenges that stood gave its player, if any did
    fn bonus(&self) -> Option<i32> {
        let bonus = |after: &After| match after {
            After::Bonus(points) => Some(*points),
            _ => None,
        };
        self.after
            .iter()
            .filter_map(bonus)
            .reduce(|sum, points| sum + points)
    }

    // the points its player was given beyond the board's score (below 0 for
    // short of it): the misscore's size
    fn adjust(&self) -> i32 {
        let adjust = |after: &After| match after {
            After::Adjust(points) => *points,
            _ => 0,
        };
        self.after.iter().map(adjust).sum()
    }

    // the player who lost the game on a challenge of it
    fn loser(&self) -> Option<usize> {
        self.after.iter().find_map(|after| match after {
            After::Lose(player) => Some(*player),
            _ => None,
        })
    }

    // what was done to it since it was taken back, if it was: all of it, if
    // not
    fn since_withdrawn(&self) -> &[After] {
        let from = self
            .after
            .iter()
            .rposition(|after| *after == After::Withdraw);
        &self.after[from.map_or(0, |at| at + 1)..]
    }

    // the rack it records its mover was known to hold: none for tiles no one
    // saw
    fn known_rack(&self) -> Option<&Vec<u8>> {
        self.rack.as_ref().filter(|_| !self.hidden)
    }

    // whether the game was declared over after it
    fn ended(&self) -> bool {
        self.since_withdrawn().contains(&After::End)
    }

    // the racks set after it, each player's last
    fn shown(&self) -> Vec<(usize, Vec<u8>)> {
        let racks = self
            .since_withdrawn()
            .iter()
            .filter_map(|after| match after {
                After::Rack(player, tiles) => Some((*player, tiles.clone())),
                _ => None,
            });
        last_each(racks.collect())
    }

    // what time cost a player (kept if it is taken back)
    fn time(&self, of: usize) -> i32 {
        (self.after.iter())
            .map(|after| match after {
                After::Time(player, points) if *player == of => *points,
                _ => 0,
            })
            .sum()
    }

    // what penalties after it cost a player (kept if it is taken back)
    fn penalty(&self, of: usize) -> i32 {
        (self.after.iter())
            .map(|after| match after {
                After::Penalty(player, points) if *player == of => *points,
                _ => 0,
            })
            .sum()
    }
}

// what time cost a player over these moves
fn time_of(turns: &[Turn], of: usize) -> i32 {
    turns.iter().map(|turn| turn.time(of)).sum()
}

// the final scores, the time these moves cost each player off them
fn final_after_time(mut final_scores: Vec<i32>, turns: &[Turn]) -> error::Returns<Vec<i32>> {
    for (player, score) in final_scores.iter_mut().enumerate() {
        let lost = time_of(turns, player);
        *score = (equity::Points::new(lost).checked_scaled())
            .and_then(|lost| score.checked_sub(lost.raw()))
            .ok_or("score overflow")?;
    }
    Ok(final_scores)
}

// a row for each player these moves cost time, as the moves list gives it: the
// player's nickname (names, by player), the points lost (+ for points given
// back), and the total left, by scaled score
fn time_rows(rows: &mut Vec<String>, turns: &[Turn], totals: &[i32], names: &[(String, String)]) {
    for (player, total) in totals.iter().enumerate() {
        let spent = time_of(turns, player);
        if spent != 0 {
            rows.push(format!(
                "time: {} {:+} (total {})",
                names[player].0,
                -spent,
                equity::Equity::new(*total).descaled()
            ));
        }
    }
}

// a move as the moves list gives it: whether it is ahead of the one shown, its
// number, its player's number and nickname, their rack as show prints it, its
// coordinate (or Exch., or Pass), its tiles, what it added to its player's
// total, and that total after it, before the penalties after it; what is said
// of it after the total (a challenge's bonus, a misscore, every other word it
// formed, taken back); the words it formed that the lexicon lacks; and its
// rows under it (notes, penalties, and the end of the game)
struct ListedMove {
    ahead: bool,
    number: usize,
    mover: usize,
    player: String,
    rack: String,
    coordinate: String,
    tiles: String,
    score: i32,
    total: i32,
    said: Vec<String>,
    phonies: String,
    under: Vec<String>,
}

impl ListedMove {
    // the printed widths of its columns as the moves list prints them: its
    // number, its player's, the rack, the coordinate, the tiles, the score,
    // and the total
    fn widths(&self) -> [usize; 7] {
        [
            shown_width(self.number),
            printed_width(&self.player),
            printed_width(&self.rack),
            printed_width(&self.coordinate),
            printed_width(&self.tiles),
            shown_width(self.score),
            shown_width(self.total),
        ]
    }
}

// how many characters text prints as: a tile written as several (Catalan's L,
// middle dot, L) counts each, as a width in a format counts them
fn printed_width(text: &str) -> usize {
    text.chars().count()
}

// how many characters a value prints as, counted as it is written
fn shown_width(value: impl std::fmt::Display) -> usize {
    struct Count(usize);
    impl std::fmt::Write for Count {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0 += printed_width(s);
            Ok(())
        }
    }
    let mut count = Count(0);
    // counting fails nowhere, so its result is no error
    let _ = std::fmt::Write::write_fmt(&mut count, format_args!("{value}"));
    count.0
}

// the moves list: a row a move, its columns each padded to its widest entry,
// the moves ahead of the one shown marked ~, and after its total, what is said
// of it; under it, the words it formed that the lexicon lacks, then its other
// rows, in their place under the player column; last, the rows after the last
// move
fn write_move_rows<K: GameKind>(
    out: &mut impl Write,
    moves: &[ListedMove],
    last: &[String],
) -> error::Returns<()> {
    let [wn, wp, wr, wc, wt, ws, wo] = column_widths(moves.iter().map(ListedMove::widths));
    // the mark, the number, and its dot and space
    let indent = " ".repeat(wn + 3);
    for listed in moves {
        let ListedMove {
            number,
            player,
            rack,
            coordinate,
            tiles,
            score,
            total,
            ..
        } = listed;
        let mark = if listed.ahead { '~' } else { ' ' };
        write!(
            out,
            "{mark}{number:>wn$}. {player:<wp$} {rack:<wr$} {coordinate:<wc$} {tiles:<wt$} {score:>ws$} (total {total:>wo$})"
        )?;
        for said in &listed.said {
            write!(out, ", {said}")?;
        }
        writeln!(out)?;
        if !listed.phonies.is_empty() {
            writeln!(out, "{indent}{}: {}", K::INVALID, listed.phonies)?;
        }
        for row in &listed.under {
            writeln!(out, "{indent}{row}")?;
        }
    }
    for row in last {
        writeln!(out, "{indent}{row}")?;
    }
    Ok(())
}

// a note as the moves list has it, a row a line, the later ones indented
fn note_rows(note: &str) -> impl Iterator<Item = String> {
    let starts = std::iter::once("note: ").chain(std::iter::repeat("      "));
    (starts.zip(text::lines(note))).map(|(start, line)| format!("{start}{line}"))
}

// the widest entry of each column of these rows, each entry its printed width
fn column_widths<const N: usize>(rows: impl IntoIterator<Item = [usize; N]>) -> [usize; N] {
    let mut widths = [0; N];
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell);
        }
    }
    widths
}

// of racks set, in the order set, each player's last
fn last_each(racks: Vec<(usize, Vec<u8>)>) -> Vec<(usize, Vec<u8>)> {
    let mut last = Vec::<(usize, Vec<u8>)>::new();
    for (player, tiles) in racks {
        match last.iter_mut().find(|(s, _)| *s == player) {
            Some((_, held)) => *held = tiles,
            None => last.push((player, tiles)),
        }
    }
    last
}

// a thing done at a game's start, before its first move: a rack set for a
// player, or a note on the game
#[derive(PartialEq)]
enum Start {
    Rack(usize, Vec<u8>),
    Note(String),
}

// copied whole, a copy into a held value of the same kind made in place
impl Clone for Start {
    fn clone(&self) -> Self {
        match self {
            Self::Rack(a0, a1) => Self::Rack(*a0, a1.clone()),
            Self::Note(a0) => Self::Note(a0.clone()),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        match (self, source) {
            (Self::Rack(a0, a1), Self::Rack(b0, b1)) => {
                *a0 = *b0;
                a1.clone_from(b1);
            }
            (Self::Note(a0), Self::Note(b0)) => {
                a0.clone_from(b0);
            }
            (this, source) => *this = source.clone(),
        }
    }
}

// a game: the bag dealt from its seed, the racks set and the notes made before
// its first move (in the order done, each player's last rack counting), its
// moves, how many of them the board shows, a rack given to the side to move
// who has not played yet, the lines what-ifs cut away, whether it takes what
// the rules forbid (nonstandard on), the position typed in whole it starts
// from, if any, and the file gcg load read it from or gcg save last wrote it
// to, if any
struct Game {
    seed: GameSeed,
    start: Vec<Start>,
    turns: Vec<Turn>,
    at: usize,
    rack: Option<Vec<u8>>,
    lines: Vec<Line>, // the games what-ifs cut away, each whole
    nonstandard: bool,
    position: Option<position::Position>,
    file: Option<std::path::PathBuf>,
}

// a copy made over another is made in its memory
impl Clone for Game {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            seed: self.seed.clone(),
            start: self.start.clone(),
            turns: self.turns.clone(),
            at: self.at,
            rack: self.rack.clone(),
            lines: self.lines.clone(),
            nonstandard: self.nonstandard,
            position: self.position.clone(),
            file: self.file.clone(),
        }
    }

    #[inline(always)]
    fn clone_from(&mut self, source: &Self) {
        self.seed = source.seed.clone();
        self.start.clone_from(&source.start);
        self.turns.clone_from(&source.turns);
        self.at = source.at;
        self.rack.clone_from(&source.rack);
        self.lines.clone_from(&source.lines);
        self.nonstandard = source.nonstandard;
        self.position.clone_from(&source.position);
        self.file.clone_from(&source.file);
    }
}

// a move the board shows: the board before it, the move, the player that made
// it, each player's rack as it stood then, and whether it was an exchange of
// tiles no one saw
struct ShownMove {
    board_before: Vec<u8>,
    play: movegen::Play,
    player: usize,
    racks: Vec<Vec<u8>>,
    hidden: bool,
}

// a move of a player's as its inference reads it: the board before it, the
// move, whether it was taken back, the watcher's rack, and the tiles the
// watcher put back since the player's move before, if they are known
#[derive(PartialEq)]
struct InferStep<'s> {
    board: std::borrow::Cow<'s, [u8]>,
    play: std::borrow::Cow<'s, movegen::Play>,
    withdrawn: bool,
    watcher: std::borrow::Cow<'s, [u8]>,
    put_back: Vec<u8>,
    known: bool,
}

// a player's moves inferred, with the rules, the lexicon, and the leaves (by
// address), the fuzz, and whether passes are weighed: what the last left (none
// once another player's is inferred), and what it carries to the next, so that
// none is inferred again
struct InferredSteps {
    tables: [usize; 3],
    fuzz: f64,
    weigh_passes: bool,
    steps: Vec<InferStep<'static>>,
    leaves: Option<infer::PackedLeaves>,
    carried: infer::Carried,
}

// a game a what-if cut away: the racks set and the notes made before its first
// move, and its moves
struct Line {
    start: Vec<Start>,
    turns: Vec<Turn>,
}

// copied field by field, a copy into a held value made in place
impl Clone for Line {
    fn clone(&self) -> Self {
        Self {
            start: self.start.clone(),
            turns: self.turns.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.start.clone_from(&source.start);
        self.turns.clone_from(&source.turns);
    }
}

impl Game {
    // the player that moves first: the position's, or player 1
    fn first_turn(&self) -> usize {
        self.position
            .as_ref()
            .map_or(0, |position| position.turn() as usize)
    }

    // drop the moves ahead of those shown, keeping the game as it was as a
    // line to go back to: whole, since a later cut can take away the moves the
    // line followed
    fn cut(&mut self) {
        if self.at < self.turns.len() {
            self.lines.push(Line {
                start: self.start.clone(),
                turns: self.turns.clone(),
            });
            self.turns.truncate(self.at);
        }
    }

    // the rack the move after those shown was played from, where the game
    // records it: what the side to move there holds, given no other
    fn next_rack(&self) -> Option<&Vec<u8>> {
        self.turns.get(self.at).and_then(Turn::known_rack)
    }

    // how many first moves the game shares with a line, which is where they
    // part (none, if they start with different racks set)
    fn branch(&self, line: &Line) -> usize {
        if self.start != line.start {
            return 0;
        }
        self.turns
            .iter()
            .zip(&line.turns)
            .take_while(|(ours, theirs)| ours == theirs)
            .count()
    }
}

// who plays as a player: a person whose racks are dealt; a person whose racks
// are given, never dealt (only what is typed in, or what their moves show); or
// the computer, its racks dealt and hidden, picking its moves as its bot says
// (the picker and settings the leave program takes for a player). The player
// holds its bot, so a player moved moves its bot with it
#[derive(Clone)]
enum PlayerKind {
    Human,
    Given,
    Bot(std::sync::Arc<Bot>), // shared: a move it makes holds it cheaply
}

// a bot as set: its settings, and the files they name, read once as it was set
// (a file changed after is not read again)
struct Bot {
    args: move_picker::BotArgs,
    files: std::sync::Arc<BotFiles>,
}

// a bot's win% table and positional term, read from the files its settings
// name, as the leave program reads a player's
type BotFiles = (
    Option<std::sync::Arc<win_pct::WinPctTable>>,
    Option<move_picker::PositionalTerm>,
);

fn bot_files(bot: &move_picker::BotArgs) -> error::Returns<BotFiles> {
    let win_pct_table = match &bot.win_pct {
        Some(path) => Some(std::sync::Arc::new(win_pct::WinPctTable::from_csv(
            std::fs::File::open(path)?,
        )?)),
        None => None,
    };
    let positional = match &bot.positional {
        Some(path) => Some(move_picker::PositionalTerm::parse(
            &std::fs::read_to_string(path)?,
        )?),
        None => None,
    };
    Ok((win_pct_table, positional))
}

// the rules a session plays by stay for its whole life; a lexicon and leaves
// are held by share (a file is read once, by its path, and its anagram tables
// are built once), as is each sim and solver that uses them, so that either
// can be kept between commands and evict gives back what nothing uses

// a flag one thread raises and others read, each holding a share of it
pub type Flag = std::sync::Arc<std::sync::atomic::AtomicBool>;

// an endgame solver the shell keeps for a lexicon, made at its first use
type AnySolver<M, const LEAN: bool, const TWO_PLAYERS: bool> =
    endgame::EndgameSolver<'static, kwg::Node24, kwg::Node24, LEAN, M, TWO_PLAYERS>;

type KeptBy<T> = fash::MyHashMap<std::path::PathBuf, T>;

trait KeptSolvers<M: movegen::Moves, const LEAN: bool>: Sized
where
    endgame::Arm<LEAN>: Arms<M>,
{
    fn kept<'k>(
        two: &'k mut KeptBy<AnySolver<M, LEAN, true>>,
        any: &'k mut KeptBy<AnySolver<M, LEAN, false>>,
    ) -> &'k mut KeptBy<Self>;
}

impl<M: movegen::Moves, const LEAN: bool> KeptSolvers<M, LEAN> for AnySolver<M, LEAN, true>
where
    endgame::Arm<LEAN>: Arms<M>,
{
    fn kept<'k>(
        two: &'k mut KeptBy<AnySolver<M, LEAN, true>>,
        _: &'k mut KeptBy<AnySolver<M, LEAN, false>>,
    ) -> &'k mut KeptBy<Self> {
        two
    }
}

impl<M: movegen::Moves, const LEAN: bool> KeptSolvers<M, LEAN> for AnySolver<M, LEAN, false>
where
    endgame::Arm<LEAN>: Arms<M>,
{
    fn kept<'k>(
        _: &'k mut KeptBy<AnySolver<M, LEAN, true>>,
        any: &'k mut KeptBy<AnySolver<M, LEAN, false>>,
    ) -> &'k mut KeptBy<Self> {
        any
    }
}

// what an endgame command solved: the rules and the lexicon (by address), the
// position shown (the board, each rack sorted, the bag sorted, the scores,
// whose turn, the scoreless turns, and the exchanges made), and whose racks
// are given
struct EndgameOf {
    tables: [usize; 2],
    board: Vec<u8>,
    racks: Vec<Vec<u8>>,
    bag: Vec<u8>,
    scores: Vec<i32>,
    turn: u8,
    scoreless: [u16; 2],
    exchanges: Vec<i16>,
    given: Vec<bool>,
}

impl EndgameOf {
    // whether it is of the same position as other, field by field
    fn same_as(&self, other: &Self) -> bool {
        self.tables == other.tables
            && self.board == other.board
            && self.racks == other.racks
            && self.bag == other.bag
            && self.scores == other.scores
            && self.turn == other.turn
            && self.scoreless == other.scoreless
            && self.exchanges == other.exchanges
            && self.given == other.given
    }
}

// a search with tiles in the bag, with the move it values (none: the best
// move), as sim add takes one
type PlayedSearch<const LEAN: bool> =
    (Option<(movegen::Play, bool)>, endgame::PegBagProgress<LEAN>);

// an endgame command's solves, kept to go on with when the same position is
// solved again: what they were of, and with tiles in the bag their searches.
// The solver is kept as they left it, its table and a pass a limit stopped
// with it
struct KeptEndgame<const LEAN: bool>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    of: EndgameOf,
    searches: Vec<PlayedSearch<LEAN>>,
    steer: Steer,
    first_moves: endgame::FirstMoves, // with the bag empty, endgame moves's
    orders: Vec<endgame::PegOrderResults>, // each move's, endgame orders's
}

// how an endgame command's solves steer the side to move's first moves: the
// only ones searched (none: every one), the ones searched first, in order, the
// changes to make before the next solve (add, remove, pause, resume), and with
// the bag empty, the first moves as steered so far
struct Steer {
    only: Option<Vec<movegen::Play>>,
    first: Vec<movegen::Play>,
    changes: Vec<(movegen::Play, endgame::PegBagChange)>,
    roots: Option<endgame::RootSteering>,
}

impl Default for Steer {
    #[inline(always)]
    fn default() -> Self {
        Self {
            only: None,
            first: Vec::new(),
            changes: Vec::new(),
            roots: None,
        }
    }
}

// how a job in the background says a line above the prompt: through
// main_shell's line editor
pub type Printer = std::sync::Arc<std::sync::Mutex<dyn FnMut(String) -> error::Returns<()> + Send>>;

// the inference each inference job holds (infer show's, or infer import's), by
// the job's number, for threats and reply to take as inferred N
type Inferences =
    std::sync::Arc<std::sync::Mutex<fash::MyHashMap<usize, crate::inferred::Inferred>>>;

// what a job does: a sim, an endgame (with tiles in the bag, a pre-endgame), a
// threats question, an inference, a gcg load from the web, or a bot's move at
// the game's end, as ps names it
pub enum Work {
    Sim,
    Endgame,
    Threats,
    Infer,
    GcgLoad,
    Bot,
}

impl Work {
    fn kind(&self) -> &'static str {
        match self {
            Work::Sim => "sim",
            Work::Endgame => "endgame",
            Work::Threats => "threats",
            Work::Infer => "infer",
            Work::GcgLoad => "gcg load",
            Work::Bot => "bot",
        }
    }
}

// what main_shell hears while it waits: a line read, a job's thread ended (the
// job's number, and which of its threads), or Ctrl+C
pub enum Event {
    Read(rustyline::Result<String>),
    Done(usize, u64),
    Interrupt,
}

// a job: its number, what it does, the position it is of (as ps says it, and
// as an endgame command keeps it), how far it has got (its session says, as it
// runs), whether a stop says nothing, the line it runs and its command (none
// before its first), its session's pause flag, its session's flag that lets a
// bot job go, when it is to be stopped (timeout), whether it was stopped,
// the threads it runs on, which thread it last ran on (counted by its
// session's spawned), and its session, on its thread or held
struct JobSlot<K: GameKind, const LEAN: bool>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    number: usize,
    kind: &'static str,
    at: String,
    of: EndgameOf,
    how_far: std::sync::Arc<std::sync::Mutex<String>>,
    hush: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ran: Option<(String, Command)>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    dropped: Flag,
    deadline: Option<std::time::Instant>,
    stopped: bool,
    threads: usize,
    spawn: u64,
    run: Option<JobRun<K, LEAN>>,
}

// a job's thread, which gives back its session and the error it ended with
type JobThread<K, const LEAN: bool> =
    std::thread::JoinHandle<(Box<Session<K, LEAN>>, Option<String>)>;

enum JobRun<K: GameKind, const LEAN: bool>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    Running(JobThread<K, LEAN>),
    Held(Box<Session<K, LEAN>>),
}

// whether a job's thread runs, not held by pause (a bot job's waits so)
fn runs<K: GameKind, const LEAN: bool>(job: &JobSlot<K, LEAN>) -> bool
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    matches!(job.run, Some(JobRun::Running(_))) && !job.stopped
}

// the job of the bot to move at the game's end: its number (none where no bot
// is to move there), and the end it is of: the game shown at its end, the
// players, whose racks are given, and the tables (by address)
struct BotJob {
    number: Option<usize>,
    game: Game,
    players: Vec<PlayerKind>,
    given: Vec<bool>,
    tables: [usize; 3],
}

// a bot job's thread waiting where pause stopped it, its work kept, till fg
// sets it going (pause no longer raised) or it is let go: whether it was
fn held(pause: &std::sync::atomic::AtomicBool, dropped: &std::sync::atomic::AtomicBool) -> bool {
    let seq_cst = std::sync::atomic::Ordering::SeqCst;
    while pause.load(seq_cst) && !dropped.load(seq_cst) {
        std::thread::park();
    }
    dropped.load(seq_cst)
}

// what a command says: to the terminal, or above the prompt while it shows, a
// line at a time
pub struct Out {
    printer: Option<Printer>,
    text: String,
}

impl Write for Out {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let Some(printer) = &self.printer else {
            return std::io::stdout().write(buf);
        };
        self.text.push_str(&String::from_utf8_lossy(buf));
        if let Some(end) = self.text.rfind('\n') {
            let rest = self.text.split_off(end + 1);
            let lines = std::mem::replace(&mut self.text, rest);
            print_on(printer, lines).map_err(std::io::Error::other)?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match &self.printer {
            Some(printer) if !self.text.is_empty() => {
                print_on(printer, std::mem::take(&mut self.text)).map_err(std::io::Error::other)
            }
            Some(_) => Ok(()),
            None => std::io::stdout().flush(),
        }
    }
}

impl Drop for Out {
    fn drop(&mut self) {
        // a line left unended, said as the command ends; nowhere to say a
        // failure
        self.flush().ok();
    }
}

// the commands that built a session, in one String, each ending where ends
// says, so that a command logged only grows them, and the file save last wrote
// them to, if any
#[derive(Default)]
struct Log {
    text: String,
    ends: Vec<usize>,
    file: Option<std::path::PathBuf>,
}

impl Log {
    #[inline(always)]
    fn push(&mut self, line: &str) {
        self.text.push_str(line);
        self.ends.push(self.text.len());
    }

    // its first n commands, the rest dropped
    fn truncate(&mut self, n: usize) {
        self.ends.truncate(n);
        self.text.truncate(self.ends.last().copied().unwrap_or(0));
    }

    // none, its buffers kept for the next
    #[inline(always)]
    fn clear(&mut self) {
        self.text.clear();
        self.ends.clear();
    }

    #[inline(always)]
    fn lines(&self) -> impl Iterator<Item = &str> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(from, &to)| &self.text[from..to])
    }
}

// the last list of moves shown: the position it was of, by the rules, the
// lexicon, and the leaves (their addresses), the board, the side to move, its
// rack, the tiles in the bag, and the exchanges it has made
struct Listed {
    tables: [usize; 3],
    board: Vec<u8>,
    turn: u8,
    rack: Vec<u8>,
    bag: usize,
    exchanges: i16,
}

// the readers of a play's tiles and an exchange's, of the rules' alphabet, and
// whether it reads them as typed
struct Readers {
    plays: alphabet::AlphabetReader,
    racks: alphabet::AlphabetReader,
    as_typed: bool,
}

impl Readers {
    #[inline(always)]
    fn new(game_config: &game_config::GameConfig) -> Self {
        Self {
            plays: alphabet::AlphabetReader::new_for_plays(game_config.alphabet()),
            racks: alphabet::AlphabetReader::new_for_racks(game_config.alphabet()),
            as_typed: game_config.alphabet().reads_as_typed(),
        }
    }

    // a place move's word as typed, in the form the plays reader reads (a real
    // tile in capitals, a blank small): a tile after / or ? is a blank; the
    // other letters are real tiles where none of them is a capital, else as
    // typed (a small one a blank)
    fn typed_word(&self, word: &str) -> String {
        if self.as_typed {
            return word.to_string();
        }
        // each piece of the word, and whether it is a blank marked so
        let mut pieces = Vec::<(&str, bool)>::new();
        let mut rest = word;
        while let Some(c) = rest.chars().next() {
            let after = &rest[c.len_utf8()..];
            if matches!(c, '/' | '?') && !after.is_empty() {
                // the tile marked, as long as the reader reads it
                let upper = after.to_uppercase();
                let chars = (self.plays.next_tile(upper.as_bytes(), 0))
                    .map_or(1, |(_, end)| upper[..end].chars().count());
                let end = (after.char_indices().nth(chars)).map_or(after.len(), |(at, _)| at);
                pieces.push((&after[..end], true));
                rest = &after[end..];
            } else {
                pieces.push((&rest[..c.len_utf8()], false));
                rest = after;
            }
        }
        let capitals =
            (pieces.iter()).any(|(text, blank)| !blank && text.chars().any(char::is_uppercase));
        (pieces.iter())
            .map(|&(text, blank)| match (blank, capitals) {
                (true, _) => text.to_lowercase(),
                (false, true) => text.to_string(),
                (false, false) => text.to_uppercase(),
            })
            .collect()
    }

    // a place move's word as typed, read into v as read_place_word reads it
    fn place_word(
        &self,
        board_tiles: &[u8],
        dim: &crate::matrix::Dim,
        coord: &notation::Coord,
        word: &str,
        v: &mut Vec<u8>,
    ) -> error::Returns<()> {
        let word = self.typed_word(word);
        notation::read_place_word(&self.plays, board_tiles, dim, coord, &word, v)?;
        Ok(())
    }

    // tiles typed as a rack (rack, known, unseen, kept) or an exchange, read
    // into v: letters of either case real tiles, ? or / a blank
    fn typed_tiles(&self, tiles: &str, v: &mut Vec<u8>) -> error::Returns<()> {
        if self.as_typed {
            return self.racks.set_word(tiles, v);
        }
        self.racks
            .set_word(&tiles.replace('/', "?").to_uppercase(), v)
    }
}

type Vocabs = (movegen::Vocab<kwg::Node24>, movegen::Vocab<kwg::Node24>);

// the vocabularies built, by the lexicon's path, then the rules' address
type VocabsBuilt = fash::MyHashMap<std::path::PathBuf, fash::MyHashMap<usize, Vocabs>>;
type Graph = std::sync::Arc<kwg::Kwg<kwg::Node24>>;

// leaves as klv read them: their file, and the rack table's read with them
#[derive(Clone, PartialEq, Eq, Hash)]
enum RackSource {
    File(std::path::PathBuf),
    Build,
}

type KlvRead = (std::path::PathBuf, Option<RackSource>);

fn rack_source(file: &Option<std::path::PathBuf>, build: bool) -> Option<RackSource> {
    file.clone()
        .map(RackSource::File)
        .or(build.then_some(RackSource::Build))
}

// the leaves of none (klv -), read from no file
fn no_leaves() -> KlvRead {
    ("-".into(), None)
}

// the players' countdowns, and whether they are held
struct Clock {
    timers: crate::game_timers::GameTimers,
    paused: bool,
    mover: i8,                   // the player to move as of the last look, -1 for none
    increment_ms: i64,           // what a player gains on finishing a turn
    turn_ms: Option<i64>,        // each turn's allowance, where there is a bank
    bank_ms: Vec<i64>,           // each player's, drawn on past the turn's allowance
    penalty: Option<(u32, i64)>, // points, and the milliseconds each is for
    max_over_ms: Option<i64>,    // the overtime past which a player loses
    loss_at_zero: bool,          // whether a player loses on reaching zero
    began: Vec<(i64, i64)>,      // each player's time and bank as their turn began
    last: Option<usize>,         // the player of the latest move on this clock
}

impl Clock {
    // a clock with no time, held, for the players with mover to move
    fn new(players: usize, mover: i8) -> Self {
        Self {
            timers: crate::game_timers::GameTimers::new(players as u8),
            paused: false,
            mover,
            increment_ms: 0,
            turn_ms: None,
            bank_ms: Vec::new(),
            penalty: None,
            max_over_ms: None,
            loss_at_zero: false,
            began: vec![(0, 0); players],
            last: None,
        }
    }

    // player i's turn begins now: the time and bank it began with are kept
    fn begin(&mut self, i: usize) {
        let bank = self.bank_ms.get(i).copied().unwrap_or(0);
        self.began[i] = (self.timers.clocks_ms[i], bank);
    }

    // player i's time as the clock command says it: the time left, the bank,
    // and where there are overtime rules, the overtime used, the penalty it
    // has come to (never applied to a score), and whether it loses on time
    fn said(&self, i: usize, now: std::time::Instant) -> error::Returns<String> {
        let (main, bank) = self.left(i, now)?;
        let mut text = clock_time_text(main);
        if let Some(bank) = bank {
            text = format!("{text} bank {}", clock_time_text(bank));
        }
        let over = bank.unwrap_or(main).min(0).unsigned_abs();
        if self.penalty.is_some() || self.max_over_ms.is_some() {
            text = format!("{text} over {}", clock_time_text(i64::try_from(over)?));
        }
        if let Some((points, unit)) = self.penalty {
            let owed = over
                .div_ceil(unit.unsigned_abs())
                .saturating_mul(u64::from(points));
            text = format!("{text} penalty {owed}");
        }
        let pool = bank.unwrap_or(main);
        if self.loss_at_zero && pool <= 0
            || self
                .max_over_ms
                .is_some_and(|max| over > max.unsigned_abs())
        {
            text.push_str(" loses on time");
        }
        Ok(text)
    }

    // the milliseconds until player i's clock next changes state: the turn
    // allowance ending (the bank starts to be used), the time reaching zero
    // (overtime starts, or a loss at zero), each step of the penalty (a minute
    // or a second, or part of one, more), and the maximum overtime passed (a
    // loss); zero or less where the change is now or has been, and none where
    // no change is ahead
    fn deadline(&self, i: usize, now: std::time::Instant) -> error::Returns<Option<i64>> {
        let (main, bank) = self.left(i, now)?;
        if self.turn_ms.is_some() && main > 0 {
            return Ok(Some(main));
        }
        let pool = bank.unwrap_or(main);
        if pool > 0 {
            return Ok(Some(pool));
        }
        if self.loss_at_zero {
            return Ok(Some(pool));
        }
        let over = pool.saturating_neg();
        let max = self.max_over_ms.map(|max| max.saturating_sub(over));
        let step = self.penalty.map(|(_, unit)| (unit - over % unit) % unit);
        Ok(max.into_iter().chain(step).min())
    }

    // player i's time left: the main time (or the turn's allowance, none
    // once it is spent), and the bank, drawn on past the allowance
    fn left(&self, i: usize, now: std::time::Instant) -> error::Returns<(i64, Option<i64>)> {
        let main = self.timers.get_timer_as_at(now, i)?;
        Ok(match self.bank_ms.get(i) {
            Some(&bank) if main < 0 => (0, Some(bank.saturating_add(main))),
            Some(&bank) => (main, Some(bank)),
            None => (main, None),
        })
    }
}

// a clock's time as the milliseconds its timers hold
fn clock_ms(ms: u64) -> error::Returns<i64> {
    i64::try_from(ms).map_err(|_| "too many seconds".into())
}

// a clock's milliseconds as a time: tenths of a second (MM:SS.t) up to ten
// seconds left, rounded up, and below zero for under a second past it,
// rounded down; else whole seconds, rounded up where time is left and down
// past zero, as MM:SS, HH:MM:SS from an hour, and D:HH:MM:SS from a day; a
// minus sign leads a time past zero
fn clock_time_text(ms: i64) -> String {
    let sign = if ms < 0 { "-" } else { "" };
    let past = ms.unsigned_abs();
    if ms >= 0 && past <= 10000 || ms < 0 && past < 1000 {
        let tenths = if ms >= 0 {
            past.div_ceil(100)
        } else {
            past / 100
        };
        return format!(
            "{sign}{:02}:{:02}.{}",
            tenths / 600,
            tenths / 10 % 60,
            tenths % 10
        );
    }
    let s = if ms >= 0 {
        past.div_ceil(1000)
    } else {
        past / 1000
    };
    let (d, h, m, s) = (s / 86400, s / 3600 % 24, s / 60 % 60, s % 60);
    match (d, h) {
        (0, 0) => format!("{sign}{m:02}:{s:02}"),
        (0, _) => format!("{sign}{h:02}:{m:02}:{s:02}"),
        _ => format!("{sign}{d}:{h:02}:{m:02}:{s:02}"),
    }
}

pub struct Session<K: GameKind = Words, const LEAN: bool = false>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    game_config: std::sync::Arc<game_config::GameConfig>,
    spare_state: std::cell::Cell<Option<game_state::GameState>>, // next deal's
    played_line: String,       // the command line a computer's play is run as
    challenged: movegen::Play, // the move a challenge's values, or gen's marks, are of
    challenge_tiles: Vec<u8>,  // the tiles that move placed
    challenge_kept: infer::PackedLeaves, // those, as the leave known held
    played_words: Vec<String>, // that command's words, kept from play to play
    spare_unseen: std::cell::Cell<Vec<u8>>, // the unseen tiles last shown
    game_before: Option<Game>, // the game before the last change
    game_spare: Option<Game>,  // the game a given player's move may restore
    spare_shown: Vec<ShownMove>, // the boards and racks for the next rebuild
    readers: Readers,          // the rules' alphabet's, made with the rules
    play_tiles: Vec<u8>,       // a play's tiles as read, for the next
    kwg: Option<(std::path::PathBuf, Graph, Graph)>, // path, played, read
    klv: std::sync::Arc<klv::Klv<kwg::Node24>>,
    kwgs_read: fash::MyHashMap<std::path::PathBuf, std::sync::Arc<kwg::Kwg<kwg::Node24>>>,
    graphs_made: fash::MyHashMap<(std::path::PathBuf, bool), (Graph, Graph)>,
    run_letters_found: fash::MyHashMap<usize, kwg::RunBits>, // by kwg address
    klvs_read: fash::MyHashMap<KlvRead, std::sync::Arc<klv::Klv<kwg::Node24>>>,
    vocabs_built: std::cell::RefCell<VocabsBuilt>,
    endgame_solvers: KeptBy<AnySolver<K::Moves, LEAN, true>>, // by lexicon path
    players_endgame_solvers: KeptBy<AnySolver<K::Moves, LEAN, false>>,
    infer_tables: Option<(usize, infer::InferTables)>, // built when used
    bot_leaves: Option<KeptBotLeaves>,                 // built when used
    game: Option<Game>,
    state: game_state::GameState,
    moves_shown: Vec<ShownMove>,
    final_scores: Option<Vec<i32>>,
    game_over: bool,      // whether the game's last move ends it
    loser: Option<usize>, // the player that lost the game on a challenge
    move_generator: K::Moves,
    infer_generator: K::Moves,
    hooks: Vec<crate::hooks::Hook>, // the last hooks listed, for the next
    score_state: Option<game_state::GameState>, // score's, for a player given
    score_words: (Vec<u8>, Vec<usize>), // score's missing words, each's end
    pruning: (Vec<crate::bites::Bites>, crate::build::Builder), // prune's
    threats: Option<threats::HeldThreats<K::Moves>>, // the last threats question asked
    threats_room: Option<crate::threats::ThreatsRoom<K::Moves>>,
    draw_value: Option<draw_value::DrawValueHeld>,
    infer_fuzz: f64,    // how fast inferred racks grow unlikely
    weigh_passes: bool, // whether an inference weighs a pass too
    inferred_steps: Vec<Option<InferredSteps>>, // by the player who moved
    infer_scratch: inference::InferScratch,
    play_scorer: ScorerOf<K>,
    sim: Option<rollouts::ShellSim<K::Moves, LEAN>>, // of the position shown; a change ends it
    sim_generator: Option<K::Moves>,                 // its field's
    sim_kept: Option<rollouts::KeptSim<K::Moves, LEAN>>, // an ended sim, for the next
    sim_made_for: [usize; 4],                        // the sim's tables, by address
    players: Vec<PlayerKind>,                        // as many as the rules say
    racks_given: Vec<bool>,                          // by player, whether its rack is given
    names: Vec<(String, String)>,                    // a player's nickname and full name
    default_names: Vec<(String, String)>,            // a new game's names
    challenge_rule: ChallengeRule,
    public_view: bool, // a sim's inference knows neither rack, as an annotator
    peg: PegSettings,  // how an endgame searches with tiles in the bag
    sim_endgame: Option<simmer::EndgameSearch>, // set by sim endgame
    sim_emptying: Option<simmer::EmptyingSearch>, // set by sim emptying
    sim_exact: bool,   // set by sim exact
    sim_split: usize,  // set by sim split
    sim_replies: bool, // set by sim replies
    sim_cut_bingo: Option<(std::num::NonZeroUsize, Option<f64>)>, // cutbingo
    printing: bool,    // false while a file's game is read in
    saved: Line,       // the game last saved or loaded, for exit
    log: Log,
    quiet: bool, // no progress printed while a sim or a solve runs
    memory: Option<endgame::MemoryLimit>, // an endgame solve's memory cap
    sim_memory: Option<endgame::MemoryLimit>, // a sim's memory cap
    table_reserve: usize, // the bytes an endgame's table starts with
    reserve_typed: bool, // a reserve typed since the last solve, to size it
    kept_endgame: Option<KeptEndgame<LEAN>>, // the last endgame's, to go on with
    pause: Flag, // stops a job's step
    dropped: Flag, // a bot job's move no longer wanted
    bot_pick: Option<BotPick>, // a bot job's pick, once made
    bot_job: Option<BotJob>, // the job of the bot to move at the game's end
    bot_job_kept: Option<BotJob>, // one let go, its memory for the next
    pass_stop: Flag, // a solve's, at a pass
    pass_ended: Flag, // a pass ended there
    printer: Option<Printer>, // main_shell's, for a job's lines
    jobs: Vec<JobSlot<K, LEAN>>,
    spawned: u64,                       // the job threads started
    current: Option<usize>,             // the job sim and endgame commands act on (fg)
    next_job: usize,                    // the number the next job takes
    spares: Vec<Box<Session<K, LEAN>>>, // the sessions of jobs killed, for the next
    events: std::sync::mpsc::Sender<Event>,
    inbox: std::sync::mpsc::Receiver<Event>,
    live: bool,           // whether the prompt shows, so that lines go above it
    clock: Option<Clock>, // the players' clocks, once set
    how_far: std::sync::Arc<std::sync::Mutex<String>>, // a job's, ps reads it
    imported: Option<crate::inferred::Inferred>, // infer import's last
    fetched: Option<Vec<u8>>, // the GCG file a gcg load job fetched, to load
    job_number: Option<usize>, // the job this session runs, if it runs one
    inferences: Inferences, // each inference job's, shared by every job
    hush: std::sync::Arc<std::sync::atomic::AtomicBool>, // a stop says nothing
    sim_left: u64,        // the iterations the last sim run stopped short of
    kibitz: Option<usize>, // how many of a rack's moves to list once known
    listed: Option<Listed>, // the last list of moves shown
    listed_moves: Vec<(movegen::Play, bool)>, // as sim add holds each
    preset_parts: PresetParts, // the rules' tiles and board, as named
    words_session: Option<Box<Session<K, LEAN>>>, // gcg words' own, kept for the next
    flipped: std::sync::Arc<std::sync::atomic::AtomicBool>, // jobs share it
    flipped_set: bool,    // said by a command or a flag, over a preset's
    infer_until: Option<std::time::Instant>, // a bot's, to be done by
    threads: usize,       // what a sim, an inference, and a pre-endgame run on
    line_words: [LineWords; 2], // read's words as it rewrites them
    line_runs: Vec<commands::MoveRun>, // read's runs of words naming moves
    commands: commands::Shared, // the commands read reads a line's words as
    kept_scratch: infer::PackedLeaves, // kept_leaves_into's, kept for the next
    shown_kept: String,   // a move's text as shown, kept for the next
    play_text: String,    // a play's text, kept for the next
    anagram_kept: (Vec<u8>, word_anagrams::Walker), // anagram's rack and walk
    leaves_kept: LeavesKept, // value-'s and value+'s, kept for the next
}

// what value- and value+ keep for the next: the rack, the walk, and the leaves
// found, as their tiles end to end and each one's index and range there
type LeavesKept = (
    Vec<u8>,
    word_anagrams::Walker,
    Vec<u8>,
    Vec<(u32, std::ops::Range<usize>)>,
);

// what a move keeps of the rack (- for nothing), in the rack's order, and that
// leave's own value in the leave values read, as gen lists it beside the move:
// "LE +2.614"; the value whatever the bag holds, so a leave reads the same in
// every line
fn kept_text<'a, S: play_scorer::Scores>(
    alphabet: &'a alphabet::Alphabet,
    klv: &'a klv::Klv<kwg::Node24>,
    rack: &'a [u8],
    play: &'a movegen::Play,
) -> KeptText<'a, S> {
    KeptText {
        scorer: std::marker::PhantomData,
        alphabet,
        klv,
        rack,
        play,
    }
}

struct KeptText<'a, S> {
    scorer: std::marker::PhantomData<S>,
    alphabet: &'a alphabet::Alphabet,
    klv: &'a klv::Klv<kwg::Node24>,
    rack: &'a [u8],
    play: &'a movegen::Play,
}

impl<S: play_scorer::Scores> std::fmt::Display for KeptText<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // a count a tile: the file formats number at most 64 tiles
        let mut taken = [0u8; 64];
        let mut take = |tile: u8| {
            if let Some(count) = taken.get_mut(tile as usize) {
                *count = count.saturating_add(1);
            }
        };
        match self.play {
            movegen::Play::Exchange { tiles } => tiles.iter().for_each(|&tile| take(tile)),
            movegen::Play::Place { word, .. } => (word.iter())
                .filter(|&&tile| tile != 0)
                .for_each(|&tile| take(S::held_tile(tile))),
        }
        // the rack's tiles less the first of each taken
        let mut tally = [0u8; 64];
        let tally = &mut tally[..self.alphabet.len() as usize];
        let mut skipped = [0u8; 64];
        let mut kept = None;
        for &tile in self.rack {
            let at = tile as usize;
            if skipped.get(at) < taken.get(at) {
                skipped[at] += 1;
                continue;
            }
            if let Some(count) = tally.get_mut(at) {
                *count = count.saturating_add(1);
            }
            let label = self.alphabet.of_rack(tile).ok_or(std::fmt::Error)?;
            match kept.replace("") {
                None if label == "-" => kept = Some(label),
                Some("-") => write!(f, "-{label}")?,
                _ => f.write_str(label)?,
            }
        }
        match kept {
            None => f.write_str("-")?,
            Some("-") => f.write_str("[-]")?,
            Some(_) => {}
        }
        write!(
            f,
            " {:+.3}",
            self.klv.leave_value_from_tally(tally).as_f64()
        )
    }
}

// whether a move places as many tiles as a whole rack holds
fn takes_whole_rack(play: &movegen::Play, rack_size: u8) -> bool {
    match play {
        movegen::Play::Exchange { .. } => false,
        movegen::Play::Place { word, .. } => {
            word.iter().filter(|&&tile| tile != 0).count() == usize::from(rack_size)
        }
    }
}

// how a move stands among the moves from its rack, by equity (ranked): its
// rank, of how many moves where the generator gave them all, the best's equity
// less its own, how the best compares with it, the best with its leave, and
// its own equity
struct Ranked {
    rank: usize,
    of: Option<usize>,
    gap: f64,
    best_is: std::cmp::Ordering,
    best_text: String,
    best_bingo: bool, // whether the best takes a whole rack
    equity: f64,
}

// a line of the game's, with its article
fn a_line<K: GameKind>() -> String {
    let vowel = K::LINE.starts_with(['a', 'e', 'i', 'o', 'u']);
    format!("{} {}", if vowel { "an" } else { "a" }, K::LINE)
}

// a file name from a home directory, as the path it names: ~ alone, or ~ and a
// separator and the rest, from the home directory; ~user the same, from that
// user's. None for every other name, and for a home not found (an unknown
// user, or any ~user on Windows), the name then left as typed
pub fn home_path(name: impl AsRef<std::ffi::OsStr>) -> Option<std::path::PathBuf> {
    let mut parts = std::path::Path::new(name.as_ref()).components();
    let std::path::Component::Normal(first) = parts.next()? else {
        return None;
    };
    let home = match first.to_str()?.strip_prefix('~')? {
        "" => std::env::home_dir()?,
        user => user_home(user)?,
    };
    let rest = parts.as_path();
    Some(if rest.as_os_str().is_empty() {
        home
    } else {
        home.join(rest)
    })
}

// a user's home directory, as the user database (getpwnam_r) gives it
#[cfg(unix)]
fn user_home(user: &str) -> Option<std::path::PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(user).ok()?;
    // the buffer for the entry's strings starts at the size the system
    // suggests (one byte if it suggests none), doubling while getpwnam_r says
    // it is too small; safety: sysconf only reads the setting it is asked for
    let suggested = unsafe { libc::sysconf(libc::_SC_GETPW_R_SIZE_MAX) };
    let mut size = usize::try_from(suggested)
        .ok()
        .filter(|&size| size > 0)
        .unwrap_or(1);
    loop {
        let mut entry = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut buf = vec![0 as libc::c_char; size];
        let mut found = std::ptr::null_mut();
        // safety: name is a string that ends in a zero byte, entry and found
        // are valid to write, and buf is valid to write for the length given;
        // getpwnam_r writes only through these
        let error = unsafe {
            libc::getpwnam_r(
                name.as_ptr(),
                entry.as_mut_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut found,
            )
        };
        match error {
            0 if found.is_null() => return None,
            0 => {}
            libc::ERANGE => {
                size = size.checked_mul(2)?;
                continue;
            }
            _ => return None,
        }
        // safety: on success found points at entry, which getpwnam_r filled,
        // its strings each ending in a zero byte in buf; entry and buf outlive
        // this block, and pw_dir is checked not null before it is read
        let dir = unsafe {
            let dir = (*found).pw_dir;
            (!dir.is_null()).then(|| std::ffi::CStr::from_ptr(dir).to_bytes().to_vec())
        };
        return dir.map(|dir| std::ffi::OsStr::from_bytes(&dir).into());
    }
}

// on Windows, ~user names no home: it is left as typed
#[cfg(not(unix))]
fn user_home(_user: &str) -> Option<std::path::PathBuf> {
    None
}

// a help row's text as help shows it: SEED_FORMS in it said as what a seed may
// be, as new and the rest read one
pub fn help_text(what: &str) -> std::borrow::Cow<'_, str> {
    match what.contains("SEED_FORMS") {
        true => what.replace("SEED_FORMS", &GameSeed::forms()).into(),
        false => what.into(),
    }
}

// help's sections, each its heading and its rows, each command as it is typed
// and what it does
pub const COMMANDS: &[(&str, &[(&str, &str)])] = &[
    (
        "Game and rules",
        &[
            (
                "kwg FILE",
                "use the word graph in FILE (a kwg or a kad, for any rules)",
            ),
            (
                "klv FILE [RACKS] [--krt-build]",
                "use the leave values in FILE (a klv2), or none for -; with RACKS, the rack table they make (leave racks), or with --krt-build, that table made from them",
            ),
            (
                "preset NAME [flags]",
                "play by a bundled preset's rules (tiles, board, rack size, ...), ending the game; each flag replaces a part of it, as in the programs' game options: --tiles NAME or --tiles-file FILE, --board NAME or --board-file FILE, and a flag for each rules key of a preset file, taking its values (--rules classic|jumbled|woadwage|jumbled-woadwage, --rack-size N, ...; a key a file sets to yes or no a switch, given for yes and with no- for no: --going-out-doubles, --no-going-out-doubles; preset --help lists them all)",
            ),
            (
                "preset --file FILE [flags]",
                "play by the rules of FILE, a preset file read as the line runs and never again (an edit of it plays only once preset --file reads it again), as preset NAME plays by a bundled preset's, with the same flags",
            ),
            (
                "preset FLAGS",
                "change only the parts of the rules played by that the flags give, as preset NAME takes them, keeping the rest, ending the game",
            ),
            (
                "preset show",
                "show the rules played by as a preset file reads them (preset --file reads the text back as the same rules): the tiles and the board by the names or the files that set them, the coordinates, then every rules key",
            ),
            (
                "preset save FILE [--replace]",
                "write the text preset show shows to FILE, whole, over a file already there only with --replace",
            ),
            (
                "new [SEED]",
                "start a new game, its bag shuffled from SEED (a random one if not given; SEED: SEED_FORMS), its players named by their default names",
            ),
            (
                "new --same [SEED]",
                "start a new game as new does, its players keeping this game's names",
            ),
            (
                "new --rotate N [SEED]",
                "start a new game as new does, player N + 1 to start (N taken mod the players, never below 0: -1 the last player), every player's kind (human, given, or bot), names, and default names moved with it so that it is player 1, and the players after it next; the tiles dealt are new's",
            ),
            (
                "new --swap [SEED]",
                "start a new game as new --rotate 1 does: player 2 to start, player 1 last",
            ),
            (
                "new --random [SEED]",
                "start a new game as new --rotate R does, R drawn from 0 to the players less 1 from the seed, apart from the tiles it deals; logged with the R drawn",
            ),
            (
                "position FEN --scores POINTS... --turn N --zeros ZEROS --passes PASSES --exchanges EXCHANGES... [--seed SEED]",
                "start a new game from a position typed in whole: FEN its rows top to bottom, a / between rows, each its tiles (a blank in lowercase) and a number for each run of empty squares; each player's score; player N to move; the scoreless turns and the passes in a row so far; and the exchanges each player has made; its racks dealt from a bag shuffled from SEED (a random one if not given; SEED: SEED_FORMS), rack setting them as at any game's start",
            ),
            (
                "challenges RULE",
                "set the challenge rule: double (the challenger loses a turn), triple (whoever is wrong loses the game), bonus POINTS [word | turn] (POINTS to the move's player per word, or with turn per challenge; bonus 5 word at first), minus POINTS [word | turn] (POINTS from the challenger per word, or with turn per challenge, as a penalty), or single (no cost, shown as +0)",
            ),
            (
                "nonstandard on|off",
                "whether this game takes a move the rules forbid (off at first)",
            ),
            (
                "player N human",
                "a person plays as player N, its racks dealt by the shell and shown (both players, at first)",
            ),
            (
                "player N given",
                "a person plays as player N, its racks never dealt: only typed in, or shown by its moves",
            ),
            (
                "player N bot [PICKER] [SETTINGS]",
                "the bot plays as player N, its rack hidden, moving when its turn comes, as PICKER (hasty, dynamic, simmer, simmer-dynamic-root, or deft; hasty if not given) with SETTINGS as the leave program's compare takes them for a player, less its p1- or p2-: --iters N, --plies N, --time-ms MS, --winpct TABLE, --rollout-pool, --preempty, --preempty-final, --window POINTS, --positional FILE, --endgame hasty|deft|solve (solve: once the bag is empty, the solved endgame's move, within --time-ms if given; Ctrl+C stops it, its best move so far played, or the picker's if it found none), --tilt LEVEL, --challenge always|never|advantage (player N bot --help lists them); it challenges the last move of a player that is not a bot, including one that ended the game, as --challenge says (always if not given: naming no words; advantage: only a move with a word the lexicon lacks, when taking it back is no worse for it than letting it stand), and a challenge is logged as the challenge command; a simmer draws the opponent's rack from what each of their moves says they kept, each read on from the one before; at a terminal, its move is searched as a job, which ps lists and pause stops, the prompt free meanwhile, and played at the game's end once found, unless the end has changed",
            ),
            (
                "nick N NAME [--nick NICK]",
                "name player N in this game and its GCG: NAME the full name (in quotes if it has spaces), NICK the nickname (NAME without its spaces if not given)",
            ),
            (
                "nick N --nick NICK",
                "name player N by the nickname NICK alone, with no full name, as a GCG may",
            ),
            (
                "nick --default N NAME [--nick NICK]",
                "name player N so in each new game from now on (pN and player N at first)",
            ),
        ],
    ),
    (
        "Moves",
        &[
            (
                "rack TILES",
                "give the side to move these tiles, in either case, ? or / a blank",
            ),
            (
                "rack N TILES",
                "set player N's rack as it is now (- for an empty rack)",
            ),
            (
                "play 8D WORD",
                "the side to move plays WORD across from 8D (D8 for down), in either case: a tile after / or ? a blank, and the other letters real tiles if none is a capital, else each small one a blank (8g at, 8G aT, 8G ?a?t); every move is written so, a blank small and a word of blanks only each with a ? before it",
            ),
            (
                "play WORD [SCORE]",
                "the side to move plays WORD where it goes (scoring SCORE), else lists the places",
            ),
            (
                "play exch TILES",
                "the side to move exchanges these tiles, in either case, ? or / a blank",
            ),
            ("play pass", "the side to move passes"),
            (
                "play N",
                "the side to move plays move N of the last list of its moves shown (gen, kibitz, reply, sim show, sim against), as typed; a sim's candidate added with withdraw is withdrawn once played, and one added with a bonus is given it",
            ),
            (
                "bot [PICKER] [SETTINGS]",
                "the side to move plays the move a bot picks, as player N bot takes PICKER and SETTINGS (hasty, the best move by equity, if not given; logged as play), challenging the last move first only if --challenge is given (a challenge is logged as challenge)",
            ),
            (
                "challenge [WORD ...]",
                "challenge the last move's words (only those given, if any): a phony is withdrawn, else the challenge rule applies (under minus, as a penalty to the challenger)",
            ),
            ("withdraw", "withdraw the last move as a phony"),
            (
                "lost N",
                "player N lost the game on a challenge of the last move",
            ),
            (
                "bonus POINTS",
                "give the last move's player POINTS more points",
            ),
            (
                "note TEXT",
                "add a note to the last move (before the first, to the game)",
            ),
            (
                "adjust POINTS",
                "the last move scored POINTS more than the board makes it (fewer if below 0): a misscore",
            ),
            (
                "time N POINTS",
                "player N loses POINTS for time from the final score (below 0 to give them back)",
            ),
            (
                "penalty N POINTS",
                "player N loses POINTS now, as a penalty (below 0 to give points)",
            ),
            (
                "end",
                "end the game here; the racks left count as at any end",
            ),
        ],
    ),
    (
        "Back and forth",
        &[
            ("back [N]", "take back N moves, 1 if not given"),
            ("forward [N]", "replay N moves taken back, 1 if not given"),
            ("goto N", "show the game after move N (0 for its start)"),
            ("goto end", "show the game after its last move"),
            (
                "undo",
                "undo the last thing done to the move shown (the moves after it are kept as a line)",
            ),
            (
                "lines",
                "list the games that moves played after back cut away, and where each parts from this one",
            ),
            (
                "line K",
                "switch to line K (this game is kept as a line), shown where they part",
            ),
        ],
    ),
    (
        "Showing the game",
        &[
            (
                "board",
                "show the board, each player's score and rack (the computer's hidden until the game is over), the tiles unseen, and how the game ended, if it has",
            ),
            (
                "list",
                "list the moves, a row each, its columns lined up (number, player's nickname, rack (the computer's, and its exchanges' tiles, hidden until the game is over), coordinate, tiles, score, total), then every other word it formed; under each the words it formed that the lexicon lacks (whether they stood or were withdrawn), its notes and penalties, and after the last, each rack the end of the game counted and what time cost",
            ),
            (
                "list --sheet",
                "list the moves as a scoresheet: a column a player and a row a turn, each move's rack, coordinate, tiles, score, and total in its player's column, the rows that are not a move under its turn; where the terminal is too narrow for the columns, as list lists them",
            ),
            (
                "clock [PLAYER] [SECONDS]",
                "set every player's clock to SECONDS, or just PLAYER's, and run it for the player to move; with no argument, show each player's time left; every time is a number of seconds, or pieces such as 1h30m, 5d, or 1.5s (d, h, m, s, ms, and up to three decimals on s) written together; --increment SECONDS gives a player that many more after each turn; --turn SECONDS --bank SECONDS, in place of SECONDS, gives each turn that long, and then draws on a bank of that long; --penalty POINTS --per minute|second counts POINTS for each minute or second, or part of one, past zero (shown, never taken off a score); --max-overtime SECONDS makes a player lose on time past that much overtime; --loss-at-zero makes a player lose on time on reaching zero, with no overtime; a bot that sims or solves thinks for the time to the clock's next change (the turn's time ending, so the bank starts; the time reaching zero, so overtime or a loss at zero starts; each step of a penalty; the maximum overtime) shared by the tiles not yet played, and plays its quick move at once with none",
            ),
            (
                "left [PLAYER] TIME",
                "say that the player of the latest move has TIME left on the clock after it, as the clock shows it (the increment counted), for a clock of one time (not of turns and a bank); a time past zero is written with a minus sign, as -1m30s",
            ),
            (
                "took [PLAYER] TIME",
                "say that the player of the latest move spent TIME on it, so the clock is as it was when that move began, less TIME; it is what a clock of turns and a bank takes; with PLAYER first, TIME comes off that player's clock as it is; a challenge or a withdrawal is timed only while the clock runs, and logged as took PLAYER TIME",
            ),
            ("cp", "pause the clock"),
            ("cr", "resume the clock"),
            (
                "show",
                "show the board, the racks, the scores, and the moves: board and list",
            ),
            (
                "coordinates standard|flipped",
                "show and read the coordinates typed as standard (rows numbered, columns lettered: 8D across, D8 down, as at first) or flipped (rows lettered, columns numbered: H4 across, 4H down), and say which; the log, save, and GCG files stay standard, as does a file sourced",
            ),
            ("coordinates", "say how coordinates are shown and typed"),
        ],
    ),
    (
        "Analysis",
        &[
            ("gen N", "list the side to move's N best moves by equity"),
            (
                "kibitz N|off",
                "list the side to move's N best moves by equity as gen does, once its whole rack is known (dealt, or typed in for a player given); off (as at first) stops it",
            ),
            (
                "reply N",
                "list them with the opponent's best reply to each, over every rack they could hold, weighed as a sim weighs them (with the tiles a player given is known to hold): its mean, spread, and chance to bingo, and the move's equity less the mean",
            ),
            (
                "reply N --known TILES",
                "the same, the opponent known to hold TILES: their racks hold them, and of the leaves weighed only those holding them count, if any do",
            ),
            (
                "reply N --inferred N",
                "the same, the opponent's leaves those of the inference job N holds (infer show's, or infer import's)",
            ),
            (
                "reply N --kept LEAVE WEIGHT ...",
                "the same, the opponent's leaves these, each as likely as its weight (- for no tiles), the pairs running to the next flag or the line's end",
            ),
            (
                "score MOVE ...",
                "check and score each MOVE (as play takes it, N for move N of the last list of moves shown) without playing it: its equity, the move as written to be played, and the words it makes that the lexicon lacks, or why it is no move",
            ),
            (
                "check WORD...",
                "say how the rules take each word: yes or no, or under woadwage rules each way it reads as two words joined (A+B)",
            ),
            (
                "winpct SPREAD BAG MY OPP [--changed SPREAD] [--table FILE]",
                "say the side to move's win% at a spread (its score less the other's, in points) with BAG tiles in the bag and MY and OPP tiles on the side to move's and the other's racks, and at the changed spread too if given: from the win% table in FILE, else (none given, or no row for those counts) from the sigmoid, each line saying which",
            ),
            (
                "winpct-here [--changed SPREAD] [--table FILE]",
                "say winpct's answer for the position shown: the side to move's score less the other's, and the tiles in the bag and on each rack; the win% table is FILE's, else the side to move's bot's if it holds one, else the sigmoid is used",
            ),
            (
                "value TILES...",
                "say each leave's value in the leave values read",
            ),
            (
                "value- RACK...",
                "list each leave each rack can keep, of some of its tiles, with its value in the leave values read, best first",
            ),
            (
                "value+ RACK...",
                "list each leave in the leave values read that holds all of each rack's tiles and more, with its value, best first",
            ),
            (
                "anagram RACK...",
                "list the lexicon's words using all of each rack's tiles (? a blank), a line a rack, none if there are none; under jumbled rules, their alphagrams",
            ),
            (
                "anagram- RACK...",
                "list the lexicon's words using some of each rack's tiles, as anagram lists them",
            ),
            (
                "anagram+ RACK...",
                "list the lexicon's words using all of each rack's tiles and more, as anagram lists them",
            ),
            (
                "hooks",
                "list each empty square beside a tile with the letters a tile placed there may be to make a word across and down (none if no letter does)",
            ),
            (
                "hooks --grid",
                "show the board, each empty square where some letter makes a word marked: - across only, | down only, + both at once, . no letter",
            ),
            (
                "threats [MOVE] --count N [--squares]",
                "list what the opponent may play next by score, over every rack they may hold, after the side to move plays MOVE (as play takes it), else what the side to move may play on the board shown: how many racks and plays, the best play's expected score, and the chance of a bingo; the N best plays, each with the chance their rack holds it; with --squares, each square some play reaches with its best score, the chance of a play there scoring it, the expected best there, and the chance of any play there; weighed to the end, a line a second, Ctrl+C in a file sourced stopping it",
            ),
            (
                "threats ... --square SQUARE",
                "the same, listing only the plays that place a tile on SQUARE (as 8H or H8)",
            ),
            (
                "threats ... --unseen TILES",
                "the same, the tiles unseen these, as one who sees no rack counts them",
            ),
            (
                "threats ... --seed S",
                "the same, the racks drawn when a step's time runs out drawn from seed S (else from the position's seed; S: SEED_FORMS)",
            ),
            (
                "threats ... --known TILES",
                "the same, the opponent known to hold TILES",
            ),
            (
                "draw prepare [--kept TILES] [--unseen TILES]",
                "value every draw the tiles unseen allow to the tiles kept, each rack by its best play on the board shown, for draw of to read: kept the leave of the last move made (the side that just drew) unless given, unseen what that side could not see (the tiles off the board less kept and less each other rack the game knows whole) unless given; says the mean and standard deviation of the value over every draw, and the ways to draw",
            ),
            (
                "draw of [TILES]",
                "the value of drawing TILES (the tiles the side drew, by default) as draw prepare valued it, that value less the mean, the shares of the ways worth less and worth the same, the mean, the standard deviation, and the ways to draw",
            ),
            (
                "threats ... --inferred N",
                "the same, the opponent's leaves those of the inference job N holds",
            ),
            (
                "threats ... --kept LEAVE WEIGHT ...",
                "the same, the opponent's leaves these, each as likely as its weight (- for no tiles), the pairs running to the next flag or the line's end",
            ),
            (
                "threats ... --grid",
                "the same, then the board with each empty square's chance of any play there as a digit, in tenths (0 under 10%, 9 from 90%)",
            ),
            (
                "threats show [--count N] [--square SQUARE] [--squares] [--grid]",
                "list the last threats question again, as threats lists it",
            ),
            (
                "review [--sim N] [--endgame [SECONDS]]",
                "give each move of the game a line: one whose whole rack is known (dealt, typed in, or read from a GCG file) graded, its rank by equity among that rack's moves, its gap to the best, and the best with its leave, and one not graded the reason why; then each player's gaps totaled, and its best-play bingos missed (each move whose best, as it was graded, took a whole rack and that took none and gave up something), listed; with --sim N, each move also simmed N iterations against the moves sim ITERS would sim, and graded so; with --endgame, each move made with the bag empty graded by one endgame solve of the position before it, the move played searched first, by the points it gave up where it kept the game's result, else by the chance to win it gave up, ties broken by the points (each player's moves changing the result totaled apart); with --endgame SECONDS, that solve stopped past that many seconds, at the deepest depth it finished (the move played's value from the deepest depth its own search finished), its line saying how deep the best and the move played were seen",
            ),
            (
                "prune pays USES",
                "say whether a graph of the lexicon pruned for the board shown pays for USES searches on it, as a sim decides for itself",
            ),
            (
                "prune FILE",
                "write that graph, the lexicon's words the board shown can still take whatever the racks, to FILE, a new .kbwg file for kwg to read",
            ),
            (
                "prune FILE --replace",
                "the same, written over any file FILE",
            ),
        ],
    ),
    (
        "Sims",
        &[
            (
                "sim ITERS",
                "sim the position shown this many more iterations, started with no sim as the move picker starts one (its field, pruned by its budget until one candidate is left), then name its best candidate (sim show N lists more): at a terminal, as a job, the current one going on where it is a sim of this position",
            ),
            (
                "sim add MOVE [--bonus POINTS | --withdraw]",
                "add MOVE (as play takes it, a word the lexicon lacks standing) to the sim as a candidate, starting the sim if there is none; one held out runs again with what it had; --bonus adds POINTS to a placement's score, and --withdraw sims it as withdrawn, scoring nothing",
            ),
            (
                "sim drop MOVE [--bonus POINTS | --withdraw]",
                "hold a candidate out of the sim, its rollouts kept, unpinned (one held out already only unpinned)",
            ),
            (
                "sim against MOVE [--bonus POINTS | --withdraw]",
                "show the candidates less the candidate MOVE, best first, on the iterations both ran",
            ),
            (
                "sim new [--plies N|end] [--seed SEED] [--part K N] [--pass] [--known TILES] [--inferred N] [--kept LEAVE WEIGHT ...]",
                "start a sim of the position shown with no candidates: its rollouts play N plies after a candidate (end: to the game's end), drawing from seed SEED (a random one, said, if not given; SEED: SEED_FORMS), as part K of N, the opponents passing if --pass is given, the opponent holding what is told (else a whole rack drawn); then sim, sim add, and the rest act on it until sim stop",
            ),
            (
                "sim remove|pause|resume MOVE [--bonus POINTS | --withdraw]",
                "take a candidate out and forget its rollouts, hold it out with them kept, or let it run again",
            ),
            (
                "sim pin|unpin MOVE [--bonus POINTS | --withdraw]",
                "keep a candidate from being pruned (added as sim add adds it, run again if it was held out), or let it be pruned again",
            ),
            (
                "sim prune EVERY Z DECIDED | off",
                "every EVERY iterations prune each running candidate behind the leader by Z standard errors, a chance to win within DECIDED of 0 or 1 counting as decided, in place of the budget's pruning; off, prune none (as sim new's sim at first)",
            ),
            (
                "sim z ALPHA",
                "the Z that keeps within ALPHA the chance of ever pruning the best candidate, at the sim's iterations so far",
            ),
            (
                "sim set --plies N|end, sim set [--known TILES] [--inferred N] [--kept LEAVE WEIGHT ...]",
                "change the sim's plies or what the opponent holds, its results kept",
            ),
            (
                "sim show N [--errors]",
                "show the sim's N best candidates; with --errors, each mean's standard error beside it",
            ),
            (
                "sim fresh ITERS",
                "run the candidates still running, and no others, ITERS more iterations unpruned, then list them best first by what those iterations alone found",
            ),
            (
                "sim stop",
                "end the sim (at a terminal, the current sim job)",
            ),
            (
                "sim endgame PLIES [BAG]",
                "end the sim; in each sim after it, a rollout whose bag is empty after its candidate searches the rest of its game PLIES deep, counting the spread at the end the search finds (only where the bag shown holds at most BAG tiles, if given); sim endgame off plays it out by equity, as at first",
            ),
            (
                "sim emptying MOVES PLIES",
                "end the sim; in each sim after it, the side to move in a rollout with at most a rack's worth of tiles in the bag picks, of its MOVES best moves by equity, the one worth the most: a move that empties the bag by what follows it searched PLIES deep, on a draw of the tiles it cannot see, and any other by its equity; sim emptying off picks the best by equity, as at first",
            ),
            (
                "sim exact on|off",
                "end the sim; in each sim after it, a candidate that empties the bag is rolled out once on each rack the opponent can hold, weighed by its chance, in place of a draw each iteration (on), or drawn each iteration (off, as at first)",
            ),
            (
                "sim split N",
                "end the sim; in each sim after it, with at most N tiles in the bag, every candidate is rolled out once for each rack the opponent can hold and each order the bag can be drawn in, weighed by its chance, in place of a draw each iteration (0, as at first: always drawn), except one after which an exchange is allowed with 2 tiles or more in the bag",
            ),
            (
                "sim replies on|off",
                "end the sim; each sim after it keeps the opponent's replies its rollouts play, for sim replies MOVE to list (on), or does not (off, as at first)",
            ),
            (
                "sim replies MOVE [--bonus POINTS | --withdraw] [--count N] [--bingos]",
                "list the opponent's replies to the candidate MOVE that its rollouts played, the most played first, each with its score and how many rollouts played it (after sim replies on; a candidate that sim exact or sim split rolls out on every deal has none); --count N lists N of them, and --bingos only those that place a whole rack",
            ),
            (
                "sim cutbingo N [--ms MS]",
                "end the sim; in each sim after it that starts by itself, the N plays that leave the opponent the least chance of a play of a whole rack (over every rack it may hold, counted exactly, or with --ms MS, in MS milliseconds a play, the rest drawn; the plays so weighed said) join its candidates too; sim cutbingo off adds none, as at first",
            ),
        ],
    ),
    (
        "Inference",
        &[
            (
                "infer mover|public",
                "what a sim's inference of the opponent's rack knows: the side to move's rack (mover, as at first), or neither rack, as an annotator",
            ),
            (
                "infer show N",
                "show the inference of the last mover's last move that a sim or reply reads: how many leaves it holds, its N likeliest, and each tile's chance to be on their rack after it, beside its chance dealt from the tiles unseen alone",
            ),
            (
                "infer export FILE",
                "write the inference infer show shows to FILE, a new file, for infer import to read",
            ),
            (
                "infer export FILE --replace",
                "the same, written over any file FILE",
            ),
            (
                "infer import FILE",
                "read an inference infer export wrote, and say how many leaves it holds",
            ),
            (
                "infer fuzz FUZZ",
                "how fast, in points of equity, an inference makes a rack less likely as its best play beats the move by more (wolges's own until set)",
            ),
            (
                "infer passes on|off",
                "whether an inference weighs the racks for a pass too, as for a placement or an exchange (off at first)",
            ),
        ],
    ),
    (
        "Endgames",
        &[
            (
                "endgame [MOVE [--bonus POINTS | --withdraw]] [SETTINGS]",
                "solve the endgame for the side to move to its end, or with tiles in the bag, the pre-endgame, at a terminal as a job, endgame again on the same position going on where it stopped; with MOVE (as sim add takes it), also value MOVE as played: with the bag empty in the same solve, MOVE searched first; with tiles in the bag, in a search of its own; each setting given (the flags below) set first and kept for the endgames after it, the others as they were; flags with no MOVE only set, solving nothing",
            ),
            (
                "endgame ... --model info-sets|determinized|random-draws|adversarial|cooperative",
                "with tiles in the bag, search as each player sees only its own rack (info-sets, as at first), as after the first move both racks and the bag's order are known (determinized), as after the first move both racks are known, each draw at random, a faster approximation (random-draws), or as the opponent knows the bag's order and both racks and on each order replies worst (adversarial) or best (cooperative) for the player to move, whose later turns are blind",
            ),
            (
                "endgame ... --part K N",
                "with tiles in the bag, value only the Kth of N shares of the ways the unseen tiles may lie, so that N endgames split one search (--part 1 1, as at first, values them all)",
            ),
            (
                "endgame ... --estimates, --no-estimates",
                "with tiles in the bag, value every move fast in the early passes and exactly in the passes after (--estimates, as at first), or exactly in every pass (--no-estimates), which values no move until it has followed that move to the game's end",
            ),
            (
                "endgame ... --cuts, --no-cuts",
                "with tiles in the bag, stop valuing a move once it cannot win as often as the best so far (--cuts, as at first), or value every move whole (--no-cuts)",
            ),
            (
                "endgame moves [N]",
                "list the moves the last pre-endgame of this position valued, best first, N of them if given, each with its chance to win and expected margin; with the bag empty, value every first move and list them so, with what each gains",
            ),
            (
                "endgame draws MOVE",
                "list how MOVE, valued by the last pre-endgame of this position, does for each rack the opponent may hold, and under random draws for each draw it makes",
            ),
            (
                "endgame orders MOVE [--from N] [--count N]",
                "list the bag orders of MOVE's class (the moves playing as many tiles), each once, tiles drawn together in brackets, with the told-apart orders each stands for, and whether MOVE wins each under the last pre-endgame's model, with the final margin; from the Nth on, N of them if given (Ctrl+C stops it, and the next asks go on where it stopped)",
            ),
            (
                "endgame ... --only MOVE[, MOVE...]",
                "search only these first moves in the endgame's solves of this position",
            ),
            (
                "endgame ... --first [MOVE[, MOVE...]]",
                "search these first moves before the others, in this order (with the bag empty, as endgame moves values them)",
            ),
            (
                "endgame ... --add|--remove|--pause|--resume MOVE",
                "add a first move to the endgame's solves of this position, take it out, hold it out with what it found kept, or let it run again",
            ),
            (
                "N for MOVE",
                "in sim add, drop, pin, unpin, against, remove, pause, and resume, in endgame and its flags that steer, in score, and in threats, move N of the last list of moves shown, as play N takes it; a --bonus or --withdraw typed with it in place of the list's own",
            ),
        ],
    ),
    (
        "Jobs",
        &[
            (
                "pause [N]",
                "stop job N, or the current job, where it is, saying what it found so far: the same command again goes on where it stopped",
            ),
            (
                "threads [N]",
                "the threads the shell runs on in all (N, or 0 for every core, or -N for every core less N), shared among the running jobs, a sim going on where it stopped when its share changes; alone, say them",
            ),
            (
                "progress on|off",
                "print a line a second while a sim or an endgame runs (on, unless the shell began with --quiet), or not",
            ),
            (
                "ps",
                "list the jobs: each one's number, what it does, its position, whether it runs, and how far it has got",
            ),
            (
                "fg N",
                "make job N the current one, which sim and endgame commands act on, and wait for its end (Ctrl+C stops it); a bot's job stopped goes on where it stopped",
            ),
            (
                "bg",
                "let the line of a file that runs go on as a job, and the file go on",
            ),
            ("kill N", "stop job N and let it go"),
            ("kill done", "let go of every job that does not run"),
            ("wait [N]", "wait for every job to end, or for job N"),
            ("sleep SECONDS", "wait this many seconds"),
            (
                "timeout SECONDS COMMAND",
                "run COMMAND, stopping it (or its job) after this many seconds",
            ),
            (
                "COMMAND &",
                "in a file, run COMMAND as a job and go on to the next line",
            ),
        ],
    ),
    (
        "Memory",
        &[
            (
                "memory",
                "say how many bytes the shell holds, as its allocator counts them, and the caps on what an endgame and a sim take",
            ),
            (
                "memory endgame GB",
                "cap an endgame solve's memory at GB gigabytes (0 for no cap; --max-memory at first)",
            ),
            (
                "memory reserve MIB",
                "start an endgame solve's table at MIB mebibytes (0 for the smallest, as at first): the next solve's, smaller or bigger, a solve after it keeping the size its table grew to",
            ),
            (
                "memory sim GB",
                "cap a sim's memory at GB gigabytes (0 for no cap, as at first), a sim under way starting again",
            ),
            (
                "evict kwg FILE",
                "forget a word graph read before, with what was built of it, its memory given back once nothing uses it (the one in use once another is)",
            ),
            (
                "evict klv FILE [RACKS] [--krt-build]",
                "forget leaves read so before, the same",
            ),
        ],
    ),
    (
        "Files and the web",
        &[
            ("log", "list the commands that built this session"),
            (
                "save FILE",
                "write those commands to FILE, a new file or their own, for source to run, FILE then being their file",
            ),
            (
                "save [FILE] --replace",
                "the same, written over any file FILE",
            ),
            (
                "save",
                "write those commands again to their file, the one save last wrote",
            ),
            (
                "source FILE",
                "run the commands in FILE as a job, a line at a time, each to its end unless it ends with &, the lines typed running between them (a file sourced while one runs waits for it; Ctrl+C stops it)",
            ),
            (
                "gcg save FILE [--shown]",
                "write the whole game to FILE, a new GCG file or the game's own (without the bag order or seed), wherever it is shown, FILE then being the game's file; with --shown, only the moves up to the one shown",
            ),
            (
                "gcg save [FILE] [--shown] --replace",
                "the same, written over any file FILE (--replace and --shown in either order)",
            ),
            (
                "gcg save [--shown]",
                "write the whole game again to its file, the one gcg load read or gcg save last wrote (new, position, cgp load, and preset start a game with none); with --shown, only the moves up to the one shown",
            ),
            (
                "gcg load FILE",
                "start a new game from a GCG file's moves, logged as the commands it runs",
            ),
            (
                "gcg load --url URL",
                "the same from the web: a Woogles game or annotated game link, a cross-tables annotated game link, or any other link to a GCG file",
            ),
            (
                "gcg load --woogles ID",
                "the same from the Woogles game (or annotated game) with this id",
            ),
            (
                "gcg load --xt N",
                "the same from the cross-tables annotated game with this number",
            ),
            (
                "gcg load --url URL &",
                "the same as a job (and so with --woogles ID or --xt N): the prompt free while the site answers, ps listing it and kill N stopping it, the game loaded once it comes; without &, Ctrl+C stops it, the game left as it was; a newer gcg load stops one that runs",
            ),
            (
                "gcg words OUT PATH...",
                "write to OUT, a new file, a line for each word each move of the GCG files (or a directory's .gcg files) formed",
            ),
            (
                "gcg words OUT --replace PATH...",
                "the same, written over any file OUT",
            ),
            (
                "cgp load CGP",
                "start a new game from a CGP line, the rest of the line: its board, its racks (the side to move's first, as player 1; another's the tiles known on it), its scores, and its scoreless turns, each player given; its last move (lm, its tiles played through in parentheses) played into the position before it where it can be; its challenge rule (cr) set where the shell has one like it; its lexicon (lex) and its rules' numbers said where they are not the session's; the rest of it read and left; logged as the commands it runs. CGP has no passes in a row and no exchanges made, so both start at 0",
            ),
            (
                "cgp save [FILE]",
                "print the position shown as a CGP line, with its lexicon, challenge rule, and last move, or write it to FILE, a new file; the passes in a row and the exchanges made are left out, CGP having neither",
            ),
            (
                "~",
                "in a file name, the home directory, as in ~/games/r1.txt",
            ),
            (
                "~user",
                "in a file name, that user's home directory, as in ~ann/games/r1.txt (on Windows, left as typed)",
            ),
        ],
    ),
    (
        "The shell itself",
        &[
            (
                "help [WORD]",
                "this list, or only its rows naming WORD (case ignored), each wrapped to the terminal's width",
            ),
            (
                "size",
                "say the terminal's columns and rows (as the line was typed)",
            ),
            (
                "quote TEXT",
                "print TEXT, the rest of the line as typed, as one word the shell (and sh) reads back whole, to copy into a command: in double quotes with a backslash before each \\, \", $, and ` (quote C:\\some dir\\r1.gcg prints \"C:\\\\some dir\\\\r1.gcg\")",
            ),
            (
                "a quote left open",
                "goes on with the next line, typed or of a file, the line break kept in it; so does a line ending with a backslash, both left out",
            ),
            ("pwd", "say the shell's current directory"),
            (
                "cd [DIR]",
                "make DIR the current directory, that file names are found from (the home directory if not given)",
            ),
            (
                "! COMMAND",
                "run COMMAND through the user's shell (SHELL, or /bin/sh; COMSPEC, or cmd.exe, on Windows), saying its exit status if not zero, from a line typed or of a file, and never logged",
            ),
            (
                "!",
                "start that shell, the wolges shell going on when it exits",
            ),
            (
                "exit",
                "leave the shell (Ctrl+D too); typed at a terminal while the game has moves changed since save, gcg save, cgp save FILE, gcg load, or cgp load, it asks to be typed again first",
            ),
        ],
    ),
    (
        "Short forms",
        &[
            (
                "r, p, k, b, l",
                "short for rack, play, gen, board, and list",
            ),
            ("z", "short for pause"),
            ("kz", "short for kibitz"),
            ("<, >, g", "short for back, forward, and goto"),
            ("adj", "short for adjust"),
            (". FILE", "short for source FILE"),
            (
                "gl FILE, glw ID, glx N, glu URL",
                "short for gcg load FILE, gcg load --woogles ID, gcg load --xt N, and gcg load --url URL",
            ),
            ("gs [FILE]", "short for gcg save [FILE]"),
            (
                "list -s, gcg save -s, gcg load -w, -x, -u",
                "short for list --sheet, gcg save --shown, and gcg load --woogles, --xt, and --url",
            ),
            (
                "+N",
                "short for bonus POINTS: +5 twice gives the last move's player 10 more points",
            ),
        ],
    ),
];

// a heading of help, and its rows: each command, and what it does
pub type HelpSection = (&'static str, Vec<(&'static str, &'static str)>);

// help's sections for a kind of game: less the rows of the commands it lacks,
// and with its own in place of those it words its own way
pub fn help_rows<K: GameKind>() -> Vec<HelpSection> {
    let rows_of = |rows: &[(&'static str, &'static str)]| {
        (rows.iter())
            .filter(|(form, _)| !lacks::<K>(form.split(' ')))
            .map(|&(form, what)| {
                let own = K::HELP.iter().find(|(of, _, _)| *of == form);
                own.map_or((form, what), |&(_, form, what)| (form, what))
            })
            .filter(|(form, _)| !form.is_empty())
            .collect()
    };
    (COMMANDS.iter())
        .map(|(heading, rows)| (*heading, rows_of(rows)))
        .collect()
}

// whether a kind of game lacks the command these words name
fn lacks<'w, K: GameKind>(words: impl Iterator<Item = &'w str> + Clone) -> bool {
    (K::LACKS.iter()).any(|lacked| {
        let mut words = words.clone();
        lacked.split(' ').all(|word| words.next() == Some(word))
    })
}

impl<K: GameKind, const LEAN: bool> Session<K, LEAN>
where
    endgame::Arm<LEAN>: Arms<K::Moves>,
{
    pub fn new(
        quiet: bool,
        memory: Option<endgame::MemoryLimit>,
        game_config: std::sync::Arc<game_config::GameConfig>,
        printer: Option<Printer>,
        commands: commands::Shared,
    ) -> error::Returns<Self> {
        let game_config = &game_config;
        // no leave values, made once: "klv -" and rules they do not fit
        // both come back to this one
        let none = std::sync::Arc::new(klv::Klv::<kwg::Node24>::empty()?);
        let (events, inbox) = std::sync::mpsc::channel();
        let mut session = Self {
            game_config: std::sync::Arc::clone(game_config),
            spare_state: Default::default(),
            played_line: String::new(),
            challenged: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            challenge_tiles: Vec::new(),
            challenge_kept: infer::PackedLeaves::new(),
            played_words: Vec::new(),
            spare_unseen: Default::default(),
            game_before: None,
            game_spare: None,
            readers: Readers::new(game_config),
            play_tiles: Vec::new(),
            spare_shown: Vec::new(),
            kwg: None,
            klv: none.clone(),
            kwgs_read: Default::default(),
            graphs_made: Default::default(),
            run_letters_found: Default::default(),
            klvs_read: [(no_leaves(), none)].into_iter().collect(),
            vocabs_built: Default::default(),
            endgame_solvers: Default::default(),
            players_endgame_solvers: Default::default(),
            infer_tables: None,
            bot_leaves: None,
            game: None,
            state: game_state::GameState::new(game_config),
            moves_shown: Vec::new(),
            final_scores: None,
            game_over: false,
            loser: None,
            move_generator: K::Moves::new_in(game_config),
            infer_generator: K::Moves::new_in(game_config),
            hooks: Vec::new(),
            score_state: None,
            score_words: (Vec::new(), Vec::new()),
            pruning: (Vec::new(), crate::build::Builder::default()),
            threats: None,
            threats_room: None,
            draw_value: None,
            infer_fuzz: infer::FUZZ,
            weigh_passes: false,
            inferred_steps: Vec::new(),
            infer_scratch: inference::InferScratch::new(),
            play_scorer: ScorerOf::<K>::new(),
            sim: None,
            sim_generator: None,
            sim_kept: None,
            sim_made_for: [0; 4],
            players: vec![PlayerKind::Human; usize::from(game_config.num_players())],
            racks_given: vec![false; usize::from(game_config.num_players())],
            names: (0..usize::from(game_config.num_players()))
                .map(player_name)
                .collect(),
            default_names: (0..usize::from(game_config.num_players()))
                .map(player_name)
                .collect(),
            challenge_rule: ChallengeRule::Bonus {
                points: 5,
                per_word: true,
            },
            public_view: false,
            peg: PegSettings {
                model: endgame::PegModel::InfoSets,
                cuts: true,
                estimates: true,
                part: (0, 1),
            },
            sim_endgame: None,
            sim_emptying: None,
            sim_exact: false,
            sim_split: 0,
            sim_replies: false,
            sim_cut_bingo: None,
            printing: true,
            log: Log::default(),
            saved: Line {
                start: Vec::new(),
                turns: Vec::new(),
            },
            quiet,
            memory,
            sim_memory: None,
            table_reserve: 0,
            reserve_typed: false,
            kept_endgame: None,
            pause: Default::default(),
            dropped: Default::default(),
            bot_pick: None,
            bot_job: None,
            bot_job_kept: None,
            pass_stop: Default::default(),
            pass_ended: Default::default(),
            printer,
            jobs: Vec::new(),
            spawned: 0,
            current: None,
            next_job: 1,
            spares: Vec::new(),
            events,
            inbox,
            live: false,
            how_far: Default::default(),
            imported: None,
            fetched: None,
            job_number: None,
            clock: None,
            inferences: Default::default(),
            hush: Default::default(),
            sim_left: 0,
            kibitz: None,
            listed: None,
            listed_moves: Vec::new(),
            preset_parts: first_parts(),
            words_session: None,
            flipped: Default::default(),
            flipped_set: false,
            infer_until: None,
            threads: parallelism::available(),
            line_words: std::array::from_fn(|_| LineWords::empty()),
            line_runs: Vec::new(),
            commands,
            kept_scratch: infer::PackedLeaves::new(),
            shown_kept: String::new(),
            play_text: String::new(),
            anagram_kept: (Vec::new(), word_anagrams::Walker::empty()),
            leaves_kept: (
                Vec::new(),
                word_anagrams::Walker::empty(),
                Vec::new(),
                Vec::new(),
            ),
        };
        if !K::TAKES_GRAPH {
            let none = kwg::Kwg::from_bytes_alloc(kwg::EMPTY_KBWG_BYTES)?;
            session.use_kwg("", std::sync::Arc::new(none))?;
        }
        Ok(session)
    }

    // a line's words, split from line, read as the command they are, with the
    // line it is logged as: a coordinate typed flipped made standard (a file's
    // are standard already), the moves named by their numbers in the last list
    // shown written out, and a short command written as its long form (+N as
    // bonus N). None where the words ask for clap's help for a command, shown
    pub fn read(
        &mut self,
        line: &str,
        words: &[String],
        typed: bool,
    ) -> error::Returns<Option<(String, Command)>> {
        // the rooms taken for the line, and given back
        let [mut first, mut second] = std::mem::replace(
            &mut self.line_words,
            std::array::from_fn(|_| LineWords::empty()),
        );
        let mut runs = std::mem::take(&mut self.line_runs);
        let read = self.read_in(line, words, typed, [&mut first, &mut second], &mut runs);
        self.line_words = [first, second];
        self.line_runs = runs;
        read
    }

    // read, its words rewritten in the two rooms given, by turns
    fn read_in(
        &mut self,
        line: &str,
        words: &[String],
        typed: bool,
        [first, second]: [&mut LineWords; 2],
        runs: &mut Vec<commands::MoveRun>,
    ) -> error::Returns<Option<(String, Command)>> {
        // where the words are now: the caller's (0), the first room's (1), or
        // the second's (2), each rewriting written to a room not holding them
        let mut at = 0;
        if typed && self.typed_standard(words, first) {
            at = 1;
        }
        let read = if at == 1 { first.words() } else { words };
        if commands::long_form(read, second) {
            at = 2;
        }
        let (words, out): (&[String], &mut LineWords) = match at {
            2 => (second.words(), first),
            1 => (first.words(), second),
            _ => (words, first),
        };
        let Some(command) = self.parsed(words, runs)? else {
            return Ok(None);
        };
        // read again only where moves were written out, as the command's
        // values are then those words
        if !self.numbers_written_out(words, runs, out)? {
            let line = match at {
                0 => line.to_string(),
                _ => line_of(words),
            };
            return Ok(Some((line, command)));
        }
        Ok(self
            .parsed(out.words(), runs)?
            .map(|command| (line_of(out.words()), command)))
    }

    // the command words name, as clap reads it, with the runs of its words
    // that name moves put in runs: none where they ask for clap's help for a
    // command, shown
    fn parsed(
        &mut self,
        words: &[String],
        runs: &mut Vec<commands::MoveRun>,
    ) -> error::Returns<Option<Command>> {
        let mut commands =
            (self.commands.lock()).unwrap_or_else(std::sync::PoisonError::into_inner);
        if lacks::<K>(words.iter().map(String::as_str)) {
            let what = format!("unrecognized subcommand '{}'", words[0]);
            let refused = commands.error(clap::error::ErrorKind::InvalidSubcommand, what);
            let text = refused.to_string();
            let text = text.strip_prefix("error: ").unwrap_or(&text);
            return Err(text.trim_end().to_string().into());
        }
        // tiles that read -- are tiles, not the end of the flags
        let mut tiles = Vec::new();
        let words = match words.iter().position(|word| word == "--") {
            Some(at) if self.readers.as_typed && (at == 1 || words[0] == "rack") => {
                tiles.extend_from_slice(words);
                tiles.insert(at, "--".into());
                &tiles
            }
            _ => words,
        };
        match commands::parse_with_runs(&mut commands, words, runs) {
            Ok(read) => Ok(Some(read)),
            Err(commands::Refused::Help(text)) => {
                write!(self.out(), "{text}")?;
                Ok(None)
            }
            Err(commands::Refused::Error(text)) => Err(text.into()),
        }
    }

    // run one command, read from line; after a typed one (not read from a file
    // by source, whose plays are all logged), the bot whose turn it is at the
    // game's end moves (bots_move), but not after an undo, or a bot would
    // play again what was just taken back. With a printer (at a terminal), a
    // sim or an endgame runs as a job, on a thread of its own: the job's
    // number, if the command started one or went on with one
    pub fn run(
        &mut self,
        line: &str,
        command: &Command,
        typed: bool,
    ) -> error::Returns<Option<usize>> {
        let moved = matches!(
            command,
            Command::Move(commands::MoveCommand::Play { .. } | commands::MoveCommand::End)
        );
        if !typed {
            self.forget_elapsed()?;
        }
        // a challenge or a withdrawal typed while the clock runs is timed
        let timed = typed
            && matches!(
                command,
                Command::Move(
                    commands::MoveCommand::Challenge { .. } | commands::MoveCommand::Withdraw
                )
            );
        let timed = match timed {
            true => self.settle_running()?,
            false => None,
        };
        self.sync_clock(false)?;
        let started = self.run_job(line, command)?;
        if started.is_none() {
            self.run_one(line, command)?;
        }
        if let Some((player, ms)) = timed {
            self.log.push(&format!("took {} {ms}ms", player + 1));
        }
        let left = self.sync_clock(moved)?;
        match left {
            // a typed move logs what is left, for source to read back
            Some(text) if typed => self.log.push(&text),
            // a line read from a file takes no time but what it says
            _ if !typed => self.forget_elapsed()?,
            _ => {}
        }
        let undo = matches!(command, Command::Move(commands::MoveCommand::Undo));
        self.bots_move(typed && !undo)?;
        Ok(started)
    }

    // the player to move, -1 while the game is over or not begun
    fn clock_mover(&self) -> i8 {
        match &self.game {
            Some(_) if !self.game_over => self.state.turn as i8,
            _ => -1,
        }
    }

    // the time that has run since the clock last looked is not charged
    fn forget_elapsed(&mut self) -> error::Returns<()> {
        if let Some(clock) = &mut self.clock
            && let Ok(turn) = usize::try_from(clock.timers.turn)
        {
            let kept = clock.timers.clocks_ms[turn];
            clock.timers.set_turn(clock.timers.turn)?;
            clock.timers.clocks_ms[turn] = kept;
        }
        Ok(())
    }

    // the clock runs for the player to move, none while it is paused or the
    // game is over or not begun; a clock made for other rules is let go
    // a move just made is the latest of its player's, for took and left, and
    // the line that tells source what it came to is returned (left, or took
    // with a bank); the clock stops as the game ends
    fn sync_clock(&mut self, moved: bool) -> error::Returns<Option<String>> {
        let mover = self.clock_mover();
        let players = self.players.len();
        let over = self.game_over;
        let mut left = None;
        if let Some(clock) = &mut self.clock {
            if clock.timers.clocks_ms.len() != players {
                self.clock = None;
                return Ok(None);
            }
            let want = if clock.paused { -1 } else { mover };
            if clock.timers.turn != want {
                clock.timers.set_turn(want)?;
            }
            if clock.mover != mover {
                if let Ok(done) = usize::try_from(clock.mover) {
                    let spent = (clock.began[done].0)
                        .saturating_sub(clock.timers.clocks_ms[done])
                        .max(0);
                    if moved {
                        clock.last = Some(done);
                    }
                    // the player who moved gains the increment
                    let ms = &mut clock.timers.clocks_ms[done];
                    *ms = ms.saturating_add(clock.increment_ms);
                    if let Some(turn_ms) = clock.turn_ms {
                        // what the turn ran over its allowance comes off the
                        // bank, and the next turn of it starts anew
                        let over = clock.timers.clocks_ms[done].min(0);
                        clock.bank_ms[done] = clock.bank_ms[done].saturating_add(over);
                        clock.timers.clocks_ms[done] = turn_ms;
                    }
                    if moved {
                        left = Some(match clock.turn_ms {
                            Some(_) => format!("took {spent}ms"),
                            None => format!("left {}ms", clock.timers.clocks_ms[done]),
                        });
                    }
                }
                if let Ok(next) = usize::try_from(mover) {
                    if let Some(turn_ms) = clock.turn_ms {
                        clock.timers.clocks_ms[next] = turn_ms;
                    }
                    clock.begin(next);
                }
                if moved && over && mover < 0 {
                    clock.paused = true;
                }
                clock.mover = mover;
            }
        }
        Ok(left)
    }

    // the time a took or left line gives, and the player it names, if any
    fn clock_entry(
        &self,
        first: &str,
        second: Option<&str>,
        signed: bool,
    ) -> error::Returns<(Option<usize>, i64)> {
        let players = self.players.len();
        let (player, time) = match second {
            Some(time) => {
                let n = first.parse::<usize>().unwrap_or(0);
                if !(1..=players).contains(&n) {
                    return Err(format!("player 1 to {players}").into());
                }
                (Some(n - 1), time)
            }
            None => (None, first),
        };
        let ms = match signed {
            true => commands::clock_signed_millis(time)?,
            false => clock_ms(commands::clock_millis(time)?)?,
        };
        Ok((player, ms))
    }

    // the player whose clock runs, its time charged to now and left to go on:
    // who it is, and how much it was charged
    fn settle_running(&mut self) -> error::Returns<Option<(usize, i64)>> {
        let Some(clock) = &mut self.clock else {
            return Ok(None);
        };
        let Ok(running) = usize::try_from(clock.timers.turn) else {
            return Ok(None);
        };
        let before = clock.timers.clocks_ms[running];
        clock.timers.set_turn(clock.timers.turn)?;
        Ok(Some((
            running,
            before.saturating_sub(clock.timers.clocks_ms[running]),
        )))
    }

    // left: the player of the latest move has ms on the clock after it; a
    // time past zero is negative; a clock of turns and a bank takes took
    fn left_command(&mut self, player: Option<usize>, ms: i64) -> error::Returns<()> {
        if player.is_none() && self.game.as_ref().is_none_or(|game| game.at == 0) {
            return Err("no move yet".into());
        }
        let clock = self.clock.as_mut().ok_or("no clock: clock SECONDS first")?;
        let done = match player {
            Some(player) => player,
            None => (clock.last).ok_or("no move was made since the clock was set")?,
        };
        if clock.turn_ms.is_some() {
            return Err("in a turn-and-bank clock enter what the turn took: took TIME".into());
        }
        // charge the player running before the set, as set_turn does
        let turn = clock.timers.turn;
        clock.timers.set_turn(turn)?;
        clock.timers.clocks_ms[done] = ms;
        self.sync_clock(false).map(|_| ())
    }

    // took: the player of the latest move spent ms on it, so that the clock
    // is what it was as the move began, less ms, with the rules of the turn
    // with a player named, ms comes off that player's clock as it is
    fn took_command(&mut self, player: Option<usize>, ms: i64) -> error::Returns<()> {
        if player.is_none() && self.game.as_ref().is_none_or(|game| game.at == 0) {
            return Err("no move yet".into());
        }
        let clock = self.clock.as_mut().ok_or("no clock: clock SECONDS first")?;
        // charge the player running before the set, as set_turn does
        let turn = clock.timers.turn;
        clock.timers.set_turn(turn)?;
        if let Some(player) = player {
            let time = &mut clock.timers.clocks_ms[player];
            *time = time.saturating_sub(ms);
            return self.sync_clock(false).map(|_| ());
        }
        let done = (clock.last).ok_or("no move was made since the clock was set")?;
        let (time, bank) = clock.began[done];
        match clock.turn_ms {
            Some(turn_ms) => {
                clock.bank_ms[done] = bank.saturating_add(turn_ms.saturating_sub(ms).min(0));
                clock.timers.clocks_ms[done] = turn_ms;
            }
            None => {
                clock.timers.clocks_ms[done] =
                    time.saturating_sub(ms).saturating_add(clock.increment_ms);
            }
        }
        self.sync_clock(false).map(|_| ())
    }

    // the clock command: no argument says each player's time, SECONDS sets
    // every player's, and PLAYER SECONDS sets one's
    fn clock_command(
        &mut self,
        first: Option<&str>,
        second: Option<u64>,
        flags: &commands::ClockFlags,
    ) -> error::Returns<()> {
        let players = self.players.len();
        match (first, second) {
            (None, _) if flags.is_empty() => {
                let clock = self.clock.as_ref().ok_or("no clock: clock SECONDS first")?;
                let now = std::time::Instant::now();
                let mut said = Vec::with_capacity(players);
                for i in 0..players {
                    said.push(clock.said(i, now)?);
                }
                writeln!(self.out(), "{}", said.join("; "))?;
            }
            (None, _) => {
                self.clock = Some(self.new_clock(None, flags)?);
            }
            (Some(time), None) => {
                let ms = commands::clock_millis(time)?;
                self.clock = Some(self.new_clock(Some(ms), flags)?);
            }
            (Some(n), Some(ms)) => {
                let n = n.parse::<usize>().unwrap_or(0);
                if !(1..=players).contains(&n) {
                    return Err(format!("player 1 to {players}").into());
                }
                if !flags.is_empty() {
                    return Err("the flags set every player's clock".into());
                }
                let ms = clock_ms(ms)?;
                let mover = self.clock_mover();
                let clock = (self.clock).get_or_insert_with(|| Clock::new(players, mover));
                // charge the player running before the set, as set_turn does
                let turn = clock.timers.turn;
                clock.timers.set_turn(turn)?;
                clock.timers.clocks_ms[n - 1] = ms;
                if usize::try_from(clock.mover) == Ok(n - 1) {
                    clock.begin(n - 1);
                }
            }
        }
        self.sync_clock(false).map(|_| ())
    }

    // a clock for every player, from SECONDS and the flags
    fn new_clock(
        &self,
        seconds: Option<u64>,
        flags: &commands::ClockFlags,
    ) -> error::Returns<Clock> {
        let players = self.players.len();
        let mut clock = Clock::new(players, self.clock_mover());
        match (seconds, flags.turn, flags.bank) {
            (Some(_), Some(_), _) => return Err("--turn replaces SECONDS".into()),
            (Some(seconds), None, None) => clock.timers.reset_to(clock_ms(seconds)?),
            (None, Some(turn), Some(bank)) => {
                clock.timers.reset_to(clock_ms(turn)?);
                clock.turn_ms = Some(clock_ms(turn)?);
                clock.bank_ms = vec![clock_ms(bank)?; players];
            }
            (None, None, None) => return Err("give SECONDS, or --turn and --bank".into()),
            _ => return Err("--turn and --bank go together".into()),
        }
        match (flags.penalty, flags.per) {
            (Some(points), Some(per)) => {
                let unit = match per {
                    commands::ClockPer::Minute => 60000,
                    commands::ClockPer::Second => 1000,
                };
                clock.penalty = Some((points, unit));
            }
            (None, None) => {}
            _ => return Err("--penalty and --per go together".into()),
        }
        if flags.loss_at_zero {
            if clock.penalty.is_some() || flags.max_overtime.is_some() {
                return Err("--loss-at-zero goes with no overtime flags".into());
            }
            clock.loss_at_zero = true;
        }
        if let Some(max) = flags.max_overtime {
            clock.max_over_ms = Some(clock_ms(max)?);
        }
        if let Some(increment) = flags.increment {
            if clock.turn_ms.is_some() {
                return Err("--increment goes with SECONDS, not --turn".into());
            }
            clock.increment_ms = clock_ms(increment)?;
        }
        if let Ok(mover) = usize::try_from(clock.mover) {
            clock.begin(mover);
        }
        Ok(clock)
    }

    // the flag that stops what runs here: a solve stops at it as at a limit
    // (endgame::Limits::stop), its work kept to go on with
    pub fn pause(&self) -> Flag {
        self.pause.clone()
    }

    // where a job's thread, the line reader, and Ctrl+C say what happened
    pub fn events(&self) -> std::sync::mpsc::Sender<Event> {
        self.events.clone()
    }

    // what was said next, waited for no later than until
    pub fn next_event(&self, until: Option<std::time::Instant>) -> Option<Event> {
        match until {
            None => self.inbox.recv().ok(),
            Some(until) => {
                let left = until.saturating_duration_since(std::time::Instant::now());
                self.inbox.recv_timeout(left).ok()
            }
        }
    }

    // whether the prompt shows, so that what is said goes above it
    pub fn prompt_shown(&mut self, shown: bool) {
        self.live = shown;
    }

    // where a command says what it says: above the prompt while it shows
    pub fn out(&self) -> Out {
        Out {
            printer: self.printer.clone().filter(|_| self.live),
            text: String::new(),
        }
    }

    // a command of a job, at a terminal: sim, sim ITERS, endgame, threats (but
    // threats show), infer show, and infer import start one, or go on with the
    // current job where it does that and is of the position shown; the other
    // sim commands, threats show, and pause act on the current job. None for
    // any other command, or with no printer: run here
    fn run_job(&mut self, line: &str, command: &Command) -> error::Returns<Option<usize>> {
        if self.printer.is_none() {
            return Ok(None);
        }
        match command {
            Command::Analysis(commands::AnalysisCommand::Endgame(endgame)) => {
                self.endgame_job(line, command, endgame)
            }
            Command::Analysis(commands::AnalysisCommand::Threats(commands::Threats {
                show: Some(_),
                ..
            })) => {
                let n = self.current_of(&Work::Threats)?;
                self.act_on_job(n, line, command)?;
                Ok(Some(n))
            }
            Command::Analysis(commands::AnalysisCommand::Threats(_)) => {
                self.start_job(Work::Threats, line, command).map(Some)
            }
            Command::Analysis(commands::AnalysisCommand::Infer {
                what: Some(commands::Infer::Show { .. } | commands::Infer::Import { .. }),
                ..
            }) => self.start_job(Work::Infer, line, command).map(Some),
            Command::Job(commands::JobCommand::Pause { n }) => {
                let n = match n {
                    Some(n) => Some(*n).filter(|&n| self.job_running(n)),
                    None => (self.current).filter(|&n| self.job_running(n)),
                }
                .ok_or("nothing runs in the background")?;
                self.stop_job(n)?;
                self.share_threads(None)?;
                Ok(Some(n))
            }
            Command::Analysis(commands::AnalysisCommand::Sim {
                iterations: Some(_),
                ..
            }) => self.start_job(Work::Sim, line, command).map(Some),
            Command::Analysis(commands::AnalysisCommand::Sim {
                what: Some(what), ..
            }) => match what {
                commands::Sim::Stop => {
                    let n = self.current_of(&Work::Sim)?;
                    self.kill_job(n)?;
                    Ok(Some(n))
                }
                commands::Sim::New(_) => {
                    let n = self.new_job(&Work::Sim)?;
                    self.act_on_job(n, line, command)?;
                    Ok(Some(n))
                }
                commands::Sim::Endgame { .. }
                | commands::Sim::Emptying { .. }
                | commands::Sim::Exact { .. }
                | commands::Sim::Split { .. }
                | commands::Sim::Replies(commands::Replies { keep: Some(_), .. })
                | commands::Sim::CutBingo { .. } => {
                    if let Ok(n) = self.current_of(&Work::Sim) {
                        self.kill_job(n)?;
                    }
                    Ok(None)
                }
                _ => {
                    let adds = matches!(what, commands::Sim::Add(_) | commands::Sim::Pin(_));
                    let n = match self.current_of(&Work::Sim) {
                        Ok(n) => n,
                        Err(_) if adds => self.new_job(&Work::Sim)?,
                        Err(err) => return Err(err),
                    };
                    self.act_on_job(n, line, command)?;
                    Ok(Some(n))
                }
            },
            _ => Ok(None),
        }
    }

    // an endgame command of a job: an empty bag's first moves valued, a search
    // of its own; a list acting on the current endgame job; settings given
    // made this session's, for the jobs after (the current endgame job, made
    // with the ones before, let go); a move or none valued in a job; and first
    // moves steered on the current endgame job
    fn endgame_job(
        &mut self,
        line: &str,
        command: &Command,
        endgame: &commands::Endgame,
    ) -> error::Returns<Option<usize>> {
        let current_or_new = |session: &mut Self| match session.current_of(&Work::Endgame) {
            Ok(n) => Ok(n),
            Err(_) => session.new_job(&Work::Endgame),
        };
        match &endgame.what {
            Some(commands::EndgameList::Moves { .. }) if self.endgame_state().bag.is_empty() => {
                return self.start_job(Work::Endgame, line, command).map(Some);
            }
            Some(_) => {
                let n = current_or_new(self)?;
                self.act_on_job(n, line, command)?;
                return Ok(Some(n));
            }
            None => {}
        }
        if endgame.settings.given() {
            self.endgame_settings(&endgame.settings)?;
            if self.current_of(&Work::Endgame).is_ok() {
                self.current = None;
            }
        }
        if !endgame.sets_only() {
            return self.start_job(Work::Endgame, line, command).map(Some);
        }
        if !endgame.steer.given() {
            return Ok(None);
        }
        let n = current_or_new(self)?;
        self.act_on_job(n, line, command)?;
        Ok(Some(n))
    }

    // the current job, if it does this work
    fn current_of(&self, work: &Work) -> error::Returns<usize> {
        let found = (self.current)
            .and_then(|n| self.jobs.iter().find(|job| job.number == n))
            .filter(|job| job.kind == work.kind());
        match found {
            Some(job) => Ok(job.number),
            None => Err(format!("no {}: {} first", work.kind(), work.kind()).into()),
        }
    }

    // start a job doing work, as line (read as command) says: the current job
    // goes on with it where it does that work and is of the position shown
    // (stopped first if it runs), else a new job of the position shown takes
    // it, made the current one. Its number
    pub fn start_job(
        &mut self,
        work: Work,
        line: &str,
        command: &Command,
    ) -> error::Returns<usize> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let of = self.endgame_of();
        let same = (self.current_of(&work).ok())
            .filter(|&n| (self.jobs.iter()).any(|job| job.number == n && job.of.same_as(&of)));
        let n = match same {
            Some(n) => n,
            None => self.new_job(&work)?,
        };
        if self.job_running(n) {
            self.stop_job(n)?;
        }
        self.share_threads(Some(n))?;
        self.spawn_job(n, line, command)?;
        Ok(n)
    }

    // a new job, held, of the position shown, made the current one: a session
    // of its own, as this one is but for what it keeps of its analysis
    fn new_job(&mut self, work: &Work) -> error::Returns<usize> {
        let session = self.job_session()?;
        let number = self.add_job(work, session)?;
        self.current = Some(number);
        Ok(number)
    }

    // a session for a job, of the position shown: a spare one, else a new one
    fn job_session(&mut self) -> error::Returns<Box<Session<K, LEAN>>> {
        let mut session = match self.spares.pop() {
            Some(session) => session,
            None => Box::new(Session::new(
                self.quiet,
                self.memory.clone(),
                std::sync::Arc::clone(&self.game_config),
                self.printer.clone(),
                std::sync::Arc::clone(&self.commands),
            )?),
        };
        if let Err(err) = session.take_position_of(self) {
            self.spares.push(session);
            return Err(err);
        }
        Ok(session)
    }

    // a new job doing work, held, on session, of the position it shows: its
    // number
    fn add_job(
        &mut self,
        work: &Work,
        mut session: Box<Session<K, LEAN>>,
    ) -> error::Returns<usize> {
        let number = self.take_job_number();
        session.job_number = Some(number);
        session.inferences.clone_from(&self.inferences);
        let at = match &session.game {
            Some(game) => format!(
                "move {}, player {} to move",
                game.at + 1,
                session.state.turn + 1
            ),
            None => String::new(),
        };
        session.how_far.lock().map_err(|_| "a job failed")?.clear();
        self.jobs.push(JobSlot {
            number,
            kind: work.kind(),
            at,
            of: session.endgame_of(),
            how_far: session.how_far.clone(),
            hush: session.hush.clone(),
            ran: None,
            stop: session.pause.clone(),
            dropped: session.dropped.clone(),
            deadline: None,
            stopped: false,
            threads: 0,
            spawn: 0,
            run: Some(JobRun::Held(session)),
        });
        Ok(number)
    }

    // this session made one of other's position, to analyze it apart: its
    // rules, lexicon, leaves, game and the state shown, the players' kinds,
    // the players' names, and settings
    fn take_position_of(&mut self, other: &Self) -> error::Returns<()> {
        if !std::sync::Arc::ptr_eq(&self.game_config, &other.game_config) {
            self.game_config = std::sync::Arc::clone(&other.game_config);
            self.readers = Readers::new(&other.game_config);
            self.move_generator = K::Moves::new_in(&other.game_config);
            self.infer_generator = K::Moves::new_in(&other.game_config);
            // what was made for the rules gone, known by their address, which
            // rules made later may come to have
            self.infer_tables = None;
            self.inferred_steps.clear();
            self.bot_leaves = None;
            self.listed = None;
            self.sim_generator = None;
            self.sim_kept = None;
            self.endgame_solvers.clear();
            self.players_endgame_solvers.clear();
        }
        self.end_sim();
        self.kept_endgame = None;
        self.kwg.clone_from(&other.kwg);
        if let Some((_, kwg, _)) = &other.kwg {
            (self.run_letters_found)
                .entry(std::sync::Arc::as_ptr(kwg).addr())
                .or_insert_with(|| kwg.run_bits_if(|_| true));
            self.move_generator.reset_for_another_kwg();
            self.infer_generator.reset_for_another_kwg();
            if let Some(sim_generator) = &mut self.sim_generator {
                sim_generator.reset_for_another_kwg();
            }
        }
        self.use_klv(std::sync::Arc::clone(&other.klv));
        (self.vocabs_built.borrow_mut()).clone_from(&other.vocabs_built.borrow());
        self.game.clone_from(&other.game);
        for (player, theirs) in self.players.iter_mut().zip(&other.players) {
            *player = match theirs {
                PlayerKind::Human => PlayerKind::Human,
                PlayerKind::Given => PlayerKind::Given,
                PlayerKind::Bot(bot) => PlayerKind::Bot(bot.clone()),
            };
        }
        self.racks_given.clone_from(&other.racks_given);
        self.names.clone_from(&other.names);
        self.public_view = other.public_view;
        self.peg.clone_from(&other.peg);
        if self.sim_endgame != other.sim_endgame
            || self.sim_emptying != other.sim_emptying
            || self.sim_exact != other.sim_exact
            || self.sim_split != other.sim_split
            || self.sim_replies != other.sim_replies
        {
            self.sim_kept = None;
        }
        self.sim_endgame = (other.sim_endgame.as_ref()).map(|search| simmer::EndgameSearch {
            plies: search.plies,
            most_in_bag: search.most_in_bag,
        });
        self.sim_emptying = (other.sim_emptying.as_ref()).map(|search| simmer::EmptyingSearch {
            moves: search.moves,
            plies: search.plies,
        });
        self.sim_exact = other.sim_exact;
        self.sim_split = other.sim_split;
        self.sim_replies = other.sim_replies;
        self.sim_cut_bingo = other.sim_cut_bingo;
        self.challenge_rule.clone_from(&other.challenge_rule);
        self.quiet = other.quiet;
        self.memory.clone_from(&other.memory);
        self.sim_memory.clone_from(&other.sim_memory);
        self.table_reserve = other.table_reserve;
        self.reserve_typed = other.reserve_typed;
        self.infer_fuzz = other.infer_fuzz;
        self.weigh_passes = other.weigh_passes;
        self.flipped.clone_from(&other.flipped);
        self.printer.clone_from(&other.printer);
        self.printing = false;
        self.kibitz = None;
        self.rebuild()?;
        self.state.clone_from(&other.state);
        Ok(())
    }

    // whether job n's thread runs
    pub fn job_running(&self, n: usize) -> bool {
        self.jobs.iter().any(|job| job.number == n && runs(job))
    }

    // let go of every job whose thread does not run (kill done), each as kill
    // N lets one go
    pub fn kill_done_jobs(&mut self) -> error::Returns<()> {
        let done = (self.jobs.iter())
            .filter(|job| !runs(job))
            .map(|job| job.number)
            .collect::<Vec<_>>();
        for n in done {
            self.kill_job(n)?;
        }
        Ok(())
    }

    // whether any job's thread runs
    pub fn any_running(&self) -> bool {
        self.jobs.iter().any(runs)
    }

    // whether job n is one of these
    pub fn has_job(&self, n: usize) -> bool {
        self.jobs.iter().any(|job| job.number == n)
    }

    // the number the next job takes, taken (main_shell's files count too)
    pub fn take_job_number(&mut self) -> usize {
        self.next_job += 1;
        self.next_job - 1
    }

    // job n's slot
    fn job_slot(&mut self, n: usize) -> error::Returns<&mut JobSlot<K, LEAN>> {
        let slot = self.jobs.iter_mut().find(|job| job.number == n);
        Ok(slot.ok_or_else(|| format!("no job {n}"))?)
    }

    // run line (read as command) on job n's session, held, on a thread of its
    // own, the lines it says going above the prompt; main_shell hears when it
    // ends
    fn spawn_job(&mut self, n: usize, line: &str, command: &Command) -> error::Returns<()> {
        self.job_slot(n)?.ran = Some((line.to_string(), command.clone()));
        let (line, command) = (line.to_string(), command.clone());
        self.spawn_work(n, move |session| session.run_one(&line, &command))
    }

    // job n's session, held, doing work on a thread of its own, the lines it
    // says going above the prompt; main_shell hears when it ends. A bot job
    // let go says no error
    fn spawn_work(
        &mut self,
        n: usize,
        work: impl FnOnce(&mut Session<K, LEAN>) -> error::Returns<()> + Send + 'static,
    ) -> error::Returns<()> {
        let events = self.events.clone();
        self.spawned += 1;
        let spawn = self.spawned;
        let slot = self.job_slot(n)?;
        let Some(JobRun::Held(mut session)) = slot.run.take() else {
            return Err(format!("job {n} runs already").into());
        };
        slot.stopped = false;
        slot.spawn = spawn;
        session.live = true;
        let thread = std::thread::Builder::new().spawn(move || {
            let dropped = session.dropped.clone();
            let failed = (work(&mut session).err())
                .filter(|_| !dropped.load(std::sync::atomic::Ordering::SeqCst))
                .map(|err| err.to_string());
            // with main_shell gone, no one waits to hear it
            events.send(Event::Done(n, spawn)).ok();
            (session, failed)
        });
        match thread {
            Ok(thread) => {
                slot.run = Some(JobRun::Running(thread));
                Ok(())
            }
            Err(err) => Err(err.into()),
        }
    }

    // job n's thread joined, once it has ended (or waiting for it to, with
    // wait), its session held; an error it ended with, said
    fn join_job(&mut self, n: usize, wait: bool) -> error::Returns<()> {
        let slot = self.job_slot(n)?;
        let thread = match slot.run.take() {
            Some(JobRun::Running(thread)) if wait || thread.is_finished() => thread,
            run => {
                slot.run = run;
                return Ok(());
            }
        };
        let (mut session, failed) = thread.join().map_err(|_| format!("job {n} failed"))?;
        // what a gcg load job fetched is loaded here, unless it was stopped
        let fetched = session.fetched.take().filter(|_| !slot.stopped);
        // a bot job's move is played here, unless it was let go
        let ended = (slot.kind == Work::Bot.kind())
            .then(|| session.bot_pick.take())
            .filter(|_| !slot.dropped.load(std::sync::atomic::Ordering::SeqCst));
        slot.run = Some(JobRun::Held(session));
        if let Some(failed) = failed {
            writeln!(self.out(), "job {n}: error: {failed}")?;
        }
        if let Some(fetched) = fetched {
            if let Err(failed) = self.load_gcg_bytes(&fetched) {
                writeln!(self.out(), "job {n}: error: {failed}")?;
            }
            self.bots_move(false)?;
        }
        if let Some(picked) = ended {
            self.bot_job_ended(n, picked)?;
        }
        Ok(())
    }

    // a line that ends with &: at a terminal, a gcg load from the web runs as
    // a job (start_gcg_load); any other line, and one where no printer is,
    // runs as run runs it
    pub fn run_in_background(
        &mut self,
        line: &str,
        command: &Command,
        typed: bool,
    ) -> error::Returns<Option<usize>> {
        if self.printer.is_some()
            && let Command::Shell(commands::ShellCommand::Gcg {
                what: commands::Gcg::Load(load),
            }) = command
            && gcg_source(load).is_some_and(|source| !matches!(source, GcgSource::File(_)))
        {
            // ps shows the source as typed: its flag, then its value
            let at = match load {
                commands::GcgLoad {
                    woogles: Some(id), ..
                } => format!("--woogles {id}"),
                commands::GcgLoad { xt: Some(n), .. } => format!("--xt {n}"),
                commands::GcgLoad { url: Some(url), .. } => format!("--url {url}"),
                commands::GcgLoad { file, .. } => file
                    .iter()
                    .map(|file| error::ShellWord(file).to_string())
                    .collect(),
            };
            return self.start_gcg_load(line, command, &at).map(Some);
        }
        self.run(line, command, typed)
    }

    // a gcg load from the web started as a job, the prompt free while the site
    // answers, the game it gives loaded once it ends: the job of the gcg load
    // before it, stopped first if it runs, else a new one, which leaves the
    // current job as it was. Its number
    fn start_gcg_load(&mut self, line: &str, command: &Command, at: &str) -> error::Returns<usize> {
        self.stop_gcg_loads()?;
        let kind = Work::GcgLoad.kind();
        let n = match self.jobs.iter().find(|job| job.kind == kind) {
            Some(job) => job.number,
            None => {
                let current = self.current;
                let n = self.new_job(&Work::GcgLoad)?;
                self.current = current;
                n
            }
        };
        self.job_slot(n)?.at = at.to_string();
        self.spawn_job(n, line, command)?;
        Ok(n)
    }

    // every gcg load job that runs stopped, so that the last gcg load wins
    fn stop_gcg_loads(&mut self) -> error::Returns<()> {
        let kind = Work::GcgLoad.kind();
        let running = (self.jobs.iter())
            .filter(|job| job.kind == kind && matches!(job.run, Some(JobRun::Running(_))))
            .map(|job| job.number)
            .collect::<Vec<_>>();
        for n in running {
            self.stop_job(n)?;
        }
        Ok(())
    }

    // a new game from a GCG file's bytes, as gcg load starts it
    fn load_gcg_bytes(&mut self, bytes: &[u8]) -> error::Returns<()> {
        let mut moves = gcg_moves(&gcg_decode(bytes)?)?;
        self.load_moves(&mut moves)?;
        self.mark_saved();
        Ok(())
    }

    // job n's thread, the one spawn counts, ended: joined (it has all but
    // returned), unless the job runs on another since or is gone
    pub fn job_ended(&mut self, n: usize, spawn: u64) -> error::Returns<()> {
        if (self.jobs.iter()).any(|job| job.number == n && job.spawn == spawn) {
            self.join_job(n, true)?;
        }
        Ok(())
    }

    // every job whose thread has ended, joined
    pub fn reap_jobs(&mut self) -> error::Returns<()> {
        let mut at = 0;
        while let Some(job) = self.jobs.get(at) {
            let n = job.number;
            self.join_job(n, false)?;
            // a bot job that ended is let go, and its slot taken by the last
            if self.jobs.get(at).is_some_and(|job| job.number == n) {
                at += 1;
            }
        }
        self.share_threads(None)
    }

    // the threads this shell runs on, in all: a foreground command runs on
    // that many, and the running jobs share them, each at least one, a sim
    // stopped and gone on where it stopped when its share changes
    pub fn use_threads(&mut self, requested: i64) -> error::Returns<()> {
        self.threads = parallelism::requested(requested);
        self.share_threads(None)
    }

    // the threads shared among the running jobs and job starting, if it is
    // one: the first of them the one more where they do not divide evenly
    fn share_threads(&mut self, starting: Option<usize>) -> error::Returns<()> {
        let sharing = |job: &JobSlot<K, LEAN>| starting == Some(job.number) || runs(job);
        let jobs = self.jobs.iter().filter(|job| sharing(job)).count();
        if jobs == 0 {
            return Ok(());
        }
        let (each, extra) = (self.threads / jobs, self.threads % jobs);
        let mut rank = 0;
        for at in 0..self.jobs.len() {
            let job = &self.jobs[at];
            if !sharing(job) {
                continue;
            }
            let share = (each + usize::from(rank < extra)).max(1);
            rank += 1;
            if job.threads == share {
                continue;
            }
            let (n, goes_on) = (job.number, runs(job) && job.kind == Work::Sim.kind());
            if goes_on {
                self.stop_job(n)?;
            }
            let slot = self.job_slot(n)?;
            slot.threads = share;
            let ran = slot.ran.clone();
            if let Some(JobRun::Held(session)) = &mut slot.run {
                session.use_threads_of_job(share);
            }
            if let (true, Some((line, command))) = (goes_on, ran) {
                self.spawn_job(n, &line, &command)?;
            }
        }
        Ok(())
    }

    // what a job's sim, inference, and pre-endgame run on from here on
    fn use_threads_of_job(&mut self, threads: usize) {
        self.threads = threads;
        if let Some(sim) = &mut self.sim {
            sim.sim.use_threads(threads);
        }
        if let Some((_, sim)) = &mut self.sim_kept {
            sim.use_threads(threads);
        }
    }

    // threads, and threads N: the threads in all, and each running job's share
    pub(super) fn threads_command(
        &mut self,
        requested: Option<i64>,
        out: &mut impl Write,
    ) -> error::Returns<()> {
        if let Some(requested) = requested {
            self.use_threads(requested)?;
        }
        writeln!(out, "threads {}", self.threads)?;
        for job in self.jobs.iter().filter(|job| runs(job)) {
            writeln!(out, "job {}: {} threads", job.number, job.threads)?;
        }
        Ok(())
    }

    // stop job n's thread where it is, as pause stops a command, its work kept
    // to go on with (it says what it found so far)
    pub fn stop_job(&mut self, n: usize) -> error::Returns<()> {
        let slot = self.job_slot(n)?;
        if matches!(slot.run, Some(JobRun::Running(_))) {
            raise(&slot.stop);
            slot.stopped = true;
        }
        // a bot job's thread waits where it is, its work kept, for fg to set
        // it going again, unless it is let go
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        if slot.kind == Work::Bot.kind() && !slot.dropped.load(seq_cst) {
            return Ok(());
        }
        let stop = slot.stop.clone();
        let joined = self.join_job(n, true);
        stop.store(false, std::sync::atomic::Ordering::SeqCst);
        joined
    }

    // job n stopped and gone, its session kept for a job after it
    pub fn kill_job(&mut self, n: usize) -> error::Returns<()> {
        // a bot job is let go, its thread woken if it waits
        let slot = self.job_slot(n)?;
        if slot.kind == Work::Bot.kind() {
            raise(&slot.dropped);
            if let Some(JobRun::Running(thread)) = &slot.run {
                thread.thread().unpark();
            }
        }
        self.stop_job(n)?;
        let at = (self.jobs.iter().position(|job| job.number == n)).ok_or("no such job")?;
        let slot = self.jobs.swap_remove(at);
        slot.dropped
            .store(false, std::sync::atomic::Ordering::SeqCst);
        (self.inferences.lock().map_err(|_| "a job failed")?).remove(&n);
        if let Some(JobRun::Held(mut session)) = slot.run {
            session.end_sim();
            session.kept_endgame = None;
            self.spares.push(session);
        }
        if self.current == Some(n) {
            self.current = None;
        }
        // with the bot's job gone, the next command typed starts another
        if self
            .bot_job
            .as_ref()
            .is_some_and(|job| job.number == Some(n))
        {
            self.bot_job_kept = self.bot_job.take();
        }
        self.share_threads(None)
    }

    // job n made the current one, which sim and endgame commands act on
    pub fn fg_job(&mut self, n: usize) -> error::Returns<()> {
        if !self.has_job(n) {
            return Err(format!("no job {n}").into());
        }
        self.current = Some(n);
        // a bot job stopped goes on where it stopped
        let slot = self.job_slot(n)?;
        if slot.kind == Work::Bot.kind()
            && slot.stopped
            && let Some(JobRun::Running(thread)) = &slot.run
        {
            slot.stopped = false;
            slot.stop.store(false, std::sync::atomic::Ordering::SeqCst);
            thread.thread().unpark();
        }
        Ok(())
    }

    // job n to be stopped once this much time has passed
    pub fn job_deadline(&mut self, n: usize, after: std::time::Duration) -> error::Returns<()> {
        self.job_slot(n)?.deadline = Some(std::time::Instant::now() + after);
        Ok(())
    }

    // the leave values used these: the inference tables and the bot leaves
    // kept where these hold the values they were made of (the same leaves with
    // a rack table, say), as the leaves alone are what they read, else made
    // again at their next use
    fn use_klv(&mut self, klv: std::sync::Arc<klv::Klv<kwg::Node24>>) {
        if !klv::LeavePair::new([&*self.klv, &*klv]).same_values() {
            self.infer_tables = None;
            self.inferred_steps.clear();
            self.bot_leaves = None;
        }
        self.inferred_steps.clear();
        self.klv = klv;
    }

    // the first time a job is to be stopped
    pub fn next_deadline(&self) -> Option<std::time::Instant> {
        (self.jobs.iter().filter(|job| runs(job)))
            .filter_map(|job| job.deadline)
            .min()
    }

    // each job whose time has passed, stopped
    pub fn stop_late_jobs(&mut self) -> error::Returns<()> {
        let now = std::time::Instant::now();
        for at in 0..self.jobs.len() {
            let job = &mut self.jobs[at];
            if job.deadline.is_some_and(|deadline| deadline <= now) {
                job.deadline = None;
                let n = job.number;
                self.stop_job(n)?;
            }
        }
        Ok(())
    }

    // a row for each job, by its number, as ps lists it: what it does, the
    // position, whether it runs, and how far it has got
    pub fn job_rows(&mut self) -> error::Returns<Vec<(usize, String)>> {
        self.reap_jobs()?;
        let mut rows = Vec::with_capacity(self.jobs.len());
        for job in &self.jobs {
            let state = match &job.run {
                _ if job.stopped => "stopped",
                Some(JobRun::Running(_)) => "running",
                _ => "done",
            };
            let how_far = job.how_far.lock().map_err(|_| "a job failed")?;
            let current = if self.current == Some(job.number) {
                "+"
            } else {
                " "
            };
            rows.push((
                job.number,
                format!(
                    "{:>3}{current} {:<8} {}  {state}  {how_far}",
                    job.number, job.kind, job.at
                ),
            ));
        }
        rows.sort_unstable_by_key(|(n, _)| *n);
        Ok(rows)
    }

    // run line (read as command) on job n's session, its thread stopped first
    // (saying nothing) and set going again after: a sim for the iterations it
    // had left, an endgame as it was
    fn act_on_job(&mut self, n: usize, line: &str, command: &Command) -> error::Returns<()> {
        let running = self.job_running(n);
        if running {
            let hush = self.job_slot(n)?.hush.clone();
            hush.store(true, std::sync::atomic::Ordering::SeqCst);
            let stopped = self.stop_job(n);
            hush.store(false, std::sync::atomic::Ordering::SeqCst);
            stopped?;
        }
        let live = self.live;
        let slot = self.job_slot(n)?;
        let Some(JobRun::Held(session)) = &mut slot.run else {
            return Err(format!("job {n} runs").into());
        };
        session.live = live;
        let acted = session.run_one(line, command);
        if running {
            let again = match slot.kind {
                "sim" if session.sim_left > 0 => {
                    let left = session.sim_left;
                    let command = Command::Analysis(commands::AnalysisCommand::Sim {
                        iterations: Some(left),
                        what: None,
                    });
                    Some((format!("sim {left}"), command))
                }
                "sim" => None,
                _ => slot.ran.clone(),
            };
            if let Some((line, command)) = again {
                self.spawn_job(n, &line, &command)?;
            }
        }
        acted
    }

    // an endgame command's solve, valuing the move played too if given: of the
    // endgame for the side to move to its end, or with tiles in the bag, of
    // the pre-endgame, stopping at the memory cap or at the pause flag; the
    // last endgame's solves, if they were of this position, go on where they
    // stopped. What it found, and its progress (unless quiet) through the
    // printer if given, else to the terminal's error stream: each pass of the
    // best move's search said as it ends, with the time since t0
    fn endgame_step(
        &mut self,
        played: Option<&(movegen::Play, bool)>,
        t0: std::time::Instant,
        printer: Option<&Printer>,
    ) -> error::Returns<String> {
        use std::fmt::Write as _;
        let mut found = String::new();
        let limits = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        // the last endgame's solves, if they were of this position, go on
        // where they stopped, on the solver as they left it
        let of = self.endgame_of();
        let kept = self.kept_endgame.take().filter(|kept| kept.of.same_as(&of));
        let renew = kept.is_none();
        let (mut kept, mut steer, first_moves) = match kept {
            Some(kept) => (kept.searches, kept.steer, kept.first_moves),
            None => (Vec::new(), Steer::default(), endgame::FirstMoves::default()),
        };
        let state = self.endgame_state();
        // the move played as the sim lists one: withdrawn, said so
        let played_text = match played {
            Some((play, withdrawn)) => {
                let held_walk = self.walk_vocab()?;
                let board_snapshot = &movegen::BoardSnapshot::new(
                    &state.board_tiles,
                    &self.game_config,
                    &held_walk,
                    &self.klv,
                );
                let text = self.shown_play(play, board_snapshot)?;
                let withdrawn = if *withdrawn { " withdrawn" } else { "" };
                format!("{text}{withdrawn}")
            }
            None => String::new(),
        };
        if !state.bag.is_empty() {
            if state.players.len() != 2 {
                return Err("a pre-endgame is solved with two players".into());
            }
            // what is known of the opponent's rack, before any top-up
            let other = 1 - state.turn as usize;
            let opponent_known = if self.racks_given[other] {
                self.state.players[other].rack.clone()
            } else {
                Vec::new()
            };
            let (rack, bag_size, unknown) = self.pre_endgame_rack(&state);
            // the best move's search, then the move played's, each with the
            // move it values (none: the best move)
            let mut searches = Vec::new();
            for valuing in std::iter::once(None).chain(played.cloned().map(Some)) {
                // one this position's last endgame kept goes on
                if let Some(at) = kept.iter().position(|(its, _)| *its == valuing) {
                    searches.push(kept.swap_remove(at));
                    continue;
                }
                let roots = match (&valuing, &steer.only) {
                    (Some((play, withdrawn)), _) => played_roots((play, *withdrawn)),
                    (None, None) => endgame::PegBagRoots::Every,
                    (None, Some(only)) => {
                        endgame::PegBagRoots::Only(self.root_moves(&state, only)?)
                    }
                };
                let search = pre_endgame_progress::<ScorerOf<K>, LEAN>(
                    &self.game_config,
                    (&state, &rack, &opponent_known),
                    (bag_size, unknown),
                    (roots, &self.peg),
                )?;
                searches.push((valuing, search));
            }
            let (game_config, walk, klv) = (
                &self.game_config.clone(),
                &self.walk_vocab()?,
                &self.klv.clone(),
            );
            let flipped = self.flipped();
            let name = |play: &movegen::Play| -> error::Returns<String> {
                let board_snapshot =
                    movegen::BoardSnapshot::new(&state.board_tiles, game_config, walk, klv);
                let text = coordinates::written(play.fmt(&board_snapshot)?.to_string());
                let dim = game_config.board_layout().dim();
                Ok(coordinates::shown_text(text, flipped, dim))
            };
            // the changes asked for, made to the best move's search
            if let Some((_, search)) = searches.iter_mut().find(|(its, _)| its.is_none()) {
                for (play, change) in steer.changes.drain(..) {
                    let was = search.change(&play, change);
                    writeln!(found, "{}: was {}", name(&play)?, standing_name(&was))?;
                }
            }
            let how_far = self.how_far.clone();
            let mut solver = self.take_solver::<true>(renew)?;
            let first = &steer.first;
            let solved = (searches.iter_mut())
                .map(|(valuing, search)| {
                    let passes = valuing.is_none().then_some((t0, &name as _, &*how_far));
                    let quiet = (self.quiet, printer, self.threads);
                    solve_pre_endgame(&mut solver, search, &limits, quiet, (passes, first))
                })
                .collect::<error::Returns<Vec<_>>>();
            self.keep_endgame_solver(solver)?;
            let solved = solved?;
            // kept to go on with, beside those of other moves played kept
            // before
            searches.append(&mut kept);
            self.kept_endgame = Some(KeptEndgame {
                of,
                searches,
                steer,
                first_moves,
                orders: Vec::new(),
            });
            let (solved, valued) = (&solved[0], solved.get(1));
            // a given rack known only in part holds tiles no one knows, said
            // on the line
            let topped_up = match unknown {
                0 => String::new(),
                n => format!(
                    ", for its rack topped up with {n} unknown {}",
                    text::plural(&n, "tile", "tiles")
                ),
            };
            let best = match &solved.best_move {
                Some(play) => self.shown_play(
                    play,
                    &movegen::BoardSnapshot::new(
                        &state.board_tiles,
                        &self.game_config,
                        &self.walk_vocab()?,
                        &self.klv,
                    ),
                )?,
                None => "none".to_string(),
            };
            writeln!(
                found,
                "the side to move's best move is {best}: win% {:.4}, expected game margin {}{}{topped_up}",
                solved.win_pct * 100.0,
                solved.expected_margin,
                if solved.exact { "" } else { " (provisional)" },
            )?;
            if let Some(valued) = valued {
                writeln!(
                    found,
                    "the move played, {played_text}: win% {:.4}, expected game margin {}{}",
                    valued.win_pct * 100.0,
                    valued.expected_margin,
                    if valued.exact { "" } else { " (provisional)" },
                )?;
            }
            return Ok(found);
        }
        // one solve, the move played, if given, searched first at its root
        let steering = (renew, &mut steer, played);
        let solved = if state.players.len() == 2 {
            self.solve_and_line::<true>(&state, &limits, steering, (t0, printer))
        } else {
            self.solve_and_line::<false>(&state, &limits, steering, (t0, printer))
        };
        let solved = solved.and_then(|(said, solved)| {
            found.push_str(&said);
            solved.ok_or_else(|| "every first move is paused or removed".into())
        });
        self.kept_endgame = Some(KeptEndgame {
            of,
            searches: Vec::new(),
            steer,
            first_moves,
            orders: Vec::new(),
        });
        let (solved, line, valued) = solved?;
        let gains = |value: Option<equity::Equity>| {
            value.map_or_else(|| "-".to_string(), |v| v.to_string())
        };
        writeln!(
            found,
            "the side to move gains {} on the spread from here, {}",
            gains(solved.value),
            how_solved(&solved, 0),
        )?;
        for line in line {
            writeln!(found, "{line}")?;
        }
        if let Some(valued) = valued {
            let how = match valued.exact {
                true => "exactly".to_string(),
                false => format!("as {} saw it, cut short", moves_deep(valued.depth)),
            };
            writeln!(
                found,
                "the move played, {played_text}: the side to move gains {} on the spread from here, {how}",
                gains(valued.value),
            )?;
        }
        Ok(found)
    }

    // the moves the best move's search of this position's last pre-endgame
    // valued, the best first, N of them if given: each one's chance to win,
    // its expected margin, whether it was searched to the end, and whether it
    // was cut, under how many of them it valued of how many splits, of how
    // many deals
    fn endgame_moves(&mut self, n: Option<usize>) -> error::Returns<()> {
        let count = n.unwrap_or(usize::MAX);
        if self.endgame_state().bag.is_empty() {
            return self.first_moves(count);
        }
        let of = self.endgame_of();
        let kept = (self.kept_endgame.as_ref()).filter(|kept| kept.of.same_as(&of));
        let search = kept.and_then(|kept| kept.searches.iter().find(|(its, _)| its.is_none()));
        let Some((_, search)) = search else {
            return Err("no pre-endgame of this position: endgame first".into());
        };
        let rows = search.answer_moves(0..count);
        let (splits, deals) = search.splits();
        let total = search.answer_total();
        let state = self.endgame_state();
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        let mut out = self.out();
        writeln!(
            out,
            "{} of {total} {} valued, over {splits} {} of {deals} {}",
            rows.len(),
            text::plural(&total, "move", "moves"),
            text::plural(&splits, "split", "splits"),
            text::plural(&deals, "deal", "deals")
        )?;
        for (at, row) in rows.iter().enumerate() {
            let margin = (row.expected_margin).map_or_else(|| "-".to_string(), |m| m.to_string());
            writeln!(
                out,
                "{:>3}. {}: win% {:.4}, expected game margin {margin}{}{}",
                at + 1,
                self.shown_play(&row.play, &snapshot)?,
                row.win_pct * 100.0,
                if row.exact { "" } else { " (provisional)" },
                if row.cut { ", cut" } else { "" },
            )?;
        }
        Ok(())
    }

    // with the bag empty, every first move of the side to move from state
    // valued, as kept's steering says, into kept's first moves
    fn value_first_moves<const TWO_PLAYERS: bool>(
        &mut self,
        state: &game_state::GameState,
        renew: bool,
        limits: &endgame::Limits,
        kept: &mut KeptEndgame<LEAN>,
    ) -> error::Returns<()>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        let mut given = match &kept.steer.only {
            Some(only) => Some(self.root_moves(state, only)?),
            None => None,
        };
        let mut solver = self.take_endgame_solver::<TWO_PLAYERS>(state, renew)?;
        let steer = &mut kept.steer;
        // the changes asked for, made first
        let changes = std::mem::take(&mut steer.changes);
        let steered = (|| -> error::Returns<()> {
            if !changes.is_empty() && steer.roots.is_none() {
                let plays = solver.root_plays(state.turn, &mut given)?;
                steer.roots = Some(endgame::RootSteering::new(plays.unwrap_or_default()));
            }
            if let Some(roots) = &mut steer.roots {
                for (play, change) in changes {
                    roots.change(&play, change)?;
                }
            }
            Ok(())
        })();
        let valued = steered.and_then(|()| {
            let roots = match &mut steer.roots {
                Some(roots) => roots.roots(&mut given),
                None => Some(&mut given),
            };
            match roots {
                Some(roots) => solver.value_first_moves(state.turn, limits, roots, &steer.first),
                None => Ok(Vec::new()),
            }
        });
        self.keep_endgame_solver(solver)?;
        kept.first_moves.replace(valued?, steer.roots.as_ref())
    }

    // with the bag empty, every first move of the side to move valued, as
    // steered (endgame --only, --first, and the rest), the best first, count
    // of them said: what each gains on the spread, and whether it is exact
    fn first_moves(&mut self, count: usize) -> error::Returns<()> {
        let state = self.endgame_state();
        let of = self.endgame_of();
        let kept = self.kept_endgame.take().filter(|kept| kept.of.same_as(&of));
        let renew = kept.is_none();
        let mut kept = kept.unwrap_or_else(|| KeptEndgame {
            of,
            searches: Vec::new(),
            steer: Steer::default(),
            first_moves: endgame::FirstMoves::default(),
            orders: Vec::new(),
        });
        let limits = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        let valued = match state.players.len() {
            2 => self.value_first_moves::<true>(&state, renew, &limits, &mut kept),
            _ => self.value_first_moves::<false>(&state, renew, &limits, &mut kept),
        };
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        let mut out = self.out();
        let rows = &kept.first_moves.rows;
        for (at, row) in rows.iter().take(count).enumerate() {
            let gains = (row.value).map_or_else(|| "-".to_string(), |v| v.to_string());
            writeln!(
                out,
                "{:>3}. {}: the side to move gains {gains} on the spread from here{}",
                at + 1,
                self.shown_play(&row.play, &snapshot)?,
                if row.exact { "" } else { " (provisional)" },
            )?;
        }
        drop(out);
        self.kept_endgame = Some(kept);
        valued
    }

    // how a move the best move's search of this position's last pre-endgame
    // valued does for each way the tiles the side to move cannot see may lie:
    // the opponent's rack, how many deals give it, the margin, and the chance
    // to win, and under random draws, each draw the move makes from the bag
    // with how many deals give it, its margin, and its chance to win
    fn endgame_draws(&mut self, play: &movegen::Play) -> error::Returns<()> {
        let of = self.endgame_of();
        let kept = self.kept_endgame.take().filter(|kept| kept.of.same_as(&of));
        let Some(mut kept) = kept else {
            return Err("no pre-endgame of this position: endgame first".into());
        };
        let limits = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        let rows = match kept.searches.iter_mut().find(|(its, _)| its.is_none()) {
            Some((_, search)) => self.take_solver::<true>(false).and_then(|mut solver| {
                // the search's own move, as it scored it
                let valued = search.answer_moves(0..usize::MAX);
                let found = valued.iter().find(|row| same_move(&row.play, play));
                let play = found.map_or(play, |row| &row.play);
                let splits = search.splits().0;
                let rows = solver.peg_bag_rows(search, play, 0..splits, &limits);
                self.keep_endgame_solver(solver)?;
                rows
            }),
            None => Err("no pre-endgame of this position: endgame first".into()),
        };
        self.kept_endgame = Some(kept);
        let rows = match rows? {
            Ok(rows) => rows,
            Err(missing) => return Err(format!("no rows of that move: {missing}").into()),
        };
        let mover = self.state.turn as usize;
        let mut out = self.out();
        for (at, (tiles, ways, margin)) in rows.hypotheses.iter().enumerate() {
            writeln!(
                out,
                "{:>3}. opponent {}: {ways} {}, margin {margin}, win% {:.4}",
                at + 1,
                self.rack_text(1 - mover, tiles),
                text::plural(ways, "deal", "deals"),
                rows.wins[at] * 100.0,
            )?;
            for draw in rows.draws.get(at).into_iter().flatten() {
                writeln!(
                    out,
                    "       draws {}: {} {}, margin {}, win% {:.4}",
                    self.rack_text(mover, &draw.tiles),
                    draw.ways,
                    text::plural(&draw.ways, "deal", "deals"),
                    draw.margin,
                    draw.win * 100.0,
                )?;
            }
        }
        Ok(())
    }

    // a move the last pre-endgame of this position valued, over the bag orders
    // of its class (the moves drawing as many tiles), each grouped order once
    // from the from-th on, count of them if given (all else): the tiles drawn
    // together in brackets, the told-apart orders it stands for, and the
    // move's outcome on it under the position's model with the final margin;
    // under a reply model, the outcome and margin under each, both walked at
    // once, and the bag orders the move wins under each. Walked as far as
    // asked, kept for the next asks
    fn endgame_orders(
        &mut self,
        play: &movegen::Play,
        from: usize,
        count: Option<usize>,
    ) -> error::Returns<()> {
        let of = self.endgame_of();
        let kept = self.kept_endgame.take().filter(|kept| kept.of.same_as(&of));
        let Some(mut kept) = kept else {
            return Err("no pre-endgame of this position: endgame first".into());
        };
        let limits = endgame::Limits {
            time: None,
            states: None,
            memory: self.memory.clone(),
            clock: None,
            stop: Some(self.pause.clone()),
        };
        let KeptEndgame {
            searches, orders, ..
        } = &mut kept;
        let walked = match searches.iter_mut().find(|(its, _)| its.is_none()) {
            Some((_, search)) => self.take_solver::<true>(false).and_then(|mut solver| {
                // the search's own move, as it scored it
                let valued = search.answer_moves(0..usize::MAX);
                let found = valued.into_iter().find(|row| same_move(&row.play, play));
                let bag_orders = search.bag_orders();
                let play = found.as_ref().map_or(play, |row| &row.play).clone();
                let won = found.map(|row| (row.adversarial_won_halves, row.cooperative_won_halves));
                let class = search.draw_class(&play);
                let total = search.class_count(class);
                let to = count.map_or(total, |count| from.saturating_add(count).min(total));
                let at = orders
                    .iter()
                    .position(|kept| kept.play.as_ref() == Some(&play));
                let at = at.unwrap_or_else(|| {
                    orders.push(endgame::PegOrderResults::NONE);
                    orders.len() - 1
                });
                let results = &mut orders[at];
                let done = (solver.peg_orders(search, &play, from..to, &limits, results))
                    .map(|done| matches!(done, Ok(true)));
                self.keep_endgame_solver(solver)?;
                let mut listed = Vec::new();
                search.class_orders(class, from, |place, first, rest, told, deals| {
                    if place >= to {
                        return false;
                    }
                    let orders = endgame::BigInt::product(deals, told.into());
                    listed.push((first.to_vec(), rest.to_vec(), orders, place));
                    true
                });
                done.map(|done| (done, class, total, listed, (at, won, bag_orders)))
            }),
            None => Err("no pre-endgame of this position: endgame first".into()),
        };
        let shown = walked.map(|(done, class, total, listed, (at, won, bag_orders))| {
            let results = &kept.orders[at];
            let replies = [&results.adversarial, &results.cooperative]
                .map(|model| (model.outcomes.clone(), model.leads.clone()));
            (
                done,
                class,
                total,
                listed,
                (results.outcomes.clone(), results.leads.clone()),
                (replies, won, bag_orders),
            )
        });
        self.kept_endgame = Some(kept);
        let (done, class, total, listed, (outcomes, leads), (replies, won, bag_orders)) = shown?;
        let reply = !replies[0].0.is_empty();
        let mover = self.state.turn as usize;
        let mut out = self.out();
        writeln!(
            out,
            "{class} {} drawn first: {total} grouped {}",
            text::plural(&class, "tile", "tiles"),
            text::plural(&total, "order", "orders")
        )?;
        // the bag orders won under each reply model, a tie half
        let halved = |halves: &endgame::BigInt| {
            let (mut half, mut carry) = (String::new(), 0u8);
            for digit in halves.to_string().bytes() {
                let n = carry * 10 + (digit - b'0');
                half.push((b'0' + n / 2) as char);
                carry = n % 2;
            }
            let half = half.trim_start_matches('0');
            let half = if half.is_empty() { "0" } else { half };
            match carry {
                0 => half.to_string(),
                _ => format!("{half}.5"),
            }
        };
        if let Some((Some(adversarial), Some(cooperative))) = won {
            writeln!(
                out,
                "of {bag_orders} bag {}: won {} adversarial, {} cooperative",
                text::plural(&bag_orders, "order", "orders"),
                halved(&adversarial),
                halved(&cooperative),
            )?;
        }
        for (first, rest, told, place) in listed {
            let mut groups = format!("[{}]", self.rack_text(1 - mover, &first));
            for &tile in &rest {
                groups.push_str(&self.rack_text(1 - mover, &[tile]));
            }
            let each = |(outcomes, leads): &(Vec<u8>, Vec<i32>)| {
                (outcomes.get(place).copied())
                    .filter(|outcome| matches!(outcome, b'W' | b'T' | b'L'))
                    .map(|outcome| (outcome as char, equity::Equity::new(leads[place])))
            };
            if reply {
                match (each(&replies[0]), each(&replies[1])) {
                    (Some((a, a_lead)), Some((c, c_lead))) => writeln!(
                        out,
                        "{:>5}. {groups} x{told}: adversarial {a}, margin {a_lead}; cooperative {c}, margin {c_lead}",
                        place + 1,
                    )?,
                    _ => writeln!(out, "{:>5}. {groups} x{told}: not walked", place + 1)?,
                }
                continue;
            }
            match outcomes.get(place).copied() {
                Some(outcome @ (b'W' | b'T' | b'L')) => writeln!(
                    out,
                    "{:>5}. {groups} x{told}: {}, margin {}",
                    place + 1,
                    outcome as char,
                    equity::Equity::new(leads[place]),
                )?,
                _ => writeln!(out, "{:>5}. {groups} x{told}: not walked", place + 1)?,
            }
        }
        if !done {
            writeln!(out, "stopped: ask again to go on")?;
        }
        Ok(())
    }

    // an endgame command's steering of the side to move's first moves, kept
    // with this position's solves for the next: only these moves searched,
    // these searched first, in order (moves split by commas), or one move
    // added, removed, paused, or resumed
    fn steer_endgame(&mut self, steer: &commands::EndgameSteer) -> error::Returns<()> {
        // moves split by commas
        let mut plays_of = |moves: &[String]| -> error::Returns<Vec<movegen::Play>> {
            let mut plays = Vec::new();
            for words in moves.split(|word| word == ",") {
                let words = words.iter().map(|word| word.trim_end_matches(','));
                let words = words.map(String::from).collect::<Vec<_>>();
                if !words.is_empty() {
                    plays.push(self.read_play(&words)?);
                }
            }
            Ok(plays)
        };
        let only = steer.only.as_deref().map(&mut plays_of).transpose()?;
        let first = steer.first.as_deref().map(&mut plays_of).transpose()?;
        let mut changes = Vec::new();
        for (moves, change) in [
            (&steer.add, endgame::PegBagChange::Add),
            (&steer.remove, endgame::PegBagChange::Remove),
            (&steer.pause, endgame::PegBagChange::Pause),
            (&steer.resume, endgame::PegBagChange::Resume),
        ] {
            if let Some(moves) = moves {
                changes.push((self.read_play(moves)?, change));
            }
        }
        if only.as_ref().is_some_and(Vec::is_empty) {
            return Err(
                "endgame --only MOVE[, MOVE...], endgame --first [MOVE[, MOVE...]], or endgame --add|--remove|--pause|--resume MOVE"
                    .into(),
            );
        }
        let of = self.endgame_of();
        let kept = self.kept_endgame.take().filter(|kept| kept.of.same_as(&of));
        let mut kept = kept.unwrap_or_else(|| KeptEndgame {
            of,
            searches: Vec::new(),
            steer: Steer::default(),
            first_moves: endgame::FirstMoves::default(),
            orders: Vec::new(),
        });
        if let Some(only) = only {
            kept.searches.clear();
            kept.steer.roots = None;
            kept.steer.only = Some(only);
        }
        if let Some(first) = first {
            kept.steer.first = first;
        }
        kept.steer.changes.extend(changes);
        self.kept_endgame = Some(kept);
        Ok(())
    }

    // an endgame command's settings given, made this session's for its
    // endgames from now on (the endgame kept to go on with forgotten where any
    // is given): with no game, or the game over, none
    fn endgame_settings(&mut self, settings: &commands::EndgameSettings) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        if let Some(&[k, n]) = settings.part.as_deref() {
            if k == 0 || k > n {
                return Err("endgame --part K N, K from 1 to N".into());
            }
            self.peg.part = (k - 1, n);
        }
        if let Some(model) = settings.model.clone() {
            self.peg.model = match model {
                commands::Model::InfoSets => endgame::PegModel::InfoSets,
                commands::Model::Determinized => endgame::PegModel::Determinized,
                commands::Model::RandomDraws => endgame::PegModel::RandomDraws,
                commands::Model::Adversarial => endgame::PegModel::Adversarial,
                commands::Model::Cooperative => endgame::PegModel::Cooperative,
            };
        }
        if let Some(estimates) = settings.estimates() {
            self.peg.estimates = estimates;
        }
        if let Some(cuts) = settings.cuts() {
            self.peg.cuts = cuts;
        }
        if settings.given() {
            self.kept_endgame = None;
        }
        Ok(())
    }

    // after a command: at a terminal, the bot job let go where the game's end
    // is no longer what it searched (ends_as), and with start, a job started
    // for the bot to move at the game's end, unless one is there already, run
    // or stopped (bot_job_start); with no printer, with start, the bots move
    // here (bots_move_here)
    fn bots_move(&mut self, start: bool) -> error::Returns<()> {
        if self.printer.is_none() {
            return match start {
                true => self.bots_move_here(),
                false => Ok(()),
            };
        }
        if let Some(job) = &self.bot_job
            && !self.ends_as(job)
        {
            let number = job.number;
            self.bot_job_kept = self.bot_job.take();
            if let Some(n) = number {
                self.kill_job(n)?;
            }
        }
        if start && self.bot_job.is_none() {
            self.bot_job_start()?;
        }
        Ok(())
    }

    // whether the game's end is what job is of: the game's moves, the rack
    // given at its end, the players, whose racks are given, and the tables
    fn ends_as(&self, job: &BotJob) -> bool {
        let Some(game) = &self.game else {
            return false;
        };
        fn end_rack(game: &Game) -> Option<&Vec<u8>> {
            game.rack.as_ref().filter(|_| game.at == game.turns.len())
        }
        let same_kind = |(kind, theirs): (&PlayerKind, &PlayerKind)| match (kind, theirs) {
            (PlayerKind::Human, PlayerKind::Human) | (PlayerKind::Given, PlayerKind::Given) => true,
            (PlayerKind::Bot(bot), PlayerKind::Bot(theirs)) => std::sync::Arc::ptr_eq(bot, theirs),
            _ => false,
        };
        game.seed == job.game.seed
            && game.start == job.game.start
            && game.turns == job.game.turns
            && game.nonstandard == job.game.nonstandard
            && end_rack(game) == end_rack(&job.game)
            && self.racks_given == job.given
            && self.tables() == job.tables
            && self.players.len() == job.players.len()
            && self.players.iter().zip(&job.players).all(same_kind)
    }

    // once the game is over, the bot after the last mover
    fn acting_bot(&self) -> Option<usize> {
        let game = self.game.as_ref()?;
        let acting = match self.final_scores {
            None => self.state.turn as usize,
            Some(_) => (game.first_turn() + game.at) % self.players.len(),
        };
        matches!(self.players[acting], PlayerKind::Bot(_)).then_some(acting)
    }

    fn bot_acts(&self) -> bool {
        match self.acting_bot().map(|acting| &self.players[acting]) {
            Some(PlayerKind::Bot(bot)) => {
                self.final_scores.is_none()
                    || !matches!(bot.args.challenge, move_picker::BotChallenge::Never)
            }
            _ => false,
        }
    }

    // the game's last move shown, as goto end shows it, where it is not
    fn show_end(&mut self) -> error::Returns<()> {
        if (self.game.as_ref()).is_some_and(|game| game.at < game.turns.len()) {
            self.change(|game| {
                if let Some(game) = game {
                    game.at = game.turns.len();
                    game.rack = None;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    // a job for the bot to move at the game's end, the game not over, on a
    // session of its own showing that end, listed by ps but not made the
    // current job; where no bot is to move there, that is kept (a job of no
    // number), so that the end is not looked at again till it changes
    fn bot_job_start(&mut self) -> error::Returns<()> {
        let Some(mut job) = self.bot_job_record()? else {
            return Ok(());
        };
        let at_end = (self.game.as_ref()).is_some_and(|game| game.at == game.turns.len());
        if at_end && !self.bot_acts() {
            self.bot_job = Some(job);
            return Ok(());
        }
        let mut session = self.job_session()?;
        if let Err(err) = session.show_end() {
            self.spares.push(session);
            return Err(err);
        }
        if !session.bot_acts() {
            self.spares.push(session);
            self.bot_job = Some(job);
            return Ok(());
        }
        let n = self.add_job(&Work::Bot, session)?;
        job.number = Some(n);
        self.bot_job = Some(job);
        self.share_threads(Some(n))?;
        self.spawn_work(n, Session::bot_job_move)
    }

    // the record of a bot job for the game's end, none where there is no game
    // or no bot in it; made in the memory of the one let go last, if any
    fn bot_job_record(&mut self) -> error::Returns<Option<BotJob>> {
        let Some(game) = &self.game else {
            return Ok(None);
        };
        if !(self.players.iter()).any(|player| matches!(player, PlayerKind::Bot(_))) {
            return Ok(None);
        }
        let at_end = game.at == game.turns.len();
        let kinds = (self.players.iter()).map(|player| match player {
            PlayerKind::Human => PlayerKind::Human,
            PlayerKind::Given => PlayerKind::Given,
            PlayerKind::Bot(bot) => PlayerKind::Bot(std::sync::Arc::clone(bot)),
        });
        let mut job = match self.bot_job_kept.take() {
            Some(mut job) => {
                job.number = None;
                job.game.clone_from(game);
                job.players.clear();
                job.players.extend(kinds);
                job.given.clone_from(&self.racks_given);
                job.tables = self.tables();
                job
            }
            None => BotJob {
                number: None,
                game: game.clone(),
                players: kinds.collect(),
                given: self.racks_given.clone(),
                tables: self.tables(),
            },
        };
        if !at_end {
            job.game.at = job.game.turns.len();
            job.game.rack = None;
        }
        Ok(Some(job))
    }

    // a bot job's work: the pick of the bot that acts, kept in bot_pick
    fn bot_job_move(&mut self) -> error::Returns<()> {
        self.bot_pick = None;
        let acting = self.acting_bot().ok_or("no bot to move")?;
        let PlayerKind::Bot(bot) = &self.players[acting] else {
            return Err("no bot to move".into());
        };
        let bot = std::sync::Arc::clone(bot);
        self.bot_pick = Some(self.bot_picks(&bot)?);
        Ok(())
    }

    // bot job n ended, let go: what it picked, if any, done at the game's end
    // where that is still the end it searched, and a job started for the next
    // bot to act; with none picked (it failed), the next command typed starts
    // another
    fn bot_job_ended(&mut self, n: usize, picked: Option<BotPick>) -> error::Returns<()> {
        let job = self.bot_job.take_if(|job| job.number == Some(n));
        self.kill_job(n)?;
        let ends_as = job.as_ref().is_some_and(|job| self.ends_as(job));
        if job.is_some() {
            self.bot_job_kept = job;
        }
        match picked {
            None => Ok(()),
            Some(pick) if ends_as => {
                let challenged = matches!(pick, BotPick::Challenge(_));
                self.play_at_end(pick)?;
                // this end is done with: not looked at again till it changes
                if self.final_scores.is_some() && (challenged || self.bot_job_kept.is_some()) {
                    self.bot_job = self.bot_job_record()?;
                    return Ok(());
                }
                self.bots_move(true)
            }
            Some(_) => self.bots_move(true),
        }
    }

    // a bot's pick done at the game's end, logged as its play or challenge:
    // where an earlier move is shown, logged between a goto end and a goto
    // back (with the rack given there given again), the move shown left as it
    // was, only the bot's move said
    fn play_at_end(&mut self, pick: BotPick) -> error::Returns<()> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let shown = game.at;
        if shown == game.turns.len() {
            return self.bot_does(pick);
        }
        let rack = game.rack.clone();
        let printing = std::mem::replace(&mut self.printing, false);
        let goto = |session: &mut Self, line: &str, n: commands::Upto| {
            session.run_one(line, &Command::Move(commands::MoveCommand::Goto { n }))
        };
        let played = goto(self, "goto end", commands::Upto::End)
            .and_then(|()| self.bot_does(pick))
            .and_then(|()| goto(self, &format!("goto {shown}"), commands::Upto::Move(shown)))
            .and_then(|()| match rack {
                Some(rack) => {
                    let tiles = match &rack[..] {
                        [] => "-".to_string(),
                        rack => self.game_config.alphabet().fmt_rack(rack).to_string(),
                    };
                    let line = format!("rack {tiles}");
                    let rack = commands::MoveCommand::Rack { n: None, tiles };
                    self.run_one(&line, &Command::Move(rack))
                }
                None => Ok(()),
            });
        self.printing = printing;
        played
    }

    // the bot to move plays play, logged as its play, said as it moves
    fn bot_plays(&mut self, play: &movegen::Play) -> error::Returns<()> {
        let mover = self.state.turn as usize;
        self.run_as_played(play, |session, _| {
            writeln!(
                session.out(),
                "player {}: {}",
                mover + 1,
                session.shown_text(session.computer_says(play)?)
            )?;
            Ok(())
        })
    }

    fn bot_does(&mut self, pick: BotPick) -> error::Returns<()> {
        match pick {
            BotPick::Play(play) => self.bot_plays(&play),
            BotPick::Challenge(words) => self.bot_challenges(words),
            BotPick::Nothing => Ok(()),
        }
    }

    // run as the challenge command it is logged as
    fn bot_challenges(&mut self, words: Vec<String>) -> error::Returns<()> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let challenger = (game.first_turn() + game.at) % self.players.len();
        let mut line = std::mem::take(&mut self.played_line);
        line.clear();
        line.push_str("challenge");
        for word in &words {
            line.push(' ');
            line.push_str(word);
        }
        let command = Command::Move(commands::MoveCommand::Challenge { words });
        let ran = (|| {
            writeln!(self.out(), "player {}: {line}", challenger + 1)?;
            self.run_one(&line, &command)
        })();
        self.played_line = line;
        ran
    }

    fn bot_picks(&mut self, bot: &Bot) -> error::Returns<BotPick> {
        if let Some(words) = self.bot_challenge(&bot.args)? {
            return Ok(BotPick::Challenge(words));
        }
        if self.final_scores.is_some() {
            return Ok(BotPick::Nothing);
        }
        Ok(BotPick::Play(self.bot_move(&bot.args, &bot.files)?))
    }

    // the words to name: none is every word it made
    fn bot_challenge(&mut self, bot: &move_picker::BotArgs) -> error::Returns<Option<Vec<String>>> {
        if matches!(bot.challenge, move_picker::BotChallenge::Never) {
            return Ok(None);
        }
        let players = self.players.len();
        let Some(game) = &self.game else {
            return Ok(None);
        };
        let Some(last) = game.at.checked_sub(1) else {
            return Ok(None);
        };
        let challenger = (game.first_turn() + game.at) % players;
        let maker = (game.first_turn() + last) % players;
        if matches!(self.players[maker], PlayerKind::Bot(_))
            || Self::challengeable(&self.game, players).is_err()
        {
            return Ok(None);
        }
        let facts = self.challenge_facts(&[])?;
        if facts.exchange && !facts.forbidden {
            return Ok(None);
        }
        let mut words = Vec::new();
        if matches!(bot.challenge, move_picker::BotChallenge::Advantage) {
            if facts.stands() {
                return Ok(None);
            }
            if self.challenge_rule != ChallengeRule::Triple && !facts.forbidden {
                let mut gen_moves = bot.gen_moves(&self.game_config, self.kwg()?);
                gen_moves.tilt_by_rng(&mut self.position_seed().rng());
                let values = self.challenge_values(&mut gen_moves, &facts, (challenger, maker))?;
                if values.withdrawn.value() < values.stand.value() {
                    return Ok(None);
                }
            }
            let mut named = Vec::<&Vec<u8>>::new();
            for word in &facts.invalid {
                if !named.contains(&word) {
                    named.push(word);
                    let mut text = String::new();
                    self.push_word(&mut text, word)?;
                    words.push(text);
                }
            }
        }
        Ok(Some(words))
    }

    // a move that ended the game stands at the final spread; no reply counts 0
    fn challenge_values(
        &mut self,
        gen_moves: &mut move_filter::GenMoves<'_>,
        facts: &ChallengeFacts,
        (challenger, maker): (usize, usize),
    ) -> error::Returns<ChallengeValues> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let last = game.at.checked_sub(1).ok_or("no move to challenge")?;
        self.challenged.clone_from(&game.turns[last].play);
        let mut rng = game.seed.rng();
        let scale = f64::from(equity::SCALE);
        let spread =
            |challenger: i32, maker: i32| (i64::from(challenger) - i64::from(maker)) as f64 / scale;
        let before = &facts.before;
        let spread_before = spread(
            before.players[challenger].score.raw(),
            before.players[maker].score.raw(),
        );
        let withdrawn = self.challenge_side(gen_moves, before, challenger, spread_before, true)?;
        let stand = match &self.final_scores {
            Some(scores) => ChallengeSide {
                spread: spread(scores[challenger], scores[maker]),
                best: 0.0,
                reply: 0.0,
            },
            None => {
                let mut after = facts.before.clone();
                after.play_of::<ScorerOf<K>, _>(&self.game_config, &mut rng, &self.challenged)?;
                let spread_after = spread(
                    after.players[challenger].score.raw(),
                    after.players[maker].score.raw(),
                );
                self.challenge_side(gen_moves, &after, challenger, spread_after, false)?
            }
        };
        Ok(ChallengeValues { stand, withdrawn })
    }

    fn challenge_side(
        &mut self,
        gen_moves: &mut move_filter::GenMoves<'_>,
        state: &game_state::GameState,
        challenger: usize,
        spread: f64,
        withdrawn: bool,
    ) -> error::Returns<ChallengeSide> {
        self.challenge_kept.clear();
        if withdrawn {
            match &self.challenged {
                movegen::Play::Exchange { tiles } => {
                    self.challenge_tiles.clear();
                    self.challenge_tiles.extend_from_slice(tiles);
                }
                play => inferred::placed_tiles_of::<ScorerOf<K>>(play, &mut self.challenge_tiles),
            }
            self.challenge_kept.push(&self.challenge_tiles, 1.0)?;
        }
        let vocab = self.vocab()?;
        let player = &state.players[challenger];
        let board_snapshot =
            &movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &vocab, &self.klv);
        self.move_generator.gen_by(
            gen_moves,
            &movegen::GenMovesParams {
                board_snapshot,
                rack: &player.rack,
                max_gen: 1,
                num_exchanges_by_this_player: player.num_exchanges,
                pass_policy: movegen::PassPolicy::OnlyWhenForced,
                dynamic_leaves: None,
            },
        )?;
        let mut rng = self.position_seed().rng();
        let best = self.move_generator.plays().first().ok_or("no move")?;
        let reply = if self
            .game_config
            .supports(game_config::Op::Inference)
            .is_ok()
        {
            let tables = infer_tables_for::<K::Moves>(
                &mut self.infer_tables,
                &self.game_config,
                &self.klv,
                &self.memory,
            )?;
            infer::reply_over(
                tables,
                &mut self.infer_generator,
                board_snapshot,
                &player.rack,
                &self.challenge_kept,
                &best.play,
                (self.threads, move_picker::DEFAULT_NUM_SIM_ITERS, &mut rng),
            )?
            .map_or(0.0, |(reply, _)| reply.mean)
        } else {
            0.0
        };
        Ok(ChallengeSide {
            spread,
            best: best.equity.as_f64(),
            reply,
        })
    }

    // while the side to move is the computer's, the game is not over, and its
    // last move is shown, the computer moves, logged as its play
    fn bots_move_here(&mut self) -> error::Returns<()> {
        loop {
            let Some(acting) = self.acting_bot() else {
                return Ok(());
            };
            let PlayerKind::Bot(bot) = &self.players[acting] else {
                return Ok(());
            };
            let Some(game) = &self.game else {
                return Ok(());
            };
            if game.at != game.turns.len() {
                return Ok(());
            }
            let bot = std::sync::Arc::clone(bot);
            let over = self.final_scores.is_some();
            // a game over has its end looked at once, till it changes
            if over
                && (matches!(bot.args.challenge, move_picker::BotChallenge::Never)
                    || (self.bot_job.as_ref()).is_some_and(|job| self.ends_as(job)))
            {
                return Ok(());
            }
            let pick = self.bot_picks(&bot)?;
            self.bot_does(pick)?;
            if over && self.final_scores.is_some() {
                self.bot_job = self.bot_job_record()?;
                return Ok(());
            }
        }
    }

    // run a computer's play as the play command it is logged as, the line and
    // its words made in the session's kept buffers; said first writes out what
    // the computer says, given the line
    fn run_as_played(
        &mut self,
        play: &movegen::Play,
        said: impl FnOnce(&Self, &str) -> error::Returns<()>,
    ) -> error::Returns<()> {
        let mut line = std::mem::take(&mut self.played_line);
        let mut words = std::mem::take(&mut self.played_words);
        line.clear();
        line.push_str("play ");
        let ran = (self.write_play_text(play, &mut line)).and_then(|()| said(self, &line));
        // the move's words, after play
        let mut count = 0;
        for word in line.split_whitespace().skip(1) {
            match words.get_mut(count) {
                Some(kept) => {
                    kept.clear();
                    kept.push_str(word);
                }
                None => words.push(word.to_string()),
            }
            count += 1;
        }
        words.truncate(count);
        let command = Command::Move(commands::MoveCommand::Play { play: words });
        let ran = ran.and_then(|()| self.run_one(&line, &command));
        self.played_line = line;
        if let Command::Move(commands::MoveCommand::Play { play }) = command {
            self.played_words = play;
        }
        ran
    }

    // run one command. A command that changes the session is logged as line
    // (new with the seed it used, a short command as its long form, bot as the
    // move it chose, gcg load as the commands it runs), but sim commands are
    // not (they are analysis, which any change to the game ends); a command
    // that fails changes nothing, except gcg load, which keeps the game it
    // made up to the line that failed
    fn run_one(&mut self, line: &str, command: &Command) -> error::Returns<()> {
        // what is logged: an empty String logs the line as it was typed
        let logged = match command {
            Command::Setup(commands::SetupCommand::Kwg { file: path }) => {
                let kwg = match self.kwgs_read.get(path) {
                    Some(kwg) => kwg.clone(),
                    None => {
                        // a .kbwg is in the layout the engine works in; a kwg
                        // is repacked into it as it loads
                        let kwg = std::sync::Arc::new(kwg::kbwg_from_bytes_alloc(
                            crate::whole_file::read_whole(path)?,
                            path.as_os_str().as_encoded_bytes().ends_with(b".kbwg"),
                        )?);
                        self.kwgs_read.insert(path.clone(), kwg.clone());
                        kwg
                    }
                };
                let alphabet_len = self.game_config.alphabet().len();
                if !kwg.fits_alphabet(alphabet_len) {
                    let path = error::ShellWord(path);
                    return Err(format!("{path} has tiles past these rules' {alphabet_len}").into());
                }
                self.use_kwg(path, kwg)?;
                String::new()
            }
            Command::Setup(commands::SetupCommand::Klv {
                file: path,
                racks,
                racks_build,
            }) => {
                // a rack table is read with its leaves, so it can only ever
                // serve the leaves it came in with
                let read_as = (path.clone(), rack_source(racks, *racks_build));
                let klv = match self.klvs_read.get(&read_as) {
                    Some(klv) => klv.clone(),
                    None => {
                        let klv = if read_as.0 == no_leaves().0 {
                            klv::Klv::<kwg::Node24>::empty()?
                        } else {
                            klv::kbwg_from_bytes_alloc(crate::whole_file::read_whole(path)?)?
                        };
                        let klv = match &read_as.1 {
                            None => klv,
                            Some(RackSource::File(racks)) => {
                                let krt = crate::whole_file::read_whole(racks)?;
                                let len = self.game_config.alphabet().len();
                                racks::RackTable::check_krt(&krt, len)?;
                                let table = racks::RackTable::from_krt(&klv, &krt);
                                klv.with_racks(table)
                            }
                            Some(RackSource::Build) => {
                                let table = racks::RackTable::from_klv(
                                    &klv,
                                    &self.game_config,
                                    self.threads,
                                )?;
                                klv.with_racks(table)
                            }
                        };
                        self.game_config.check_klv(&klv)?;
                        let klv = std::sync::Arc::new(klv);
                        self.klvs_read.insert(read_as, klv.clone());
                        klv
                    }
                };
                self.use_klv(klv);
                String::new()
            }
            Command::Setup(commands::SetupCommand::Preset(commands::Preset {
                written: Some(written),
                ..
            })) => {
                let (tiles, board) = &self.preset_parts;
                let sources = (tiles.source(), board.source());
                match written {
                    commands::PresetText::Show => {
                        let mut text = String::new();
                        game_config::write_preset_text(
                            sources,
                            self.flipped(),
                            &self.game_config,
                            &mut text,
                        )?;
                        write!(self.out(), "{text}")?;
                    }
                    commands::PresetText::Save { file, replace } => {
                        let path = path_to_write(file.clone(), *replace);
                        let flipped = self.flipped();
                        crate::whole_file::write_whole(&path, *replace, |out| {
                            let mut text = String::new();
                            game_config::write_preset_text(
                                sources,
                                flipped,
                                &self.game_config,
                                &mut text,
                            )?;
                            out.write_all(text.as_bytes())?;
                            Ok(())
                        })?;
                    }
                }
                String::new()
            }
            Command::Setup(commands::SetupCommand::Preset(commands::Preset {
                written: None,
                game: game_args,
                coordinates,
            })) => {
                // the rules made afresh each time the line runs: every part
                // from the preset it names (a bundled one, or a file read as
                // the line runs, never again after), then its flags; with
                // flags alone, the rules played by, only the flags' parts
                // changed
                let parts = preset_parts_on(game_args, &self.preset_parts)?;
                let preset_flipped = preset_flipped_of(game_args)?;
                let game_config = K::rules(game_args, &self.game_config)?;
                self.use_rules(std::sync::Arc::new(game_config))?;
                self.preset_parts = parts;
                if let Some(which) = coordinates {
                    self.use_coordinates(matches!(which, commands::Coordinates::Flipped), true);
                } else if let Some(flipped) = preset_flipped {
                    self.use_coordinates(flipped, false);
                }
                String::new()
            }
            Command::Setup(commands::SetupCommand::Position(typed)) => {
                self.position_command(typed)?
            }
            Command::Setup(commands::SetupCommand::New {
                same,
                rotate,
                swap,
                random,
                seed,
            }) => {
                // with --same, the players keep this game's names; else they
                // take their default names
                let same = *same;
                let seed = GameSeed::or_random(seed.as_ref())?;
                // --rotate N: player N + 1 (N taken mod the players, never
                // below 0) starts, every player moved on so that it is player
                // 1; --swap is --rotate 1, --random a rotation drawn from the
                // seed's rotation stream (Stream), the deal drawing from the
                // seed itself, so that the tiles dealt are the same whatever
                // the rotation
                let count = self.players.len();
                let rotate = match (*rotate, *swap, *random) {
                    (Some(n), _, _) => n,
                    (None, true, _) => 1,
                    (None, false, true) => {
                        let mut pick = GameRng::from_stream(&seed, Stream::Rotation as u64);
                        pick.random_range(0..count) as i64
                    }
                    (None, false, false) => 0,
                };
                let rotations = rotate.rem_euclid(count as i64) as usize;
                // the players' kinds, names, and default names moved with
                // them, put back if the game is not made
                self.players.rotate_left(rotations);
                self.names.rotate_left(rotations);
                self.default_names.rotate_left(rotations);
                if let Err(e) = self.change(|game| {
                    *game = Some(Game {
                        seed: seed.clone(),
                        start: Vec::new(),
                        turns: Vec::new(),
                        at: 0,
                        rack: None,
                        lines: Vec::new(),
                        nonstandard: false,
                        position: None,
                        file: None,
                    });
                    Ok(())
                }) {
                    self.players.rotate_right(rotations);
                    self.names.rotate_right(rotations);
                    self.default_names.rotate_right(rotations);
                    self.rebuild()?;
                    return Err(e);
                }
                if !same {
                    self.names.clone_from(&self.default_names);
                }
                // no list of moves shown is of the new game
                self.listed = None;
                self.board()?;
                // logged with the rotation it took, so that a replay takes it
                let same = if same { "--same " } else { "" };
                match rotate {
                    0 => format!("new {same}{seed}"),
                    rotate => format!("new {same}--rotate {rotate} {seed}"),
                }
            }
            Command::Setup(commands::SetupCommand::Nonstandard { on }) => {
                let on = *on == commands::OnOff::On;
                self.change(|game| {
                    game.as_mut().ok_or("no game: new first")?.nonstandard = on;
                    Ok(())
                })?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Rack { n, tiles }) => {
                let player = match *n {
                    None => None,
                    Some(n) => {
                        if !(1..=self.players.len()).contains(&n) {
                            return Err(format!("player 1 to {}", self.players.len()).into());
                        }
                        Some(n - 1)
                    }
                };
                let mut rack = Vec::new();
                if tiles != "-" {
                    self.readers.typed_tiles(tiles, &mut rack)?;
                }
                self.type_rack(player, rack)?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Play { play: args }) => {
                // a number alone is a move of the last list of moves shown
                if let [n] = &args[..]
                    && let Ok(n) = n.parse::<usize>()
                {
                    return self.play_listed(n);
                }
                // a move from a rack known before it is said, after it, to
                // stand among the moves from that rack (standing)
                let known = self.printing && self.final_scores.is_none() && self.rack_known();
                let mut standing = None;
                let placed = self.placed_by_word(args)?;
                let args = &placed[..];
                if self.game.is_some()
                    && matches!(self.players[self.state.turn as usize], PlayerKind::Given)
                {
                    // what a player given held: what they were known to hold,
                    // plus whatever the move needs that was not there; for
                    // exch N, what they were known to hold and tiles no one
                    // saw, which the move keeps out of its rack (push_turn)
                    let (tiles, args, hidden) = self.tiles_needed(args)?;
                    let rack = &self.state.current_player().rack;
                    let held = match hidden {
                        true => [&rack[..], &tiles[..]].concat(),
                        false => completed(rack, &tiles),
                    };
                    let mut before = std::mem::take(&mut self.game_spare);
                    before.clone_from(&self.game);
                    if let Err(e) = self.change(|game| {
                        let game = game.as_mut().ok_or("no game: new first")?;
                        game.cut();
                        game.rack = Some(held);
                        Ok(())
                    }) {
                        self.game_spare = before;
                        return Err(e);
                    }
                    if let Err(e) = self.read_play(&args).and_then(|play| {
                        // an exchange of tiles no one saw has none to rank
                        if known && !hidden {
                            standing = self.standing(&play)?;
                        }
                        self.push_turn(play, hidden)
                    }) {
                        std::mem::swap(&mut self.game, &mut before);
                        self.game_spare = before;
                        self.rebuild()?;
                        return Err(e);
                    }
                    self.game_spare = before;
                } else {
                    let play = self.read_play(args)?;
                    if known {
                        standing = self.standing(&play)?;
                    }
                    self.push_turn(play, false)?;
                }
                // after a move, the board, in its fixed rows, not the moves
                self.board()?;
                if let Some(standing) = standing {
                    writeln!(self.out(), "{standing}")?;
                }
                String::new()
            }
            Command::Move(commands::MoveCommand::End) => {
                // declare the game over here; the shell cannot see the end
                // while a player given holds tiles it was not told of
                if self.final_scores.is_some() {
                    return Err("the game is over".into());
                }
                let to_move = self.state.turn as usize;
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let rack = game.rack.take().or_else(|| game.next_rack().cloned());
                    game.cut();
                    let turn = game.turns.last_mut().ok_or("no move yet")?;
                    if let Some(rack) = rack {
                        turn.after.push(After::Rack(to_move, rack));
                    }
                    turn.after.push(After::End);
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Withdraw)
            | Command::Move(commands::MoveCommand::Bonus { .. })
            | Command::Move(commands::MoveCommand::Challenge { .. }) => {
                // for a challenge, what the last move's words say: the board
                // before it and the move as played; the words challenged, the
                // ones given (each a word it made), else every word it made;
                // and whether they all stand. A move the rules forbid (one a
                // nonstandard game takes) does not stand, whatever its words;
                // an exchange makes no word, and one the rules allow stands at
                // no cost to the challenger
                let challenged = if let Command::Move(commands::MoveCommand::Challenge {
                    words: args,
                }) = command
                {
                    Self::challengeable(&self.game, self.players.len())?;
                    Some(self.challenge_facts(args)?)
                } else {
                    None
                };
                let words_stand = challenged.as_ref().map(ChallengeFacts::stands);
                // an exchange that stands costs the challenger nothing
                let free = challenged
                    .as_ref()
                    .is_some_and(|facts| facts.stands() && facts.exchange);
                let forbidden = challenged.as_ref().is_some_and(|facts| facts.forbidden);
                // the points of a challenge that stands, per word challenged
                // or once
                let cost = |points: i32, per_word| {
                    if per_word {
                        let count = challenged.as_ref().map_or(0, |facts| facts.counted().len());
                        points.checked_mul(count as i32).ok_or("too many points")
                    } else {
                        Ok(points)
                    }
                };
                let bonus = match (command, &challenged) {
                    (Command::Move(commands::MoveCommand::Bonus { points }), _) => Some(*points),
                    (_, Some(facts)) if facts.stands() && !facts.exchange => match self
                        .challenge_rule
                    {
                        ChallengeRule::Bonus { points, per_word } => Some(cost(points, per_word)?),
                        _ => None,
                    },
                    _ => None,
                };
                // what the challenger loses, under minus, if it stands
                let minus = match (&challenged, &self.challenge_rule) {
                    (Some(facts), ChallengeRule::Minus { points, per_word })
                        if facts.stands() && !facts.exchange =>
                    {
                        Some(cost(*points, *per_word)?)
                    }
                    _ => None,
                };
                let note = challenged
                    .as_ref()
                    .filter(|facts| !facts.named.is_empty())
                    .map(|facts| -> error::Returns<String> {
                        let mut text = String::from("challenged");
                        for word in &facts.named {
                            text.push(' ');
                            self.push_word(&mut text, word)?;
                        }
                        Ok(text)
                    })
                    .transpose()?;
                let by_hand = matches!(command, Command::Move(commands::MoveCommand::Withdraw));
                let withdraw = by_hand || words_stand == Some(false);
                // after the game's last move there is no turn to lose
                let lose_turn = words_stand == Some(true)
                    && !free
                    && self.challenge_rule == ChallengeRule::Double
                    && self.final_scores.is_none();
                // the turns taken, counted from player 1's first
                let made = (self.game.as_ref()).map_or(0, |game| game.first_turn() + game.at);
                let players = self.players.len();
                let loser = match (words_stand, self.challenge_rule.clone()) {
                    (Some(true), ChallengeRule::Triple) if !free => Some(made % players),
                    (Some(false), ChallengeRule::Triple) => Some((made + 1) % players),
                    _ => None,
                };
                if let Some(stands) = words_stand {
                    writeln!(
                        self.out(),
                        "{}",
                        match (stands, self.challenge_rule.clone()) {
                            _ if free => "it stands, at no cost to the challenger".to_string(),
                            (false, ChallengeRule::Triple) if forbidden =>
                                "against the rules: withdrawn, and its player loses the game"
                                    .to_string(),
                            (false, _) if forbidden => "against the rules: withdrawn".to_string(),
                            (false, ChallengeRule::Triple) =>
                                "a phony: withdrawn, and its player loses the game".to_string(),
                            (false, _) => "a phony: withdrawn".to_string(),
                            (true, ChallengeRule::Double) =>
                                "it stands: the challenger loses the turn".to_string(),
                            (true, ChallengeRule::Bonus { .. }) =>
                                format!("it stands: {:+} to its player", bonus.unwrap_or(0)),
                            (true, ChallengeRule::Minus { .. }) =>
                                format!("it stands: {:+} to the challenger", -minus.unwrap_or(0)),
                            (true, ChallengeRule::Triple) =>
                                "it stands: the challenger loses the game".to_string(),
                        }
                    )?;
                }
                let challenger_given =
                    matches!(self.players[self.state.turn as usize], PlayerKind::Given);
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let last = game.at.checked_sub(1).ok_or("no move before")?;
                    game.cut();
                    // a rack given to the challenger stays theirs, for the
                    // turn they lose, if they lose it; a game the challenge
                    // ends keeps no rack (it counts none)
                    let pending = game.rack.take();
                    let nonstandard = game.nonstandard;
                    let turn = &mut game.turns[last];
                    if turn.loser().is_some() {
                        return Err("the game was lost on a challenge".into());
                    }
                    if withdraw {
                        if turn.withdrawn() {
                            return Err("the last move was withdrawn already".into());
                        }
                        // a pass, or a turn lost, has nothing to withdraw; an
                        // exchange is withdrawn by hand only in a nonstandard
                        // game (by a challenge, if the rules forbid it)
                        match &turn.play {
                            movegen::Play::Exchange { tiles } if tiles.is_empty() => {
                                return Err("a pass has nothing to withdraw".into());
                            }
                            movegen::Play::Exchange { .. } if by_hand && !nonstandard => {
                                let only = "only a move that placed tiles is withdrawn";
                                return Err(format!("{only} {NONSTANDARD}").into());
                            }
                            _ => {}
                        }
                        turn.after.push(After::Withdraw);
                    }
                    // a bonus given by hand adds to the move's bonus: a file
                    // may give one move more than one
                    if let Some(points) = bonus {
                        let sum = turn.bonus().unwrap_or(0).checked_add(points);
                        sum.ok_or("too many points")?;
                        turn.after.push(After::Bonus(points));
                    }
                    if let Some(player) = loser {
                        turn.after.push(After::Lose(player));
                    }
                    // the challenger's loss, a penalty as one given by hand,
                    // kept even at none (under minus 0), as single keeps its
                    // bonus of none, so that the move stood a challenge
                    if let Some(points) = minus {
                        let challenger = made % players;
                        turn.penalty(challenger)
                            .checked_add(points)
                            .ok_or("too many points")?;
                        turn.after.push(After::Penalty(challenger, points));
                    }
                    if let Some(note) = note {
                        turn.after.push(After::Note(note));
                    }
                    if lose_turn {
                        game.turns.push(Turn {
                            rack: pending,
                            given: challenger_given,
                            play: movegen::Play::Exchange {
                                tiles: [][..].into(),
                            },
                            hidden: false,
                            after: Vec::new(),
                        });
                        game.at += 1;
                    } else if loser.is_none() {
                        game.rack = pending;
                    }
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Lost { n }) => {
                // what a challenge under triple does, by hand: player N lost
                // the game on a challenge of the last move, with the scores as
                // they are
                let n = *n;
                if !(1..=self.players.len()).contains(&n) {
                    return Err(format!("player 1 to {}", self.players.len()).into());
                }
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let last = game.at.checked_sub(1).ok_or("no move before")?;
                    game.cut();
                    game.rack = None;
                    let turn = &mut game.turns[last];
                    if turn.loser().is_some() {
                        return Err("the game was lost on a challenge".into());
                    }
                    turn.after.push(After::Lose(n - 1));
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Setup(commands::SetupCommand::Nick {
                default,
                n,
                name,
                nick,
            }) => {
                const USAGE: &str =
                    "nick [--default] N NAME [--nick NICK], or nick [--default] N --nick NICK";
                // with --default, the names a new game gives the player; else
                // this game's. With no NAME, the nickname alone, and no full
                // name
                let n = *n;
                if !(1..=self.players.len()).contains(&n) {
                    return Err(format!("player 1 to {}", self.players.len()).into());
                }
                // the full name, its words a space apart as GCG keeps them
                let full = name.as_ref().map_or_else(String::new, |name| {
                    name.split_whitespace().collect::<Vec<_>>().join(" ")
                });
                let nickname = match nick {
                    Some(nick) => nick.clone(),
                    None => full.split_whitespace().collect(),
                };
                if (name.is_some() && full.is_empty()) || nickname.is_empty() {
                    return Err(USAGE.into());
                }
                // a move's line starts with the nickname, so it must fit there
                if nickname.contains(char::is_whitespace)
                    || nickname.contains(':')
                    || nickname.starts_with(['#', '>'])
                {
                    return Err(
                        "a nickname is one word, with no colon, not starting with # or > (--nick NICK gives one)"
                            .into(),
                    );
                }
                let names = if *default {
                    &mut self.default_names
                } else {
                    &mut self.names
                };
                names[n - 1] = (nickname, full);
                // logged, but no position changes: what is found of it stays
                self.log.push(line);
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Time { n, points }) => {
                // at any point of the game, counted in its final scores
                let (n, points) = (*n, *points);
                if !(1..=self.players.len()).contains(&n) {
                    return Err(format!("player 1 to {}", self.players.len()).into());
                }
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let last = game.at.checked_sub(1).ok_or("no move before")?;
                    if points == 0 {
                        return Ok(());
                    }
                    game.cut();
                    let turn = &mut game.turns[last];
                    turn.time(n - 1)
                        .checked_add(points)
                        .ok_or("too many points")?;
                    turn.after.push(After::Time(n - 1, points));
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Penalty { n, points }) => {
                let (n, points) = (*n, *points);
                if !(1..=self.players.len()).contains(&n) {
                    return Err(format!("player 1 to {}", self.players.len()).into());
                }
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let last = game.at.checked_sub(1).ok_or("no move before")?;
                    if points == 0 {
                        return Ok(());
                    }
                    game.cut();
                    let turn = &mut game.turns[last];
                    turn.penalty(n - 1)
                        .checked_add(points)
                        .ok_or("too many points")?;
                    turn.after.push(After::Penalty(n - 1, points));
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Adjust { points }) => {
                let points = *points;
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let last = game.at.checked_sub(1).ok_or("no move before")?;
                    let turn = &game.turns[last];
                    let only = "only a move on the board can be misscored";
                    if turn.withdrawn() {
                        return Err(only.into());
                    }
                    // a pass or an exchange scores only in a nonstandard game
                    if !matches!(turn.play, movegen::Play::Place { .. }) && !game.nonstandard {
                        return Err(format!("{only} {NONSTANDARD}").into());
                    }
                    if points == 0 {
                        return Ok(());
                    }
                    game.cut();
                    let turn = &mut game.turns[last];
                    turn.adjust().checked_add(points).ok_or("too many points")?;
                    turn.after.push(After::Adjust(points));
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Note { text }) => {
                let text = text.join(" ");
                let read = gcg_moves(&format!("#note {text}"));
                if !matches!(read.as_deref(), Ok([GcgMove { kind: GcgKind::Note(back), .. }]) if *back == text)
                {
                    return Err("that note would not read back from GCG as itself".into());
                }
                // a note changes no move: the moves ahead stay. Before the
                // first move it is on the game, written before the first
                // move's line, where the first two notes of a game from no
                // position must not read back as a position's
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let Some(last) = game.at.checked_sub(1) else {
                        game.start.push(Start::Note(text));
                        let notes = (game.start.iter())
                            .filter_map(|done| match done {
                                Start::Note(note) => Some(note.as_str()),
                                Start::Rack(..) => None,
                            })
                            .take(2)
                            .collect::<Vec<_>>();
                        if game.position.is_none() && position::command_of_notes(&notes).is_some() {
                            return Err("that note would not read back from GCG as itself".into());
                        }
                        return Ok(());
                    };
                    game.turns[last].after.push(After::Note(text));
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Lines) => {
                let game = self.game.as_ref().ok_or("no game: new first")?;
                let mut out = self.out();
                if game.lines.is_empty() {
                    writeln!(
                        out,
                        "no other lines: a move played after back keeps the game it cuts away as a line"
                    )?;
                }
                for (k, other) in game.lines.iter().enumerate() {
                    let branch = game.branch(other);
                    let ahead = other.turns.len() - branch;
                    writeln!(
                        out,
                        "{:>3}. after move {}, {} {}{}",
                        k + 1,
                        branch,
                        ahead,
                        text::plural(&ahead, "move", "moves"),
                        if other.start == game.start {
                            ""
                        } else {
                            ", other racks set or notes made before the first"
                        }
                    )?;
                }
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Line { k }) => {
                let k = *k;
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    if game.lines.is_empty() {
                        return Err("no other lines".into());
                    }
                    if k == 0 || k > game.lines.len() {
                        return Err(format!("line 1 to {}", game.lines.len()).into());
                    }
                    let other = game.lines.remove(k - 1);
                    let branch = game.branch(&other);
                    if other.start != game.start || !other.turns.starts_with(&game.turns) {
                        let kept = Line {
                            start: std::mem::take(&mut game.start),
                            turns: std::mem::take(&mut game.turns),
                        };
                        game.lines.insert(k - 1, kept);
                    }
                    game.start = other.start;
                    game.turns = other.turns;
                    game.at = branch;
                    game.rack = None;
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Setup(commands::SetupCommand::Challenges { rule }) => {
                // a word's bonus or minus by default
                let per_word = |per: &Option<commands::Per>| *per != Some(commands::Per::Turn);
                self.challenge_rule = match rule {
                    commands::ChallengeRule::Double => ChallengeRule::Double,
                    commands::ChallengeRule::Triple => ChallengeRule::Triple,
                    commands::ChallengeRule::Single => ChallengeRule::Bonus {
                        points: 0,
                        per_word: false,
                    },
                    commands::ChallengeRule::Bonus { points, per } => ChallengeRule::Bonus {
                        points: *points,
                        per_word: per_word(per),
                    },
                    commands::ChallengeRule::Minus { points, per } => ChallengeRule::Minus {
                        points: *points,
                        per_word: per_word(per),
                    },
                };
                // logged; only a challenge reads the rule, so the sim and the
                // endgame's solves stay
                self.log.push(line);
                return Ok(());
            }
            Command::Analysis(commands::AnalysisCommand::Infer { view, what }) => match what {
                Some(commands::Infer::Fuzz { fuzz }) => {
                    self.infer_fuzz_setting(*fuzz)?;
                    String::new()
                }
                // whether a pass weighs the racks too, as a placement or an
                // exchange does (off at first)
                Some(commands::Infer::Passes { on }) => {
                    self.weigh_passes = *on == commands::OnOff::On;
                    String::new()
                }
                Some(commands::Infer::Show { n }) => {
                    let mut out = self.out();
                    return self.infer_show(*n, &mut out);
                }
                Some(commands::Infer::Export { file, replace }) => {
                    return self.infer_export(file, *replace);
                }
                Some(commands::Infer::Import { file }) => {
                    let mut out = self.out();
                    return self.infer_import(file, &mut out);
                }
                None => {
                    self.public_view = matches!(view, Some(commands::View::Public));
                    String::new()
                }
            },
            Command::Job(commands::JobCommand::Progress { on }) => {
                self.quiet = *on == commands::OnOff::Off;
                return Ok(());
            }
            Command::Setup(commands::SetupCommand::Player { n, kind }) => {
                let n = *n;
                if !(1..=self.players.len()).contains(&n) {
                    return Err(format!("player 1 to {}", self.players.len()).into());
                }
                let player = match kind {
                    commands::PlayerKindArg::Human => PlayerKind::Human,
                    commands::PlayerKindArg::Given => PlayerKind::Given,
                    commands::PlayerKindArg::Bot(bot) => {
                        PlayerKind::Bot(std::sync::Arc::new(self.checked_bot(&bot.args)?))
                    }
                };
                let before = std::mem::replace(&mut self.players[n - 1], player);
                if let Err(e) = self.rebuild() {
                    self.players[n - 1] = before;
                    self.rebuild()?;
                    return Err(e);
                }
                String::new()
            }
            Command::Move(commands::MoveCommand::Back { n })
            | Command::Move(commands::MoveCommand::Forward { n }) => {
                let (back, n) = (
                    matches!(command, Command::Move(commands::MoveCommand::Back { .. })),
                    *n,
                );
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    game.at = if back {
                        game.at
                            .checked_sub(n)
                            .ok_or("not that many moves to take back")?
                    } else {
                        Some(game.at + n)
                            .filter(|&at| at <= game.turns.len())
                            .ok_or("not that many moves to replay")?
                    };
                    game.rack = None;
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Goto { n }) => {
                // the end of move N, the start of move N + 1; end, the last
                let n = match *n {
                    commands::Upto::End => None,
                    commands::Upto::Move(n) => Some(n),
                };
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    let n = n.unwrap_or(game.turns.len());
                    if n > game.turns.len() {
                        return Err(format!("goto 0 to {}", game.turns.len()).into());
                    }
                    game.at = n;
                    game.rack = None;
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Undo) => {
                // undo the last thing done at the move shown: a rack given to
                // the side to move and not yet played from; else the last
                // thing done to the move after it was played; else the move
                // itself, its turn gone and the rack it was given given again;
                // else, at the start, the last rack set or note made there.
                // The moves after the one shown are kept as a line
                self.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    game.cut();
                    if game.rack.take().is_some() {
                        return Ok(());
                    }
                    let Some(last) = game.at.checked_sub(1) else {
                        return game.start.pop().map(drop).ok_or("nothing to undo".into());
                    };
                    if game.turns[last].after.pop().is_none() {
                        let turn = game.turns.pop().ok_or("nothing to undo")?;
                        game.at = last;
                        game.rack = turn.rack.filter(|_| !turn.hidden);
                    }
                    Ok(())
                })?;
                self.board()?;
                String::new()
            }
            Command::Move(commands::MoveCommand::Bot(bot)) => {
                let bot = self.checked_bot(&bot.args)?;
                // it challenges the last move only where --challenge is typed
                let asked = (line.split_whitespace())
                    .any(|word| word == "--challenge" || word.starts_with("--challenge="));
                let play = if asked {
                    match self.bot_picks(&bot)? {
                        BotPick::Play(play) => play,
                        BotPick::Challenge(words) => return self.bot_challenges(words),
                        BotPick::Nothing => return Err("the game is over".into()),
                    }
                } else {
                    self.bot_move(&bot.args, &bot.files)?
                };
                let mover = self.state.turn as usize;
                // run and logged as the move it chose, so that a replay makes
                // the same move however the sim went
                return self.run_as_played(&play, |session, line| {
                    writeln!(
                        session.out(),
                        "player {}: {}",
                        mover + 1,
                        session.shown_text(line.to_string())
                    )?;
                    Ok(())
                });
            }
            Command::Analysis(commands::AnalysisCommand::Endgame(endgame)) => {
                // how it searches with tiles in the bag, for this search and
                // the searches after
                self.endgame_settings(&endgame.settings)?;
                match &endgame.what {
                    // the moves its last solve valued
                    Some(commands::EndgameList::Moves { n }) => return self.endgame_moves(*n),
                    // how a move it valued does for each way the tiles may lie
                    Some(commands::EndgameList::Draws { play }) => {
                        let play = self.read_play(play)?;
                        return self.endgame_draws(&play);
                    }
                    Some(commands::EndgameList::Orders { play, from, count }) => {
                        let play = self.read_play(play)?;
                        return self.endgame_orders(&play, *from, *count);
                    }
                    None => {}
                }
                // its first moves steered, for its next solve
                if endgame.steer.given() {
                    self.steer_endgame(&endgame.steer)?;
                }
                // a line that only sets or steers solves nothing
                if endgame.sets_only() {
                    return Ok(());
                }
                // a move played to value too, as sim add takes one
                let played = match &endgame.play[..] {
                    [] => None,
                    play => Some(self.read_sim_play(play, endgame.bonus, endgame.withdraw)?),
                };
                let printer = self.printer.clone();
                let t0 = std::time::Instant::now();
                let found = self.endgame_step(played.as_ref(), t0, printer.as_ref())?;
                if self.said_on_stop() {
                    write!(self.out(), "{found}")?;
                }
                return Ok(());
            }
            Command::View(commands::ViewCommand::Show) => return self.show(),
            Command::View(commands::ViewCommand::Board) => return self.board(),
            Command::View(commands::ViewCommand::List { sheet }) => return self.list(*sheet),
            Command::Job(commands::JobCommand::Pause { .. }) => {
                return Err("nothing runs in the background".into());
            }
            Command::View(commands::ViewCommand::Hooks { grid }) => {
                return self.hooks(*grid, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::Coordinates { which }) => {
                let mut out = self.out();
                return self.coordinates_command(which.clone(), &mut out);
            }
            Command::View(commands::ViewCommand::Check { words }) => {
                return self.check(words, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::Winpct {
                spread,
                bag,
                my,
                opp,
                changed,
                table,
            }) => {
                return self.winpct(
                    (*spread, *changed),
                    (*bag, *my, *opp),
                    table.as_deref(),
                    &mut std::io::stdout(),
                );
            }
            Command::View(commands::ViewCommand::WinpctHere { changed, table }) => {
                return self.winpct_here(*changed, table.as_deref(), &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::Value { tiles }) => {
                return self.value(tiles, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::Anagram { racks }) => {
                let mode = &word_anagrams::Mode::Exact;
                return self.anagram(racks, mode, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::AnagramSub { racks }) => {
                let mode = &word_anagrams::Mode::Sub;
                return self.anagram(racks, mode, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::AnagramSuper { racks }) => {
                let mode = &word_anagrams::Mode::Super;
                return self.anagram(racks, mode, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::ValueSub { racks }) => {
                let mode = &word_anagrams::Mode::Sub;
                return self.value_leaves(racks, mode, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::ValueSuper { racks }) => {
                let mode = &word_anagrams::Mode::Super;
                return self.value_leaves(racks, mode, &mut std::io::stdout());
            }
            Command::View(commands::ViewCommand::Score { moves }) => {
                return self.score(moves, &mut std::io::stdout());
            }
            Command::Analysis(commands::AnalysisCommand::Prune {
                file,
                replace,
                pays,
            }) => {
                let uses = pays.as_ref().map(|commands::Pays::Pays { uses }| *uses);
                return self.prune((file.as_deref(), *replace), uses, &mut std::io::stdout());
            }
            Command::Job(commands::JobCommand::Memory { cap }) => {
                return self.memory_command(cap.as_ref(), &mut std::io::stdout());
            }
            Command::Job(commands::JobCommand::Threads { n }) => {
                return self.threads_command(*n, &mut std::io::stdout());
            }
            Command::Job(commands::JobCommand::Evict { what }) => return self.evict_command(what),
            Command::Analysis(commands::AnalysisCommand::Threats(asked)) => {
                let mut out = self.out();
                return self.threats_command(asked, &mut out);
            }
            Command::Analysis(commands::AnalysisCommand::Draw { step }) => {
                let answer = self.draw_command(step)?;
                write!(self.out(), "{answer}")?;
                return Ok(());
            }
            Command::View(commands::ViewCommand::Gen { n }) => return self.best_moves(*n),
            Command::View(commands::ViewCommand::Kibitz { n }) => {
                self.kibitz = match *n {
                    commands::Kibitz::Off => None,
                    commands::Kibitz::Moves(n) => Some(n),
                };
                // a setting, logged, that leaves the game and its analysis as
                // they are; it lists the moves now, if it can
                self.log.push(line);
                return self.kibitz(true);
            }
            Command::View(commands::ViewCommand::Reply { n, told }) => {
                return self.reply_command(*n, told);
            }
            Command::Shell(commands::ShellCommand::Pwd) => {
                let dir = std::env::current_dir()?;
                writeln!(self.out(), "{}", error::ShellWord(&dir))?;
                return Ok(());
            }
            Command::Shell(commands::ShellCommand::Cd { dir }) => {
                let dir = match dir {
                    None => std::env::home_dir().ok_or("cd DIR (no home directory to go to)")?,
                    Some(dir) => std::path::PathBuf::from(dir),
                };
                std::env::set_current_dir(&dir)
                    .map_err(|err| format!("cd {}: {err}", error::ShellWord(&dir)))?;
                // logged, as the files named after it are found from where it
                // goes, but it leaves the game and its analysis as they are
                self.log.push(line);
                return Ok(());
            }
            Command::Analysis(commands::AnalysisCommand::Review { sim, endgame }) => {
                let mut out = self.out();
                return self.review(*sim, *endgame, &mut out);
            }
            Command::Shell(commands::ShellCommand::Log) => {
                let mut out = self.out();
                for line in self.log.lines() {
                    writeln!(out, "{line}")?;
                }
                return Ok(());
            }
            Command::Shell(commands::ShellCommand::Save { file, replace }) => {
                // the commands' own file is written over, as is any file with
                // --replace; another file is written only if new
                let own = self.log.file.clone();
                let (path, replace) = match file {
                    None => (own.ok_or("save FILE: the commands have no file yet")?, true),
                    Some(path) => (
                        path.clone(),
                        *replace || own.is_some() && file_named(path) == own,
                    ),
                };
                let path = path_to_write(path, replace);
                crate::whole_file::write_whole(&path, replace, |file| {
                    for line in self.log.lines() {
                        writeln!(file, "{line}")?;
                    }
                    Ok(())
                })?;
                self.log.file = Some(std::fs::canonicalize(&path)?);
                self.mark_saved();
                return Ok(());
            }
            Command::Shell(commands::ShellCommand::Gcg { what }) => {
                return match what {
                    commands::Gcg::Save {
                        file,
                        shown,
                        replace,
                    } => {
                        // the whole game wherever it is shown; with --shown,
                        // the moves up to the one shown
                        let back =
                            (self.game.as_ref()).is_some_and(|game| game.at < game.turns.len());
                        let text = if back && !shown {
                            self.whole_gcg_text()?
                        } else {
                            self.gcg_text()?
                        };
                        // the game's own file is written over, as is any file
                        // with --replace; another file is written only if new
                        let own = self.game.as_ref().and_then(|game| game.file.clone());
                        let (path, replace) = match file {
                            Some(path) => (
                                path.clone(),
                                *replace || own.is_some() && file_named(path) == own,
                            ),
                            None => (own.ok_or("gcg save FILE: this game has no file yet")?, true),
                        };
                        let path = path_to_write(path, replace);
                        crate::whole_file::write_whole(&path, replace, |file| {
                            Ok(file.write_all(text.as_bytes())?)
                        })?;
                        let named = std::fs::canonicalize(&path)?;
                        if let Some(game) = &mut self.game {
                            game.file = Some(named);
                        }
                        self.mark_saved();
                        Ok(())
                    }
                    commands::Gcg::Load(load) => {
                        let source = gcg_source(load).ok_or(
                            "gcg load FILE, gcg load --url URL, gcg load --woogles ID, or gcg load --xt N",
                        )?;
                        // a gcg load job's session only fetches the file: the
                        // shell loads it once the job ends (join_job)
                        if self.job_number.is_some() {
                            self.fetched = Some(gcg_bytes(K::PROGRAM, &source, &self.pause)?);
                            return Ok(());
                        }
                        // the last gcg load wins: one still fetching stops
                        self.stop_gcg_loads()?;
                        self.load_gcg_bytes(&gcg_bytes(K::PROGRAM, &source, &self.pause)?)?;
                        // a game read from a file has it as its own
                        if let GcgSource::File(path) = &source
                            && let Some(game) = &mut self.game
                        {
                            game.file = file_named(path);
                        }
                        Ok(())
                    }
                    commands::Gcg::Words {
                        out,
                        replace,
                        paths,
                    } => self.gcg_words(out, *replace, paths),
                };
            }
            Command::Shell(commands::ShellCommand::Cgp { what }) => return self.cgp_command(what),
            Command::Analysis(commands::AnalysisCommand::Sim { iterations, what }) => match what {
                None => return self.sim_run(iterations.ok_or("sim ITERS")?, false),
                // sim endgame, sim emptying, sim exact, sim split, sim
                // replies on or off, and sim cutbingo are settings, logged
                Some(what) => {
                    if !self.sim_command(what)? {
                        return Ok(());
                    }
                    String::new()
                }
            },
            Command::Move(commands::MoveCommand::Clock {
                value,
                seconds,
                flags,
            }) => {
                self.clock_command(value.as_deref(), *seconds, flags)?;
                // what shows the times is not a command of the game
                if value.is_some() || !flags.is_empty() {
                    self.log.push(line);
                }
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Left { entry, time }) => {
                let (player, ms) = self.clock_entry(entry, time.as_deref(), true)?;
                self.left_command(player, ms)?;
                self.log.push(line);
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Took { entry, time }) => {
                let (player, ms) = self.clock_entry(entry, time.as_deref(), false)?;
                self.took_command(player, ms)?;
                self.log.push(line);
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Cp) => {
                self.clock
                    .as_mut()
                    .ok_or("no clock: clock SECONDS first")?
                    .paused = true;
                self.sync_clock(false)?;
                self.log.push(line);
                return Ok(());
            }
            Command::Move(commands::MoveCommand::Cr) => {
                self.clock
                    .as_mut()
                    .ok_or("no clock: clock SECONDS first")?
                    .paused = false;
                self.sync_clock(false)?;
                self.log.push(line);
                return Ok(());
            }
            // the shell's own commands, which main_shell runs
            // quote prints the rest of its line as typed (as main_shell does
            // before it splits a line), as one word
            Command::Shell(commands::ShellCommand::Quote { text }) => {
                let text = (quote_text(line).filter(|text| !text.is_empty()))
                    .map_or_else(|| text.join(" "), String::from);
                writeln!(self.out(), "{}", error::ShellWord(&text))?;
                return Ok(());
            }
            Command::Shell(commands::ShellCommand::Help { .. })
            | Command::Shell(commands::ShellCommand::Size)
            | Command::Shell(commands::ShellCommand::Source { .. })
            | Command::Job(commands::JobCommand::Ps)
            | Command::Job(commands::JobCommand::Fg { .. })
            | Command::Job(commands::JobCommand::Bg)
            | Command::Job(commands::JobCommand::Kill { .. })
            | Command::Job(commands::JobCommand::Wait { .. })
            | Command::Job(commands::JobCommand::Sleep { .. })
            | Command::Job(commands::JobCommand::Timeout { .. })
            | Command::Shell(commands::ShellCommand::Exit) => {
                return Err("no such command, help for the commands".into());
            }
        };
        match (logged.is_empty(), command) {
            (false, _) => self.log.push(&logged),
            (
                true,
                Command::Move(
                    commands::MoveCommand::Rack { .. }
                    | commands::MoveCommand::Play { .. }
                    | commands::MoveCommand::Challenge { .. },
                ),
            ) => (self.log).push(&self.game_config.alphabet().as_written(line)),
            (true, _) => self.log.push(line),
        }
        // a change ends the analysis of the position before it: the sim, and
        // the endgame's solves kept to go on with; the moves of the side to
        // move are listed, if its rack is now known (kibitz)
        self.end_sim();
        self.kept_endgame = None;
        self.kibitz(false)
    }

    // the game as written to a file or loaded from one: what exit compares
    // with
    pub(super) fn mark_saved(&mut self) {
        let Line { start, turns } = &mut self.saved;
        match &self.game {
            Some(game) => {
                start.clone_from(&game.start);
                turns.clone_from(&game.turns);
            }
            None => {
                start.clear();
                turns.clear();
            }
        }
    }

    // whether the game has moves neither written to a file nor loaded from one
    // since they changed (save, gcg save, cgp save FILE, gcg load, cgp load);
    // a game of no moves has nothing to lose
    pub fn unsaved(&self) -> bool {
        self.game.as_ref().is_some_and(|game| {
            !game.turns.is_empty()
                && (game.start != self.saved.start || game.turns != self.saved.turns)
        })
    }

    // play with the graph read from path, of whichever kind: the rules are
    // given the graph they need (movegen::graph_for_rules), found the first
    // time for the graph and kept in graphs_made by its path and whether the
    // rules need alphagrams, with the graph it was found for
    fn use_kwg(&mut self, path: impl AsRef<std::path::Path>, read: Graph) -> error::Returns<()> {
        let path = path.as_ref();
        let alphagrams = match self.game_config.game_rules() {
            game_config::GameRules::Classic | game_config::GameRules::Woadwage => false,
            game_config::GameRules::Jumbled | game_config::GameRules::JumbledWoadwage => true,
        };
        let key = (path.to_path_buf(), alphagrams);
        let kwg = match self.graphs_made.get(&key) {
            Some((of, kwg)) if std::sync::Arc::ptr_eq(of, &read) => kwg.clone(),
            _ => {
                let kwg = movegen::graph_for_rules(&self.game_config, &read)?;
                self.graphs_made.insert(key, (read.clone(), kwg.clone()));
                kwg
            }
        };
        (self.run_letters_found)
            .entry(std::sync::Arc::as_ptr(&kwg).addr())
            .or_insert_with(|| kwg.run_bits_if(|_| true));
        self.inferred_steps.clear();
        self.kwg = Some((path.to_path_buf(), kwg, read));
        self.move_generator.reset_for_another_kwg();
        self.infer_generator.reset_for_another_kwg();
        self.end_sim();
        self.kept_endgame = None;
        if let Some(sim_generator) = &mut self.sim_generator {
            sim_generator.reset_for_another_kwg();
        }
        Ok(())
    }

    // the tiles and the board the rules played by are made of, as the options
    // the session's rules were made by name them (preset show writes them)
    // flipped or standard coordinates: as said, which stays, else a preset's
    pub(crate) fn use_coordinates(&mut self, flipped: bool, said: bool) {
        if said || !self.flipped_set {
            (self.flipped).store(flipped, std::sync::atomic::Ordering::Relaxed);
            self.flipped_set |= said;
        }
    }

    pub fn name_parts(&mut self, parts: PresetParts) {
        self.preset_parts = parts;
    }

    // play by these rules from here on: the game ends (its tiles were the old
    // rules'), the endgame solvers built for other rules go while the tables
    // built for any rules stay, kept by them (the lexicon stays, read again by
    // the next kwg command if it is another alphabet's), and a lexicon or
    // leaves with tiles or values the new rules cannot hold go too
    fn use_rules(
        &mut self,
        game_config: std::sync::Arc<game_config::GameConfig>,
    ) -> error::Returns<()> {
        if !std::sync::Arc::ptr_eq(&game_config, &self.game_config) {
            self.endgame_solvers.clear();
            self.players_endgame_solvers.clear();
            // what was made for the rules gone, known by their address, which
            // rules made later may come to have
            self.vocabs_built.get_mut().clear();
            self.infer_tables = None;
            self.inferred_steps.clear();
            self.bot_leaves = None;
            self.listed = None;
        }
        self.game_config = game_config;
        let game_config = std::sync::Arc::clone(&self.game_config);
        self.readers = Readers::new(&game_config);
        self.spare_state.take();
        self.change(|game| {
            *game = None;
            Ok(())
        })?;
        self.state = game_state::GameState::new(&game_config);
        self.move_generator = K::Moves::new_in(&game_config);
        self.infer_generator = K::Moves::new_in(&game_config);
        self.sim = None;
        self.sim_generator = None;
        self.sim_kept = None;
        self.kept_endgame = None;
        self.moves_shown.clear();
        self.spare_shown.clear();
        self.final_scores = None;
        self.game_over = false;
        self.loser = None;
        // as many players as the rules say, a new one played by a person under
        // its default names
        let count = usize::from(game_config.num_players());
        self.players.resize(count, PlayerKind::Human);
        self.players.shrink_to_fit();
        let named = self.default_names.len();
        (self.default_names).extend((named..count).map(player_name));
        self.default_names.truncate(count);
        self.default_names.shrink_to_fit();
        self.racks_given.clear();
        self.racks_given.resize(count, false);
        self.racks_given.shrink_to_fit();
        // the next game's players named as new names them
        self.names.clone_from(&self.default_names);
        if let Some((_, _, read)) = &self.kwg
            && !read.fits_alphabet(game_config.alphabet().len())
        {
            self.kwg = None;
            writeln!(
                self.out(),
                "the lexicon has tiles these rules do not: none now (kwg FILE for another)"
            )?;
        }
        // the lexicon kept, as the graph these rules need
        if let Some((path, _, read)) = self.kwg.clone() {
            self.use_kwg(&path, read)?;
        }
        if game_config.check_klv(&self.klv).is_err() {
            self.use_klv(self.klvs_read[&no_leaves()].clone());
            writeln!(
                self.out(),
                "the leave values do not fit these rules: none now (klv FILE for others)"
            )?;
        }
        Ok(())
    }

    // the word graph, or an error saying to read one
    fn kwg(&self) -> error::Returns<&std::sync::Arc<kwg::Kwg<kwg::Node24>>> {
        Ok(&self.kwg.as_ref().ok_or("no kwg: kwg FILE first")?.1)
    }

    // the word graph's run letters, found as it was first used, held apart
    // from it (lent to a borrow of it by RunBits::of)
    fn run_letters(&self) -> error::Returns<&kwg::RunBits> {
        let kwg = self.kwg()?;
        Ok(&self.run_letters_found[&std::sync::Arc::as_ptr(kwg).addr()])
    }

    // the lexicon's endgame solver under these rules (endgame_solvers), made
    // at its first use, when the rules are checked for an endgame, taken out
    // to solve the side to move's endgame from this state, once the bag is
    // empty and both racks are known, renewed or not (take_solver);
    // keep_endgame_solver gives it back
    fn take_endgame_solver<const TWO_PLAYERS: bool>(
        &mut self,
        state: &game_state::GameState,
        renew: bool,
    ) -> error::Returns<AnySolver<K::Moves, LEAN, TWO_PLAYERS>>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        if !state.bag.is_empty() {
            return Err("the bag is not empty, and an endgame needs it to be".into());
        }
        let mut solver = self.take_solver::<TWO_PLAYERS>(renew)?;
        solver.init_players_after_scoreless_turns(
            &state.board_tiles,
            state.players.iter().map(|player| &player.rack[..]),
            state.pass_turns,
            state.zero_turns,
        );
        Ok(solver)
    }

    // the lexicon's solver, renewed for another solve, or as the last solve
    // left it: its table, and a pass a limit stopped, kept for a solve of the
    // same position to go on with; a table holding nothing as many bytes as
    // memory reserve asks, a reserve typed since the last solve sizing a kept
    // table too, smaller or bigger, and a kept table else the size it grew to
    fn take_solver<const TWO_PLAYERS: bool>(
        &mut self,
        renew: bool,
    ) -> error::Returns<AnySolver<K::Moves, LEAN, TWO_PLAYERS>>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        let vocab = &self.vocab()?;
        let path = &self.kwg.as_ref().ok_or("no kwg: kwg FILE first")?.0;
        let kept = AnySolver::<K::Moves, LEAN, TWO_PLAYERS>::kept(
            &mut self.endgame_solvers,
            &mut self.players_endgame_solvers,
        );
        let reserve = self.table_reserve;
        let typed = renew && std::mem::take(&mut self.reserve_typed);
        let mut solver = match kept.remove(path) {
            Some(mut solver) => {
                if renew {
                    solver.renew_for_another_solve(typed.then_some(reserve));
                }
                solver
            }
            None => {
                self.game_config.supports(game_config::Op::Endgame)?;
                endgame::EndgameSolver::with_generator_shared(
                    &self.game_config,
                    vocab,
                    self.run_letters()?.of(vocab.words())?,
                    K::Moves::new_in(&self.game_config),
                )?
            }
        };
        if reserve != 0 {
            solver.reserve_table(reserve);
        }
        Ok(solver)
    }

    // a solver take_endgame_solver took out, kept for the lexicon's next
    fn keep_endgame_solver<const TWO_PLAYERS: bool>(
        &mut self,
        solver: AnySolver<K::Moves, LEAN, TWO_PLAYERS>,
    ) -> error::Returns<()>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        let path = &self.kwg.as_ref().ok_or("no kwg: kwg FILE first")?.0;
        AnySolver::<K::Moves, LEAN, TWO_PLAYERS>::kept(
            &mut self.endgame_solvers,
            &mut self.players_endgame_solvers,
        )
        .insert(path.clone(), solver);
        Ok(())
    }

    // solve the endgame from state within the limits, on the solver renewed or
    // as the last solve left it (to go on with a solve of state it kept), and
    // its best line; each pass said as it ends, with the time since t0. Given
    // a move played (withdrawn, if so), the same one solve searches it first
    // at its root (solve_within_first) and values it too, each pass said as
    // the solver's listener hears it
    fn solve_and_line<const TWO_PLAYERS: bool>(
        &mut self,
        state: &game_state::GameState,
        limits: &endgame::Limits,
        (renew, steer, played): (bool, &mut Steer, Option<&(movegen::Play, bool)>),
        (t0, printer): (std::time::Instant, Option<&Printer>),
    ) -> error::Returns<SteeredSolve>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        use std::fmt::Write as _;
        let (game_config, walk, klv) = (
            &self.game_config.clone(),
            &self.walk_vocab()?,
            &self.klv.clone(),
        );
        let flipped = self.flipped();
        let name = |play: &movegen::Play| -> error::Returns<String> {
            let board_snapshot =
                movegen::BoardSnapshot::new(&state.board_tiles, game_config, walk, klv);
            let text = coordinates::written(play.fmt(&board_snapshot)?.to_string());
            let dim = game_config.board_layout().dim();
            Ok(coordinates::shown_text(text, flipped, dim))
        };
        let flags = (self.pass_stop.clone(), self.pass_ended.clone());
        let how_far = self.how_far.clone();
        let mut given = match &steer.only {
            Some(only) => Some(self.root_moves(state, only)?),
            None => None,
        };
        let changes = std::mem::take(&mut steer.changes);
        // the first moves steered, from the solver's first moves (renewed
        // where a change asked for leaves another set of them)
        let mut renew = renew;
        let mut said = String::new();
        let mut solver = self.take_endgame_solver::<TWO_PLAYERS>(state, renew)?;
        let quiet = self.quiet;
        let solved = (|| -> error::Returns<Option<SolvedLine>> {
            if !changes.is_empty() && steer.roots.is_none() {
                let plays = solver.root_plays(state.turn, &mut given)?;
                steer.roots = Some(endgame::RootSteering::new(plays.unwrap_or_default()));
            }
            if let Some(roots) = &mut steer.roots {
                for (play, change) in changes {
                    let (was, changed) = roots.change(&play, change)?;
                    writeln!(said, "{}: was {}", name(&play)?, standing_name(&was))?;
                    renew |= changed;
                }
            }
            if renew {
                solver.renew_for_another_solve(None);
                solver.init_players_after_scoreless_turns(
                    &state.board_tiles,
                    state.players.iter().map(|player| &player.rack[..]),
                    state.pass_turns,
                    state.zero_turns,
                );
            }
            let roots = match &mut steer.roots {
                Some(roots) => roots.roots(&mut given),
                None => Some(&mut given),
            };
            let Some(roots) = roots else {
                return Ok(None);
            };
            let (solved, valued) = match played {
                Some((play, withdrawn)) => {
                    let (solved, valued) = listened(&mut solver, quiet, printer, |solver| {
                        solver.solve_within_first(state.turn, limits, roots, (play, *withdrawn))
                    })?;
                    say_how_far(&how_far, solved.depth)?;
                    (solved, Some(valued))
                }
                None => {
                    let solved = solve_endgame_by_passes(
                        &mut solver,
                        state,
                        limits,
                        (quiet, printer),
                        flags,
                        ((t0, &name, &how_far), roots),
                    )?;
                    (solved, None)
                }
            };
            Ok(Some((
                solved,
                self.endgame_line(&mut solver, state)?,
                valued,
            )))
        })();
        self.keep_endgame_solver(solver)?;
        Ok((said, solved?))
    }

    // the plays given, checked as the first moves of the endgame from state
    fn root_moves(
        &mut self,
        state: &game_state::GameState,
        plays: &[movegen::Play],
    ) -> error::Returns<endgame::RootMoves> {
        let walk = self.walk_vocab()?;
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &self.game_config, &walk, &self.klv);
        endgame::RootMoves::checked(&snapshot, state, plays.to_vec(), &mut self.play_scorer)
    }

    fn solved_move<const TWO_PLAYERS: bool>(
        &mut self,
        state: &game_state::GameState,
        limits: &endgame::Limits,
        renew: bool,
    ) -> error::Returns<Option<movegen::Play>>
    where
        AnySolver<K::Moves, LEAN, TWO_PLAYERS>: KeptSolvers<K::Moves, LEAN>,
    {
        let mut solver = self.take_endgame_solver::<TWO_PLAYERS>(state, renew)?;
        let solve = |solver: &mut AnySolver<K::Moves, LEAN, TWO_PLAYERS>| {
            solver.solved_move(state.turn, limits, &mut None)
        };
        let play = if self.quiet {
            solve(&mut solver)
        } else {
            // each depth said as it finishes, as the endgame command says it
            // (solve_endgame_by_passes), through the printer if given, else to
            // the terminal's error stream; between, its progress as it ticks
            let (game_config, walk, klv) = (
                self.game_config.clone(),
                self.walk_vocab()?,
                self.klv.clone(),
            );
            let (board_tiles, flipped) = (state.board_tiles.clone(), self.flipped());
            let printer = self.printer.clone();
            let ticks = printer.clone();
            let mut tick = endgame_watch::ticking(move |progress, elapsed| {
                say_on(
                    ticks.as_ref(),
                    format!("endgame: {}\n", progress.after(elapsed)),
                )
            });
            let t0 = std::time::Instant::now();
            let watch = move |progress: &endgame::Progress| {
                let Some(value) = progress.value else {
                    return tick(progress);
                };
                let best = match &progress.best {
                    Some(play) => {
                        let board_snapshot =
                            movegen::BoardSnapshot::new(&board_tiles, &game_config, &walk, &klv);
                        let text = coordinates::written(play.fmt(&board_snapshot)?.to_string());
                        let dim = game_config.board_layout().dim();
                        coordinates::shown_text(text, flipped, dim)
                    }
                    None => "none".to_string(),
                };
                say_on(
                    printer.as_ref(),
                    format!(
                        "endgame: depth {} finished after {:?}: {best}, the side to move gains {value}\n",
                        progress.depth,
                        t0.elapsed(),
                    ),
                )
            };
            solver.listening(watch, |solver| solver.naming_passes(solve))
        };
        self.keep_endgame_solver(solver)?;
        play
    }

    fn vocabs(&self) -> error::Returns<Vocabs> {
        let (path, kwg, _) = self.kwg.as_ref().ok_or("no kwg: kwg FILE first")?;
        let rules = std::sync::Arc::as_ptr(&self.game_config).addr();
        let mut vocabs_built = self.vocabs_built.borrow_mut();
        if let Some((vocab, walk)) = (vocabs_built.get(path)).and_then(|of| of.get(&rules)) {
            return Ok((vocab.clone(), walk.clone()));
        }
        let vocab = movegen::Vocab::new(&self.game_config, kwg, movegen::Tables::Anagrams)?;
        let walk = vocab.without_tables();
        (vocabs_built.entry(path.clone()).or_default())
            .insert(rules, (vocab.clone(), walk.clone()));
        Ok((vocab, walk))
    }

    fn vocab(&self) -> error::Returns<movegen::Vocab<kwg::Node24>> {
        Ok(self.vocabs()?.0)
    }

    fn walk_vocab(&self) -> error::Returns<movegen::Vocab<kwg::Node24>> {
        Ok(self.vocabs()?.1)
    }

    // a change to the game, kept only if the game it makes can be rebuilt;
    // otherwise the game and its state stay as they were. A line that the game
    // now holds all of is dropped.
    fn change(
        &mut self,
        f: impl FnOnce(&mut Option<Game>) -> error::Returns<()>,
    ) -> error::Returns<()> {
        let mut before = std::mem::take(&mut self.game_before);
        before.clone_from(&self.game);
        let result = f(&mut self.game).and_then(|()| {
            if let Some(game) = &mut self.game {
                let (start, turns) = (&game.start, &game.turns);
                game.lines
                    .retain(|line| line.start != *start || !turns.starts_with(&line.turns));
            }
            self.rebuild()
        });
        if result.is_err() {
            std::mem::swap(&mut self.game, &mut before);
            self.game_before = before;
            self.rebuild()?;
            return result;
        }
        self.game_before = before;
        result
    }

    // play a move after the ones shown, from the rack given to the side to
    // move, else the one the game records for its next move there
    // (Game::next_rack); the moves ahead are cut away and kept as a line;
    // hidden is true for an exchange of tiles no one saw, whose tiles its rack
    // does not keep
    fn push_turn(&mut self, play: movegen::Play, hidden: bool) -> error::Returns<()> {
        let given = matches!(self.players[self.state.turn as usize], PlayerKind::Given);
        self.change(|game| {
            let game = game.as_mut().ok_or("no game: new first")?;
            let mut rack = game.rack.take().or_else(|| game.next_rack().cloned());
            if let (true, Some(rack), movegen::Play::Exchange { tiles }) =
                (hidden, &mut rack, &play)
            {
                game_state::use_tiles(rack, tiles.iter().copied())?;
            }
            game.cut();
            game.turns.push(Turn {
                rack,
                given,
                play,
                hidden,
                after: Vec::new(),
            });
            game.at += 1;
            Ok(())
        })
    }

    // set a rack: the side to move's, for their move, while the game goes on;
    // anyone else's (or anyone's once the game is over), as it is after the
    // moves shown (or before the first move, at the start). Set again, the
    // rack is these tiles. A game lost on a challenge keeps the rack but
    // counts none (end_racks).
    fn type_rack(&mut self, player: Option<usize>, tiles: Vec<u8>) -> error::Returns<()> {
        let to_move = self.state.turn as usize;
        let player = player.unwrap_or(to_move);
        let going = self.final_scores.is_none();
        self.change(|game| {
            let game = game.as_mut().ok_or("no game: new first")?;
            game.cut();
            if player == to_move && going {
                game.rack = Some(tiles);
                return Ok(());
            }
            match game.turns.last_mut() {
                Some(turn) => turn.after.push(After::Rack(player, tiles)),
                None => game.start.push(Start::Rack(player, tiles)),
            }
            Ok(())
        })
    }

    // a place move typed as its word alone, or with its score too: where on
    // the board the word goes, whether or not the words it forms are in the
    // lexicon. The one place, or the one with that score, is read as if typed
    // with its coordinate; when more than one place fits, or none has the
    // score, each place is listed with its score. A player given may place any
    // tiles; the mover's own may place only its rack's.
    fn placed_by_word(&mut self, args: &[String]) -> error::Returns<Vec<String>> {
        let dim = self.game_config.board_layout().dim();
        let (word, wanted) = match args {
            [word] if word != "pass" && notation::parse_coord(word, dim).is_none() => (word, None),
            [word, score] if word != "exch" && notation::parse_coord(word, dim).is_none() => (
                word,
                Some(score.parse::<i32>().map_err(|_| {
                    format!("play {} SCORE, SCORE a number", K::LINE.to_uppercase())
                })?),
            ),
            _ => return Ok(args.to_vec()),
        };
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let given = matches!(self.players[self.state.turn as usize], PlayerKind::Given);
        let walk = &self.walk_vocab()?;
        let typed = self.readers.typed_word(word);
        let mut places = Vec::new();
        let mut tiles = Vec::new();
        for down in [false, true] {
            for lane in 0..if down { dim.cols } else { dim.rows } {
                for idx in 0..if down { dim.rows } else { dim.cols } {
                    let coord = notation::Coord { down, lane, idx };
                    if notation::read_place_word(
                        &self.readers.plays,
                        &self.state.board_tiles,
                        dim,
                        &coord,
                        &typed,
                        &mut tiles,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    let play = movegen::Play::Place {
                        down,
                        lane,
                        idx,
                        word: tiles[..].into(),
                        score: equity::Equity::ZERO,
                    };
                    let mut state = self.state.clone();
                    if given {
                        let mut needed: Vec<u8> =
                            tiles.iter().copied().filter(|&t| t != 0).collect();
                        for tile in needed.iter_mut() {
                            *tile = ScorerOf::<K>::held_tile(*tile);
                        }
                        let rack = completed(&state.current_player().rack, &needed);
                        state.players[state.turn as usize].rack = rack;
                    }
                    let board_snapshot = &movegen::BoardSnapshot::new(
                        &self.state.board_tiles,
                        &self.game_config,
                        walk,
                        &self.klv,
                    );
                    if self
                        .play_scorer
                        .validate_play(board_snapshot, &state, &play)
                        .is_err()
                    {
                        continue;
                    }
                    let score =
                        self.play_scorer.compute_score(board_snapshot, &play) / equity::SCALE;
                    let at = if down {
                        format!("{}{}", display::column(lane)?, idx + 1)
                    } else {
                        format!("{}{}", lane + 1, display::column(idx)?)
                    };
                    places.push((at, score));
                }
            }
        }
        let scoring: Vec<_> = places
            .iter()
            .filter(|(_, score)| wanted.is_none_or(|wanted| *score == wanted))
            .collect();
        if let [(at, _)] = scoring[..] {
            return Ok(vec![at.clone(), word.clone()]);
        }
        if places.is_empty() {
            return Err(format!("{word} goes nowhere on this board").into());
        }
        let listed = places
            .iter()
            .map(|(at, score)| self.shown_text(format!("{at} {word} {score}")))
            .collect::<Vec<_>>()
            .join(", ");
        Err(match wanted {
            Some(wanted) if scoring.is_empty() => format!("no place scores {wanted}: {listed}"),
            _ => format!("{word} goes more than one place: {listed}"),
        }
        .into())
    }

    // for a move as typed: the tiles it takes from its mover's rack, the move
    // to read, and whether those tiles are ones no one saw. A place move takes
    // its placed tiles (a blank as ?), and an exchange its tiles; exch N takes
    // any N from the bag, which the exchange puts back, and is read as exch
    // with those tiles.
    fn tiles_needed(&self, args: &[String]) -> error::Returns<(Vec<u8>, Vec<String>, bool)> {
        let alphabet = self.game_config.alphabet();
        let mut tiles = Vec::new();
        let mut args = args.to_vec();
        let mut hidden = false;
        match args.as_slice() {
            [exch, n] if exch == "exch" && n.bytes().all(|b| b.is_ascii_digit()) => {
                let n = n.parse::<usize>()?;
                let counted = self.exchange_bag(&self.state);
                if n == 0 || n > counted {
                    return Err(format!(
                        "exch 1 to {counted} {}",
                        text::plural(&counted, "tile", "tiles")
                    )
                    .into());
                }
                tiles = self.state.bag.as_slice()[..n].to_vec();
                args[1] = alphabet.fmt_rack(&tiles).to_string();
                hidden = true;
            }
            [exch, text] if exch == "exch" => self.readers.typed_tiles(text, &mut tiles)?,
            [coord, word] if coord != "exch" => {
                let dim = self.game_config.board_layout().dim();
                let coord = notation::parse_coord(coord, dim).ok_or("no such coordinate")?;
                (self.readers).place_word(
                    &self.state.board_tiles,
                    dim,
                    &coord,
                    word,
                    &mut tiles,
                )?;
                tiles.retain(|&tile| tile != 0);
                for tile in tiles.iter_mut() {
                    *tile = ScorerOf::<K>::held_tile(*tile);
                }
            }
            _ => {}
        }
        Ok((tiles, args, hidden))
    }

    // the game as dealt from its seed, except that a player given (as its
    // first move says, or before that move, as the player is) is dealt nothing
    // and its tiles stay in the bag; then the racks set before the first move.
    // The players take turns, player 1 first, or from a position typed in
    // whole, as it says.
    fn dealt(&self, game: &Game) -> error::Returns<(Replay, GameRng)> {
        let mut rng = game.seed.rng();
        let mut state = (self.spare_state.take())
            .unwrap_or_else(|| game_state::GameState::new(&self.game_config));
        match &game.position {
            Some(position) => {
                position.deal::<ScorerOf<K>>(&self.game_config, &mut state, &mut rng)?
            }
            None => state.reset_and_draw_tiles_double_ended(&self.game_config, &mut rng),
        }
        let (players, first) = (self.players.len(), game.first_turn());
        let mut given = vec![false; players];
        for (player, given) in given.iter_mut().enumerate() {
            *given = match game.turns.get((player + players - first) % players) {
                Some(turn) => turn.given,
                None => matches!(self.players[player], PlayerKind::Given),
            };
            if *given {
                let rack = std::mem::take(&mut state.players[player].rack);
                state.bag.return_tiles(&rack);
            }
        }
        let mut replay = Replay {
            state,
            given,
            typed: vec![Vec::new(); players],
        };
        let racks = (game.start.iter()).filter_map(|done| match done {
            Start::Rack(player, tiles) => Some((*player, tiles.clone())),
            Start::Note(_) => None,
        });
        let full = self.game_config.rack_size() as usize;
        replay.type_racks(&last_each(racks.collect()), full)?;
        Ok((replay, rng))
    }

    // the last move shown
    fn last_turn(game: &Option<Game>) -> error::Returns<&Turn> {
        let game = game.as_ref().ok_or("no game: new first")?;
        let turn = game.at.checked_sub(1).map(|at| &game.turns[at]);
        Ok(turn.ok_or("no move to challenge")?)
    }

    // the last move, if it can be challenged: not one the game was lost on,
    // nor one taken back, nor one that stood a challenge, nor a pass or a
    // turn lost, which has nothing to challenge
    fn challengeable(game: &Option<Game>, players: usize) -> error::Returns<&Turn> {
        let turn = Self::last_turn(game)?;
        let game = game.as_ref().ok_or("no game: new first")?;
        if turn.loser().is_some() {
            return Err("the game was lost on a challenge".into());
        }
        if turn.withdrawn() {
            return Err("the last move was withdrawn already".into());
        }
        // a penalty to the challenger after it, of any points (none under
        // minus 0), is what a challenge that stood under minus leaves (a file
        // says no more)
        let challenger = (game.first_turn() + game.at) % players;
        let penalized = (turn.after.iter())
            .any(|after| matches!(after, After::Penalty(player, _) if *player == challenger));
        if turn.bonus().is_some() || penalized {
            return Err("the last move stood a challenge already".into());
        }
        if matches!(&turn.play, movegen::Play::Exchange { tiles } if tiles.is_empty()) {
            return Err(format!("the last move made no {} to challenge", K::LINE).into());
        }
        Ok(turn)
    }

    // a move the rules forbid does not stand, whatever its words
    fn challenge_facts(&mut self, args: &[String]) -> error::Returns<ChallengeFacts> {
        let turn = Self::last_turn(&self.game)?;
        let exchange = matches!(turn.play, movegen::Play::Exchange { .. });
        // the rules' checks, on the game as it stood before the move
        let before = self.state_before_last()?;
        let checked = self.exchange_checked(&before, &turn.play);
        let forbidden = (self.play_scorer.validate_play(
            &movegen::BoardSnapshot::new(
                &checked.board_tiles,
                &self.game_config,
                &self.walk_vocab()?,
                &self.klv,
            ),
            &checked,
            &turn.play,
        ))
        .is_err_and(|e| play_scorer::RULED_OUT.contains(&e.to_string().as_str()));
        let board_before = &self
            .moves_shown
            .last()
            .ok_or("no move to challenge")?
            .board_before;
        let held_walk = self.walk_vocab()?;
        let board_snapshot =
            &movegen::BoardSnapshot::new(board_before, &self.game_config, &held_walk, &self.klv);
        let mut made = Vec::<Vec<u8>>::new();
        let mut invalid = Vec::<Vec<u8>>::new();
        let play = &turn.play;
        K::each_line(
            &mut self.play_scorer,
            board_snapshot,
            play,
            |word, valid| {
                if !made.iter().any(|w| w == word) {
                    made.push(word.to_vec());
                }
                if !valid {
                    invalid.push(word.to_vec());
                }
            },
        );
        let mut named = Vec::<Vec<u8>>::new();
        let reader = alphabet::AlphabetReader::new_for_words(self.game_config.alphabet());
        for arg in args {
            let mut word = Vec::new();
            reader.set_word(arg, &mut word)?;
            if !made.contains(&word) {
                return Err(format!("{arg}: not {} the last move made", a_line::<K>()).into());
            }
            if !named.contains(&word) {
                named.push(word);
            }
        }
        drop(checked);
        Ok(ChallengeFacts {
            made,
            invalid,
            named,
            exchange,
            forbidden,
            before,
        })
    }

    fn push_word(&self, text: &mut String, word: &[u8]) -> error::Returns<()> {
        let alphabet = self.game_config.alphabet();
        for &tile in word {
            text.push_str(alphabet.of_board(tile).ok_or("a tile has no name")?);
        }
        Ok(())
    }

    // the state the last move shown was played in: the moves before it made
    // again from the game's seed, as rebuild makes them, and its mover holding
    // the rack they played it from
    fn state_before_last(&self) -> error::Returns<game_state::GameState> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let last = game.at.checked_sub(1).ok_or("no move before")?;
        let (mut replay, mut rng) = self.dealt(game)?;
        for turn in &game.turns[..last] {
            let held = replay.ready_rack(&self.game_config, turn)?;
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            replay.end_of_turn(&self.game_config, turn, held)?;
            replay.state.next_turn()?;
        }
        replay.ready_rack(&self.game_config, &game.turns[last])?;
        replay.hold_hidden(&game.turns[last])?;
        Ok(replay.state)
    }

    // rebuild the state after the moves shown from the game's seed, with the
    // rack given to the side to move, else the one the game records for the
    // move played next from there (Game::next_rack); else, by how each is
    // played: a player dealt draws a full rack; a player given holds only what
    // is known of its rack (a rack dealt before keeps only what was typed of
    // it)
    fn rebuild(&mut self) -> error::Returns<()> {
        let Some(game) = &self.game else {
            return Ok(());
        };
        let (mut replay, mut rng) = self.dealt(game)?;
        let mut final_scores = None;
        let mut moves_shown = std::mem::take(&mut self.spare_shown);
        let mut loser = None;
        for (at, turn) in game.turns[..game.at].iter().enumerate() {
            if final_scores.is_some() {
                return Err("the game is over".into());
            }
            let held = replay.ready_rack(&self.game_config, turn)?;
            let play = turn.played();
            let players = &replay.state.players;
            if let Some(shown) = moves_shown.get_mut(at) {
                shown
                    .board_before
                    .copy_from_slice(&replay.state.board_tiles);
                shown.play.clone_from(&play);
                shown.player = replay.state.turn as usize;
                for (rack, player) in shown.racks.iter_mut().zip(players.iter()) {
                    rack.clone_from(&player.rack);
                }
                shown.hidden = turn.hidden;
            } else {
                moves_shown.push(ShownMove {
                    board_before: replay.state.board_tiles.to_vec(),
                    play: play.into_owned(),
                    player: replay.state.turn as usize,
                    racks: players.iter().map(|player| player.rack.clone()).collect(),
                    hidden: turn.hidden,
                });
            }
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            final_scores = replay.end_of_turn(&self.game_config, turn, held)?;
            loser = turn.loser();
            if final_scores.is_none() {
                replay.state.next_turn()?;
            }
        }
        moves_shown.truncate(game.at);
        if final_scores.is_none() {
            let to_move = replay.state.turn as usize;
            let given = matches!(self.players[to_move], PlayerKind::Given);
            if given && !replay.given[to_move] {
                replay.forget_drawn(to_move);
            }
            replay.given[to_move] = given;
            match (&game.rack, game.next_rack()) {
                (Some(rack), _) | (None, Some(rack)) => {
                    replay.give_rack(rack, self.game_config.rack_size() as usize)?
                }
                (None, None) if !given => top_up(&self.game_config, &mut replay.state, to_move),
                (None, None) => {}
            }
        } else if game.rack.is_some() {
            return Err("the game is over".into());
        }
        self.racks_given = replay.given;
        let was = std::mem::replace(&mut self.state, replay.state);
        self.spare_state.set(Some(was));
        self.spare_shown = std::mem::replace(&mut self.moves_shown, moves_shown);
        if self.moves_shown.is_empty() {
            self.inferred_steps.clear();
        }
        let shown = &game.turns[..game.at];
        let final_scores = final_scores.map(|scores| final_after_time(scores, shown));
        let game_over = final_scores.is_some()
            || (game.at < game.turns.len()
                && (self.players.iter()).any(|player| matches!(player, PlayerKind::Bot(_)))
                && self.game_ends(game)?);
        self.final_scores = final_scores.transpose()?;
        self.game_over = game_over;
        self.loser = loser;
        Ok(())
    }

    // whether the game's last move ends it, every move made again from the
    // game's seed
    fn game_ends(&self, game: &Game) -> error::Returns<bool> {
        let (mut replay, mut rng) = self.dealt(game)?;
        let mut over = false;
        for turn in &game.turns {
            let held = replay.ready_rack(&self.game_config, turn)?;
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            over = replay.end_of_turn(&self.game_config, turn, held)?.is_some();
            if !over {
                replay.state.next_turn()?;
            }
        }
        self.spare_state.set(Some(replay.state));
        Ok(over)
    }

    // read a move as typed (pass, an exchange, or a coordinate and a word),
    // check it against the board and the rack, and score it; the words it
    // forms that the lexicon lacks are noted, the move standing until
    // challenged
    fn read_play(&mut self, args: &[String]) -> error::Returns<movegen::Play> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        let play = match args {
            [pass] if pass == "pass" => movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            [exch, tiles] if exch == "exch" => {
                let (readers, v) = (&self.readers, &mut self.play_tiles);
                readers.typed_tiles(tiles, v)?;
                movegen::Play::Exchange {
                    tiles: v[..].into(),
                }
            }
            [coord, word] => {
                let dim = self.game_config.board_layout().dim();
                let coord = notation::parse_coord(coord, dim).ok_or("no such coordinate")?;
                let v = &mut self.play_tiles;
                (self.readers).place_word(&self.state.board_tiles, dim, &coord, word, v)?;
                movegen::Play::Place {
                    down: coord.down,
                    lane: coord.lane,
                    idx: coord.idx,
                    word: v[..].into(),
                    score: equity::Equity::ZERO,
                }
            }
            _ => {
                let line = K::LINE.to_uppercase();
                return Err(format!(
                        "play 8D {line}, play D8 {line}, play {line} [SCORE], play exch TILES, or play pass"
                    )
                    .into());
            }
        };
        self.checked_play(play)
    }

    // a move as read, checked against the board and the rack, and scored, as
    // read_play checks and scores one; the words it forms that the lexicon
    // lacks are noted, the move standing until challenged
    fn checked_play(&mut self, play: movegen::Play) -> error::Returns<movegen::Play> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        let walk = &self.walk_vocab()?;
        let nonstandard = self.game.as_ref().is_some_and(|game| game.nonstandard);
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            walk,
            &self.klv,
        );
        let mut play = if nonstandard
            && matches!(&play, movegen::Play::Exchange { tiles } if !tiles.is_empty())
        {
            self.nonstandard_exchange(&play)?
        } else {
            let state = self.exchange_checked(&self.state, &play);
            match (self.play_scorer).validate_play(board_snapshot, &state, &play) {
                Ok(valid) => valid.unwrap_or(play),
                // what the rules forbid but a game can still show: a
                // nonstandard game takes such a move as played
                Err(e) => match (
                    play_scorer::RULED_OUT.contains(&e.to_string().as_str()),
                    nonstandard,
                ) {
                    (true, true) => play,
                    (true, false) => return Err(format!("{e} {NONSTANDARD}").into()),
                    (false, _) => return Err(e),
                },
            }
        };
        if let movegen::Play::Place { .. } = play {
            let recounted = self.play_scorer.compute_score(board_snapshot, &play);
            if let movegen::Play::Place { score, .. } = &mut play {
                *score = equity::Equity::new(recounted);
            }
        }
        // noted only where lines print: not while a file's game is read in
        if self.printing {
            let mut phonies = String::new();
            write_phonies::<K>(
                &mut self.play_scorer,
                board_snapshot,
                &play,
                &mut phonies,
                None,
            )?;
            if !phonies.is_empty() {
                writeln!(self.out(), "{}: {phonies}", K::INVALID)?;
            }
        }
        Ok(play)
    }

    // an exchange as a nonstandard game takes it: the rules forbid one with
    // too few tiles in the bag, or by a player with no exchanges left, but a
    // game can still hold one, so it stands as played; what cannot be done at
    // all, more tiles than the bag holds (as exchange_bag counts it) or a tile
    // not on the rack, is still refused
    fn nonstandard_exchange(&self, play: &movegen::Play) -> error::Returns<movegen::Play> {
        let movegen::Play::Exchange { tiles } = play else {
            return Ok(play.clone());
        };
        if tiles.len() > self.exchange_bag(&self.state) {
            return Err("cannot exchange more tiles than the bag holds".into());
        }
        let mut left = self.state.current_player().rack.clone();
        for &tile in tiles.iter() {
            let at = (left.iter().position(|&held| held == tile))
                .ok_or("cannot exchange a tile not on rack")?;
            left.swap_remove(at);
        }
        let mut sorted = tiles.to_vec();
        sorted.sort_unstable();
        Ok(movegen::Play::Exchange {
            tiles: sorted[..].into(),
        })
    }

    // the tiles in state's bag as an exchange counts them: the tiles unseen by
    // the side to move less the other players' racks, a rack given short of a
    // full one counted full, as the tiles no one knows of it sit in the bag
    fn exchange_bag(&self, state: &game_state::GameState) -> usize {
        let full = self.game_config.rack_size() as usize;
        let mover = state.turn as usize;
        (state.players.iter().enumerate())
            .filter(|&(player, _)| player != mover)
            .fold(state.bag.len(), |bag, (_, player)| {
                bag.saturating_sub(full.saturating_sub(player.rack.len()))
            })
    }

    // state as an exchange of tiles is checked on it: its bag holding only as
    // many tiles as exchange_bag counts (which tiles stays unread, as a check
    // counts them); state itself for any other move, or where the two agree
    fn exchange_checked<'s>(
        &self,
        state: &'s game_state::GameState,
        play: &movegen::Play,
    ) -> std::borrow::Cow<'s, game_state::GameState> {
        let counted = self.exchange_bag(state);
        match play {
            movegen::Play::Exchange { tiles } if !tiles.is_empty() && counted < state.bag.len() => {
                let mut checked = state.clone();
                while checked.bag.len() > counted {
                    checked.bag.pop();
                }
                std::borrow::Cow::Owned(checked)
            }
            _ => std::borrow::Cow::Borrowed(state),
        }
    }

    // the board, the players, and the moves, as board then list, the game's
    // end last
    fn show(&mut self) -> error::Returns<()> {
        if !self.printing {
            return Ok(());
        }
        if self.game.is_none() {
            writeln!(self.out(), "no game: new to start one")?;
            return Ok(());
        }
        self.board_rows()?;
        self.move_rows(&mut self.out())?;
        self.over_row()
    }

    // the board, the players, and whether the game is over, in rows of a
    // number fixed by the board and the players
    fn board(&self) -> error::Returns<()> {
        if !self.printing {
            return Ok(());
        }
        if self.game.is_none() {
            writeln!(self.out(), "no game: new to start one")?;
            return Ok(());
        }
        self.board_rows()?;
        self.over_row()
    }

    // the moves, a row each (move_rows), or with sheet, as a scoresheet
    // (move_sheet)
    fn list(&mut self, sheet: bool) -> error::Returns<()> {
        if !self.printing {
            return Ok(());
        }
        let Some(game) = &self.game else {
            writeln!(self.out(), "no game: new to start one")?;
            return Ok(());
        };
        // the notes on the game, before its first move
        let notes = (game.start.iter())
            .filter_map(|done| match done {
                Start::Note(note) => Some(note_rows(note)),
                Start::Rack(..) => None,
            })
            .flatten()
            .collect::<Vec<_>>();
        for note in notes {
            writeln!(self.out(), "{note}")?;
        }
        if !sheet {
            return self.move_rows(&mut self.out());
        }
        // the terminal's columns as the line was typed, 0 when not known
        let size = crate::shell_session::TERMINAL_SIZE.load(std::sync::atomic::Ordering::Relaxed);
        self.move_sheet(&mut self.out(), usize::try_from(size >> 32).unwrap_or(0))
    }

    // the main word of the last play of tiles before the position shown, to be
    // marked on the board: a pass, an exchange, or a challenge since leaves it
    // marked, and a phony taken back marks the play before it
    fn last_play(&self) -> Option<display::LastPlay> {
        let game = self.game.as_ref()?;
        let turns = game.turns.get(..game.at)?.iter().rev();
        let play = turns
            .map(|turn| turn.played())
            .find(|play| matches!(**play, movegen::Play::Place { .. }))?;
        let layout = self.game_config.board_layout();
        display::LastPlay::of(layout, &self.state.board_tiles, &play)
    }

    // the board, then a row a player (its number, score, and rack), and the
    // tiles the side to move has not seen
    fn board_rows(&self) -> error::Returns<()> {
        let mut out = self.out();
        let alphabet = self.game_config.alphabet();
        let layout = self.game_config.board_layout();
        display::write_board_labeled(
            &mut out,
            alphabet,
            layout,
            &self.state.board_tiles,
            self.flipped(),
            self.last_play(),
        )?;
        let turn = self.state.turn as usize;
        let now = std::time::Instant::now();
        for (i, player) in self.state.players.iter().enumerate() {
            write!(out, "player {} {} (", i + 1, self.nickname(i))?;
            match &self.players[i] {
                PlayerKind::Human => write!(out, "human")?,
                PlayerKind::Given => write!(out, "given")?,
                PlayerKind::Bot(bot) => write!(out, "bot {}", bot.args.words())?,
            }
            write!(out, "): {}", player.score.descaled())?;
            if !player.rack.is_empty() {
                write!(out, " {}", self.rack_shown(i, &player.rack))?;
            }
            // the clock, where one is set, as the clock command says it
            if let Some(clock) = &self.clock {
                write!(out, " clock {}", clock.said(i, now)?)?;
            }
            writeln!(
                out,
                "{}",
                if i == turn && self.final_scores.is_none() {
                    " (to move)"
                } else {
                    ""
                },
            )?;
        }
        if !matches!(self.players[turn], PlayerKind::Bot(_)) {
            let mut unseen = self.spare_unseen.take();
            unseen.clear();
            unseen.extend_from_slice(self.state.bag.as_slice());
            for (i, player) in self.state.players.iter().enumerate() {
                if i != turn {
                    unseen.extend_from_slice(&player.rack);
                }
            }
            unseen.sort_unstable();
            let mut kinds = String::new();
            K::write_kinds(&mut kinds, alphabet, &unseen)?;
            let written = writeln!(
                out,
                "unseen by player {}: {} {} ({kinds})",
                turn + 1,
                unseen.len(),
                GroupedTiles {
                    alphabet,
                    tiles: &unseen,
                },
            );
            self.spare_unseen.set(unseen);
            written?;
        }
        Ok(())
    }

    // the moves list (write_move_rows) of the game's moves (ListedMove)
    fn move_rows(&mut self, out: &mut impl Write) -> error::Returns<()> {
        let (moves, last) = self.listed_moves()?;
        write_move_rows::<K>(out, &moves, &last)
    }

    // the moves list as a scoresheet (list --sheet): a column a player, headed
    // by them, and a row a turn, each player's move of it in their column
    // (marked ~ ahead of the one shown): its rack, coordinate, tiles, score,
    // and total, each padded to its widest entry in that player's column, the
    // columns apart by a bar; under the turn, across the columns, each of its
    // moves' rows that are not a move (what is said of it, the words it formed
    // that the lexicon lacks, its notes, its penalties, and the end of the
    // game); last, the rows after the last move. Where the turns' rows are
    // wider than the terminal's columns (0, not a terminal, has no limit), the
    // moves list as list gives it
    fn move_sheet(&mut self, out: &mut impl Write, columns: usize) -> error::Returns<()> {
        let (moves, last) = self.listed_moves()?;
        let players = self.players.len();
        // the turns, each its moves by player: a move starts a turn where its
        // player or a player after it has moved in the last one
        let mut turns = Vec::<Vec<Option<usize>>>::new();
        for (at, listed) in moves.iter().enumerate() {
            match turns.last_mut() {
                Some(turn) if turn[listed.mover..].iter().all(Option::is_none) => {
                    turn[listed.mover] = Some(at);
                }
                _ => {
                    let mut turn = vec![None; players];
                    turn[listed.mover] = Some(at);
                    turns.push(turn);
                }
            }
        }
        let sheet_cells = |listed: &ListedMove| {
            let [_, _, rack, coordinate, tiles, score, total] = listed.widths();
            [rack, coordinate, tiles, score, total]
        };
        let widths = (0..players)
            .map(|player| {
                let played = moves.iter().filter(|listed| listed.mover == player);
                column_widths(played.map(sheet_cells))
            })
            .collect::<Vec<_>>();
        // each over the rack, past the mark: the player's nickname, as the
        // score lines under the board give it
        let heads = (0..players)
            .map(|player| format!(" {}", self.nickname(player)))
            .collect::<Vec<_>>();
        // a cell: its mark, then its five columns a space apart
        let cell_widths = (widths.iter().zip(&heads))
            .map(|(widths, head)| (1 + widths.iter().sum::<usize>() + 4).max(printed_width(head)))
            .collect::<Vec<_>>();
        let wn = printed_width(&turns.len().to_string());
        // the number, its dot and space, the cells, and a bar between
        let wide = wn + 2 + cell_widths.iter().sum::<usize>() + 3 * (players - 1);
        if columns != 0 && wide > columns {
            return write_move_rows::<K>(out, &moves, &last);
        }
        let indent = " ".repeat(wn + 2);
        // a row of cells, each padded to its width, a bar between, up to its
        // last cell not empty, with no space at its end
        let row = |out: &mut dyn Write, first: &str, cells: &[String]| {
            let mut line = first.to_string();
            let filled = cells.iter().rposition(|cell| !cell.is_empty());
            let cells = &cells[..filled.map_or(0, |at| at + 1)];
            for (player, (cell, &width)) in cells.iter().zip(&cell_widths).enumerate() {
                if player > 0 {
                    line.push_str(" | ");
                }
                line.push_str(&format!("{cell:<width$}"));
            }
            writeln!(out, "{}", line.trim_end())
        };
        if !turns.is_empty() {
            row(out, &indent, &heads)?;
        }
        for (number, turn) in turns.iter().enumerate() {
            let cells = (turn.iter().zip(&widths))
                .map(|(at, widths)| {
                    let Some(at) = at else {
                        return String::new();
                    };
                    let listed = &moves[*at];
                    let ListedMove {
                        rack,
                        coordinate,
                        tiles,
                        score,
                        total,
                        ..
                    } = listed;
                    let [wr, wc, wt, ws, wo] = *widths;
                    let mark = if listed.ahead { '~' } else { ' ' };
                    format!(
                        "{mark}{rack:<wr$} {coordinate:<wc$} {tiles:<wt$} {score:>ws$} {total:>wo$}"
                    )
                })
                .collect::<Vec<_>>();
            row(out, &format!("{:>wn$}. ", number + 1), &cells)?;
            for listed in turn.iter().flatten().map(|&at| &moves[at]) {
                let mut said = listed.said.clone();
                if !listed.phonies.is_empty() {
                    said.push(format!("{}: {}", K::INVALID, listed.phonies));
                }
                if !said.is_empty() {
                    let said = said.join("; ");
                    // the player named as its column is headed
                    writeln!(out, "{indent}{}: {said}", self.nickname(listed.mover))?;
                }
                for row in &listed.under {
                    writeln!(out, "{indent}{row}")?;
                }
            }
        }
        for row in &last {
            writeln!(out, "{indent}{row}")?;
        }
        Ok(())
    }

    // the moves of the game as the moves list gives them, then the rows after
    // the last move: in a game not over, what time cost each player so far,
    // off the score as it stands, as GCG gives it
    fn listed_moves(&mut self) -> error::Returns<(Vec<ListedMove>, Vec<String>)> {
        let (mut moves, mut last) = (Vec::new(), Vec::new());
        let (Some(game), Some(_)) = (&self.game, &self.kwg) else {
            return Ok((moves, last));
        };
        let (mut replay, mut rng) = self.dealt(game)?;
        let walk = &self.walk_vocab()?;
        let mut ended = false;
        for (i, turn) in game.turns.iter().enumerate() {
            let held = replay.ready_rack(&self.game_config, turn)?;
            let mover = replay.state.turn as usize;
            let rack = RackShown {
                hidden: turn.hidden || self.tiles_hidden(mover),
                alphabet: self.game_config.alphabet(),
                rack: &replay.state.players[mover].rack,
            }
            .to_string();
            let board_snapshot = &movegen::BoardSnapshot::new(
                &replay.state.board_tiles,
                &self.game_config,
                walk,
                &self.klv,
            );
            let shown = match self.exchange_shown(mover, turn) {
                Some(shown) => shown,
                None => self.shown_play(&turn.play, board_snapshot)?,
            };
            let (mut phonies, mut also) = (String::new(), String::new());
            write_phonies::<K>(
                &mut self.play_scorer,
                board_snapshot,
                &turn.play,
                &mut phonies,
                Some(&mut also),
            )?;
            // the move as the library writes it (8D RAT 6, Exch. ABC, Pass),
            // in its columns, its score what it added to its player's total
            let (coordinate, rest) = shown.split_once(' ').unwrap_or((&shown, ""));
            let tiles = match &turn.play {
                movegen::Play::Place { .. } => rest.rsplit_once(' ').map_or(rest, |(t, _)| t),
                movegen::Play::Exchange { .. } => rest,
            };
            // what is said after the total: a challenge's bonus, the board's
            // score where it was misscored, every other word it formed (after
            // its own), and taken back, with the score it was played for
            let mut said = Vec::new();
            if let Some(bonus) = turn.bonus() {
                said.push(format!("includes {bonus:+} after a challenge"));
            }
            // a pass or an exchange scores nothing on the board
            let board = match &turn.play {
                movegen::Play::Place { score, .. } => score.descaled().raw(),
                movegen::Play::Exchange { .. } => 0,
            };
            if turn.adjust() != 0 {
                said.push(format!("correct score is {board}"));
            }
            if !also.is_empty() {
                said.push(format!("also {also}"));
            }
            if turn.withdrawn() {
                said.push(format!("withdrawn, scored {}", board + turn.adjust()));
            }
            let before = replay.state.players[mover].score.descaled().raw();
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            let final_scores = replay.end_of_turn(&self.game_config, turn, held)?;
            // its player's total before the penalties after it, which their
            // rows give
            let total = replay.state.players[mover].score.descaled().raw() + turn.penalty(mover);
            let score = total - before;
            // its notes and its penalties (a challenge's under minus among
            // them), in their order, each penalty with its player's total as
            // it left it
            let mut under = Vec::new();
            for (k, after) in turn.after.iter().enumerate() {
                match after {
                    After::Note(note) => under.extend(note_rows(note)),
                    After::Penalty(player, points) => {
                        let later = (turn.after[k + 1..].iter())
                            .filter_map(|after| match after {
                                After::Penalty(s, p) if s == player => Some(*p),
                                _ => None,
                            })
                            .sum::<i32>();
                        let total = replay.state.players[*player].score.descaled().raw();
                        under.push(format!(
                            "penalty: {} {:+} (total {})",
                            self.nickname(*player),
                            -points,
                            total + later
                        ));
                    }
                    _ => {}
                }
            }
            if let Some(final_scores) = final_scores {
                self.end_rows(&mut under, &replay, turn, final_scores, &game.turns[..=i])?;
                ended = true;
            }
            moves.push(ListedMove {
                ahead: i >= game.at,
                number: i + 1,
                mover,
                player: self.nickname(mover).to_string(),
                rack,
                coordinate: coordinate.to_string(),
                tiles: tiles.to_string(),
                score,
                total,
                said,
                phonies,
                under,
            });
            replay.state.next_turn()?;
        }
        if !ended {
            let scores = replay.state.players.iter();
            let scores = scores.map(|player| player.score.raw()).collect();
            let after = final_after_time(scores, &game.turns)?;
            time_rows(&mut last, &game.turns, &after, &self.names);
        }
        self.spare_state.set(Some(replay.state));
        Ok((moves, last))
    }

    // the rows of the end of the game, under the move that ended it: each rack
    // it counted, as GCG writes it, with its player's total before time, then
    // what time cost each player, with their final score
    fn end_rows(
        &self,
        rows: &mut Vec<String>,
        replay: &Replay,
        last: &Turn,
        final_scores: Vec<i32>,
        turns: &[Turn],
    ) -> error::Returns<()> {
        let alphabet = self.game_config.alphabet();
        for rack in replay.end_racks(&self.game_config, last)? {
            rows.push(format!(
                "end: {} {} (total {})",
                self.nickname(rack.player),
                rack.text(alphabet),
                equity::Equity::new(final_scores[rack.player]).descaled()
            ));
        }
        let after = final_after_time(final_scores, turns)?;
        time_rows(rows, turns, &after, &self.names);
        Ok(())
    }

    // whether the game is over, and how: each player's final score, named as
    // the board names them, a loss on a challenge, and points lost for time
    fn over_row(&self) -> error::Returns<()> {
        let mut out = self.out();
        if let (Some(final_scores), Some(game)) = (&self.final_scores, &self.game) {
            let time = |player: usize| {
                (game.at.checked_sub(1)).map_or(0, |at| game.turns[at].time(player))
            };
            let named = |player: usize| format!("player {} {}", player + 1, self.nickname(player));
            write!(out, "game over:")?;
            for (player, &score) in final_scores.iter().enumerate() {
                let comma = if player == 0 { "" } else { "," };
                let score = equity::Equity::new(score).descaled();
                write!(out, "{comma} {} final score {score}", named(player))?;
            }
            if let Some(player) = self.loser {
                write!(out, ", {} lost on a challenge", named(player))?;
            }
            for player in 0..final_scores.len() {
                let lost = time(player);
                if lost != 0 {
                    write!(out, ", {} {:+} for time", named(player), -lost)?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    }

    // whether a player's tiles are hidden from the person at the keyboard: the
    // computer's are, its rack and the tiles it exchanges alike
    fn tiles_hidden(&self, player: usize) -> bool {
        matches!(self.players[player], PlayerKind::Bot(_))
    }

    // whether b and l hide a player's tiles: the computer's, until the game is
    // over, at whichever of its moves is shown
    fn tiles_hidden_shown(&self, player: usize) -> bool {
        self.tiles_hidden(player) && !self.game_over
    }

    // a player's rack as show prints it: a person's as its tiles (? for a
    // blank), the computer's as an _ for each tile
    fn rack_text(&self, player: usize, rack: &[u8]) -> String {
        self.rack_shown(player, rack).to_string()
    }

    // rack_text, written where it goes
    fn rack_shown<'a>(&'a self, player: usize, rack: &'a [u8]) -> RackShown<'a> {
        RackShown {
            hidden: self.tiles_hidden_shown(player),
            alphabet: self.game_config.alphabet(),
            rack,
        }
    }

    // how a turn's exchange is listed when its tiles are not to be shown: by
    // their count, for the computer's player or for tiles no one saw; a pass,
    // or a person's exchange, is listed as the play prints it
    fn exchange_shown(&self, player: usize, turn: &Turn) -> Option<String> {
        match &turn.play {
            movegen::Play::Exchange { tiles }
                if !tiles.is_empty() && (turn.hidden || self.tiles_hidden_shown(player)) =>
            {
                Some(format!("Exch. {}", "_".repeat(tiles.len())))
            }
            _ => None,
        }
    }

    // what the computer's move is announced as: an exchange by its count, its
    // tiles as hidden as its rack; any other move as it would be typed
    fn computer_says(&self, play: &movegen::Play) -> error::Returns<String> {
        Ok(match play {
            movegen::Play::Exchange { tiles } if !tiles.is_empty() => {
                format!("play exch {}", "_".repeat(tiles.len()))
            }
            play => format!("play {}", self.play_text(play)?),
        })
    }

    fn best_moves(&mut self, n: usize) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let vocab = &self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            vocab,
            &self.klv,
        );
        self.move_generator.gen_best_within::<LEAN, _, _>(
            &movegen::GenMovesParams {
                board_snapshot,
                rack: &self.state.current_player().rack,
                max_gen: n,
                num_exchanges_by_this_player: self.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            },
            &self.memory,
        )?;
        let mut shown = std::mem::take(&mut self.shown_kept);
        let rack = &self.state.current_player().rack;
        let alphabet = self.game_config.alphabet();
        let mut out = self.out();
        let played = (self.game.as_ref())
            .and_then(|game| game.turns.get(game.at))
            .map(|turn| &turn.play);
        let mark = |ahead: bool| match (played, ahead) {
            (Some(_), true) => "~",
            (Some(_), false) => " ",
            (None, _) => "",
        };
        let mut found = false;
        let listed = (|| -> error::Returns<()> {
            // each play, its leave, and the leave's value, for the widths
            let mut rows = Vec::new();
            for valued in self.move_generator.plays() {
                self.write_shown_play(&valued.play, board_snapshot, &mut shown)?;
                let ahead = played.is_some_and(|played| same_move(&valued.play, played));
                found |= ahead;
                let kept =
                    kept_text::<ScorerOf<K>>(alphabet, &self.klv, rack, &valued.play).to_string();
                let (leave, value) = kept.rsplit_once(' ').ok_or("no leave value")?;
                let equity = valued.equity.as_f64();
                let texts = (shown.clone(), leave.to_string(), value.to_string());
                rows.push((mark(ahead), equity, texts));
            }
            let width = |of: fn(&(String, String, String)) -> &String, least: usize| {
                (rows.iter())
                    .map(|(_, _, texts)| of(texts).chars().count())
                    .fold(least, usize::max)
            };
            let play = width(|texts| &texts.0, "play".len());
            let leave = width(|texts| &texts.1, 0);
            let value = width(|texts| &texts.2, 0);
            if !rows.is_empty() {
                let mark = if played.is_some() { " " } else { "" };
                writeln!(out, "{mark}       equity  {:<play$}  leave", "play")?;
            }
            for (i, (mark, equity, texts)) in rows.iter().enumerate() {
                writeln!(
                    out,
                    "{mark}{:>3}. {equity:>8.3}  {:<play$}  keep {:<leave$}  {:>value$}",
                    i + 1,
                    texts.0,
                    texts.1,
                    texts.2,
                )?;
            }
            Ok(())
        })();
        self.shown_kept = shown;
        listed?;
        self.list_here();
        self.list_plays();
        let unlisted =
            !found && (self.game.as_ref()).is_some_and(|game| game.turns.get(game.at).is_some());
        if unlisted {
            self.played_standing()?;
        }
        Ok(())
    }

    fn played_standing(&mut self) -> error::Returns<()> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let turn = game.turns.get(game.at).ok_or("no move after")?;
        self.challenged.clone_from(&turn.play);
        let play = std::mem::replace(
            &mut self.challenged,
            movegen::Play::Exchange {
                tiles: [][..].into(),
            },
        );
        let vocab = self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &vocab,
            &self.klv,
        );
        let shown = self.shown_play(&play, board_snapshot)?;
        let standing = self.standing(&play);
        self.challenged = play;
        match standing? {
            Some(standing) => writeln!(self.out(), "~ {shown}: {standing}")?,
            None => writeln!(self.out(), "~ {shown}")?,
        }
        Ok(())
    }

    // the side to move's best moves by equity, kibitz's count of them, listed
    // as gen lists them, once its whole rack is known (rack_known) while
    // kibitz N is set: not while a file's game is read in, nor with no
    // lexicon, nor once the game is over, nor again for the position the last
    // list shown was of, unless again
    fn kibitz(&mut self, again: bool) -> error::Returns<()> {
        let Some(n) = self.kibitz else {
            return Ok(());
        };
        let off = !self.printing || self.kwg.is_none();
        let over = self.game.is_none() || self.final_scores.is_some();
        if off || over || !self.rack_known() || (!again && self.listed_here()) {
            return Ok(());
        }
        self.best_moves(n)
    }

    // whether the side to move's whole rack is known at the keyboard: dealt by
    // the shell, or typed in for a player given, full, or short of full only
    // once the bag is empty; never the computer's, which is hidden
    fn rack_known(&self) -> bool {
        let mover = self.state.turn as usize;
        let held = self.state.players[mover].rack.len();
        match self.players[mover] {
            PlayerKind::Human => true,
            PlayerKind::Given => {
                held >= self.game_config.rack_size() as usize
                    || (held > 0 && self.state.bag.is_empty())
            }
            PlayerKind::Bot(_) => false,
        }
    }

    // how a move from the side to move's rack stands, before it is played, by
    // its equity as played (compute_equity), never by finding it among the
    // moves the generator makes (which leaves out a mirror of a move, and may
    // not make every move): its rank, one more than the moves the generator
    // makes from that rack that beat it, and how far below the best it is (or
    // above, for one the generator would not make), naming the best; of how
    // many moves, only where the generator gave them all. The generator is
    // asked for its best move, then twice as many each time, until the last it
    // gives does not beat the move, or it gives fewer than asked (or for them
    // all at once, where a game's lists take as long whatever is asked). None,
    // where its equity cannot be counted
    fn standing(&mut self, play: &movegen::Play) -> error::Returns<Option<String>> {
        let Some(ranked) = self.ranked(play)? else {
            return Ok(None);
        };
        let Ranked { rank, of, gap, .. } = ranked;
        let of = of.map_or_else(String::new, |of| format!(" of {of}"));
        let best_text = ranked.best_text;
        Ok(Some(match ranked.best_is {
            std::cmp::Ordering::Equal => format!("rank 1{of} by equity, the best"),
            std::cmp::Ordering::Greater => {
                format!("rank {rank}{of} by equity, {gap:.3} below the best, {best_text}")
            }
            std::cmp::Ordering::Less => {
                let gap = -gap;
                format!("rank 1{of} by equity, {gap:.3} above the best, {best_text}")
            }
        }))
    }

    // how a move from the side to move's rack stands among the moves from it
    // (standing, which says it): none, where its equity cannot be counted
    fn ranked(&mut self, play: &movegen::Play) -> error::Returns<Option<Ranked>> {
        let held_vocab = self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &held_vocab,
            &self.klv,
        );
        let score = match play {
            movegen::Play::Place { score, .. } => *score,
            movegen::Play::Exchange { .. } => equity::Equity::ZERO,
        };
        let Ok(equity) = self.play_scorer.compute_equity(
            board_snapshot,
            &self.state,
            play,
            move_filter::LEAVE_SCALE_DENOM,
            score.raw(),
        ) else {
            return Ok(None);
        };
        let equity = equity::Equity::new(equity);
        let mut asked = match K::LISTS_AT_ONCE {
            true => usize::MAX,
            false => 1,
        };
        loop {
            self.move_generator.gen_best_within::<LEAN, _, _>(
                &movegen::GenMovesParams {
                    board_snapshot,
                    rack: &self.state.current_player().rack,
                    max_gen: asked,
                    num_exchanges_by_this_player: self.state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                },
                &self.memory,
            )?;
            let plays = self.move_generator.plays();
            let all = plays.len() < asked;
            if all || plays.last().is_none_or(|last| last.equity <= equity) {
                let best = plays.first().ok_or("no move to rank against")?;
                let rank = 1 + plays
                    .iter()
                    .take_while(|valued| valued.equity > equity)
                    .count();
                let best_text = format!(
                    "{} {}",
                    self.shown_play(&best.play, board_snapshot)?,
                    kept_text::<ScorerOf<K>>(
                        self.game_config.alphabet(),
                        &self.klv,
                        &self.state.current_player().rack,
                        &best.play
                    )
                );
                return Ok(Some(Ranked {
                    rank,
                    of: all.then_some(plays.len()),
                    gap: best.equity.as_f64() - equity.as_f64(),
                    best_is: best.equity.cmp(&equity),
                    best_text,
                    best_bingo: takes_whole_rack(&best.play, self.game_config.rack_size()),
                    equity: equity.as_f64(),
                }));
            }
            asked = asked.saturating_mul(2);
        }
    }

    // the rules, the lexicon, and the leaves played with, by address
    fn tables(&self) -> [usize; 3] {
        [
            std::sync::Arc::as_ptr(&self.game_config).addr(),
            (self.kwg.as_ref()).map_or(0, |(_, kwg, _)| std::sync::Arc::as_ptr(kwg).addr()),
            std::sync::Arc::as_ptr(&self.klv).addr(),
        ]
    }

    // the last list of moves shown is of the position shown (Listed)
    fn list_here(&mut self) {
        let (mut board, mut rack) = (self.listed.take())
            .map_or_else(Default::default, |listed| (listed.board, listed.rack));
        let state = &self.state;
        let mover = state.current_player();
        board.clear();
        board.extend_from_slice(&state.board_tiles);
        rack.clear();
        rack.extend_from_slice(&mover.rack);
        self.listed = Some(Listed {
            tables: self.tables(),
            board,
            turn: state.turn,
            rack,
            bag: state.bag.len(),
            exchanges: mover.num_exchanges,
        });
    }

    // play N: the move numbered N on the last list of moves shown, while the
    // position shown is the one it was of, run as play typed with its
    // coordinate and word (and logged so), said first; a sim's candidate is
    // then taken back, if it was, or given the bonus its score holds beyond
    // the board's
    fn play_listed(&mut self, n: usize) -> error::Returns<()> {
        let (play, withdrawn, bonus) = self.listed_move(n)?;
        // what withdraw would refuse once the move is played, refused before
        if withdrawn && let movegen::Play::Exchange { tiles } = &play {
            if tiles.is_empty() {
                return Err(format!("move {n}: a pass has nothing to withdraw").into());
            }
            if !self.game.as_ref().is_some_and(|game| game.nonstandard) {
                let only = "only a move that placed tiles is withdrawn";
                return Err(format!("move {n}: {only} {NONSTANDARD}").into());
            }
        }
        self.run_as_played(&play, |session, line| {
            writeln!(
                session.out(),
                "{n}: {}",
                session.shown_text(line.to_string())
            )?;
            Ok(())
        })?;
        if withdrawn {
            self.run_line("withdraw")
        } else if bonus != 0 {
            self.run_line(&format!("bonus {bonus}"))
        } else {
            Ok(())
        }
    }

    // move n of the last list of this position's moves shown: the move,
    // whether it was taken back, and the bonus its score holds over the
    // board's
    fn listed_move(&mut self, n: usize) -> error::Returns<(movegen::Play, bool, i32)> {
        if !self.listed_here() {
            return Err("no list of this position's moves shown: gen lists them".into());
        }
        let count = self.listed_moves.len();
        let (play, withdrawn) = (n.checked_sub(1))
            .and_then(|at| self.listed_moves.get(at))
            .cloned()
            .ok_or_else(|| format!("moves 1 to {count} are listed"))?;
        let bonus = match &play {
            movegen::Play::Place { score, .. } if !withdrawn => {
                let board = self.play_scorer.compute_score(
                    &movegen::BoardSnapshot::new(
                        &self.state.board_tiles,
                        &self.game_config,
                        &self.walk_vocab()?,
                        &self.klv,
                    ),
                    &play,
                );
                (score.raw() - board) / equity::SCALE
            }
            _ => 0,
        };
        Ok((play, withdrawn, bonus))
    }

    // a command's moves named by their numbers in the last list shown, written
    // out as the command takes them (sim add N, endgame N, endgame --only N,
    // N, and the rest) into out: false, out untouched, for a command that
    // names none
    fn numbers_written_out(
        &mut self,
        words: &[String],
        runs: &[commands::MoveRun],
        out: &mut LineWords,
    ) -> error::Returns<bool> {
        use std::fmt::Write as _;
        // a word of a run: the flag its move is joined to by =, if any, and
        // the move's text
        let split = |word: &str| -> (Option<usize>, usize) {
            match word.split_once('=') {
                Some((flag, _)) if word.starts_with("--") => (Some(flag.len()), flag.len() + 1),
                _ => (None, 0),
            }
        };
        // a run is written out only if each of its words names a move
        let names = |word: &str| {
            word[split(word).1..]
                .trim_end_matches(',')
                .parse::<usize>()
                .is_ok()
        };
        let length = words.len();
        let written = |&(start, end, _): &commands::MoveRun| {
            let (start, end) = (start.min(length), end.min(length));
            start < end && (words[start..end].iter()).all(|word| names(word) || word == ",")
        };
        if !runs.iter().any(written) {
            return Ok(false);
        }
        out.clear();
        let mut done = 0;
        let mut text = std::mem::take(&mut self.play_text);
        for &(start, end, held) in runs.iter().filter(|run| written(run)) {
            let (start, end) = (start.min(length), end.min(length));
            for word in &words[done..start] {
                out.push(word);
            }
            for word in &words[start..end] {
                let (flag, from) = split(word);
                let Ok(n) = word[from..].trim_end_matches(',').parse::<usize>() else {
                    out.push(&word[from..]);
                    continue;
                };
                // a move joined to its flag is written spaced from it
                if let Some(flag) = flag {
                    out.push(&word[..flag]);
                }
                let (play, withdrawn, bonus) = self.listed_move(n)?;
                text.clear();
                self.write_play_text(&play, &mut text)?;
                for part in text.split_whitespace() {
                    out.push(part);
                }
                if held && withdrawn {
                    out.push("--withdraw");
                } else if held && bonus != 0 {
                    out.push("--bonus");
                    write!(out.next_word(), "{bonus}")?;
                }
                if word.ends_with(',') {
                    out.push(",");
                }
            }
            done = end;
        }
        self.play_text = text;
        for word in &words[done..] {
            out.push(word);
        }
        Ok(true)
    }

    // the moves the generator made last, as the last list of moves shown's
    fn list_plays(&mut self) {
        self.listed_moves.clear();
        let listed = self.move_generator.plays().iter();
        (self.listed_moves).extend(listed.map(|valued| (valued.play.clone(), false)));
    }

    // whether the last list of moves shown is of the position shown
    fn listed_here(&self) -> bool {
        let state = &self.state;
        let mover = state.current_player();
        self.listed.as_ref().is_some_and(|listed| {
            listed.tables == self.tables()
                && listed.board[..] == state.board_tiles[..]
                && listed.turn == state.turn
                && listed.rack == mover.rack
                && listed.bag == state.bag.len()
                && listed.exchanges == mover.num_exchanges
        })
    }

    // the side to move's N best moves by equity, each with the opponent's best
    // reply over every rack they could hold (or as many drawn as a sim has
    // iterations, where a game infers by rack), weighed by the leaves kept
    // they hold (none: every rack as it is dealt): its mean, its spread, its
    // chance to play a whole rack, and the move's equity less the mean
    fn best_replies(&mut self, n: usize, kept: &infer::PackedLeaves) -> error::Returns<()> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        let vocab = &self.vocab()?;
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            vocab,
            &self.klv,
        );
        let rack = &self.state.current_player().rack;
        self.move_generator.gen_best_within::<LEAN, _, _>(
            &movegen::GenMovesParams {
                board_snapshot,
                rack,
                max_gen: n,
                num_exchanges_by_this_player: self.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            },
            &self.memory,
        )?;
        let mut out = self.out();
        let (flipped, dim) = (self.flipped(), self.game_config.board_layout().dim());
        let seed = self.position_seed();
        let tables = infer_tables_for::<K::Moves>(
            &mut self.infer_tables,
            &self.game_config,
            &self.klv,
            &self.memory,
        )?;
        let mut shown = std::mem::take(&mut self.shown_kept);
        let listed = (|| -> error::Returns<()> {
            use std::fmt::Write as _;
            for (i, valued) in self.move_generator.plays().iter().enumerate() {
                let equity = valued.equity.as_f64();
                shown.clear();
                write!(shown, "{}", valued.play.fmt(board_snapshot)?)?;
                shown = coordinates::shown_text(
                    coordinates::written(std::mem::take(&mut shown)),
                    flipped,
                    dim,
                );
                match infer::reply_over(
                    tables,
                    &mut self.infer_generator,
                    board_snapshot,
                    rack,
                    kept,
                    &valued.play,
                    (
                        self.threads,
                        move_picker::DEFAULT_NUM_SIM_ITERS,
                        &mut seed.rng(),
                    ),
                )? {
                    Some((reply, drawn)) => writeln!(
                        out,
                        "{:>3}. {:>8.3} {:<24} reply {:>7.2} sd {:>6.2} bingo {:>5.1}% net {:>+8.2}{}",
                        i + 1,
                        equity,
                        shown,
                        reply.mean,
                        reply.variance.sqrt(),
                        100.0 * reply.bingo,
                        equity - reply.mean,
                        drawn.map_or_else(String::new, |racks| format!(", {racks} racks drawn")),
                    )?,
                    None => writeln!(
                        out,
                        "{:>3}. {:>8.3} {:<24} no bag to reply from",
                        i + 1,
                        equity,
                        shown,
                    )?,
                }
            }
            Ok(())
        })();
        self.shown_kept = shown;
        listed?;
        self.list_here();
        self.list_plays();
        Ok(())
    }

    // the bot given (as bot or player N bot takes it), its settings checked as
    // the leave program checks a player's, and its files read
    fn checked_bot(&self, bot: &move_picker::BotArgs) -> error::Returns<Bot> {
        let bot = bot.clone();
        if bot.solves() {
            self.game_config.supports(game_config::Op::Endgame)?;
        }
        bot.deft_window()?;
        bot.preempty_mode()?;
        bot.turn_time()?;
        bot.check_simmer_settings()?;
        let files = std::sync::Arc::new(bot_files(&bot)?);
        Ok(Bot { args: bot, files })
    }

    // the move a bot would make for the side to move, picked by the picker its
    // settings make (BotArgs::move_picker, as the leave program makes a
    // player's): a sim draws the opponent's rack from what each of their moves
    // says they kept, each read on from the one before (sim_leaves), seeded by
    // the position shown (position_seed), on the session's sim memory and
    // threads, and the tilt is drawn from that seed too. Once the bag is
    // empty, a bot that solves plays the solved endgame's move, and one
    // handing over to another picker picks as that one does
    fn bot_move_within(
        &mut self,
        bot: &move_picker::BotArgs,
        (win_pct_table, positional): &BotFiles,
    ) -> error::Returns<movegen::Play> {
        if self.game.is_none() {
            return Err("no game: new first".into());
        }
        if self.final_scores.is_some() {
            return Err("the game is over".into());
        }
        // with the bag empty, both racks are known (a given player's rack is
        // all the unseen tiles, once they fit in it); a bot with an end picker
        // (--endgame solve) solves, reading no kept leaves, so none are
        // inferred for it, while a simmer without one sims, inferring them
        // first (sim_leaves)
        let bag_empty = self.endgame_bag_empty();
        // the solve as the endgame command's: Ctrl+C (or kill for a job) stops
        // it, its best move so far played, and the bot's time, if it has one,
        // bounds it; stopped before it found one, the bot's picker picks. A
        // bot job stopped by pause waits, then its solve goes on where it
        // stopped; let go, it ends
        let job = self.job_number.is_some();
        let (hold, dropped) = (self.pause.clone(), self.dropped.clone());
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let mut solved = None;
        if bag_empty && bot.solves() {
            let endgame_state = self.endgame_state();
            // the bot's time, less what its solves so far took (none of it
            // while the job waited)
            let (turn_time, mut spent) = (bot.turn_time()?, std::time::Duration::ZERO);
            let mut renew = true;
            loop {
                let limits = endgame::Limits {
                    time: turn_time.map(|time| time.saturating_sub(spent)),
                    states: None,
                    memory: self.memory.clone(),
                    clock: None,
                    stop: Some(self.pause.clone()),
                };
                let began = std::time::Instant::now();
                let play = if endgame_state.players.len() == 2 {
                    self.solved_move::<true>(&endgame_state, &limits, renew)
                } else {
                    self.solved_move::<false>(&endgame_state, &limits, renew)
                }?;
                spent += began.elapsed();
                if !job || !hold.load(seq_cst) {
                    solved = play;
                    break;
                }
                if held(&hold, &dropped) {
                    return Err("let go".into());
                }
                renew = false;
            }
        }
        if let Some(play) = solved {
            return Ok(play);
        }
        let positional = positional.as_ref().map(move_picker::PositionalTerm::copied);
        let mut end: Option<move_picker::MovePicker<kwg::Node24, kwg::Node24, K::Moves, LEAN>> =
            bot.end_picker()?;
        let sims = bot.simmer() && !(bag_empty && end.is_some());
        // inference has half the turn's time, and the sim what is left
        let began = std::time::Instant::now();
        self.infer_until = bot.turn_time()?.map(|time| began + time / 2);
        let leaves = if sims {
            self.sim_leaves()
        } else {
            Ok((Vec::new(), Vec::new()))
        };
        let timed = self.infer_until.take().is_some();
        let (kept, packed) = leaves?;
        let mut rest = None;
        if timed && let Some(time) = bot.time_ms {
            let spent = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
            let left = std::num::NonZeroU64::new(time.get().saturating_sub(spent));
            let mut bot = bot.clone();
            bot.time_ms = Some(left.unwrap_or(std::num::NonZeroU64::MIN));
            rest = Some(bot);
        }
        let bot = rest.as_ref().unwrap_or(bot);
        let klv = std::sync::Arc::clone(&self.klv);
        // the full racks' values a dynamic picker or a rollout pool reads
        let dynamic = if bot.dynamic() || bot.rollout_pool {
            Some(bot_leaves_for(
                &mut self.bot_leaves,
                &self.game_config,
                &klv,
                self.threads,
            )?)
        } else {
            None
        };
        let held_vocab = self.vocab()?;
        let mut picker = bot.move_picker(
            &self.game_config,
            &held_vocab,
            &klv,
            move_picker::BotTables {
                dynamic_leaves: dynamic.as_deref().map(|(lat, add, full_v)| {
                    klv::DynamicLeavesRef {
                        lat,
                        add,
                        full_v: full_v.as_slice(),
                        min_keep: 0,
                        take_kept: false,
                    }
                }),
                win_pct_table: win_pct_table.as_ref(),
                positional,
                sim_threads: self.threads,
                quiet: true, // the shell prints its own lines
                memory: self.sim_memory.clone(),
                infer_leaves: None,
            },
        )?;
        let driver = match &mut end {
            Some(end) if bag_empty => end,
            _ => &mut picker,
        };
        let mut rng = self.position_seed().rng();
        let mut gen_moves = bot.gen_moves(&self.game_config, self.kwg()?);
        gen_moves.tilt_by_rng(&mut rng);
        let state = if sims {
            std::borrow::Cow::Owned(self.filled_state())
        } else {
            std::borrow::Cow::Borrowed(&self.state)
        };
        if let move_picker::MovePicker::Simmer(simmer) = &mut *driver {
            simmer.reseed_by(&self.position_seed());
            if bot.rollout_pool
                && let Some((lat, add, full_v)) = dynamic.as_deref()
            {
                // the leaves its rollouts value, from the tiles unseen at its
                // decision, as the leave program's compare does
                let mut pool = Vec::new();
                (self.game_config)
                    .tiles_off_board_of::<ScorerOf<K>>(&self.state.board_tiles, &mut pool)?;
                (self.game_config).take_rack(&mut pool, &self.state.current_player().rack)?;
                simmer.set_rollout_klv(std::sync::Arc::new(census::rollout_pool_klv(
                    lat, add, full_v, &klv, &pool,
                )?));
            }
        }
        let board_snapshot = &movegen::BoardSnapshot::new(
            &self.state.board_tiles,
            &self.game_config,
            &held_vocab,
            &klv,
        );
        let rack = &self.state.current_player().rack;
        let t0 = std::time::Instant::now();
        let (quiet, iterations) = (self.quiet, bot.iters);
        // a bot job says its progress through the printer, and how far it has
        // got for ps; stopped by pause, it waits at the next look, the time it
        // waited (paused) counted by no clock
        let printer = self.printer.clone().filter(|_| job);
        let how_far = self.how_far.clone();
        let mut paused = std::time::Duration::ZERO;
        // the candidates in play over each block run: those the sim began
        // with, counted once it has run, over the first
        let (mut done, mut in_play, mut rollouts, mut first, mut ticked) = (0, None, 0, 0, 0);
        let mut look = |now: u64, left: usize| -> error::Returns<std::time::Duration> {
            match in_play {
                None => first = now - done,
                Some(in_play) => rollouts += (now - done) as usize * in_play,
            }
            (done, in_play) = (now, Some(left));
            let secs = (t0.elapsed() - paused).as_secs();
            let noun = text::plural(&iterations, "iteration", "iterations");
            if job {
                use std::fmt::Write as _;
                let mut how_far = how_far.lock().map_err(|_| "a job failed")?;
                how_far.clear();
                write!(how_far, "{done} of {iterations} {noun}, {left} left in")?;
            }
            if !quiet && secs > ticked {
                ticked = secs;
                let line = format_args!("sim: {done} of {iterations} {noun}, {left} left in");
                match &printer {
                    Some(printer) => print_on(printer, format!("{line}, {secs} s\n"))?,
                    None => writeln!(std::io::stderr(), "{line}, {secs} s")?,
                }
            }
            if !job || !hold.load(seq_cst) {
                return Ok(std::time::Duration::ZERO);
            }
            let waited = std::time::Instant::now();
            if held(&hold, &dropped) {
                return Err("let go".into());
            }
            let waited = waited.elapsed();
            paused += waited;
            Ok(waited)
        };
        let preempty = bot.preempty_mode()?;
        self.move_generator.begin_within(self.memory.clone());
        let picked = driver.pick_a_move_with_preempty(
            &mut gen_moves,
            &mut self.move_generator,
            board_snapshot,
            &state,
            rack,
            (
                move_picker::Opponents::Given(&kept, &packed, &mut look),
                &preempty,
            ),
        );
        let refused = self.move_generator.out_of_memory();
        self.move_generator.begin_within(None);
        if refused {
            return Err(endgame::Refused.into());
        }
        picked?;
        if let move_picker::MovePicker::Simmer(simmer) = &*driver {
            let num_candidates = simmer.num_begun();
            rollouts += first as usize * num_candidates;
            writeln!(
                self.out(),
                "sim: {num_candidates} {}, {done} {}, {rollouts} {}, {} left in, {:.0} ms",
                text::plural(&num_candidates, "candidate", "candidates"),
                text::plural(&done, "iteration", "iterations"),
                text::plural(&rollouts, "rollout", "rollouts"),
                simmer.active_stream_ids().count(),
                (t0.elapsed() - paused).as_secs_f64() * 1000.0,
            )?;
        }
        let best = (self.move_generator.plays().first()).ok_or("no move to play")?;
        Ok(best.play.clone())
    }

    // the milliseconds a bot may think about its move: the player to move's
    // clock's deadline shared by the tiles not yet played (the bag and the
    // racks, at least one); none with no clock or no change ahead
    fn bot_budget(&self) -> Option<i64> {
        let clock = self.clock.as_ref()?;
        let turn = self.state.turn as usize;
        let deadline = clock.deadline(turn, std::time::Instant::now()).ok()??;
        let racks = (self.state.players.iter()).map(|player| player.rack.len());
        let unplayed = self.state.bag.len() + racks.sum::<usize>();
        Some(deadline / i64::try_from(unplayed.max(1)).ok()?)
    }

    // a bot's move, within its budget from the clock, if there is one: the
    // bot's own time budget (--time-ms) or that, the smaller; with none left,
    // the hasty picker's move at once; a picker that neither sims nor solves
    // is as it was
    fn bot_move(
        &mut self,
        bot: &move_picker::BotArgs,
        files: &BotFiles,
    ) -> error::Returns<movegen::Play> {
        let searches = bot.simmer() || bot.solves();
        let Some(budget) = self.bot_budget().filter(|_| searches) else {
            return self.bot_move_within(bot, files);
        };
        let Some(budget) = u64::try_from(budget)
            .ok()
            .and_then(std::num::NonZeroU64::new)
        else {
            writeln!(
                self.out(),
                "player {}: no time before the clock changes, playing the quick move",
                self.state.turn as usize + 1
            )?;
            return self.bot_move_within(&move_picker::BotArgs::hasty(), &(None, None));
        };
        let mut limited = bot.clone();
        limited.time_ms = Some(bot.time_ms.map_or(budget, |own| own.min(budget)));
        self.bot_move_within(&limited, files)
    }

    // the position shown with each other player's rack topped up from the bag
    // to full (never past full; a rack given holds only what is known), and
    // the side to move's too where its player is given: a sim draws the
    // opponent's rack again each iteration, as many tiles as it finds there,
    // and the tiles a given mover is not known to hold (sim_leaves)
    fn filled_state(&self) -> game_state::GameState {
        let mut state = self.state.clone();
        let to_move = state.turn as usize;
        for player in 0..self.players.len() {
            if player != to_move || self.racks_given[player] {
                top_up(&self.game_config, &mut state, player);
            }
        }
        state
    }

    // the position shown, for an endgame: if only one rack is given, it is
    // topped up from the bag to full (never past full), so that once the bag's
    // tiles fit it, all the unseen tiles are theirs; with both racks given,
    // whose the bag's tiles are is not known, and they stay in the bag
    fn endgame_state(&self) -> game_state::GameState {
        let mut state = self.state.clone();
        let given = &self.racks_given;
        let mut players = (0..given.len()).filter(|&player| given[player]);
        if let (Some(player), None) = (players.next(), players.next()) {
            top_up(&self.game_config, &mut state, player);
        }
        state
    }

    // whether endgame_state's bag is empty, read without making it: the one
    // rack given, if only one is, takes as many of the bag's tiles as it has
    // room for
    fn endgame_bag_empty(&self) -> bool {
        let given = &self.racks_given;
        let mut players = (0..given.len()).filter(|&player| given[player]);
        let room = match (players.next(), players.next()) {
            (Some(player), None) => (self.game_config.rack_size() as usize)
                .saturating_sub(self.state.players[player].rack.len()),
            _ => 0,
        };
        self.state.bag.len() <= room
    }

    // the side to move's rack as a pre-endgame from state (endgame_state's)
    // takes it, with how many of the tiles it cannot see are off the other's
    // rack, and how many of those are its own: a rack given short of a full
    // one, while tiles are left in the bag once it is full, is what is known
    // of it and the rest of a full rack that no one knows, dealt from the
    // unseen tiles; any other rack is as state has it
    fn pre_endgame_rack(&self, state: &game_state::GameState) -> (Vec<u8>, usize, usize) {
        let mover = state.turn as usize;
        let (known, held) = (&self.state.players[mover].rack, &state.players[mover].rack);
        // the bag with the tiles state topped the rack up with back in it
        let bag = state.bag.len() + held.len() - known.len();
        let unknown = (self.game_config.rack_size() as usize).saturating_sub(known.len());
        if self.racks_given[mover] && unknown > 0 && unknown < bag {
            return (known.clone(), bag, unknown);
        }
        (held.clone(), state.bag.len(), 0)
    }

    // what an endgame command solves (EndgameOf)
    fn endgame_of(&self) -> EndgameOf {
        let state = &self.state;
        let sorted = |tiles: &[u8]| {
            let mut tiles = tiles.to_vec();
            tiles.sort_unstable();
            tiles
        };
        let lexicon = self
            .kwg
            .as_ref()
            .map(|(_, kwg, _)| std::sync::Arc::as_ptr(kwg));
        EndgameOf {
            tables: [
                std::sync::Arc::as_ptr(&self.game_config).addr(),
                lexicon.map_or(0, |kwg| kwg.addr()),
            ],
            board: state.board_tiles.to_vec(),
            racks: (state.players.iter())
                .map(|player| sorted(&player.rack))
                .collect(),
            bag: sorted(state.bag.as_slice()),
            scores: (state.players.iter())
                .map(|player| player.score.raw())
                .collect(),
            turn: state.turn,
            scoreless: [state.pass_turns, state.zero_turns],
            exchanges: (state.players.iter())
                .map(|player| player.num_exchanges)
                .collect(),
            given: self.racks_given.clone(),
        }
    }

    // a sim's seed for the position shown: of the seed of the game seed's
    // positions stream (Stream), the stream of how many moves the board shows,
    // so a sim of the same position repeats (the simmer scrambles its seed for
    // each iteration)
    fn position_seed(&self) -> GameSeed {
        self.game.as_ref().map_or(GameSeed::Short(0), |game| {
            let positions = stream_seed(&game.seed, Stream::Positions as u64);
            stream_seed(&positions, game.at as u64)
        })
    }

    // the leaves the opponent's moves say they kept, each with its weight, for
    // a sim to draw their rack from: each move of the last mover's inferred in
    // turn from what the one before carried; none before the first move; after
    // an exchange, the whole racks its mover may hold now
    fn kept_leaves(&mut self) -> error::Returns<Vec<(Vec<u8>, f64)>> {
        let mut leaves = infer::PackedLeaves::new();
        self.kept_leaves_into(&mut leaves)?;
        Ok((0..leaves.len())
            .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
            .collect())
    }

    // as kept_leaves, packed into leaves
    fn kept_leaves_into(&mut self, leaves: &mut infer::PackedLeaves) -> error::Returns<()> {
        // by rack, an inference may take minutes: only infer makes one; and
        // the last move of a player alone was its own, no opponent's
        if K::Moves::infers_by_rack() || self.players.len() == 1 {
            leaves.clear();
            return Ok(());
        }
        let Some((_, carried)) = self.infer_last_into(leaves)? else {
            leaves.clear();
            return Ok(());
        };
        // after an exchange, the whole racks its mover may hold now in place
        // of the keeps (the draw came before the tiles thrown back went in),
        // so that what deals from them deals no tile thrown back
        let tables = infer_tables_for::<K::Moves>(
            &mut self.infer_tables,
            &self.game_config,
            &self.klv,
            &self.memory,
        )?;
        infer::exchange_racks_into(tables, &carried, leaves)?;
        Ok(())
    }

    // as kept_leaves, packed for a sim, not listed: after an exchange, the
    // racks its mover may hold now are drawn in place from what the inference
    // carried, never listed
    fn packed_kept(&mut self) -> error::Returns<Vec<simmer::KeptLeaves>> {
        // as kept_leaves_into
        if K::Moves::infers_by_rack() || self.players.len() == 1 {
            return Ok(Vec::new());
        }
        let mut leaves = infer::PackedLeaves::new();
        let Some((mover, carried)) = self.infer_last_into(&mut leaves)? else {
            return Ok(Vec::new());
        };
        let tables = infer_tables_for::<K::Moves>(
            &mut self.infer_tables,
            &self.game_config,
            &self.klv,
            &self.memory,
        )?;
        let racks = infer::ExchangeRacks::of(tables, &carried);
        let racks = self.faced_packed(&mut leaves, racks)?;
        Ok(vec![simmer::KeptLeaves {
            player: mover as u8,
            leaves: std::sync::Arc::new(leaves),
            racks: racks.map(std::sync::Arc::new),
        }])
    }

    // the tiles the side to move does not see, a count a letter, into the
    // scratch's unseen: those off the board less its rack
    fn unseen_by_side_to_move(&mut self) -> error::Returns<()> {
        let unseen = &mut self.infer_scratch.unseen;
        (self.game_config).tiles_off_board_of::<ScorerOf<K>>(&self.state.board_tiles, unseen)?;
        (self.game_config).take_rack(unseen, &self.state.current_player().rack)?;
        Ok(())
    }

    // of the leaves listed, under the public view (which weighed the side to
    // move's rack as unseen), only those among the tiles it does not see
    fn faced_listed(&mut self, leaves: &mut Vec<(Vec<u8>, f64)>) -> error::Returns<()> {
        if self.public_view {
            self.unseen_by_side_to_move()?;
            let inference::InferScratch {
                tiles: left,
                unseen,
                ..
            } = &mut self.infer_scratch;
            leaves.retain(|(leave, _)| among_unseen(leave, unseen, left));
        }
        Ok(())
    }

    // as faced_listed, for leaves packed and the racks after an exchange: of
    // those, the racks among the tiles it does not see weigh as they did, the
    // rest 0
    fn faced_packed(
        &mut self,
        leaves: &mut infer::PackedLeaves,
        racks: Option<infer::ExchangeRacks>,
    ) -> error::Returns<Option<infer::ExchangeRacks>> {
        if !self.public_view {
            return Ok(racks);
        }
        self.unseen_by_side_to_move()?;
        let inference::InferScratch {
            spare,
            tiles: left,
            unseen,
            ..
        } = &mut self.infer_scratch;
        spare.clear();
        for i in 0..leaves.len() {
            if among_unseen(leaves.leave(i), unseen, left) {
                spare.push(leaves.leave(i), leaves.weight(i))?;
            }
        }
        std::mem::swap(leaves, spare);
        let Some(racks) = racks else {
            return Ok(None);
        };
        let mut weights = Vec::new();
        weights.try_reserve_exact(racks.weights().len())?;
        weights.extend_from_slice(racks.weights());
        racks.each_rack(|i, counts, _| {
            if !counts
                .iter()
                .zip(unseen.iter())
                .all(|(have, can)| have <= can)
            {
                weights[i] = 0.0;
            }
        });
        Ok(Some(infer::ExchangeRacks::from_weights(
            unseen,
            racks.rack_size(),
            weights,
        )?))
    }

    // the leaves a sim deals the player after the mover: packed_kept's, but
    // for a player whose rack is given (what is known of it), the last mover's
    // keeps that hold what is known, listed, or what is known alone when none
    // does, so that it is dealt on every iteration; and packed with them, for
    // a given mover short of a full rack while the bag holds tiles, what it is
    // known to hold, so that the rest of its rack is dealt on every iteration
    fn sim_leaves(&mut self) -> error::Returns<SimLeaves> {
        let mover = self.state.turn as usize;
        let rack = &self.state.players[mover].rack;
        let short = rack.len() < self.game_config.rack_size() as usize;
        let mover_kept = (self.racks_given[mover] && short && !self.state.bag.is_empty())
            .then(|| simmer::KeptLeaves::listed(mover as u8, &[(rack.clone(), 1.0)]));
        let next = (mover + 1) % self.players.len();
        let known = self.state.players[next].rack.clone();
        if next == mover || !self.racks_given[next] || known.is_empty() {
            let mut packed = self.packed_kept()?;
            packed.extend(mover_kept);
            return Ok((Vec::new(), packed));
        }
        let mut held = Vec::new();
        if self
            .moves_shown
            .last()
            .is_some_and(|last| last.player == next)
        {
            let mut leaves = std::mem::take(&mut self.kept_scratch);
            let kept = (self.kept_leaves_into(&mut leaves))
                .and_then(|()| self.faced_packed(&mut leaves, None).map(|_| ()));
            let mut left = Vec::new();
            for i in 0..leaves.len() {
                let (leave, weight) = (leaves.leave(i), leaves.weight(i));
                if weight > 0.0 && opponent::holds_known(leave, &known, &mut left) {
                    held.push((leave.to_vec(), weight));
                }
            }
            self.kept_scratch = leaves;
            kept?;
        }
        if held.is_empty() {
            held.push((known, 1.0));
        }
        Ok((held, mover_kept.into_iter().collect()))
    }

    // into leaves, the keeps of the last mover's last move, each of its moves
    // inferred in turn from what the one before carried; that mover's number
    // and what its last move carried, or none before the first move. A move
    // taken back is inferred as the play it placed, and carries nothing to the
    // next; the last move taken back, each leave holds its tiles as well, back
    // on the rack
    fn infer_last_into(
        &mut self,
        leaves: &mut infer::PackedLeaves,
    ) -> error::Returns<Option<(usize, infer::Carried)>> {
        let Some(last) = self.moves_shown.last() else {
            return Ok(None);
        };
        let (mover, last_at) = (last.player, self.moves_shown.len() - 1);
        let watcher_player = self.state.turn as usize;
        let walk = &self.walk_vocab()?;
        let now = self.tables();
        // the move taken back at a place of the moves shown, if it was
        let turns = self.game.as_ref().map_or(&[][..], |game| &game.turns[..]);
        let withdrawn = |at: usize| turns.get(at).filter(|turn| turn.withdrawn());
        // the tiles the watcher has put back in the bag since the mover's last
        // move, and whether they are known (an exchange no one saw is not)
        let mut put_back = Vec::new();
        let mut known = true;
        let mut steps = Vec::new();
        for (at, shown) in self.moves_shown.iter().enumerate() {
            if shown.player != mover {
                if let movegen::Play::Exchange { tiles } = &shown.play
                    && !self.public_view
                {
                    known &= !shown.hidden;
                    put_back.extend_from_slice(tiles);
                }
                continue;
            }
            // by rack, an inference reads nothing carried
            if K::Moves::infers_by_rack() && at != last_at {
                put_back.clear();
                known = true;
                continue;
            }
            let watcher: &[u8] = if self.public_view {
                &[]
            } else if at == last_at {
                &self.state.current_player().rack
            } else {
                &shown.racks[watcher_player]
            };
            steps.push(InferStep {
                board: shown.board_before[..].into(),
                play: std::borrow::Cow::Borrowed(
                    withdrawn(at).map_or(&shown.play, |turn| &turn.play),
                ),
                withdrawn: withdrawn(at).is_some(),
                watcher: watcher.into(),
                put_back: std::mem::take(&mut put_back),
                known: std::mem::replace(&mut known, true),
            });
        }
        // what was inferred of these moves, or of the first of them
        if self.inferred_steps.len() <= mover {
            self.inferred_steps.resize_with(mover + 1, || None);
        }
        let was = self.inferred_steps[mover].take().filter(|was| {
            was.tables == now
                && was.fuzz == self.infer_fuzz
                && was.weigh_passes == self.weigh_passes
                && steps.starts_with(&was.steps)
                && (was.leaves.is_some() || was.steps.len() < steps.len())
        });
        let mut made = was.unwrap_or_else(|| InferredSteps {
            tables: now,
            fuzz: self.infer_fuzz,
            weigh_passes: self.weigh_passes,
            steps: Vec::new(),
            leaves: None,
            carried: infer::Carried::default(),
        });
        let mut left = (made.leaves.take()).unwrap_or_default();
        let tables = infer_tables_for::<K::Moves>(
            &mut self.infer_tables,
            &self.game_config,
            &self.klv,
            &self.memory,
        )?;
        let mut next = infer::Carried::default();
        let until = self.infer_until;
        for step in steps.drain(made.steps.len()..) {
            let held = || {
                if step.known {
                    infer::Held::Kept(&made.carried, &step.put_back)
                } else {
                    infer::Held::Any
                }
            };
            let (fuzz, threads, weigh_passes) = (self.infer_fuzz, self.threads, self.weigh_passes);
            let options = || infer::InferOptions {
                fuzz,
                threads,
                weigh_passes,
            };
            let snapshot =
                movegen::BoardSnapshot::new(&step.board, &self.game_config, walk, &self.klv);
            if let Some(until) = until {
                // in steps, given up once the share done says it will not be
                // done by then
                let began = std::time::Instant::now();
                let look = until.saturating_duration_since(began) / 8;
                let mut partway = infer::Partway::begin();
                loop {
                    let next_look = std::time::Instant::now() + look;
                    let pause = move || std::time::Instant::now() >= next_look;
                    if infer::kept_leaves_carried_in_steps(
                        tables,
                        &mut self.infer_generator,
                        &snapshot,
                        &step.watcher,
                        (&step.play, held()),
                        (options(), &mut partway, &pause),
                        (&mut left, Some(&mut next)),
                    )? {
                        break;
                    }
                    let (done, all) = (partway.racks(), partway.all_racks());
                    let late = std::time::Instant::now() >= until
                        || (done > 0
                            && began.elapsed().mul_f64(all as f64 / done as f64)
                                > until.saturating_duration_since(began));
                    if late {
                        self.inferred_steps[mover] = Some(made);
                        leaves.clear();
                        return Ok(None);
                    }
                }
            } else {
                infer::kept_leaves_carried_into(
                    tables,
                    &mut self.infer_generator,
                    &snapshot,
                    &step.watcher,
                    (&step.play, held()),
                    options(),
                    (&mut left, Some(&mut next)),
                )?;
            }
            if step.withdrawn {
                next.clear();
            }
            std::mem::swap(&mut made.carried, &mut next);
            made.steps.push(InferStep {
                board: step.board.into_owned().into(),
                play: std::borrow::Cow::Owned(step.play.into_owned()),
                watcher: step.watcher.into_owned().into(),
                ..step
            });
        }
        leaves.clone_from(&left);
        for other in self.inferred_steps.iter_mut().flatten() {
            other.leaves = None;
        }
        made.leaves = Some(left);
        let carried = made.carried.clone();
        self.inferred_steps[mover] = Some(made);
        if let Some(turn) = withdrawn(last_at) {
            let scratch = &mut self.infer_scratch;
            inferred::placed_tiles_of::<ScorerOf<K>>(&turn.play, &mut scratch.placed);
            let held = (&mut scratch.spare, &mut scratch.tiles);
            crate::inferred::with_placed_back(leaves, &scratch.placed, held)?;
            std::mem::swap(leaves, &mut scratch.spare);
        }
        Ok(Some((mover, carried)))
    }

    // whether what a run found is said: unless a stop that says nothing
    // stopped it
    pub(super) fn said_on_stop(&self) -> bool {
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        !(self.pause.load(seq_cst) && self.hush.load(seq_cst))
    }

    // a move as the sim takes one: as play reads it (a word alone, or with its
    // score, where it goes), its words standing whether or not the lexicon
    // holds them (as a phony no one challenged would); a placement's bonus
    // adds that many points to its score (a challenge's, or a misscoring's),
    // and withdrawn takes it back off the board as challenged off, scoring
    // nothing. The wasm's sims take the same
    pub(super) fn read_sim_play(
        &mut self,
        play: &[String],
        bonus: Option<i32>,
        withdrawn: bool,
    ) -> error::Returns<(movegen::Play, bool)> {
        const USAGE: &str = "sim add MOVE, then --withdraw, or --bonus POINTS for a placement";
        let placed = self.placed_by_word(play)?;
        let mut play = self.read_play(&placed)?;
        match (&mut play, bonus, withdrawn) {
            (_, None, false) => {}
            (movegen::Play::Place { score, .. }, Some(points), false) => {
                *score = equity::Equity::new(
                    points
                        .checked_mul(equity::SCALE)
                        .and_then(|bonus| score.raw().checked_add(bonus))
                        .ok_or("too many points")?,
                );
            }
            (movegen::Play::Place { score, .. }, None, true) => *score = equity::Equity::ZERO,
            // a pass or an exchange taken back: nothing moves, nothing scores
            (movegen::Play::Exchange { .. }, None, true) => {}
            _ => return Err(USAGE.into()),
        }
        Ok((play, withdrawn))
    }

    // run one command as if read from a file: no bot moves after it
    fn run_line(&mut self, line: &str) -> error::Returns<()> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let mut runs = std::mem::take(&mut self.line_runs);
        let parsed = self.parsed(&words, &mut runs);
        self.line_runs = runs;
        match parsed? {
            Some(command) => self.run_one(line, &command),
            None => Ok(()),
        }
    }

    // run, as run_line runs it, the note command of a note: a line of it keeps
    // its words a space apart, and one that would not be read back is quoted
    // in the line logged
    fn run_note(&mut self, note: &str) -> error::Returns<()> {
        let note = (text::lines(note))
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join("\n");
        let line = format!("note {note}");
        let reads = shell_words::split(&line).is_ok_and(|words| words[1..].join(" ") == note);
        let line = match reads {
            true => line,
            false => format!("note {}", error::ShellWord(&note)),
        };
        let command = Command::Move(commands::MoveCommand::Note { text: vec![note] });
        self.run_one(&line, &command)
    }

    // run, as run_line runs it, the nick command that names a player so (by
    // its nickname alone where it has no full name), its words quoted in the
    // line logged as source splits them
    fn run_nick(&mut self, player: usize, nickname: &str, full: &str) -> error::Returns<()> {
        let n = player + 1;
        if full.is_empty() {
            let line = format!("nick {n} --nick {}", error::ShellWord(nickname));
            let command = Command::Setup(commands::SetupCommand::Nick {
                default: false,
                n,
                name: None,
                nick: Some(nickname.to_string()),
            });
            return self.run_one(&line, &command);
        }
        let line = format!(
            "nick {n} {} --nick {}",
            error::ShellWord(full),
            error::ShellWord(nickname)
        );
        let command = Command::Setup(commands::SetupCommand::Nick {
            default: false,
            n,
            name: Some(full.to_string()),
            nick: Some(nickname.to_string()),
        });
        self.run_one(&line, &command)
    }

    // a GCG file's line, as run_line runs it; one only a nonstandard game
    // takes turns nonstandard on first, then runs again
    fn run_file_line(&mut self, line: &str) -> error::Returns<()> {
        match self.run_line(line) {
            Err(e) if e.to_string().ends_with(NONSTANDARD) => {
                self.run_line("nonstandard on")?;
                self.run_line(line)
            }
            result => result,
        }
    }

    // make a new game of a GCG file's moves, from a fresh seed (and from the
    // position its first two notes before its first move give, if they are the
    // pair gcg save writes for one): its lines are run and logged as the
    // commands they mean (a word a play forms that the lexicon lacks stands
    // until challenged), each taking the score the file gives (one the board
    // makes otherwise is a misscore), every total following the scores; a
    // player is given if its rack shows an _ on any line or it has no line,
    // and not given otherwise; then the racks it gives as they stand. A file
    // records what happened. A line only a nonstandard game takes turns
    // nonstandard on (logged), then runs again. The game is standard after. It
    // stops at the first line that fails, keeping the game made so far
    fn load_moves(&mut self, moves: &mut [GcgMove]) -> error::Returns<()> {
        for gcg_move in moves.iter() {
            if let GcgKind::Lexicon(lexicon) = &gcg_move.kind
                && self.lexicon_name() != Some(lexicon.as_str())
            {
                let said = match self.lexicon_name() {
                    Some(ours) => {
                        format!("the file's lexicon is {lexicon}; the session's is {ours}")
                    }
                    None => format!("the file's lexicon is {lexicon}; the session has none loaded"),
                };
                writeln!(self.out(), "{said}")?;
            }
        }
        // the notes before the first move: if the first two are the pair gcg
        // save writes for a game started from a position, the game starts from
        // it, and they are not kept as notes; the others are the game's
        let notes = (moves.iter().enumerate())
            .take_while(|(_, m)| {
                matches!(
                    m.kind,
                    GcgKind::Note(_) | GcgKind::Lexicon(_) | GcgKind::Player(..)
                )
            })
            .filter_map(|(at, m)| match &m.kind {
                GcgKind::Note(note) if !note.is_empty() => Some((at, note.as_str())),
                _ => None,
            })
            .collect::<Vec<_>>();
        let texts = notes.iter().map(|&(_, note)| note).collect::<Vec<_>>();
        let start = position::command_of_notes(texts.get(..2).unwrap_or_default());
        // the moves the two notes are, where the game starts from them
        let taken = start.is_some().then(|| [notes[0].0, notes[1].0]);
        let seed = GameSeed::random()?;
        let printing = self.printing;
        self.printing = false;
        let loaded = (|| -> error::Returns<()> {
            match (&start, taken) {
                (Some(command), Some([at, _])) => {
                    (self.run_line(&format!("{command} --seed {seed}")))
                        .map_err(|e| on_line(moves[at].line_number, &e))?;
                }
                _ => self.run_line(&format!("new {seed}"))?,
            }
            // the file's players are counted from the one that moved first,
            // which is the position's player to move
            let (first, players) = (
                self.game.as_ref().map_or(0, Game::first_turn),
                self.players.len(),
            );
            for m in moves.iter_mut().filter(|m| m.player < players) {
                m.player = (m.player + first) % players;
            }
            let moves = &*moves;
            // the players' nicknames and full names, as the file gives them,
            // and the nickname pN alone, with no full name, for player N where
            // it gives none (not the default names the new game took)
            for player in 0..self.names.len() {
                let named = moves.iter().any(|gcg_move| {
                    gcg_move.player == player && matches!(gcg_move.kind, GcgKind::Player(..))
                });
                let nickname = format!("p{}", player + 1);
                if !named && self.names[player] != (nickname.clone(), String::new()) {
                    self.run_nick(player, &nickname, "")?;
                }
            }
            // a nickname alone has no full name
            for gcg_move in moves {
                if let GcgKind::Player(nickname, full) = &gcg_move.kind {
                    self.run_nick(gcg_move.player, nickname, full)?;
                }
            }
            let mut lines = vec![false; self.players.len()];
            let mut unseen = vec![false; self.players.len()];
            for gcg_move in moves {
                let player = gcg_move.player;
                if player >= self.players.len() {
                    return Err(format!(
                        "line {}: player 1 to {}",
                        gcg_move.line_number,
                        self.players.len()
                    )
                    .into());
                }
                // a line that shows its player's rack (not #incomplete, whose
                // player is the side to move, known only once the moves are
                // made)
                if matches!(
                    gcg_move.kind,
                    GcgKind::Play(_)
                        | GcgKind::Withdraw
                        | GcgKind::Bonus(_)
                        | GcgKind::Out
                        | GcgKind::Shown
                        | GcgKind::Rack
                        | GcgKind::Time(_)
                        | GcgKind::Penalty(_)
                ) {
                    lines[player] = true;
                }
                if matches!(
                    gcg_move.kind,
                    GcgKind::Play(_) | GcgKind::Rack | GcgKind::Time(_) | GcgKind::Penalty(_)
                ) {
                    unseen[player] |= gcg_move.rack.contains('_');
                }
            }
            // a file of a game not over (no line counting a rack at its end)
            // that gives no rack for a player at its end (#rackN) leaves that
            // rack unknown, so the player is given and the shell deals it no
            // rack the game never had (which gcg save would then write)
            let ended = (moves.iter()).any(|m| matches!(m.kind, GcgKind::Out | GcgKind::Shown));
            let rack_at_end = |player: usize| {
                (moves.iter()).any(|m| m.player == player && matches!(m.kind, GcgKind::Rack))
            };
            for (player, (&lines, &unseen)) in lines.iter().zip(&unseen).enumerate() {
                let given = unseen || !lines || (!ended && !rack_at_end(player));
                if given != (matches!(self.players[player], PlayerKind::Given)) {
                    let kind = if given { "given" } else { "human" };
                    self.run_line(&format!("player {} {kind}", player + 1))?;
                }
            }
            let mut standing = Vec::new();
            // a file giving a rack of a game not over (#rackN, #incomplete) is
            // of a game not over
            let gives_a_rack = |m: &GcgMove| matches!(m.kind, GcgKind::Rack | GcgKind::Incomplete);
            let not_over = moves.iter().any(gives_a_rack);
            for (at, gcg_move) in moves.iter().enumerate() {
                let line_number = gcg_move.line_number;
                // a move belongs to the side to move; a phony taken back or a
                // challenge's bonus belongs to the last mover (counted by the
                // moves made from the player that moved first, since a game
                // ended by its last move leaves that mover to move)
                let made = self.game.as_ref().map_or(0, |game| game.at);
                let (player, what) = match &gcg_move.kind {
                    GcgKind::Play(play) => ((first + made) % players, format!("play {play}")),
                    GcgKind::Withdraw => ((first + made + 1) % players, "withdraw".to_string()),
                    GcgKind::Bonus(bonus) => {
                        ((first + made + 1) % players, format!("bonus {bonus}"))
                    }
                    GcgKind::Rack | GcgKind::Incomplete => {
                        standing.push(gcg_move);
                        continue;
                    }
                    GcgKind::Lexicon(_) | GcgKind::Player(..) => continue,
                    // a time line comes at a game's end, and may be all that
                    // says it ended, unless the file is of a game not over
                    GcgKind::Time(lost) => {
                        if self.final_scores.is_none() && !not_over {
                            self.run_line("end").map_err(|e| on_line(line_number, &e))?;
                        }
                        (
                            gcg_move.player,
                            format!("time {} {lost}", gcg_move.player + 1),
                        )
                    }
                    GcgKind::Penalty(lost) => (
                        gcg_move.player,
                        format!("penalty {} {lost}", gcg_move.player + 1),
                    ),
                    GcgKind::Note(note) if note.is_empty() => continue,
                    GcgKind::Note(_) if taken.is_some_and(|taken| taken.contains(&at)) => {
                        continue;
                    }
                    GcgKind::Note(note) => {
                        self.run_note(note).map_err(|e| on_line(line_number, &e))?;
                        continue;
                    }
                    end => {
                        self.load_end(gcg_move, end)
                            .map_err(|e| on_line(line_number, &e))?;
                        continue;
                    }
                };
                if gcg_move.player != player {
                    return Err(on_line(
                        line_number,
                        format_args!(
                            "the file's player {} is in the place of player {}",
                            gcg_move.player + 1,
                            player + 1
                        ),
                    )
                    .into());
                }
                // an _ is a tile no one saw
                let known = gcg_move.rack.replace('_', "");
                if let GcgKind::Play(_) = gcg_move.kind
                    && !known.is_empty()
                {
                    self.run_line(&format!("rack {known}"))
                        .map_err(|e| on_line(line_number, &e))?;
                }
                self.run_file_line(&what)
                    .map_err(|e| on_line(line_number, &e))?;
                if let GcgKind::Bonus(_) | GcgKind::Penalty(_) = gcg_move.kind
                    && !known.is_empty()
                {
                    self.run_line(&format!("rack {} {known}", player + 1))
                        .map_err(|e| on_line(line_number, &e))?;
                }
                let game = self.game.as_ref().ok_or("no game")?;
                // what the board makes of a move: a pass or an exchange scores
                // nothing
                let board = match (&gcg_move.kind, &game.turns[game.at - 1].play) {
                    (GcgKind::Play(_), movegen::Play::Place { score, .. }) => {
                        Some(score.descaled().raw())
                    }
                    (GcgKind::Play(_), movegen::Play::Exchange { .. }) => Some(0),
                    _ => None,
                };
                if let Some(board) = board {
                    // a correct score the board does not make is said, the
                    // board's kept
                    let correct = gcg_move.correct.filter(|&correct| correct == board);
                    if let Some(noted) = gcg_move.correct
                        && noted != board
                    {
                        let said = format!(
                            "the file's note says the correct score is {noted}, the board makes {board}: the board's kept"
                        );
                        writeln!(self.out(), "{}", on_line(line_number, &said))?;
                    }
                    if gcg_move.score != board {
                        let adjust = gcg_move.score - board;
                        if correct.is_none() {
                            let said = format!(
                                "scored {} where the board makes {board}: a misscore",
                                gcg_move.score
                            );
                            writeln!(self.out(), "{}", on_line(line_number, &said))?;
                        }
                        self.run_file_line(&format!("adjust {adjust}"))
                            .map_err(|e| on_line(line_number, &e))?;
                    }
                }
            }
            for gcg_move in standing {
                let line_number = gcg_move.line_number;
                let known = gcg_move.rack.replace('_', "");
                // #incomplete: the side to move's rack, in a game not over
                let line = match gcg_move.kind {
                    GcgKind::Incomplete if self.final_scores.is_none() => format!("rack {known}"),
                    GcgKind::Incomplete => continue,
                    _ => format!("rack {} {known}", gcg_move.player + 1),
                };
                if !known.is_empty() {
                    self.run_line(&line).map_err(|e| on_line(line_number, &e))?;
                }
            }
            if self.game.as_ref().is_some_and(|game| game.nonstandard) {
                self.run_line("nonstandard off")?;
            }
            Ok(())
        })();
        self.printing = printing;
        if printing {
            self.board()?;
            self.kibitz(false)?;
        }
        loaded
    }

    // read a GCG file's end, line by line, with the game over (end, if the
    // shell did not see it so): either its player has no tiles and the other's
    // rack counts to them, or its player's rack is left and counts against
    // them. The rack is set (by rack, with - for none); what it counts is the
    // rules' count, whatever the file's line says, and the totals follow.
    fn load_end(&mut self, gcg_move: &GcgMove, kind: &GcgKind) -> error::Returns<()> {
        if self.final_scores.is_none() {
            self.run_line("end")?;
        }
        let player = gcg_move.player;
        let counted = match kind {
            // whoever went out holds nothing; of two players, its line gives
            // the other's rack, which more players each give on a line of
            // their own
            GcgKind::Out => {
                self.run_line(&format!("rack {} -", player + 1))?;
                if self.players.len() != 2 {
                    return Ok(());
                }
                1 - player
            }
            GcgKind::Shown => player,
            _ => return Ok(()),
        };
        let rack = match gcg_move.rack.as_str() {
            "" => "-",
            rack => rack,
        };
        self.run_line(&format!("rack {} {rack}", counted + 1))?;
        Ok(())
    }

    // the GCG of the whole game, written from its end by a spare session that
    // takes the position, the game shown here unmoved
    fn whole_gcg_text(&mut self) -> error::Returns<String> {
        let mut end = match self.spares.pop() {
            Some(session) => session,
            None => Box::new(Session::new(
                self.quiet,
                self.memory.clone(),
                std::sync::Arc::clone(&self.game_config),
                self.printer.clone(),
                std::sync::Arc::clone(&self.commands),
            )?),
        };
        let text = (end.take_position_of(self))
            .and_then(|()| {
                end.change(|game| {
                    let game = game.as_mut().ok_or("no game: new first")?;
                    game.at = game.turns.len();
                    game.rack = None;
                    Ok(())
                })
            })
            .and_then(|()| end.gcg_text());
        self.spares.push(end);
        text
    }

    // the moves shown as GCG: a header (the players' nicknames and full names,
    // and the lexicon), then a line for each move (a tile played through as
    // '.', a blank in lowercase, an exchange as - and its tiles or - and how
    // many, and a pass as -) and a line for each thing done to it; then, if
    // the game is over, the racks it counted (the other's to the player with
    // none, or each rack left against its player) and what time cost, else
    // each rack as it is (#rack1, #rack2). GCG has no bag order or seed, and
    // cannot say that a player showing no _ is given, that an end counted no
    // rack, or that a challenge lost the game.
    fn gcg_text(&self) -> error::Returns<String> {
        let game = self.game.as_ref().ok_or("no game: new first")?;
        let alphabet = self.game_config.alphabet().recorded();
        let mut text = String::from("#character-encoding UTF-8\n");
        // GCG has no board to start from: a position's, as notes
        if let Some(position) = &game.position {
            position.write_notes((&self.game_config, alphabet), &mut text)?;
        }
        let mut nicknames = Vec::<String>::new();
        for player in 0..self.players.len() {
            let (nickname, full) = self.gcg_name(player);
            if nicknames.contains(&nickname) {
                return Err(
                    format!("two players are {nickname}: give one another nickname").into(),
                );
            }
            // a player named by a nickname alone has no full name
            let named = match full.is_empty() {
                true => nickname.clone(),
                false => format!("{nickname} {full}"),
            };
            text.push_str(&format!("#player{} {named}\n", player + 1));
            nicknames.push(nickname);
        }
        if let Some(lexicon) = self.lexicon_name() {
            text.push_str(&format!("#lexicon {lexicon}\n"));
        }
        // the notes on the game, before its first move
        for done in &game.start {
            if let Start::Note(note) = done {
                text.push_str(&format!("#note {note}\n"));
            }
        }
        let (mut replay, mut rng) = self.dealt(game)?;
        let mut final_scores = None;
        for (at, turn) in game.turns[..game.at].iter().enumerate() {
            let held = replay.ready_rack(&self.game_config, turn)?;
            let board = &mut replay.state;
            let mover = board.turn as usize;
            let (play, score) = match &turn.play {
                movegen::Play::Exchange { tiles } if tiles.is_empty() => ("-".to_string(), 0),
                movegen::Play::Exchange { tiles } if turn.hidden => {
                    (format!("-{}", tiles.len()), 0)
                }
                movegen::Play::Exchange { tiles } => (format!("-{}", alphabet.fmt_rack(tiles)), 0),
                movegen::Play::Place {
                    down,
                    lane,
                    idx,
                    word,
                    score,
                } => {
                    let mut text = if *down {
                        format!("{}{} ", display::column(*lane)?, idx + 1)
                    } else {
                        format!("{}{} ", lane + 1, display::column(*idx)?)
                    };
                    for &tile in word.iter() {
                        text.push_str(if tile == 0 {
                            "."
                        } else {
                            alphabet
                                .of_board(tile)
                                .ok_or("a tile not in the alphabet")?
                        });
                    }
                    (text, score.descaled().raw())
                }
            };
            let held_tiles = &board.players[mover].rack;
            let rack = rack_text(
                (&self.game_config, alphabet),
                turn.given,
                held_tiles,
                held_tiles,
            );
            let before = board.players[mover].score.descaled().raw();
            let mut totals = (board.players.iter())
                .map(|player| player.score.descaled().raw())
                .collect::<Vec<_>>();
            // a misscore: the move as scored, then the board's score in a note
            // after its line (a note is about the line before it)
            let scored = score + turn.adjust();
            text.push_str(&format!(
                ">{}: {} {} {:+} {}\n",
                nicknames[mover],
                rack,
                play,
                scored,
                before + scored
            ));
            if scored != score {
                text.push_str(&format!("{GCG_CORRECT}{score}\n"));
            }
            let mut left = held_tiles.clone();
            if let movegen::Play::Place { word, .. } = &turn.play
                && turn.withdrawn()
            {
                let placed = word.iter().filter(|&&tile| tile != 0);
                let placed = placed.map(|&tile| ScorerOf::<K>::held_tile(tile));
                game_state::use_tiles(&mut left, placed)?;
            }
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            final_scores = replay.end_of_turn(&self.game_config, turn, held)?;
            let after_rack = &replay.state.players[mover].rack;
            let after_rack = rack_text(
                (&self.game_config, alphabet),
                turn.given,
                after_rack,
                after_rack,
            );
            let left = rack_text((&self.game_config, alphabet), turn.given, &left, &left);
            let taken_back = turn.after.len() - turn.since_withdrawn().len();
            let mut total = before + scored;
            for (k, after) in turn.after.iter().enumerate() {
                match after {
                    After::Withdraw => {
                        total -= scored;
                        // the points taken back, - before them (-0 for none)
                        // unless the move scored below 0
                        let back = if scored < 0 {
                            format!("+{}", -scored)
                        } else {
                            format!("-{scored}")
                        };
                        text.push_str(&format!(
                            ">{}: {} -- {back} {}\n",
                            nicknames[mover], rack, total
                        ));
                    }
                    After::Bonus(points) => {
                        total += points;
                        let rack = if k < taken_back { &left } else { &after_rack };
                        text.push_str(&format!(
                            ">{}: {} (challenge) {:+} {}\n",
                            nicknames[mover], rack, points, total
                        ));
                    }
                    After::Note(note) => text.push_str(&format!("#note {note}\n")),
                    // GCG has no line for a penalty: one shaped as its time
                    // line, with its own word. Its rack: the mover's, as it is
                    // now; the side to move's, as given for its next move (if
                    // it was), which a rack typed for it sets
                    After::Penalty(player, points) => {
                        let left_to = if *player == mover {
                            &mut total
                        } else {
                            &mut totals[*player]
                        };
                        *left_to -= points;
                        let next = game
                            .turns
                            .get(at + 1)
                            .map_or(game.rack.as_ref(), Turn::known_rack);
                        let held = match next {
                            Some(given) if *player != mover => given,
                            _ => &replay.state.players[*player].rack,
                        };
                        let held = rack_text(
                            (&self.game_config, alphabet),
                            replay.given[*player],
                            held,
                            held,
                        );
                        text.push_str(&format!(
                            ">{}: {} (penalty) {:+} {}\n",
                            nicknames[*player], held, -points, *left_to
                        ));
                    }
                    _ => {}
                }
            }
            if final_scores.is_some() {
                break;
            }
            replay.state.next_turn()?;
        }
        let board = &replay.state;
        match final_scores {
            None => {
                for (at, player) in self.state.players.iter().enumerate() {
                    if !player.rack.is_empty() {
                        let (given, rack) = (self.racks_given[at], &player.rack);
                        let rack = rack_text((&self.game_config, alphabet), given, rack, rack);
                        text.push_str(&format!("#rack{} {rack}\n", at + 1));
                    }
                }
            }
            Some(final_scores) => {
                let last = &game.turns[game.at - 1];
                // before time, which comes off after
                let total =
                    |player: usize| equity::Equity::new(final_scores[player]).descaled().raw();
                for rack in replay.end_racks(&self.game_config, last)? {
                    // the player going out holds nothing
                    let held = if rack.out {
                        String::new()
                    } else {
                        format!("{} ", alphabet.fmt_rack(&rack.tiles))
                    };
                    text.push_str(&format!(
                        ">{}: {held}{} {}\n",
                        nicknames[rack.player],
                        rack.text(alphabet),
                        total(rack.player)
                    ));
                }
            }
        }
        // time, at the end, whenever it was given: off the final score, or, in
        // a game not over, off the score as it stands. A time line ends a game
        // read in unless the file gives a rack of a game not over (#rackN,
        // #incomplete), so a game not over that gives no rack says so with an
        // empty one (#incomplete -)
        for player in 0..self.state.players.len() {
            let spent = time_of(&game.turns[..game.at], player);
            if spent == 0 {
                continue;
            }
            let (held, total) = match &self.final_scores {
                Some(final_scores) => (
                    alphabet.fmt_rack(&board.players[player].rack).to_string(),
                    equity::Equity::new(final_scores[player]).descaled().raw(),
                ),
                None => {
                    let (given, held) =
                        (self.racks_given[player], &self.state.players[player].rack);
                    (
                        rack_text((&self.game_config, alphabet), given, held, held).to_string(),
                        self.state.players[player].score.descaled().raw() - spent,
                    )
                }
            };
            text.push_str(&format!(
                ">{}: {} (time) {:+} {}\n",
                nicknames[player], held, -spent, total
            ));
        }
        let players = &self.state.players;
        let no_rack = players.iter().all(|player| player.rack.is_empty());
        let spent = |player| time_of(&game.turns[..game.at], player) != 0;
        if self.final_scores.is_none() && (0..players.len()).any(spent) && no_rack {
            text.push_str("#incomplete -\n");
        }
        Ok(text)
    }

    // a solve's best line from the position it solved, one line a move as the
    // moves list shows them: the move's number from here, its player, their
    // rack as show prints it, the move with its score, and what its player
    // gains on the spread from the position it is played from
    fn endgame_line<const TWO_PLAYERS: bool>(
        &self,
        solver: &mut AnySolver<K::Moves, LEAN, TWO_PLAYERS>,
        state: &game_state::GameState,
    ) -> error::Returns<Vec<String>> {
        let mut line = Vec::new();
        solver.collect_pv(state.turn, &mut line, &mut None)?;
        let mut state = state.clone();
        let mut rng = GameRng::seed_from_u64(0);
        let mut text = Vec::new();
        let walk = &self.walk_vocab()?;
        for (i, (value, play)) in line.iter().enumerate() {
            let mover = state.turn as usize;
            text.push(format!(
                "{:>3}. player {} {:<7} {}, its player gains {value} from here",
                i + 1,
                mover + 1,
                self.rack_text(mover, &state.players[mover].rack),
                self.shown_play(
                    play,
                    &movegen::BoardSnapshot::new(
                        &state.board_tiles,
                        &self.game_config,
                        walk,
                        &self.klv
                    )
                )?
            ));
            state.play_of::<ScorerOf<K>, _>(&self.game_config, &mut rng, play)?;
            state.next_turn()?;
        }
        if solver.line_cut() {
            text.push("the line is cut short: out of memory".to_string());
        }
        Ok(text)
    }

    // a player's nickname
    fn nickname(&self, player: usize) -> &str {
        &self.names[player].0
    }

    // a player's names in GCG: its nickname and full name
    fn gcg_name(&self, player: usize) -> (String, String) {
        self.names[player].clone()
    }

    // the lexicon's name, from its file's name: CSW24 for CSW24.kwg (its first
    // line, as GCG and CGP give it a line)
    fn lexicon_name(&self) -> Option<&str> {
        let (path, _, _) = self.kwg.as_ref()?;
        text::lines(path.file_stem()?.to_str()?).next()
    }

    // write the words each move of GCG files formed (paths, each a file or a
    // directory whose .gcg files are read in name order) to out, a new file
    // unless replace, a line a word as write_words writes them. Each file is
    // read as words_of_gcg reads one, leaving this game untouched, and its
    // name is printed; a file that does not load prints where it stopped,
    // keeps the words of the moves before, and the next file goes on
    fn gcg_words(
        &mut self,
        out: &std::path::Path,
        replace: bool,
        paths: &[std::path::PathBuf],
    ) -> error::Returns<()> {
        let mut files = Vec::new();
        for path in paths {
            if std::fs::metadata(path)?.is_dir() {
                let mut found = std::fs::read_dir(path)?
                    .map(|entry| entry.map(|entry| entry.path()))
                    .collect::<Result<Vec<_>, _>>()?;
                found.retain(|file| {
                    let gcg = |extension: &std::ffi::OsStr| extension.eq_ignore_ascii_case("gcg");
                    file.extension().is_some_and(gcg)
                });
                found.sort_unstable_by(|a, b| natural_path_cmp(a, b));
                files.extend(found);
            } else {
                files.push(path.clone());
            }
        }
        let out = path_to_write(out.into(), replace);
        crate::whole_file::write_whole(out, replace, |written| {
            let mut stdout = self.out();
            for (k, file) in (1..).zip(&files) {
                let name = file.display().to_string();
                let shown = error::ShellWord(file);
                writeln!(stdout, "file {k} of {}: {shown}", files.len())?;
                if let Err(e) = self.words_of_gcg(&name, std::fs::read(file), written)? {
                    writeln!(stdout, "{shown}: {e}; the moves before kept")?;
                }
            }
            Ok(())
        })
    }

    // the words of the game of a GCG file (its bytes, or what stopped their
    // reading), named name, written to out as write_words writes them. The
    // game is read into the session gcg words keeps for itself
    // (words_session), made at its first use and again for other rules, with
    // this one's lexicon and leaves, its game, its players' names, and its log
    // begun again for each file; this game untouched. What stopped its load,
    // if anything did, the words of the moves before it written
    fn words_of_gcg(
        &mut self,
        name: &str,
        gcg: std::io::Result<Vec<u8>>,
        out: &mut impl Write,
    ) -> error::Returns<error::Returns<()>> {
        let mut session = match self.words_session.take() {
            Some(session) if std::sync::Arc::ptr_eq(&session.game_config, &self.game_config) => {
                session
            }
            _ => {
                let memory = self.memory.clone();
                let mut session = Box::new(Session::new(
                    true,
                    memory,
                    std::sync::Arc::clone(&self.game_config),
                    None,
                    std::sync::Arc::clone(&self.commands),
                )?);
                session.printing = false;
                session
            }
        };
        match &self.kwg {
            Some((path, kwg, read)) => {
                let its = session
                    .kwg
                    .as_ref()
                    .map(|(_, its, _)| std::sync::Arc::as_ptr(its));
                if its != Some(std::sync::Arc::as_ptr(kwg)) {
                    session.use_kwg(path, read.clone())?;
                }
            }
            None => session.kwg = None,
        }
        session.use_klv(self.klv.clone());
        session.game = None;
        session.log.clear();
        let loaded = (|| -> error::Returns<()> {
            let mut moves = gcg_moves(&gcg_decode(&gcg?)?)?;
            session.load_moves(&mut moves)
        })();
        let written = session.write_words(name, out);
        self.words_session = Some(session);
        written?;
        Ok(loaded)
    }

    // write the words each move shown formed, one line a word, tab separated:
    // the file's name, the move's number, its player's nickname, the word
    // (with the tiles it played through, and a blank as its letter), main or
    // cross (a hook), and "withdrawn" for a phony
    fn write_words(&mut self, name: &str, out: &mut impl Write) -> error::Returns<()> {
        let Some(game) = &self.game else {
            return Ok(());
        };
        let alphabet = self.game_config.alphabet();
        let (mut replay, mut rng) = self.dealt(game)?;
        let walk = &self.walk_vocab()?;
        for (number, turn) in (1..).zip(&game.turns[..game.at]) {
            let held = replay.ready_rack(&self.game_config, turn)?;
            let (nickname, _) = self.gcg_name(replay.state.turn as usize);
            let taken_back = if turn.withdrawn() { "\twithdrawn" } else { "" };
            let mut kind = "main";
            let mut written: error::Returns<()> = Ok(());
            K::each_line(
                &mut self.play_scorer,
                &movegen::BoardSnapshot::new(
                    &replay.state.board_tiles,
                    &self.game_config,
                    walk,
                    &self.klv,
                ),
                &turn.play,
                |word, _| {
                    let word = (word.iter())
                        .map(|&tile| alphabet.of_board(tile))
                        .collect::<Option<String>>();
                    if written.is_ok() {
                        written = match word {
                            Some(word) => writeln!(
                                out,
                                "{name}\t{number}\t{nickname}\t{word}\t{kind}{taken_back}"
                            )
                            .map_err(Into::into),
                            None => Err("a tile has no name".into()),
                        };
                    }
                    kind = "cross";
                },
            );
            written?;
            replay.play_turn::<ScorerOf<K>>(&self.game_config, &mut rng, turn)?;
            if replay.end_of_turn(&self.game_config, turn, held)?.is_some() {
                break;
            }
            replay.state.next_turn()?;
        }
        self.spare_state.set(Some(replay.state));
        Ok(())
    }

    // a move written as play takes it: a coordinate and a word (8D across, D8
    // down; a tile played through in parentheses), exch and its tiles, or pass
    fn play_text(&self, play: &movegen::Play) -> error::Returns<String> {
        let mut text = String::new();
        self.write_play_text(play, &mut text)?;
        Ok(text)
    }

    // the same, written after what text holds
    fn write_play_text(&self, play: &movegen::Play, text: &mut String) -> error::Returns<()> {
        use std::fmt::Write as _;
        match play {
            movegen::Play::Exchange { tiles } if tiles.is_empty() => text.push_str("pass"),
            movegen::Play::Exchange { tiles } => {
                let at = text.len();
                write!(text, "exch {}", self.game_config.alphabet().fmt_rack(tiles))?;
                // exch N is N tiles no one saw
                if text[at + "exch ".len()..]
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                {
                    text.truncate(at);
                    let alphabet = self.game_config.alphabet().recorded();
                    write!(text, "exch {}", alphabet.fmt_rack(tiles))?;
                }
            }
            movegen::Play::Place { .. } => {
                let at = text.len();
                text.push_str(&coordinates::written(
                    play.fmt(&movegen::BoardSnapshot::new(
                        &self.state.board_tiles,
                        &self.game_config,
                        &self.walk_vocab()?,
                        &self.klv,
                    ))?
                    .to_string(),
                ));
                if let Some(space) = text[at..].rfind(' ') {
                    text.truncate(at + space);
                }
            }
        }
        Ok(())
    }
}

// the multiset lattice, its add table, and the full racks' values that a
// dynamic bot and a rollout pool read, as the leave program's compare makes
// them: made once for the rules (by address) and the leave values used, and
// kept, as the inference tables are
type BotLeaves = (census::MultisetLattice, census::AddTable, Vec<i32>);
type KeptBotLeaves = (usize, std::sync::Arc<BotLeaves>);

fn bot_leaves_for(
    kept: &mut Option<KeptBotLeaves>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    threads: usize,
) -> error::Returns<std::sync::Arc<BotLeaves>> {
    let made_for = std::sync::Arc::as_ptr(game_config).addr();
    if let Some((was_for, made)) = kept
        && *was_for == made_for
    {
        return Ok(std::sync::Arc::clone(made));
    }
    *kept = None;
    let num_letters = game_config.alphabet().len() as usize;
    census::check_letters(num_letters)?;
    let lat = census::MultisetLattice::new(num_letters, game_config.rack_size() as usize)?;
    let full_v = census::full_rack_values(&lat, klv)?;
    let add = census::AddTable::new_with_threads(&lat, threads, false)?;
    let made = std::sync::Arc::new((lat, add, full_v));
    *kept = Some((made_for, std::sync::Arc::clone(&made)));
    Ok(made)
}

fn infer_tables_for<'a, M: movegen::Moves>(
    kept: &'a mut Option<(usize, infer::InferTables)>,
    game_config: &std::sync::Arc<game_config::GameConfig>,
    klv: &std::sync::Arc<klv::Klv<kwg::Node24>>,
    memory: &Option<endgame::MemoryLimit>,
) -> error::Returns<&'a mut infer::InferTables> {
    let made_for = std::sync::Arc::as_ptr(game_config).addr();
    if kept
        .as_ref()
        .is_none_or(|(was_for, _)| *was_for != made_for)
    {
        *kept = None;
        game_config.supports(game_config::Op::Inference)?;
        let made = infer::InferTables::of::<M, _>(game_config, klv, memory.clone())?;
        *kept = Some((made_for, made));
    }
    Ok(&mut kept.as_mut().unwrap().1)
}

// the words play forms on board_snapshot that the lexicon lacks, in the order
// it forms them, its own word first: written after what text holds as the
// board shows them, a comma and a space between; and in the same pass, if also
// is given, each word it forms after its own (the words across it) written
// after what also holds, the same way. A tile with no name is an error
fn write_phonies<K: GameKind>(
    play_scorer: &mut ScorerOf<K>,
    board_snapshot: &movegen::BoardSnapshot<'_, kwg::Node24, kwg::Node24>,
    play: &movegen::Play,
    text: &mut String,
    mut also: Option<&mut String>,
) -> error::Returns<()> {
    let alphabet = board_snapshot.game_config.alphabet();
    let (at, also_at) = (text.len(), also.as_ref().map_or(0, |also| also.len()));
    let mut own = true;
    let mut named = true;
    let mut write = |text: &mut String, at: usize, word: &[u8]| {
        if text.len() > at {
            text.push_str(", ");
        }
        for &tile in word {
            match alphabet.of_board(tile) {
                Some(name) => text.push_str(name),
                None => named = false,
            }
        }
    };
    K::each_line(play_scorer, board_snapshot, play, |word, valid| {
        if !valid {
            write(text, at, word);
        }
        if let Some(also) = also.as_deref_mut()
            && !own
        {
            write(also, also_at, word);
        }
        own = false;
    });
    if !named {
        return Err("a tile has no name".into());
    }
    Ok(())
}

// the order of two names for people: letters compared without case, and each
// run of digits as the number it spells, however long, so that G2 comes before
// G10; equal where only case or leading zeros differ
fn natural_name_cmp(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    let digits = |s: &[u8]| s.iter().take_while(|c| c.is_ascii_digit()).count();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let (m, n) = (digits(&a[i..]), digits(&b[j..]));
            let x = &a[i..i + m];
            let y = &b[j..j + n];
            let x = &x[x.iter().take_while(|&&c| c == b'0').count()..];
            let y = &y[y.iter().take_while(|&&c| c == b'0').count()..];
            let by_number = x.len().cmp(&y.len()).then_with(|| x.cmp(y));
            if by_number.is_ne() {
                return by_number;
            }
            i += m;
            j += n;
        } else {
            let by_letter = a[i].to_ascii_lowercase().cmp(&b[j].to_ascii_lowercase());
            if by_letter.is_ne() {
                return by_letter;
            }
            i += 1;
            j += 1;
        }
    }
    (a.len() - i).cmp(&(b.len() - j))
}

// the order of two paths for people: their parts one by one, each part by
// natural_name_cmp, so that a subfolder's files keep the same order; paths
// equal in that way are told apart by their bytes
fn natural_path_cmp(a: &std::path::Path, b: &std::path::Path) -> std::cmp::Ordering {
    let mut b_parts = b.components();
    for x in a.components() {
        let Some(y) = b_parts.next() else {
            return std::cmp::Ordering::Greater;
        };
        let by_part = natural_name_cmp(
            x.as_os_str().as_encoded_bytes(),
            y.as_os_str().as_encoded_bytes(),
        );
        if by_part.is_ne() {
            return by_part;
        }
    }
    if b_parts.next().is_some() {
        std::cmp::Ordering::Less
    } else {
        a.cmp(b)
    }
}

// sorted tiles shown grouped by letter, a space between letters, and each
// letter's run broken into pieces of at most six, so that "?? AAAAAA A BB" is
// read at a glance; a tile of more than one character is still one tile
struct GroupedTiles<'a> {
    alphabet: &'a alphabet::Alphabet,
    tiles: &'a [u8],
}

impl std::fmt::Display for GroupedTiles<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // six tiles to a piece, few enough to count by eye
        const PIECE: usize = 6;
        let mut first = true;
        for run in self.tiles.chunk_by(|a, b| a == b) {
            for piece in run.chunks(PIECE) {
                if !first {
                    f.write_str(" ")?;
                }
                first = false;
                write!(f, "{}", self.alphabet.fmt_rack(piece))?;
            }
        }
        Ok(())
    }
}

fn listened<T, M: movegen::Moves, const LEAN: bool, const TWO_PLAYERS: bool>(
    solver: &mut AnySolver<M, LEAN, TWO_PLAYERS>,
    quiet: bool,
    printer: Option<&Printer>,
    f: impl FnOnce(&mut AnySolver<M, LEAN, TWO_PLAYERS>) -> T,
) -> T
where
    endgame::Arm<LEAN>: Arms<M>,
{
    if quiet {
        return f(solver);
    }
    let printer = printer.cloned();
    let watch = endgame_watch::ticking(move |progress, elapsed| {
        say_on(
            printer.as_ref(),
            format!("endgame: {}\n", progress.after(elapsed)),
        )
    });
    solver.listening(watch, f)
}

// a line of a solve's progress: through the printer if given, else to the
// terminal's error stream
fn say_on(printer: Option<&Printer>, line: String) -> error::Returns<()> {
    match printer {
        Some(printer) => print_on(printer, line),
        None => Ok(write!(std::io::stderr(), "{line}")?),
    }
}

// text said through a printer
fn print_on(printer: &Printer, text: String) -> error::Returns<()> {
    (printer.lock().map_err(|_| "a printer failed")?)(text)
}

// a move named, for a line said
type Name<'a> = &'a dyn Fn(&movegen::Play) -> error::Returns<String>;

// how an endgame command searches with tiles in the bag: what each player
// knows (PegBagPosition::model), which part of how many it values
// (PegBagChoices::part), whether its early passes estimate
// (PegBagChoices::estimates), and whether it stops valuing a move that cannot
// win as often as the best (PegBagChoices::cuts)
struct PegSettings {
    model: endgame::PegModel,
    cuts: bool,
    estimates: bool,
    part: (usize, usize),
}

impl Clone for PegSettings {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            model: self.model.clone(),
            cuts: self.cuts,
            estimates: self.estimates,
            part: self.part,
        }
    }
}

// what a solve found, its best line, and the move played's value, if one was
// searched first
type SolvedLine = (endgame::Solved, Vec<String>, Option<endgame::FirstValued>);

// what an endgame's steered solve said of the changes it made, and what it
// found; none where every first move is paused or removed
type SteeredSolve = (String, Option<SolvedLine>);

// whether two plays are the same move, whatever score each holds
fn same_move(a: &movegen::Play, b: &movegen::Play) -> bool {
    match (a, b) {
        (
            movegen::Play::Place {
                down,
                lane,
                idx,
                word,
                ..
            },
            movegen::Play::Place {
                down: down_b,
                lane: lane_b,
                idx: idx_b,
                word: word_b,
                ..
            },
        ) => down == down_b && lane == lane_b && idx == idx_b && word == word_b,
        (movegen::Play::Exchange { tiles }, movegen::Play::Exchange { tiles: tiles_b }) => {
            tiles == tiles_b
        }
        _ => false,
    }
}

// a first move's standing, as said
fn standing_name(standing: &endgame::PegBagStanding) -> &'static str {
    match standing {
        endgame::PegBagStanding::Absent => "absent",
        endgame::PegBagStanding::Running => "running",
        endgame::PegBagStanding::Paused => "paused",
    }
}

// how a search says each pass as it ends: the time it began, how it names a
// move, and where it says how far it has got (ps reads it)
type Passes<'a> = (std::time::Instant, Name<'a>, &'a std::sync::Mutex<String>);

// how far a search has got, for ps: the depth it finished
fn say_how_far(how_far: &std::sync::Mutex<String>, depth: i8) -> error::Returns<()> {
    use std::fmt::Write as _;
    let mut how_far = how_far.lock().map_err(|_| "a job failed")?;
    how_far.clear();
    match depth {
        i8::MAX => write!(how_far, "searched to the end")?,
        depth => write!(how_far, "depth {depth} finished")?,
    }
    Ok(())
}

// solve as solve_endgame does, saying each pass as it ends (unless quiet): its
// depth, the time since t0, its best move, and its value, and how far it has
// got in how_far. The listener raises pass_stop there (and as the limits' stop
// is raised), which stops the solve to read the move, and pass_ended; the
// solve then goes on
fn solve_endgame_by_passes<M: movegen::Moves, const LEAN: bool, const TWO_PLAYERS: bool>(
    solver: &mut AnySolver<M, LEAN, TWO_PLAYERS>,
    state: &game_state::GameState,
    limits: &endgame::Limits,
    (quiet, printer): (bool, Option<&Printer>),
    (pass_stop, pass_ended): (
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    ),
    ((t0, name, how_far), roots): (Passes<'_>, &mut Option<endgame::RootMoves>),
) -> error::Returns<endgame::Solved>
where
    endgame::Arm<LEAN>: Arms<M>,
{
    use std::sync::atomic::Ordering::SeqCst;
    let stop = limits.stop.clone();
    let stopped = move || stop.as_ref().is_some_and(|stop| stop.load(SeqCst));
    let by_pass = endgame::Limits {
        time: limits.time,
        states: limits.states,
        memory: limits.memory.clone(),
        clock: limits.clock,
        stop: Some(pass_stop.clone()),
    };
    let ticks = printer.cloned();
    let mut tick = endgame_watch::ticking(move |progress, _| {
        say_on(
            ticks.as_ref(),
            format!("endgame: {}\n", progress.after(t0.elapsed())),
        )
    });
    let watch = {
        let (pass_stop, pass_ended) = (pass_stop.clone(), pass_ended.clone());
        let stopped = stopped.clone();
        move |progress: &endgame::Progress| {
            if progress.value.is_some() {
                pass_ended.store(true, SeqCst);
                pass_stop.store(true, SeqCst);
                return Ok(());
            }
            if stopped() {
                pass_stop.store(true, SeqCst);
            }
            if quiet {
                return Ok(());
            }
            tick(progress)
        }
    };
    let mut line = Vec::new();
    let mut finished = None;
    solver.listening(watch, |solver| {
        loop {
            pass_stop.store(false, SeqCst);
            pass_ended.store(false, SeqCst);
            let solved = match finished {
                None => solver.solve_within(state.turn, &by_pass, roots),
                Some(finished) => solver.solve_within_after(state.turn, &by_pass, finished, roots),
            }?;
            if !pass_ended.load(SeqCst) {
                return Ok(solved);
            }
            finished = solved.value.map(|value| (solved.depth, value));
            say_how_far(how_far, solved.depth)?;
            if quiet {
                if solved.exact || stopped() {
                    return Ok(solved);
                }
                continue;
            }
            line.clear();
            solver.collect_pv(state.turn, &mut line, &mut None)?;
            let best = match line.first() {
                Some((_, play)) => name(play)?,
                None => "none".to_string(),
            };
            let value = solved.value.map_or_else(|| "-".to_string(), |v| v.to_string());
            say_on(
                printer,
                format!(
                    "endgame: depth {} finished after {:?}: {best}, the side to move gains {value}\n",
                    solved.depth,
                    t0.elapsed(),
                ),
            )?;
            if solved.exact || stopped() {
                return Ok(solved);
            }
        }
    })
}

// how far an endgame's solve saw, said of the position plies before the one it
// solved: to every line's end, or cut short (where by a move that beat the
// best of the deepest pass it finished)
fn how_solved(solved: &endgame::Solved, plies: i8) -> String {
    if solved.exact {
        "exactly".to_string()
    } else if let Some(partway) = solved.partway {
        format!(
            "cut short {}, by a move that beat the best {}",
            moves_deep(partway + plies),
            moves_deep(solved.depth + plies)
        )
    } else {
        format!("as {} saw it, cut short", moves_deep(solved.depth + plies))
    }
}

// a depth said as moves deep, a depth of 1 as one move
fn moves_deep(depth: i8) -> String {
    format!("{depth} {} deep", text::plural(&depth, "move", "moves"))
}

struct PreEndgame {
    best_move: Option<movegen::Play>,
    win_pct: f64,
    expected_margin: equity::Equity,
    exact: bool,
}

// the search of the side to move's pre-endgame from state (its board, scores,
// turn, scoreless turns, and exchanges), their rack as the search takes it,
// and what is known of the other's, not yet begun: bag_size of the tiles they
// cannot see off the other's rack, unknown of those on their own rack
// (PegBagChoices::mover_unknown), valuing roots
fn pre_endgame_progress<S: play_scorer::Scores, const LEAN: bool>(
    game_config: &game_config::GameConfig,
    (state, rack, opponent_known): (&game_state::GameState, &[u8], &[u8]),
    (bag_size, unknown): (usize, usize),
    (roots, peg): (endgame::PegBagRoots, &PegSettings),
) -> error::Returns<endgame::PegBagProgress<LEAN>>
where
    endgame::Arm<LEAN>: endgame::ArmPool,
{
    if state.players.len() != 2 {
        return Err("a pre-endgame is solved with two players".into());
    }
    let mover = state.turn as usize;
    let other = 1 - mover;
    let mut unseen = Vec::new();
    game_config.tiles_off_board_of::<S>(&state.board_tiles, &mut unseen)?;
    game_config.take_rack(&mut unseen, rack)?;
    let score_diff = equity::Equity::new(
        (state.players[mover].score.raw())
            .checked_sub(state.players[other].score.raw())
            .ok_or("score overflow")?,
    );
    let scoreless = [state.pass_turns, state.zero_turns];
    let position = endgame::PegBagPosition {
        mover: state.turn,
        board: state.board_tiles.to_vec(),
        mover_rack: rack.to_vec(),
        unseen_tally: unseen,
        bag_size,
        score_diff,
        scoreless,
        exchanges: [
            state.players[0].num_exchanges,
            state.players[1].num_exchanges,
        ],
        model: peg.model.clone(),
        opponent_known: opponent_known.to_vec(),
    };
    let choices = endgame::PegBagChoices {
        part: peg.part,
        estimates: peg.estimates,
        cuts: peg.cuts,
        mover_unknown: unknown,
        roots,
    };
    Ok(
        endgame::PegBagProgress::<LEAN>::new_within_of::<S>(game_config, position, choices, None)?
            .ok_or("no memory for the draws")?,
    )
}

// what a pre-endgame's search (pre_endgame_progress's) values for the move
// played alone, as sim add takes one: withdrawn, the turn lost as a play
// challenged off
fn played_roots((play, withdrawn): (&movegen::Play, bool)) -> endgame::PegBagRoots {
    let pass = movegen::Play::Exchange {
        tiles: [][..].into(),
    };
    let play = if withdrawn { pass } else { play.clone() };
    endgame::PegBagRoots::Played(play, withdrawn)
}

// solve a pre-endgame (pre_endgame_progress's) within the limits, going on
// from where its search last stopped; with passes, each pass said as it ends
// (unless quiet): its depth, the time since t0, its best move, its value, and
// how many moves it valued, and how far it has got in how_far
fn solve_pre_endgame<M: movegen::Moves, const LEAN: bool>(
    solver: &mut AnySolver<M, LEAN, true>,
    progress: &mut endgame::PegBagProgress<LEAN>,
    limits: &endgame::Limits,
    (quiet, printer, threads): (bool, Option<&Printer>, usize),
    (passes, first): (Option<Passes<'_>>, &[movegen::Play]),
) -> error::Returns<PreEndgame>
where
    endgame::Arm<LEAN>: Arms<M>,
{
    // a pass's line: its depth (i8::MAX: to the end), its best move, its
    // value, and how many moves it valued
    let say_pass = |depth: i8,
                    best: &movegen::Play,
                    (win_pct, margin): (f64, Option<equity::Equity>),
                    moves: usize| {
        let Some((t0, name, how_far)) = passes else {
            return Ok(());
        };
        say_how_far(how_far, depth)?;
        if quiet {
            return Ok(());
        }
        let margin = margin.map_or_else(|| "-".to_string(), |m| m.to_string());
        let depth = match depth {
            i8::MAX => "the search to the end".to_string(),
            depth => format!("depth {depth}"),
        };
        say_on(
            printer,
            format!(
                "endgame: {depth} finished after {:?}: {}, win% {:.4}, expected game margin {margin}, {moves} {} valued\n",
                t0.elapsed(),
                name(best)?,
                win_pct * 100.0,
                text::plural(&moves, "move", "moves"),
            ),
        )
    };
    let solved = listened(solver, quiet, printer, |solver| match passes {
        Some(_) => solver.resume_peg_reporting(progress, limits, threads, first, |pass| {
            let leader = &pass.leader;
            let value = (leader.win_pct, leader.expected_margin);
            say_pass(pass.depth, &leader.play, value, pass.moves)
        }),
        None => solver.resume_peg(progress, limits, threads, first),
    })?;
    if let Ok(result) = &solved
        && result.exact
        && let Some(best) = &result.best_move
    {
        let value = (result.win_pct, Some(result.expected_margin));
        say_pass(result.depth, best, value, result.moves.len())?;
    }
    let solved = solved.map(|result| PreEndgame {
        best_move: result.best_move,
        win_pct: result.win_pct,
        expected_margin: result.expected_margin,
        exact: result.exact,
    });
    solved.map_err(|unsupported| unsupported.to_string().into())
}

// what a line of a GCG file does: a move, as play takes it; the move before
// taken back as a phony; points to its player after a challenge; that its
// player had no tiles at the end, so the other's rack counts to them; the rack
// its player showed at the end; a player's rack in a game not over (#rack1,
// #rack2), or the side to move's (#incomplete); the points its player lost for
// time, from the final score (below 0 for points given back); the points its
// player lost as a penalty (below 0 for points given); the lexicon the game
// was played with; a player's nickname and full name (#player1, #player2); or
// a note on the line before it
enum GcgKind {
    Play(String),
    Withdraw,
    Bonus(i32),
    Out,
    Shown,
    Rack,
    Incomplete,
    Time(i32),
    Penalty(i32),
    Lexicon(String),
    Player(String, String),
    Note(String),
}

// the start of gcg save's line for a misscore, before the board's score: GCG
// keeps the score as agreed, and this note the score the board makes
const GCG_CORRECT: &str = "#note the correct score is ";

// a line of a GCG file: its number, its player (by the order the players first
// move; for #rackN, where #playerN's nickname moves, else player N), the rack,
// what it does, and the score it gives (its total is not read: totals follow
// the scores)
struct GcgMove {
    line_number: usize,
    player: usize,
    rack: String,
    kind: GcgKind,
    score: i32,
    correct: Option<i32>, // the board's score for the move, if a note gives it
}

// where gcg load reads a game from: a file, a Woogles game (its JSON reply
// holds the GCG text), or a web page that is the GCG text itself
enum GcgSource {
    File(std::path::PathBuf),
    Woogles(String),
    Web(String),
}

// the GCG of a Woogles game or annotated game is posted for by its id
const WOOGLES_GCG_URL: &str = "https://woogles.io/api/game_service.GameMetadataService/GetGCG";

// a cross-tables annotated game's GCG, as plain text, by its number
fn cross_tables_gcg_url(number: &str) -> String {
    format!("https://www.cross-tables.com/annotatedselfgcg.php?u={number}")
}

// the source gcg load names: --woogles ID, --xt N, --url and a Woogles game or
// annotated game link, a cross-tables annotated game link, or any other link
// (fetched as the GCG text), or else a file; none for an N not all digits
fn gcg_source(load: &commands::GcgLoad) -> Option<GcgSource> {
    match load {
        commands::GcgLoad {
            woogles: Some(id), ..
        } => Some(GcgSource::Woogles(id.clone())),
        commands::GcgLoad {
            xt: Some(number), ..
        } => (!number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
            .then(|| GcgSource::Web(cross_tables_gcg_url(number))),
        commands::GcgLoad { url: Some(url), .. } => Some(gcg_source_of(url)),
        commands::GcgLoad { file, .. } => file.clone().map(GcgSource::File),
    }
}

fn gcg_source_of(name: &str) -> GcgSource {
    let Some(rest) = (name.split_once("://"))
        .filter(|(scheme, _)| {
            ["http", "https"]
                .iter()
                .any(|s| scheme.eq_ignore_ascii_case(s))
        })
        .map(|(_, rest)| rest)
    else {
        return GcgSource::File(name.into());
    };
    let split = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = rest[..split].to_ascii_lowercase();
    // the host alone: past a user's name and password, short of a port
    let host = authority.rsplit('@').next().unwrap_or("");
    let host = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    let host = host.strip_prefix("www.").unwrap_or(host);
    let (path, query) = rest[split..]
        .split_once('?')
        .unwrap_or((&rest[split..], ""));
    let path = path.split('#').next().unwrap_or("");
    let query = query.split('#').next().unwrap_or("");
    if host == "woogles.io"
        && let Some(id) = (path
            .strip_prefix("/game/")
            .or_else(|| path.strip_prefix("/anno/")))
        .map(|id| id.trim_end_matches('/'))
        .filter(|id| !id.is_empty() && !id.contains('/'))
        .and_then(|id| unescaped(id, false))
    {
        return GcgSource::Woogles(id);
    }
    if host == "cross-tables.com"
        && path == "/annotated.php"
        && let Some(number) = (query.split('&'))
            .find_map(|pair| pair.strip_prefix("u="))
            .and_then(|number| unescaped(number, true))
            .filter(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
    {
        return GcgSource::Web(cross_tables_gcg_url(&number));
    }
    GcgSource::Web(name.to_string())
}

// a part of a link with its escapes undone once, as a link's reader undoes
// them: each % and two hex digits the byte they stand for, and in a query's
// value (plus), each + a space. None where a % is not followed by two hex
// digits, or the bytes are not UTF-8
fn unescaped(part: &str, plus: bool) -> Option<String> {
    let bytes = part.as_bytes();
    let hex_after = |at: usize| {
        (bytes.get(at + 1..at + 3)).is_some_and(|hex| hex.iter().all(u8::is_ascii_hexdigit))
    };
    if !(0..bytes.len()).all(|at| bytes[at] != b'%' || hex_after(at)) {
        return None;
    }
    let part = if plus {
        part.replace('+', " ")
    } else {
        part.to_string()
    };
    let text = percent_encoding::percent_decode_str(&part)
        .decode_utf8()
        .ok()?;
    Some(text.into_owned())
}
// the tiles and the board the rules played by are made of, as preset show
// writes them
pub type PresetParts = (game_config::PartSource, game_config::PartSource);

fn first_parts() -> PresetParts {
    let named = |name: &str| game_config::PartSource::Name(name.into());
    (named("english"), named("standard"))
}

// whether the preset the options name, if they name one, flips coordinates
pub fn preset_flipped_of(game: &crate::game_args::GameArgs) -> error::Returns<Option<bool>> {
    Ok(match (&game.preset_file, &game.preset) {
        (Some(file), _) => {
            let text = std::fs::read_to_string(file).map_err(|e| {
                error::new(format!(
                    "{} is not a readable file: {e}",
                    error::ShellWord(file)
                ))
            })?;
            Some(game_config::preset_file_flipped(&text)?.unwrap_or(false))
        }
        (None, Some(_)) => Some(false),
        (None, None) => None,
    })
}

// those of the rules a program's options make
pub fn preset_parts_of(game: &crate::game_args::GameArgs) -> error::Returns<PresetParts> {
    preset_parts_on(game, &first_parts())
}

// the tiles and the board of the game preset's options make, as
// make_game_config_on makes it: those of the preset named (a bundled one's by
// their names, a file's as it names them, read from disk), else those given,
// each replaced by its option
fn preset_parts_on(
    game: &crate::game_args::GameArgs,
    given: &PresetParts,
) -> error::Returns<PresetParts> {
    let named = |name: &str| game_config::PartSource::Name(name.to_owned());
    let (mut tiles, mut board) = match (&game.preset_file, &game.preset) {
        (Some(file), _) => {
            let text = std::fs::read_to_string(file).map_err(|e| {
                error::new(format!(
                    "{} is not a readable file: {e}",
                    error::ShellWord(file)
                ))
            })?;
            game_config::preset_file_parts(file, &text)?
        }
        (None, Some(name)) => {
            let (tiles, board) = game_config::bundled_parts(name);
            (named(tiles), named(board))
        }
        (None, None) => given.clone(),
    };
    let part = |name: &Option<String>, file: &Option<std::path::PathBuf>| match (file, name) {
        (Some(file), _) => Some(game_config::PartSource::File(file.clone())),
        (None, Some(name)) => Some(named(name)),
        (None, None) => None,
    };
    if let Some(given) = part(&game.tiles, &game.tiles_file) {
        tiles = given;
    }
    if let Some(given) = part(&game.board, &game.board_file) {
        board = given;
    }
    Ok((tiles, board))
}

// the file a path names, its whole path with links followed, to tell whether
// two paths name the same file; none while there is no such file
fn file_named(path: &std::path::Path) -> Option<std::path::PathBuf> {
    std::fs::canonicalize(path).ok()
}

// the path a file is written at, whole (whole_file::write_whole): with
// replace, the file its links lead to, so that a link written over still names
// the file written; else the path itself, a new file
fn path_to_write(path: std::path::PathBuf, replace: bool) -> std::path::PathBuf {
    match replace {
        true => std::fs::canonicalize(&path).unwrap_or(path),
        false => path,
    }
}

// the GCG file's bytes, read or fetched; a fetch failing is an error line, and
// so is stop raised before the site answers (fetched_unless)
fn gcg_bytes(
    program: &'static str,
    source: &GcgSource,
    stop: &std::sync::atomic::AtomicBool,
) -> error::Returns<Vec<u8>> {
    // a generic name, and no limit on the time a site takes: a fetch waits as
    // long as it does; Woogles says why it gives no game in the reply of a
    // failing status, so that status is read as a reply there
    let agent = move |status_as_error| {
        ureq::Agent::config_builder()
            .user_agent(format!("{program}-shell"))
            .http_status_as_error(status_as_error)
            .build()
            .new_agent()
    };
    match source {
        GcgSource::File(path) => Ok(std::fs::read(path)?),
        GcgSource::Web(url) => {
            let fetching = url.clone();
            fetched_unless(stop, url, move || {
                (agent(true).get(&fetching).call())
                    .and_then(|mut reply| reply.body_mut().read_to_vec())
            })?
            .map_err(|err| format!("{url}: {err}").into())
        }
        GcgSource::Woogles(id) => {
            let body = serde_json::json!({ "gameId": id }).to_string();
            let (status, reply) = fetched_unless(stop, &format!("woogles {id}"), move || {
                (agent(false).post(WOOGLES_GCG_URL))
                    .header("Content-Type", "application/json")
                    .send(body)
                    .and_then(|mut reply| Ok((reply.status(), reply.body_mut().read_to_string()?)))
            })?
            .map_err(|err| format!("woogles {id}: {err}"))?;
            let json = serde_json::from_str::<serde_json::Value>(&reply).unwrap_or_default();
            match (json["gcg"].as_str(), json["message"].as_str()) {
                (Some(gcg), _) => Ok(gcg.as_bytes().to_vec()),
                (None, Some(message)) => Err(format!("woogles {id}: {status}, {message}").into()),
                (None, None) => Err(format!("woogles {id}: {status}, {}", reply.trim()).into()),
            }
        }
    }
}

// the wakers of the waits on a stop flag, each kept under its flag's address
// while it waits: raising a flag through raise wakes its waits at once
type Wakers = std::sync::Mutex<Vec<(usize, Box<dyn Fn() + Send>)>>;
static WAKERS: Wakers = std::sync::Mutex::new(Vec::new());

// raise a stop flag and wake whatever waits on it
pub fn raise(stop: &std::sync::atomic::AtomicBool) {
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let at = std::ptr::from_ref(stop).addr();
    if let Ok(wakers) = WAKERS.lock() {
        for (_, wake) in wakers.iter().filter(|(of, _)| *of == at) {
            wake();
        }
    }
}

// what a fetch's wait hears: the fetch's answer, or its stop flag raised
enum Heard<T> {
    Fetched(T),
    Stopped,
}

// fetch on a thread of its own and wait for its answer, unless stop is raised
// first (by raise): then say so and leave the fetch to end with its socket
fn fetched_unless<T: Send + 'static>(
    stop: &std::sync::atomic::AtomicBool,
    what: &str,
    fetch: impl FnOnce() -> T + Send + 'static,
) -> error::Returns<T> {
    let (sent, heard) = std::sync::mpsc::channel();
    let at = std::ptr::from_ref(stop).addr();
    let waker = sent.clone();
    WAKERS
        .lock()
        .map_err(|_| "the stop wakers are poisoned")?
        .push((
            at,
            Box::new(move || {
                // the wait may have ended already
                waker.send(Heard::Stopped).ok();
            }),
        ));
    let forget = || {
        if let Ok(mut wakers) = WAKERS.lock()
            && let Some(i) = wakers.iter().position(|(of, _)| *of == at)
        {
            drop(wakers.swap_remove(i));
        }
    };
    if let Err(e) = std::thread::Builder::new().spawn(move || {
        // with the line stopped, no one waits to hear it
        sent.send(Heard::Fetched(fetch())).ok();
    }) {
        forget();
        return Err(e.into());
    }
    // a flag raised before the waker was kept is seen here
    let heard = if stop.load(std::sync::atomic::Ordering::SeqCst) {
        Ok(Heard::Stopped)
    } else {
        heard.recv()
    };
    forget();
    match heard {
        Ok(Heard::Fetched(fetched)) => Ok(fetched),
        Ok(Heard::Stopped) => Err(format!("{what}: stopped before the site answered").into()),
        Err(_) => Err(format!("{what}: the fetch failed").into()),
    }
}

// decode a GCG file's text: ISO 8859-1 (one character per byte) where it
// declares that; else, whatever it declares, UTF-8 if it is valid UTF-8, else
// ISO 8859-1. A UTF-8 byte order mark at the start is dropped first, or the #
// line it is on would not read as one
fn gcg_decode(bytes: &[u8]) -> error::Returns<String> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let latin1 = bytes.iter().map(|&b| char::from(b)).collect::<String>();
    let declared = text::lines(&latin1).find_map(|line| {
        let mut words = line.split_whitespace();
        (words.next() == Some("#character-encoding"))
            .then(|| words.next().unwrap_or("").to_ascii_uppercase())
    });
    match declared.as_deref() {
        Some("ISO-8859-1") => Ok(latin1),
        _ => Ok(String::from_utf8(bytes.to_vec()).unwrap_or(latin1)),
    }
}

// read a GCG file's moves (a rack left empty is one no one saw), phonies taken
// back, challenge bonuses, the racks its end counts, time penalties, the racks
// of a game not over (#rack1 and #rack2, for the players #player1 and #player2
// give, and #incomplete, for the side to move), the players' nicknames and
// full names, a move's score as the board makes it (the note after a
// misscore), the lexicon, and every other note (with the lines after it that
// are neither a pragma nor a move, as more of it), skipping every other # line
fn gcg_moves(text: &str) -> error::Returns<Vec<GcgMove>> {
    let mut moves = Vec::new();
    // each player as the move lines name them, and the line they first moved
    let mut players = Vec::<(String, usize)>::new();
    let mut nicknames = vec![None, None];
    let mut note_open = false;
    for (line_number, line) in (1..).zip(text::lines(text)) {
        let fail = |what: &str| {
            format!(
                "line {line_number}: {what}: {line}",
                line = error::Quoted(&line)
            )
        };
        if line.starts_with('#') {
            note_open = false;
            let pragma = line.trim_end();
            if let Some(correct) = pragma.strip_prefix(GCG_CORRECT)
                && let Ok(correct) = correct.parse()
            {
                let played = moves
                    .iter_mut()
                    .rev()
                    .find(|m: &&mut GcgMove| matches!(m.kind, GcgKind::Play(_)));
                played.ok_or_else(|| fail("no move before"))?.correct = Some(correct);
                continue;
            }
            let words = pragma.split_whitespace().collect::<Vec<_>>();
            match words.as_slice() {
                [pragma, nickname, full @ ..]
                    if let Some(n) = (pragma.strip_prefix("#player"))
                        .and_then(|n| n.parse::<usize>().ok())
                        .filter(|&n| n >= 1) =>
                {
                    let player = n - 1;
                    if nicknames.len() <= player {
                        nicknames.resize(n, None);
                    }
                    nicknames[player] = Some(nickname.to_string());
                    moves.push(GcgMove {
                        line_number,
                        player,
                        rack: String::new(),
                        kind: GcgKind::Player(nickname.to_string(), full.join(" ")),
                        score: 0,
                        correct: None,
                    });
                    continue;
                }
                ["#incomplete", tiles] => {
                    moves.push(GcgMove {
                        line_number,
                        player: 0,
                        rack: tiles.to_string(),
                        kind: GcgKind::Incomplete,
                        score: 0,
                        correct: None,
                    });
                    continue;
                }
                ["#lexicon", name, ..] => {
                    moves.push(GcgMove {
                        line_number,
                        player: 0,
                        rack: String::new(),
                        kind: GcgKind::Lexicon(name.to_string()),
                        score: 0,
                        correct: None,
                    });
                    continue;
                }
                _ => {}
            }
            let rack = pragma.strip_prefix("#rack").map(str::split_whitespace);
            let (player, rack, kind) = match rack {
                Some(mut tokens) => {
                    let n = tokens.next().and_then(|n| n.parse::<usize>().ok());
                    let Some(player) = n.and_then(|n| n.checked_sub(1)) else {
                        continue;
                    };
                    // a rack of one word; any other is skipped, as a pragma
                    // this does not read is
                    match (tokens.next(), tokens.next()) {
                        (Some(rack), None) => (player, rack, GcgKind::Rack),
                        _ => continue,
                    }
                }
                None => match pragma.strip_prefix("#note") {
                    Some(text) if text.is_empty() || text.starts_with(char::is_whitespace) => {
                        (0, "", GcgKind::Note(text.trim_start().to_string()))
                    }
                    _ => continue,
                },
            };
            note_open = matches!(kind, GcgKind::Note(_));
            moves.push(GcgMove {
                line_number,
                player,
                rack: rack.to_string(),
                kind,
                score: 0,
                correct: None,
            });
            continue;
        }
        let Some(rest) = line.strip_prefix('>') else {
            let more = line.trim();
            if let (
                true,
                Some(GcgMove {
                    kind: GcgKind::Note(note),
                    ..
                }),
            ) = (note_open, moves.last_mut())
                && !more.is_empty()
            {
                if !note.is_empty() {
                    note.push('\n');
                }
                note.push_str(more);
            }
            continue;
        };
        note_open = false;
        let (player, rest) = rest.split_once(':').ok_or_else(|| fail("no colon"))?;
        let player = match players.iter().position(|(p, _)| p == player) {
            Some(player) => player,
            None => {
                players.push((player.to_string(), line_number));
                players.len() - 1
            }
        };
        let mut tokens = rest.split_whitespace().collect::<Vec<_>>();
        // a rack left empty: the line starts where the rack would end, at a
        // coordinate, an exchange or a pass, a phony taken back, or a bonus
        if let Some(first) = tokens.first()
            && (first.starts_with('-') && tokens.len() <= 3
                || is_coordinate(first)
                || ["(challenge)", "(time)", "(penalty)"].contains(first))
        {
            tokens.insert(0, "_");
        }
        let (rack, kind, score, _total) = match tokens.as_slice() {
            [rack, "(time)", score, total] => {
                let lost = score
                    .parse::<i32>()
                    .ok()
                    .and_then(i32::checked_neg)
                    .ok_or_else(|| fail("no score"))?;
                (*rack, GcgKind::Time(lost), *score, *total)
            }
            [rack, "(penalty)", score, total] => {
                let lost = score
                    .parse::<i32>()
                    .ok()
                    .and_then(i32::checked_neg)
                    .ok_or_else(|| fail("no score"))?;
                (*rack, GcgKind::Penalty(lost), *score, *total)
            }
            [rack @ .., "(challenge)", score, total] if rack.len() < 2 => {
                let bonus = score.parse().map_err(|_| fail("no score"))?;
                let rack = rack.first().copied().unwrap_or("");
                (rack, GcgKind::Bonus(bonus), *score, *total)
            }
            [counted, score, total] if counted.starts_with('(') && counted.ends_with(')') => {
                let rack = &counted[1..counted.len() - 1];
                (rack, GcgKind::Out, *score, *total)
            }
            [rack, counted, score, total] if counted.starts_with('(') => {
                (*rack, GcgKind::Shown, *score, *total)
            }
            [rack, coord, word, score, total] => (
                *rack,
                GcgKind::Play(format!("{coord} {word}")),
                *score,
                *total,
            ),
            [rack, "--", score, total] => (*rack, GcgKind::Withdraw, *score, *total),
            [rack, "-", score, total] => (*rack, GcgKind::Play("pass".into()), *score, *total),
            [rack, exch, score, total] if exch.starts_with('-') => (
                *rack,
                GcgKind::Play(format!("exch {}", &exch[1..])),
                *score,
                *total,
            ),
            _ => return Err(fail("not a move this reads").into()),
        };
        moves.push(GcgMove {
            line_number,
            player,
            rack: rack.to_string(),
            kind,
            score: score.parse().map_err(|_| fail("no score"))?,
            correct: None,
        });
    }
    // the player of #rackN or #playerN: the player where #playerN's nickname
    // first moved, else the player the other nickname did not move in, else
    // player N
    let moved = |player: usize| {
        let nickname = nicknames[player].as_ref()?;
        players.iter().position(|(p, _)| p == nickname)
    };
    for gcg_move in moves.iter_mut() {
        let player = gcg_move.player;
        // (the other nickname's own player, of two)
        if matches!(gcg_move.kind, GcgKind::Rack | GcgKind::Player(..))
            && player < nicknames.len()
            && (player < 2 || nicknames.len() > 2)
        {
            gcg_move.player = moved(player)
                .or_else(|| {
                    (nicknames.len() == 2)
                        .then(|| moved(1 - player).and_then(|player| 1usize.checked_sub(player)))
                        .flatten()
                })
                .unwrap_or(player);
        }
    }
    // a player no #playerN line names is named by its move lines, with no full
    // name, where that name is one a nickname can be (one word, not starting
    // with # or >)
    let named_players = nicknames.len();
    for (at, (player, line_number)) in players.into_iter().enumerate().take(named_players) {
        let named = moves
            .iter()
            .any(|gcg_move| gcg_move.player == at && matches!(gcg_move.kind, GcgKind::Player(..)));
        if !named
            && !player.is_empty()
            && !player.contains(char::is_whitespace)
            && !player.starts_with(['#', '>'])
        {
            moves.push(GcgMove {
                line_number,
                player: at,
                rack: String::new(),
                kind: GcgKind::Player(player, String::new()),
                score: 0,
                correct: None,
            });
        }
    }
    Ok(moves)
}

// whether a word is a number and letters, in either order: a place in a GCG
// line, where a rack may be of digits, and x is a sign
fn is_coordinate(word: &str) -> bool {
    let number = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    let letters = |part: &str| {
        !part.is_empty() && part != "x" && part.bytes().all(|b| b.is_ascii_alphabetic())
    };
    let digits_first = word.starts_with(|c: char| c.is_ascii_digit());
    let at = (word.find(|c: char| c.is_ascii_digit() != digits_first)).unwrap_or(word.len());
    let (first, second) = word.split_at(at);
    match digits_first {
        true => number(first) && letters(second),
        false => letters(first) && number(second),
    }
}

// the text of a line of quote: the rest of it after quote and the spaces after
// that, as typed; none for any other line
pub fn quote_text(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("quote")?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then(|| rest.trim_start())
}

// words as a line holds them for the shell to split back into them, a space
// between them: each as it is where every byte is a letter, a digit, or one of
// _-./,:+@%=, else quoted as error::ShellWord quotes it
pub fn line_of(words: &[String]) -> String {
    use std::fmt::Write as _;
    let mut line = String::new();
    for word in words {
        if !line.is_empty() {
            line.push(' ');
        }
        let plain = |b: u8| b.is_ascii_alphanumeric() || b"_-./,:+@%=".contains(&b);
        if !word.is_empty() && word.bytes().all(plain) {
            line.push_str(word);
        } else {
            write!(line, "{}", error::ShellWord(word)).ok();
        }
    }
    line
}

// a line's words, each in a String kept for the next line's (more kept than in
// use, the rest spare), so that a line rewritten reuses their room
pub struct LineWords {
    words: Vec<String>,
    len: usize,
}

impl LineWords {
    // the LineWords holding nothing
    pub fn empty() -> Self {
        Self {
            words: Vec::new(),
            len: 0,
        }
    }
}

impl LineWords {
    pub fn clear(&mut self) {
        self.len = 0;
    }

    // the next word, empty, its room kept from before
    pub fn next_word(&mut self) -> &mut String {
        if self.len == self.words.len() {
            self.words.push(String::new());
        }
        self.len += 1;
        let word = &mut self.words[self.len - 1];
        word.clear();
        word
    }

    pub fn push(&mut self, word: &str) {
        self.next_word().push_str(word);
    }

    pub fn words(&self) -> &[String] {
        &self.words[..self.len]
    }
}

// each player's nickname and full name until set otherwise: pN and player N
// for player N
fn player_name(at: usize) -> (String, String) {
    (format!("p{}", at + 1), format!("player {}", at + 1))
}

// an error message, prefixed with the number of the GCG line it is about
fn on_line(line_number: usize, what: impl std::fmt::Display) -> String {
    format!("line {line_number}: {what}")
}

// a rack as GCG writes it: its tiles, or for a player given, the known tiles
// and an _ for each of the rest of a full rack (none past full)
fn rack_text(
    (game_config, alphabet): (&game_config::GameConfig, &alphabet::Alphabet),
    given: bool,
    known: &[u8],
    held: &[u8],
) -> String {
    if !given {
        return alphabet.fmt_rack(held).to_string();
    }
    let rest = (game_config.rack_size() as usize).saturating_sub(known.len());
    format!("{}{}", alphabet.fmt_rack(known), "_".repeat(rest))
}

// a rack counted at the end of the game, as GCG writes it: its player; whether
// that player went out, counting the other's rack (its points gained), or lost
// its own (its points lost); the tiles counted; and their points
struct EndRack {
    player: usize,
    out: bool,
    tiles: Vec<u8>,
    points: i32,
}

impl EndRack {
    // as GCG writes it after the rack its player holds: (S) +2 going out,
    // (AEI) -3 a rack lost
    fn text(&self, alphabet: &alphabet::Alphabet) -> String {
        let sign = if self.out { '+' } else { '-' };
        format!("({}) {sign}{}", alphabet.fmt_rack(&self.tiles), self.points)
    }
}

// a game being replayed from its seed: its state; by player, whether its rack
// is given (as its last move's was, or before its first move, as that move's
// or the player's); and by player, the tiles of its rack that were typed (a
// rack set, and what moves left of it), which setting another player's rack
// never takes, unlike a tile the shell drew
struct Replay {
    state: game_state::GameState,
    given: Vec<bool>,
    typed: Vec<Vec<u8>>,
}

impl Replay {
    // play a turn's move, or count it as challenged off if it was taken back;
    // then give its bonus and its misscore to its mover, and take its
    // penalties off their players
    fn play_turn<S: play_scorer::Scores>(
        &mut self,
        game_config: &game_config::GameConfig,
        rng: &mut GameRng,
        turn: &Turn,
    ) -> error::Returns<()> {
        if turn.withdrawn() {
            self.state.challenged_off(game_config);
        } else {
            self.hold_hidden(turn)?;
            self.state.play_of::<S, _>(game_config, rng, &turn.play)?;
        }
        let state = &mut self.state;
        let mover = state.turn as usize;
        let adjust = if turn.withdrawn() { 0 } else { turn.adjust() };
        let scaled = |points| equity::Points::new(points).checked_scaled();
        state.players[mover].score = scaled(turn.bonus().unwrap_or(0))
            .and_then(|bonus| state.players[mover].score.checked_add(bonus))
            .and_then(|score| score.checked_add(scaled(adjust)?))
            .ok_or("score overflow")?;
        for (at, player) in state.players.iter_mut().enumerate() {
            let lost = turn.penalty(at);
            player.score = scaled(lost)
                .and_then(|lost| player.score.checked_sub(lost))
                .ok_or("score overflow")?;
        }
        Ok(())
    }

    // finish a move once it is played (held is how many tiles its mover held
    // before it): what the mover typed and kept stays typed; a player given
    // drew nothing anyone saw, so what it drew goes back in the bag and it
    // keeps its leave; then the racks set after it apply. A challenge of it
    // that lost the game ended the game, with the scores as they are. Else the
    // game is over if it was declared over (end), if a dealt mover placed
    // tiles and the bag left them none, or after the variant's scoreless
    // turns; then the tiles left count, as end_racks counts them. (What time
    // cost each player comes off after, by the time of every move:
    // final_after_time.)
    fn end_of_turn(
        &mut self,
        game_config: &game_config::GameConfig,
        turn: &Turn,
        held: usize,
    ) -> error::Returns<Option<Vec<i32>>> {
        let state = &mut self.state;
        let mover = state.turn as usize;
        let (placed, used) = match &*turn.played() {
            movegen::Play::Place { word, .. } => (true, word.iter().filter(|&&t| t != 0).count()),
            // after an exchange of tiles no one saw, nothing of the rack is
            // known
            movegen::Play::Exchange { tiles } if turn.hidden && !tiles.is_empty() => (false, held),
            movegen::Play::Exchange { tiles } => (false, tiles.len()),
        };
        let out = placed && !turn.given && state.players[mover].rack.is_empty();
        let rack = &mut state.players[mover].rack;
        let leave = held.saturating_sub(used).min(rack.len());
        keep_typed(&mut self.typed[mover], &rack[..leave]);
        if turn.given {
            let drawn = rack.split_off(leave);
            state.bag.return_tiles(&drawn);
        }
        let shown = turn.shown();
        self.type_racks(&shown, game_config.rack_size() as usize)?;
        let state = &self.state;
        if turn.loser().is_none()
            && !turn.ended()
            && !out
            && !state.scoreless_turns_ended(game_config)
        {
            return Ok(None);
        }
        let mut final_scores = state
            .players
            .iter()
            .map(|p| p.score.raw())
            .collect::<Vec<_>>();
        for rack in self.end_racks(game_config, turn)? {
            let points = if rack.out { rack.points } else { -rack.points };
            let score = &mut final_scores[rack.player];
            *score = (equity::Points::new(points).checked_scaled())
                .and_then(|points| score.checked_add(points.raw()))
                .ok_or("score overflow")?;
        }
        Ok(Some(final_scores))
    }

    // the racks counted at the end of the game, once the turn that ended it is
    // finished (end_of_turn), in player order: a player with none (dealt, or
    // set to none) counts twice the other's, and the other loses nothing;
    // otherwise each player loses their own (where going out does not double,
    // the other loses theirs as the player with none gains it once). A
    // challenge that lost the game counts none.
    fn end_racks(
        &self,
        game_config: &game_config::GameConfig,
        turn: &Turn,
    ) -> error::Returns<Vec<EndRack>> {
        let mut racks = Vec::new();
        if turn.loser().is_some() {
            return Ok(racks);
        }
        let players = &self.state.players;
        let shown = turn.shown();
        let set_none = |player| shown.iter().any(|(s, t)| *s == player && t.is_empty());
        let none = (0..players.len()).find(|&player| {
            players[player].rack.is_empty() && (!self.given[player] || set_none(player))
        });
        let alphabet = game_config.alphabet();
        let doubles = game_state::going_out_doubles(game_config, players.len());
        for (at, player) in players.iter().enumerate() {
            if none == Some(at) {
                let others = (players.iter().enumerate())
                    .filter(|&(other, _)| other != at)
                    .flat_map(|(_, other)| other.rack.iter().copied())
                    .collect::<Vec<_>>();
                racks.push(EndRack {
                    player: at,
                    out: true,
                    points: (alphabet.rack_score(&others).raw())
                        .checked_mul(if doubles { 2 } else { 1 })
                        .ok_or("score overflow")?,
                    tiles: others,
                });
            } else if (none.is_none() || !doubles) && !player.rack.is_empty() {
                racks.push(EndRack {
                    player: at,
                    out: false,
                    tiles: player.rack.clone(),
                    points: alphabet.rack_score(&player.rack).raw(),
                });
            }
        }
        Ok(racks)
    }

    // set racks, in any order, each then counted as typed: each rack's tiles
    // go back in the bag first, then each new tile is taken from the bag, or
    // else from a rack that is not being set and holds a copy no one typed
    // (that rack drawing a replacement while the bag has one); never a typed
    // tile. Then, with the bag empty once the racks not set are full (it holds
    // no more than they lack of full racks, full tiles each), those racks hold
    // the rest of the unseen tiles at once, a rack given too
    fn type_racks(&mut self, shown: &[(usize, Vec<u8>)], full: usize) -> error::Returns<()> {
        for (player, _) in shown {
            let rack = std::mem::take(&mut self.state.players[*player].rack);
            self.state.bag.return_tiles(&rack);
            self.typed[*player].clear();
        }
        for (player, tiles) in shown {
            for &tile in tiles {
                self.take_tile(shown, tile)?;
                self.state.players[*player].rack.push(tile);
            }
            self.typed[*player].clone_from(tiles);
        }
        let other = |player: &usize| !shown.iter().any(|(set, _)| set == player);
        let players = &mut self.state.players;
        let lack = ((0..players.len()).filter(other))
            .map(|player| full.saturating_sub(players[player].rack.len()))
            .sum::<usize>();
        if !self.state.bag.is_empty() && self.state.bag.len() <= lack {
            for player in (0..players.len()).filter(other) {
                (self.state.bag).replenish(&mut players[player].rack, full, player);
            }
        }
        Ok(())
    }

    // take a tile out of the bag, or else out of a rack (not one of these)
    // holding a copy no one typed (more copies than were typed: one the shell
    // drew, or of a rack given, one it was handed as the bag emptied), which
    // draws a replacement while the bag has one: a typed tile outweighs one
    // the shell drew, even with none left to draw
    fn take_tile(&mut self, not: &[(usize, Vec<u8>)], tile: u8) -> error::Returns<()> {
        let state = &mut self.state;
        if state.bag.remove_tile(tile).is_some() {
            return Ok(());
        }
        let count = |tiles: &[u8]| tiles.iter().filter(|&&t| t == tile).count();
        let other = (0..state.players.len())
            .filter(|&player| !not.iter().any(|(set, _)| *set == player))
            .find(|&player| count(&state.players[player].rack) > count(&self.typed[player]));
        let Some(other) = other else {
            return Err("those tiles are not all unseen".into());
        };
        let rack = &mut state.players[other].rack;
        let at = rack
            .iter()
            .rposition(|&t| t == tile)
            .ok_or("no such tile")?;
        rack.swap_remove(at);
        let held = rack.len() + 1;
        state
            .bag
            .replenish(&mut state.players[other].rack, held, other);
        Ok(())
    }

    // the side to move given exactly these tiles, a full rack full tiles
    fn give_rack(&mut self, rack: &[u8], full: usize) -> error::Returns<()> {
        let mover = self.state.turn as usize;
        self.type_racks(&[(mover, rack.to_vec())], full)
    }

    // ready the mover's rack before their move, by the move's kind: the tiles
    // given for it, if any; else a player dealt draws a full rack, and a
    // player given holds what it was known to hold (of a rack dealt before,
    // what was typed). Returns how many tiles that is.
    fn ready_rack(
        &mut self,
        game_config: &game_config::GameConfig,
        turn: &Turn,
    ) -> error::Returns<usize> {
        let mover = self.state.turn as usize;
        if turn.given && !self.given[mover] {
            self.forget_drawn(mover);
        }
        self.given[mover] = turn.given;
        match &turn.rack {
            Some(rack) => self.give_rack(rack, game_config.rack_size() as usize)?,
            None if !turn.given => top_up(game_config, &mut self.state, mover),
            None => {}
        }
        Ok(self.state.players[mover].rack.len())
    }

    // an exchange of tiles no one saw takes its tiles from the bag onto its
    // mover's rack, the rack being only what was known of it
    fn hold_hidden(&mut self, turn: &Turn) -> error::Returns<()> {
        let (true, movegen::Play::Exchange { tiles }) = (turn.hidden, &turn.play) else {
            return Ok(());
        };
        let mover = self.state.turn as usize;
        let not = [(mover, Vec::new())];
        for &tile in tiles.iter() {
            self.take_tile(&not, tile)?;
            self.state.players[mover].rack.push(tile);
        }
        Ok(())
    }

    fn forget_drawn(&mut self, player: usize) {
        let mut drawn = std::mem::take(&mut self.state.players[player].rack);
        let mut known = self.typed[player].clone();
        keep_typed(&mut known, &drawn);
        for tile in &known {
            if let Some(at) = drawn.iter().position(|t| t == tile) {
                drawn.swap_remove(at);
            }
        }
        self.state.bag.return_tiles(&drawn);
        self.state.players[player].rack = known;
    }
}

// a player's rack as show prints it (Session::rack_text): its tiles, or an _
// for each when they are hidden; padded as a str is
struct RackShown<'a> {
    hidden: bool,
    alphabet: &'a alphabet::Alphabet,
    rack: &'a [u8],
}

impl std::fmt::Display for RackShown<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write as _;
        if !self.hidden {
            return self.alphabet.fmt_rack(self.rack).fmt(f);
        }
        let pad = f.width().unwrap_or(0).saturating_sub(self.rack.len());
        let (before, after) = match f.align() {
            Some(std::fmt::Alignment::Right) => (pad, 0),
            Some(std::fmt::Alignment::Center) => (pad / 2, pad - pad / 2),
            _ => (0, pad),
        };
        let fill = f.fill();
        for _ in 0..before {
            f.write_char(fill)?;
        }
        for _ in self.rack {
            f.write_char('_')?;
        }
        for _ in 0..after {
            f.write_char(fill)?;
        }
        Ok(())
    }
}

// the typed tiles a leave still holds, in place: when a move used a copy of a
// tile, a drawn copy is taken to have gone first
fn keep_typed(typed: &mut Vec<u8>, leave: &[u8]) {
    // the leave's copies of each tile not yet matched to a typed one
    let mut spare = [0usize; 1 << u8::BITS];
    for &tile in leave {
        spare[tile as usize] += 1;
    }
    typed.retain(|&tile| {
        let left = &mut spare[tile as usize];
        let kept = *left > 0;
        *left -= kept as usize;
        kept
    });
}

// whether a leave is all among the tiles unseen (a count a letter), counted
// off in left
fn among_unseen(leave: &[u8], unseen: &[u8], left: &mut Vec<u8>) -> bool {
    left.clear();
    left.extend_from_slice(unseen);
    leave
        .iter()
        .all(|&tile| match left.get_mut(usize::from(tile)) {
            Some(count) if *count > 0 => {
                *count -= 1;
                true
            }
            _ => false,
        })
}

// draw a dealt rack up to full from the bag (never past full)
fn top_up(game_config: &game_config::GameConfig, state: &mut game_state::GameState, player: usize) {
    let full = game_config.rack_size() as usize;
    state
        .bag
        .replenish(&mut state.players[player].rack, full, player);
}

// a rack known to hold these tiles, plus whatever a move needs that they lack
// (a blank as 0)
fn completed(known: &[u8], needed: &[u8]) -> Vec<u8> {
    let mut rack = known.to_vec();
    let mut spare = known.to_vec();
    for &tile in needed {
        match spare.iter().position(|&t| t == tile) {
            Some(at) => {
                spare.swap_remove(at);
            }
            None => rack.push(tile),
        }
    }
    rack
}

// the terminal's columns (high half) and rows (low half) as the last line was
// typed, 0 when not known (not a terminal)
pub static TERMINAL_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// a time given in seconds, as a sleep or a timeout takes it
pub fn seconds_of(seconds: f64) -> error::Returns<std::time::Duration> {
    Ok(std::time::Duration::try_from_secs_f64(seconds)?)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    // solve the side to move's endgame, on a solver take_endgame_solver gave
    // for this state, within the limits: returns what it found, and the
    // solver's best line can be read
    fn solve_endgame<const TWO_PLAYERS: bool>(
        solver: &mut AnySolver<movegen::KurniaMoveGenerator, false, TWO_PLAYERS>,
        state: &game_state::GameState,
        limits: &endgame::Limits,
        quiet: bool,
        printer: Option<&Printer>,
    ) -> error::Returns<endgame::Solved> {
        listened(solver, quiet, printer, |solver| {
            solver.solve_within(state.turn, limits, &mut None)
        })
    }

    impl Session {
        // the tests' own reckoning, a solve of its own after the move, of what
        // the side to move gains from state (its bag empty) by a move they
        // played, as sim add takes one, and how far its solve saw: its points
        // (a bonus with them; withdrawn, none, its turn lost as a play
        // challenged off), less what the other gains from where it leaves the
        // game, solved within the limits. Where the endgame's solve ends a
        // line there, so does this: the mover's last tile placed gains twice
        // the other's rack; a pass, or a play challenged off where the rules
        // count it as one, answering a pass, or a scoreless turn the rules end
        // the game on, gains the other's rack less the mover's. Of two players
        fn played_endgame(
            &mut self,
            state: &game_state::GameState,
            (play, withdrawn): &(movegen::Play, bool),
            limits: &endgame::Limits,
            printer: Option<&Printer>,
        ) -> error::Returns<(Option<equity::Equity>, String)> {
            if state.players.len() != 2 {
                return Err("a move played is valued with two players".into());
            }
            let game_config = &self.game_config.clone();
            let mover = state.turn as usize;
            let mut after = state.clone();
            if *withdrawn {
                after.challenged_off(game_config);
            } else {
                after.play(game_config, &mut GameRng::seed_from_u64(0), play)?;
            }
            let points = (after.players[mover].score)
                .checked_sub(state.players[mover].score)
                .ok_or("score overflow")?;
            let rack = |player: usize| {
                game_config
                    .alphabet()
                    .scaled_rack_score(&after.players[player].rack)
            };
            let (mine, theirs) = (rack(mover), rack(1 - mover));
            let placed = matches!(play, movegen::Play::Place { .. }) && !withdrawn;
            let pass = !withdrawn || game_config.challenges_are_passes();
            let end = if placed {
                (after.players[mover].rack.is_empty()).then(|| theirs.checked_add(theirs))
            } else {
                ((pass && state.pass_turns > 0) || after.scoreless_turns_ended(game_config))
                    .then(|| theirs.checked_sub(mine))
            };
            if let Some(end) = end {
                let gains = end.and_then(|end| points.checked_add(end));
                return Ok((Some(gains.ok_or("score overflow")?), "exactly".to_string()));
            }
            after.next_turn()?;
            let mut solver = self.take_endgame_solver::<true>(&after, false)?;
            let solved = solve_endgame(&mut solver, &after, limits, self.quiet, printer);
            self.keep_endgame_solver(solver)?;
            let solved = solved?;
            let gains = (solved.value)
                .map(|reply| points.checked_sub(reply).ok_or("score overflow"))
                .transpose()?;
            Ok((gains, how_solved(&solved, 1)))
        }
    }

    // a session's log, as a list of its lines
    pub fn log_of(session: &Session) -> Vec<String> {
        session.log.lines().map(str::to_string).collect()
    }

    // a simmer bot of so many iterations that solves once the bag is empty
    fn sim_bot(iters: u64) -> move_picker::BotArgs {
        move_picker::BotArgs {
            picker: move_picker::PlayerPicker::Simmer,
            iters,
            endgame: Some(move_picker::EndPicker::Solve),
            ..move_picker::BotArgs::hasty()
        }
    }
    use crate::build;

    // every two- and three-letter word of A, E, and T
    pub(super) fn tiny_lexicon() -> kwg::Kwg<kwg::Node24> {
        const LETTERS: [u8; 3] = [1, 5, 20];
        let mut words = Vec::new();
        for &a in &LETTERS {
            for &b in &LETTERS {
                words.push([a, b][..].into());
                for &c in &LETTERS {
                    words.push([a, b, c][..].into());
                }
            }
        }
        words.sort_unstable();
        let bytes = build::build_big(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&bytes).unwrap()
    }

    pub fn session() -> Session {
        session_printing_to(game_config::make_english_game_config(), None)
    }

    // the english rules with a bag of only the tiles the tiny lexicon spells
    // and the blanks, 29 tiles: a question that deals the opponent each rack
    // the tiles unseen make (threats, infer) deals some dozens of racks, not
    // the millions a whole bag deals
    fn small_bag_rules() -> game_config::GameConfig {
        let mut text = String::new();
        for line in include_str!("alphabets/english.txt").lines() {
            let mut fields = line.split_whitespace().collect::<Vec<_>>();
            if !["?", "A", "E", "T"].contains(&fields[0]) {
                fields[2] = "0";
            }
            text.push_str(&fields.join(" "));
            text.push('\n');
        }
        let mut rules = game_config::make_english_game_config();
        let game_config::GameConfig::Static(rules_of) = &mut rules;
        rules_of.alphabet = alphabet::Alphabet::new_static_from_text(&text).unwrap();
        rules
    }

    // a session as session makes it, its bag the small bag's
    pub(super) fn small_bag_session() -> Session {
        session_printing_to(small_bag_rules(), None)
    }

    // a session as printing makes it, its bag the small bag's
    pub(super) fn small_bag_printing() -> (Session, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        printing_of(small_bag_rules())
    }

    // a session of the tiny lexicon under these rules, with the printer given,
    // if any
    fn session_printing_to(rules: game_config::GameConfig, printer: Option<Printer>) -> Session {
        let mut session = Session::new(
            true,
            None,
            std::sync::Arc::new(rules),
            printer,
            commands::shared_commands::<Words>(),
        )
        .unwrap();
        session
            .use_kwg("tiny", std::sync::Arc::new(tiny_lexicon()))
            .unwrap();
        session
    }

    // a lexicon serves any rules: rules that need another kind of graph play
    // on one made of it, kept while it is read and let go with it
    #[test]
    fn a_lexicon_of_either_kind_serves_any_rules() {
        let mut session = session();
        let read = session.kwg().unwrap().clone();
        assert!(read.has_gaddag());
        run(&mut session, "preset english --rules jumbled").unwrap();
        let made = session.kwg().unwrap().clone();
        assert!(!made.has_gaddag());
        assert!(made.dawg_holds_alphagrams());
        for line in ["new 7", "rack AETAETE", "gen 3"] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "preset english").unwrap();
        assert!(std::sync::Arc::ptr_eq(session.kwg().unwrap(), &read));
        run(&mut session, "preset english --rules jumbled").unwrap();
        assert!(std::sync::Arc::ptr_eq(session.kwg().unwrap(), &made));
        let made_gone = std::sync::Arc::downgrade(&made);
        drop(made);
        session.kwgs_read.insert("tiny".into(), read);
        let other = std::sync::Arc::new(tiny_lexicon());
        session.kwgs_read.insert("other".into(), other.clone());
        session.use_kwg("other", other).unwrap();
        run(&mut session, "evict kwg tiny").unwrap();
        assert!(made_gone.upgrade().is_none());
    }

    // a line's words read as main_shell reads them, then run as it runs them,
    // typed or from a file: the job it started or went on with
    pub fn run_words(
        session: &mut Session,
        line: &str,
        words: &[String],
        typed: bool,
    ) -> error::Returns<Option<usize>> {
        match session.read(line, words, typed)? {
            Some((line, command)) => session.run(&line, &command, typed),
            None => Ok(None),
        }
    }

    // whether a clock's milliseconds are a set time less a moment's running
    fn near(ms: i64, set: i64) -> bool {
        (set - 1000..=set).contains(&ms)
    }

    // a time reads in tenths to ten seconds, then by hours and by days
    #[test]
    fn a_clock_time_reads_by_the_spec() {
        let hours = |h: u64, m: u64, s: u64| format!("{h:02}:{m:02}:{s:02}");
        let days = |d: u64, h: u64, m: u64, s: u64| format!("{d}:{h:02}:{m:02}:{s:02}");
        for (ms, text) in [
            (0, "00:00.0".to_string()),
            (1, "00:00.1".to_string()),
            (100, "00:00.1".to_string()),
            (101, "00:00.2".to_string()),
            (9900, "00:09.9".to_string()),
            (9901, "00:10.0".to_string()),
            (10000, "00:10.0".to_string()),
            (10001, "00:11".to_string()),
            (59580, "01:00".to_string()),
            (479900, "08:00".to_string()),
            (3599000, "59:59".to_string()),
            (3599001, hours(1, 0, 0)),
            (3600000, hours(1, 0, 0)),
            (86399000, hours(23, 59, 59)),
            (86400000, days(1, 0, 0, 0)),
            (345599000, days(3, 23, 59, 59)),
            (345600000 - 999, days(4, 0, 0, 0)),
            (-1, "-00:00.0".to_string()),
            (-99, "-00:00.0".to_string()),
            (-100, "-00:00.1".to_string()),
            (-999, "-00:00.9".to_string()),
            (-1000, "-00:01".to_string()),
            (-1001, "-00:01".to_string()),
            (-1999, "-00:01".to_string()),
            (-10600, "-00:10".to_string()),
            (-59700, "-00:59".to_string()),
            (-3599999, "-59:59".to_string()),
            (-3600000, format!("-{}", hours(1, 0, 0))),
            (-86400000, format!("-{}", days(1, 0, 0, 0))),
        ] {
            assert_eq!(clock_time_text(ms), text, "{ms}");
        }
    }

    // the clock shows its times, goes negative, and holds while paused
    #[test]
    fn the_clock_runs_for_the_mover_and_pauses() {
        let mut session = session();
        assert!(run(&mut session, "clock").is_err());
        run(&mut session, "new").unwrap();
        run(&mut session, "clock 1m40s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert!(clock.timers.clocks_ms.iter().all(|&ms| near(ms, 100000)));
        assert_eq!(clock.timers.turn, session.state.turn as i8);
        run(&mut session, "clock 2 5").unwrap();
        run(&mut session, "cp").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.turn, -1);
        assert!(near(clock.timers.clocks_ms[1], 5000));
        run(&mut session, "cr").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.turn, session.state.turn as i8);
        run(&mut session, "clock 3 5").unwrap_err();
    }

    // a turn ended gives the player the increment
    #[test]
    fn the_clock_adds_the_increment_after_a_turn() {
        let mut session = session();
        run(&mut session, "new").unwrap();
        run(&mut session, "clock 100 --increment 7").unwrap();
        run(&mut session, "cp").unwrap();
        run(&mut session, "play pass").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert!(near(clock.timers.clocks_ms[0], 107000));
        assert!(near(clock.timers.clocks_ms[1], 100000));
        run(&mut session, "clock 1 5 --increment 1").unwrap_err();
    }

    // a turn over its allowance draws the bank, and the next turn starts anew
    #[test]
    fn the_clock_draws_the_bank_after_the_turn() {
        let mut session = session();
        run(&mut session, "new").unwrap();
        run(&mut session, "clock --turn 10 --bank 60").unwrap();
        run(&mut session, "cp").unwrap();
        session.clock.as_mut().unwrap().timers.clocks_ms[0] = -4000;
        run(&mut session, "play pass").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.bank_ms[0], 56000);
        assert_eq!(clock.timers.clocks_ms[1], 10000);
        run(&mut session, "clock 5 --turn 1 --bank 1").unwrap_err();
        run(&mut session, "clock --turn 1").unwrap_err();
    }

    // the time past zero is overtime, with a penalty and a loss past the max
    #[test]
    fn the_clock_counts_overtime_and_its_penalty() {
        let mut session = session();
        run(&mut session, "new").unwrap();
        run(
            &mut session,
            "clock 10 --penalty 5 --per minute --max-overtime 90",
        )
        .unwrap();
        run(&mut session, "cp").unwrap();
        let now = std::time::Instant::now();
        let clock = session.clock.as_mut().unwrap();
        clock.timers.clocks_ms[0] = -61000;
        clock.timers.clocks_ms[1] = -90000;
        assert_eq!(clock.said(0, now).unwrap(), "-01:01 over 01:01 penalty 10");
        assert_eq!(clock.said(1, now).unwrap(), "-01:30 over 01:30 penalty 10");
        clock.timers.clocks_ms[1] = -90001;
        assert!(clock.said(1, now).unwrap().ends_with(" loses on time"));
        run(&mut session, "clock 10 --penalty 5").unwrap_err();
        run(&mut session, "clock 10 --per second").unwrap_err();
    }

    // a player loses on time on reaching zero, and overtime flags refuse it
    #[test]
    fn the_clock_loses_at_zero() {
        let mut session = session();
        run(&mut session, "new").unwrap();
        run(&mut session, "clock 10 --loss-at-zero").unwrap();
        run(&mut session, "cp").unwrap();
        let now = std::time::Instant::now();
        let clock = session.clock.as_mut().unwrap();
        clock.timers.clocks_ms[1] = 0;
        assert_eq!(clock.said(0, now).unwrap(), "00:10.0");
        assert_eq!(clock.said(1, now).unwrap(), "00:00.0 loses on time");
        run(&mut session, "clock 10 --loss-at-zero --max-overtime 5").unwrap_err();
        run(
            &mut session,
            "clock 10 --loss-at-zero --penalty 1 --per second",
        )
        .unwrap_err();
    }

    // took sets the player of the latest move's clock from where it began
    #[test]
    fn the_clock_takes_the_time_a_move_took() {
        let mut session = session();
        run(&mut session, "took 5s").unwrap_err();
        run(&mut session, "new").unwrap();
        run(&mut session, "took 5s").unwrap_err();
        run(&mut session, "clock 100 --increment 7").unwrap();
        run(&mut session, "took 5s").unwrap_err();
        run(&mut session, "cp").unwrap();
        run(&mut session, "play pass").unwrap();
        run(&mut session, "took 30s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.clocks_ms[0], 77000);
        run(&mut session, "took 1.5s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.clocks_ms[0], 105500);
        run(&mut session, "clock --turn 10 --bank 60").unwrap();
        run(&mut session, "cp").unwrap();
        run(&mut session, "play pass").unwrap();
        run(&mut session, "took 14s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.bank_ms[1], 56000);
        assert_eq!(clock.timers.clocks_ms[1], 10000);
    }

    // a typed move logs what is left, and source reads the log back into the
    // same clock; the game's end holds the clock
    #[test]
    fn the_clock_logs_what_is_left_and_reads_it_back() {
        let mut first = session();
        run(&mut first, "new").unwrap();
        run(&mut first, "clock 100 --increment 7").unwrap();
        run(&mut first, "play pass").unwrap();
        let lines = first.log.lines().map(String::from).collect::<Vec<_>>();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[1], "clock 100 --increment 7");
        assert!(lines[3].starts_with("left ") && lines[3].ends_with("ms"));
        let mut second = session();
        for line in &lines {
            replay(&mut second, line).unwrap();
        }
        let (a, b) = (
            first.clock.as_ref().unwrap(),
            second.clock.as_ref().unwrap(),
        );
        assert_eq!(a.timers.clocks_ms[0], b.timers.clocks_ms[0]);
        assert!(near(b.timers.clocks_ms[1], 100000));
        // a move with no left line costs nothing
        let mut third = session();
        for line in &lines[..3] {
            replay(&mut third, line).unwrap();
        }
        let clock = third.clock.as_ref().unwrap();
        assert!(near(clock.timers.clocks_ms[0], 107000));
        for _ in 0..5 {
            run(&mut first, "play pass").unwrap();
        }
        assert!(first.game_over && first.clock.as_ref().unwrap().paused);
    }

    // left sets the clock of the player of the latest move, as it reads after
    #[test]
    fn the_clock_takes_what_is_left_after_a_move() {
        let mut session = session();
        run(&mut session, "left 5s").unwrap_err();
        run(&mut session, "new").unwrap();
        run(
            &mut session,
            "clock 100 --increment 7 --penalty 5 --per minute",
        )
        .unwrap();
        run(&mut session, "left 5s").unwrap_err();
        run(&mut session, "cp").unwrap();
        run(&mut session, "play pass").unwrap();
        run(&mut session, "left 1m30s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.clocks_ms[0], 90000);
        run(&mut session, "left -1m30s").unwrap();
        let (now, clock) = (std::time::Instant::now(), session.clock.as_ref().unwrap());
        assert_eq!(clock.said(0, now).unwrap(), "-01:30 over 01:30 penalty 10");
        run(&mut session, "left 1.5s").unwrap();
        let clock = session.clock.as_ref().unwrap();
        assert_eq!(clock.timers.clocks_ms[0], 1500);
        run(&mut session, "clock --turn 10 --bank 60").unwrap();
        run(&mut session, "cp").unwrap();
        run(&mut session, "play pass").unwrap();
        run(&mut session, "left 45s").unwrap_err();
        run(&mut session, "left 1x").unwrap_err();
    }

    // a clock of turns and a bank logs what the turn took, and replays it
    #[test]
    fn the_clock_logs_what_a_turn_took_with_a_bank() {
        let mut first = session();
        run(&mut first, "new").unwrap();
        run(&mut first, "clock --turn 0 --bank 60").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        run(&mut first, "play pass").unwrap();
        let lines = first.log.lines().map(String::from).collect::<Vec<_>>();
        assert!(lines[3].starts_with("took ") && lines[3].ends_with("ms"));
        let mut second = session();
        for line in &lines {
            replay(&mut second, line).unwrap();
        }
        let (a, b) = (
            first.clock.as_ref().unwrap(),
            second.clock.as_ref().unwrap(),
        );
        assert!(a.bank_ms[0] < 60000);
        assert_eq!(a.bank_ms[0], b.bank_ms[0]);
        assert_eq!(b.timers.clocks_ms[0], 0);
    }

    // a challenge typed while the clock runs logs its time, and a paused
    // clock logs none; the log replays into the same clock
    #[test]
    fn the_clock_logs_a_challenge_only_while_it_runs() {
        let mut first = session();
        run(&mut first, "new 7").unwrap();
        run(&mut first, "nonstandard on").unwrap();
        run(&mut first, "clock 100").unwrap();
        run(&mut first, "play 1A NO").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        run(&mut first, "challenge").unwrap();
        let lines = first.log.lines().map(String::from).collect::<Vec<_>>();
        let last = lines.last().unwrap();
        assert!(
            last.starts_with("took 2 ") && last.ends_with("ms"),
            "{last}"
        );
        let mut second = session();
        for line in &lines {
            replay(&mut second, line).unwrap();
        }
        let (a, b) = (
            first.clock.as_ref().unwrap(),
            second.clock.as_ref().unwrap(),
        );
        let (live, replayed) = (a.timers.clocks_ms[1], b.timers.clocks_ms[1]);
        assert!(
            replayed - live < 100 && live <= replayed && replayed < 99990,
            "{live} {replayed}"
        );
        run(&mut first, "play 1A TE").unwrap();
        run(&mut first, "cp").unwrap();
        let before = first.log.lines().count();
        run(&mut first, "challenge").unwrap();
        assert_eq!(first.log.lines().count(), before + 1);
        run(&mut first, "took 2 5s").unwrap();
        run(&mut first, "took 9 5s").unwrap_err();
        run(&mut first, "left 1 90s").unwrap();
        assert_eq!(first.clock.as_ref().unwrap().timers.clocks_ms[0], 90000);
    }

    // the board's player lines carry each player's clock while one is set,
    // and are as they were with none
    #[test]
    fn the_board_shows_the_clock_only_while_one_is_set() {
        let (mut session, said) = printing();
        session.prompt_shown(true);
        run(&mut session, "new").unwrap();
        said.lock().unwrap().clear();
        run(&mut session, "board").unwrap();
        let plain = said.lock().unwrap().concat();
        assert!(!plain.contains("clock"), "{plain}");
        run(&mut session, "clock 90 --turn 0 --bank 5").unwrap_err();
        run(&mut session, "clock 90").unwrap();
        said.lock().unwrap().clear();
        run(&mut session, "board").unwrap();
        let shown = said.lock().unwrap().concat();
        let lines = shown.lines().filter(|line| line.starts_with("player "));
        let lines = lines.collect::<Vec<_>>();
        assert_eq!(lines.len(), 2, "{shown}");
        assert!(lines[0].contains(" clock 01:30") || lines[0].contains(" clock 01:29"));
        assert!(lines[1].contains(" clock 01:30") || lines[1].contains(" clock 01:29"));
    }

    // a clock's deadline is the time to its next state change
    #[test]
    fn a_clock_deadline_is_the_time_to_its_next_change() {
        let now = std::time::Instant::now();
        let clock_at = |ms: i64| {
            let mut clock = Clock::new(2, -1);
            clock.timers.clocks_ms[0] = ms;
            clock
        };
        let deadline = |clock: &Clock| clock.deadline(0, now).unwrap();
        // plain, and with an increment: the time reaching zero
        let mut clock = clock_at(50000);
        assert_eq!(deadline(&clock), Some(50000));
        clock.increment_ms = 7000;
        assert_eq!(deadline(&clock), Some(50000));
        // plain, past zero with no penalty and no loss: none ahead
        assert_eq!(deadline(&clock_at(-5)), None);
        // turn and bank: the allowance, then the bank, then none
        let mut clock = clock_at(3000);
        clock.turn_ms = Some(10000);
        clock.bank_ms = vec![8000, 8000];
        assert_eq!(deadline(&clock), Some(3000));
        clock.timers.clocks_ms[0] = -2000;
        assert_eq!(deadline(&clock), Some(6000));
        clock.timers.clocks_ms[0] = -9000;
        assert_eq!(deadline(&clock), None);
        // overtime by the minute, with a maximum: the next step or the loss
        let mut clock = clock_at(-90000);
        clock.penalty = Some((5, 60000));
        clock.max_over_ms = Some(600000);
        assert_eq!(deadline(&clock), Some(30000));
        clock.timers.clocks_ms[0] = -60000;
        assert_eq!(deadline(&clock), Some(0));
        clock.timers.clocks_ms[0] = 4000;
        assert_eq!(deadline(&clock), Some(4000));
        clock.timers.clocks_ms[0] = -599900;
        assert_eq!(deadline(&clock), Some(100));
        clock.timers.clocks_ms[0] = -610000;
        assert_eq!(deadline(&clock), Some(-10000));
        // by the second
        let mut clock = clock_at(-1500);
        clock.penalty = Some((1, 1000));
        assert_eq!(deadline(&clock), Some(500));
        // a maximum alone
        let mut clock = clock_at(-1000);
        clock.max_over_ms = Some(5000);
        assert_eq!(deadline(&clock), Some(4000));
        // loss at zero: the zero, then a loss
        let mut clock = clock_at(7000);
        clock.loss_at_zero = true;
        assert_eq!(deadline(&clock), Some(7000));
        clock.timers.clocks_ms[0] = -50;
        assert_eq!(deadline(&clock), Some(-50));
    }

    // a bot thinks for the clock's deadline shared by the tiles unplayed
    #[test]
    fn a_bot_plays_within_the_clock_deadline() {
        let long = move_picker::BotArgs {
            time_ms: std::num::NonZeroU64::new(2000),
            ..sim_bot(100000)
        };
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        assert_eq!(session.bot_budget(), None);
        run(&mut session, "clock 100 --loss-at-zero").unwrap();
        run(&mut session, "cp").unwrap();
        session.clock.as_mut().unwrap().timers.clocks_ms[0] = 20000;
        let budget = session.bot_budget().unwrap();
        assert!(0 < budget && budget < 20000, "{budget}");
        let began = std::time::Instant::now();
        session.bot_move(&long, &(None, None)).unwrap();
        assert!(began.elapsed() < std::time::Duration::from_millis(1500));
        // the change is now: the quick move at once
        session.clock.as_mut().unwrap().timers.clocks_ms[0] = 0;
        let began = std::time::Instant::now();
        session.bot_move(&long, &(None, None)).unwrap();
        assert!(began.elapsed() < std::time::Duration::from_millis(500));
    }

    // a line as typed
    pub fn run(session: &mut Session, line: &str) -> error::Returns<()> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        run_words(session, line, &words, true).map(|_| ())
    }

    // a line as typed, its words split as the shell splits them (quotes
    // grouping a word)
    pub fn run_split(session: &mut Session, line: &str) -> error::Returns<()> {
        let words = shell_words::split(line)?;
        run_words(session, line, &words, true).map(|_| ())
    }

    // a word quoted is split back into that word
    #[test]
    fn a_word_quoted_splits_back_whole() {
        for word in [
            "ann",
            "Ann Lee",
            "O'Neil",
            "say \"hi\"",
            "a\\b",
            "it's \"q\"",
            "x&",
            "#c",
            "a#b&c",
            "C:\\some dir\\r1.gcg",
            "",
            "~x",
            "a~",
        ] {
            let line = format!("nick 1 {}", error::ShellWord(word));
            let words = shell_words::split(&line).unwrap();
            assert_eq!(words, ["nick", "1", word], "{line}");
            let words = [word.to_string(), "x".to_string()];
            assert_eq!(shell_words::split(&line_of(&words)).unwrap(), words);
        }
        assert_eq!(error::ShellWord("Ann Lee").to_string(), r#""Ann Lee""#);
        assert_eq!(
            error::ShellWord(r"C:\some dir\r1.gcg").to_string(),
            r#""C:\\some dir\\r1.gcg""#
        );
    }

    // a line as source reads it from a file
    fn replay(session: &mut Session, line: &str) -> error::Returns<()> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        run_words(session, line, &words, false).map(|_| ())
    }

    // a rules line makes its rules each time it runs, and the session holds
    // only the rules it plays by, those it played by before let go
    #[test]
    fn rules_are_made_each_time_and_the_old_let_go() {
        let mut session = session();
        run(&mut session, "preset english").unwrap();
        let english = std::sync::Arc::downgrade(&session.game_config);
        run(&mut session, "preset french").unwrap();
        assert!(english.upgrade().is_none());
        run(&mut session, "preset english").unwrap();
        let again = std::sync::Arc::downgrade(&session.game_config);
        run(&mut session, "preset english").unwrap();
        assert!(again.upgrade().is_none());
    }

    // preset takes a bundled preset by name only, and a preset file only after
    // --file, a name never read as a file nor a file taken as a name, the same
    // for --tiles and --tiles-file, and --board and --board-file; only a file
    // is found from ~, and a preset line that fails changes nothing
    #[test]
    fn preset_takes_a_name_or_a_file_after_file() {
        let mut session = session();
        run(&mut session, "preset english").unwrap();
        let english = session.game_config.clone();
        let failed = |session: &mut Session, line: &str| {
            let failed = run(session, line).err().unwrap().to_string();
            assert!(
                std::sync::Arc::ptr_eq(&session.game_config, &english),
                "{line}"
            );
            failed
        };
        // preset alone shows its help, changing nothing
        run(&mut session, "preset").unwrap();
        assert!(std::sync::Arc::ptr_eq(&session.game_config, &english));
        for (line, why) in [
            (
                "preset --file english",
                "\"english\" is not a readable file",
            ),
            (
                "preset --file=english --rules jumbled",
                "\"english\" is not a readable file",
            ),
            (
                "preset no-such-file-of-wolges.txt",
                "\"no-such-file-of-wolges.txt\" is not a bundled preset (catalan, ",
            ),
            (
                "preset ~no-such-file-of-wolges.txt",
                "\"~no-such-file-of-wolges.txt\" is not a bundled preset",
            ),
            (
                "preset english --tiles-file english",
                "\"english\" is not a readable file",
            ),
            (
                "preset english --tiles ~no-such-file-of-wolges.txt",
                "\"~no-such-file-of-wolges.txt\" is not bundled tiles",
            ),
            (
                "preset english --board-file super",
                "\"super\" is not a readable file",
            ),
            (
                "preset english --board round",
                "\"round\" is not a bundled board (standard, super)",
            ),
            (
                "preset english --rules chess",
                "\"chess\" is not classic, jumbled, woadwage, or jumbled-woadwage",
            ),
            (
                "preset english --rack-size seven",
                "rack-size \"seven\": invalid digit found in string",
            ),
        ] {
            let unread = failed(&mut session, line);
            assert!(unread.starts_with(why), "{line}: {unread}");
        }
        let home = std::env::home_dir().unwrap();
        let sep = std::path::MAIN_SEPARATOR;
        let at = home.join("no-such-file-of-wolges");
        for line in [
            format!("preset --file ~{sep}no-such-file-of-wolges"),
            format!("preset --file=~{sep}no-such-file-of-wolges"),
            format!("preset english --tiles-file ~{sep}no-such-file-of-wolges"),
            format!("preset english --board-file=~{sep}no-such-file-of-wolges"),
        ] {
            let unread = failed(&mut session, &line);
            assert!(
                unread.starts_with(&format!("{} is not a readable file", error::ShellWord(&at))),
                "{line}: {unread}"
            );
        }
    }

    // a preset file is read as preset --file runs, the file as it is then the
    // one played by; an edit of it after plays only once it is read again
    #[test]
    fn a_preset_file_is_read_as_preset_runs() {
        let dir = format!(
            "{}/target/shell-preset-file-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let path = format!("{dir}/p.txt");
        let text = |rack_size: u8| {
            format!(
                "tiles english\nboard standard\nrules classic\nrack-size {rack_size}\n\
                 played-bonus 7:50\nplayers 2\npasses-to-end 6\nchallenges-are-passes no\n\
                 zeros-to-end 6\nzeros-can-end-empty-board yes\nexchanges-are-zeros yes\n\
                 exchanges unlimited\nexchange-limit 7\ngoing-out-doubles yes\n"
            )
        };
        let mut session = session();
        for rack_size in [7, 8] {
            std::fs::write(&path, text(rack_size)).unwrap();
            run(&mut session, &format!("preset --file {path}")).unwrap();
            assert_eq!(session.game_config.rack_size(), rack_size);
        }
        // edited, it changes nothing till read again
        std::fs::write(&path, text(7)).unwrap();
        run(&mut session, "new 7").unwrap();
        run(&mut session, "preset --players 2").unwrap();
        assert_eq!(session.game_config.rack_size(), 8);
        run(&mut session, &format!("preset --file {path}")).unwrap();
        assert_eq!(session.game_config.rack_size(), 7);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // each flag of preset replaces its part of the preset, as the programs'
    // game options do; flags alone replace their parts of the rules played by,
    // the rest kept; and preset --help lists the flags, changing nothing
    #[test]
    fn preset_flags_replace_the_parts_of_the_preset() {
        let mut session = session();
        run(&mut session, "preset english").unwrap();
        let line = "preset english --tiles super-english --board super --rack-size 8 --players 3 \
                    --played-bonus 7:25,8:50 --zeros-to-end 4 --passes-to-end 2 \
                    --no-zeros-can-end-empty-board --challenges-are-passes \
                    --no-exchanges-are-zeros --exchanges 5 --exchange-limit 3 \
                    --going-out-doubles --no-going-out-doubles --rules woadwage";
        run(&mut session, line).unwrap();
        let gc = session.game_config.clone();
        assert_eq!(gc.alphabet().num_tiles(), 200);
        assert_eq!(gc.board_layout().dim().rows, 21);
        assert_eq!(gc.rack_size(), 8);
        assert_eq!(gc.num_players(), 3);
        assert_eq!(gc.num_played_bonus(7), 25);
        assert_eq!(gc.num_played_bonus(8), 50);
        assert_eq!(gc.num_zeros_to_end(), 4);
        assert_eq!(gc.num_passes_to_end(), 2);
        assert!(!gc.zeros_can_end_empty_board());
        assert!(gc.challenges_are_passes());
        assert!(!gc.exchanges_are_zeros());
        assert_eq!(gc.exchanges_allowed_per_player(), 5);
        assert_eq!(gc.exchange_tile_limit(), 3);
        assert!(!gc.going_out_doubles());
        assert!(matches!(gc.game_rules(), game_config::GameRules::Woadwage));
        // flags alone: the rules as they were, but for the flags' parts
        run(&mut session, "preset --rules jumbled").unwrap();
        let jumbled = session.game_config.clone();
        assert!(matches!(
            jumbled.game_rules(),
            game_config::GameRules::Jumbled
        ));
        assert_eq!(jumbled.rack_size(), 8);
        assert_eq!(jumbled.board_layout().dim().rows, 21);
        run(&mut session, "preset --rules woadwage --rack-size 7").unwrap();
        assert!(matches!(
            session.game_config.game_rules(),
            game_config::GameRules::Woadwage
        ));
        assert_eq!(session.game_config.rack_size(), 7);
        assert_eq!(session.game_config.num_players(), 3);
        run(&mut session, "preset english").unwrap();
        assert_eq!(session.game_config.rack_size(), 7);
        assert_eq!(session.game_config.board_layout().dim().rows, 15);
        // --help writes the flags and logs nothing
        let held = session.game_config.clone();
        let logged = log_of(&session);
        run(&mut session, "preset --help").unwrap();
        assert!(std::sync::Arc::ptr_eq(&session.game_config, &held));
        assert_eq!(log_of(&session), logged);
    }

    // the tables built for rules are let go when the rules change, those built
    // again after the rules come back holding what tables built fresh do
    #[test]
    #[inline]
    fn tables_built_again_over_a_rules_change_are_as_built_fresh() {
        let mut session = session();
        run(&mut session, "preset english").unwrap();
        // the game's first play, AT, from a rack shown, so that the inference
        // after it is a small one
        let ran = |session: &mut Session| {
            for line in &GAME[..3] {
                run(session, line).unwrap();
            }
        };
        ran(&mut session);
        let vocab = session.vocab().unwrap();
        let kept = session.kept_leaves().unwrap();
        run(&mut session, "preset french").unwrap();
        run(&mut session, "preset english").unwrap();
        ran(&mut session);
        let again = session.vocab().unwrap();
        assert_eq!(session.kept_leaves().unwrap(), kept);
        let mut fresh = self::session();
        fresh.use_rules(session.game_config.clone()).unwrap();
        ran(&mut fresh);
        assert_eq!(fresh.kept_leaves().unwrap(), kept);
        let kwg = session.kwg().unwrap();
        let built =
            movegen::Vocab::new(&session.game_config, kwg, movegen::Tables::Anagrams).unwrap();
        let rack = session.state.current_player().rack.clone();
        let plays = |vocab: &movegen::Vocab<kwg::Node24>| {
            let mut move_generator = movegen::KurniaMoveGenerator::new(&session.game_config);
            move_generator
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot: &movegen::BoardSnapshot::new(
                        &session.state.board_tiles,
                        &session.game_config,
                        vocab,
                        &session.klv,
                    ),
                    rack: &rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: 0,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            (move_generator.plays.iter())
                .map(|valued| (valued.play.clone(), valued.equity))
                .collect::<Vec<_>>()
        };
        let first = plays(&vocab);
        assert!(!first.is_empty());
        assert!(first == plays(&built));
        assert!(plays(&again) == plays(&built));
    }

    // no leave values asked for are the session's one empty leaves
    #[test]
    #[inline]
    fn no_leaves_asked_for_are_the_sessions_one() {
        let mut session = session();
        let none = session.klv.clone();
        run(&mut session, "klv -").unwrap();
        assert!(std::sync::Arc::ptr_eq(&session.klv, &none));
    }

    // a game of any number of players the rules allow, 1, 2, 3, or 255: a new
    // game shown with each player's line, each player passing in turn while
    // the game goes on, saved as GCG and loaded back as the same game, every
    // command that takes a player refusing one past the count, and the rules
    // back at 2 keeping room for 2
    #[test]
    #[inline]
    fn every_command_follows_the_rules_count_of_players() {
        for count in [1usize, 2, 3, 255] {
            let mut session = session();
            run(&mut session, &format!("preset english --players {count}")).unwrap();
            assert_eq!(session.players.len(), count);
            run(&mut session, "new 7").unwrap();
            run(&mut session, "show").unwrap();
            for _ in 0..count {
                if session.final_scores.is_some() {
                    break;
                }
                run(&mut session, "play pass").unwrap();
            }
            run(&mut session, "list").unwrap();
            run(&mut session, "list --sheet").unwrap();
            let text = session.gcg_text().unwrap();
            let mut loaded = self::session();
            run(&mut loaded, &format!("preset english --players {count}")).unwrap();
            loaded.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
            assert_eq!(loaded.gcg_text().unwrap(), text, "{count}");
            let past = count + 1;
            for line in [
                format!("rack {past} A"),
                format!("player {past} human"),
                format!("nick {past} x"),
                format!("lost {past}"),
                format!("time {past} 1"),
                format!("penalty {past} 1"),
            ] {
                let e = run(&mut session, &line).unwrap_err();
                assert_eq!(e.to_string(), format!("player 1 to {count}"), "{line}");
            }
            run(&mut session, "preset english --players 2").unwrap();
            assert_eq!(session.players.len(), 2);
            assert_eq!(session.players.capacity(), 2);
            assert_eq!(session.default_names.capacity(), 2);
        }
    }

    // the shell holds as many players as the rules say: a game of three,
    // player 3 a bot, played a few moves, shown, and listed, then saved as GCG
    // and loaded back as the same game
    #[test]
    #[inline]
    fn a_game_of_three_players_plays_shows_and_comes_back_from_gcg() {
        let mut first = session();
        for line in [
            "preset english --players 3",
            "player 3 bot",
            "new 7",
            "show",
            "gen 1",
            "rack AETAETE",
            "play 8G AT",
            "rack EEIOUAA",
            "play pass",
        ] {
            run(&mut first, line).unwrap();
        }
        assert_eq!(first.players.len(), 3);
        // the bot answered player 2's pass, and player 1 is to move again
        assert_eq!(first.game.as_ref().unwrap().turns.len(), 3);
        assert_eq!(first.state.turn, 0);
        run(&mut first, "list").unwrap();
        run(&mut first, "board").unwrap();
        assert_eq!(first.nickname(2), "p3");
        let text = first.gcg_text().unwrap();
        assert!(text.contains("\n#player3 p3 player 3\n"), "{text}");
        let mut second = session();
        run(&mut second, "preset english --players 3").unwrap();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.gcg_text().unwrap(), text);
        // player 4 is no player of a game of three
        assert!(run(&mut first, "player 4 human").is_err());
    }

    #[test]
    #[inline]
    fn a_bot_player_moves_when_its_turn_comes_and_a_replay_adds_no_move() {
        let mut first = session();
        for line in [
            "player 2 bot --challenge never",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
        ] {
            run(&mut first, line).unwrap();
        }
        // the bot answered the typed move, logged as its play
        assert_eq!(first.game.as_ref().unwrap().turns.len(), 2);
        assert_eq!(log_of(&first).len(), 5);
        assert!(
            log_of(&first)[4].starts_with("play "),
            "{}",
            log_of(&first)[4]
        );
        // read back as source reads it, the log replays the same game, with no
        // extra move
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
        assert_eq!(second.game.as_ref().unwrap().turns.len(), 2);
        // its rack shows as an _ for each tile
        assert_eq!(first.rack_text(1, &[1, 2, 0]), "___");
        assert_eq!(first.rack_text(0, &[1, 2, 0]), "AB?");
    }

    // a seed typed as a decimal number deals as seed_from_u64 does, as it
    // always has; one typed as 0xHEX, two hex digits a byte of the generator's
    // seed deals as from_seed of those bytes, first byte first; no other seed
    // is taken. Each is logged as typed, and its saved commands source back to
    // the same deal; new, --swap, and --random deal alike
    #[test]
    fn new_deals_from_a_short_or_a_long_seed() {
        let racks = |session: &Session| {
            let state = &session.state;
            let racks = state.players.iter().map(|player| player.rack.clone());
            (racks.collect::<Vec<_>>(), state.bag.as_slice().to_vec())
        };
        let mut played = session();
        let dealt = |rng: &mut GameRng| {
            let game_config = game_config::make_english_game_config();
            let mut state = game_state::GameState::new(&game_config);
            state.reset_and_draw_tiles_double_ended(&game_config, rng);
            let racks = state.players.iter().map(|player| player.rack.clone());
            (racks.collect::<Vec<_>>(), state.bag.as_slice().to_vec())
        };
        // a decimal seed deals as it always has
        run(&mut played, "new 42").unwrap();
        assert_eq!(racks(&played), dealt(&mut GameRng::seed_from_u64(42)));
        let alphabet = played.game_config.alphabet();
        let shown = (racks(&played).0.iter())
            .map(|rack| alphabet.fmt_rack(rack).to_string())
            .collect::<Vec<_>>();
        assert_eq!(shown, ["WWIUOSA", "YDIETEG"]);
        // a long seed deals as from_seed of its bytes
        let mut bytes = <GameRng as SeedableRng>::Seed::default();
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = i as u8;
        }
        let hex = |bytes: &[u8]| {
            (bytes.iter())
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        let long = format!("0x{}", hex(&bytes));
        run(&mut played, &format!("new {long}")).unwrap();
        assert_eq!(racks(&played), dealt(&mut GameRng::from_seed(bytes)));
        assert_eq!(log_of(&played).last(), Some(&format!("new {long}")));
        // two long seeds apart only in their last byte deal apart
        let mut other = bytes;
        other[other.len() - 1] ^= 1;
        let mut apart = session();
        run(&mut apart, &format!("new 0x{}", hex(&other))).unwrap();
        assert_ne!(racks(&apart), racks(&played));
        // too short, too long, an odd count, not hex, or past 64 bits
        let digits = &long[2..];
        for bad in [
            format!("0x{}", &digits[2..]),
            format!("{long}00"),
            format!("{long}0"),
            format!("0x{}g", &digits[1..]),
            "0x".to_string(),
            "18446744073709551616".to_string(),
            "-1".to_string(),
        ] {
            assert!(run(&mut apart, &format!("new {bad}")).is_err(), "{bad}");
        }
        // saved and its file run back, each form deals the same
        let dir = format!(
            "{}/target/shell-seed-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        for seed in ["42", long.as_str()] {
            let file = format!("{dir}/seed.txt");
            let mut saved = session();
            run(&mut saved, &format!("new {seed}")).unwrap();
            run(&mut saved, &format!("save {file} --replace")).unwrap();
            let mut sourced = session();
            // as source runs them, each line of the file
            for line in std::fs::read_to_string(&file).unwrap().lines() {
                run(&mut sourced, line).unwrap();
            }
            assert_eq!(log_of(&sourced), log_of(&saved), "{seed}");
            assert_eq!(racks(&sourced), racks(&saved), "{seed}");
            std::fs::remove_file(&file).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
        // new, --swap, and --random deal alike from a long seed
        let mut plain = session();
        run(&mut plain, "preset english --players 3").unwrap();
        run(&mut plain, &format!("new {long}")).unwrap();
        for rotate in ["--swap", "--random"] {
            let mut rotated = session();
            run(&mut rotated, "preset english --players 3").unwrap();
            run(&mut rotated, &format!("new {rotate} {long}")).unwrap();
            assert_eq!(racks(&rotated), racks(&plain), "{rotate}");
        }
    }

    // new --rotate N starts with player N + 1 (N mod the players, never below
    // 0), every player's kind, names, and default names moved with it so that
    // it is player 1; --swap is --rotate 1, --random a rotation drawn apart
    // from the deal: each deals the tiles new does, and is logged with the
    // rotation it took, so that its log replays it
    #[test]
    #[inline]
    fn new_rotates_the_players_so_that_the_one_named_starts() {
        let named = |session: &Session| {
            session
                .names
                .iter()
                .map(|(nickname, _)| nickname.clone())
                .collect::<Vec<_>>()
        };
        let racks = |session: &Session| {
            let state = &session.state;
            let racks = state.players.iter().map(|player| player.rack.clone());
            (racks.collect::<Vec<_>>(), state.bag.as_slice().to_vec())
        };
        // two players: player 2 a bot
        let mut first = session();
        for line in [
            "player 2 bot deft --tilt 2",
            "new 7",
            "nick 1 a",
            "nick 2 b",
        ] {
            run(&mut first, line).unwrap();
        }
        let PlayerKind::Bot(bot) = &first.players[1] else {
            panic!("no bot");
        };
        let args = bot.args.clone();
        assert!(args.tilt.is_some());
        let the_bot = |kind: &PlayerKind| matches!(kind, PlayerKind::Bot(bot) if bot.args.words() == args.words());
        run(&mut first, "new --same --rotate 1 7").unwrap();
        assert!(the_bot(&first.players[0]) && matches!(first.players[1], PlayerKind::Human));
        assert_eq!(named(&first), ["b", "a"]);
        run(&mut first, "new --same --swap 7").unwrap();
        assert!(matches!(first.players[0], PlayerKind::Human) && the_bot(&first.players[1]));
        assert_eq!(named(&first), ["a", "b"]);
        // three players: 0, 1, -1, and 4 (as 1)
        for (rotate, order) in [
            ("--rotate 0", ["p1", "p2", "p3"]),
            ("--rotate 1", ["p2", "p3", "p1"]),
            ("--rotate -1", ["p3", "p1", "p2"]),
            ("--rotate 4", ["p2", "p3", "p1"]),
            ("--swap", ["p2", "p3", "p1"]),
        ] {
            let mut three = session();
            run(&mut three, "preset english --players 3").unwrap();
            run(&mut three, &format!("new {rotate} 42")).unwrap();
            assert_eq!(named(&three), order, "{rotate}");
        }
        // the same tiles whatever the rotation: only the players' order moves
        let mut plain = session();
        run(&mut plain, "preset english --players 3").unwrap();
        run(&mut plain, "new 42").unwrap();
        for rotate in ["--swap", "--random", "--rotate 2"] {
            let mut rotated = session();
            run(&mut rotated, "preset english --players 3").unwrap();
            run(&mut rotated, &format!("new {rotate} 42")).unwrap();
            assert_eq!(racks(&rotated), racks(&plain), "{rotate}");
        }
        // --random logs the rotation it drew, which replays it
        let mut drawn = session();
        run(&mut drawn, "preset english --players 3").unwrap();
        run(&mut drawn, "new --random 42").unwrap();
        let logged = log_of(&drawn).last().unwrap().clone();
        assert!(
            logged == "new 42" || logged.starts_with("new --rotate "),
            "{logged}"
        );
        let mut again = session();
        run(&mut again, "preset english --players 3").unwrap();
        run(&mut again, &logged).unwrap();
        assert_eq!(named(&again), named(&drawn));
        assert_eq!(racks(&again), racks(&drawn));
    }

    #[test]
    #[inline]
    fn a_computers_exchange_shows_only_how_many_tiles_like_its_rack() {
        let mut first = session();
        for line in ["player 2 bot", "new 7"] {
            run(&mut first, line).unwrap();
        }
        let exchange = movegen::Play::Exchange {
            tiles: [1, 2][..].into(),
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        // announced by its count; a pass as a pass
        assert_eq!(first.computer_says(&exchange).unwrap(), "play exch __");
        assert_eq!(first.computer_says(&pass).unwrap(), "play pass");
        // listed by its count for the computer's player, or for tiles no one
        // saw; a person's exchange and a pass list as the play prints
        let turn = |play: &movegen::Play, hidden| Turn {
            rack: None,
            given: false,
            play: play.clone(),
            hidden,
            after: Vec::new(),
        };
        let count = Some("Exch. __".to_string());
        assert_eq!(first.exchange_shown(1, &turn(&exchange, false)), count);
        assert_eq!(first.exchange_shown(0, &turn(&exchange, false)), None);
        assert_eq!(first.exchange_shown(0, &turn(&exchange, true)), count);
        assert_eq!(first.exchange_shown(1, &turn(&pass, false)), None);
    }

    #[test]
    #[inline]
    fn a_given_players_rack_is_what_is_given_and_what_their_moves_show() {
        let mut first = session();
        for line in ["player 2 given", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        // player 2 is dealt nothing; given AT, they play EA: their rack was AT
        // plus the E the move needed, and afterward they hold the T and draw
        // nothing anyone sees
        assert!(first.state.players[1].rack.is_empty());
        run(&mut first, "r 2 AT").unwrap();
        run(&mut first, "p 9H EA").unwrap();
        assert_eq!(first.state.players[1].rack, [20]);
        let turn = &first.game.as_ref().unwrap().turns[1];
        assert_eq!(turn.rack.as_deref(), Some(&[1, 20, 5][..]));
        // after an exchange of tiles no one saw, nothing of the rack is known
        run(&mut first, "play H8 TEA").unwrap();
        run(&mut first, "play exch 3").unwrap();
        assert!(first.state.players[1].rack.is_empty());
        assert_eq!(first.state.players[1].num_exchanges, 1);
        assert!(first.game.as_ref().unwrap().turns[3].hidden);
        assert!(run(&mut first, "play exch 9").is_err());
        // logged as the long commands, and replayed the same
        assert!(log_of(&first).iter().any(|i| i == "rack 2 AT"));
        assert!(log_of(&first).iter().any(|i| i == "play 9H EA"));
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
    }

    #[test]
    #[inline]
    fn at_an_end_each_rack_left_counts_as_known() {
        let mut first = session();
        for line in ["player 2 given", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        run(&mut first, "rack 2 EE").unwrap();
        for _ in 0..6 {
            run(&mut first, "play pass").unwrap();
        }
        // after six scoreless turns, each rack left counts against its player,
        // player 2's being the EE they were given
        let alphabet = &first.game_config.alphabet().clone();
        let counted = |session: &Session| {
            let players = session.state.players.iter();
            players
                .map(|player| player.score.raw() - alphabet.scaled_rack_score(&player.rack).raw())
                .collect::<Vec<_>>()
        };
        assert_eq!(first.state.players[1].rack, [5, 5]);
        assert_eq!(first.final_scores, Some(counted(&first)));
        // a rack set at the end counts as set; tiles that are not unseen are
        // refused
        assert!(run(&mut first, "rack 2 ZZZZZZZ").is_err());
        run(&mut first, "rack 2 EEA").unwrap();
        assert_eq!(first.final_scores, Some(counted(&first)));
        // player 2, with no tiles, gets twice player 1's, and player 1 loses
        // nothing
        run(&mut first, "rack 2 -").unwrap();
        let score = |player: usize| first.state.players[player].score.raw();
        let twice = 2 * alphabet
            .scaled_rack_score(&first.state.players[0].rack)
            .raw();
        assert_eq!(first.final_scores, Some(vec![score(0), score(1) + twice]));
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
        assert_eq!(first.final_scores, second.final_scores);
    }

    // going out under the rules' rule (game_state's going_out_doubles), with
    // two players and with three, doubling on and off: whoever goes out gains
    // every other rack, twice only with two players and doubling, the rest
    // each losing its own once otherwise; each going out as GCG and back
    #[test]
    #[inline]
    fn going_out_follows_the_rules_for_any_players_and_comes_back_from_gcg() {
        let scale = |points: i32| points * equity::SCALE;
        for (players, doubles, want) in [
            (2, "", vec![8, 0]),
            (2, " --no-going-out-doubles", vec![6, -2]),
            (3, "", vec![7, -2, -1]),
            (3, " --no-going-out-doubles", vec![7, -2, -1]),
        ] {
            let preset = format!("preset english --players {players}{doubles}");
            let mut first = session();
            run(&mut first, &preset).unwrap();
            for n in 2..=players {
                run(&mut first, &format!("player {n} given")).unwrap();
            }
            for line in ["new 7", "rack AT", "play 8G AT", "end", "rack 2 EE"] {
                run(&mut first, line).unwrap();
            }
            if players == 3 {
                run(&mut first, "rack 3 A").unwrap();
            }
            run(&mut first, "rack 1 -").unwrap();
            let want = want.into_iter().map(scale).collect::<Vec<_>>();
            assert_eq!(first.final_scores, Some(want), "{preset}");
            let text = first.gcg_text().unwrap();
            let mut second = session();
            run(&mut second, &preset).unwrap();
            second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
            assert_eq!(second.final_scores, first.final_scores, "{preset}: {text}");
            assert_eq!(second.gcg_text().unwrap(), text, "{preset}");
        }
    }

    // a session under english rules where going out does not double: whoever
    // goes out gains the other's rack once and the other loses it
    fn session_going_out_once() -> Session {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let rules = game_config::GameConfig::Static(game_config::StaticGameConfig {
            going_out_doubles: false,
            ..english
        });
        let mut session = Session::new(
            true,
            None,
            std::sync::Arc::new(rules),
            None,
            commands::shared_commands::<Words>(),
        )
        .unwrap();
        session
            .use_kwg("tiny", std::sync::Arc::new(tiny_lexicon()))
            .unwrap();
        session
    }

    #[test]
    #[inline]
    fn going_out_counts_the_rack_once_each_way_where_the_rules_do_not_double() {
        // player 1 plays AT for 4 and the game ends; player 2 is given EE,
        // then player 1 is set to no tiles: by these rules player 1 gains 2
        // and player 2 loses 2 (where going out doubles, player 1 gains 4 and
        // player 2 keeps 0), each line of it going out as GCG and back
        let lines = [
            "player 2 given",
            "new 7",
            "rack AT",
            "play 8G AT",
            "end",
            "rack 2 EE",
            "rack 1 -",
        ];
        let mut once = session_going_out_once();
        let mut doubled = session();
        for line in lines {
            run(&mut once, line).unwrap();
            run(&mut doubled, line).unwrap();
        }
        let scale = |points: i32| points * equity::SCALE;
        assert_eq!(once.final_scores, Some(vec![scale(6), scale(-2)]));
        assert_eq!(doubled.final_scores, Some(vec![scale(8), 0]));
        let text = once.gcg_text().unwrap();
        assert!(text.contains("\n>p1: (EE) +2 6\n"), "{text}");
        assert!(text.contains("\n>p2: EE (EE) -2 -2\n"), "{text}");
        let doubled_text = doubled.gcg_text().unwrap();
        assert!(
            doubled_text.contains("\n>p1: (EE) +4 8\n"),
            "{doubled_text}"
        );
        assert!(!doubled_text.contains("(EE) -2"), "{doubled_text}");
        let mut again = session_going_out_once();
        again.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(again.final_scores, once.final_scores);
        assert_eq!(again.gcg_text().unwrap(), text);
        // read where going out doubles, the rules' count stands (4 where the
        // line counts 2), and the totals follow it
        let mut doubling = session();
        doubling.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(doubling.final_scores, doubled.final_scores);
    }

    #[test]
    #[inline]
    fn end_says_the_game_is_over_and_the_racks_left_count() {
        let mut first = session();
        for line in ["player 2 given", "new 7", "rack AT", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        assert!(first.final_scores.is_none());
        run(&mut first, "end").unwrap();
        assert!(run(&mut first, "end").is_err());
        // player 1's dealt rack counts against them; player 2's, with nothing
        // known, counts nothing
        let alphabet = &first.game_config.alphabet().clone();
        let left = alphabet
            .scaled_rack_score(&first.state.players[0].rack)
            .raw();
        let score = first.state.players[0].score.raw();
        assert_eq!(first.final_scores, Some(vec![score - left, 0]));
        run(&mut first, "rack 2 EE").unwrap();
        let ee = alphabet.scaled_rack_score(&[5, 5]).raw();
        assert_eq!(first.final_scores, Some(vec![score - left, -ee]));
        // with player 1 set to no tiles, they get twice player 2's
        run(&mut first, "rack 1 -").unwrap();
        assert_eq!(first.final_scores, Some(vec![score + 2 * ee, 0]));
        // taken back and replayed, it ends again
        run(&mut first, "back").unwrap();
        assert!(first.final_scores.is_none());
        run(&mut first, "forward").unwrap();
        assert_eq!(first.final_scores, Some(vec![score + 2 * ee, 0]));
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
        assert_eq!(first.final_scores, second.final_scores);
    }

    #[test]
    #[inline]
    fn a_sim_draws_a_given_rack_full_from_the_bag() {
        let mut session = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "play 9H EA",
        ] {
            run(&mut session, line).unwrap();
        }
        // they hold nothing known; a sim of player 1's move draws them a full
        // rack
        assert!(session.state.players[1].rack.is_empty());
        let filled = session.filled_state();
        assert_eq!(filled.players[1].rack.len(), 7);
        assert_eq!(filled.bag.len() + 7, session.state.bag.len());
        run(&mut session, "sim 4").unwrap();
        assert!(session.bot_move(&sim_bot(16), &(None, None)).is_ok());
    }

    #[test]
    #[inline]
    fn a_rack_set_takes_a_tile_the_shell_drew_never_one_typed() {
        let mut first = session();
        run(&mut first, "new 7").unwrap();
        // player 1 takes every copy of a tile player 2 was dealt: player 2's
        // copies are taken, and they draw again
        let alphabet = &first.game_config.alphabet().clone();
        let tile = first.state.players[1].rack[0];
        let copies = vec![tile; alphabet.freq(tile) as usize];
        run(&mut first, &format!("rack {}", alphabet.fmt_rack(&copies))).unwrap();
        assert_eq!(first.state.players[0].rack, copies);
        assert_eq!(first.state.players[1].rack.len(), 7);
        assert!(!first.state.players[1].rack.contains(&tile));
        // once typed, none of them can go to player 2
        let one = format!("rack 2 {}", alphabet.fmt_rack(&[tile]));
        let error = run(&mut first, &one).unwrap_err().to_string();
        assert_eq!(error, "those tiles are not all unseen");
        // nor can what a move leaves of a typed rack: both blanks, kept
        let mut second = session();
        for line in ["new 7", "rack ??AT", "play 8G AT"] {
            run(&mut second, line).unwrap();
        }
        assert!(run(&mut second, "rack ?").is_err());
        assert!(run(&mut second, "rack E").is_ok());
        // with the bag empty, a drawn tile is still taken, leaving its rack
        // one short
        let game_config = &second.game_config.clone();
        let mut state = game_state::GameState::new(game_config);
        state.bag.set_from_iter(std::iter::empty());
        state.players[0].rack = vec![17, 1];
        let mut replay = Replay {
            state,
            given: vec![false; 2],
            typed: vec![Vec::new(); 2],
        };
        replay.type_racks(&[(1, vec![17])], 7).unwrap();
        assert_eq!(replay.state.players[0].rack, [1]);
        assert_eq!(replay.state.players[1].rack, [17]);
        // and that Q, typed now, is not taken back
        assert!(replay.type_racks(&[(0, vec![17])], 7).is_err());
    }

    #[test]
    #[inline]
    fn a_player_changed_in_a_game_keeps_the_moves_made_before() {
        // the computer moves, then the player is made given
        let mut first = session();
        for line in ["player 2 bot", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        assert_eq!(first.game.as_ref().unwrap().turns.len(), 2);
        run(&mut first, "player 2 given").unwrap();
        run(&mut first, "play pass").unwrap();
        // to move, they hold only what is known of their rack: none of the
        // tiles the shell drew for the computer
        assert!(first.state.players[1].rack.is_empty());
        run(&mut first, "play pass").unwrap();
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&second), snapshot(&first));
        // the player is given, then the computer's, which draws a rack of its
        // own to move with
        let mut third = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "play 9H EA",
            "player 2 bot",
        ] {
            run(&mut third, line).unwrap();
        }
        assert!(third.state.players[1].rack.is_empty());
        run(&mut third, "play pass").unwrap();
        assert_eq!(third.game.as_ref().unwrap().turns.len(), 4);
        let mut fourth = session();
        for line in log_of(&third).clone() {
            replay(&mut fourth, &line).unwrap();
        }
        assert_eq!(snapshot(&fourth), snapshot(&third));
        // given for a pass, then dealt as a person's: with the game over
        // before their next move, nothing is known of their rack, which counts
        // nothing and has not gone out
        let mut fifth = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "play pass",
            "player 2 human",
            "end",
        ] {
            run(&mut fifth, line).unwrap();
        }
        let alphabet = &fifth.game_config.alphabet().clone();
        let player = &fifth.state.players[0];
        let left = alphabet.scaled_rack_score(&player.rack).raw();
        assert_eq!(fifth.final_scores, Some(vec![player.score.raw() - left, 0]));
    }

    // a state, for comparing: the board, each score and rack (sorted), the bag
    // (sorted), and whose turn it is
    type Snapshot = (Vec<u8>, Vec<(i32, Vec<u8>)>, Vec<u8>, u8);

    fn snapshot(session: &Session) -> Snapshot {
        let state = &session.state;
        let mut bag = state.bag.as_slice().to_vec();
        bag.sort_unstable();
        (
            state.board_tiles.to_vec(),
            state
                .players
                .iter()
                .map(|p| {
                    let mut rack = p.rack.clone();
                    rack.sort_unstable();
                    (p.score.raw(), rack)
                })
                .collect(),
            bag,
            state.turn,
        )
    }

    // AT through the star, EA under it (making TE down), then TEA down column
    // H from the T, the first mover's second A
    const GAME: &[&str] = &[
        "new 7",
        "rack AETAETE",
        "play 8G AT",
        "rack TEATEAT",
        "play 9H EA",
        "play H8 TEA",
    ];

    #[test]
    #[inline]
    fn a_play_given_by_its_word_and_score_finds_its_place() {
        let mut by_coord = session();
        for line in GAME {
            run(&mut by_coord, line).unwrap();
        }
        let mut by_word = session();
        for line in ["new 7", "rack AETAETE"] {
            run(&mut by_word, line).unwrap();
        }
        // through the center square, four places score the same
        let err = run(&mut by_word, "play AT 4").unwrap_err().to_string();
        assert!(
            err.contains("more than one place: 8G AT 4, 8H AT 4, H7 AT 4, H8 AT 4"),
            "{err}"
        );
        assert!(
            run(&mut by_word, "play QI")
                .unwrap_err()
                .to_string()
                .contains("goes nowhere")
        );
        for line in ["play 8G AT", "rack TEATEAT"] {
            run(&mut by_word, line).unwrap();
        }
        let err = run(&mut by_word, "play EA 9").unwrap_err().to_string();
        assert!(err.starts_with("no place scores 9: "), "{err}");
        assert!(err.contains("9H EA 5"), "{err}");
        // with no score, every place; with its score, the one
        let err = run(&mut by_word, "play TEA").unwrap_err().to_string();
        assert!(err.contains("H8 TEA 3"), "{err}");
        for line in ["play 9H EA", "play TEA 3"] {
            run(&mut by_word, line).unwrap();
        }
        assert_eq!(by_word.gcg_text().unwrap(), by_coord.gcg_text().unwrap());
    }

    #[test]
    #[inline]
    fn a_word_typed_alone_goes_where_it_fits_whatever_words_it_forms() {
        // TEEE, four letters, so in no list of the tiny lexicon, fits one
        // place, down from the T of AT: typed alone it is played there, and
        // with its score too, but not with another score
        let start = ["new 7", "rack AETAETE", "play 8G AT", "rack EEE"];
        let mut alone = session();
        for line in start.iter().chain(&["play TEEE"]) {
            run(&mut alone, line).unwrap();
        }
        let played = alone.game.as_ref().unwrap().turns[1].play.clone();
        let movegen::Play::Place {
            down,
            lane,
            idx,
            score,
            ..
        } = &played
        else {
            panic!("not a placement");
        };
        assert_eq!((*down, *lane, *idx), (true, 7, 7));
        let score = score.descaled().raw();
        let mut scored = session();
        for line in start {
            run(&mut scored, line).unwrap();
        }
        assert!(run(&mut scored, &format!("play TEEE {}", score + 1)).is_err());
        run(&mut scored, &format!("play TEEE {score}")).unwrap();
        assert!(scored.game.as_ref().unwrap().turns[1].play == played);
    }

    #[test]
    #[inline]
    fn a_sessions_log_replays_to_the_same_state() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        assert_eq!(log_of(&first), GAME);
        let mut second = session();
        for line in log_of(&first).clone() {
            run(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
        // the first mover's moves: AT, doubled on the star, for 4, and TEA for
        // 3
        assert_eq!(
            first.state.players[0].score,
            equity::Points::new(7).scaled()
        );
    }

    #[test]
    #[inline]
    fn back_and_forward_move_along_the_game_and_a_new_move_cuts_what_was_ahead() {
        let mut session = session();
        let mut states = Vec::new();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        states.push(snapshot(&session));
        // each position as its move was played from it: after the rack typed
        // for that move, where one was
        let moves = &GAME[2..];
        for (k, line) in moves.iter().enumerate() {
            run(&mut session, line).unwrap();
            if !moves
                .get(k + 1)
                .is_some_and(|next| next.starts_with("rack"))
            {
                states.push(snapshot(&session));
            }
        }
        run(&mut session, "back 2").unwrap();
        assert_eq!(snapshot(&session), states[1]);
        run(&mut session, "forward").unwrap();
        assert_eq!(snapshot(&session), states[2]);
        assert!(run(&mut session, "forward 2").is_err());
        assert!(run(&mut session, "back 4").is_err());
        // a different second move drops the third
        run(&mut session, "back").unwrap();
        run(&mut session, "rack EAT").unwrap();
        run(&mut session, "play 9G EAT").unwrap();
        assert!(run(&mut session, "forward").is_err());
        assert_eq!(session.game.as_ref().unwrap().turns.len(), 2);
    }

    #[test]
    #[inline]
    fn a_move_gone_back_to_holds_the_rack_recorded_for_it() {
        // a game of players given, typed in and loaded back from its GCG:
        // moved back to a move, the side to move holds the rack recorded for
        // that move, so gen and sim add take the move; nothing is cut, and the
        // game saved at its end is the game typed. The same move played there
        // again is played from that rack
        let mut typed = session();
        for line in [
            "player 1 given",
            "player 2 given",
            "new 7",
            "play 8G AT",
            "play 9H EA",
            "play H8 TEA",
        ] {
            run(&mut typed, line).unwrap();
        }
        let text = typed.gcg_text().unwrap();
        let mut loaded = session();
        loaded.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        let sorted = |rack: &[u8]| {
            let mut rack = rack.to_vec();
            rack.sort_unstable();
            rack
        };
        for session in [&mut typed, &mut loaded] {
            run(session, "goto 1").unwrap();
            assert_eq!(sorted(&session.state.players[1].rack), [1, 5]);
            let second = session.game.as_ref().unwrap().turns[1].play.clone();
            run(session, "gen 100").unwrap();
            let plays = &session.move_generator.plays;
            assert!(plays.iter().any(|valued| valued.play == second));
            run(session, "sim add 9H EA").unwrap();
            // the third move, TEA through the T and the E on column H, places
            // an A alone
            run(session, "forward").unwrap();
            assert_eq!(session.state.players[0].rack, [1]);
            run(session, "back 2").unwrap();
            assert_eq!(sorted(&session.state.players[0].rack), [1, 20]);
            run(session, "goto 3").unwrap();
            assert_eq!(session.gcg_text().unwrap(), text);
        }
        run(&mut typed, "goto 1").unwrap();
        run(&mut typed, "play 9H EA").unwrap();
        let game = typed.game.as_ref().unwrap();
        assert_eq!(
            (game.turns.len(), game.turns[1].rack.clone()),
            (2, Some(vec![5, 1]))
        );
    }

    #[test]
    #[inline]
    fn a_move_that_fails_changes_nothing_and_logs_nothing() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        let before = snapshot(&session);
        for bad in [
            "play 8A AT",   // misses the star
            "play 8G ZA",   // Z is not on the rack
            "play 8H AE A", // three words
            "play 8G TATT", // a T short
            "rack ZZ",      // one Z in the bag
            "play H8 AE",   // fine
        ] {
            let result = run(&mut session, bad);
            if bad == "play H8 AE" {
                assert!(result.is_ok(), "{bad}");
            } else {
                assert!(result.is_err(), "{bad}");
                assert_eq!(snapshot(&session), before, "{bad}");
            }
        }
        assert_eq!(log_of(&session).len(), 3);
    }

    #[test]
    #[inline]
    fn a_bots_move_is_logged_as_the_play_it_made_and_replays() {
        let mut first = small_bag_session();
        for line in &GAME[..2] {
            run(&mut first, line).unwrap();
        }
        run(&mut first, "bot").unwrap();
        run(&mut first, "rack TEATEAT").unwrap();
        run(&mut first, "bot simmer --iters 30 --endgame solve").unwrap();
        assert!(
            log_of(&first)[2].starts_with("play "),
            "{}",
            log_of(&first)[2]
        );
        assert!(
            log_of(&first)[4].starts_with("play "),
            "{}",
            log_of(&first)[4]
        );
        assert!(!log_of(&first).iter().any(|line| line.starts_with("bot")));
        let mut second = small_bag_session();
        for line in log_of(&first).clone() {
            run(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&first), snapshot(&second));
        run(&mut first, "bot simmer --iters 0").unwrap();
        assert!(log_of(&first).last().unwrap().starts_with("play "));
        for line in [
            "bot deft",
            "bot dynamic",
            "bot simmer-dynamic-root --iters 8",
            "bot hasty --tilt 2",
            "bot deft --tilt 3 --window 2",
            "bot hasty --preempty",
        ] {
            run(&mut first, line).unwrap();
            assert!(
                log_of(&first).last().unwrap().starts_with("play "),
                "{line}"
            );
        }
        let before = log_of(&first).len();
        for bad in [
            "bot hasty --window 2",
            "bot deft --time-ms 9",
            "bot hasty --winpct no-such-table.csv",
        ] {
            assert!(run(&mut first, bad).is_err(), "{bad}");
        }
        assert_eq!(log_of(&first).len(), before);
    }

    #[test]
    #[inline]
    fn a_player_keeps_its_bot_and_shows_it_by_its_settings() {
        let mut session = session();
        let bad = "player 2 bot hasty --window 2";
        assert!(run(&mut session, bad).is_err(), "{bad}");
        assert!(matches!(session.players[1], PlayerKind::Human), "{bad}");
        for (line, shown) in [
            ("player 2 bot", "bot hasty"),
            ("player 2 bot deft", "bot deft"),
            (
                "player 2 bot simmer --iters 500 --endgame solve",
                "bot simmer --iters 500 --endgame solve",
            ),
            (
                "player 2 bot hasty --tilt 2 --endgame deft",
                "bot hasty --endgame deft --tilt 2",
            ),
        ] {
            run(&mut session, line).unwrap();
            let PlayerKind::Bot(bot) = &session.players[1] else {
                panic!("{line}");
            };
            assert_eq!(format!("bot {}", bot.args.words()), shown, "{line}");
        }
    }

    #[test]
    #[inline]
    fn a_bots_words_split_as_a_line_back_into_the_bot() {
        use clap::Parser as _;
        // a file's name with a space, a backslash, and quotes in it
        for path in ["player values.txt", "a\\b 'c' \"d\".txt", "plain.txt"] {
            let bot = move_picker::BotArgs {
                picker: move_picker::PlayerPicker::Deft,
                positional: Some(path.into()),
                win_pct: Some(format!("{path}.csv").into()),
                challenge: move_picker::BotChallenge::Always,
                ..move_picker::BotArgs::hasty()
            };
            let line = format!("player 2 bot {}", bot.words());
            let words = shell_words::split(&line).unwrap();
            assert_eq!(words.len(), 8, "{line}");
            let parsed = move_picker::BotArgs::try_parse_from(&words[2..]).unwrap();
            assert_eq!(parsed.words(), bot.words(), "{line}");
        }
    }

    #[test]
    #[inline]
    fn a_nonstandard_game_takes_an_exchange_the_rules_forbid() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        // six tiles left in the bag, under the seven an exchange needs (each
        // change to the game deals it again, so again after one)
        let six = |session: &mut Session| {
            while session.state.bag.len() > 6 {
                let tile = session.state.bag.as_slice()[0];
                session.state.bag.remove_tile(tile).unwrap();
            }
        };
        six(&mut session);
        let alphabet = &session.game_config.alphabet().clone();
        let rack = session.state.current_player().rack.clone();
        let one = alphabet.fmt_rack(&rack[..1]).to_string();
        let all = alphabet.fmt_rack(&rack).to_string();
        let err = run(&mut session, &format!("play exch {one}"))
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "not enough tiles to allow exchanges (nonstandard on takes it)"
        );
        run(&mut session, "nonstandard on").unwrap();
        six(&mut session);
        // more tiles than the bag holds cannot be exchanged at all
        let err = run(&mut session, &format!("play exch {all}"))
            .unwrap_err()
            .to_string();
        assert_eq!(err, "cannot exchange more tiles than the bag holds");
        run(&mut session, &format!("play exch {one}")).unwrap();
        let turn = session.game.as_ref().unwrap().turns.last().unwrap();
        assert!(matches!(&turn.play, movegen::Play::Exchange { tiles } if tiles[..] == rack[..1]));
    }

    #[test]
    #[inline]
    fn a_nonstandard_game_takes_a_placement_the_rules_forbid() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        // seed 7 gives player 1 an N and two O's: play refuses a first move
        // off the star, as it does a lone tile
        let err = run(&mut session, "play 1A NO").unwrap_err().to_string();
        assert_eq!(
            err,
            format!("word does not cover starting square {NONSTANDARD}")
        );
        let err = run(&mut session, "play H8 O").unwrap_err().to_string();
        assert_eq!(err, format!("word is too short {NONSTANDARD}"));
        run(&mut session, "nonstandard on").unwrap();
        run(&mut session, "play H8 O").unwrap();
        // player 2 gets G, E, and T: a move that touches nothing on the board
        run(&mut session, "nonstandard off").unwrap();
        let err = run(&mut session, "play 1A GET").unwrap_err().to_string();
        assert_eq!(
            err,
            format!("word is detached from existing tiles {NONSTANDARD}")
        );
        run(&mut session, "nonstandard on").unwrap();
        run(&mut session, "play 1A GET").unwrap();
        assert_eq!(session.game.as_ref().unwrap().turns.len(), 2);
        // what no board can hold is still refused: a tile on one already there
        let err = run(&mut session, "play 1A NO").unwrap_err().to_string();
        assert!(err.contains("found on board"), "{err}");
    }

    #[test]
    #[inline]
    fn a_challenge_takes_back_a_move_the_rules_forbid() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        run(&mut session, "nonstandard on").unwrap();
        // a first move off the star is taken back: a word (TE) or not (NO)
        run(&mut session, "play 1A NO").unwrap();
        run(&mut session, "challenge").unwrap();
        run(&mut session, "play 1A TE").unwrap();
        run(&mut session, "challenge").unwrap();
        let turns = &session.game.as_ref().unwrap().turns;
        assert!(turns[0].withdrawn() && turns[1].withdrawn());
        assert_eq!(session.state.turn, 0);
        // an exchange the rules allow stands at no cost to the challenger: no
        // bonus to its player, and under double no turn lost
        run(&mut session, "play exch O").unwrap();
        run(&mut session, "challenge").unwrap();
        let turn = &session.game.as_ref().unwrap().turns[2];
        assert!(!turn.withdrawn() && turn.bonus().is_none());
        assert_eq!(session.state.players[0].score.raw(), 0);
        assert_eq!(session.state.turn, 1);
        run(&mut session, "challenges double").unwrap();
        run(&mut session, "play exch G").unwrap();
        run(&mut session, "challenge").unwrap();
        assert_eq!(session.game.as_ref().unwrap().turns.len(), 4);
        assert_eq!(session.state.turn, 0, "player 1 kept the turn");
        // withdraw takes an exchange back only in a nonstandard game, as it
        // does a placement; the turn is gone; the rack and the bag are as
        // before it
        let alphabet = &session.game_config.alphabet().clone();
        let rack = session.state.current_player().rack.clone();
        let one = alphabet.fmt_rack(&rack[..1]).to_string();
        let before = snapshot(&session);
        run(&mut session, &format!("play exch {one}")).unwrap();
        run(&mut session, "nonstandard off").unwrap();
        let err = run(&mut session, "withdraw").unwrap_err().to_string();
        let only = "only a move that placed tiles is withdrawn";
        assert_eq!(err, format!("{only} {NONSTANDARD}"));
        run(&mut session, "nonstandard on").unwrap();
        run(&mut session, "withdraw").unwrap();
        let after = snapshot(&session);
        assert_eq!(
            (&after.0, &after.1, &after.2),
            (&before.0, &before.1, &before.2)
        );
        assert_eq!(after.3, 1);
        // play lays whole racks where the rules forbid until the bag holds
        // under the seven an exchange needs
        let mut at = (1..=15).flat_map(|row| ["A", "I"].map(move |col| format!("{row}{col}")));
        while session.state.bag.len() >= 7 {
            let rack = session.state.current_player().rack.clone();
            let word = alphabet.fmt_rack(&rack).to_string().replace('?', "a");
            let line = format!("play {} {word}", at.next().unwrap());
            run(&mut session, &line).unwrap();
        }
        let rack = session.state.current_player().rack.clone();
        let one = alphabet.fmt_rack(&rack[..1]).to_string();
        let before = snapshot(&session);
        run(&mut session, &format!("play exch {one}")).unwrap();
        run(&mut session, "challenge").unwrap();
        let after = snapshot(&session);
        assert_eq!(
            (&after.0, &after.1, &after.2),
            (&before.0, &before.1, &before.2)
        );
        assert_ne!(after.3, before.3);
        let turns = &session.game.as_ref().unwrap().turns;
        assert!(turns.last().unwrap().withdrawn());
        // its GCG gives the exchange, then takes it back, and reads back as
        // the same game
        let text = session.gcg_text().unwrap();
        assert!(text.contains(&format!(" -{one} +0 ")), "{text}");
        assert!(text.contains(" -- -0 "), "{text}");
        let mut second = self::session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&second), snapshot(&session));
        assert_eq!(second.gcg_text().unwrap(), text);
    }

    #[test]
    #[inline]
    fn a_penalty_takes_points_off_a_player_and_reads_back_from_gcg() {
        let mut session = session();
        for line in GAME {
            run(&mut session, line).unwrap();
        }
        let score = |session: &Session, player: usize| session.state.players[player].score.raw();
        let (first, second) = (score(&session, 0), score(&session, 1));
        // 30 off player 1, as for an exchange the rules forbid found late, and
        // 5 given back to player 2
        run(&mut session, "penalty 1 30").unwrap();
        run(&mut session, "penalty 2 -5").unwrap();
        let points = |n| equity::Points::new(n).scaled().raw();
        assert_eq!(first - score(&session, 0), points(30));
        assert_eq!(score(&session, 1) - second, points(5));
        // a move after them keeps them
        run(&mut session, "play pass").unwrap();
        assert_eq!(first - score(&session, 0), points(30));
        // the move list gives each under the move it followed, with the total
        // it left its player
        let mut rows = Vec::new();
        session.move_rows(&mut rows).unwrap();
        let rows = String::from_utf8(rows).unwrap();
        let total = |player: usize| session.state.players[player].score.descaled();
        let given = format!(
            "\n    penalty: p1 -30 (total {})\n    penalty: p2 +5 (total {})\n",
            total(0),
            total(1)
        );
        assert!(rows.contains(&given), "{rows}");
        // each by the player's nickname, as the player column gives it
        run(&mut session, "nick 2 bob").unwrap();
        let mut rows = Vec::new();
        session.move_rows(&mut rows).unwrap();
        let rows = String::from_utf8(rows).unwrap();
        assert!(rows.contains("\n    penalty: bob +5 (total "), "{rows}");
        // its GCG gives each after the move it followed, and reads back
        let text = session.gcg_text().unwrap();
        assert!(text.contains(" (penalty) -30 "), "{text}");
        assert!(text.contains(" (penalty) +5 "), "{text}");
        let mut other = self::session();
        other.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&other), snapshot(&session));
        assert_eq!(other.gcg_text().unwrap(), text);
        assert!(run(&mut session, "penalty 3 1").is_err());
    }

    #[test]
    #[inline]
    fn a_nonstandard_game_misscores_a_pass_or_an_exchange() {
        let mut session = session();
        for line in GAME {
            run(&mut session, line).unwrap();
        }
        // player 2 exchanges: a misscore of it waits for nonstandard on
        run(&mut session, "play exch T").unwrap();
        let only = "only a move on the board can be misscored";
        let err = run(&mut session, "adjust -30").unwrap_err().to_string();
        assert_eq!(err, format!("{only} {NONSTANDARD}"));
        let score = |session: &Session| session.state.players[1].score.raw();
        let before = score(&session);
        run(&mut session, "nonstandard on").unwrap();
        run(&mut session, "adjust -30").unwrap();
        let points = equity::Points::new(30).scaled().raw();
        assert_eq!(before - score(&session), points);
        // player 1 passes, scoring 2
        run(&mut session, "play pass").unwrap();
        run(&mut session, "adjust 2").unwrap();
        // its GCG gives each score, signed, with the board's in a note, and
        // reads back in a game that turns nonstandard on for it
        let text = session.gcg_text().unwrap();
        assert!(text.contains(" -T -30 "), "{text}");
        assert!(text.contains(" - +2 "), "{text}");
        assert!(text.contains(&format!("{GCG_CORRECT}0\n")), "{text}");
        let mut other = self::session();
        other.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&other), snapshot(&session));
        assert_eq!(other.gcg_text().unwrap(), text);
    }

    #[test]
    #[inline]
    fn a_sim_drops_every_candidate_and_takes_one_back() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "sim 32").unwrap();
        let texts = (candidates_of(&mut session).iter())
            .filter(|c| c.state == "running")
            .map(|c| session.play_text(&c.play))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(texts.len() > 1, "{texts:?}");
        // the last candidate goes as the others do
        for text in &texts {
            run(&mut session, &format!("sim drop {text}")).unwrap();
        }
        assert_eq!(running(&mut session), 0);
        // a sim with no candidate in runs nothing and shows nothing
        run(&mut session, "sim 16").unwrap();
        run(&mut session, "sim show 3").unwrap();
        // one held out already is only unpinned
        run(&mut session, &format!("sim drop {}", texts[0])).unwrap();
        assert_eq!(running(&mut session), 0);
        // one added back comes in with what it had
        run(&mut session, &format!("sim add {}", texts[0])).unwrap();
        assert_eq!(running(&mut session), 1);
    }

    #[test]
    #[inline]
    fn a_sim_runs_takes_candidates_in_and_out_and_ends_with_a_change() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        let before = snapshot(&session);
        run(&mut session, "sim 32").unwrap();
        let found = session
            .sim_found(32, 32, std::time::Instant::now())
            .unwrap();
        assert!(found.starts_with("sim: 32 more iterations, "), "{found}");
        assert!(
            found.contains(", best ") && found.lines().count() == 1,
            "{found}"
        );
        let candidates = candidates_of(&mut session);
        let field = (candidates.iter())
            .map(|c| c.play.clone())
            .collect::<Vec<_>>();
        // the candidates still in were rolled out on every iteration; the
        // leader (whose difference with itself is zero) can never leave
        let active = (0..candidates.len())
            .filter(|&at| candidates[at].state == "running")
            .collect::<Vec<_>>();
        assert!(active.iter().all(|&at| candidates[at].rollouts == 32.0));
        let leader = (active.iter().copied())
            .max_by(|&a, &b| candidates[a].mean.total_cmp(&candidates[b].mean))
            .unwrap();
        let other = *active.iter().find(|&&at| at != leader).unwrap();
        // a candidate dropped sits out while the leader goes on
        let other_text = session.play_text(&field[other]).unwrap();
        run(&mut session, &format!("sim drop {other_text}")).unwrap();
        run(&mut session, "sim 16").unwrap();
        let rollouts = |session: &mut Session, at: usize| candidates_of(session)[at].rollouts;
        assert_eq!(rollouts(&mut session, other), 32.0);
        assert_eq!(rollouts(&mut session, leader), 48.0);
        run(&mut session, &format!("sim drop {other_text}")).unwrap();
        assert_eq!(rollouts(&mut session, other), 32.0);
        // added back with what it had; a move outside the field joins as a new
        // candidate
        run(&mut session, &format!("sim add {other_text}")).unwrap();
        run(&mut session, &format!("sim add {other_text}")).unwrap();
        let mut all = movegen::KurniaMoveGenerator::new(&session.game_config);
        all.gen_moves_unfiltered(&movegen::GenMovesParams {
            board_snapshot: &movegen::BoardSnapshot::new(
                &session.state.board_tiles,
                &session.game_config,
                &movegen::Vocab::bare(session.kwg().unwrap()),
                &session.klv,
            ),
            rack: &session.state.current_player().rack,
            max_gen: usize::MAX,
            num_exchanges_by_this_player: 0,
            pass_policy: movegen::PassPolicy::AsACandidate,
            dynamic_leaves: None,
        })
        .unwrap();
        let outside = all
            .plays
            .iter()
            .map(|v| v.play.clone())
            .find(|play| !field.contains(play))
            .expect("a move outside the field");
        let outside = session.play_text(&outside).unwrap();
        run(&mut session, &format!("sim add {outside}")).unwrap();
        run(&mut session, "sim 16").unwrap();
        // the candidate added back went on from where it was
        assert_eq!(rollouts(&mut session, other), 48.0);
        assert_eq!(rollouts(&mut session, leader), 64.0);
        let last = candidates_of(&mut session).len() - 1;
        assert_eq!(rollouts(&mut session, last), 16.0);
        // the game is untouched and nothing is logged; then a move ends the
        // sim
        assert_eq!(snapshot(&session), before);
        assert_eq!(log_of(&session).len(), 2);
        run(&mut session, "play 8G AT").unwrap();
        assert!(session.sim.is_none());
        assert!(run(&mut session, "sim drop 8G AT").is_err());
        // with no sim, adding a move the field already holds starts the sim
        run(&mut session, "sim 1").unwrap();
        let first = candidates_of(&mut session).swap_remove(0).play;
        let first = session.play_text(&first).unwrap();
        run(&mut session, "sim stop").unwrap();
        run(&mut session, &format!("sim add {first}")).unwrap();
        assert!(session.sim.is_some());
    }

    #[test]
    #[inline]
    fn a_sims_rollout_searches_are_set_for_the_sims_after_them() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "sim 1").unwrap();
        run(&mut session, "sim endgame 3 7").unwrap();
        assert!(session.sim.is_none() && session.sim_kept.is_none());
        run(&mut session, "sim emptying 4 2").unwrap();
        assert!(matches!(
            session.sim_endgame,
            Some(simmer::EndgameSearch {
                plies,
                most_in_bag: Some(7),
            }) if plies.get() == 3
        ));
        assert!(matches!(
            session.sim_emptying,
            Some(simmer::EmptyingSearch { moves, plies }) if moves.get() == 4 && plies.get() == 2
        ));
        run(&mut session, "sim endgame 5").unwrap();
        assert!(matches!(
            session.sim_endgame,
            Some(simmer::EndgameSearch {
                plies,
                most_in_bag: None,
            }) if plies.get() == 5
        ));
        run(&mut session, "sim 1").unwrap();
        assert!(session.sim.is_some());
        run(&mut session, "sim endgame off").unwrap();
        run(&mut session, "sim emptying off").unwrap();
        assert!(session.sim_endgame.is_none() && session.sim_emptying.is_none());
        assert_eq!(
            &log_of(&session)[2..],
            [
                "sim endgame 3 7",
                "sim emptying 4 2",
                "sim endgame 5",
                "sim endgame off",
                "sim emptying off"
            ]
        );
    }

    #[test]
    #[inline]
    fn a_move_added_to_a_sim_in_another_spelling_is_the_same_candidate() {
        let mut session = session();
        for line in &GAME[..4] {
            run(&mut session, line).unwrap();
        }
        for spellings in [
            &["exch AE", "exch EA"][..],
            &["H8 TEA", "H8 .EA", "H8 (T)EA"],
        ] {
            run(&mut session, &format!("sim add {}", spellings[0])).unwrap();
            let candidates = candidates_of(&mut session).len();
            for spelling in &spellings[1..] {
                run(&mut session, &format!("sim add {spelling}")).unwrap();
                assert_eq!(candidates_of(&mut session).len(), candidates, "{spelling}");
            }
        }
    }

    // what a test reads of a candidate of the session's sim: its play, whether
    // it was withdrawn, where it stands, whether it is pinned, its rollouts,
    // and their objective's mean
    struct Candidate {
        play: movegen::Play,
        withdrawn: bool,
        state: &'static str,
        pinned: bool,
        rollouts: f64,
        mean: f64,
    }

    // the session's sim's candidates, in the order they joined
    fn candidates_of(session: &mut Session) -> Vec<Candidate> {
        let sim = &mut session.sim.as_mut().unwrap().sim;
        (sim.candidates())
            .map(|c| Candidate {
                play: c.play.clone(),
                withdrawn: c.challenged_off,
                state: c.state.name(),
                pinned: c.pinned,
                rollouts: c.objective.count(),
                mean: c.objective.mean(),
            })
            .collect()
    }

    // how many of the session's sim's candidates run
    fn running(session: &mut Session) -> usize {
        (candidates_of(session).iter())
            .filter(|c| c.state == "running")
            .count()
    }

    // a move as sim add takes it, its flags among its words
    fn sim_add(commands: &mut clap::Command, line: &str) -> commands::Held {
        let line = format!("sim add {line}");
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        match commands::parse(commands, &words) {
            Ok(Command::Analysis(commands::AnalysisCommand::Sim {
                what: Some(commands::Sim::Add(held)),
                ..
            })) => held,
            _ => panic!("not a move sim add takes: {line}"),
        }
    }

    // the candidate a sim move names, read as sim add reads it
    fn sim_index_of(session: &mut Session, line: &str) -> usize {
        let held = sim_add(&mut session.commands.lock().unwrap(), line);
        let held = session.sim_held(&held).unwrap();
        (candidates_of(session).iter())
            .position(|c| c.play == held.play && c.withdrawn == held.challenged_off)
            .unwrap()
    }

    #[test]
    #[inline]
    fn a_sim_takes_a_phony() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        // TEAT, of four letters, is no word of the tiny lexicon: it stands, as
        // a phony no one challenged would, and is rolled out on every
        // iteration
        run(&mut session, "sim add 8G TEAT").unwrap();
        run(&mut session, "sim pin 8G TEAT").unwrap();
        run(&mut session, "sim 8").unwrap();
        let phony = sim_index_of(&mut session, "8G TEAT");
        let candidate = candidates_of(&mut session).swap_remove(phony);
        assert!(matches!(
            &candidate.play,
            movegen::Play::Place { score, .. } if score.raw() > 0
        ));
        assert_eq!(candidate.rollouts, 8.0);
        run(&mut session, "sim against 8G TEAT").unwrap();
        run(&mut session, "sim drop 8G TEAT").unwrap();
    }

    #[test]
    #[inline]
    fn a_sim_takes_a_bonus() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        // a placement with five more points, and with two fewer, beside itself
        // as scored: each a candidate of its own, each rolled out on every
        // iteration
        run(&mut session, "sim pin 8G TEAT").unwrap();
        run(&mut session, "sim pin 8G TEAT --bonus 5").unwrap();
        run(&mut session, "sim pin 8G TEAT --bonus -2").unwrap();
        // no points more is the play as scored: the same candidate, added
        // again
        run(&mut session, "sim add 8G TEAT --bonus 0").unwrap();
        let plain = sim_index_of(&mut session, "8G TEAT");
        let bonus = sim_index_of(&mut session, "8G TEAT --bonus 5");
        let fewer = sim_index_of(&mut session, "8G TEAT --bonus -2");
        assert_eq!(sim_index_of(&mut session, "8G TEAT --bonus 0"), plain);
        let candidates = candidates_of(&mut session);
        let score = |index: usize| match &candidates[index].play {
            movegen::Play::Place { score, .. } => score.raw(),
            movegen::Play::Exchange { .. } => 0,
        };
        assert_eq!(score(bonus), score(plain) + 5 * equity::SCALE);
        assert_eq!(score(fewer), score(plain) - 2 * equity::SCALE);
        run(&mut session, "sim 8").unwrap();
        let candidates = candidates_of(&mut session);
        for index in [plain, bonus, fewer] {
            assert_eq!(candidates[index].rollouts, 8.0);
        }
        run(&mut session, "sim against 8G TEAT --bonus 5").unwrap();
        run(&mut session, "sim drop 8G TEAT --bonus 5").unwrap();
        run(&mut session, "sim show 3").unwrap();
        // a bonus is a placement's
        assert!(run(&mut session, "sim add exch AE --bonus 5").is_err());
    }

    #[test]
    #[inline]
    fn a_sim_takes_a_play_withdrawn() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        // a placement withdrawn, scoring nothing, beside itself standing and
        // with five more points: each a candidate of its own
        for line in [
            "sim add 8G TEAT",
            "sim add 8G TEAT --bonus 5",
            "sim add 8G TEAT --withdraw",
            "sim add pass",
        ] {
            run(&mut session, line).unwrap();
        }
        let standing = sim_index_of(&mut session, "8G TEAT");
        let bonus = sim_index_of(&mut session, "8G TEAT --bonus 5");
        let withdrawn = sim_index_of(&mut session, "8G TEAT --withdraw");
        let pass = sim_index_of(&mut session, "pass");
        let candidates = candidates_of(&mut session);
        let score = |index: usize| match &candidates[index].play {
            movegen::Play::Place { score, .. } => score.raw(),
            movegen::Play::Exchange { .. } => 0,
        };
        assert!(score(standing) > 0);
        assert_eq!(score(bonus), score(standing) + 5 * equity::SCALE);
        assert_eq!(score(withdrawn), 0);
        assert_eq!(
            [standing, bonus, withdrawn].map(|index| candidates[index].withdrawn),
            [false, false, true]
        );
        // each is rolled out on every iteration; withdrawn, as a play
        // challenged off is: as the pass, iteration for iteration (simmer's
        // a_play_challenged_off_rolls_out_as_a_pass_but_for_its_turns)
        run(&mut session, "sim pin 8G TEAT --withdraw").unwrap();
        run(&mut session, "sim 8").unwrap();
        let candidates = candidates_of(&mut session);
        for index in [standing, bonus, withdrawn, pass] {
            assert_eq!(candidates[index].rollouts, 8.0);
        }
        let sim = &mut session.sim.as_mut().unwrap().sim;
        let off = sim.against(withdrawn, pass).unwrap().objective;
        assert_eq!((off.mean(), off.count()), (0.0, 8.0));
        run(&mut session, "sim against 8G TEAT --withdraw").unwrap();
        run(&mut session, "sim show 3").unwrap();
        // a pass taken back is a candidate of its own beside the pass, as a
        // placement withdrawn is beside itself standing
        run(&mut session, "sim add pass --withdraw").unwrap();
        let pass_withdrawn = sim_index_of(&mut session, "pass --withdraw");
        assert_ne!(pass_withdrawn, pass);
        assert!(candidates_of(&mut session)[pass_withdrawn].withdrawn);
    }

    #[test]
    #[inline]
    fn a_sim_shows_its_candidates_against_a_move() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "sim 32").unwrap();
        let candidates = candidates_of(&mut session);
        let leader = (0..candidates.len())
            .filter(|&at| candidates[at].state == "running")
            .max_by(|&a, &b| candidates[a].mean.total_cmp(&candidates[b].mean))
            .unwrap();
        let sim = &mut session.sim.as_mut().unwrap().sim;
        // the leader less itself: nothing, on every iteration it ran
        let itself = sim.against(leader, leader).unwrap().objective;
        assert_eq!((itself.mean(), itself.count()), (0.0, 32.0));
        let text = session.play_text(&candidates[leader].play).unwrap();
        run(&mut session, &format!("sim against {text}")).unwrap();
    }

    #[test]
    #[inline]
    fn a_pinned_candidate_stays_in_the_sim_until_dropped() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "sim 32").unwrap();
        let candidates = candidates_of(&mut session);
        let worst = (0..candidates.len())
            .min_by(|&a, &b| candidates[a].mean.total_cmp(&candidates[b].mean))
            .unwrap();
        let text = session.play_text(&candidates[worst].play).unwrap();
        run(&mut session, &format!("sim pin {text}")).unwrap();
        run(&mut session, "sim 64").unwrap();
        let candidates = candidates_of(&mut session);
        assert_eq!(candidates[worst].state, "running");
        assert!((0..candidates.len()).all(|at| candidates[at].pinned == (at == worst)));
        run(&mut session, &format!("sim drop {text}")).unwrap();
        assert!(candidates_of(&mut session).iter().all(|c| !c.pinned));
    }

    #[test]
    #[inline]
    fn a_given_players_tiles_taken_back_stay_known_until_played() {
        let mut session = session();
        for line in &GAME[..3] {
            run(&mut session, line).unwrap();
        }
        let rack = |session: &Session| {
            let mut rack = session.state.players[1].rack.clone();
            rack.sort_unstable();
            rack
        };
        for line in ["player 2 given", "rack EEE", "play H8 TEEE", "challenge"] {
            run(&mut session, line).unwrap();
        }
        assert_eq!(rack(&session), [5, 5, 5]);
        run(&mut session, "play pass").unwrap();
        assert_eq!(rack(&session), [5, 5, 5]);
        // a second phony taken back adds what it needed to what was known
        for line in ["play H8 TEEA", "challenge", "play pass"] {
            run(&mut session, line).unwrap();
        }
        assert_eq!(rack(&session), [1, 5, 5, 5]);
        run(&mut session, "play 9H EA").unwrap();
        assert_eq!(rack(&session), [5, 5]);
    }

    #[test]
    #[inline]
    fn a_sim_deals_a_player_its_known_tiles_on_every_iteration() {
        // a given player's phony challenged off leaves its tiles known on its
        // rack; a sim by the other player deals them to it on every iteration
        let mut session = session();
        for line in &GAME[..3] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "player 2 given").unwrap();
        run(&mut session, "rack EEE").unwrap();
        run(&mut session, "play H8 TEEE").unwrap();
        run(&mut session, "challenge").unwrap();
        let (kept, packed) = session.sim_leaves().unwrap();
        assert!(packed.is_empty());
        assert!(!kept.is_empty());
        assert!(kept.iter().all(|(leave, _)| opponent::holds_known(
            leave,
            &[5, 5, 5],
            &mut Vec::new()
        )));
        let mut simmer = simmer::Simmer::new(
            &session.game_config,
            simmer::RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        (simmer.prepare(
            &session.game_config,
            &session.filled_state(),
            &simmer::SimChoices {
                num_sim_plies: 2,
                report_win_prob: false,
                kept_leaves: &kept,
                packed: &[],
                opponents_pass: false,
            },
        ))
        .unwrap();
        let pristine = simmer.prepared_state().clone();
        for iteration in 1..=20 {
            simmer.restore_prepared(&pristine);
            simmer.reseed(iteration);
            simmer.prepare_iteration(None).unwrap();
            let rack = &simmer.prepared_state().players[1].rack;
            assert!(
                rack.iter().filter(|&&tile| tile == 5).count() >= 3,
                "{rack:?}"
            );
        }
    }

    // the last mover's leaves are dealt to it, never to the side to move: a
    // player alone made the last move itself, so its sims deal no one's leaves
    // and keep its rack as it is, at its first move and at later ones
    #[test]
    #[inline]
    fn a_sim_of_a_player_alone_keeps_its_own_rack() {
        for (players, rules) in
            (1..=4).flat_map(|players| ["classic", "jumbled"].map(|rules| (players, rules)))
        {
            let mut session = session();
            let preset = format!("preset english --players {players} --rules {rules}");
            for line in [&preset[..], "new 7"] {
                run(&mut session, line).unwrap();
            }
            for (moves, (rack, play)) in [
                ("rack AETAETE", "play 8G AT"),
                ("rack TEATEAT", "play 9H EA"),
                ("rack AEEIORR", "play pass"),
            ]
            .into_iter()
            .enumerate()
            {
                run(&mut session, rack).unwrap();
                let told = format!("{players} players, {rules}, after {moves} moves");
                let mover = session.state.turn as usize;
                let (kept, packed) = session.sim_leaves().unwrap();
                assert!(kept.is_empty(), "{told}");
                let holders = packed.iter().map(|kept| usize::from(kept.player));
                let last = (moves > 0 && players > 1).then(|| (mover + players - 1) % players);
                assert!(holders.eq(last), "{told}");
                let filled = session.filled_state();
                let mut simmer = simmer::Simmer::new(
                    &session.game_config,
                    simmer::RolloutPolicy {
                        positional: None,
                        endgame_search: None,
                        emptying_search: None,
                        exact_emptying: false,
                        exact_split: 0,
                    },
                )
                .unwrap();
                let choices = simmer::SimChoices {
                    num_sim_plies: 2,
                    report_win_prob: false,
                    kept_leaves: &kept,
                    packed: &packed,
                    opponents_pass: false,
                };
                (simmer.prepare(&session.game_config, &filled, &choices)).unwrap();
                for iteration in 1..=4 {
                    simmer.reseed(iteration);
                    simmer.prepare_iteration(None).unwrap();
                    let state = simmer.prepared_state();
                    assert_eq!(state.players[mover].rack, filled.players[mover].rack);
                }
                assert!(
                    session.bot_move(&sim_bot(4), &(None, None)).is_ok(),
                    "{told}"
                );
                run(&mut session, "sim 4").unwrap();
                run(&mut session, play).unwrap();
            }
        }
    }

    #[test]
    #[inline]
    fn a_sim_deals_a_given_mover_the_tiles_it_is_not_known_to_hold() {
        // player 1 given, known to hold only AT while the bag holds tiles: a
        // sim of their move deals them the rest of a full rack on every
        // iteration, AT always among it
        let mut session = session();
        for line in ["player 1 given", "new 7", "rack AT"] {
            run(&mut session, line).unwrap();
        }
        assert_eq!(session.state.players[0].rack, [1, 20]);
        let filled = session.filled_state();
        assert_eq!(filled.players[0].rack.len(), 7);
        assert_eq!(filled.bag.len() + 5, session.state.bag.len());
        let (kept, packed) = session.sim_leaves().unwrap();
        assert!(packed.iter().any(|kept| kept.player == 0));
        let mut simmer = simmer::Simmer::new(
            &session.game_config,
            simmer::RolloutPolicy {
                positional: None,
                endgame_search: None,
                emptying_search: None,
                exact_emptying: false,
                exact_split: 0,
            },
        )
        .unwrap();
        let choices = simmer::SimChoices {
            num_sim_plies: 2,
            report_win_prob: false,
            kept_leaves: &kept,
            packed: &packed,
            opponents_pass: false,
        };
        (simmer.prepare(&session.game_config, &filled, &choices)).unwrap();
        let pristine = simmer.prepared_state().clone();
        let mut dealt = Vec::new();
        for iteration in 1..=20 {
            simmer.restore_prepared(&pristine);
            simmer.reseed(iteration);
            simmer.prepare_iteration(None).unwrap();
            let state = simmer.prepared_state();
            let mut rack = state.players[0].rack.clone();
            assert_eq!(rack.len(), 7, "{rack:?}");
            assert!(
                opponent::holds_known(&rack, &[1, 20], &mut Vec::new()),
                "{rack:?}"
            );
            assert_eq!(state.players[1].rack.len(), 7);
            assert_eq!(state.bag.len(), filled.bag.len());
            rack.sort_unstable();
            dealt.push(rack);
        }
        assert!(dealt.iter().any(|rack| *rack != dealt[0]), "{dealt:?}");
        run(&mut session, "sim 8").unwrap();
        assert!(session.bot_move(&sim_bot(16), &(None, None)).is_ok());
        // a rack typed for a player not given is all its player holds: the sim
        // keeps it as it is, and deals no tile to it
        let mut typed = self::session();
        for line in ["new 7", "rack AT"] {
            run(&mut typed, line).unwrap();
        }
        assert_eq!(typed.filled_state().players[0].rack, [1, 20]);
        let (_, packed) = typed.sim_leaves().unwrap();
        assert!(!packed.iter().any(|kept| kept.player == 0));
        // nor to a given player known to hold a full rack
        let mut full = self::session();
        for line in ["player 1 given", "new 7", "rack AETAETE"] {
            run(&mut full, line).unwrap();
        }
        let (_, packed) = full.sim_leaves().unwrap();
        assert!(!packed.iter().any(|kept| kept.player == 0));
        assert_eq!(
            full.filled_state().players[0].rack,
            full.state.players[0].rack
        );
    }

    #[test]
    #[inline]
    fn rules_change_the_tiles_and_end_the_game() {
        // a preset by name: the game ends (its tiles were the old rules'), the
        // next game deals the new alphabet's tiles, and the log replays the
        // change; a preset that is not: nothing changes
        let mut first = session();
        for line in &GAME[..3] {
            run(&mut first, line).unwrap();
        }
        let english = first.game_config.alphabet().len();
        run(&mut first, "preset polish").unwrap();
        assert!(first.game.is_none());
        assert!(run(&mut first, "play 8G AT").is_err());
        let polish = first.game_config.alphabet().len();
        assert_ne!(polish, english);
        run(&mut first, "new 7").unwrap();
        let rack = &first.state.players[0].rack;
        assert_eq!(rack.len(), 7);
        assert!(rack.iter().all(|&t| t < polish));
        assert!(run(&mut first, "preset klingon").is_err());
        assert!(first.game.is_some());
        assert_eq!(log_of(&first).last().unwrap(), "new 7");
        assert!(log_of(&first).iter().any(|i| i == "preset polish"));
        let mut second = session();
        for line in &log_of(&first) {
            run(&mut second, line).unwrap();
        }
        assert_eq!(snapshot(&second), snapshot(&first));
        run(&mut first, "preset english").unwrap();
        assert_eq!(first.game_config.alphabet().len(), english);
        assert!(first.game.is_none());
    }

    #[test]
    #[inline]
    fn rules_drop_a_lexicon_or_leaves_with_tiles_they_lack() {
        // a lexicon and leaves holding tile 30, polish's but past english's
        // 27, stay under polish rules and go at a change to english
        use crate::bites;
        let mut session = session();
        run(&mut session, "preset polish").unwrap();
        let words: Vec<bites::Bites> = vec![[1u8, 30][..].into(), [30u8, 1][..].into()];
        let graph = |content, words: &[bites::Bites]| {
            build::build_big(
                content,
                build::BuildLayout::Wolges,
                build::BuildOrder::Sorted,
                words,
            )
            .unwrap()
        };
        let wide =
            kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&graph(build::BuildContent::Gaddawg, &words))
                .unwrap();
        session.use_kwg("wide", std::sync::Arc::new(wide)).unwrap();
        let leaves = graph(build::BuildContent::DawgOnly, &[[30u8][..].into()]);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&((leaves.len() / 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&leaves);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        session.klv =
            std::sync::Arc::new(klv::Klv::<kwg::Node24>::from_bytes_alloc(&bytes).unwrap());
        assert_eq!(
            session.klv.leave_range(),
            (equity::Equity::ZERO, equity::Equity::new(1500))
        );
        run(&mut session, "preset english").unwrap();
        assert!(session.kwg.is_none());
        assert_eq!(
            session.klv.leave_range(),
            (equity::Equity::ZERO, equity::Equity::ZERO)
        );
    }

    #[test]
    #[inline]
    fn a_sim_ends_with_a_new_game_a_gcg_load_a_lexicon_or_leaves() {
        // a sim is analysis of the game as it is, in its lexicon with its
        // leaves: a command that changes any of them ends it, as a move does
        let mut session = session();
        session
            .kwgs_read
            .insert("tiny".into(), session.kwg().unwrap().clone());
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        let text = session.gcg_text().unwrap();
        for line in ["new 7", "kwg tiny", "klv -"] {
            run(&mut session, "rack AETAETE").unwrap();
            run(&mut session, "sim 1").unwrap();
            assert!(session.sim.is_some(), "{line}");
            run(&mut session, line).unwrap();
            assert!(session.sim.is_none(), "{line}");
            assert!(run(&mut session, "sim show 3").is_err(), "{line}");
        }
        // gcg load begins with new
        run(&mut session, "rack AETAETE").unwrap();
        run(&mut session, "sim 1").unwrap();
        assert!(session.sim.is_some());
        session.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(session.sim.is_none());
        assert!(run(&mut session, "sim show 3").is_err());
    }

    #[test]
    #[inline]
    fn an_exchange_no_one_saw_shows_none_of_its_tiles() {
        let mut first = session();
        for line in ["player 2 given", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        let before = snapshot(&first);
        for line in ["play exch 3", "play pass", "play pass"] {
            run(&mut first, line).unwrap();
        }
        // listed with no tiles, as their pass is
        let racks = |session: &mut Session| {
            let (moves, _) = session.listed_moves().unwrap();
            moves.into_iter().map(|row| row.rack).collect::<Vec<_>>()
        };
        let listed = racks(&mut first);
        assert_eq!([&listed[1], &listed[3]], ["", ""]);
        let text = first.gcg_text().unwrap();
        assert!(text.contains(">p2: _______ -3 +0 "), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&second), snapshot(&first));
        assert_eq!(second.gcg_text().unwrap(), text);
        assert_eq!(racks(&mut second), racks(&mut first));
        // back before it, its mover holds none of its tiles, and the tiles
        // unseen are as they were
        run(&mut first, "goto 1").unwrap();
        assert_eq!(snapshot(&first), before);
        run(&mut second, "goto 1").unwrap();
        assert!(second.state.players[1].rack.is_empty());
    }

    #[test]
    #[inline]
    fn a_given_players_racks_go_out_as_gcg_and_come_back() {
        let mut first = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "rack 2 AT",
            "play 9H EA",
            "play H8 TEA",
            "play exch 3",
            "play pass",
            "play exch AE",
        ] {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        // the known tiles (given AT, plus the E their move needed) and an _
        // for each of the rest; an exchange of tiles no one saw, as how many,
        // from their leave, the T; one typed, as its tiles; and no note
        assert!(text.contains(">p2: ATE____ 9H EA +"), "{text}");
        assert!(text.contains(">p2: T______ -3 +0 "), "{text}");
        assert!(text.contains(">p2: AE_____ -AE +0 "), "{text}");
        assert!(!text.contains("#note"), "{text}");
        // the side to move's rack as it is, and none for player 2, who holds
        // nothing known
        let rack = first
            .game_config
            .alphabet()
            .fmt_rack(&first.state.players[0].rack);
        assert!(text.contains(&format!("\n#rack1 {rack}\n")), "{text}");
        assert!(!text.contains("#rack2"), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(matches!(second.players[1], PlayerKind::Given));
        assert_eq!(snapshot(&second), snapshot(&first));
        assert!(log_of(&second).iter().any(|i| i == "play exch 3"));
        assert_eq!(second.gcg_text().unwrap(), text);
        // back at their leave, the T: it is written as known, the rest as _
        run(&mut first, "back 4").unwrap();
        let text = first.gcg_text().unwrap();
        assert!(text.contains("\n#rack2 T______\n"), "{text}");
        let mut third = session();
        third.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&third), snapshot(&first));
        assert_eq!(third.state.players[1].rack, [20]);
    }

    #[test]
    #[inline]
    fn a_player_given_with_no_line_comes_back_given_and_one_known_in_full_human() {
        // player 2 never moved, and the game is over: nothing of theirs was
        // counted, and they have no line, so they come back given (dealt,
        // their rack would count)
        let mut first = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "end",
        ] {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        assert!(!text.contains('_'), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(matches!(second.players[1], PlayerKind::Given));
        assert_eq!(second.final_scores, first.final_scores);
        assert_eq!(snapshot(&second), snapshot(&first));
        // their racks given in full: no _ shows it, so they come back human,
        // with each rack and the end's count as the file gives them
        let mut first = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "rack 2 AETAETE",
            "play 9H EA",
            "end",
        ] {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        assert!(text.contains(">p2: AETAETE 9H EA +"), "{text}");
        assert!(!text.contains('_'), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(matches!(second.players[1], PlayerKind::Human));
        assert_eq!(second.final_scores, first.final_scores);
        assert_eq!(snapshot(&second), snapshot(&first));
        assert_eq!(second.gcg_text().unwrap(), text);
    }

    #[test]
    #[inline]
    fn six_scoreless_turns_end_the_gcg_with_each_rack_and_what_it_costs() {
        let mut first = session();
        run(&mut first, "new 7").unwrap();
        for _ in 0..6 {
            run(&mut first, "play pass").unwrap();
        }
        let text = first.gcg_text().unwrap();
        let alphabet = &first.game_config.alphabet().clone();
        for (at, player) in first.state.players.iter().enumerate() {
            let rack = alphabet.fmt_rack(&player.rack).to_string();
            assert!(
                text.contains(&format!(">p{}: {rack} ({rack}) -", at + 1)),
                "{text}"
            );
        }
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.final_scores, first.final_scores);
        assert_eq!(snapshot(&second), snapshot(&first));
    }

    // a session under rules that end the game on four passes and never on
    // scoreless turns, a move challenged off being a pass or not as given
    fn session_ending_on_passes(challenges_are_passes: bool) -> Session {
        let game_config::GameConfig::Static(english) = game_config::make_english_game_config();
        let rules = game_config::GameConfig::Static(game_config::StaticGameConfig {
            num_passes_to_end: 4,
            challenges_are_passes,
            num_zeros_to_end: 0,
            ..english
        });
        let mut session = Session::new(
            true,
            None,
            std::sync::Arc::new(rules),
            None,
            commands::shared_commands::<Words>(),
        )
        .unwrap();
        session
            .use_kwg("tiny", std::sync::Arc::new(tiny_lexicon()))
            .unwrap();
        session
    }

    #[test]
    #[inline]
    fn a_phony_taken_back_is_a_pass_only_where_the_rules_say_so() {
        // two passes, a phony taken back, then passes until the game ends on
        // four: the phony is the third where a challenge is a pass, and else
        // it ends the run, which starts again after it
        for (challenges_are_passes, passes_after) in [(true, 1), (false, 4)] {
            let mut session = session_ending_on_passes(challenges_are_passes);
            for line in [
                "new 7",
                "play pass",
                "play pass",
                "rack AETAETE",
                "play 8G AT",
                "withdraw",
            ] {
                run(&mut session, line).unwrap();
            }
            for _ in 1..passes_after {
                run(&mut session, "play pass").unwrap();
                assert!(session.final_scores.is_none(), "{challenges_are_passes}");
            }
            run(&mut session, "play pass").unwrap();
            assert!(session.final_scores.is_some(), "{challenges_are_passes}");
        }
    }

    #[test]
    #[inline]
    fn a_move_for_no_score_is_no_scoreless_turn() {
        // five passes, then two blanks played for nothing: the count starts
        // again at the move, and six passes after it end the game
        let mut session = session();
        for line in [
            "new 7",
            "play pass",
            "play pass",
            "play pass",
            "play pass",
            "play pass",
            "rack ??AETAE",
            "play 8G at",
        ] {
            run(&mut session, line).unwrap();
        }
        for _ in 1..6 {
            run(&mut session, "play pass").unwrap();
            assert!(session.final_scores.is_none());
        }
        run(&mut session, "play pass").unwrap();
        assert!(session.final_scores.is_some());
    }

    #[test]
    #[inline]
    fn a_rack_shown_at_a_scoreless_end_goes_out_as_gcg_and_comes_back() {
        let mut first = session();
        for line in ["player 2 given", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut first, line).unwrap();
        }
        for _ in 0..6 {
            run(&mut first, "play pass").unwrap();
        }
        // player 2's rack, nothing known and not shown, has no line and counts
        // nothing
        let ends = |text: &str, player: &str| {
            let lines = text.lines();
            lines
                .filter(|line| line.starts_with(player) && line.contains('('))
                .count()
        };
        let text = first.gcg_text().unwrap();
        assert_eq!((ends(&text, ">p1:"), ends(&text, ">p2:")), (1, 0), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.final_scores, first.final_scores);
        // once shown, it has its line, read back as the rack shown
        let alphabet = &first.game_config.alphabet().clone();
        let shown = alphabet
            .fmt_rack(&first.state.bag.as_slice()[..7])
            .to_string();
        run(&mut first, &format!("rack 2 {shown}")).unwrap();
        let text = first.gcg_text().unwrap();
        let cost = alphabet.rack_score(&first.state.players[1].rack).raw();
        let line = format!(">p2: {shown} ({shown}) -{cost} ");
        assert!(text.contains(&line), "{text}");
        let mut third = session();
        third.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(third.final_scores, first.final_scores);
        assert!(log_of(&third).contains(&format!("rack 2 {shown}")));
        // a cost the file gets wrong gives way to the rules' count
        let wrong = text.replace(&line, &format!(">p2: {shown} ({shown}) -{} ", cost + 1));
        let mut fourth = session();
        fourth.load_moves(&mut gcg_moves(&wrong).unwrap()).unwrap();
        assert_eq!(fourth.final_scores, first.final_scores);
    }

    #[test]
    #[inline]
    fn an_end_said_goes_out_as_gcg_and_comes_back() {
        let mut first = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack AETAETE",
            "play 8G AT",
            "play 9H EA",
            "play H8 TEA",
            "end",
        ] {
            run(&mut first, line).unwrap();
        }
        // player 1's rack counts against them; player 2's, with nothing known,
        // counts nothing
        let alphabet = &first.game_config.alphabet().clone();
        let rack = alphabet.fmt_rack(&first.state.players[0].rack).to_string();
        let cost = alphabet.rack_score(&first.state.players[0].rack).raw();
        let total = equity::Equity::new(first.final_scores.as_ref().unwrap()[0]).descaled();
        let counted = format!(">p1: {rack} ({rack}) -{cost} {total}\n");
        let text = first.gcg_text().unwrap();
        assert!(text.ends_with(&counted), "{text}");
        let loads_back = |text: &str, first: &Session| {
            let mut second = session();
            second.load_moves(&mut gcg_moves(text).unwrap()).unwrap();
            assert_eq!(second.final_scores, first.final_scores);
            assert_eq!(snapshot(&second), snapshot(first));
            assert_eq!(second.gcg_text().unwrap(), text);
            second
        };
        assert!(
            log_of(&loads_back(&text, &first))
                .iter()
                .any(|i| i == "end")
        );
        // with both shown, each rack counts against its player
        run(&mut first, "rack 2 EE").unwrap();
        let text = first.gcg_text().unwrap();
        assert!(text.contains(&counted), "{text}");
        assert!(text.contains("\n>p2: EE (EE) -2 "), "{text}");
        loads_back(&text, &first);
        // player 2 with no tiles gets twice player 1's rack, the only end line
        run(&mut first, "rack 2 -").unwrap();
        let text = first.gcg_text().unwrap();
        let score = equity::Equity::new(first.final_scores.as_ref().unwrap()[1]).descaled();
        let twice = format!(">p2: ({rack}) +{} {score}\n", 2 * cost);
        assert!(text.ends_with(&twice), "{text}");
        assert!(!text.contains(&counted), "{text}");
        loads_back(&text, &first);
        // both players given, nothing known of either: no rack to count
        let mut first = session();
        for line in [
            "player 1 given",
            "player 2 given",
            "new 7",
            "play 8G AT",
            "play 9H EA",
            "end",
        ] {
            run(&mut first, line).unwrap();
        }
        // GCG has no line for that end: it comes back not over, and the same
        // otherwise
        let text = first.gcg_text().unwrap();
        assert!(!text.contains('('), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(second.final_scores.is_none());
        assert_eq!(second.gcg_text().unwrap(), text);
        // player 1 has no tiles and nothing is known of player 2's: nothing to
        // count
        run(&mut first, "rack 1 -").unwrap();
        let text = first.gcg_text().unwrap();
        assert!(text.contains("\n>p1: () +0 4\n"), "{text}");
        loads_back(&text, &first);
    }

    #[test]
    #[inline]
    fn a_game_goes_out_as_gcg_and_comes_back_to_the_same_board_and_scores() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        for line in ["rack AAA", "play exch AA", "play pass"] {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        assert!(text.starts_with("#character-encoding UTF-8\n#player1 p1 player 1\n"));
        assert!(text.contains(">p1: AETAETE 8G AT +4 4\n"), "{text}");
        // TEA through the T and the E already on column H
        assert!(text.contains(" H8 ..A +"), "{text}");
        assert!(text.contains(">p2: AAA -AA +0 "), "{text}");
        assert!(text.contains(" - +0 "), "{text}");
        // the game is not over: each rack as it is; and the lexicon, by its
        // file's name
        assert_eq!(text.matches("\n#rack").count(), 2, "{text}");
        assert!(text.contains("\n#lexicon tiny\n"), "{text}");
        let mut moves = gcg_moves(&text).unwrap();
        // the moves, the racks, the lexicon, and the players
        assert_eq!(moves.len(), 5 + 2 + 1 + 2);
        let lexicon = |m: &GcgMove| matches!(&m.kind, GcgKind::Lexicon(name) if name == "tiny");
        assert!(moves.iter().any(lexicon));
        let mut second = session();
        second.load_moves(&mut moves).unwrap();
        assert_eq!(snapshot(&second), snapshot(&first));
        assert_eq!(second.gcg_text().unwrap(), text);
        let scores = |s: &Session| s.state.players.iter().map(|p| p.score).collect::<Vec<_>>();
        // logged as the commands that made it: the players' names, a rack and
        // a play for each move, then each rack as it is
        assert!(log_of(&second)[0].starts_with("new "));
        assert_eq!(
            log_of(&second)[1..3],
            [
                r#"nick 1 "player 1" --nick "p1""#,
                r#"nick 2 "player 2" --nick "p2""#
            ]
        );
        assert_eq!(log_of(&second).len(), 3 + 2 * 5 + 2);
        assert_eq!(log_of(&second)[3..5], ["rack AETAETE", "play 8G AT"]);
        // a score changed in the file is taken (a score the board does not
        // make is a misscore), and every total after it follows
        let wrong = text.replace("8G AT +4 4", "8G AT +5 4");
        let mut third = session();
        third.load_moves(&mut gcg_moves(&wrong).unwrap()).unwrap();
        let point = equity::Points::new(1).scaled().raw();
        let score = |s: &Session| s.state.players[0].score.raw();
        assert_eq!(score(&third) - score(&first), point);
        assert!(third.gcg_text().unwrap().contains(" 8G AT +5 5\n"));
        // tiles played through in parentheses, as other programs write them,
        // even at the start of the word
        let through = text.replace(" H8 ..A +", " H8 (TE)A +");
        let mut fourth = session();
        fourth
            .load_moves(&mut gcg_moves(&through).unwrap())
            .unwrap();
        assert_eq!(fourth.state.board_tiles, first.state.board_tiles);
        assert_eq!(scores(&fourth), scores(&first));
        // a time line can give points back
        assert!(gcg_moves(">p1: ABC (time) +10 5").is_ok());
        assert!(gcg_moves(">p1: ABC 8G").is_err());
    }

    #[test]
    #[inline]
    fn a_gcg_from_elsewhere_reads_an_empty_rack_and_the_racks_after_its_last_move() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        let scores = |s: &Session| s.state.players.iter().map(|p| p.score).collect::<Vec<_>>();
        // a rack left empty is one no one saw, so the player is given
        let empty = text.replace(">p2: TEATEAT 9H", ">p2:  9H");
        assert_ne!(empty, text);
        let mut second = session();
        second.load_moves(&mut gcg_moves(&empty).unwrap()).unwrap();
        assert!(matches!(second.players[1], PlayerKind::Given));
        assert_eq!(second.state.board_tiles, first.state.board_tiles);
        assert_eq!(scores(&second), scores(&first));
        // the side to move's rack, by #incomplete
        let mut incomplete = text
            .lines()
            .filter(|line| !line.starts_with("#rack"))
            .collect::<Vec<_>>()
            .join("\n");
        incomplete.push_str("\n#incomplete AAEETTT\n");
        let mut third = session();
        third
            .load_moves(&mut gcg_moves(&incomplete).unwrap())
            .unwrap();
        assert_eq!(log_of(&third).last().unwrap(), "rack AAEETTT");
        // #rack1 is #player1's, here the second player to move
        let swapped = "#player1 bob\n#player2 ann\n>ann: AETAETE 8G AT +4 4\n#rack1 EEE\n";
        let moves = gcg_moves(swapped).unwrap();
        let last = moves.last().unwrap();
        assert!(matches!(last.kind, GcgKind::Rack));
        assert_eq!(last.player, 1);
    }

    #[test]
    #[inline]
    fn a_gcg_reads_the_same_whatever_its_line_endings() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        run(&mut first, "note the first move's note").unwrap();
        let text = first.gcg_text().unwrap();
        for ending in ["\r\n", "\r"] {
            let mut second = session();
            second
                .load_moves(&mut gcg_moves(&text.replace('\n', ending)).unwrap())
                .unwrap();
            assert_eq!(second.gcg_text().unwrap(), text, "{ending:?}");
            assert_eq!(snapshot(&second), snapshot(&first), "{ending:?}");
        }
        // the encoding declared on a line so ended counts too
        let bytes = text.replace('\n', "\r").into_bytes();
        assert_eq!(gcg_decode(&bytes).unwrap(), text.replace('\n', "\r"));
    }

    #[test]
    #[inline]
    fn a_given_play_takes_a_tile_the_other_rack_was_guessed_to_hold() {
        let mut session = session();
        for line in ["new 7", "player 1 given"] {
            run(&mut session, line).unwrap();
        }
        let state = &mut session.state;
        let left = state.bag.as_slice().to_vec();
        state.players[1].rack.extend(left);
        state.bag.set_from_iter(std::iter::empty());
        run(&mut session, "play 8G AET").unwrap();
        assert_eq!(session.state.board_tiles[111..114], [1, 5, 20]);
    }

    #[test]
    #[inline]
    fn winpct_answers_from_the_table_or_the_sigmoid() {
        let mut session = session();
        let path = std::path::PathBuf::from(format!(
            "{}/target/shell-winpct-{}.csv",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        ));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // with 50 tiles in the bag and 7 on each rack, won from 10 ahead, lost
        // from 10 behind
        std::fs::write(&path, "50,7,7,4,-10:2,10:2\n").unwrap();
        let mut said = |bag: usize, table: Option<&std::path::Path>| {
            let mut out = Vec::new();
            (session.winpct((0, Some(10)), (bag, 7, 7), table, &mut out)).unwrap();
            String::from_utf8(out).unwrap()
        };
        let (none, held, lacked) = (said(50, None), said(50, Some(&path)), said(49, Some(&path)));
        std::fs::remove_file(&path).unwrap();
        for (text, from) in [(none, "sigmoid"), (held, "table"), (lacked, "sigmoid")] {
            let lines = text.lines().collect::<Vec<_>>();
            assert_eq!(lines.len(), 2, "{text}");
            assert_eq!(lines[0], format!("spread 0: win% 50.0000 ({from})"));
            assert!(lines[1].starts_with("spread 10: win% ") && lines[1].contains(from));
        }
        let mut out = Vec::new();
        assert!(session.winpct_here(None, None, &mut out).is_err());
        run(&mut session, "new 7").unwrap();
        session.winpct_here(None, None, &mut out).unwrap();
        assert_eq!(out, b"spread 0: win% 50.0000 (sigmoid)\n");
    }

    #[test]
    #[inline]
    fn sim_cutbingo_adds_no_more_plays_than_it_is_told() {
        let mut session = small_bag_session();
        for line in ["new 7", "rack AETAETE"] {
            run(&mut session, line).unwrap();
        }
        let candidates = |session: &mut Session| {
            run(session, "sim 1").unwrap();
            let count = session.sim.as_mut().unwrap().sim.candidates().count();
            run(session, "sim stop").unwrap();
            count
        };
        assert!(run(&mut session, "sim cutbingo 0").is_err());
        let plain = candidates(&mut session);
        run(&mut session, "sim cutbingo 2").unwrap();
        let with = candidates(&mut session);
        assert!(plain <= with && with <= plain + 2, "{plain} {with}");
        run(&mut session, "sim cutbingo off").unwrap();
        assert_eq!(candidates(&mut session), plain);
    }

    #[test]
    #[inline]
    fn sim_fresh_counts_only_the_iterations_after_the_ones_run() {
        let mut session = session();
        assert!(run(&mut session, "sim fresh 2").is_err());
        for line in [
            "new 7",
            "rack AETAETE",
            "sim new --seed 3 --plies 2",
            "sim add 8G AET",
            "sim add exch A",
            "sim 2",
            "sim pause exch A",
            "sim fresh 3",
        ] {
            run(&mut session, line).unwrap();
        }
        let sim = &mut session.sim.as_mut().unwrap().sim;
        let counts = (sim.fresh(2).map(|(_, fresh)| fresh.objective.count())).collect::<Vec<_>>();
        assert_eq!(counts, [3.0]);
    }

    #[test]
    #[inline]
    fn sim_split_values_each_candidate_over_every_deal() {
        for (split, deals) in [("sim split 1", Some(2)), ("sim split 0", None)] {
            let mut session = session();
            run(&mut session, "new 7").unwrap();
            run(&mut session, split).unwrap();
            small_endgame(&mut session, (0, 0));
            // seven tiles taken off leave two blanks and six As unseen: a
            // rack, and an A or a blank in the bag
            session.state.board_tiles[..7].fill(0);
            for line in ["sim new --seed 1 --plies 2", "sim add pass", "sim 8"] {
                run(&mut session, line).unwrap();
            }
            let sim = &mut session.sim.as_mut().unwrap().sim;
            let rows = sim.candidates().map(|c| c.exact.map(|row| row.deals));
            assert_eq!(rows.collect::<Vec<_>>(), [deals], "{split}");
        }
    }

    #[test]
    #[inline]
    fn review_grades_by_a_sim_or_a_solve_and_says_a_challenge_failed() {
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AET", "challenge"] {
            run(&mut session, line).unwrap();
        }
        let mut said = |sim: Option<u64>, endgame: Option<Option<f64>>| {
            let mut out = Vec::new();
            (session.review(sim, endgame, &mut out)).map(|()| String::from_utf8(out).unwrap())
        };
        let text = said(Some(2), None).unwrap();
        assert!(text.contains("\n     sim 2: rank "), "{text}");
        let failed = "\n     failed challenge: player 2 lost ";
        assert!(text.contains(failed), "{text}");
        // the bag not empty, no move is solved
        let text = said(None, Some(None)).unwrap();
        assert!(!text.contains("endgame: gains"), "{text}");
        assert!(said(None, Some(Some(-1.0))).is_err());
    }

    #[test]
    #[inline]
    fn two_dashes_are_two_tiles_where_a_tile_is_a_dash() {
        let dashed = || session_of(|rules| rules.alphabet = crate::alphabet::tests::dashed());
        let mut first = dashed();
        run(&mut first, "new 5").unwrap();
        run(&mut first, "player 1 given").unwrap();
        for (typed, held) in [
            ("--", "[-][-]"),
            ("---", "[-][-][-]"),
            ("-", ""),
            ("[-]", "[-]"),
        ] {
            run(&mut first, &format!("rack 1 {typed}")).unwrap();
            let line = first.cgp_text().unwrap();
            assert!(line.contains(&format!(" {held}/")), "{typed}: {line}");
        }
        let mut second = dashed();
        let text = "#player1 a A\n#player2 b B\n>a: --A - +0 0\n>b: -- - +0 0\n";
        second.load_moves(&mut gcg_moves(text).unwrap()).unwrap();
        let text = second.gcg_text().unwrap();
        assert!(text.contains("\n>b: [-][-]"), "{text}");
    }

    #[test]
    #[inline]
    fn a_gcg_reads_in_the_encoding_it_declares() {
        let latin1 = b"#character-encoding ISO-8859-1\n#player1 p1 Jos\xe9\n";
        assert!(gcg_decode(latin1).unwrap().contains("Jos\u{e9}"));
        // with none declared, another declared, or UTF-8 declared, UTF-8 if it
        // is valid UTF-8, else ISO 8859-1
        assert!(gcg_decode(&latin1[31..]).unwrap().contains("Jos\u{e9}"));
        let read = gcg_decode(b"#character-encoding UTF-8\nJos\xe9\n").unwrap();
        assert!(read.contains("Jos\u{e9}"), "{read:?}");
        let utf8 = "#character-encoding UTF-8\nJos\u{e9}\n";
        assert!(gcg_decode(utf8.as_bytes()).unwrap().contains("Jos\u{e9}"));
        let other = "#character-encoding KOI8-R\nJos\u{e9}\n";
        assert!(gcg_decode(other.as_bytes()).unwrap().contains("Jos\u{e9}"));
        // a UTF-8 byte order mark at the start is dropped, so a file reads the
        // same with it as without, whatever its first line
        for text in [
            "#character-encoding UTF-8\n#player1 jo Jo\n",
            "#player1 jo Jo\n",
            ">jo: AETAETE 8G AT +4 4\n",
        ] {
            let marked = [b"\xef\xbb\xbf".as_slice(), text.as_bytes()].concat();
            assert_eq!(gcg_decode(&marked).unwrap(), text);
        }
        // an encoding declared after the mark still counts
        let marked = "\u{feff}#character-encoding ISO-8859-1\nJos\u{e9}\n";
        let read = gcg_decode(marked.as_bytes()).unwrap();
        assert!(read.ends_with("\nJos\u{c3}\u{a9}\n"), "{read:?}");
    }

    #[test]
    #[inline]
    fn a_misscore_is_kept_apart_and_goes_out_as_gcg_and_back() {
        let mut first = session();
        for line in &GAME[..3] {
            run(&mut first, line).unwrap();
        }
        // AT through the star makes 4; its player was given 5
        let unadjusted = snapshot(&first);
        run(&mut first, "adjust 0").unwrap();
        assert_eq!(snapshot(&first), unadjusted);
        run(&mut first, "adjust 1").unwrap();
        assert_eq!(
            first.state.players[0].score,
            equity::Points::new(5).scaled()
        );
        let turn = &first.game.as_ref().unwrap().turns[0];
        let four = equity::Points::new(4).scaled();
        assert!(matches!(turn.play, movegen::Play::Place { score, .. } if score == four));
        // the move as scored, then the board's score in a note
        let text = first.gcg_text().unwrap();
        let lines = ">p1: AETAETE 8G AT +5 5\n#note the correct score is 4\n";
        assert!(text.contains(lines), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.gcg_text().unwrap(), text);
        assert!(log_of(&second).iter().any(|i| i == "adjust 1"));
        // without the note, as other programs write it, the same game loads
        let plain = text.replace("#note the correct score is 4\n", "");
        let mut third = session();
        third.load_moves(&mut gcg_moves(&plain).unwrap()).unwrap();
        assert_eq!(third.gcg_text().unwrap(), text);
        // a note the board does not agree with is said, and the game loads
        // with the board's score, the same game
        let wrong = text.replace("is 4\n", "is 3\n");
        let mut wrongly = session();
        wrongly.load_moves(&mut gcg_moves(&wrong).unwrap()).unwrap();
        assert_eq!(wrongly.gcg_text().unwrap(), text);
        // with a challenge's bonus after it, the note still follows the move's
        // line
        run(&mut second, "bonus 10").unwrap();
        let text = second.gcg_text().unwrap();
        assert!(text.contains(&format!("{lines}>p1: ")), "{text}");
        assert!(text.contains(" (challenge) +10 15\n"), "{text}");
        let mut fourth = session();
        fourth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(fourth.gcg_text().unwrap(), text);
        // undo takes it back
        run(&mut first, "undo").unwrap();
        assert_eq!(first.state.players[0].score, four);
    }

    #[test]
    #[inline]
    fn notes_on_a_move_go_out_as_gcg_in_the_order_done_and_back() {
        let mut first = session();
        for line in &GAME[..3] {
            run(&mut first, line).unwrap();
        }
        // after the move, after a bonus, after a misscore
        for line in [
            "note a first look",
            "bonus 5",
            "note after   the bonus",
            "adjust 1",
            "note scored as 5",
        ] {
            run(&mut first, line).unwrap();
        }
        // a note that gcg load would read back as the shell's own, a move's
        // correct score, is refused
        assert!(run(&mut first, "note the correct score is 4").is_err());
        run(&mut first, "note the correct score is not 4").unwrap();
        // the correct-score note right after the move's line, then each thing
        // done, in order
        let text = first.gcg_text().unwrap();
        let lines =
            ">p1: AETAETE 8G AT +5 5\n#note the correct score is 4\n#note a first look\n>p1: ";
        assert!(text.contains(lines), "{text}");
        let lines = concat!(
            " (challenge) +5 10\n#note after the bonus\n#note scored as 5\n",
            "#note the correct score is not 4\n"
        );
        assert!(text.contains(lines), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.gcg_text().unwrap(), text);
        // undo takes the last note back
        run(&mut first, "undo").unwrap();
        assert!(!first.gcg_text().unwrap().contains("is not 4"), "{text}");
        // a bonus, then the move taken back: the challenge's line first, with
        // the tiles the move left
        let mut third = session();
        for line in GAME[..3].iter().chain(&["bonus 5", "withdraw"]) {
            run(&mut third, line).unwrap();
        }
        let text = third.gcg_text().unwrap();
        let lines = ">p1: AETEE (challenge) +5 9\n>p1: AETAETE -- -4 5\n";
        assert!(text.contains(lines), "{text}");
        let mut fourth = session();
        fourth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(fourth.gcg_text().unwrap(), text);
        // from other programs: a note before the first move, kept as the
        // game's; a note of three lines; an empty note; and a line after a
        // pragma, which belongs to no note
        let text = concat!(
            "#player1 p1 player 1\n",
            "#player2 p2 player 2\n",
            "#note before any move\n",
            ">p1: AETAETE 8G AT +4 4\n",
            "#note on AT,\n",
            "said over\n",
            "\n",
            "  three lines\n",
            "#note\n",
            "#description not a note\n",
            "nor this\n",
        );
        let mut fifth = session();
        fifth.load_moves(&mut gcg_moves(text).unwrap()).unwrap();
        let game = fifth.game.as_ref().unwrap();
        assert!(game.start == [Start::Note("before any move".into())]);
        assert_eq!(game.turns.len(), 1);
        assert!(game.turns[0].after == [After::Note("on AT,\nsaid over\nthree lines".into())]);
    }

    // a note of several lines, and notes with quotes, go out and come back
    // whole as GCG and as the commands logged; one GCG would read as less is
    // refused
    #[test]
    #[inline]
    fn a_note_keeps_its_lines_and_its_quotes() {
        let notes = |session: &Session| {
            let game = session.game.as_ref().unwrap();
            (game.start.iter())
                .filter_map(|done| match done {
                    Start::Note(note) => Some(note.clone()),
                    Start::Rack(..) => None,
                })
                .collect::<Vec<_>>()
        };
        let mut first = session();
        run_split(&mut first, "new 7").unwrap();
        for note in ["'one\n>two'", "'one\n#two'", "'one\n\ntwo'", "'one \ntwo'"] {
            assert!(run_split(&mut first, &format!("note {note}")).is_err());
        }
        let given = ["one\ntwo's \"2\"", "it's a\\b", "x # y", "plain, but long!"];
        for note in given {
            let line = format!("note {}", error::ShellWord(note));
            run_split(&mut first, &line).unwrap();
        }
        first.kwg.as_mut().unwrap().0 = "tiny\n>x.kwg".into();
        assert_eq!(notes(&first), given);
        let text = first.gcg_text().unwrap();
        assert!(
            text.contains("\n#lexicon tiny\n#note one\ntwo's \"2\"\n"),
            "{text}"
        );
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(notes(&second), given);
        assert!(
            second
                .log
                .lines()
                .any(|line| line == "note plain, but long!")
        );
        let mut third = session();
        for line in second.log.lines() {
            run_split(&mut third, line).unwrap();
        }
        assert_eq!(notes(&third), given);
        assert_eq!(
            note_rows(given[0]).collect::<Vec<_>>(),
            ["note: one", "      two's \"2\""]
        );
    }

    #[test]
    #[inline]
    fn a_challenge_of_the_words_named_costs_as_the_rule_says_and_goes_out_as_gcg() {
        // under AT, the phony EAEE, making AE and TA too
        let after = |rule: &str| {
            let mut session = session();
            let lines = [rule, "rack EAEE", "play 9G EAEE"];
            for line in GAME[..3].iter().chain(&lines) {
                run(&mut session, line).unwrap();
            }
            session
        };
        let round_trip = |session: &Session| {
            let text = session.gcg_text().unwrap();
            let mut again = self::session();
            again.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
            assert_eq!(again.gcg_text().unwrap(), text);
            text
        };
        // its good words challenged, at 5 a word: the phony stays, and the
        // words challenged are noted
        let mut first = after("challenges bonus 5 word");
        assert!(run(&mut first, "challenge EAT").is_err());
        let before = first.state.players[1].score;
        run(&mut first, "challenge AE ta").unwrap();
        assert_eq!(
            first.state.players[1].score,
            before + equity::Points::new(10).scaled()
        );
        let text = round_trip(&first);
        assert!(text.contains(" (challenge) +10 "), "{text}");
        assert!(text.contains("\n#note challenged AE TA\n"), "{text}");
        // the words are chosen up front: once the move stands, the phony not
        // challenged cannot be challenged afterward
        let error = run(&mut first, "challenge EAEE").unwrap_err().to_string();
        assert_eq!(error, "the last move stood a challenge already");
        // challenging the phony, or every word by giving none, takes the move
        // back
        let mut second = after("challenges bonus 5 word");
        run(&mut second, "challenge EAEE").unwrap();
        assert!(second.game.as_ref().unwrap().turns[1].withdrawn());
        let mut third = after("challenges bonus 5 turn");
        run(&mut third, "challenge").unwrap();
        assert!(third.game.as_ref().unwrap().turns[1].withdrawn());
        // a good word challenged under single: no cost, shown as +0
        let mut fourth = after("challenges single");
        let before = fourth.state.players[1].score;
        run(&mut fourth, "challenge TA").unwrap();
        assert_eq!(fourth.state.players[1].score, before);
        let text = round_trip(&fourth);
        assert!(text.contains(" (challenge) +0 "), "{text}");
    }

    #[test]
    #[inline]
    fn a_challenge_that_stands_under_minus_costs_the_challenger_a_penalty() {
        // under AT, by player 2, the good EA (making AE and TA) or the phony
        // EAEE (making them too), challenged by player 1
        let after = |rule: &str, play: &str| {
            let mut session = session();
            let lines = [rule, "rack EAEE", play];
            for line in GAME[..3].iter().chain(&lines) {
                run(&mut session, line).unwrap();
            }
            session
        };
        let round_trip = |session: &Session| {
            let text = session.gcg_text().unwrap();
            let mut again = self::session();
            again.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
            assert_eq!(again.gcg_text().unwrap(), text);
            text
        };
        let points = |session: &Session| {
            let players = &session.state.players;
            [players[0].score, players[1].score]
        };
        let ten = equity::Points::new(10).scaled();
        // two good words at 10 a word: 20 off the challenger, the move stands
        let mut first = after("challenges minus 10 word", "play 9G EA");
        let [challenger, mover] = points(&first);
        run(&mut first, "challenge AE TA").unwrap();
        assert_eq!(points(&first), [challenger - ten - ten, mover]);
        assert!(!first.game.as_ref().unwrap().turns[1].withdrawn());
        let mut rows = Vec::new();
        first.move_rows(&mut rows).unwrap();
        let rows = String::from_utf8(rows).unwrap();
        let total = (challenger - ten - ten).descaled();
        let row = format!("\n    penalty: p1 -20 (total {total})\n");
        assert!(rows.contains(&row), "{rows}");
        let text = round_trip(&first);
        assert!(text.contains(" (penalty) -20 "), "{text}");
        assert!(text.contains("\n#note challenged AE TA\n"), "{text}");
        let error = run(&mut first, "challenge EA").unwrap_err().to_string();
        assert_eq!(error, "the last move stood a challenge already");
        // the same words, at 10 a challenge: 10 off
        let mut second = after("challenges minus 10 turn", "play 9G EA");
        run(&mut second, "challenge AE TA").unwrap();
        assert_eq!(points(&second), [challenger - ten, mover]);
        let text = round_trip(&second);
        assert!(text.contains(" (penalty) -10 "), "{text}");
        // at none a challenge: no points, but the move stood it, as under
        // single
        let mut zero = after("challenges minus 0", "play 9G EA");
        run(&mut zero, "challenge AE TA").unwrap();
        assert_eq!(points(&zero), [challenger, mover]);
        let error = run(&mut zero, "challenge EA").unwrap_err().to_string();
        assert_eq!(error, "the last move stood a challenge already");
        // the phony challenged: taken back, at no cost to the challenger
        let mut third = after("challenges minus 10", "play 9G EAEE");
        run(&mut third, "challenge").unwrap();
        assert!(third.game.as_ref().unwrap().turns[1].withdrawn());
        assert_eq!(points(&third)[0], challenger);
    }

    #[test]
    #[inline]
    fn gcg_words_reads_each_file_into_a_session_it_keeps() {
        // each file's game read into the one session gcg words keeps from use
        // to use, made once for these rules, its words written as write_words
        // writes them, this game untouched
        let mut typed = session();
        for line in GAME {
            run(&mut typed, line).unwrap();
        }
        let gcg = typed.gcg_text().unwrap();
        let mut session = session();
        run(&mut session, "new 9").unwrap();
        let before = snapshot(&session);
        let mut out = Vec::new();
        let read = |session: &mut Session, name: &str, out: &mut Vec<u8>| {
            let bytes = Ok(gcg.clone().into_bytes());
            session.words_of_gcg(name, bytes, out).unwrap().unwrap();
            std::ptr::from_ref(session.words_session.as_deref().unwrap()).addr()
        };
        let kept = read(&mut session, "g.gcg", &mut out);
        assert_eq!(read(&mut session, "h.gcg", &mut out), kept);
        assert_eq!(snapshot(&session), before);
        let text = String::from_utf8(out).unwrap();
        let first = "g.gcg\t1\tp1\tAT\tmain\n";
        assert!(text.starts_with(first), "{text}");
        assert!(text.contains(&first.replace("g.gcg", "h.gcg")), "{text}");
    }

    #[test]
    #[inline]
    fn the_words_each_move_formed_go_out_a_line_each() {
        // a GCG file's game, read in as gcg words reads one
        let words = |lines: &[&str]| {
            let mut first = session();
            for line in lines {
                run(&mut first, line).unwrap();
            }
            let text = first.gcg_text().unwrap();
            let mut second = session();
            second.printing = false;
            second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
            let mut out = Vec::new();
            second.write_words("g.gcg", &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        // the move's own word first, with the tiles it played through, then
        // each hook
        let lines = concat!(
            "g.gcg\t1\tp1\tAT\tmain\n",
            "g.gcg\t2\tp2\tEA\tmain\n",
            "g.gcg\t2\tp2\tTE\tcross\n",
            "g.gcg\t3\tp1\tTEA\tmain\n",
        );
        assert_eq!(words(GAME), lines);
        // a phony taken back: its words, marked so
        let phony = ["rack EEE", "play H8 TEEE", "challenge"];
        let text = words(&[&GAME[..3], &phony].concat());
        assert!(
            text.ends_with("g.gcg\t2\tp2\tTEEE\tmain\twithdrawn\n"),
            "{text}"
        );
    }

    #[test]
    #[inline]
    fn players_nicknamed_go_out_as_gcg_and_come_back() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        run_split(&mut first, r#"nick 1 "Ann Example" --nick ann"#).unwrap();
        run(&mut first, "nick 2 bob").unwrap();
        for bad in [
            "nick 3 cy",
            "nick 1 a:b",
            "nick 1 #c",
            r#"nick 1 "a b" --nick "c d""#,
            "nick --default 3 cy",
        ] {
            assert!(run_split(&mut first, bad).is_err(), "{bad}");
        }
        let text = first.gcg_text().unwrap();
        assert!(
            text.contains("\n#player1 ann Ann Example\n#player2 bob bob\n"),
            "{text}"
        );
        assert!(text.contains("\n>ann: AETAETE 8G AT +4 4\n"), "{text}");
        assert!(text.contains("\n>bob: TEATEAT 9H EA +"), "{text}");
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.gcg_text().unwrap(), text);
        // a move's line tells its player by the nickname alone, so two players
        // cannot share one
        run(&mut second, "nick 2 ann").unwrap();
        assert!(second.gcg_text().is_err());
        // a nickname alone gives no full name
        run(&mut second, "nick 2 --nick cy").unwrap();
        let text = second.gcg_text().unwrap();
        assert!(text.contains("\n#player2 cy\n"), "{text}");
    }

    #[test]
    #[inline]
    fn new_names_the_players_by_their_default_names_and_a_load_by_its_own() {
        let names = |session: &Session| {
            session
                .names
                .iter()
                .map(|(nickname, _)| nickname.clone())
                .collect::<Vec<_>>()
        };
        let mut session = session();
        // every player has a name: pN until set otherwise
        assert_eq!(names(&session), ["p1", "p2"]);
        run(&mut session, "new 7").unwrap();
        assert_eq!(names(&session), ["p1", "p2"]);
        assert_eq!(session.gcg_name(1).1, "player 2");
        // the nickname the full name without its spaces, unless --nick gives
        // it, the flags anywhere after nick
        run_split(&mut session, r#"nick --default 1 "Zed Example""#).unwrap();
        run(&mut session, "nick 2 --nick oppo Oppo --default").unwrap();
        // no game's names change until a new game starts
        assert_eq!(names(&session), ["p1", "p2"]);
        run(&mut session, "new 7").unwrap();
        assert_eq!(names(&session), ["ZedExample", "oppo"]);
        assert_eq!(session.gcg_name(0).1, "Zed Example");
        assert_eq!(session.gcg_name(1).1, "Oppo");
        // this game's names, kept by new --same and not by new
        run(&mut session, "nick 2 bob").unwrap();
        run(&mut session, "new --same 7").unwrap();
        assert_eq!(names(&session), ["ZedExample", "bob"]);
        run(&mut session, "new --same").unwrap();
        assert!(run(&mut session, "new same").is_err());
        assert_eq!(names(&session), ["ZedExample", "bob"]);
        run(&mut session, "new 7").unwrap();
        assert_eq!(names(&session), ["ZedExample", "oppo"]);
        // a GCG file's game has the file's names, whatever the defaults (its
        // move lines', for a player no #playerN line names), and pN for player
        // N where it gives none; the defaults stay for the next new
        let mut other = super::tests::session();
        for line in GAME {
            run(&mut other, line).unwrap();
        }
        run(&mut other, "nick 2 bob").unwrap();
        let text = other.gcg_text().unwrap();
        assert!(text.contains("\n#player1 p1 player 1\n"), "{text}");
        session.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(names(&session), ["p1", "bob"]);
        let unnamed = text.replace("#player2 bob bob\n", "");
        session
            .load_moves(&mut gcg_moves(&unnamed).unwrap())
            .unwrap();
        assert_eq!(names(&session), ["p1", "bob"]);
        // a move line's name alone gives no full name
        assert_eq!(session.gcg_name(1).1, "");
        let one_line = ">cesar: AETAETE 8G AT +4 4\n";
        session
            .load_moves(&mut gcg_moves(one_line).unwrap())
            .unwrap();
        assert_eq!(names(&session), ["cesar", "p2"]);
        let saved = session.gcg_text().unwrap();
        assert!(saved.contains("\n#player1 cesar\n"), "{saved}");
        assert!(saved.contains("\n#player2 p2\n"), "{saved}");
        let full = text.replace("#player2 bob bob\n", "#player2 bob O'Neil \"Bo\" Lee\n");
        session.load_moves(&mut gcg_moves(&full).unwrap()).unwrap();
        assert_eq!(session.gcg_name(1).1, "O'Neil \"Bo\" Lee");
        let one_line = "#player1 cy\n>cy: AETAETE 8G AT +4 4\n";
        session
            .load_moves(&mut gcg_moves(one_line).unwrap())
            .unwrap();
        assert_eq!(names(&session), ["cy", "p2"]);
        // a nickname alone has no full name, and saves back as it came; the
        // player the file never names is p2 alone, saved so
        assert_eq!(session.gcg_name(0).1, "");
        assert_eq!(session.gcg_name(1).1, "");
        let saved = session.gcg_text().unwrap();
        assert!(saved.contains("\n#player1 cy\n"), "{saved}");
        assert!(saved.contains("\n#player2 p2\n"), "{saved}");
        // the log of a load gives it again
        let log = session.log.lines().map(str::to_string).collect::<Vec<_>>();
        let mut again = super::tests::session();
        for line in &log {
            run_split(&mut again, line).unwrap();
        }
        assert_eq!(names(&again), names(&session));
        run(&mut session, "new 7").unwrap();
        assert_eq!(names(&session), ["ZedExample", "oppo"]);
        // a position typed in, a CGP line, and other rules each start a new
        // game, named as new names it
        let board = "15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15";
        let line = format!(
            "position {board} --scores 0 0 --turn 1 --zeros 0 --passes 0 --exchanges 0 0 --seed 7"
        );
        for start in [
            line,
            format!("cgp load {board} / 0/0 0"),
            "preset english".into(),
        ] {
            run(&mut session, "nick 1 ann").unwrap();
            run(&mut session, &start).unwrap();
            assert_eq!(names(&session), ["ZedExample", "oppo"], "{start}");
        }
    }

    #[test]
    #[inline]
    fn the_score_lines_name_the_players_as_the_game_names_them() {
        // the score lines under the board of a game loaded from text
        let score_lines = |text: &str| {
            let (mut session, said) = printing();
            session.load_moves(&mut gcg_moves(text).unwrap()).unwrap();
            said.lock().unwrap().clear();
            session.live = true;
            session.board_rows().unwrap();
            let said = said.lock().unwrap().concat();
            said.lines()
                .filter(|line| line.starts_with("player "))
                .map(String::from)
                .collect::<Vec<_>>()
        };
        // saved with the names every player has at first, p1 and p2, which
        // load back as they are
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        let text = first.gcg_text().unwrap();
        assert!(text.contains("\n#player1 p1 player 1\n"), "{text}");
        let lines = score_lines(&text);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].starts_with("player 1 p1 ("), "{lines:?}");
        assert!(lines[1].starts_with("player 2 p2 ("), "{lines:?}");
        // saved with names, they load back and show
        run_split(&mut first, r#"nick 1 "Ann Example" --nick ann"#).unwrap();
        run(&mut first, "nick 2 bob").unwrap();
        let lines = score_lines(&first.gcg_text().unwrap());
        assert!(lines[0].starts_with("player 1 ann ("), "{lines:?}");
        assert!(lines[1].starts_with("player 2 bob ("), "{lines:?}");
        // with no #playerN lines, by the names its move lines give
        let text = first.gcg_text().unwrap();
        let bare = (text.lines())
            .filter(|line| !line.starts_with("#player"))
            .map(|line| format!("{line}\n"))
            .collect::<String>();
        let lines = score_lines(&bare);
        assert!(lines[0].starts_with("player 1 ann ("), "{lines:?}");
        assert!(lines[1].starts_with("player 2 bob ("), "{lines:?}");
        let lines = score_lines(">cesar: AETAETE 8G AT +4 4\n#player2 dee Dee Lee\n");
        assert!(lines[0].starts_with("player 1 cesar ("), "{lines:?}");
        assert!(lines[1].starts_with("player 2 dee ("), "{lines:?}");
    }

    #[test]
    #[inline]
    fn time_comes_off_a_final_score_and_goes_out_as_gcg_and_back() {
        let mut first = session();
        run(&mut first, "new 7").unwrap();
        // no move yet to give it with
        assert!(run(&mut first, "time 1 10").is_err());
        // given before the end, it waits for the final score
        run(&mut first, "play pass").unwrap();
        run(&mut first, "time 1 4").unwrap();
        assert!(first.final_scores.is_none());
        for _ in 0..5 {
            run(&mut first, "play pass").unwrap();
        }
        let points = |n| equity::Points::new(n).scaled().raw();
        let before = first.final_scores.clone().unwrap();
        let mut plain = session();
        run(&mut plain, "new 7").unwrap();
        for _ in 0..6 {
            run(&mut plain, "play pass").unwrap();
        }
        let plain = plain.final_scores.unwrap();
        assert_eq!(before, [plain[0] - points(4), plain[1]]);
        run(&mut first, "time 2 10").unwrap();
        let timed = first.final_scores.clone();
        run(&mut first, "time 1 0").unwrap();
        assert_eq!(first.final_scores, timed);
        // below 0, points given back
        run(&mut first, "time 2 -3").unwrap();
        assert_eq!(
            first.final_scores,
            Some(vec![before[0], before[1] - points(7)])
        );
        run(&mut first, "time 2 3").unwrap();
        assert!(run(&mut first, "time 3 10").is_err());
        let after = first.final_scores.clone().unwrap();
        assert_eq!(after, [before[0], before[1] - points(10)]);
        // kept through back and forward
        run(&mut first, "back").unwrap();
        assert!(first.final_scores.is_none());
        run(&mut first, "forward").unwrap();
        assert_eq!(first.final_scores.as_ref(), Some(&after));
        // its player's last rack, (time), the points, and the final score
        let text = first.gcg_text().unwrap();
        let alphabet = &first.game_config.alphabet().clone();
        let rack = alphabet.fmt_rack(&first.state.players[1].rack).to_string();
        let total = equity::Equity::new(after[1]).descaled();
        assert!(
            text.ends_with(&format!(">p2: {rack} (time) -10 {total}\n")),
            "{text}"
        );
        let mut second = session();
        second.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(second.final_scores, Some(after));
        assert_eq!(second.gcg_text().unwrap(), text);
        // an end that counted no rack has no line, so the time line ends the
        // game
        let mut third = session();
        for line in [
            "player 1 given",
            "player 2 given",
            "new 7",
            "play 8G AT",
            "play 9H EA",
            "end",
            "time 1 10",
        ] {
            run(&mut third, line).unwrap();
        }
        let text = third.gcg_text().unwrap();
        assert!(text.contains(" (time) -10 "), "{text}");
        let mut fourth = session();
        fourth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(fourth.final_scores, third.final_scores);
        assert_eq!(fourth.gcg_text().unwrap(), text);
        // a game not over keeps its time in GCG too, and reads back not over
        let mut fifth = session();
        for line in GAME {
            run(&mut fifth, line).unwrap();
        }
        run(&mut fifth, "time 1 5").unwrap();
        let text = fifth.gcg_text().unwrap();
        assert!(text.contains(" (time) -5 "), "{text}");
        let mut sixth = session();
        sixth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(sixth.final_scores.is_none());
        assert_eq!(sixth.gcg_text().unwrap(), text);
        // and with no rack known to give, it says it is not over
        let mut seventh = session();
        for line in [
            "player 1 given",
            "player 2 given",
            "new 7",
            "play 8G AT",
            "time 2 3",
        ] {
            run(&mut seventh, line).unwrap();
        }
        let text = seventh.gcg_text().unwrap();
        assert!(text.ends_with(" (time) -3 -3\n#incomplete -\n"), "{text}");
        let mut eighth = session();
        eighth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert!(eighth.final_scores.is_none());
        assert_eq!(eighth.gcg_text().unwrap(), text);
    }

    #[test]
    #[inline]
    fn a_pre_endgame_is_solved_with_tiles_in_the_bag() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let game_config = &session.game_config.clone();
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(if tile == 0 { 0x81 } else { tile });
            }
        }
        for held in [1, 20, 5, 9, 15] {
            let at = tiles.iter().position(|&t| t == held).unwrap();
            tiles.remove(at);
        }
        let limits = endgame::Limits {
            time: Some(std::time::Duration::from_secs(5)),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        for (opponent, bag) in [(&[5u8, 9][..], &[15u8][..]), (&[5], &[9, 15])] {
            let mut state = game_state::GameState::new(game_config);
            state.board_tiles[..tiles.len()].copy_from_slice(&tiles);
            state.bag.set_from_iter(bag.iter().copied());
            state.players[0].rack = vec![1, 20];
            state.players[1].rack = opponent.to_vec();
            session.state = state;
            run(&mut session, "endgame").unwrap();
            let mut solver = session.take_solver::<true>(true).unwrap();
            let state = &session.state;
            let mut progress = pre_endgame_progress::<play_scorer::PlayScorer, false>(
                game_config,
                (state, &state.players[0].rack, &[]),
                (state.bag.len(), 0),
                (endgame::PegBagRoots::Every, &session.peg),
            )
            .unwrap();
            let solved = solve_pre_endgame(
                &mut solver,
                &mut progress,
                &limits,
                (true, None, parallelism::available()),
                (None, &[]),
            )
            .unwrap();
            assert!(solved.exact);
            assert!(matches!(
                &solved.best_move,
                Some(movegen::Play::Exchange { tiles }) if tiles.is_empty()
            ));
            session.keep_endgame_solver(solver).unwrap();
        }
    }

    // a session of english rules changed as given, with the tiny lexicon
    fn session_of(change: impl FnOnce(&mut game_config::StaticGameConfig)) -> Session {
        let game_config::GameConfig::Static(mut rules) = game_config::make_english_game_config();
        change(&mut rules);
        session_printing_to(game_config::GameConfig::Static(rules), None)
    }

    // the A, E, and T standing alone on a small endgame's board
    const ALONE: [u8; 6] = [1, 5, 20, 1, 5, 20];

    // a board of every tile but off's: the first ninety fill rows 1 to 6,
    // where no word of the tiny lexicon fits, and two each of A, E, and T
    // stand apart below them, where an A, E, or T hooks one to make a word
    fn small_endgame_board(game_config: &game_config::GameConfig, off: &[u8]) -> Vec<u8> {
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(if tile == 0 { 0x81 } else { tile });
            }
        }
        for &held in off.iter().chain(&ALONE) {
            let at = tiles.iter().position(|&t| t == held).unwrap();
            tiles.remove(at);
        }
        assert_eq!(tiles.len(), 90);
        let mut board = vec![0u8; 15 * 15];
        board[..90].copy_from_slice(&tiles);
        for (&tile, (row, col)) in
            ALONE
                .iter()
                .zip([(12, 0), (12, 3), (12, 6), (12, 9), (12, 12), (9, 7)])
        {
            board[row * 15 + col] = tile;
        }
        board
    }

    // a pre-endgame of the board, not yet searched, the moves of roots to be
    // valued whole: the side to move (player 1, level) holding rack, bag_size
    // of the tiles they cannot see off the other's rack, unknown of those on
    // their own rack, after these scoreless turns, under this model
    fn peg_progress(
        session: &Session,
        board: &[u8],
        (rack, bag_size, unknown): (&[u8], usize, usize),
        scoreless: [u16; 2],
        model: endgame::PegModel,
        roots: endgame::PegBagRoots,
    ) -> endgame::PegBagProgress {
        let game_config = &session.game_config.clone();
        let mut unseen = game_config.tiles_off_board(board).unwrap();
        game_config.take_rack(&mut unseen, rack).unwrap();
        let position = endgame::PegBagPosition {
            mover: 0,
            board: board.to_vec(),
            mover_rack: rack.to_vec(),
            unseen_tally: unseen,
            bag_size,
            score_diff: equity::Equity::ZERO,
            scoreless,
            exchanges: [0, 0],
            model,
            opponent_known: Vec::new(),
        };
        let choices = endgame::PegBagChoices {
            part: (0, 1),
            estimates: false,
            cuts: false,
            mover_unknown: unknown,
            roots,
        };
        (endgame::PegBagProgress::new(game_config, position, choices)).unwrap()
    }

    // a pre-endgame's moves, searched to the end, best first, each with its
    // chance to win and its mean margin
    fn peg_searched(
        session: &mut Session,
        progress: &mut endgame::PegBagProgress,
    ) -> Vec<(movegen::Play, f64, equity::Equity)> {
        let mut solver = session.take_solver::<true>(true).unwrap();
        let result = solver
            .resume_peg(progress, &endgame::Limits::NONE, 1, &[])
            .unwrap()
            .unwrap();
        session.keep_endgame_solver(solver).unwrap();
        assert!(result.exact);
        (result.moves.into_iter())
            .map(|valued| (valued.play, valued.win_pct, valued.expected_margin.unwrap()))
            .collect()
    }

    // each move a pre-endgame of the board values, as peg_progress makes it
    // under InfoSets, with the side to move holding unknown tiles more; only
    // those moves given, where they are
    fn peg_values(
        session: &mut Session,
        board: &[u8],
        (rack, bag_size, unknown): (&[u8], usize, usize),
        scoreless: [u16; 2],
        only: Option<&[movegen::Play]>,
    ) -> Vec<(movegen::Play, f64, equity::Equity)> {
        let game_config = &session.game_config.clone();
        let model = endgame::PegModel::InfoSets;
        let mut roots = endgame::PegBagRoots::Every;
        if let Some(only) = only {
            let mut state = game_state::GameState::new(game_config);
            state.board_tiles.copy_from_slice(board);
            state.players[0].rack = rack.to_vec();
            state
                .bag
                .set_from_iter(std::iter::repeat_n(1, bag_size - unknown));
            let vocab = session.vocab().unwrap();
            let board_snapshot =
                &movegen::BoardSnapshot::new(board, game_config, &vocab, &session.klv);
            let root = endgame::RootMoves::checked(
                board_snapshot,
                &state,
                only.to_vec(),
                &mut session.play_scorer,
            )
            .unwrap();
            roots = endgame::PegBagRoots::Only(root);
        }
        let at = (rack, bag_size, unknown);
        let mut progress = peg_progress(session, board, at, scoreless, model, roots);
        peg_searched(session, &mut progress)
    }

    // what the shell finds of a pre-endgame (pre_endgame_progress's), searched
    // to the end
    fn pre_endgame_solved(
        session: &mut Session,
        progress: &mut endgame::PegBagProgress,
    ) -> PreEndgame {
        let mut solver = session.take_solver::<true>(true).unwrap();
        let solved = solve_pre_endgame(
            &mut solver,
            progress,
            &endgame::Limits::NONE,
            (true, None, parallelism::available()),
            (None, &[]),
        );
        session.keep_endgame_solver(solver).unwrap();
        let solved = solved.unwrap();
        assert!(solved.exact);
        solved
    }

    // a move's chance to win and mean margin in a pre-endgame as peg_progress
    // makes it, valued as played, challenged off or not
    fn peg_played(
        session: &mut Session,
        board: &[u8],
        at: (&[u8], usize),
        scoreless: [u16; 2],
        model: endgame::PegModel,
        (play, challenged_off): (&movegen::Play, bool),
    ) -> (f64, equity::Equity) {
        let played = endgame::PegBagRoots::Played(play.clone(), challenged_off);
        let at = (at.0, at.1, 0);
        let mut progress = peg_progress(session, board, at, scoreless, model, played);
        let valued = peg_searched(session, &mut progress);
        assert_eq!(valued.len(), 1);
        (valued[0].1, valued[0].2)
    }

    // what player 2 gains in an endgame, to move from state
    fn their_endgame(session: &mut Session, state: &game_state::GameState) -> equity::Equity {
        let mut solver = session.take_endgame_solver::<true>(state, true).unwrap();
        let solved = solve_endgame(&mut solver, state, &endgame::Limits::NONE, true, None);
        session.keep_endgame_solver(solver).unwrap();
        let solved = solved.unwrap();
        assert!(solved.exact);
        solved.value.unwrap()
    }

    #[test]
    #[inline]
    fn a_pre_endgame_deals_the_movers_unknown_tiles_as_it_deals_the_others() {
        // the side to move holds an A and one tile no one knows; of A, E, and
        // T off the board, one is on the other's rack and one in the bag. A
        // move is worth what it is worth over each of the three racks the side
        // to move may hold, searched with that rack known: a placement that
        // empties the bag, a pass, and (where one tile in the bag is enough)
        // an exchange, each that ends the game too
        for exchange_tile_limit in [7, 1] {
            let mut session = session_of(|rules| rules.exchange_tile_limit = exchange_tile_limit);
            let board = small_endgame_board(&session.game_config, &[1, 1, 5, 20]);
            for scoreless in [[0, 0], [1, 1], [0, 5]] {
                let dealt = peg_values(&mut session, &board, (&[1], 2, 1), scoreless, None);
                let plays = dealt
                    .iter()
                    .map(|(play, ..)| play.clone())
                    .collect::<Vec<_>>();
                assert!(plays.len() > 2, "{}", plays.len());
                let exchanges = (plays.iter())
                    .filter(|play| matches!(play, movegen::Play::Exchange { tiles } if !tiles.is_empty()))
                    .count();
                assert_eq!(exchanges, usize::from(exchange_tile_limit == 1));
                let mut known = vec![(0.0, 0.0); plays.len()];
                for drawn in [1, 5, 20] {
                    let valued = peg_values(
                        &mut session,
                        &board,
                        (&[1, drawn], 1, 0),
                        scoreless,
                        Some(&plays),
                    );
                    for (k, play) in plays.iter().enumerate() {
                        let (_, win, margin) = valued.iter().find(|(p, ..)| p == play).unwrap();
                        known[k].0 += win / 3.0;
                        known[k].1 += f64::from(margin.raw()) / 3.0;
                    }
                }
                for (k, ((_, win, margin), (known_win, known_margin))) in
                    dealt.iter().zip(&known).enumerate()
                {
                    let case = format!("{exchange_tile_limit} {scoreless:?} move {k}");
                    assert!((win - known_win).abs() < 1e-9, "{case}: {win} {known_win}");
                    let off = (f64::from(margin.raw()) - known_margin).abs();
                    assert!(off <= 1.0, "{case}: {margin} {known_margin}");
                }
            }
        }
    }

    #[test]
    #[inline]
    fn a_pre_endgame_takes_a_given_movers_unknown_tiles() {
        // racks of two tiles: player 1, to move, given and known to hold only
        // an A, the bag holding A and T, and player 2 an E. Once their rack is
        // full a tile is left in the bag, so the solve takes the A, a tile no
        // one knows, and the two tiles off player 2's rack
        let mut session = session_of(|rules| rules.rack_size = 2);
        for line in ["player 1 given", "new 7"] {
            run(&mut session, line).unwrap();
        }
        let board = small_endgame_board(&session.game_config, &[1, 1, 5, 20]);
        let mut state = game_state::GameState::new(&session.game_config);
        state.board_tiles.copy_from_slice(&board);
        state.bag.set_from_iter([1, 20]);
        state.players[0].rack = vec![1];
        state.players[1].rack = vec![5];
        session.state = state;
        session.racks_given = vec![true, false];
        let filled = session.endgame_state();
        assert_eq!(filled.bag.len(), 1);
        assert_eq!(session.pre_endgame_rack(&filled), (vec![1], 2, 1));
        run(&mut session, "endgame").unwrap();
        // its value is the search's with that tile dealt, as above
        let dealt = peg_values(&mut session, &board, (&[1], 2, 1), [0, 0], None);
        let parts = (&filled, &[1][..], &[][..]);
        let every = endgame::PegBagRoots::Every;
        let progress = pre_endgame_progress::<play_scorer::PlayScorer, false>(
            &session.game_config,
            parts,
            (2, 1),
            (every, &session.peg),
        );
        let mut progress = progress.unwrap();
        let solved = pre_endgame_solved(&mut session, &mut progress);
        assert!(solved.best_move.as_ref() == Some(&dealt[0].0));
        assert_eq!(solved.win_pct, dealt[0].1);
        // a rack not given is all its player holds, and a full one has no tile
        // to deal: each is solved as it stands
        session.racks_given = vec![false, false];
        let held = session.endgame_state();
        assert_eq!(session.pre_endgame_rack(&held), (vec![1], 2, 0));
        session.racks_given = vec![true, false];
        session.state.players[0].rack = vec![1, 1];
        session.state.bag.set_from_iter([20]);
        let full = session.endgame_state();
        assert_eq!(session.pre_endgame_rack(&full), (vec![1, 1], 1, 0));
        run(&mut session, "endgame").unwrap();
    }

    #[test]
    #[inline]
    fn a_pre_endgame_values_a_move_as_played() {
        // the small pre-endgame above, the side to move holding A and E, one
        // of A and T on the other's rack and the other in the bag: under
        // either model, each move the search makes is worth as played what the
        // search finds it worth
        let mut session = session_of(|_| {});
        let board = small_endgame_board(&session.game_config, &[1, 1, 5, 20]);
        let at = (&[1u8, 5][..], 1);
        let models = [endgame::PegModel::InfoSets, endgame::PegModel::RandomDraws];
        for model in models.clone() {
            let every = endgame::PegBagRoots::Every;
            let mut progress = peg_progress(
                &session,
                &board,
                (at.0, at.1, 0),
                [0, 0],
                model.clone(),
                every,
            );
            let all = peg_searched(&mut session, &mut progress);
            for (play, win, margin) in &all {
                let played = peg_played(
                    &mut session,
                    &board,
                    at,
                    [0, 0],
                    model.clone(),
                    (play, false),
                );
                assert_eq!(played, (*win, *margin));
            }
            // a placement scored five points more (a misscore, or a
            // challenge's bonus) empties the bag, so the endgame after it is
            // worth the same: five points more on every split
            let (mut play, _, margin) = (all.iter())
                .find(|(play, ..)| matches!(play, movegen::Play::Place { .. }))
                .unwrap()
                .clone();
            if let movegen::Play::Place { score, .. } = &mut play {
                *score += equity::Points::new(5).scaled();
            }
            let (_, more) = peg_played(
                &mut session,
                &board,
                at,
                [0, 0],
                model.clone(),
                (&play, false),
            );
            assert_eq!(more, margin + equity::Points::new(5).scaled());
        }
        // a phony that stood, 13A .AE. (an A and an E played between the A and
        // the E on row 13): its score, less the other's endgame then, on each
        // of the two splits
        let phony = movegen::Play::Place {
            down: false,
            lane: 12,
            idx: 0,
            word: [0, 1, 5, 0][..].into(),
            score: equity::Points::new(9).scaled(),
        };
        let mut after = game_state::GameState::new(&session.game_config);
        after.board_tiles.copy_from_slice(&board);
        after.board_tiles[12 * 15 + 1] = 1;
        after.board_tiles[12 * 15 + 2] = 5;
        after.bag.set_from_iter(std::iter::empty());
        after.turn = 1;
        let mut known = (0.0, 0.0);
        for (theirs, drawn) in [(1, 20), (20, 1)] {
            after.players[0].rack = vec![drawn];
            after.players[1].rack = vec![theirs];
            let margin = 9000 - their_endgame(&mut session, &after).raw();
            known.0 += match margin.cmp(&0) {
                std::cmp::Ordering::Greater => 0.5,
                std::cmp::Ordering::Equal => 0.25,
                std::cmp::Ordering::Less => 0.0,
            };
            known.1 += f64::from(margin) / 2.0;
        }
        for model in models.clone() {
            let (win, margin) =
                peg_played(&mut session, &board, at, [0, 0], model, (&phony, false));
            assert_eq!((win, f64::from(margin.raw())), known);
        }
        // a play challenged off is a pass where challenges count as passes;
        // else not, so it ends no run of passes, but is one of the scoreless
        // turns that end the game. The phony challenged off shows the A and E,
        // which under RandomDraws, both racks known after the first move, is
        // worth what a pass challenged off is
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let mut passing = session_of(|rules| rules.challenges_are_passes = true);
        for model in models {
            for scoreless in [[0, 0], [1, 1], [0, 5]] {
                let off = |session: &mut Session, challenged_off| {
                    let model = model.clone();
                    peg_played(
                        session,
                        &board,
                        at,
                        scoreless,
                        model,
                        (&pass, challenged_off),
                    )
                };
                assert_eq!(off(&mut passing, true), off(&mut passing, false));
                let phony_off = (&phony, true);
                let given = peg_played(
                    &mut session,
                    &board,
                    at,
                    scoreless,
                    model.clone(),
                    phony_off,
                );
                if model == endgame::PegModel::RandomDraws {
                    assert_eq!(given, off(&mut session, true));
                }
                let (passed, challenged) = (off(&mut session, false), off(&mut session, true));
                // after a pass, or after five scoreless turns, a pass ends the
                // game, each rack lost (the other's A or T, one point, less
                // the A and E); a play challenged off, after the five
                let lost = equity::Points::new(-1).scaled();
                match scoreless {
                    [1, 1] => {
                        assert_eq!(passed, (0.0, lost));
                        assert!(challenged != passed);
                    }
                    [0, 5] => {
                        assert_eq!(passed, (0.0, lost));
                        assert_eq!(challenged, passed);
                    }
                    _ => {}
                }
            }
        }
    }

    // the small board with the bag empty, player 1 to move holding A, T, and
    // E, player 2 an A, after these scoreless turns
    fn small_endgame(session: &mut Session, (passes, zeros): (u16, u16)) -> game_state::GameState {
        let mut state = game_state::GameState::new(&session.game_config);
        let board = small_endgame_board(&session.game_config, &[1, 20, 5, 1]);
        state.board_tiles.copy_from_slice(&board);
        state.bag.set_from_iter(std::iter::empty());
        state.players[0].rack = vec![1, 20, 5];
        state.players[1].rack = vec![1];
        state.pass_turns = passes;
        state.zero_turns = zeros;
        session.state = state.clone();
        state
    }

    // a bot's solve says each depth as it finishes, as the endgame command
    // says it: the same depths, best moves, and values, each after its time
    #[test]
    #[inline]
    fn a_bots_solve_says_each_depth_as_the_endgame_command_does() {
        let depths = |said: &std::sync::Mutex<Vec<String>>| {
            let said = said.lock().unwrap().concat();
            (said.lines())
                .filter_map(|line| {
                    let (depth, rest) = line.split_once(" finished after ")?;
                    let depth = depth.strip_prefix("endgame: depth ")?;
                    let (_, found) = rest.split_once(": ")?;
                    Some(format!("{depth}: {found}"))
                })
                .collect::<Vec<_>>()
        };
        let (mut solving, said) = printing();
        run(&mut solving, "new 7").unwrap();
        small_endgame(&mut solving, (0, 0));
        solving.quiet = false;
        let bot = move_picker::BotArgs {
            endgame: Some(move_picker::EndPicker::Solve),
            ..move_picker::BotArgs::hasty()
        };
        solving.bot_move(&bot, &(None, None)).unwrap();
        let (mut asked, heard) = printing();
        run(&mut asked, "new 7").unwrap();
        small_endgame(&mut asked, (0, 0));
        asked.quiet = false;
        // as the endgame command solves, typed in, not as a job
        let printer = asked.printer.clone();
        let t0 = std::time::Instant::now();
        asked.endgame_step(None, t0, printer.as_ref()).unwrap();
        let (bot_depths, endgame_depths) = (depths(&said), depths(&heard));
        assert!(!bot_depths.is_empty());
        assert!(
            bot_depths[0].contains(", the side to move gains "),
            "{bot_depths:?}"
        );
        assert_eq!(bot_depths, endgame_depths);
    }

    #[test]
    #[inline]
    fn a_bots_solve_stopped_or_out_of_time_plays_a_legal_move() {
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let state = small_endgame(&mut session, (0, 0));
        // every move the side to move has, a pass among them
        let vocab = session.vocab().unwrap();
        let klv = std::sync::Arc::clone(&session.klv);
        let snapshot =
            movegen::BoardSnapshot::new(&state.board_tiles, &session.game_config, &vocab, &klv);
        let mut generator = movegen::KurniaMoveGenerator::new(&session.game_config);
        generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &snapshot,
                rack: &state.players[0].rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: 0,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })
            .unwrap();
        let legal = generator
            .plays
            .iter()
            .map(|valued| valued.play.clone())
            .collect::<Vec<_>>();
        for (words, stopped) in [
            (&["hasty", "--endgame", "solve"][..], true),
            (&["simmer", "--iters", "8", "--endgame", "solve"][..], true),
            (&["deft", "--endgame", "solve", "--time-ms", "1"][..], false),
        ] {
            use clap::Parser as _;
            let line = std::iter::once(&"bot").chain(words);
            let args = move_picker::BotArgs::try_parse_from(line).unwrap();
            let bot = session.checked_bot(&args).unwrap();
            session.pause().store(stopped, seq_cst);
            let play = session.bot_move(&bot.args, &bot.files).unwrap();
            session.pause().store(false, seq_cst);
            assert!(legal.contains(&play), "{words:?}");
        }
    }

    #[test]
    #[inline]
    fn review_solves_once_a_turn() {
        // a turn's review is one solve, of the position before the move, the
        // move played searched first: a solve not quiet says each pass as it
        // ends, so whatever the move, the passes said start once and only
        // deepen. The move played as the best's first move gains what
        // the best does; any other move gains what a solve after it finds
        // (played_endgame), solved to the end
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let state = small_endgame(&mut session, (0, 0));
        let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let heard = said.clone();
        let printer: Printer = std::sync::Arc::new(std::sync::Mutex::new(move |line: String| {
            heard.lock().unwrap().push(line);
            Ok(())
        }));
        // the passes said after the first lines said, by depth
        let passes = |after: usize| {
            (said.lock().unwrap()[after..].iter())
                .filter_map(|line| {
                    let depth = line.strip_prefix("endgame: depth ")?;
                    depth.split_once(" is ")?.0.parse::<i8>().ok()
                })
                .collect::<Vec<_>>()
        };
        let lines = || said.lock().unwrap().len();
        let once = |depths: Vec<i8>| !depths.is_empty() && depths.is_sorted_by(|a, b| a < b);
        let mut solver = session.take_endgame_solver::<true>(&state, true).unwrap();
        let limits = endgame::Limits::NONE;
        let solved = solve_endgame(&mut solver, &state, &limits, false, Some(&printer));
        let mut line = Vec::new();
        solver.collect_pv(state.turn, &mut line, &mut None).unwrap();
        let plays = solver.root_plays(state.turn, &mut None).unwrap().unwrap();
        session.keep_endgame_solver(solver).unwrap();
        let (best, best_value) = (line[0].1.clone(), solved.unwrap().value.unwrap());
        assert!(once(passes(0)), "{:?}", passes(0));
        (session.quiet, session.printer) = (false, Some(printer));
        let before = lines();
        let (gains, gap, _, how) = session.review_endgame(&best, false, None).unwrap().unwrap();
        assert!(once(passes(before)), "{:?}", passes(before));
        assert_eq!(
            (gains, gap, how),
            (best_value.to_string(), 0.0, String::new())
        );
        let mut others = 0;
        // two of the other moves, each solved after it and reviewed
        for play in (plays.iter())
            .filter(|play| !same_move(play, &best))
            .take(2)
        {
            let held = (play.clone(), false);
            let (after, after_how) = session
                .played_endgame(&state, &held, &limits, None)
                .unwrap();
            assert_eq!(after_how, "exactly");
            let before = lines();
            let (gains, gap, _, how) = session.review_endgame(play, false, None).unwrap().unwrap();
            assert!(once(passes(before)), "{:?}", passes(before));
            assert_eq!(gains, after.unwrap().to_string());
            assert_eq!(gap, best_value.as_f64() - after.unwrap().as_f64());
            assert_eq!(how, "");
            others += 1;
        }
        assert!(others > 1, "{others}");
        // a move no root holds: a phony that stood, 13A .AT., and the same
        // withdrawn, a scoreless turn where challenges are not passes, else a
        // pass; each as a solve after it finds it
        let phony = movegen::Play::Place {
            down: false,
            lane: 12,
            idx: 0,
            word: [0, 1, 20, 0][..].into(),
            score: equity::Points::new(9).scaled(),
        };
        let mut passing = session_of(|rules| rules.challenges_are_passes = true);
        run(&mut passing, "new 7").unwrap();
        small_endgame(&mut passing, (0, 0));
        let check = |session: &mut Session, withdrawn: bool| {
            let held = (phony.clone(), withdrawn);
            let (after, _) = session
                .played_endgame(&state, &held, &limits, None)
                .unwrap();
            let (gains, _, _, how) = session
                .review_endgame(&phony, withdrawn, None)
                .unwrap()
                .unwrap();
            assert_eq!(gains, after.unwrap().to_string(), "{withdrawn}");
            assert_eq!(how, "", "{withdrawn}");
        };
        check(&mut session, false);
        check(&mut session, true);
        check(&mut passing, true);
    }

    #[test]
    #[inline]
    fn an_endgame_values_a_move_played() {
        // each move the solve makes, played, is worth what the solve finds it
        // worth: with no scoreless turn before it, and after a pass, where a
        // pass ends the game; with three points more, three more
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let limits = endgame::Limits::NONE;
        let three = equity::Points::new(3).scaled();
        for scoreless in [(0, 0), (1, 1)] {
            let state = small_endgame(&mut session, scoreless);
            let mut solver = session.take_endgame_solver::<true>(&state, true).unwrap();
            let firsts = solver
                .value_first_moves(0, &limits, &mut None, &[])
                .unwrap();
            session.keep_endgame_solver(solver).unwrap();
            assert!(firsts.len() > 2, "{}", firsts.len());
            for first in firsts {
                assert!(first.exact);
                let mut held = (first.play, false);
                let played = session
                    .played_endgame(&state, &held, &limits, None)
                    .unwrap();
                assert_eq!(played, (first.value, "exactly".to_string()));
                if let movegen::Play::Place { score, .. } = &mut held.0 {
                    *score += three;
                    let played = session
                        .played_endgame(&state, &held, &limits, None)
                        .unwrap();
                    assert_eq!(played.0, first.value.map(|value| value + three));
                }
            }
        }
        // a phony that stood, 13A .AT. (an A and a T played between the A and
        // the E on row 13), which leaves the E: its nine points (as played),
        // less what player 2 gains then
        let state = small_endgame(&mut session, (0, 0));
        let phony = movegen::Play::Place {
            down: false,
            lane: 12,
            idx: 0,
            word: [0, 1, 20, 0][..].into(),
            score: equity::Points::new(9).scaled(),
        };
        let mut after = state.clone();
        after.board_tiles[12 * 15 + 1] = 1;
        after.board_tiles[12 * 15 + 2] = 20;
        after.players[0].rack = vec![5];
        after.turn = 1;
        let theirs = their_endgame(&mut session, &after);
        let played = session.played_endgame(&state, &(phony.clone(), false), &limits, None);
        assert_eq!(
            played.unwrap().0,
            Some(equity::Points::new(9).scaled() - theirs)
        );
        // withdrawn, the turn is lost: a scoreless turn where challenges are
        // not passes, else a pass
        let mut lost = state.clone();
        lost.zero_turns = 1;
        lost.turn = 1;
        let theirs = their_endgame(&mut session, &lost);
        let played = session.played_endgame(&state, &(phony.clone(), true), &limits, None);
        assert_eq!(played.unwrap().0, Some(-theirs));
        let mut passing = session_of(|rules| rules.challenges_are_passes = true);
        run(&mut passing, "new 7").unwrap();
        let state = small_endgame(&mut passing, (0, 0));
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        let passed = passing.played_endgame(&state, &(pass, false), &limits, None);
        let withdrawn = passing.played_endgame(&state, &(phony, true), &limits, None);
        assert_eq!(withdrawn.unwrap(), passed.unwrap());
        // as typed
        for line in [
            "endgame 13A .AT.",
            "endgame 13A .AT. --bonus 2",
            "endgame 13A .AT. --withdraw",
            "endgame pass",
        ] {
            run(&mut session, line).unwrap();
        }
        // the endgame command's one solve, the move played searched first,
        // values it as a solve of its own after it does: the phony as played,
        // and withdrawn
        let state = small_endgame(&mut session, (0, 0));
        let phony = movegen::Play::Place {
            down: false,
            lane: 12,
            idx: 0,
            word: [0, 1, 20, 0][..].into(),
            score: equity::Points::new(9).scaled(),
        };
        for withdrawn in [false, true] {
            let held = (phony.clone(), withdrawn);
            let played = session.played_endgame(&state, &held, &limits, None);
            let (value, how) = played.unwrap();
            session.kept_endgame = None;
            let t0 = std::time::Instant::now();
            let found = session.endgame_step(Some(&held), t0, None).unwrap();
            let gains = value.unwrap();
            let said = format!(": the side to move gains {gains} on the spread from here, {how}\n");
            assert!(found.contains(&said), "{found}");
        }
    }

    // a session of a_pre_endgame_values_a_move_as_played's small pre-endgame,
    // player 1 to move holding A and E, player 2 an A, and the bag a T
    fn small_pre_endgame() -> Session {
        let mut session = session_of(|_| {});
        run(&mut session, "new 7").unwrap();
        let board = small_endgame_board(&session.game_config, &[1, 1, 5, 20]);
        let mut state = game_state::GameState::new(&session.game_config);
        state.board_tiles.copy_from_slice(&board);
        state.bag.set_from_iter([20]);
        state.players[0].rack = vec![1, 5];
        state.players[1].rack = vec![1];
        session.state = state;
        session
    }

    #[test]
    #[inline]
    fn a_pre_endgame_values_a_move_played() {
        // the small pre-endgame: the move played, 13A .AE. (a phony that
        // stood) or withdrawn, as the search values it so
        let mut session = small_pre_endgame();
        let state = session.state.clone();
        let board = state.board_tiles.clone();
        let phony = movegen::Play::Place {
            down: false,
            lane: 12,
            idx: 0,
            word: [0, 1, 5, 0][..].into(),
            score: equity::Points::new(9).scaled(),
        };
        let pass = movegen::Play::Exchange {
            tiles: [][..].into(),
        };
        for (play, withdrawn) in [(&phony, false), (&phony, true)] {
            let parts = (&state, &[1, 5][..], &[][..]);
            let roots = played_roots((play, withdrawn));
            let progress = pre_endgame_progress::<play_scorer::PlayScorer, false>(
                &session.game_config,
                parts,
                (1, 0),
                (roots, &session.peg),
            );
            let mut progress = progress.unwrap();
            let solved = pre_endgame_solved(&mut session, &mut progress);
            let model = endgame::PegModel::InfoSets;
            let valued = if withdrawn { &pass } else { play };
            let at = (&[1u8, 5][..], 1);
            let known = peg_played(&mut session, &board, at, [0, 0], model, (valued, withdrawn));
            assert_eq!((solved.win_pct, solved.expected_margin), known);
        }
        for line in [
            "endgame 13A .AE.",
            "endgame 13A .AE. --bonus -2",
            "endgame 13A .AE. --withdraw",
            "endgame pass",
        ] {
            run(&mut session, line).unwrap();
        }
    }

    // what the solver the last endgame command kept answers for state given no
    // time to spend: whether exactly (its first depth always finishes, and a
    // solve that reached the end of every line left that end in its table),
    // and the value
    fn answered_at_once(
        session: &mut Session,
        state: &game_state::GameState,
    ) -> (bool, Option<equity::Equity>) {
        let at_once = endgame::Limits {
            time: Some(std::time::Duration::ZERO),
            states: None,
            memory: None,
            clock: None,
            stop: None,
        };
        let mut solver = session.take_endgame_solver::<true>(state, false).unwrap();
        let solved = solve_endgame(&mut solver, state, &at_once, true, None);
        session.keep_endgame_solver(solver).unwrap();
        let solved = solved.unwrap();
        (solved.exact, solved.value)
    }

    #[test]
    #[inline]
    fn an_endgame_given_no_time_is_solved_to_its_end() {
        // the small endgame of an_endgame_values_a_move_played, given no time:
        // solved to the end of every line, to what a solve with no limit finds
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let state = small_endgame(&mut session, (0, 0));
        run(&mut session, "endgame").unwrap();
        let kept = session.kept_endgame.as_ref().unwrap();
        assert!(kept.of.same_as(&session.endgame_of()));
        let answered = answered_at_once(&mut session, &state);
        let mut solver = session.take_endgame_solver::<true>(&state, true).unwrap();
        let whole = solve_endgame(&mut solver, &state, &endgame::Limits::NONE, true, None);
        session.keep_endgame_solver(solver).unwrap();
        let whole = whole.unwrap();
        assert!(whole.exact);
        assert_eq!(answered, (true, whole.value));
        // paused at once, it stops past its first depth, and endgame again
        // goes on with the solver it kept, to the same end
        let mut paused = self::session();
        run(&mut paused, "new 7").unwrap();
        small_endgame(&mut paused, (0, 0));
        run_paused(&mut paused, "endgame");
        assert!(!answered_at_once(&mut paused, &state).0);
        run(&mut paused, "endgame").unwrap();
        assert_eq!(answered_at_once(&mut paused, &state), (true, whole.value));
        // a change to the game lets the solves kept go
        run(&mut paused, "play pass").unwrap();
        assert!(paused.kept_endgame.is_none());
    }

    // run line with the pause flag raised, as a line typed raises it: an
    // endgame's solve stops at once
    fn run_paused(session: &mut Session, line: &str) {
        session
            .pause
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let ran = run(session, line);
        session
            .pause
            .store(false, std::sync::atomic::Ordering::SeqCst);
        ran.unwrap();
    }

    // whether the best move's search the last endgame command kept is done,
    // and its best move so far, with its chance to win and its mean margin
    fn kept_best(
        session: &Session,
    ) -> (bool, Option<(movegen::Play, f64, Option<equity::Equity>)>) {
        let kept = &session.kept_endgame.as_ref().unwrap().searches;
        let (_, search) = kept.iter().find(|(its, _)| its.is_none()).unwrap();
        let best = search.answer_moves(0..1).into_iter().next();
        let best = best.map(|best| (best.play, best.win_pct, best.expected_margin));
        (search.is_done(), best)
    }

    #[test]
    #[inline]
    fn a_pre_endgame_given_no_time_is_searched_to_its_end() {
        // the small pre-endgame, given no time: searched to its end; paused at
        // once, it stops, and endgame again goes on with the search kept, to
        // the same answer
        let mut session = small_pre_endgame();
        run(&mut session, "endgame").unwrap();
        let whole = kept_best(&session);
        assert!(whole.0 && whole.1.is_some());
        let mut paused = small_pre_endgame();
        run_paused(&mut paused, "endgame");
        assert!(!kept_best(&paused).0);
        run(&mut paused, "endgame").unwrap();
        assert!(kept_best(&paused) == whole);
        // with a move played to value, the best move's search kept goes on,
        // done in no time, and the move played's begins; then each kept goes
        // on, also where endgame names the best move's alone
        run_paused(&mut paused, "endgame 13A .AE.");
        assert!(kept_best(&paused) == whole);
        run(&mut paused, "endgame 13A .AE.").unwrap();
        run_paused(&mut paused, "endgame");
        assert!(kept_best(&paused) == whole);
        let searches = &paused.kept_endgame.as_ref().unwrap().searches;
        assert_eq!(searches.len(), 2);
        assert!(searches.iter().any(|(its, _)| its.is_some()));
        assert!(searches.iter().all(|(_, search)| search.is_done()));
    }

    // a session with a printer, as main_shell makes one at a terminal, so that
    // a sim or an endgame typed runs in the background, and what the printer
    // says
    pub fn printing() -> (Session, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        printing_of(game_config::make_english_game_config())
    }

    // a session as printing makes it, under these rules
    fn printing_of(
        rules: game_config::GameConfig,
    ) -> (Session, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let saying = said.clone();
        let printer: Printer = std::sync::Arc::new(std::sync::Mutex::new(move |text| {
            saying.lock().unwrap().push(text);
            Ok(())
        }));
        (session_printing_to(rules, Some(printer)), said)
    }

    // a line as typed, at a terminal: the job it started or went on with
    pub(super) fn run_typed(session: &mut Session, line: &str) -> Option<usize> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        run_words(session, line, &words, true).unwrap()
    }

    // job n's session, once its thread has ended
    pub(super) fn job_after(session: &mut Session, n: usize) -> &mut Session {
        session.join_job(n, true).unwrap();
        match &mut session.job_slot(n).unwrap().run {
            Some(JobRun::Held(job)) => job,
            _ => unreachable!("joined"),
        }
    }

    #[test]
    #[inline]
    fn an_endgame_typed_runs_as_a_job_until_paused() {
        // the pause flag stops a solve as a limit would, its work kept, and
        // endgame again goes on to the end
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let mut whole = session();
        run(&mut whole, "new 7").unwrap();
        let state = small_endgame(&mut whole, (0, 0));
        run(&mut whole, "endgame").unwrap();
        let answer = answered_at_once(&mut whole, &state);
        assert!(answer.0);
        let mut paused = session();
        run(&mut paused, "new 7").unwrap();
        small_endgame(&mut paused, (0, 0));
        paused.pause().store(true, seq_cst);
        run(&mut paused, "endgame").unwrap();
        paused.pause().store(false, seq_cst);
        assert!(!answered_at_once(&mut paused, &state).0);
        run(&mut paused, "endgame").unwrap();
        assert_eq!(answered_at_once(&mut paused, &state), answer);
        // typed with a printer, it runs as a job, its own session solving it;
        // once it ends, what it found is said through the printer
        let (mut typed, said) = printing();
        run(&mut typed, "new 7").unwrap();
        small_endgame(&mut typed, (0, 0));
        let n = run_typed(&mut typed, "endgame").unwrap();
        assert!(typed.kept_endgame.is_none());
        let job = job_after(&mut typed, n);
        assert_eq!(answered_at_once(job, &state), answer);
        assert_eq!(said.lock().unwrap().len(), 1);
        // stopped where it is, endgame again on the same position goes on with
        // the same job; a change to the game ends no job, and endgame on
        // another position is a job of its own
        let (mut typed, said) = printing();
        run(&mut typed, "new 7").unwrap();
        small_endgame(&mut typed, (0, 0));
        let n = typed.new_job(&Work::Endgame).unwrap();
        let stop = typed.job_slot(n).unwrap().stop.clone();
        stop.store(true, seq_cst);
        let words = ["endgame".to_string()];
        let command = commands::parse(&mut typed.commands.lock().unwrap(), &words)
            .ok()
            .unwrap();
        typed.spawn_job(n, "endgame", &command).unwrap();
        let job = job_after(&mut typed, n);
        stop.store(false, seq_cst);
        assert!(!answered_at_once(job, &state).0);
        assert_eq!(run_typed(&mut typed, "endgame"), Some(n));
        assert_eq!(answered_at_once(job_after(&mut typed, n), &state), answer);
        assert_eq!(said.lock().unwrap().len(), 2);
        assert!(run(&mut typed, "pause").is_err());
        run(&mut typed, "play pass").unwrap();
        assert!(typed.has_job(n));
        small_endgame(&mut typed, (1, 0));
        let other = run_typed(&mut typed, "endgame").unwrap();
        assert_ne!(other, n);
        job_after(&mut typed, other);
        typed.kill_job(n).unwrap();
        assert!(!typed.has_job(n) && typed.has_job(other));
        // kill done lets go of every job not running, as kill N does
        typed.kill_done_jobs().unwrap();
        assert!(!typed.has_job(other));
        // a pre-endgame, the same
        let mut whole = small_pre_endgame();
        run(&mut whole, "endgame").unwrap();
        let (mut typed, said) = printing();
        run(&mut typed, "new 7").unwrap();
        typed.state = small_pre_endgame().state;
        let n = run_typed(&mut typed, "endgame").unwrap();
        let job = job_after(&mut typed, n);
        assert!(kept_best(job) == kept_best(&whole));
        assert_eq!(said.lock().unwrap().len(), 1);
    }

    #[test]
    #[inline]
    fn each_pass_of_an_endgame_typed_is_said_as_it_ends() {
        // with progress on, each pass says its depth, the time, its best move,
        // and its value, deeper each time, the last the answer's; stopping
        // there leaves the answer as it was; ps says how far it got. A
        // pre-endgame's passes, the same
        let passes = |said: &[String]| {
            let lines = said.iter().filter(|line| line.contains(" finished after "));
            lines.cloned().collect::<Vec<_>>()
        };
        let depth = |line: &str| -> i8 {
            let after = line.strip_prefix("endgame: depth ").unwrap();
            after.split(' ').next().unwrap().parse().unwrap()
        };
        let mut whole = session();
        run(&mut whole, "new 7").unwrap();
        let state = small_endgame(&mut whole, (0, 0));
        run(&mut whole, "endgame").unwrap();
        let answer = answered_at_once(&mut whole, &state);
        let (mut typed, said) = printing();
        run(&mut typed, "progress on").unwrap();
        run(&mut typed, "new 7").unwrap();
        small_endgame(&mut typed, (0, 0));
        let n = run_typed(&mut typed, "endgame").unwrap();
        let job = job_after(&mut typed, n);
        assert_eq!(answered_at_once(job, &state), answer);
        let rows = typed.job_rows().unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].1.contains("endgame") && rows[0].1.contains("done"));
        assert!(rows[0].1.ends_with(" finished"), "{}", rows[0].1);
        let said = said.lock().unwrap();
        let lines = passes(&said);
        assert!(!lines.is_empty());
        assert!(lines.windows(2).all(|w| depth(&w[0]) < depth(&w[1])));
        let last = lines.last().unwrap();
        let gains = format!("gains {}\n", answer.1.unwrap());
        assert!(last.ends_with(&gains), "{last}");
        let found = said.last().unwrap();
        let best = last.split(": ").nth(2).unwrap().split(", ").next().unwrap();
        assert!(found.contains(best), "{found}");
        let mut whole = small_pre_endgame();
        run(&mut whole, "endgame").unwrap();
        let (mut typed, said) = printing();
        run(&mut typed, "progress on").unwrap();
        run(&mut typed, "new 7").unwrap();
        typed.state = small_pre_endgame().state;
        let n = run_typed(&mut typed, "endgame").unwrap();
        let job = job_after(&mut typed, n);
        assert!(kept_best(job) == kept_best(&whole));
        let lines = passes(&said.lock().unwrap());
        assert!(!lines.is_empty());
    }

    #[test]
    #[inline]
    fn a_pre_endgame_searches_by_the_model_set() {
        // random draws: searched to its end, as info sets are
        let mut session = small_pre_endgame();
        run(&mut session, "endgame --model random-draws").unwrap();
        assert!(session.peg.model == endgame::PegModel::RandomDraws);
        run(&mut session, "endgame").unwrap();
        let (done, best) = kept_best(&session);
        assert!(done && best.is_some());
        assert!(run(&mut session, "endgame model info-sets").is_err());
        run(&mut session, "endgame --model info-sets").unwrap();
        assert!(session.kept_endgame.is_none());
        // a setting given with a move is set, kept, and solved with
        let mut moved = small_pre_endgame();
        let text = best
            .map(|(play, _, _)| moved.play_text(&play).unwrap())
            .unwrap();
        run(&mut moved, &format!("endgame {text} --model random-draws")).unwrap();
        assert!(moved.peg.model == endgame::PegModel::RandomDraws);
        assert!(kept_best(&moved).1.is_some());
    }

    #[test]
    #[inline]
    fn a_pre_endgame_values_the_part_set() {
        // part 2 of 2: its search is of that part; 0 of 2 and 3 of 2 refused
        let mut session = small_pre_endgame();
        run(&mut session, "endgame --part 2 2").unwrap();
        run(&mut session, "endgame").unwrap();
        let kept = &session.kept_endgame.as_ref().unwrap().searches;
        assert!(kept.iter().all(|(_, search)| search.part_of() == (1, 2)));
        assert!(run(&mut session, "endgame --part 0 2").is_err());
        assert!(run(&mut session, "endgame --part 3 2").is_err());
        assert_eq!(session.peg.part, (1, 2));
    }

    #[test]
    #[inline]
    fn a_pre_endgame_estimates_as_set() {
        // estimates off: searched to its end, to the answer with them on
        let mut whole = small_pre_endgame();
        assert!(whole.peg.estimates);
        run(&mut whole, "endgame").unwrap();
        let mut session = small_pre_endgame();
        run(&mut session, "endgame --no-estimates").unwrap();
        assert!(!session.peg.estimates);
        run(&mut session, "endgame").unwrap();
        let (done, best) = kept_best(&session);
        assert!(done && best == kept_best(&whole).1);
        // each setting given changes only itself
        run(&mut session, "endgame --no-estimates --no-cuts").unwrap();
        assert!(!session.peg.estimates && !session.peg.cuts);
        run(&mut session, "endgame --estimates").unwrap();
        assert!(session.peg.estimates && !session.peg.cuts);
        run(&mut session, "endgame --estimates --no-estimates").unwrap();
        assert!(!session.peg.estimates);
    }

    #[test]
    #[inline]
    fn a_pre_endgame_cuts_as_set() {
        // cuts off: searched to its end, to the answer it has with them on
        let mut whole = small_pre_endgame();
        run(&mut whole, "endgame").unwrap();
        let mut session = small_pre_endgame();
        run(&mut session, "endgame --no-cuts").unwrap();
        assert!(!session.peg.cuts);
        run(&mut session, "endgame").unwrap();
        let (done, best) = kept_best(&session);
        assert!(done && best == kept_best(&whole).1);
        assert!(run(&mut session, "endgame cuts off").is_err());
    }

    // a line run as main_shell runs it with the prompt shown, what it says
    // going through the printer
    fn run_here(session: &mut Session, line: &str) -> error::Returns<()> {
        let words = line
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        session.live = true;
        match session.parsed(&words, &mut Vec::new())? {
            Some(command) => session.run_one(line, &command),
            None => Ok(()),
        }
    }

    #[test]
    #[inline]
    fn endgame_moves_lists_the_pre_endgames_moves_best_first() {
        // a row each, the best move's first, as many as asked
        let (mut session, said) = printing();
        run(&mut session, "new 7").unwrap();
        session.state = small_pre_endgame().state;
        assert!(run_here(&mut session, "endgame moves").is_err());
        run_here(&mut session, "endgame").unwrap();
        let (_, best) = kept_best(&session);
        let (best, _, _) = best.unwrap();
        said.lock().unwrap().clear();
        run_here(&mut session, "endgame moves 2").unwrap();
        let said = said.lock().unwrap().concat();
        let rows = said.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 3, "{said}");
        assert!(rows[0].starts_with("2 of "), "{said}");
        let walk = session.walk_vocab().unwrap();
        let snapshot = movegen::BoardSnapshot::new(
            &session.state.board_tiles,
            &session.game_config,
            &walk,
            &session.klv,
        );
        let best = format!("  1. {}: win% ", best.fmt(&snapshot).unwrap());
        assert!(rows[1].starts_with(&best), "{said}");
    }

    #[test]
    #[inline]
    fn endgame_draws_lists_a_moves_value_for_each_rack_the_opponent_may_hold() {
        // the best move: a row a rack, the deals summing to the splits' deals
        let (mut session, said) = printing();
        run(&mut session, "new 7").unwrap();
        session.state = small_pre_endgame().state;
        run_here(&mut session, "endgame").unwrap();
        let (_, best) = kept_best(&session);
        let (best, _, _) = best.unwrap();
        let walk = session.walk_vocab().unwrap();
        let snapshot = movegen::BoardSnapshot::new(
            &session.state.board_tiles,
            &session.game_config,
            &walk,
            &session.klv,
        );
        let text = best.fmt(&snapshot).unwrap().to_string();
        let text = text.rsplit_once(' ').unwrap().0.to_string();
        said.lock().unwrap().clear();
        run_here(&mut session, &format!("endgame draws {text}")).unwrap();
        let said = said.lock().unwrap().concat();
        let deals = (said.lines())
            .filter_map(|row| {
                row.split(": ")
                    .nth(1)?
                    .split(' ')
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .sum::<u64>();
        let searches = &session.kept_endgame.as_ref().unwrap().searches;
        let (_, search) = searches.iter().find(|(its, _)| its.is_none()).unwrap();
        assert!(
            endgame::BigInt::from(i128::from(deals)) == search.splits().1,
            "{said}"
        );
    }

    #[test]
    #[inline]
    fn endgame_orders_lists_a_moves_bag_orders_each_once() {
        // the best move: a row a grouped order, the told-apart orders they
        // stand for summing to the bag's orders; a page as asked
        let (mut session, said) = printing();
        run(&mut session, "new 7").unwrap();
        session.state = small_pre_endgame().state;
        run_here(&mut session, "endgame").unwrap();
        let (_, best) = kept_best(&session);
        let (best, _, _) = best.unwrap();
        let walk = session.walk_vocab().unwrap();
        let snapshot = movegen::BoardSnapshot::new(
            &session.state.board_tiles,
            &session.game_config,
            &walk,
            &session.klv,
        );
        let text = best.fmt(&snapshot).unwrap().to_string();
        let text = text.rsplit_once(' ').unwrap().0.to_string();
        said.lock().unwrap().clear();
        run_here(&mut session, &format!("endgame orders {text}")).unwrap();
        let all = said.lock().unwrap().concat();
        let told = |text: &str| {
            (text.lines())
                .filter_map(|row| {
                    row.split(" x")
                        .nth(1)?
                        .split(':')
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
                .collect::<Vec<_>>()
        };
        let searches = &mut session.kept_endgame.as_mut().unwrap().searches;
        let (_, search) = searches.iter_mut().find(|(its, _)| its.is_none()).unwrap();
        let class = search.draw_class(&best);
        assert_eq!(told(&all).len(), search.class_count(class), "{all}");
        let orders = endgame::BigInt::from(i128::from(told(&all).iter().sum::<u64>()));
        assert!(orders == search.bag_orders(), "{all}");
        assert!(!all.contains("not walked"), "{all}");
        said.lock().unwrap().clear();
        run_here(
            &mut session,
            &format!("endgame orders {text} --from 1 --count 2"),
        )
        .unwrap();
        let page = said.lock().unwrap().concat();
        let rows = all.lines().skip(2).take(2).collect::<Vec<_>>();
        assert_eq!(page.lines().skip(1).collect::<Vec<_>>(), rows, "{page}");
    }

    // under a reply model a move's bag orders give each model's outcome and
    // margin, both walked at once, and the bag orders it wins under each
    #[test]
    #[inline]
    fn endgame_orders_under_a_reply_model_give_both_models() {
        let (mut session, said) = printing();
        run(&mut session, "new 7").unwrap();
        session.state = small_pre_endgame().state;
        run_here(&mut session, "endgame --model adversarial").unwrap();
        run_here(&mut session, "endgame").unwrap();
        let (_, best) = kept_best(&session);
        let (best, _, _) = best.unwrap();
        let walk = session.walk_vocab().unwrap();
        let snapshot = movegen::BoardSnapshot::new(
            &session.state.board_tiles,
            &session.game_config,
            &walk,
            &session.klv,
        );
        let text = best.fmt(&snapshot).unwrap().to_string();
        let text = text.rsplit_once(' ').unwrap().0.to_string();
        said.lock().unwrap().clear();
        run_here(&mut session, &format!("endgame orders {text}")).unwrap();
        let all = said.lock().unwrap().concat();
        assert!(all.contains(" bag orders: won "), "{all}");
        let rows = (all.lines())
            .filter(|row| row.contains(" x"))
            .collect::<Vec<_>>();
        assert!(!rows.is_empty(), "{all}");
        for row in rows {
            assert!(row.contains(": adversarial "), "{row}");
            assert!(row.contains("; cooperative "), "{row}");
        }
    }

    #[test]
    #[inline]
    fn endgame_moves_values_every_first_move_of_an_empty_bag() {
        // the best first, gaining what the solve found; only one, one row
        let mut whole = session();
        run(&mut whole, "new 7").unwrap();
        let state = small_endgame(&mut whole, (0, 0));
        run(&mut whole, "endgame").unwrap();
        let (_, value) = answered_at_once(&mut whole, &state);
        let (mut session, said) = printing();
        run(&mut session, "new 7").unwrap();
        small_endgame(&mut session, (0, 0));
        run_here(&mut session, "endgame moves").unwrap();
        let rows = session
            .kept_endgame
            .as_ref()
            .unwrap()
            .first_moves
            .rows
            .len();
        let text = said.lock().unwrap().concat();
        assert_eq!(text.lines().count(), rows);
        let gains = format!(": the side to move gains {} on", value.unwrap());
        let first = text.lines().next().unwrap();
        assert!(first.contains(&gains), "{text}");
        let best = first.split(": ").next().unwrap().trim_start_matches(' ');
        let best = best.split_once(". ").unwrap().1;
        let best = best.rsplit_once(' ').unwrap().0.to_string();
        said.lock().unwrap().clear();
        run_here(&mut session, &format!("endgame --only {best}")).unwrap();
        run_here(&mut session, "endgame moves").unwrap();
        assert_eq!(said.lock().unwrap().concat().lines().count(), 1);
    }

    #[test]
    #[inline]
    fn sim_new_sims_the_callers_plays_alone() {
        // two plays added, stepped on one seed alike in two sessions; one
        // removed, the other paused then stepping nothing; the plies and
        // pruning set, the results kept; a change to the game ends it
        let made = || {
            let mut session = session();
            for line in &GAME[..2] {
                run(&mut session, line).unwrap();
            }
            run(&mut session, "gen 2").unwrap();
            let texts = (session.listed_moves.clone().iter())
                .map(|(play, _)| session.play_text(play).unwrap())
                .collect::<Vec<_>>();
            run(&mut session, "sim new --plies 2 --seed 1 --known ?").unwrap();
            for text in &texts {
                run(&mut session, &format!("sim add {text}")).unwrap();
            }
            run(&mut session, "sim 16").unwrap();
            (session, texts)
        };
        let ((session, texts), (other, _)) = (made(), made());
        let (mut other, mut session) = (other, session);
        let means = |session: &mut Session| {
            (candidates_of(session).iter())
                .map(|c| (c.rollouts, c.mean))
                .collect::<Vec<_>>()
        };
        let mine = means(&mut session);
        assert_eq!(mine, means(&mut other));
        assert_eq!(mine, [(16.0, mine[0].1), (16.0, mine[1].1)]);
        run(&mut session, &format!("sim against {}", texts[0])).unwrap();
        run(&mut session, &format!("sim remove {}", texts[1])).unwrap();
        assert_eq!(candidates_of(&mut session).len(), 1);
        run(&mut session, &format!("sim pause {}", texts[0])).unwrap();
        run(&mut session, "sim 8").unwrap();
        assert_eq!(session.sim.as_ref().unwrap().sim.iterations(), 16);
        run(&mut session, &format!("sim resume {}", texts[0])).unwrap();
        run(&mut session, "sim set --plies end").unwrap();
        run(&mut session, "sim prune 4 2 0.01").unwrap();
        run(&mut session, "sim z 0.05").unwrap();
        run(&mut session, "sim 8").unwrap();
        assert_eq!(session.sim.as_ref().unwrap().sim.iterations(), 24);
        run(&mut session, GAME[2]).unwrap();
        assert!(session.sim.is_none());
    }

    #[test]
    #[inline]
    fn sim_new_keeps_a_pinned_candidate_from_being_pruned() {
        let mut session = session();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "gen 2").unwrap();
        let texts = (session.listed_moves.clone().iter())
            .map(|(play, _)| session.play_text(play).unwrap())
            .collect::<Vec<_>>();
        run(&mut session, "sim new --plies 2 --seed 1 --known ?").unwrap();
        run(&mut session, &format!("sim add {}", texts[0])).unwrap();
        for text in &texts {
            run(&mut session, &format!("sim pin {text}")).unwrap();
        }
        run(&mut session, "sim prune 4 0 0").unwrap();
        run(&mut session, "sim 16").unwrap();
        assert!(
            (candidates_of(&mut session).iter())
                .all(|c| c.pinned && c.state == "running" && c.rollouts == 16.0)
        );
        run(&mut session, &format!("sim unpin {}", texts[1])).unwrap();
        let candidates = candidates_of(&mut session);
        assert!(candidates[0].pinned && !candidates[1].pinned);
    }

    #[test]
    #[inline]
    fn sim_new_at_a_terminal_is_a_job_its_commands_act_on() {
        let (mut session, _) = printing();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "gen 1").unwrap();
        let (play, _) = session.listed_moves[0].clone();
        let text = session.play_text(&play).unwrap();
        let n = run_typed(&mut session, "sim new --seed 1").unwrap();
        assert_eq!(run_typed(&mut session, &format!("sim add {text}")), Some(n));
        assert_eq!(run_typed(&mut session, "sim 8"), Some(n));
        let job = job_after(&mut session, n);
        assert_eq!(job.sim.as_ref().unwrap().sim.iterations(), 8);
        assert!(session.sim.is_none());
    }

    #[test]
    #[inline]
    fn an_endgames_line_says_what_each_ply_gains() {
        // the first ply gains what the solve found
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let state = small_endgame(&mut session, (0, 0));
        let mut solver = session.take_endgame_solver::<true>(&state, true).unwrap();
        let solved = solve_endgame(&mut solver, &state, &endgame::Limits::NONE, true, None);
        let line = session.endgame_line(&mut solver, &state);
        session.keep_endgame_solver(solver).unwrap();
        let (solved, line) = (solved.unwrap(), line.unwrap());
        let gains = format!(", its player gains {} from here", solved.value.unwrap());
        assert!(line[0].ends_with(&gains), "{}", line[0]);
        assert!(line.iter().all(|row| row.contains(", its player gains ")));
    }

    #[test]
    #[inline]
    fn an_endgames_first_moves_are_steered() {
        // only the best move searched, the answer stands; that move paused,
        // the others answer; only it and it paused, nothing is left to search
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let state = small_endgame(&mut session, (0, 0));
        run(&mut session, "endgame").unwrap();
        let whole = answered_at_once(&mut session, &state);
        let mut solver = session.take_endgame_solver::<true>(&state, false).unwrap();
        let mut line = Vec::new();
        solver.collect_pv(state.turn, &mut line, &mut None).unwrap();
        session.keep_endgame_solver(solver).unwrap();
        let walk = session.walk_vocab().unwrap();
        let snapshot = movegen::BoardSnapshot::new(
            &state.board_tiles,
            &session.game_config,
            &walk,
            &session.klv,
        );
        let best = line[0].1.fmt(&snapshot).unwrap().to_string();
        let best = best.rsplit_once(' ').unwrap().0.to_string();
        run(&mut session, &format!("endgame --only {best}")).unwrap();
        run(&mut session, "endgame").unwrap();
        assert_eq!(answered_at_once(&mut session, &state), whole);
        run(&mut session, &format!("endgame --pause {best}")).unwrap();
        assert!(run(&mut session, "endgame").is_err());
        run(&mut session, &format!("endgame --resume {best}")).unwrap();
        run(&mut session, "endgame").unwrap();
        let mut others = super::Session::new(
            true,
            None,
            session.game_config.clone(),
            None,
            std::sync::Arc::clone(&session.commands),
        )
        .unwrap();
        others
            .use_kwg("tiny", session.kwg.as_ref().unwrap().1.clone())
            .unwrap();
        run(&mut others, "new 7").unwrap();
        small_endgame(&mut others, (0, 0));
        run(&mut others, &format!("endgame --pause {best}")).unwrap();
        run(&mut others, "endgame").unwrap();
        let steer = &others.kept_endgame.as_ref().unwrap().steer;
        let roots = steer.roots.as_ref().unwrap();
        assert!(matches!(
            roots.standing(&line[0].1),
            endgame::PegBagStanding::Paused
        ));
        // with tiles in the bag, the best move removed, another is best
        let mut pre = small_pre_endgame();
        run(&mut pre, "endgame").unwrap();
        let (_, Some((best, _, _))) = kept_best(&pre) else {
            unreachable!("valued")
        };
        let walk = pre.walk_vocab().unwrap();
        let snapshot =
            movegen::BoardSnapshot::new(&pre.state.board_tiles, &pre.game_config, &walk, &pre.klv);
        let text = best.fmt(&snapshot).unwrap().to_string();
        let text = text.rsplit_once(' ').unwrap().0.to_string();
        run(&mut pre, &format!("endgame --remove {text}")).unwrap();
        run(&mut pre, "endgame").unwrap();
        let (_, now) = kept_best(&pre);
        assert!(now.is_some_and(|(play, _, _)| play != best));
    }

    #[test]
    #[inline]
    fn a_sim_typed_runs_as_a_job() {
        // typed with a printer, a sim runs as a job, its own session simming
        // it; sim N again goes on with it while it is the current job and of
        // the position shown, sim show reads it, and once it ends, what it
        // found is said through the printer; a change to the game ends no job,
        // and a sim of the new position is a job of its own
        let rolled_out = |session: &mut Session| {
            let candidates = candidates_of(session);
            (candidates.iter())
                .filter(|c| c.state == "running")
                .max_by(|a, b| a.mean.total_cmp(&b.mean))
                .map(|c| c.rollouts)
        };
        let (mut session, said) = printing();
        for line in &GAME[..2] {
            run(&mut session, line).unwrap();
        }
        let n = run_typed(&mut session, "sim 32").unwrap();
        assert_eq!(rolled_out(job_after(&mut session, n)), Some(32.0));
        assert_eq!(said.lock().unwrap().len(), 1);
        assert_eq!(run_typed(&mut session, "sim 16"), Some(n));
        assert_eq!(rolled_out(job_after(&mut session, n)), Some(48.0));
        assert_eq!(run_typed(&mut session, "sim show 3"), Some(n));
        assert!(session.sim.is_none());
        run(&mut session, GAME[2]).unwrap();
        assert!(session.has_job(n));
        let other = run_typed(&mut session, "sim 16").unwrap();
        assert_ne!(other, n);
        job_after(&mut session, other);
        // fg makes a job the current one again; sim stop lets it go
        session.fg_job(n).unwrap();
        assert_eq!(run_typed(&mut session, "sim stop"), Some(n));
        assert!(!session.has_job(n) && session.has_job(other));
        assert!(run(&mut session, "sim show 3").is_err());
    }

    #[test]
    #[inline]
    fn an_endgame_is_solved_once_the_bag_is_empty() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        // the bag is empty: every tile but AT (the side to move's) and E is on
        // the board, in rows from the top, so that neither rack can make a
        // word on it
        let game_config = &session.game_config.clone();
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(if tile == 0 { 0x81 } else { tile });
            }
        }
        for held in [1, 20, 5] {
            let at = tiles.iter().position(|&t| t == held).unwrap();
            tiles.remove(at);
        }
        let mut state = game_state::GameState::new(game_config);
        state.board_tiles[..tiles.len()].copy_from_slice(&tiles);
        state.bag.set_from_iter(std::iter::empty());
        state.players[0].rack = vec![1, 20];
        state.players[1].rack = vec![5];
        session.state = state;
        run_paused(&mut session, "endgame");
        run(&mut session, "endgame").unwrap();
        let state = session.state.clone();
        let mut solver = session.take_endgame_solver::<true>(&state, true).unwrap();
        let solved = solve_endgame(
            &mut solver,
            &state,
            &endgame::Limits {
                time: Some(std::time::Duration::from_secs(5)),
                states: None,
                memory: None,
                clock: None,
                stop: None,
            },
            false,
            None,
        )
        .unwrap();
        assert!(solved.exact);
        // nothing can be played, so the side to move passes
        let mut line = Vec::new();
        solver.collect_pv(0, &mut line, &mut None).unwrap();
        assert!(matches!(&line[0].1, movegen::Play::Exchange { tiles } if tiles.is_empty()));
        // the line as the moves list shows it, its players numbered as the
        // shell numbers them
        let text = session.endgame_line(&mut solver, &session.state).unwrap();
        assert!(text[0].starts_with("  1. player 1 AT "), "{text:?}");
        assert!(text[1].starts_with("  2. player 2 E "), "{text:?}");
        assert!(matches!(
            session.bot_move(&sim_bot(16), &(None, None)).unwrap(),
            movegen::Play::Exchange { tiles } if tiles.is_empty()
        ));
        // with player 2 given and nothing known, the bag's one tile, all that
        // is left, is theirs, also as the side to move (the position is set
        // here, not rebuilt, so whose racks are given is set with it)
        session.players[1] = PlayerKind::Given;
        session.racks_given[1] = true;
        let e = std::mem::take(&mut session.state.players[1].rack);
        session.state.bag.return_tiles(&e);
        let state = session.endgame_state();
        assert!(state.bag.is_empty());
        assert_eq!(state.players[1].rack, [5]);
        run(&mut session, "endgame").unwrap();
        session.state.turn = 1;
        assert_eq!(session.endgame_state().players[1].rack, [5]);
        run(&mut session, "endgame").unwrap();
        // both players given: whose the tile is is not known, so there is no
        // endgame
        session.players[0] = PlayerKind::Given;
        session.racks_given[0] = true;
        assert!(!session.endgame_state().bag.is_empty());
        run(&mut session, "endgame").unwrap();
    }

    #[test]
    #[inline]
    fn the_computer_infers_nothing_for_a_solved_endgame() {
        // the position of the test above, after the opponent passed: the bag
        // is empty, and the board holds every tile but the side to move's AT
        // and E; an inference would read that pass
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let game_config = &session.game_config.clone();
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(if tile == 0 { 0x81 } else { tile });
            }
        }
        for held in [1, 20, 5] {
            let at = tiles.iter().position(|&t| t == held).unwrap();
            tiles.remove(at);
        }
        let mut state = game_state::GameState::new(game_config);
        state.board_tiles[..tiles.len()].copy_from_slice(&tiles);
        state.bag.set_from_iter(std::iter::empty());
        state.players[0].rack = vec![1, 20];
        state.players[1].rack = vec![5];
        session.moves_shown = vec![ShownMove {
            board_before: state.board_tiles.to_vec(),
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            player: 1,
            racks: (state.players.iter())
                .map(|player| player.rack.clone())
                .collect(),
            hidden: false,
        }];
        session.state = state;
        assert!(matches!(
            session.bot_move(&sim_bot(16), &(None, None)).unwrap(),
            movegen::Play::Exchange { tiles } if tiles.is_empty()
        ));
        // a hasty bot that solves once the bag is empty plays the solve's move
        // too
        let solving = move_picker::BotArgs {
            endgame: Some(move_picker::EndPicker::Solve),
            ..move_picker::BotArgs::hasty()
        };
        assert!(matches!(
            session.bot_move(&solving, &(None, None)).unwrap(),
            movegen::Play::Exchange { tiles } if tiles.is_empty()
        ));
        // the solve reads no kept leaves, so none were inferred: the inference
        // tables are built at their first use
        assert!(session.infer_tables.is_none());
    }

    #[test]
    #[inline]
    fn the_unseen_tiles_are_counted_as_vowels_consonants_and_blanks() {
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        // a blank, A, B, E, Z, a blank
        assert_eq!(
            crate::game_kind::vowels_consonants_blanks(alphabet, &[0, 1, 2, 5, 26, 0]),
            (2, 2, 2)
        );
        assert_eq!(
            crate::game_kind::vowels_consonants_blanks(alphabet, &[]),
            (0, 0, 0)
        );
    }

    #[test]
    #[inline]
    fn the_unseen_tiles_are_grouped_by_letter_in_pieces_of_six() {
        let game_config = game_config::make_english_game_config();
        let alphabet = game_config.alphabet();
        let shown = |tiles: &[u8]| GroupedTiles { alphabet, tiles }.to_string();
        // two blanks, seven A, two B, twelve E, and one F
        let mut tiles = vec![0, 0];
        tiles.extend([1; 7]);
        tiles.extend([2; 2]);
        tiles.extend([5; 12]);
        tiles.push(6);
        assert_eq!(shown(&tiles), "?? AAAAAA A BB EEEEEE EEEEEE F");
        assert_eq!(shown(&[1; 6]), "AAAAAA");
        assert_eq!(shown(&[]), "");
        // the Catalan L-L is one tile, so a run of two shows it twice
        let game_config = game_config::make_catalan_game_config();
        let alphabet = game_config.alphabet();
        let l_l = (0..alphabet.len())
            .find(|&tile| alphabet.of_rack(tile) == Some("L\u{b7}L"))
            .unwrap();
        let tiles = [0, l_l, l_l];
        assert_eq!(
            GroupedTiles {
                alphabet,
                tiles: &tiles,
            }
            .to_string(),
            "? L\u{b7}LL\u{b7}L"
        );
    }

    #[test]
    #[inline]
    fn a_public_inference_takes_the_movers_own_rack_as_unseen_too() {
        // after the opening AT, the inference for player 2's sim takes their
        // own rack out of the pool; the public view takes nothing out, so it
        // weighs the racks that hold their tiles too, and the leaves differ
        let mut session = session();
        for line in ["new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut session, line).unwrap();
        }
        let mover = session.kept_leaves().unwrap();
        assert!(!mover.is_empty());
        run(&mut session, "infer public").unwrap();
        assert!(session.public_view);
        assert!(log_of(&session).iter().any(|i| i == "infer public"));
        let public = session.kept_leaves().unwrap();
        assert!(public.len() >= mover.len());
        assert_ne!(public, mover);
        run(&mut session, "infer mover").unwrap();
        assert!(!session.public_view);
        assert_eq!(session.kept_leaves().unwrap(), mover);
        assert!(run(&mut session, "infer both").is_err());
    }

    #[test]
    #[inline]
    fn a_sim_of_a_public_inference_deals_only_leaves_the_mover_can_face() {
        for opening in ["play 8G AT", "play exch EE"] {
            let mut session = small_bag_session();
            for line in [
                "new 7",
                "rack AETAETE",
                opening,
                "rack ??EEEEE",
                "infer public",
                "infer show 1",
                "sim 1",
            ] {
                run(&mut session, line).unwrap();
            }
            assert!(session.sim.is_some());
        }
    }

    #[test]
    #[inline]
    fn the_inference_goes_through_each_of_the_movers_moves() {
        // the game keeps each move it shows, with its player and the racks
        // then
        let mut session = session();
        for line in GAME {
            run(&mut session, line).unwrap();
        }
        let players = (session.moves_shown.iter())
            .map(|shown| shown.player)
            .collect::<Vec<_>>();
        assert_eq!(players, [0, 1, 0]);
        // late in a game, with 85 tiles down in the bag's order and the Z with
        // the watcher: player 2 placed a Y, player 1 passed, and player 2
        // placed a T. The leaves are the T's, inferred from what the Y kept,
        // the watcher holding what they held at each move
        let game_config = &session.game_config.clone();
        let alphabet = game_config.alphabet();
        let mut board = vec![0u8; 15 * 15];
        let mut square = 0;
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                if square < 85 {
                    board[square] = if tile == 0 { 0x81 } else { tile };
                    square += 1;
                }
            }
        }
        let place = |lane: i8, tile: u8| movegen::Play::Place {
            down: false,
            lane,
            idx: lane,
            word: [tile][..].into(),
            score: equity::Equity::ZERO,
        };
        let racks = vec![vec![26], Vec::new()];
        let mut shown = vec![ShownMove {
            board_before: board.clone(),
            play: place(7, 25),
            player: 1,
            racks: racks.clone(),
            hidden: false,
        }];
        board[7 * 15 + 7] = 25;
        shown.push(ShownMove {
            board_before: board.clone(),
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            player: 0,
            racks: racks.clone(),
            hidden: false,
        });
        shown.push(ShownMove {
            board_before: board.clone(),
            play: place(8, 20),
            player: 1,
            racks,
            hidden: false,
        });
        board[8 * 15 + 8] = 20;
        session.state.board_tiles.copy_from_slice(&board);
        session.state.turn = 0;
        session.state.players[0].rack = vec![26];
        session.moves_shown = shown;
        let kwg = &session.kwg().unwrap().clone();
        let klv = &session.klv.clone();
        let mut tables = infer::InferTables::new(game_config, klv).unwrap();
        let mut move_generator = movegen::KurniaMoveGenerator::new(game_config);
        for public in [false, true] {
            session.public_view = public;
            let watcher: &[u8] = if public { &[] } else { &[26] };
            let mut infer_at = |at: usize, held: infer::Held<'_>| {
                let shown = &session.moves_shown[at];
                let mut leaves = infer::PackedLeaves::new();
                let mut carried = infer::Carried::default();
                infer::kept_leaves_carried_into(
                    &mut tables,
                    &mut move_generator,
                    &movegen::BoardSnapshot::new(
                        &shown.board_before,
                        game_config,
                        &movegen::Vocab::bare(kwg),
                        klv,
                    ),
                    watcher,
                    (&shown.play, held),
                    infer::InferOptions {
                        fuzz: infer::FUZZ,
                        threads: 1,
                        weigh_passes: false,
                    },
                    (&mut leaves, Some(&mut carried)),
                )
                .unwrap();
                let leaves = (0..leaves.len())
                    .map(|i| (leaves.leave(i).to_vec(), leaves.weight(i)))
                    .collect::<Vec<_>>();
                (leaves, carried)
            };
            let (first, carried) = infer_at(0, infer::Held::Any);
            assert!(!first.is_empty() && !carried.is_empty());
            let (chained, _) = infer_at(2, infer::Held::Kept(&carried, &[]));
            let (last_alone, _) = infer_at(2, infer::Held::Any);
            assert_ne!(chained, last_alone);
            assert_eq!(session.kept_leaves().unwrap(), chained);
            // an exchange of the watcher's that no one saw puts back tiles no
            // one knows, so the move after it is weighed from any rack the
            // unseen tiles could make
            if !public {
                session.moves_shown[1].play = movegen::Play::Exchange {
                    tiles: [26][..].into(),
                };
                session.moves_shown[1].hidden = true;
                assert_eq!(session.kept_leaves().unwrap(), last_alone);
                session.moves_shown[1].play = movegen::Play::Exchange {
                    tiles: [][..].into(),
                };
                session.moves_shown[1].hidden = false;
            }
        }
    }

    #[test]
    #[inline]
    fn progress_turns_on_and_off_and_is_not_logged() {
        let mut session = session();
        run(&mut session, "progress off").unwrap();
        assert!(session.quiet);
        run(&mut session, "progress on").unwrap();
        assert!(!session.quiet);
        assert!(run(&mut session, "progress").is_err());
        assert!(run(&mut session, "progress loud").is_err());
        assert!(!session.quiet);
        assert!(
            !log_of(&session)
                .iter()
                .any(|line| line.starts_with("progress"))
        );
    }

    // on a board holding every tile but 20, the side to move's seven of A, E,
    // and T among them, a move's reply is listed by draw odds, then by what
    // the opponent's last move (a pass) kept, as a sim draws their rack
    #[test]
    #[inline]
    fn reply_lists_the_best_moves_each_with_its_reply() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let game_config = &session.game_config.clone();
        let alphabet = game_config.alphabet();
        let mut tiles = Vec::new();
        for tile in 0..alphabet.len() {
            for _ in 0..alphabet.freq(tile) {
                tiles.push(if tile == 0 { 0x81 } else { tile });
            }
        }
        // the side to move's rack, the opponent's, and the bag's six
        let off = [
            1u8, 5, 20, 1, 5, 20, 1, 1, 5, 20, 19, 19, 26, 17, 24, 25, 2, 3, 4, 6,
        ];
        for held in off {
            let at = tiles.iter().position(|&t| t == held).unwrap();
            tiles.remove(at);
        }
        let mut state = game_state::GameState::new(game_config);
        state.board_tiles[..tiles.len()].copy_from_slice(&tiles);
        state.players[0].rack = off[..7].to_vec();
        state.players[1].rack = off[7..14].to_vec();
        state.bag.set_from_iter(off[14..].iter().copied());
        session.state = state;
        run(&mut session, "reply 1").unwrap();
        session.moves_shown = vec![ShownMove {
            board_before: session.state.board_tiles.to_vec(),
            play: movegen::Play::Exchange {
                tiles: [][..].into(),
            },
            player: 1 - session.state.turn as usize,
            racks: (session.state.players.iter())
                .map(|player| player.rack.clone())
                .collect(),
            hidden: false,
        }];
        run(&mut session, "reply 1").unwrap();
    }

    #[test]
    #[inline]
    fn a_phony_challenged_off_goes_back_and_a_word_that_stands_costs_the_rule() {
        let mut session = session();
        for line in &GAME[..3] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "rack EEE").unwrap();
        let before = snapshot(&session);
        // TEEE has four letters, and none of the tiny lexicon's words do
        run(&mut session, "play H8 TEEE").unwrap();
        run(&mut session, "challenge").unwrap();
        let after = snapshot(&session);
        assert_eq!(
            (&after.0, &after.1, &after.2),
            (&before.0, &before.1, &before.2)
        );
        assert_eq!(after.3, 0, "the phony's player has had their turn");
        assert!(session.game.as_ref().unwrap().turns[1].withdrawn());
        assert!(
            run(&mut session, "challenge").is_err(),
            "nothing new to challenge"
        );
        // a move that stands: five points a word to its player by default, ten
        // for EA and TE (down from the T of AT)
        run(&mut session, "play 9H EA").unwrap();
        let points = session.state.players[0].score;
        run(&mut session, "challenge").unwrap();
        assert_eq!(
            session.state.players[0].score - points,
            equity::Points::new(10).scaled()
        );
        assert_eq!(session.state.turn, 1);
        // a move is challenged only once: once it stands, there is no second
        // challenge
        let error = run(&mut session, "challenge").unwrap_err().to_string();
        assert_eq!(error, "the last move stood a challenge already");
        // double: the challenger loses the turn
        run(&mut session, "challenges double").unwrap();
        run(&mut session, "rack EAT").unwrap();
        run(&mut session, "play 10H AT").unwrap();
        run(&mut session, "challenge").unwrap();
        assert_eq!(session.state.turn, 1, "player 1 lost the turn");
        // a turn lost, like a pass, has no word to challenge, nor anything to
        // take back
        let error = run(&mut session, "challenge").unwrap_err().to_string();
        assert_eq!(error, "the last move made no word to challenge");
        let error = run(&mut session, "withdraw").unwrap_err().to_string();
        assert_eq!(error, "a pass has nothing to withdraw");
        // the log replays to the same game, and so does its GCG
        let mut second = Session::new(
            true,
            None,
            std::sync::Arc::new(game_config::make_english_game_config()),
            None,
            std::sync::Arc::clone(&session.commands),
        )
        .unwrap();
        second
            .use_kwg("tiny", session.kwg().unwrap().clone())
            .unwrap();
        for line in log_of(&session).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&second), snapshot(&session));
        let text = session.gcg_text().unwrap();
        assert!(text.contains(">p2: EEE H8 .EEE +"), "{text}");
        assert!(text.contains(">p2: EEE -- -"), "{text}");
        assert!(text.contains(" (challenge) +10 "), "{text}");
        let mut third = Session::new(
            true,
            None,
            std::sync::Arc::new(game_config::make_english_game_config()),
            None,
            std::sync::Arc::clone(&session.commands),
        )
        .unwrap();
        third
            .use_kwg("tiny", session.kwg().unwrap().clone())
            .unwrap();
        third.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&third), snapshot(&session));
        assert_eq!(third.gcg_text().unwrap(), text);
        // a file may give one move more than one challenge line (a server bug
        // once gave four): they are read as given, and written back the same
        // way
        let mut fourth = self::session();
        for line in GAME[..3].iter().chain(&["bonus 5"; 4]) {
            run(&mut fourth, line).unwrap();
        }
        let text = fourth.gcg_text().unwrap();
        assert_eq!(text.matches(" (challenge) +5 ").count(), 4, "{text}");
        let mut fifth = self::session();
        fifth.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&fifth), snapshot(&fourth));
        assert_eq!(fifth.gcg_text().unwrap(), text);
    }

    #[test]
    #[inline]
    fn a_phony_said_to_go_out_and_challenged_off_ends_nothing() {
        let mut session = session();
        for line in [
            "player 2 given",
            "new 7",
            "rack TEAT",
            "play 8G TEAT",
            "end",
        ] {
            run(&mut session, line).unwrap();
        }
        assert!(session.final_scores.is_some());
        run(&mut session, "challenge").unwrap();
        assert!(session.final_scores.is_none());
        assert!(!session.game.as_ref().unwrap().turns[0].ended());
    }

    #[test]
    #[inline]
    fn a_triple_challenge_ends_the_game_against_whoever_was_wrong() {
        // AT stands: player 2, who challenged it, loses
        let mut first = session();
        for line in &GAME[..3] {
            run(&mut first, line).unwrap();
        }
        run(&mut first, "challenges triple").unwrap();
        run(&mut first, "challenge").unwrap();
        assert_eq!(first.loser, Some(1));
        assert!(first.final_scores.is_some());
        assert!(run(&mut first, "play 9H EA").is_err(), "the game is over");
        assert!(run(&mut first, "challenge").is_err(), "lost already");
        assert!(run(&mut first, "lost 1").is_err(), "lost already");
        // its GCG: a loss counts no rack, and GCG has no line for the loss, so
        // it comes back not over, with the same board and scores
        let loads_back = |text: &str, first: &Session| {
            let mut second = session();
            second.load_moves(&mut gcg_moves(text).unwrap()).unwrap();
            assert_eq!(second.loser, None);
            assert!(second.final_scores.is_none());
            let (board, players, ..) = snapshot(&second);
            let scores = players.iter().map(|p| p.0).collect::<Vec<_>>();
            let (first_board, first_players, ..) = snapshot(first);
            assert_eq!(board, first_board);
            assert_eq!(
                scores,
                first_players.iter().map(|p| p.0).collect::<Vec<_>>()
            );
        };
        let text = first.gcg_text().unwrap();
        assert!(text.ends_with(">p1: AETAETE 8G AT +4 4\n"), "{text}");
        loads_back(&text, &first);
        // a rack typed after the loss is kept, and counts nothing
        let scores = first.final_scores.clone();
        run(&mut first, "rack 2 EA").unwrap();
        assert_eq!(first.final_scores, scores);
        // TEEE does not stand: it is taken back, and its player, player 2,
        // loses
        let mut second = session();
        for line in &GAME[..3] {
            run(&mut second, line).unwrap();
        }
        for line in ["challenges triple", "rack EEE", "play H8 TEEE", "challenge"] {
            run(&mut second, line).unwrap();
        }
        assert_eq!(second.loser, Some(1));
        assert!(second.game.as_ref().unwrap().turns[1].withdrawn());
        let text = second.gcg_text().unwrap();
        assert!(text.ends_with(">p2: EEE -- -4 0\n"), "{text}");
        loads_back(&text, &second);
        let mut third = session();
        for line in log_of(&second).clone() {
            replay(&mut third, &line).unwrap();
        }
        assert_eq!(third.loser, Some(1));
        assert_eq!(snapshot(&third), snapshot(&second));
        // taking the challenged move back takes the end back with it
        run(&mut second, "back").unwrap();
        assert_eq!(second.loser, None);
        assert!(second.final_scores.is_none());
        // by hand, the same loss
        run(&mut second, "forward").unwrap();
        assert!(run(&mut second, "lost 3").is_err());
        let mut fourth = session();
        for line in &GAME[..3] {
            run(&mut fourth, line).unwrap();
        }
        run(&mut fourth, "lost 2").unwrap();
        assert_eq!(fourth.loser, Some(1));
        assert_eq!(fourth.final_scores, first.final_scores);
    }

    #[test]
    #[inline]
    fn undo_takes_back_the_last_thing_done_to_the_move_shown() {
        let at = |s: &Session| s.game.as_ref().map(|game| (game.at, game.turns.len()));
        let rack_given = |s: &Session| s.game.as_ref().is_some_and(|game| game.rack.is_some());
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        // goto N shows the game after move N; goto 0 shows its start
        run(&mut first, "goto 1").unwrap();
        assert_eq!(at(&first), Some((1, 3)));
        assert!(run(&mut first, "goto 4").is_err());
        run(&mut first, "goto 3").unwrap();
        // at the end, undo takes back, in turn: the end declared, the bonus,
        // then TEA (given no rack, so its turn goes), then EA (its rack given
        // again), then that rack
        let before = first.state.players[0].score;
        run(&mut first, "bonus 5").unwrap();
        run(&mut first, "end").unwrap();
        assert!(first.final_scores.is_some());
        run(&mut first, "undo").unwrap();
        assert!(first.final_scores.is_none());
        run(&mut first, "undo").unwrap();
        assert_eq!(first.state.players[0].score, before);
        assert_eq!(at(&first), Some((3, 3)));
        run(&mut first, "undo").unwrap();
        assert_eq!(at(&first), Some((2, 2)));
        assert!(!rack_given(&first));
        run(&mut first, "undo").unwrap();
        assert_eq!(at(&first), Some((1, 1)));
        assert!(rack_given(&first));
        run(&mut first, "undo").unwrap();
        assert!(!rack_given(&first));
        for _ in 0..2 {
            run(&mut first, "undo").unwrap();
        }
        assert_eq!(at(&first), Some((0, 0)));
        // at the start, undo takes back the racks set there, then has nothing
        // left
        run(&mut first, "rack 2 EEE").unwrap();
        assert_eq!(first.game.as_ref().unwrap().start.len(), 1);
        run(&mut first, "undo").unwrap();
        assert!(first.game.as_ref().unwrap().start.is_empty());
        assert!(run(&mut first, "undo").is_err());
        // undoing the taking back of a phony makes it stand again, and brings
        // back what the taking back undid with it, a rack set after it
        let mut second = session();
        for line in &GAME[..3] {
            run(&mut second, line).unwrap();
        }
        for line in ["rack EEE", "play H8 TEEE", "rack 2 EE", "challenge"] {
            run(&mut second, line).unwrap();
        }
        assert!(second.game.as_ref().unwrap().turns[1].withdrawn());
        assert_eq!(second.state.players[1].rack, [5, 5, 5]);
        run(&mut second, "undo").unwrap();
        assert!(!second.game.as_ref().unwrap().turns[1].withdrawn());
        assert_eq!(second.state.players[1].rack, [5, 5]);
        // away from the end, the moves after the one shown are kept as a line
        let mut third = session();
        for line in GAME {
            run(&mut third, line).unwrap();
        }
        run(&mut third, "goto 2").unwrap();
        run(&mut third, "undo").unwrap();
        assert_eq!(at(&third), Some((1, 1)));
        run(&mut third, "line 1").unwrap();
        assert_eq!(at(&third), Some((1, 3)));
        // a bot to move after an undo waits
        let mut fourth = session();
        for line in ["player 2 bot", "new 7", "rack AETAETE", "play 8G AT"] {
            run(&mut fourth, line).unwrap();
        }
        assert_eq!(at(&fourth), Some((2, 2)));
        run(&mut fourth, "undo").unwrap();
        assert_eq!(at(&fourth), Some((1, 1)));
        // the log replays to the same game
        let mut fifth = session();
        for line in log_of(&second).clone() {
            replay(&mut fifth, &line).unwrap();
        }
        assert_eq!(snapshot(&fifth), snapshot(&second));
    }

    #[test]
    #[inline]
    fn a_what_if_keeps_the_line_it_cut_to_go_back_to() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        let end = snapshot(&first);
        run(&mut first, "back 2").unwrap();
        run(&mut first, "rack EAT").unwrap();
        run(&mut first, "play 9G EAT").unwrap();
        let what_if = snapshot(&first);
        assert_eq!(first.game.as_ref().unwrap().lines.len(), 1);
        // the line that was cut, back in place, shown where it branched
        run(&mut first, "line 1").unwrap();
        assert_eq!(first.game.as_ref().unwrap().at, 1);
        run(&mut first, "forward 2").unwrap();
        assert_eq!(snapshot(&first), end);
        // and the what-if, kept in its place
        run(&mut first, "line 1").unwrap();
        run(&mut first, "forward").unwrap();
        assert_eq!(snapshot(&first), what_if);
        assert!(run(&mut first, "line 2").is_err());
        // the log replays to the same game, lines and all
        let mut second = session();
        for line in log_of(&first).clone() {
            replay(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&second), what_if);
        assert_eq!(second.game.as_ref().unwrap().lines.len(), 1);
    }

    #[test]
    #[inline]
    fn a_line_comes_back_whole_after_a_what_if_before_it() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        let end = snapshot(&first);
        // a what-if for the third move (AT under EA), then one for the second
        // (EAT, with the A under the T), which takes away the second move the
        // first line followed
        for line in [
            "back",
            "rack EAT",
            "play 10H AT",
            "back 2",
            "rack EAT",
            "play 9G EAT",
        ] {
            run(&mut first, line).unwrap();
        }
        assert_eq!(first.game.as_ref().unwrap().lines.len(), 2);
        // the game as first played, whole, shown where it parts from this one
        run(&mut first, "line 1").unwrap();
        assert_eq!(first.game.as_ref().unwrap().at, 1);
        run(&mut first, "forward 2").unwrap();
        assert_eq!(snapshot(&first), end);
    }

    #[test]
    #[inline]
    fn a_line_keeps_the_racks_set_before_its_first_move() {
        let mut first = session();
        for line in GAME {
            run(&mut first, line).unwrap();
        }
        let end = snapshot(&first);
        // back at the start, setting a rack for player 2 makes a what-if from
        // there
        run(&mut first, "back 3").unwrap();
        run(&mut first, "rack 2 EAT").unwrap();
        let what_if = snapshot(&first);
        assert_eq!(first.game.as_ref().unwrap().lines.len(), 1);
        // the game as played, without that rack, and back again
        run(&mut first, "line 1").unwrap();
        assert!(first.game.as_ref().unwrap().start.is_empty());
        run(&mut first, "forward 3").unwrap();
        assert_eq!(snapshot(&first), end);
        run(&mut first, "line 1").unwrap();
        assert_eq!(snapshot(&first), what_if);
        assert_eq!(first.game.as_ref().unwrap().lines.len(), 1);
    }

    #[test]
    #[inline]
    fn a_word_not_in_the_lexicon_is_played_until_challenged() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        run(&mut session, "rack AETAETE").unwrap();
        assert!(run(&mut session, "play 8G AT").is_ok());
        run(&mut session, "rack EEE").unwrap();
        // placed rightly, but TEEE has four letters, and the tiny lexicon's
        // words have two or three: noted, and played, standing until a
        // challenge takes it back
        run(&mut session, "play H8 TEEE").unwrap();
        let game = session.game.as_ref().unwrap();
        assert_eq!(game.turns.len(), 2);
        assert!(!game.turns[1].withdrawn());
        run(&mut session, "challenge").unwrap();
        assert!(session.game.as_ref().unwrap().turns[1].withdrawn());
    }

    #[test]
    #[inline]
    fn the_list_names_the_words_a_move_formed_that_the_lexicon_lacks() {
        // EEEE down from J7 is no word of the tiny lexicon, and its E on row 8
        // makes ATE into ATEE: the list names both under the move, as play
        // notes them, whether the move stood or was taken back
        let mut session = session();
        for line in [
            "new 7",
            "rack AETAETE",
            "play 8G ATE",
            "rack EEEE",
            "play J7 EEEE",
        ] {
            run(&mut session, line).unwrap();
        }
        let listed = |session: &mut Session| {
            let mut out = Vec::new();
            session.move_rows(&mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        let stood = listed(&mut session);
        run(&mut session, "challenge").unwrap();
        let taken_back = listed(&mut session);
        for text in [&stood, &taken_back] {
            let lines = text.lines().collect::<Vec<_>>();
            assert_eq!(lines.len(), 3, "{text}");
            assert!(lines[1].contains(" J7 EEEE "), "{text}");
            assert!(lines[1].contains(", also ATEE"), "{text}");
            assert_eq!(lines[2], "    not in the lexicon: EEEE, ATEE", "{text}");
        }
        assert!(taken_back.contains(", withdrawn"), "{taken_back}");
    }

    #[test]
    #[inline]
    fn the_list_gives_every_word_a_play_formed_after_its_own() {
        // AT forms nothing else; EA under it makes TE down; TEA down through
        // the T and the E adds only an A, which forms nothing else
        let mut session = session();
        for line in GAME {
            run(&mut session, line).unwrap();
        }
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 3, "{text}");
        assert!(!lines[0].contains("also"), "{text}");
        assert!(lines[1].contains(" 9H EA "), "{text}");
        assert!(lines[1].ends_with(", also TE"), "{text}");
        assert!(!lines[2].contains("also"), "{text}");
    }

    #[test]
    #[inline]
    fn the_list_pads_each_column_to_its_widest_entry() {
        // the moves' rows line up, their scores right-aligned: the columns
        // after each start at one place in every row
        let mut session = session();
        for line in GAME.iter().chain(&["play pass"; 5]) {
            run(&mut session, line).unwrap();
        }
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 8, "{text}");
        assert!(lines[0].starts_with(" 1. p1 "), "{text}");
        let at = |line: &str, what: &str| line[..line.find(what).unwrap()].chars().count();
        let total = at(lines[0], "(total");
        assert!(
            lines.iter().all(|line| at(line, "(total") == total),
            "{text}"
        );
        assert_eq!(at(lines[1], "9H"), at(lines[7], "Pass"), "{text}");
        // each score ends just before its total
        let scored =
            |line: &&str| line[..line.find(" (total").unwrap()].ends_with(char::is_numeric);
        assert!(lines.iter().all(scored), "{text}");
        // the player column gives each player's nickname, padded to the
        // longest
        run(&mut session, "nick 2 bob").unwrap();
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        assert!(lines[0].starts_with(" 1. p1  "), "{text}");
        assert!(lines[1].starts_with(" 2. bob "), "{text}");
        assert_eq!(at(lines[0], "(total"), at(lines[1], "(total"), "{text}");
        // a rack of a tile written as several characters (Catalan's L, middle
        // dot, L) counts each one: the column after it lines up
        run(&mut session, "preset catalan").unwrap();
        for line in ["new 7", "rack L\u{b7}LAAEEI", "play pass", "play pass"] {
            run(&mut session, line).unwrap();
        }
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        assert!(lines[0].contains(" L\u{b7}LAAEEI "), "{text}");
        assert_eq!(at(lines[0], "Pass"), at(lines[1], "Pass"), "{text}");
        assert_eq!(printed_width("L\u{b7}LAAEEI"), 8);
        let widths = column_widths([
            [printed_width("L\u{b7}L"), shown_width(1)],
            [printed_width("AB"), shown_width(10)],
        ]);
        assert_eq!(widths, [3, 2]);
    }

    // the move list of a session as list --sheet prints it, at a terminal of
    // these columns
    fn sheet(session: &mut Session, columns: usize) -> String {
        let mut out = Vec::new();
        session.move_sheet(&mut out, columns).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    #[inline]
    fn list_sheet_gives_a_column_a_player_and_a_row_a_turn() {
        // three moves and a pass: two turns, under each the rows that are not
        // a move (the words its moves formed, a penalty, a note)
        let mut session = session();
        for line in GAME
            .iter()
            .chain(&["play pass", "penalty 1 5", "note well"])
        {
            run(&mut session, line).unwrap();
        }
        let text = sheet(&mut session, 0);
        let lines = text.lines().collect::<Vec<_>>();
        // each player's name over their racks, past the mark
        assert!(lines[0].starts_with("    p1 "), "{text}");
        assert!(lines[0].ends_with(" |  p2"), "{text}");
        assert!(lines[1].starts_with("1.  "), "{text}");
        assert!(lines[1].contains(" 8G AT "), "{text}");
        assert!(lines[1].contains(" | "), "{text}");
        // player 2's coordinates padded to the widest, Pass
        assert!(lines[1].contains(" 9H   EA "), "{text}");
        assert_eq!(lines[2], "   p2: also TE", "{text}");
        assert!(lines[3].starts_with("2.  "), "{text}");
        assert!(lines[3].contains(" H8 (TE)A "), "{text}");
        assert!(lines[3].contains(" Pass "), "{text}");
        assert!(lines[4].starts_with("   penalty: p1 -5 (total "), "{text}");
        assert_eq!(lines[5], "   note: well", "{text}");
        assert_eq!(lines.len(), 6, "{text}");
        // the bars line up
        let bar = |line: &str| line.find(" | ").unwrap();
        assert_eq!(bar(lines[0]), bar(lines[1]), "{text}");
        assert_eq!(bar(lines[1]), bar(lines[3]), "{text}");
        // as wide as the terminal it fits; narrower, it is the moves list
        let wide = lines.iter().map(|line| printed_width(line)).max().unwrap();
        assert_eq!(sheet(&mut session, wide), text);
        assert_eq!(sheet(&mut session, wide - 1), listed(&mut session));
        // list takes --sheet, and l -s too
        run(&mut session, "list --sheet").unwrap();
        run(&mut session, "l -s").unwrap();
        // each player is headed by this game's nickname, not by a default one
        // set since
        run_split(&mut session, r#"nick 1 "Ann Example" --nick ann"#).unwrap();
        run(&mut session, "nick --default 2 oppo").unwrap();
        let text = sheet(&mut session, 0);
        let head = text.lines().next().unwrap();
        assert!(head.starts_with("    ann "), "{text}");
        assert!(head.ends_with(" |  p2"), "{text}");
    }

    #[test]
    #[inline]
    fn list_sheet_gives_a_phony_taken_back_and_the_end_under_its_turn() {
        let mut session = session();
        for line in [
            "new 7",
            "rack AETAETE",
            "play 8G ATE",
            "rack EEEE",
            "play J7 EEEE",
        ] {
            run(&mut session, line).unwrap();
        }
        run(&mut session, "challenge").unwrap();
        let text = sheet(&mut session, 0);
        let said = "p2: also ATEE; withdrawn, scored 10; not in the lexicon: EEEE, ATEE";
        assert_eq!(
            text.lines().nth(2),
            Some(&format!("   {said}")[..]),
            "{text}"
        );
        // a named player's rows under the turn are named as their column is
        run(&mut session, "nick 2 bob").unwrap();
        let text = sheet(&mut session, 0);
        let said = said.replacen("p2", "bob", 1);
        assert_eq!(
            text.lines().nth(2),
            Some(&format!("   {said}")[..]),
            "{text}"
        );
        // a turn player 2 has not played yet ends at player 1's move (TEA for
        // 3, 7 in all)
        let mut session = self::session();
        for line in GAME {
            run(&mut session, line).unwrap();
        }
        let text = sheet(&mut session, 0);
        let turn = text.lines().find(|line| line.starts_with("2. "));
        assert!(turn.unwrap().ends_with(" 3 7"), "{text}");
        // six passes end the game, each rack left counting, then 10 points of
        // time off player 1: the end rows close the sheet, under the last turn
        let mut session = small_endgame_loaded();
        for _ in 0..6 {
            run(&mut session, "play pass").unwrap();
        }
        run(&mut session, "time 1 10").unwrap();
        let text = sheet(&mut session, 0);
        let lines = text.lines().collect::<Vec<_>>();
        assert!(lines[3].starts_with("3.  "), "{text}");
        assert!(lines[4].starts_with("   end: p1 ("), "{text}");
        assert!(lines[5].starts_with("   end: p2 ("), "{text}");
        let time = format!("   time: p1 -10 (total {})", final_of(&session, 0));
        assert_eq!(lines[6..], [time], "{text}");
    }

    // the move list of a session, as list prints it
    fn listed(session: &mut Session) -> String {
        let mut out = Vec::new();
        session.move_rows(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    // the final score of a player, as the board prints it
    fn final_of(session: &Session, player: usize) -> String {
        let final_scores = session.final_scores.as_ref().unwrap();
        equity::Equity::new(final_scores[player])
            .descaled()
            .to_string()
    }

    // the small endgame's position loaded whole: player 1 to move holding A,
    // T, and E, player 2 an A, the bag empty
    fn small_endgame_loaded() -> Session {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        small_endgame(&mut session, (0, 0));
        let line = session.cgp_text().unwrap();
        run(&mut session, &format!("cgp load {line}")).unwrap();
        session
    }

    #[test]
    #[inline]
    fn the_list_ends_a_game_gone_out_with_the_rack_it_gained() {
        // player 1 goes out with ATE (its A under the A on row 13 making AA),
        // gaining twice player 2's A: the last row says so, with the final
        // score (the player a person, not given, for its rack to count as
        // dealt)
        let mut session = small_endgame_loaded();
        run(&mut session, "player 1 human").unwrap();
        run(&mut session, "play 14A ATE").unwrap();
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 2, "{text}");
        let total = final_of(&session, 0);
        assert_eq!(lines[1], format!("    end: p1 (A) +2 (total {total})"));
        // GCG writes the same rack and points
        let gcg = session.gcg_text().unwrap();
        assert!(gcg.contains(&format!(">p1: (A) +2 {total}\n")), "{gcg}");
    }

    #[test]
    #[inline]
    fn the_list_ends_a_game_of_passes_with_each_rack_lost_and_time() {
        // six passes end the game, each rack left counting against its player,
        // then 10 points of time off player 1: the last totals are the final
        // scores
        let mut session = small_endgame_loaded();
        for _ in 0..6 {
            run(&mut session, "play pass").unwrap();
        }
        run(&mut session, "time 1 10").unwrap();
        let text = listed(&mut session);
        let lines = text.lines().collect::<Vec<_>>();
        let alphabet = &session.game_config.alphabet().clone();
        let rack = |player: usize| {
            alphabet
                .fmt_rack(&session.state.players[player].rack)
                .to_string()
        };
        let before = session.final_scores.as_ref().unwrap()[0] + 10 * equity::SCALE;
        let before = equity::Equity::new(before).descaled();
        assert_eq!(
            lines[6..],
            [
                format!("    end: p1 ({}) -3 (total {before})", rack(0)),
                format!(
                    "    end: p2 ({}) -1 (total {})",
                    rack(1),
                    final_of(&session, 1)
                ),
                format!("    time: p1 -10 (total {})", final_of(&session, 0)),
            ],
            "{text}"
        );
        // GCG writes the same racks, points, and time
        let gcg = session.gcg_text().unwrap();
        assert!(
            gcg.contains(&format!(" ({}) -3 {before}\n", rack(0))),
            "{gcg}"
        );
        assert!(
            gcg.contains(&format!(" (time) -10 {}\n", final_of(&session, 0))),
            "{gcg}"
        );
    }

    #[test]
    #[inline]
    fn the_list_gives_time_in_a_game_not_over_off_the_score_so_far() {
        let mut session = session();
        for line in ["new 7", "play pass", "time 2 4"] {
            run(&mut session, line).unwrap();
        }
        let text = listed(&mut session);
        let score = session.state.players[1].score.descaled().raw() - 4;
        assert!(
            text.ends_with(&format!("\n    time: p2 -4 (total {score})\n")),
            "{text}"
        );
    }

    #[test]
    #[inline]
    fn a_rack_once_known_has_its_best_moves_listed() {
        // with both players given, no rack is known until one is typed in;
        // then its moves are listed, kibitz N's count of them, but none while
        // kibitz is off, as at first; the setting outlasts new, and the log
        // keeps it for save
        let mut session = session();
        for line in ["player 1 given", "player 2 given", "new 7"] {
            run(&mut session, line).unwrap();
        }
        assert!(session.listed.is_none());
        run(&mut session, "r AETAETE").unwrap();
        assert!(session.listed.is_none());
        run(&mut session, "kz 3").unwrap();
        assert!(session.listed_here());
        assert_eq!(session.move_generator.plays.len(), 3);
        run(&mut session, "kibitz off").unwrap();
        run(&mut session, "new 7").unwrap();
        assert_eq!(session.kibitz, None);
        run(&mut session, "r AETAETE").unwrap();
        assert!(session.listed.is_none());
        assert!(run(&mut session, "kibitz on").is_err());
        run(&mut session, "kz 3").unwrap();
        assert!(session.listed_here());
        assert_eq!(session.move_generator.plays.len(), 3);
        let log = log_of(&session);
        assert_eq!(
            log,
            [
                "player 1 given",
                "player 2 given",
                "new 7",
                "rack AETAETE",
                "kibitz 3",
                "kibitz off",
                "new 7",
                "rack AETAETE",
                "kibitz 3",
            ]
        );
        let mut second = self::session();
        for line in &log {
            run(&mut second, line).unwrap();
        }
        assert_eq!(second.kibitz, Some(3));
    }

    // a move's word typed: a tile after / or ? a blank, an all small word no
    // blanks, a word with a capital its small letters blanks; an exchange's
    // tiles in either case, a blank / or ?; a coordinate in either case
    #[test]
    fn a_move_is_typed_in_either_case() {
        let mut session = session();
        for line in ["player 1 given", "player 2 given", "new 7", "r AT??BCE"] {
            run(&mut session, line).unwrap();
        }
        for (typed, read) in [
            ("at", "AT"),
            ("AT", "AT"),
            ("aT", "aT"),
            ("?at", "aT"),
            ("/a/t", "at"),
            ("?a?t", "at"),
            ("a?t", "At"),
            ("?A", "a"),
            ("(A)t", "(A)t"),
            ("a?", "A?"),
        ] {
            assert_eq!(session.readers.typed_word(typed), read, "{typed}");
        }
        let words = |line: &str| line.split(' ').map(String::from).collect::<Vec<_>>();
        let play = |session: &mut Session, line: &str| session.read_play(&words(line)).unwrap();
        let at = play(&mut session, "8G AT");
        assert!(same_move(&play(&mut session, "8g at"), &at));
        assert!(same_move(
            &play(&mut session, "h7 at"),
            &play(&mut session, "H7 AT")
        ));
        let blank_a = play(&mut session, "8G aT");
        assert!(same_move(&play(&mut session, "8g /at"), &blank_a));
        assert!(same_move(&play(&mut session, "8G ?aT"), &blank_a));
        assert!(!same_move(&blank_a, &at));
        let exchanged = play(&mut session, "exch ?A");
        assert!(same_move(&play(&mut session, "exch /a"), &exchanged));
        assert!(same_move(
            &play(&mut session, "exch abc"),
            &play(&mut session, "exch ABC")
        ));
    }

    // every move a list holds, written as play takes it and read back, is the
    // same move: blanks anywhere, words of blanks only, exchanges with blanks,
    // and tiles played through
    #[test]
    fn every_move_written_reads_back_as_itself() {
        let mut session = session();
        for line in [
            "player 1 given",
            "player 2 given",
            "new 7",
            "r AETAETE",
            "p 8G AT",
            "r ??AET",
            "k 1000000",
        ] {
            run(&mut session, line).unwrap();
        }
        let listed = session.listed_moves.clone();
        let texts = (listed.iter())
            .map(|(play, _)| session.play_text(play).unwrap())
            .collect::<Vec<_>>();
        let has = |what: &dyn Fn(&str) -> bool| texts.iter().any(|text| what(text));
        assert!(
            has(&|text| !text.starts_with("exch") && text.contains('?')),
            "{texts:?}"
        );
        assert!(
            has(&|text| text.starts_with("exch") && text.contains('?')),
            "{texts:?}"
        );
        assert!(
            has(&|text| text.contains('(') || text.contains('.')),
            "{texts:?}"
        );
        for ((play, _), text) in listed.iter().zip(&texts) {
            let words = text.split(' ').map(String::from).collect::<Vec<_>>();
            assert!(
                same_move(&session.read_play(&words).unwrap(), play),
                "{text}"
            );
        }
    }

    #[test]
    #[inline]
    fn a_move_of_the_last_list_is_named_by_its_number_in_sim_and_endgame() {
        // sim add 2 adds the second move listed; endgame --only 1, 2 searches
        // the first two; a number past the list is refused
        let mut session = session();
        for line in [
            "kz 10",
            "player 1 given",
            "player 2 given",
            "new 7",
            "r AETAETE",
        ] {
            run(&mut session, line).unwrap();
        }
        let (second, _) = session.listed_moves[1].clone();
        let text = session.play_text(&second).unwrap();
        run(&mut session, "sim add 2").unwrap();
        assert!(sim_index_of(&mut session, &text) < candidates_of(&mut session).len());
        let (first, _) = session.listed_moves[0].clone();
        run(&mut session, "endgame --only 1, 2").unwrap();
        let steer = &session.kept_endgame.as_ref().unwrap().steer;
        assert!(
            steer
                .only
                .as_ref()
                .is_some_and(|only| only[..] == [first, second])
        );
        assert!(run(&mut session, "sim add 11").is_err());
    }

    #[test]
    #[inline]
    fn a_move_of_the_last_list_is_played_by_its_number() {
        // the rack typed in for a player given, play 2 plays the second move
        // listed, logged as the play it is; no such number, or a list of
        // another position, plays nothing
        let mut session = session();
        for line in [
            "kz 10",
            "player 1 given",
            "player 2 given",
            "new 7",
            "r AETAETE",
        ] {
            run(&mut session, line).unwrap();
        }
        let (second, _) = session.listed_moves[1].clone();
        let text = session.play_text(&second).unwrap();
        for bad in ["p 0", "p 11"] {
            assert!(run(&mut session, bad).is_err(), "{bad}");
        }
        run(&mut session, "p 2").unwrap();
        let game = session.game.as_ref().unwrap();
        assert_eq!(game.turns.len(), 1);
        assert!(game.turns[0].play == second);
        assert_eq!(log_of(&session)[5..], [format!("play {text}")]);
        assert!(run(&mut session, "p 1").is_err());
        // a sim's candidate: played as typed, then taken back if it was, or
        // given its bonus
        let chosen = |candidate: &str| {
            let mut session = self::session();
            for line in &GAME[..2] {
                run(&mut session, line).unwrap();
            }
            run(&mut session, &format!("sim add {candidate}")).unwrap();
            let all = candidates_of(&mut session).len();
            run(&mut session, &format!("sim show {all}")).unwrap();
            let held = sim_add(&mut session.commands.lock().unwrap(), candidate);
            let held = (session.read_sim_play(&held.play, held.bonus, held.withdraw)).unwrap();
            let mut listed = session.listed_moves.iter();
            let at = listed.position(|listed| *listed == held).unwrap();
            run(&mut session, &format!("p {}", at + 1)).unwrap();
            log_of(&session)[2..].to_vec()
        };
        assert_eq!(chosen("8G TEAT --withdraw"), ["play 8G TEAT", "withdraw"]);
        assert_eq!(chosen("8G TEAT --bonus 5"), ["play 8G TEAT", "bonus 5"]);
    }

    #[test]
    #[inline]
    fn a_move_from_a_rack_known_is_ranked_by_its_equity_as_played() {
        // the rack typed in for a player given: a move ranks one after the
        // moves the generator makes that beat it by equity (each the equity as
        // played gives it), whatever it is: the best's mirror, which the
        // generator leaves out, as the best; a phony as its equity puts it. It
        // names the best, and of how many moves only where the generator gave
        // every one; a move from a rack not known is not ranked
        let mut session = session();
        for line in [
            "kz 10",
            "player 1 given",
            "player 2 given",
            "new 7",
            "r AETAETE",
        ] {
            run(&mut session, line).unwrap();
        }
        let vocab = movegen::Vocab::bare(session.kwg().unwrap());
        let board_snapshot = &movegen::BoardSnapshot::new(
            &session.state.board_tiles,
            &session.game_config,
            &vocab,
            &session.klv,
        );
        session
            .move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot,
                rack: &session.state.current_player().rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: session.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })
            .unwrap();
        let every = session.move_generator.plays.clone();
        for valued in &every {
            let score = match &valued.play {
                movegen::Play::Place { score, .. } => score.raw(),
                movegen::Play::Exchange { .. } => 0,
            };
            let equity = session.play_scorer.compute_equity(
                board_snapshot,
                &session.state,
                &valued.play,
                move_filter::LEAVE_SCALE_DENOM,
                score,
            );
            assert_eq!(equity.unwrap(), valued.equity.raw());
        }
        // the best written with its leave: the letters of AETAETE its word
        // does not place, worth nothing with no leave values
        let mut leave = "AETAETE".to_string();
        if let movegen::Play::Place { word, .. } = &every[0].play {
            for &tile in word.iter().filter(|&&tile| tile != 0) {
                let letter = session.game_config.alphabet().of_rack(tile).unwrap();
                leave.remove(leave.find(letter).unwrap());
            }
        }
        if leave.is_empty() {
            leave.push('-');
        }
        let best = format!(
            "{} {leave} +0.000",
            every[0].play.fmt(board_snapshot).unwrap()
        );
        let mut standing = |play: &movegen::Play| session.standing(play).unwrap().unwrap();
        assert_eq!(standing(&every[0].play), "rank 1 by equity, the best");
        let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            score,
        } = &every[0].play
        else {
            panic!("the best opening places tiles");
        };
        let mirror = movegen::Play::Place {
            down: !down,
            lane: *lane,
            idx: *idx,
            word: word.clone(),
            score: *score,
        };
        assert!(!every.iter().any(|valued| valued.play == mirror));
        assert_eq!(standing(&mirror), "rank 1 by equity, the best");
        let at = (10..every.len())
            .find(|&at| every[at].equity < every[at - 1].equity)
            .unwrap();
        let gap = every[0].equity.as_f64() - every[at].equity.as_f64();
        assert_eq!(
            standing(&every[at].play),
            format!("rank {} by equity, {gap:.3} below the best, {best}", at + 1)
        );
        let mut worse = mirror.clone();
        if let movegen::Play::Place { score, .. } = &mut worse {
            *score = equity::Points::new(-100).scaled();
        }
        let of = format!("rank {} of {} by equity, ", every.len() + 1, every.len());
        assert!(standing(&worse).starts_with(&of));
        let phony = session
            .read_play(&["8G".to_string(), "TEAT".to_string()])
            .unwrap();
        assert!(
            session
                .standing(&phony)
                .unwrap()
                .unwrap()
                .starts_with("rank ")
        );
        let typed = session.play_text(&every[at].play).unwrap();
        run(&mut session, &format!("p {typed}")).unwrap();
        assert!(!session.rack_known());
        // with the bag empty too, each move's equity as played is the
        // generator's: the best ranks first
        let mut endgame = self::session();
        run(&mut endgame, "new 7").unwrap();
        small_endgame(&mut endgame, (0, 0));
        let vocab = movegen::Vocab::bare(endgame.kwg().unwrap());
        let board_snapshot = &movegen::BoardSnapshot::new(
            &endgame.state.board_tiles,
            &endgame.game_config,
            &vocab,
            &endgame.klv,
        );
        endgame
            .move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot,
                rack: &endgame.state.current_player().rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: endgame.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })
            .unwrap();
        let every = endgame.move_generator.plays.clone();
        for valued in &every {
            let score = match &valued.play {
                movegen::Play::Place { score, .. } => score.raw(),
                movegen::Play::Exchange { .. } => 0,
            };
            let equity = endgame.play_scorer.compute_equity(
                board_snapshot,
                &endgame.state,
                &valued.play,
                move_filter::LEAVE_SCALE_DENOM,
                score,
            );
            assert_eq!(equity.unwrap(), valued.equity.raw());
        }
        let ranked = endgame.standing(&every[0].play).unwrap().unwrap();
        assert!(ranked.starts_with("rank 1 "), "{ranked}");
    }

    #[test]
    #[inline]
    fn plus_n_gives_the_last_move_n_points_more() {
        // a typed game: a rack typed in and its list, play 2, the next rack
        // and a move off its list, ranked, then +5 twice: 10 more points to
        // that move, logged as bonus 5 twice
        let mut session = session();
        for line in [
            "kz 10",
            "player 1 given",
            "player 2 given",
            "new 7",
            "r AETAETE",
        ] {
            run(&mut session, line).unwrap();
        }
        assert_eq!(session.listed_moves.len(), 10);
        let (second, _) = session.listed_moves[1].clone();
        let second_text = session.play_text(&second).unwrap();
        run(&mut session, "p 2").unwrap();
        run(&mut session, "r TEATEAT").unwrap();
        assert_eq!(session.listed_moves.len(), 10);
        // every move the generator makes, for a move well off the list
        let vocab = movegen::Vocab::bare(session.kwg().unwrap());
        session
            .move_generator
            .gen_moves_unfiltered(&movegen::GenMovesParams {
                board_snapshot: &movegen::BoardSnapshot::new(
                    &session.state.board_tiles,
                    &session.game_config,
                    &vocab,
                    &session.klv,
                ),
                rack: &session.state.current_player().rack,
                max_gen: usize::MAX,
                num_exchanges_by_this_player: session.state.current_player().num_exchanges,
                pass_policy: movegen::PassPolicy::AsACandidate,
                dynamic_leaves: None,
            })
            .unwrap();
        let every = session.move_generator.plays.clone();
        let at = (10..every.len())
            .find(|&at| every[at].equity < every[at - 1].equity)
            .unwrap();
        let off = every[at].play.clone();
        let off_text = session.play_text(&off).unwrap();
        let ranked = session.standing(&off).unwrap().unwrap();
        assert!(ranked.starts_with(&format!("rank {} by equity, ", at + 1)));
        run(&mut session, &format!("p {off_text}")).unwrap();
        for _ in 0..2 {
            run(&mut session, "+5").unwrap();
        }
        let game = session.game.as_ref().unwrap();
        assert!(game.turns[0].play == second && game.turns[1].play == off);
        assert_eq!(game.turns[1].bonus(), Some(10));
        assert_eq!(
            log_of(&session)[5..],
            [
                format!("play {second_text}"),
                "rack TEATEAT".to_string(),
                format!("play {off_text}"),
                "bonus 5".to_string(),
                "bonus 5".to_string(),
            ]
        );
    }

    #[test]
    #[inline]
    fn a_rack_may_hold_more_tiles_than_a_full_rack_or_fewer() {
        let mut first = session();
        run(&mut first, "new 7").unwrap();
        // playing all eight tiles of an overdrawn rack earns a full rack's
        // bonus: across row 8 from D, with D8 doubling an A and the star
        // doubling the word, 18 plus 50
        let play = movegen::Play::Place {
            down: false,
            lane: 7,
            idx: 3,
            word: [1, 5, 20, 1, 5, 20, 5, 1][..].into(),
            score: equity::Equity::ZERO,
        };
        let score = first.play_scorer.compute_score(
            &movegen::BoardSnapshot::new(
                &first.state.board_tiles,
                &first.game_config,
                &movegen::Vocab::bare(first.kwg().unwrap()),
                &first.klv,
            ),
            &play,
        );
        assert_eq!(score, equity::Points::new(68).scaled().raw());
        // overdrawn: ten tiles; playing two leaves eight, and nothing is drawn
        run(&mut first, "rack AETAETEATE").unwrap();
        assert_eq!(first.state.players[0].rack.len(), 10);
        run(&mut first, "play 8G AT").unwrap();
        assert_eq!(first.state.players[0].rack.len(), 8);
        // underdrawn: two tiles
        run(&mut first, "rack EA").unwrap();
        assert_eq!(first.state.players[1].rack.len(), 2);
        run(&mut first, "play 9H EA").unwrap();
        let mut second = session();
        for line in log_of(&first).clone() {
            run(&mut second, &line).unwrap();
        }
        assert_eq!(snapshot(&second), snapshot(&first));
        // and in GCG, there and back
        let text = first.gcg_text().unwrap();
        assert!(text.contains(">p1: AETAETEATE 8G AT +4 4\n"), "{text}");
        assert!(text.contains(">p2: EA 9H EA +"), "{text}");
        let mut third = session();
        third.load_moves(&mut gcg_moves(&text).unwrap()).unwrap();
        assert_eq!(snapshot(&third), snapshot(&first));
    }

    // the board marks the last play of tiles before the position shown: a pass
    // and an exchange since leave it marked, a phony taken back marks the play
    // before it, and going back and forth moves the mark along
    #[test]
    fn the_board_marks_the_last_play() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            None
        );
        let across = Some((false, 7, 6, 8));
        run(&mut session, "rack AETAETE").unwrap();
        run(&mut session, "play 8G AET").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        run(&mut session, "play pass").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        let alphabet = &session.game_config.alphabet().clone();
        let rack = session.state.current_player().rack.clone();
        let one = alphabet.fmt_rack(&rack[..1]).to_string();
        run(&mut session, &format!("play exch {one}")).unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        // down through the A of 8G, its squares above and below it
        run(&mut session, "nonstandard on").unwrap();
        run(&mut session, "rack TEAAEEE").unwrap();
        run(&mut session, "play G7 TAE").unwrap();
        let down = Some((true, 6, 6, 8));
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            down
        );
        run(&mut session, "withdraw").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        run(&mut session, "goto 0").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            None
        );
        run(&mut session, "goto 1").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        run(&mut session, "goto end").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        run(&mut session, "rack TEAAEEE").unwrap();
        run(&mut session, "play G7 TAE").unwrap();
        run(&mut session, "back").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            across
        );
        run(&mut session, "forward").unwrap();
        assert_eq!(
            session
                .last_play()
                .map(|l| (l.down, l.lane, l.first, l.last)),
            down
        );
    }

    // ~user names that user's home: one's own login name, where the user
    // database has it (on unix), a home it gives, whatever the environment's
    // home is, the rest of the name joined to it, and a name no user has is
    // left as typed
    #[test]
    fn a_users_home_by_name() {
        let sep = std::path::MAIN_SEPARATOR;
        if cfg!(unix)
            && let Ok(user) = std::env::var("USER")
            && let Some(home) = home_path(format!("~{user}"))
        {
            assert!(home.is_absolute(), "{}", error::ShellWord(&home));
            assert_eq!(
                home_path(format!("~{user}{sep}a{sep}b")),
                Some(home.join("a").join("b"))
            );
        }
        let unknown = "no-such-user-of-wolges";
        assert_eq!(home_path(format!("~{unknown}")), None);
        assert_eq!(home_path(format!("~{unknown}{sep}a")), None);
    }

    // gcg save writes the whole game wherever it is shown, the players named
    // as they are, and with shown the moves up to the one shown; a file read
    // in and saved again is the same
    #[test]
    fn gcg_save_writes_the_whole_game_unless_shown() {
        let mut played = session();
        for line in [
            "new 7",
            r#"nick 1 "Ann Lee" --nick ann"#,
            "rack AETAETE",
            "play 8G AET",
            "play pass",
            "goto end",
        ] {
            run_split(&mut played, line).unwrap();
        }
        let whole = played.gcg_text().unwrap();
        assert!(whole.contains("#player1 ann Ann Lee\n"), "{whole}");
        run(&mut played, "goto 1").unwrap();
        assert_eq!(played.whole_gcg_text().unwrap(), whole);
        assert_eq!(played.game.as_ref().unwrap().at, 1);
        let shown = played.gcg_text().unwrap();
        assert_eq!(
            shown.matches("\n>").count() + 1,
            whole.matches("\n>").count()
        );
        let mut again = session();
        again.load_moves(&mut gcg_moves(&whole).unwrap()).unwrap();
        assert_eq!(again.gcg_text().unwrap(), whole);
    }

    // a site on this machine that takes a connection and never answers, and
    // the URL of a GCG file there; it is there while it is held
    fn silent_site() -> (std::net::TcpListener, String) {
        let site = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/game.gcg", site.local_addr().unwrap());
        (site, url)
    }

    // a site on this machine that answers one request with text, and the URL
    // of a GCG file there
    fn answering_site(text: String) -> String {
        let site = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/game.gcg", site.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = site.accept().unwrap();
            let (mut asked, mut byte) = (Vec::new(), [0u8]);
            while !asked.ends_with(b"\r\n\r\n")
                && std::io::Read::read(&mut stream, &mut byte).unwrap() == 1
            {
                asked.push(byte[0]);
            }
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            );
            std::io::Write::write_all(&mut stream, reply.as_bytes()).unwrap();
        });
        url
    }

    // a game of one move, as gcg save writes it
    fn a_gcg_of_one_move() -> String {
        let mut played = session();
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            run(&mut played, line).unwrap();
        }
        played.gcg_text().unwrap()
    }

    // the number of moves of a session's game
    fn moves_of(session: &Session) -> usize {
        session.game.as_ref().map_or(0, |game| game.turns.len())
    }

    // a gcg load from the web stops once pause is raised (as Ctrl+C raises
    // it), before the site answers, the game left as it was; one the site
    // answers loads the game
    #[test]
    fn a_gcg_load_from_the_web_stops_at_ctrl_c() {
        let seq_cst = std::sync::atomic::Ordering::SeqCst;
        let (_site, silent) = silent_site();
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        let pause = session.pause();
        let raising = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            super::raise(&pause);
        });
        let e = run(&mut session, &format!("gcg load --url {silent}")).unwrap_err();
        raising.join().unwrap();
        session.pause().store(false, seq_cst);
        assert_eq!(
            e.to_string(),
            format!("{silent}: stopped before the site answered")
        );
        assert_eq!(moves_of(&session), 0);
        let answering = answering_site(a_gcg_of_one_move());
        run(&mut session, &format!("gcg load --url {answering}")).unwrap();
        assert_eq!(moves_of(&session), 1);
    }

    // with & at a terminal, a gcg load from the web runs as a job, ps listing
    // it, the game loaded only once the site answers; kill N stops it, the
    // game left as it was; and a newer gcg load stops one that runs, its job
    // going on with the newer one, the last one winning
    #[test]
    fn a_gcg_load_from_the_web_with_ampersand_runs_as_a_job() {
        let background = |session: &mut Session, line: &str| {
            let words = line
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>();
            let (line, command) = session.read(line, &words, true).unwrap().unwrap();
            session.run_in_background(&line, &command, true).unwrap()
        };
        let (_site, silent) = silent_site();
        let (mut typed, _said) = printing();
        run(&mut typed, "new 7").unwrap();
        let n = background(&mut typed, &format!("gcg load --url {silent}")).unwrap();
        let rows = typed.job_rows().unwrap();
        assert!(
            (rows.iter()).any(|(m, row)| *m == n
                && row.contains(&format!(" gcg load --url {silent} "))
                && row.contains("  running  ")),
            "{rows:?}"
        );
        assert_eq!(typed.current, None);
        typed.kill_job(n).unwrap();
        assert!(!typed.has_job(n));
        assert_eq!(moves_of(&typed), 0);
        let n = background(&mut typed, &format!("gcg load --url {silent}")).unwrap();
        let answering = answering_site(a_gcg_of_one_move());
        assert_eq!(background(&mut typed, &format!("glu {answering}")), Some(n));
        assert_eq!(moves_of(&typed), 0);
        typed.join_job(n, true).unwrap();
        assert_eq!(moves_of(&typed), 1);
    }

    // preset show writes the rules played by as a preset file reads them, and
    // preset save writes that text whole: read back, it makes the same rules
    // (written again, the same text), for a bundled preset, one jumbled by its
    // flag, and one whose tiles are a file; save writes over a file only with
    // --replace
    #[test]
    fn preset_show_reads_back_as_the_rules_played_by() {
        let dir = format!(
            "{}/target/shell-preset-show-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let tiles = format!("{dir}/tiles.txt");
        std::fs::write(&tiles, include_str!("alphabets/english.txt")).unwrap();
        let (mut session, said) = printing();
        let read_file = |path: &std::path::Path| Ok(std::fs::read_to_string(path)?);
        for (at, (line, tiles_line)) in [
            ("preset english", "tiles english".to_string()),
            (
                "preset english --rules jumbled",
                "tiles english".to_string(),
            ),
            (
                &format!("preset super-english --tiles-file {tiles}")[..],
                format!("tiles-file {}", error::ShellWord(&tiles)),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let saved = format!("{dir}/saved-{at}.txt");
            run(&mut session, line).unwrap();
            said.lock().unwrap().clear();
            run_here(&mut session, "preset show").unwrap();
            let shown = said.lock().unwrap().concat();
            assert!(
                shown.starts_with(&format!("{tiles_line}\n")),
                "{line}: {shown}"
            );
            let read = game_config::GameConfig::new_static_from_text(&shown, &read_file).unwrap();
            let (tiles, board) = &session.preset_parts;
            let mut again = String::new();
            game_config::write_preset_text(
                (tiles.source(), board.source()),
                false,
                &read,
                &mut again,
            )
            .unwrap();
            assert_eq!(again, shown, "{line}");
            run(&mut session, &format!("preset save {saved}")).unwrap();
            assert_eq!(std::fs::read_to_string(&saved).unwrap(), shown, "{line}");
            assert!(run(&mut session, &format!("preset save {saved}")).is_err());
            run(&mut session, &format!("preset save {saved} --replace")).unwrap();
            run(&mut session, &format!("preset --file {saved}")).unwrap();
            said.lock().unwrap().clear();
            run_here(&mut session, "preset show").unwrap();
            assert_eq!(said.lock().unwrap().concat(), shown, "{line}");
        }
    }

    // a game remembers the file gcg load read or gcg save last wrote, and gcg
    // save alone writes it again; another file that is there is written over
    // only with --replace, and becomes the game's; a game started otherwise
    // has no file
    #[test]
    fn gcg_save_writes_again_to_the_games_file() {
        let dir = format!(
            "{}/target/shell-gcg-save-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let (first, second) = (format!("{dir}/first.gcg"), format!("{dir}/second.gcg"));
        let no_file = |session: &mut Session| {
            let e = run(session, "gcg save").unwrap_err();
            assert_eq!(e.to_string(), "gcg save FILE: this game has no file yet");
        };
        let mut played = session();
        for line in ["new 7", "rack AETAETE", "play 8G AET"] {
            run(&mut played, line).unwrap();
        }
        no_file(&mut played);
        run(&mut played, &format!("gcg save {first}")).unwrap();
        run(&mut played, "play pass").unwrap();
        run(&mut played, "gcg save").unwrap();
        let whole = played.gcg_text().unwrap();
        assert_eq!(std::fs::read_to_string(&first).unwrap(), whole);
        // the game's file named again is its own, written over
        run(&mut played, "play pass").unwrap();
        run(&mut played, &format!("gcg save {first}")).unwrap();
        let whole = played.gcg_text().unwrap();
        assert_eq!(std::fs::read_to_string(&first).unwrap(), whole);
        // another file there is refused, and with --replace written over, in
        // either order with --shown
        std::fs::write(&second, "other").unwrap();
        assert!(run(&mut played, &format!("gcg save {second}")).is_err());
        assert_eq!(std::fs::read_to_string(&second).unwrap(), "other");
        run(&mut played, "goto 1").unwrap();
        run(&mut played, &format!("gcg save {second} --replace --shown")).unwrap();
        let shown = played.gcg_text().unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), shown);
        run(&mut played, &format!("gcg save -s {second} --replace")).unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), shown);
        // its own file, with --shown, only the moves shown
        run(&mut played, "gcg save --shown").unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), shown);
        // the file replaced is now the game's, and the first is not
        run(&mut played, "gcg save").unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), whole);
        assert!(run(&mut played, &format!("gcg save {first}")).is_err());
        // a game loaded has the file it was read from
        let mut loaded = session();
        run(&mut loaded, &format!("gcg load {first}")).unwrap();
        run(&mut loaded, "goto end").unwrap();
        run(&mut loaded, "play pass").unwrap();
        run(&mut loaded, "gcg save").unwrap();
        assert_eq!(
            std::fs::read_to_string(&first).unwrap(),
            loaded.gcg_text().unwrap()
        );
        // a new game, a position, and a rules change start with no file
        run(&mut loaded, "new 7").unwrap();
        no_file(&mut loaded);
        run(&mut loaded, &format!("gcg load {first}")).unwrap();
        let line =
            "15/15/15/15/15/15/15/7T7/7A7/15/15/15/15/15/15 AET/EE 12/3 0 -lex tiny -lm H8.(T)A 2";
        run(&mut loaded, &format!("cgp load {line}")).unwrap();
        no_file(&mut loaded);
        run(&mut loaded, &format!("gcg load {first}")).unwrap();
        run(&mut loaded, "preset english").unwrap();
        run(&mut loaded, "new 7").unwrap();
        no_file(&mut loaded);
        std::fs::remove_file(&first).unwrap();
        std::fs::remove_file(&second).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // save remembers the file it last wrote, and save alone writes it again;
    // another file that is there is written over only with --replace, and
    // becomes the file; a file starting with - is named from where it is
    #[test]
    fn save_writes_again_to_the_commands_file() {
        let dir = format!(
            "{}/target/shell-save-{}",
            env!("CARGO_MANIFEST_DIR"),
            std::process::id()
        );
        std::fs::create_dir_all(&dir).unwrap();
        let (first, second) = (format!("{dir}/first.txt"), format!("{dir}/second.txt"));
        let logged = |session: &Session| {
            session
                .log
                .lines()
                .map(|line| format!("{line}\n"))
                .collect::<String>()
        };
        let mut played = session();
        run(&mut played, "new 7").unwrap();
        let e = run(&mut played, "save").unwrap_err();
        assert_eq!(e.to_string(), "save FILE: the commands have no file yet");
        run(&mut played, &format!("save {first}")).unwrap();
        run(&mut played, "rack AETAETE").unwrap();
        run(&mut played, "save").unwrap();
        assert_eq!(std::fs::read_to_string(&first).unwrap(), logged(&played));
        // its own file named again is written over
        run(&mut played, "play 8G AET").unwrap();
        run(&mut played, &format!("save {first}")).unwrap();
        assert_eq!(std::fs::read_to_string(&first).unwrap(), logged(&played));
        // another file there is refused, and with --replace written over
        std::fs::write(&second, "other").unwrap();
        assert!(run(&mut played, &format!("save {second}")).is_err());
        assert_eq!(std::fs::read_to_string(&second).unwrap(), "other");
        run(&mut played, &format!("save {second} --replace")).unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), logged(&played));
        // the file replaced is now the commands', and the first is not
        run(&mut played, "play pass").unwrap();
        run(&mut played, "save").unwrap();
        assert_eq!(std::fs::read_to_string(&second).unwrap(), logged(&played));
        assert!(run(&mut played, &format!("save {first}")).is_err());
        // a file named -x, written from where it is
        let dashed = format!("{dir}/-x");
        run(&mut played, &format!("save {dir}/./-x")).unwrap();
        assert_eq!(std::fs::read_to_string(&dashed).unwrap(), logged(&played));
        std::fs::remove_file(&dashed).unwrap();
        std::fs::remove_file(&first).unwrap();
        std::fs::remove_file(&second).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    // a game's moves are unsaved from when they change till they are written
    // to a file or loaded from one; where the board stands, and a game of no
    // moves, do not count
    #[test]
    fn moves_are_unsaved_till_written_or_loaded() {
        let mut played = session();
        assert!(!played.unsaved());
        run(&mut played, "new 7").unwrap();
        assert!(!played.unsaved());
        run(&mut played, "rack AETAETE").unwrap();
        run(&mut played, "play 8G AET").unwrap();
        assert!(played.unsaved());
        played.mark_saved();
        assert!(!played.unsaved());
        run(&mut played, "goto 0").unwrap();
        assert!(!played.unsaved());
        run(&mut played, "goto end").unwrap();
        run(&mut played, "play pass").unwrap();
        assert!(played.unsaved());
        // taken back, the game is the one saved again
        run(&mut played, "undo").unwrap();
        assert!(!played.unsaved());
        run(&mut played, "play pass").unwrap();
        // a file not written saves nothing
        let nowhere = "no-such-directory/a.gcg";
        assert!(run(&mut played, &format!("gcg save {nowhere}")).is_err());
        assert!(run(&mut played, &format!("save {nowhere}")).is_err());
        assert!(run(&mut played, &format!("cgp save {nowhere}")).is_err());
        assert!(played.unsaved());
        // a position loaded is saved, till a move is played
        let line =
            "15/15/15/15/15/15/15/7T7/7A7/15/15/15/15/15/15 AET/EE 12/3 0 -lex tiny -lm H8.(T)A 2";
        run(&mut played, &format!("cgp load {line}")).unwrap();
        assert!(!played.unsaved());
        run(&mut played, "play 8H TAE").unwrap();
        assert!(played.unsaved());
        // a new game drops the moves, but they were never saved
        run(&mut played, "new 7").unwrap();
        assert!(!played.unsaved());
    }

    // which source each form of gcg load's words names, with no fetch
    #[test]
    fn gcg_load_sources() {
        let describe = |source: GcgSource| match source {
            GcgSource::Woogles(id) => ("woogles", id),
            GcgSource::Web(url) => ("web", url),
            GcgSource::File(path) => ("file", std::path::Path::new(&path).display().to_string()),
        };
        let commands = &mut super::commands::shell_commands::<Words>();
        let mut source = |line: &str| {
            let words = format!("gcg load {line}");
            let words = words.split(' ').map(String::from).collect::<Vec<_>>();
            match super::commands::parse(commands, &words).ok()? {
                Command::Shell(commands::ShellCommand::Gcg {
                    what: commands::Gcg::Load(load),
                }) => gcg_source(&load).map(describe),
                _ => None,
            }
        };
        let woogles = |id: &str| Some(("woogles", id.to_string()));
        let web = |url: &str| Some(("web", url.to_string()));
        let file = |path: &str| Some(("file", path.to_string()));
        let xt = "https://www.cross-tables.com/annotatedselfgcg.php?u=19009";
        assert_eq!(source("--woogles RSwBsyCj"), woogles("RSwBsyCj"));
        assert_eq!(
            source("--url https://woogles.io/game/RSwBsyCj"),
            woogles("RSwBsyCj")
        );
        assert_eq!(
            source("-u https://woogles.io/game/RSwBsyCj?turn=3"),
            woogles("RSwBsyCj")
        );
        assert_eq!(
            source("--url http://www.woogles.io/game/RSwBsyCj/"),
            woogles("RSwBsyCj")
        );
        assert_eq!(
            source("--url https://woogles.io/anno/Mg9vSnGMGruBgKpYgduU56"),
            woogles("Mg9vSnGMGruBgKpYgduU56"),
        );
        assert_eq!(source("--xt 19009"), web(xt));
        assert_eq!(
            source("--url https://www.cross-tables.com/annotated.php?u=19009"),
            web(xt)
        );
        assert_eq!(
            source("--url HTTPS://cross-tables.com/annotated.php?x=1&u=19009#top"),
            web(xt)
        );
        // an escaped ID or number is read unescaped, once; a malformed escape
        // is no link of that site's
        assert_eq!(
            source("--url https://woogles.io/game/%41bc"),
            woogles("Abc")
        );
        assert_eq!(
            source("--url https://www.cross-tables.com/annotated.php?u=%31%32"),
            web(&cross_tables_gcg_url("12"))
        );
        assert_eq!(
            source("--url https://woogles.io/game/%2541"),
            woogles("%41")
        );
        for url in [
            "https://woogles.io/game/%4",
            "https://woogles.io/game/%zz1",
            "https://www.cross-tables.com/annotated.php?u=%3",
        ] {
            assert_eq!(source(&format!("--url {url}")), web(url));
        }
        // a port, or a user's name, in the link still names the site
        assert_eq!(
            source("--url https://woogles.io:443/game/RSwBsyCj"),
            woogles("RSwBsyCj")
        );
        assert_eq!(
            source("--url https://ann@woogles.io/game/RSwBsyCj"),
            woogles("RSwBsyCj")
        );
        assert_eq!(
            source("--url https://www.cross-tables.com:443/annotated.php?u=19009"),
            web(xt)
        );
        assert_eq!(
            source("--url http://cross-tables.com:80/annotated.php?u=19009"),
            web(xt)
        );
        assert_eq!(source("--xt 19009x"), None);
        assert_eq!(source("xt"), file("xt"));
        assert_eq!(source("woogles"), file("woogles"));
        // links of those sites to no game, and other links, are read as GCG
        for url in [
            "https://woogles.io/game/",
            "https://woogles.io/profile/someone",
            "https://www.cross-tables.com/annotated.php",
            "http://example.com/game.gcg",
        ] {
            assert_eq!(source(&format!("--url {url}")), web(url));
            assert_eq!(source(url), file(url));
        }
        for path in [
            "game.gcg",
            "/a/b.gcg",
            "ftp://example.com/game.gcg",
            "woogles.io/game/x",
        ] {
            assert_eq!(source(path), file(path));
        }
    }

    // a lexicon of words a rack of OOLNINE makes, ONION its only five letters
    // long, and a few more
    fn onion_lexicon() -> kwg::Kwg<kwg::Node24> {
        let mut words = [
            "EON", "ENOL", "INN", "ION", "LENO", "LIEN", "LIN", "LINE", "LINO", "LION", "LOIN",
            "LONE", "NIL", "NINE", "NOEL", "NOIL", "NOLE", "NON", "NOON", "OIL", "OLE", "OLIO",
            "ONE", "ONION",
        ]
        .map(|word| {
            let tiles = word.bytes().map(|b| b - b'A' + 1).collect::<Vec<u8>>();
            crate::bites::Bites::from(&tiles[..])
        })
        .to_vec();
        words.sort_unstable();
        let bytes = build::build_big(
            build::BuildContent::Gaddawg,
            build::BuildLayout::Wolges,
            build::BuildOrder::Sorted,
            &words,
        )
        .unwrap();
        kwg::Kwg::<kwg::Node24>::from_bytes_alloc(&bytes).unwrap()
    }

    // review grades each move whose whole rack is known: the best at rank 1
    // with no gap, a worse one at its rank with its gap, a move from a rack
    // known only in part not at all; each player's gaps totaled, and the game
    // shown left where it was
    #[test]
    fn review_ranks_each_move_from_a_rack_known_and_totals_the_gaps() {
        let mut session = session();
        session
            .use_kwg("onion", std::sync::Arc::new(onion_lexicon()))
            .unwrap();
        for line in ["player 1 given", "player 2 given", "new 7", "rack OOLNINE"] {
            run(&mut session, line).unwrap();
        }
        // every move of a rack, best first, each with its text as typed and as
        // shown with its score
        let every = |session: &mut Session| {
            let vocab = session.vocab().unwrap();
            let board_snapshot = &movegen::BoardSnapshot::new(
                &session.state.board_tiles,
                &session.game_config,
                &vocab,
                &session.klv,
            );
            (session.move_generator)
                .gen_moves_unfiltered(&movegen::GenMovesParams {
                    board_snapshot,
                    rack: &session.state.current_player().rack,
                    max_gen: usize::MAX,
                    num_exchanges_by_this_player: session.state.current_player().num_exchanges,
                    pass_policy: movegen::PassPolicy::AsACandidate,
                    dynamic_leaves: None,
                })
                .unwrap();
            let rack = session.state.current_player().rack.clone();
            (session.move_generator.plays.clone().iter())
                .map(|valued| {
                    let shown = valued.play.fmt(board_snapshot).unwrap().to_string();
                    let kept = kept_text::<play_scorer::PlayScorer>(
                        session.game_config.alphabet(),
                        &session.klv,
                        &rack,
                        &valued.play,
                    )
                    .to_string();
                    let typed = session.play_text(&valued.play).unwrap();
                    (valued.equity.as_f64(), typed, shown, kept)
                })
                .collect::<Vec<_>>()
        };
        let first = every(&mut session);
        let (_, typed, shown, kept) = &first[0];
        assert!(typed.ends_with(" ONION"), "{typed}");
        let best_line = format!("  1. player 1 {shown}: rank 1, gap 0.000, best {shown} {kept}");
        run(&mut session, &format!("play {typed}")).unwrap();
        run(&mut session, "rack OOLNINE").unwrap();
        let second = every(&mut session);
        let at = (1..second.len())
            .find(|&at| second[at].0 < second[0].0)
            .unwrap();
        let rank = 1
            + (second.iter())
                .take_while(|(equity, ..)| *equity > second[at].0)
                .count();
        let gap = second[0].0 - second[at].0;
        let (_, best_shown, best_kept) = (&second[0].1, &second[0].2, &second[0].3);
        let worse_line = format!(
            "  2. player 2 {}: rank {rank}, gap {gap:.3}, best {best_shown} {best_kept}",
            second[at].2,
        );
        run(&mut session, &format!("play {}", second[at].1)).unwrap();
        // the first player's rack is known now only in part: no grade, and its
        // line says so
        run(&mut session, "play pass").unwrap();
        run(&mut session, "goto 1").unwrap();
        let mut out = Vec::new();
        session.review(None, None, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        // of how many moves is said only where the generator gave every one
        let without_of = |line: &str| match line.find(" of ") {
            Some(of) => {
                let end = of + line[of..].find(',').unwrap();
                format!("{}{}", &line[..of], &line[end..])
            }
            None => line.to_string(),
        };
        assert_eq!(
            text.lines().map(without_of).collect::<Vec<_>>(),
            [
                String::new(),
                best_line,
                String::new(),
                worse_line,
                String::new(),
                "  3. player 1 Pass: not graded, its rack not known whole".to_string(),
                "p1: 1 move graded, 0.000 below the best in all".to_string(),
                "p1: best-play bingos missed: 0".to_string(),
                format!("p2: 1 move graded, {gap:.3} below the best in all"),
                "p2: best-play bingos missed: 0".to_string(),
            ],
            "{text}"
        );
        assert_eq!(session.game.as_ref().unwrap().at, 1);
        // with coordinates flipped, each move is shown flipped
        run(&mut session, "coordinates flipped").unwrap();
        let mut out = Vec::new();
        session.review(None, None, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let flipped = |shown: &str| session.shown_text(shown.to_string());
        let (shown_flipped, best_flipped) = (flipped(shown), flipped(best_shown));
        assert_ne!(&shown_flipped, shown);
        assert_eq!(
            (text.lines().filter(|line| !line.is_empty()))
                .take(2)
                .map(without_of)
                .collect::<Vec<_>>(),
            [
                format!(
                    "  1. player 1 {shown_flipped}: rank 1, gap 0.000, best {shown_flipped} {kept}"
                ),
                format!(
                    "  2. player 2 {}: rank {rank}, gap {gap:.3}, best {best_flipped} {best_kept}",
                    flipped(&second[at].2),
                ),
            ],
            "{text}"
        );
        // --sim 0 runs no iteration, so no candidate rolls out: the moves sort
        // with those that did not last, and none is graded by the sim
        let mut out = Vec::new();
        session.review(Some(0), None, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("     sim 0: "), "{text}");
        // sim N sims every graded move
        let simmed = |session: &mut Session, sim| {
            let mut out = Vec::new();
            session.review(Some(sim), None, &mut out).unwrap();
            let text = String::from_utf8(out).unwrap();
            (text.lines())
                .filter(|line| line.starts_with("     sim 2: "))
                .count()
        };
        assert_eq!(simmed(&mut session, 2), 2);
    }

    // review --endgame SECONDS stops each endgame turn's one solve past that
    // time: the small endgame's pass, given no time, graded as the deepest
    // depth the solve finished saw it (its first, which always finishes), the
    // line saying how deep it saw the best and the pass; given no time limit,
    // graded as a solve to every line's end sees it, as review --endgame
    // grades it, the line saying nothing more
    #[test]
    fn review_endgame_seconds_cuts_the_turns_one_solve_short_and_says_how_deep() {
        let mut session = session();
        run(&mut session, "new 7").unwrap();
        small_endgame(&mut session, (0, 0));
        let line = session.cgp_text().unwrap();
        run(&mut session, &format!("cgp load {line}")).unwrap();
        run(&mut session, "play pass").unwrap();
        let mut review = |sim, endgame| {
            let mut out = Vec::new();
            session.review(sim, Some(endgame), &mut out).map(|()| {
                let text = String::from_utf8(out).unwrap();
                let endgame = text.lines().find(|line| line.starts_with("     endgame: "));
                endgame.unwrap().to_string()
            })
        };
        let whole = review(None, None).unwrap();
        assert!(!whole.contains("cut short"), "{whole}");
        let timed = review(None, Some(0.0)).unwrap();
        let best = |line: &str| line.split_once(", best ").unwrap().1.to_string();
        let cut = concat!(
            "; the best as 1 move deep saw it, cut short",
            "; the move played as 1 move deep saw it, cut short",
        );
        assert_eq!(best(&timed), format!("{}{cut}", best(&whole)));
        assert_eq!(review(Some(1), Some(3600.0)).unwrap(), whole);
        for refused in [-1.0, f64::NAN, f64::INFINITY] {
            let refused = review(None, Some(refused)).unwrap_err();
            assert_eq!(
                refused.to_string(),
                "review [--sim N] [--endgame [SECONDS]]"
            );
        }
    }

    // how far a solve saw says a depth of 1 as one move, any other as moves
    #[test]
    fn how_solved_says_1_move_deep() {
        let solved = |depth, partway| endgame::Solved {
            value: None,
            depth,
            exact: false,
            partway,
            out_of_memory: false,
            out_of_memory_in_moves: false,
        };
        assert_eq!(
            how_solved(&solved(1, None), 0),
            "as 1 move deep saw it, cut short"
        );
        assert_eq!(
            how_solved(&solved(1, None), 1),
            "as 2 moves deep saw it, cut short"
        );
        assert_eq!(
            how_solved(&solved(2, Some(1)), 0),
            "cut short 1 move deep, by a move that beat the best 2 moves deep"
        );
    }
}
