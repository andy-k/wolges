// Copyright (C) 2020-2026 Andy Kurnia.

use super::{alphabet, board_layout, error, game_config, game_state, game_timers, movegen};
use std::io::Write;
use std::str::FromStr;

#[inline(always)]
pub fn empty_label(
    board_layout: &board_layout::BoardLayout,
    row: i8,
    col: i8,
) -> error::Returns<&'static str> {
    let index = board_layout.dim().at_row_col(row, col)?;
    if index >= board_layout.premiums().len() {
        crate::return_error!("coordinate is outside the board".to_string());
    }
    Ok(empty_label_at(board_layout, row, col, index))
}

#[inline(always)]
fn empty_label_at(
    board_layout: &board_layout::BoardLayout,
    row: i8,
    col: i8,
    index: usize,
) -> &'static str {
    if row == board_layout.star_row() && col == board_layout.star_col() {
        return "*";
    }
    let premium = &board_layout.premiums()[index];
    match premium.word_multiplier {
        4 => "~",
        3 => "=",
        2 => "-",
        1 => match premium.tile_multiplier {
            4 => "^",
            3 => "\"",
            2 => "\'",
            1 => " ",
            _ => panic!(),
        },
        0 => match premium.tile_multiplier {
            0 => "#",
            _ => panic!(),
        },
        _ => panic!(),
    }
}

#[inline(always)]
pub fn board_label<'a>(
    alphabet: &'a alphabet::Alphabet,
    board_layout: &board_layout::BoardLayout,
    board_tiles: &'a [u8],
    row: i8,
    col: i8,
) -> error::Returns<&'a str> {
    let index = board_layout.dim().at_row_col(row, col)?;
    let tile = *board_tiles
        .get(index)
        .ok_or("coordinate is outside the board tiles")?;
    if let Some(label) = alphabet.of_board(tile) {
        Ok(label)
    } else {
        empty_label(board_layout, row, col)
    }
}

// where a padded display's text goes: counted, its printed width found, or
// written to the formatter; either way no more than limit characters of it,
// the formatter's precision
pub(crate) struct PadWriter<'a, 'b> {
    out: Option<&'a mut std::fmt::Formatter<'b>>,
    chars: usize,
    limit: usize,
}

impl std::fmt::Write for PadWriter<'_, '_> {
    #[inline(always)]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let room = self.limit - self.chars;
        let (end, taken) = match s.char_indices().nth(room) {
            Some((end, _)) => (end, room),
            None => (s.len(), s.chars().count()),
        };
        self.chars += taken;
        match &mut self.out {
            Some(f) => f.write_str(&s[..end]),
            None => Ok(()),
        }
    }
}

// a display padded as the formatter asks (its width, fill, alignment, and
// precision, as Formatter::pad pads a str, left by default): its text written
// once to count its printed width, then again between the fill, no buffer
// holding it
#[inline]
pub(crate) fn pad_with(
    f: &mut std::fmt::Formatter<'_>,
    write: impl Fn(&mut PadWriter<'_, '_>) -> std::fmt::Result,
) -> std::fmt::Result {
    // no precision, no limit
    let limit = f.precision().unwrap_or(usize::MAX);
    let mut counted = PadWriter {
        out: None,
        chars: 0,
        limit,
    };
    write(&mut counted)?;
    let fill_len = f
        .width()
        .map_or(0, |width| width.saturating_sub(counted.chars));
    let (before, after) = match f.align() {
        Some(std::fmt::Alignment::Right) => (fill_len, 0),
        Some(std::fmt::Alignment::Center) => (fill_len / 2, fill_len - fill_len / 2),
        Some(std::fmt::Alignment::Left) | None => (0, fill_len),
    };
    let fill = f.fill();
    for _ in 0..before {
        std::fmt::Write::write_char(f, fill)?;
    }
    write(&mut PadWriter {
        out: Some(f),
        chars: 0,
        limit,
    })?;
    for _ in 0..after {
        std::fmt::Write::write_char(f, fill)?;
    }
    Ok(())
}

pub struct ColumnStr(usize);

impl std::fmt::Display for ColumnStr {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl ColumnStr {
    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        if self.0 >= 26 {
            // usize::MAX is about 26**14 so recursion may be ok.
            Self(self.0 / 26 - 1).write_unpadded(f)?;
        }
        write!(f, "{}", ((self.0 % 26) as u8 + 0x41) as char)?;
        Ok(())
    }
}

// Negative numbers not handled.
#[inline(always)]
pub fn column(col: i8) -> crate::error::Returns<ColumnStr> {
    Ok(ColumnStr(usize::try_from(col)?))
}

// Parses ColumnStr strings (passed as str.as_bytes()).
#[inline(always)]
pub fn str_to_column_usize(sb: &[u8]) -> Option<usize> {
    if sb.is_empty() {
        return None;
    }
    let c = sb[0];
    if (0x41..=0x5a).contains(&c) {
        let mut v = c as usize - 0x41;
        for &c in sb[1..].iter() {
            if (0x41..=0x5a).contains(&c) {
                v = v.checked_mul(26)?.checked_add(c as usize - (0x41 - 26))?;
            } else {
                return None;
            }
        }
        Some(v)
    } else {
        None
    }
}

// Parses ColumnStr strings (passed as str.as_bytes()).
#[inline(always)]
pub fn str_to_column_usize_ignore_case(sb: &[u8]) -> Option<usize> {
    if sb.is_empty() {
        return None;
    }
    let c = sb[0] & !0x20;
    if (0x41..=0x5a).contains(&c) {
        let mut v = c as usize - 0x41;
        for &c in sb[1..].iter() {
            let c = c & !0x20;
            if (0x41..=0x5a).contains(&c) {
                v = v.checked_mul(26)?.checked_add(c as usize - (0x41 - 26))?;
            } else {
                return None;
            }
        }
        Some(v)
    } else {
        None
    }
}

// the main word of a play on the board, to be marked there: its way, its lane
// (its row across, its column down), and its first and last squares on that
// lane, the tiles it was played through and next to counted in
#[derive(Clone)]
pub struct LastPlay {
    pub down: bool,
    pub lane: i8,
    pub first: i8,
    pub last: i8,
}

impl LastPlay {
    // the main word of a play of tiles on the board it left, stretched over
    // the tiles touching it on its lane; none for an exchange or a pass, or
    // for a play the board does not hold
    pub fn of(
        board_layout: &board_layout::BoardLayout,
        board_tiles: &[u8],
        play: &movegen::Play,
    ) -> Option<Self> {
        let movegen::Play::Place {
            down,
            lane,
            idx,
            word,
            ..
        } = play
        else {
            return None;
        };
        let (down, lane, idx) = (*down, *lane, *idx);
        let dim = board_layout.dim();
        let (lanes, len) = if down {
            (dim.cols, dim.rows)
        } else {
            (dim.rows, dim.cols)
        };
        let (len, end) = (i32::from(len), i32::from(idx) + word.len() as i32);
        if word.is_empty() || !(0..lanes).contains(&lane) || idx < 0 || end > len {
            return None;
        }
        let tile = |at: i32| {
            let at = at as i8;
            let (row, col) = if down { (at, lane) } else { (lane, at) };
            board_tiles
                .get(dim.at_on_board(row, col))
                .copied()
                .unwrap_or(0)
        };
        let (mut first, mut last) = (i32::from(idx), end - 1);
        if (first..=last).any(|at| tile(at) == 0) {
            return None;
        }
        while first > 0 && tile(first - 1) != 0 {
            first -= 1;
        }
        while last + 1 < len && tile(last + 1) != 0 {
            last += 1;
        }
        Some(Self {
            down,
            lane,
            first: first as i8,
            last: last as i8,
        })
    }

    // whether the square at a row and a column takes a bracket before it and
    // one after it: across, the word's first square the one before and its
    // last the one after; down, as a bracket cannot sit in a column, each of
    // the word's squares both, so that the column reads as its squares
    // bracketed one by one, still a character between each two squares
    #[inline(always)]
    fn brackets(&self, row: i8, col: i8) -> (bool, bool) {
        if self.down {
            let inside = col == self.lane && (self.first..=self.last).contains(&row);
            (inside, inside)
        } else if row == self.lane {
            (col == self.first, col == self.last)
        } else {
            (false, false)
        }
    }
}

// the board laid out with its tiles, an empty square showing what empty says
// of its row and column if given, else its premium, the last play's main word
// in brackets if given
struct BoardPrinter<'a> {
    alphabet: &'a alphabet::Alphabet,
    board_layout: &'a board_layout::BoardLayout,
    board_tiles: &'a [u8],
    flipped: bool,
    empty: Option<&'a dyn Fn(i8, i8) -> &'static str>,
    last: Option<LastPlay>,
}

impl std::fmt::Display for BoardPrinter<'_> {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl BoardPrinter<'_> {
    // the column labels, each written a character a line (a column's letters,
    // or flipped, its number's digits), so each cell stays a character wide:
    // above the board, the last character on the last line, next to the board;
    // below it, the first character on the first line, next to the board, the
    // label reading downward from it
    #[inline(always)]
    fn write_column_labels(
        &self,
        f: &mut impl std::fmt::Write,
        row_label_width: usize,
        w: usize,
        below: bool,
    ) -> std::fmt::Result {
        let ncols = usize::try_from(self.board_layout.dim().cols).map_err(|_| std::fmt::Error)?;
        let lines = (0..ncols)
            .map(|index| self.column_label(index).1)
            .max()
            .unwrap_or(1);
        for line in 0..lines {
            write!(f, "{:row_label_width$}", "")?;
            for index in 0..ncols {
                let (label, len) = self.column_label(index);
                let at = if below {
                    Some(line)
                } else {
                    (line + len).checked_sub(lines)
                };
                match at.filter(|&at| at < len) {
                    Some(at) => write!(f, " {:^w$}", char::from(label[at]))?,
                    None => write!(f, " {:^w$}", "")?,
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }

    // a column's label (its letters, or flipped, its number's digits), its
    // characters first in a buffer of its own, and how many there are; 20
    // characters hold any, the most digits a usize has
    #[inline(always)]
    fn column_label(&self, index: usize) -> ([u8; 20], usize) {
        let mut label = [0u8; 20];
        let mut at = label.len();
        if self.flipped {
            let mut n = index + 1;
            loop {
                at -= 1;
                label[at] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
        } else {
            // as ColumnStr writes it: A to Z, then AA, AB, and on
            let mut n = index;
            loop {
                at -= 1;
                label[at] = b'A' + (n % 26) as u8;
                if n < 26 {
                    break;
                }
                n = n / 26 - 1;
            }
        }
        label.copy_within(at.., 0);
        (label, label.len() - at)
    }

    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        let ncols: i8 = self.board_layout.dim().cols;
        // a column's label is written a character a line (its letters, or
        // flipped, its number's digits), so a cell is as wide as a tile
        let max_col_label_width = 1;
        let nrows: i8 = self.board_layout.dim().rows;
        let max_row_num_width = 1 + usize::from(nrows >= 10) + usize::from(nrows >= 100);
        // flipped, a row's letters take the width its number would, or more
        let row_label_width = if self.flipped {
            max_row_num_width.max(1 + usize::from(nrows > 26))
        } else {
            max_row_num_width
        };
        let max_tile_width = self.alphabet.widest_label_len();
        let w = max_col_label_width.max(max_tile_width);
        self.write_column_labels(f, row_label_width, w, false)?;
        write!(f, "{:row_label_width$}+", "")?;
        for _ in 0..ncols {
            write!(f, "{:-<w$}", "")?;
        }
        for _ in 1..ncols {
            write!(f, "-")?;
        }
        writeln!(f, "+")?;
        for r in 0..nrows {
            // the brackets of the last play take the place of the space
            // between two squares, or of the edge at either end
            let brackets = |c: i8| {
                (self.last)
                    .clone()
                    .map_or((false, false), |last| last.brackets(r, c))
            };
            if self.flipped {
                write!(f, "{:>row_label_width$}", ColumnStr(r as usize))?;
            } else {
                write!(f, "{:row_label_width$}", r + 1)?;
            }
            for c in 0..ncols {
                let before = if brackets(c).0 {
                    '['
                } else if c > 0 && brackets(c - 1).1 {
                    ']'
                } else if c > 0 {
                    ' '
                } else {
                    '|'
                };
                write!(f, "{before}")?;
                write!(
                    f,
                    "{:^w$}",
                    self.alphabet
                        .of_board(self.board_tiles[self.board_layout.dim().at_on_board(r, c)])
                        .unwrap_or_else(|| match self.empty {
                            Some(empty) => empty(r, c),
                            None => empty_label_at(
                                self.board_layout,
                                r,
                                c,
                                self.board_layout.dim().at_on_board(r, c),
                            ),
                        })
                )?;
            }
            write!(f, "{}", if brackets(ncols - 1).1 { ']' } else { '|' })?;
            if self.flipped {
                writeln!(f, "{}", ColumnStr(r as usize))?;
            } else {
                writeln!(f, "{}", r + 1)?;
            }
        }
        write!(f, "{:row_label_width$}+", "")?;
        for _ in 0..ncols {
            write!(f, "{:-<w$}", "")?;
        }
        for _ in 1..ncols {
            write!(f, "-")?;
        }
        writeln!(f, "+")?;
        self.write_column_labels(f, row_label_width, w, true)?;
        Ok(())
    }
}

#[inline(always)]
pub fn print_board(
    alphabet: &alphabet::Alphabet,
    board_layout: &board_layout::BoardLayout,
    board_tiles: &[u8],
) -> std::io::Result<()> {
    write_board(&mut std::io::stdout(), alphabet, board_layout, board_tiles)
}

pub fn write_board(
    out: &mut dyn std::io::Write,
    alphabet: &alphabet::Alphabet,
    board_layout: &board_layout::BoardLayout,
    board_tiles: &[u8],
) -> std::io::Result<()> {
    write_board_labeled(out, alphabet, board_layout, board_tiles, false, None)
}

// the board as write_board writes it, or flipped: its rows lettered, and its
// columns numbered; the last play's main word in brackets if given
pub fn write_board_labeled(
    out: &mut dyn std::io::Write,
    alphabet: &alphabet::Alphabet,
    board_layout: &board_layout::BoardLayout,
    board_tiles: &[u8],
    flipped: bool,
    last: Option<LastPlay>,
) -> std::io::Result<()> {
    write!(
        out,
        "{}",
        BoardPrinter {
            alphabet,
            board_layout,
            board_tiles,
            flipped,
            empty: None,
            last,
        }
    )
}

// the board as write_board lays it out, or flipped, each empty square showing
// what empty says of its row and column in place of its premium
pub fn write_board_marking(
    out: &mut dyn std::io::Write,
    alphabet: &alphabet::Alphabet,
    board_layout: &board_layout::BoardLayout,
    board_tiles: &[u8],
    empty: &dyn Fn(i8, i8) -> &'static str,
    flipped: bool,
) -> std::io::Result<()> {
    write!(
        out,
        "{}",
        BoardPrinter {
            alphabet,
            board_layout,
            board_tiles,
            flipped,
            empty: Some(empty),
            last: None,
        }
    )
}

pub struct BoardFenner<'a> {
    alphabet: &'a alphabet::Alphabet,
    board_layout: &'a board_layout::BoardLayout,
    board_tiles: &'a [u8],
}

impl std::fmt::Display for BoardFenner<'_> {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl BoardFenner<'_> {
    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        let mut p = 0usize;
        for r in 0..self.board_layout.dim().rows {
            if r > 0 {
                write!(f, "/")?;
            }
            let mut empties = 0usize;
            for _ in 0..self.board_layout.dim().cols {
                let tile = self.alphabet.of_board(self.board_tiles[p]);
                p += 1;
                match tile {
                    None => {
                        empties += 1;
                    }
                    Some(tile) => {
                        if empties > 0 {
                            write!(f, "{empties}")?;
                            empties = 0;
                        }
                        write!(f, "{tile}")?;
                    }
                }
            }
            if empties > 0 {
                write!(f, "{empties}")?;
            }
        }
        Ok(())
    }
}

impl<'a> BoardFenner<'a> {
    #[inline(always)]
    pub fn new(
        alphabet: &'a alphabet::Alphabet,
        board_layout: &'a board_layout::BoardLayout,
        board_tiles: &'a [u8],
    ) -> Self {
        BoardFenner {
            alphabet,
            board_layout,
            board_tiles,
        }
    }
}

pub struct BoardFenParser<'a> {
    board_layout: &'a board_layout::BoardLayout,
    buf: Box<[u8]>,
    plays_alphabet_reader: alphabet::AlphabetReader,
}

impl<'a> BoardFenParser<'a> {
    #[inline(always)]
    pub fn new(
        alphabet: &'a alphabet::Alphabet,
        board_layout: &'a board_layout::BoardLayout,
    ) -> Self {
        let dim = board_layout.dim();
        let expected_size = (dim.rows as isize * dim.cols as isize) as usize;
        let plays_alphabet_reader = alphabet::AlphabetReader::new_for_plays(alphabet);
        Self {
            board_layout,
            buf: vec![0; expected_size].into_boxed_slice(),
            plays_alphabet_reader,
        }
    }

    #[inline(always)]
    pub fn parse(&mut self, s: &str) -> Result<&[u8], error::MyError> {
        let sb = s.as_bytes();
        let mut ix = 0;
        macro_rules! fmt_error {
            ($msg: expr) => {
                error::new(format!("{} at position {}", $msg, ix))
            };
        }
        let dim = self.board_layout.dim();
        let mut p = 0usize;
        let mut r = 0i8;
        let mut c = 0i8;
        while ix < sb.len() {
            if c >= dim.cols {
                if r < dim.rows - 1 {
                    if sb[ix] == b'/' {
                        r += 1;
                        c = 0;
                        ix += 1;
                    } else {
                        return Err(fmt_error!("expecting slash"));
                    }
                } else {
                    // nothing works
                    return Err(fmt_error!("trailing chars"));
                }
            } else if sb[ix] >= b'1' && sb[ix] <= b'9' {
                // positive numbers only
                let mut jx = ix + 1;
                while jx < sb.len() && sb[jx] >= b'0' && sb[jx] <= b'9' {
                    jx += 1;
                }
                let empties = usize::from_str(&s[ix..jx]).map_err(|err| fmt_error!(err))?;
                if empties > (dim.cols - c) as usize {
                    return Err(fmt_error!("too many empty spaces"));
                }
                for _ in 0..empties {
                    self.buf[p] = 0;
                    p += 1;
                }
                c += empties as i8;
                ix = jx;
            } else if let Some((tile, end_ix)) = self.plays_alphabet_reader.next_tile(sb, ix) {
                self.buf[p] = tile;
                p += 1;
                c += 1;
                ix = end_ix;
            } else {
                return Err(fmt_error!("invalid char"));
            }
        }
        if r != dim.rows - 1 || c != dim.cols {
            return Err(fmt_error!("incomplete board"));
        }
        Ok(&self.buf)
    }
}

struct MsPrinter {
    ms: i64,
}

impl std::fmt::Display for MsPrinter {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl MsPrinter {
    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        let mut ms = self.ms;
        if ms < 0 {
            write!(f, "-")?;
            ms = -ms;
        }
        let just_ms = ms % 1000;
        let sec = ms / 1000;
        let just_sec = sec % 60;
        let min = sec / 60;
        write!(f, "{min:02}:{just_sec:02}.{just_ms:03}")?;
        Ok(())
    }
}

struct GameStatePrinter<'a> {
    game_config: &'a game_config::GameConfig,
    game_state: &'a game_state::GameState,
    clocks: Option<(&'a game_timers::GameTimers, std::time::Instant)>,
}

impl std::fmt::Display for GameStatePrinter<'_> {
    #[inline(always)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.width().is_some() {
            return pad_with(f, |s| self.write_unpadded(s));
        }
        self.write_unpadded(f)
    }
}

impl<'a> GameStatePrinter<'a> {
    fn new(
        game_config: &'a game_config::GameConfig,
        game_state: &'a game_state::GameState,
        game_timers: Option<&'a game_timers::GameTimers>,
    ) -> crate::error::Returns<Self> {
        // each clock as at now, read again as it prints: one out of range is
        // refused here, before anything prints
        let clocks = if let Some(game_timers) = game_timers {
            let now = std::time::Instant::now();
            for turn in 0..game_state.players.len() {
                game_timers.get_timer_as_at(now, turn)?;
            }
            Some((game_timers, now))
        } else {
            None
        };
        Ok(Self {
            game_config,
            game_state,
            clocks,
        })
    }

    #[inline(always)]
    fn write_unpadded(&self, f: &mut impl std::fmt::Write) -> std::fmt::Result {
        writeln!(
            f,
            "{}{}\nPool {}: {}",
            BoardPrinter {
                alphabet: self.game_config.alphabet(),
                board_layout: self.game_config.board_layout(),
                board_tiles: &self.game_state.board_tiles,
                flipped: false,
                empty: None,
                last: None,
            },
            BoardFenner {
                alphabet: self.game_config.alphabet(),
                board_layout: self.game_config.board_layout(),
                board_tiles: &self.game_state.board_tiles,
            },
            self.game_state.bag.len(),
            self.game_config
                .alphabet()
                .fmt_rack(self.game_state.bag.as_slice())
        )?;
        for (i, player) in self.game_state.players.iter().enumerate() {
            write!(
                f,
                "Player {}: {:>4} {}",
                i + 1,
                player.score.descaled(),
                self.game_config.alphabet().fmt_rack(&player.rack)
            )?;
            if let Some((game_timers, now)) = self.clocks {
                let clock_ms = game_timers
                    .get_timer_as_at(now, i)
                    .map_err(|_| std::fmt::Error)?;
                // the clocks right-aligned in a column past a full rack
                write!(
                    f,
                    "{:width$} {:>10}",
                    "",
                    MsPrinter { ms: clock_ms },
                    width =
                        (self.game_config.rack_size() as usize).saturating_sub(player.rack.len()),
                )?;
                let adjustment = self.game_config.time_adjustment(clock_ms);
                if adjustment != 0 {
                    write!(f, " ({adjustment})")?;
                }
                if usize::try_from(game_timers.turn) == Ok(i) {
                    // may differ from game_state.turn if timer is paused
                    write!(f, " (timer running)")?;
                }
            }
            if self.game_state.turn as usize == i {
                write!(f, " (turn)")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[inline(always)]
pub fn print_game_state(
    game_config: &game_config::GameConfig,
    game_state: &game_state::GameState,
    optional_game_timers: Option<&game_timers::GameTimers>,
) -> crate::error::Returns<()> {
    let printer = GameStatePrinter::new(game_config, game_state, optional_game_timers)?;
    write!(std::io::stdout(), "{printer}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{equity, matrix};

    #[test]
    #[inline]
    fn every_column_name_reads_back() {
        assert!(column(-1).is_err());
        let dim = matrix::Dim { rows: 1, cols: 1 };
        assert!(dim.at_row_col(0, -1).is_err());
        assert!(dim.across(0).at(-1).is_err());
        for col in 0..i8::MAX {
            let name = column(col).unwrap().to_string();
            assert_eq!(
                str_to_column_usize(name.as_bytes()),
                Some(col as usize),
                "{name}"
            );
            assert_eq!(
                str_to_column_usize_ignore_case(name.to_ascii_lowercase().as_bytes()),
                Some(col as usize),
                "{name}"
            );
        }
        assert_eq!(column(25).unwrap().to_string(), "Z");
        assert_eq!(column(26).unwrap().to_string(), "AA");
        assert_eq!(column(i8::MAX - 1).unwrap().to_string(), "DW");
    }

    // a board flipped: its rows lettered on both sides, its columns numbered a
    // digit a line, above it the units next to the board, below it each
    // number's first digit next to the board (the units of 1 to 9, the tens of
    // 10 to 15), then the units of 10 to 15
    #[test]
    #[inline]
    fn a_flipped_board_letters_its_rows_and_numbers_its_columns() {
        let game_config = game_config::make_english_game_config();
        let board_layout = game_config.board_layout();
        let dim = board_layout.dim();
        let mut board_tiles = vec![0u8; (dim.rows as usize) * (dim.cols as usize)];
        // A on the 8th row's 4th column (8D, flipped H4)
        board_tiles[dim.at_on_board(7, 3)] = 1;
        let board = |flipped| {
            let mut out = Vec::new();
            let alphabet = game_config.alphabet();
            write_board_labeled(
                &mut out,
                alphabet,
                board_layout,
                &board_tiles,
                flipped,
                None,
            )
            .unwrap();
            String::from_utf8(out).unwrap()
        };
        let standard = board(false);
        let mut plain = Vec::new();
        let alphabet = game_config.alphabet();
        write_board(&mut plain, alphabet, board_layout, &board_tiles).unwrap();
        assert_eq!(standard, String::from_utf8(plain).unwrap());
        let lines = standard.lines().collect::<Vec<_>>();
        assert_eq!(lines[0], "   A B C D E F G H I J K L M N O");
        assert!(lines[9].starts_with(" 8|") && lines[9].ends_with("|8"));
        assert_eq!(lines[9].as_bytes()[3 + 3 * 2], b'A');
        let flipped = board(true);
        let lines = flipped.lines().collect::<Vec<_>>();
        let tens = "                     1 1 1 1 1 1";
        let units = "   1 2 3 4 5 6 7 8 9 0 1 2 3 4 5";
        assert_eq!(lines[..2], [tens, units]);
        assert!(lines[2].starts_with("  +-"));
        assert!(lines[10].starts_with(" H|") && lines[10].ends_with("|H"));
        assert_eq!(lines[10].as_bytes()[3 + 3 * 2], b'A');
        assert!(lines[3].starts_with(" A|") && lines[17].starts_with(" O|"));
        let firsts_below = "   1 2 3 4 5 6 7 8 9 1 1 1 1 1 1";
        let seconds_below = "                     0 1 2 3 4 5";
        assert_eq!(lines[19..], [firsts_below, seconds_below]);
        assert_eq!(lines.len(), 21);
    }

    #[test]
    #[inline]
    fn a_board_wider_than_z_prints_and_parses_back() {
        let alphabet = alphabet::make_english_alphabet();
        let (rows, cols) = (3, i8::MAX);
        let area = (rows as isize * cols as isize) as usize;
        let board_layout = board_layout::make_test_board_layout(
            vec![
                board_layout::Premium {
                    word_multiplier: 1,
                    tile_multiplier: 1,
                };
                area
            ]
            .into_boxed_slice(),
            matrix::Dim { rows, cols },
            1,
            63,
        );
        let dim = board_layout.dim();
        let mut board_tiles = vec![0u8; area];
        board_tiles[dim.at_row_col(0, 0).unwrap()] = 1;
        board_tiles[dim.at_row_col(0, 26).unwrap()] = 5;
        board_tiles[dim.at_row_col(1, 99).unwrap()] = 0x80 | 19;
        board_tiles[dim.at_row_col(2, cols - 1).unwrap()] = 20;
        let fen = BoardFenner::new(&alphabet, &board_layout, &board_tiles).to_string();
        assert_eq!(fen, "A25E100/99s27/126T");
        let mut fen_parser = BoardFenParser::new(&alphabet, &board_layout);
        assert_eq!(fen_parser.parse(&fen).unwrap(), &board_tiles[..]);
    }

    // the board's lines, standard or flipped, the last play given marked
    fn marked_lines(
        board_layout: &board_layout::BoardLayout,
        board_tiles: &[u8],
        flipped: bool,
        last: Option<LastPlay>,
    ) -> Vec<String> {
        let alphabet = alphabet::make_english_alphabet();
        let mut out = Vec::new();
        write_board_labeled(
            &mut out,
            &alphabet,
            board_layout,
            board_tiles,
            flipped,
            last,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        text.lines().map(String::from).collect()
    }

    // a play of the tiles given (0 for one played through) at a square
    fn place(down: bool, lane: i8, idx: i8, word: &[u8]) -> movegen::Play {
        movegen::Play::Place {
            down,
            lane,
            idx,
            word: word.into(),
            score: equity::Equity::ZERO,
        }
    }

    // the last play's main word in brackets in place of the spaces around it,
    // or of the edges at the board's ends: across, the word stretched over the
    // tiles it touches; down, each of its squares bracketed alone; nothing
    // else on the board changes, and nothing widens
    #[test]
    #[inline]
    fn the_last_play_is_in_brackets() {
        let game_config = game_config::make_english_game_config();
        let layout = game_config.board_layout();
        let dim = layout.dim();
        let mut tiles = vec![0u8; (dim.rows as usize) * (dim.cols as usize)];
        let put = |tiles: &mut [u8], row: i8, col: i8, word: &str| {
            for (i, letter) in word.bytes().enumerate() {
                tiles[dim.at_on_board(row, col + i as i8)] = letter - b'A' + 1;
            }
        };
        // ONION on 8D, its play NIO through the O of 8D and next to the N of
        // 8H; RETAINS on 1I, to the last column; E on 15A, at the first
        put(&mut tiles, 7, 3, "ONION");
        put(&mut tiles, 0, 8, "RETAINS");
        put(&mut tiles, 14, 0, "E");
        let mark = |tiles: &[u8], play: &movegen::Play, flipped: bool| {
            let last = LastPlay::of(layout, tiles, play);
            assert!(last.is_some());
            let lines = marked_lines(layout, tiles, flipped, last);
            let bare = marked_lines(layout, tiles, flipped, None);
            for (line, bare) in lines.iter().zip(&bare) {
                assert_eq!(line.len(), bare.len(), "{line}");
            }
            lines
        };
        let bare = marked_lines(layout, &tiles, false, None);
        let across = mark(&tiles, &place(false, 7, 4, &[14, 9, 15]), false);
        assert_eq!(across[9], " 8|=    [O N I O N]      '     =|8");
        let changed = (across.iter().zip(&bare)).filter(|(line, bare)| line != bare);
        assert_eq!(changed.count(), 1);
        // a play ending on the last column closes on the right edge, one
        // starting on the first column opens on the left edge
        let edge = mark(
            &tiles,
            &place(false, 0, 8, &[0, 5, 20, 1, 9, 14, 19]),
            false,
        );
        assert_eq!(edge[2], " 1|=     '       =[R E T A I N S]1");
        let one = mark(&tiles, &place(false, 14, 0, &[5]), false);
        assert_eq!(one[16], "15[E]    '       =       '     =|15");
        // down: the O of 8D and the tiles above and below it, played as the
        // middle tile alone, each bracketed
        put(&mut tiles, 6, 3, "T");
        put(&mut tiles, 8, 3, "N");
        let down = mark(&tiles, &place(true, 3, 6, &[20]), false);
        let bare = marked_lines(layout, &tiles, false, None);
        assert_eq!(down[8], " 7|    '[T]    '   '       '    |7");
        assert_eq!(down[9], " 8|=    [O]N I O N       '     =|8");
        assert_eq!(down[10], " 9|    '[N]    '   '       '    |9");
        let changed = (down.iter().zip(&bare)).filter(|(line, bare)| line != bare);
        assert_eq!(changed.count(), 3);
        // flipped, the same marks, the rows lettered
        let flipped = mark(&tiles, &place(false, 7, 4, &[14, 9, 15]), true);
        assert_eq!(flipped[10], " H|=    [O N I O N]      '     =|H");
        let down = mark(&tiles, &place(true, 14, 0, &[0]), false);
        assert_eq!(down[2], " 1|=     '       = R E T A I N[S]1");
        // nothing marked for an exchange, a play off the board, or one whose
        // squares the board does not hold
        let none = |play| LastPlay::of(layout, &tiles, &play).is_none();
        assert!(none(movegen::Play::Exchange {
            tiles: [][..].into()
        }));
        assert!(none(place(false, 7, 13, &[1, 1, 1])));
        assert!(none(place(false, 3, 0, &[1])));
        assert!(none(place(false, 15, 0, &[1])));
    }

    // past Z, a word on the last columns closes on the right edge, its column
    // letters stacked above and below as before
    #[test]
    #[inline]
    fn the_last_play_is_in_brackets_past_z() {
        let (rows, cols) = (1, 28);
        let board_layout = board_layout::make_test_board_layout(
            vec![
                board_layout::Premium {
                    word_multiplier: 1,
                    tile_multiplier: 1,
                };
                cols as usize
            ]
            .into_boxed_slice(),
            matrix::Dim { rows, cols },
            0,
            0,
        );
        let mut board_tiles = vec![0u8; cols as usize];
        board_tiles[25..].copy_from_slice(&[1, 2, 3]);
        let last = LastPlay::of(&board_layout, &board_tiles, &place(false, 0, 26, &[2, 3]));
        let found = last
            .as_ref()
            .map(|last| (last.down, last.lane, last.first, last.last));
        assert_eq!(found, Some((false, 0, 25, 27)));
        let bare = marked_lines(&board_layout, &board_tiles, false, None);
        let lines = marked_lines(&board_layout, &board_tiles, false, last);
        assert_eq!(lines[3], format!("1|*{}[A B C]1", " ".repeat(48)));
        assert_eq!(lines[..3], bare[..3]);
        assert_eq!(lines[4..], bare[4..]);
    }

    // past Z, a column's letters stack a letter a line, so each cell stays a
    // character wide: above the board, the last letter on the last line; below
    // it, the first letter on the first line, each next to the board
    #[test]
    #[inline]
    fn a_board_wider_than_z_stacks_its_column_letters() {
        let alphabet = alphabet::make_english_alphabet();
        let (rows, cols) = (1, 28);
        let board_layout = board_layout::make_test_board_layout(
            vec![
                board_layout::Premium {
                    word_multiplier: 1,
                    tile_multiplier: 1,
                };
                cols as usize
            ]
            .into_boxed_slice(),
            matrix::Dim { rows, cols },
            0,
            0,
        );
        let board_tiles = vec![0u8; cols as usize];
        let mut out = Vec::new();
        write_board(&mut out, &alphabet, &board_layout, &board_tiles).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        let letters = "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z";
        assert_eq!(lines[0], format!("{}A A", " ".repeat(54)));
        assert_eq!(lines[1], format!("  {letters} A B"));
        assert_eq!(lines[2].len(), lines[1].len() + 1);
        assert_eq!(lines[4].len(), lines[1].len() + 1);
        assert_eq!(lines[5], format!("  {letters} A A"));
        assert_eq!(lines[6], format!("{}A B", " ".repeat(54)));
        assert_eq!(lines.len(), 7);
    }

    // the column labels below a board read downward from it, the first
    // character on the line next to the board: for 15 columns flipped, the
    // tens of 10 to 15 on the first line and their units under them
    #[test]
    #[inline]
    fn the_labels_below_a_flipped_board_read_downward() {
        let game_config = game_config::make_english_game_config();
        let board_layout = game_config.board_layout();
        let dim = board_layout.dim();
        let board_tiles = vec![0u8; (dim.rows as usize) * (dim.cols as usize)];
        let mut out = Vec::new();
        let alphabet = game_config.alphabet();
        write_board_labeled(&mut out, alphabet, board_layout, &board_tiles, true, None).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 21);
        assert!(lines[18].starts_with("  +-") && lines[18].ends_with("-+"));
        assert_eq!(lines[19], "   1 2 3 4 5 6 7 8 9 1 1 1 1 1 1");
        assert_eq!(lines[20], "                     0 1 2 3 4 5");
        // above it, the units still next to the board
        assert_eq!(lines[0], "                     1 1 1 1 1 1");
        assert_eq!(lines[1], "   1 2 3 4 5 6 7 8 9 0 1 2 3 4 5");
    }

    // past Z, the letters below the board read downward from it: AA's and AB's
    // first A on the line next to the board, their second letters under them,
    // on 28 columns
    #[test]
    #[inline]
    fn the_labels_below_a_board_past_z_read_downward() {
        let alphabet = alphabet::make_english_alphabet();
        let (rows, cols) = (2, 28);
        let area = (rows as usize) * (cols as usize);
        let board_layout = board_layout::make_test_board_layout(
            vec![
                board_layout::Premium {
                    word_multiplier: 1,
                    tile_multiplier: 1,
                };
                area
            ]
            .into_boxed_slice(),
            matrix::Dim { rows, cols },
            0,
            0,
        );
        let mut board_tiles = vec![0u8; area];
        board_tiles[board_layout.dim().at_on_board(1, 27)] = 2;
        let mut out = Vec::new();
        write_board(&mut out, &alphabet, &board_layout, &board_tiles).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 8);
        assert!(lines[4].ends_with(" B|2") && lines[5].ends_with("-+"));
        let letters = "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z";
        assert_eq!(lines[6], format!("  {letters} A A"));
        assert_eq!(lines[7], format!("{}A B", " ".repeat(54)));
        assert_eq!(lines[0], format!("{}A A", " ".repeat(54)));
        assert_eq!(lines[1], format!("  {letters} A B"));
    }

    #[test]
    #[inline]
    fn every_bundled_tile_prints_and_reads_back() {
        for (name, make) in alphabet::ALPHABETS {
            let alphabet = make();
            let len = alphabet.len();
            let (rows, cols) = (2, (len - 1) as i8);
            let area = (rows as isize * cols as isize) as usize;
            let board_layout = board_layout::make_test_board_layout(
                vec![
                    board_layout::Premium {
                        word_multiplier: 1,
                        tile_multiplier: 1,
                    };
                    area
                ]
                .into_boxed_slice(),
                matrix::Dim { rows, cols },
                0,
                0,
            );
            let board_tiles = (1..len)
                .chain((1..len).map(|tile| tile | 0x80))
                .collect::<Vec<_>>();
            let fen = BoardFenner::new(&alphabet, &board_layout, &board_tiles).to_string();
            let mut fen_parser = BoardFenParser::new(&alphabet, &board_layout);
            // a label starting with a digit reads in a fen as a run of empty
            // squares: only hex, which cannot be used for games, has one
            let digit_label = board_tiles.iter().any(|&tile| {
                alphabet
                    .of_board(tile)
                    .is_some_and(|label| label.starts_with(|c: char| c.is_ascii_digit()))
            });
            assert_eq!(digit_label, *name == "hex", "{name}");
            if !digit_label {
                assert_eq!(
                    fen_parser.parse(&fen).ok(),
                    Some(&board_tiles[..]),
                    "{name}: {fen}"
                );
            }
            let rack = (0..len).collect::<Vec<_>>();
            let text = alphabet.fmt_rack(&rack).to_string();
            let mut read = Vec::new();
            alphabet::AlphabetReader::new_for_racks(&alphabet)
                .set_word(&text, &mut read)
                .unwrap();
            assert_eq!(read, rack, "{name}: {text}");
        }
    }

    #[test]
    #[inline]
    fn a_padded_display_pads_the_text_it_writes() {
        assert_eq!(format!("[{:^6}]", column(27).unwrap()), "[  AB  ]");
        assert_eq!(format!("[{:>4.1}]", column(27).unwrap()), "[   A]");
        assert_eq!(
            format!("[{:*<12}]", MsPrinter { ms: -61_001 }),
            "[-01:01.001**]"
        );
        let game_config = game_config::make_english_game_config();
        let board_printer = BoardPrinter {
            alphabet: game_config.alphabet(),
            board_layout: game_config.board_layout(),
            board_tiles: &[0u8; 15 * 15],
            flipped: false,
            empty: None,
            last: None,
        };
        let text = board_printer.to_string();
        assert!(text.contains(" A B C "));
        assert_eq!(
            format!("{:>width$}", board_printer, width = text.len() + 3),
            format!("   {text}"),
        );
    }

    // the players' scores and clocks print right-aligned in columns, whatever
    // their digits and the racks' lengths
    #[test]
    #[inline]
    fn the_players_scores_and_clocks_line_up() {
        let game_config = game_config::make_english_game_config();
        let mut game_state = game_state::GameState::new(&game_config);
        game_state.players[0].score = equity::Points::new(5).scaled();
        game_state.players[0].rack = vec![1, 5, 9, 14, 18, 19, 20];
        game_state.players[1].score = equity::Points::new(412).scaled();
        game_state.players[1].rack = vec![5, 5];
        let mut game_timers = game_timers::GameTimers::new(2);
        game_timers.clocks_ms[0] = 1_234_567;
        game_timers.clocks_ms[1] = -61_001;
        let text = GameStatePrinter::new(&game_config, &game_state, Some(&game_timers))
            .unwrap()
            .to_string();
        game_timers.clocks_ms[0] = i64::MIN;
        let now = std::time::Instant::now();
        game_timers.set_turn(0).unwrap();
        let later = now + std::time::Duration::from_secs(1);
        assert!(game_timers.get_timer_as_at(later, 0).is_err());
        let rows = text
            .lines()
            .filter(|line| line.starts_with("Player "))
            .collect::<Vec<_>>();
        assert_eq!(
            rows,
            [
                "Player 1:    5 AEINRST  20:34.567 (turn)",
                "Player 2:  412 EE      -01:01.001 (-20)",
            ]
        );
    }
}
